import math
from collections.abc import Mapping, Sequence

from evaluation.metrics import recall_at_k


Metric = dict[str, object]


def _ratio(numerator: int | float, denominator: int | float) -> Metric:
    return {
        "value": numerator / denominator if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
    }


def answer_quality_metrics(
    judgments: Mapping[str, Mapping[str, int]],
) -> dict[str, Metric]:
    relevance_scores = [
        row["answer_relevance_score"]
        for row in judgments.values()
        if "answer_relevance_score" in row
    ]
    supported_claims = sum(
        row.get("supported_claim_count", 0) for row in judgments.values()
    )
    unsupported_claims = sum(
        row.get("unsupported_claim_count", 0) for row in judgments.values()
    )
    total_claims = supported_claims + unsupported_claims
    return {
        "answer_relevance": {
            "value": (
                sum(relevance_scores) / len(relevance_scores)
                if relevance_scores
                else None
            ),
            "numerator": sum(relevance_scores) if relevance_scores else None,
            "denominator": len(relevance_scores),
            "scale": "human score 0-3; higher is more relevant",
        },
        "faithfulness": _ratio(supported_claims, total_claims),
        "unsupported_claim_rate": _ratio(unsupported_claims, total_claims),
    }


def rag_metrics(rows: Sequence[Mapping[str, object]]) -> dict[str, Metric]:
    evidence_recall_scores: list[float] = []
    citation_precision_numerator = 0
    citation_precision_denominator = 0
    citation_coverage_numerator = 0
    citation_coverage_denominator = 0
    citation_validation_passes = 0
    citation_validation_attempts = 0
    expected_abstentions = 0
    correct_abstentions = 0
    answerable_cases = 0
    false_abstentions = 0
    non_abstaining_answerable = 0
    unsupported_answer_proxies = 0

    for row in rows:
        expected = set(row.get("expected_relevant_chunk_ids", []))
        retrieved = list(row.get("context_chunk_ids", []))
        predicted_abstention = row.get("predicted_abstention")
        expected_abstention = bool(row["expected_abstention"])
        cited = list(row.get("cited_chunk_ids", []))
        cited_expected_count = sum(chunk_id in expected for chunk_id in cited)

        if expected:
            evidence_recall_scores.append(
                recall_at_k(retrieved, expected, len(retrieved))
                if retrieved
                else 0.0
            )
        if row.get("citation_validation_status") == "verified" and cited:
            citation_validation_attempts += 1
            citation_validation_passes += 1
        elif row.get("failure_category") == "citation_validation":
            citation_validation_attempts += 1

        citation_precision_numerator += cited_expected_count
        citation_precision_denominator += len(cited)

        if not expected_abstention and expected:
            citation_coverage_numerator += cited_expected_count
            citation_coverage_denominator += len(expected)

        if expected_abstention:
            expected_abstentions += 1
            if predicted_abstention is True:
                correct_abstentions += 1
        elif expected:
            answerable_cases += 1
            if predicted_abstention is True:
                false_abstentions += 1
            elif predicted_abstention is False:
                non_abstaining_answerable += 1
                if cited_expected_count == 0:
                    unsupported_answer_proxies += 1

    return {
        "evidence_recall": {
            **_ratio(
                sum(evidence_recall_scores),
                len(evidence_recall_scores),
            ),
            "aggregation": "macro over cases with at least one expected relevant chunk",
        },
        "citation_validity": _ratio(
            citation_validation_passes,
            citation_validation_attempts,
        ),
        "citation_precision": _ratio(
            citation_precision_numerator,
            citation_precision_denominator,
        ),
        "citation_coverage": _ratio(
            citation_coverage_numerator,
            citation_coverage_denominator,
        ),
        "correct_abstention_rate": _ratio(
            correct_abstentions,
            expected_abstentions,
        ),
        "false_abstention_rate": _ratio(
            false_abstentions,
            answerable_cases,
        ),
        "unsupported_answer_rate_proxy": {
            **_ratio(
                unsupported_answer_proxies,
                non_abstaining_answerable,
            ),
            "definition": (
                "Answerable non-abstaining responses with no citation to any "
                "manually expected supporting chunk; not a claim-level judgment."
            ),
        },
    }


def latency_summary(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    summary: dict[str, object] = {}
    for key in (
        "retrieval_latency_ms",
        "generation_latency_ms",
        "total_latency_ms",
    ):
        values = sorted(
            float(value)
            for row in rows
            if (value := row.get(key)) is not None
        )
        summary[key] = {
            "mean": sum(values) / len(values) if values else None,
            "p50": _nearest_rank(values, 0.50),
            "p95": _nearest_rank(values, 0.95),
            "sample_count": len(values),
        }
    return summary


def token_usage_summary(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    summary: dict[str, object] = {}
    for key in ("input_tokens", "output_tokens"):
        values = [
            int(value)
            for row in rows
            if (value := row.get(key)) is not None
        ]
        summary[key] = {
            "total": sum(values) if values else None,
            "sample_count": len(values),
        }
    return summary


def _nearest_rank(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    index = max(0, math.ceil(percentile * len(values)) - 1)
    return values[index]
