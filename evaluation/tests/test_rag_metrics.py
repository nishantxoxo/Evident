import pytest

from evaluation.rag_metrics import (
    answer_quality_metrics,
    latency_summary,
    rag_metrics,
    token_usage_summary,
)


def test_automated_metrics_use_explicit_denominators() -> None:
    rows = [
        {
            "expected_relevant_chunk_ids": ["a", "b"],
            "context_chunk_ids": ["a"],
            "cited_chunk_ids": ["a"],
            "expected_abstention": False,
            "predicted_abstention": False,
            "citation_validation_status": "verified",
            "failure_category": None,
        },
        {
            "expected_relevant_chunk_ids": ["c"],
            "context_chunk_ids": ["c"],
            "cited_chunk_ids": [],
            "expected_abstention": False,
            "predicted_abstention": True,
            "citation_validation_status": "not_applicable",
            "failure_category": None,
        },
        {
            "expected_relevant_chunk_ids": ["d"],
            "context_chunk_ids": ["d"],
            "cited_chunk_ids": [],
            "expected_abstention": True,
            "predicted_abstention": True,
            "citation_validation_status": "not_applicable",
            "failure_category": None,
        },
        {
            "expected_relevant_chunk_ids": [],
            "context_chunk_ids": [],
            "cited_chunk_ids": [],
            "expected_abstention": True,
            "predicted_abstention": False,
            "citation_validation_status": "not_applicable",
            "failure_category": None,
        },
    ]

    metrics = rag_metrics(rows)

    assert metrics["evidence_recall"]["value"] == pytest.approx(5 / 6)
    assert metrics["evidence_recall"]["numerator"] == pytest.approx(2.5)
    assert metrics["evidence_recall"]["denominator"] == 3
    assert metrics["citation_validity"]["value"] == 1
    assert metrics["citation_validity"]["numerator"] == 1
    assert metrics["citation_validity"]["denominator"] == 1
    assert metrics["citation_precision"]["value"] == 1
    assert metrics["citation_coverage"]["value"] == pytest.approx(1 / 3)
    assert metrics["citation_coverage"]["numerator"] == 1
    assert metrics["citation_coverage"]["denominator"] == 3
    assert metrics["correct_abstention_rate"]["value"] == 0.5
    assert metrics["false_abstention_rate"]["value"] == 0.5
    assert metrics["unsupported_answer_rate_proxy"]["value"] == 0


def test_citation_validation_failures_count_as_invalid_attempts() -> None:
    metrics = rag_metrics(
        [
            {
                "expected_relevant_chunk_ids": ["a"],
                "context_chunk_ids": ["a"],
                "cited_chunk_ids": [],
                "expected_abstention": False,
                "predicted_abstention": None,
                "citation_validation_status": None,
                "failure_category": "citation_validation",
                "failure_reason": "quotation_mismatch",
            },
            {
                "expected_relevant_chunk_ids": ["b"],
                "context_chunk_ids": ["b"],
                "cited_chunk_ids": [],
                "expected_abstention": False,
                "predicted_abstention": None,
                "citation_validation_status": None,
                "failure_category": "citation_validation",
                "failure_reason": "missing_citations",
            },
        ]
    )

    assert metrics["citation_validity"]["value"] == 0
    assert metrics["citation_validity"]["numerator"] == 0
    assert metrics["citation_validity"]["denominator"] == 2


def test_human_answer_quality_is_missing_until_judged() -> None:
    empty = answer_quality_metrics({})
    assert empty["answer_relevance"]["value"] is None
    assert empty["faithfulness"]["value"] is None
    assert empty["unsupported_claim_rate"]["value"] is None

    scored = answer_quality_metrics(
        {
            "case-a": {
                "answer_relevance_score": 3,
                "supported_claim_count": 2,
                "unsupported_claim_count": 1,
            },
            "case-b": {
                "answer_relevance_score": 1,
                "supported_claim_count": 1,
                "unsupported_claim_count": 1,
            },
        }
    )
    assert scored["answer_relevance"]["value"] == 2
    assert scored["answer_relevance"]["denominator"] == 2
    assert scored["faithfulness"]["value"] == pytest.approx(0.6)
    assert scored["unsupported_claim_rate"]["value"] == pytest.approx(0.4)


def test_latency_uses_nearest_rank_percentiles_and_omits_missing_samples() -> None:
    summary = latency_summary(
        [
            {"retrieval_latency_ms": 5, "generation_latency_ms": 1},
            {"retrieval_latency_ms": 10, "generation_latency_ms": None},
            {"retrieval_latency_ms": 20, "generation_latency_ms": 3},
            {"retrieval_latency_ms": 40, "generation_latency_ms": 7},
        ]
    )

    assert summary["retrieval_latency_ms"] == {
        "mean": 18.75,
        "p50": 10.0,
        "p95": 40.0,
        "sample_count": 4,
    }
    assert summary["generation_latency_ms"]["sample_count"] == 3
    assert summary["generation_latency_ms"]["p50"] == 3.0
    assert summary["total_latency_ms"]["mean"] is None


def test_token_usage_does_not_replace_missing_values_with_estimates() -> None:
    summary = token_usage_summary(
        [
            {"input_tokens": 12, "output_tokens": None},
            {"input_tokens": None, "output_tokens": 4},
        ]
    )

    assert summary["input_tokens"] == {"total": 12, "sample_count": 1}
    assert summary["output_tokens"] == {"total": 4, "sample_count": 1}
    assert token_usage_summary([{}])["input_tokens"] == {
        "total": None,
        "sample_count": 0,
    }
