import asyncio
import json

import pytest

from evaluation import phase5_rag


def test_mocked_evaluation_runs_pipeline_without_live_provider() -> None:
    dataset, chunks = phase5_rag.load_assets()

    settings, first = asyncio.run(phase5_rag.evaluate_mock(dataset, chunks))
    _, second = asyncio.run(phase5_rag.evaluate_mock(dataset, chunks))

    assert settings.gemini_api_key == ""
    assert len(first) == len(dataset["cases"]) == 14
    assert all(row["success"] for row in first)
    assert [row["case_id"] for row in first] == [
        row["case_id"] for row in second
    ]
    assert [row["context_chunk_ids"] for row in first] == [
        row["context_chunk_ids"] for row in second
    ]
    assert [row["cited_chunk_ids"] for row in first] == [
        row["cited_chunk_ids"] for row in second
    ]
    assert [row["predicted_abstention"] for row in first] == [
        row["predicted_abstention"] for row in second
    ]

    report = phase5_rag.build_report(
        dataset,
        settings,
        first,
        {},
        execution_mode="mock",
    )
    assert report["execution_note"].startswith("Mock mode injects gold-labeled")
    assert report["success_count"] == 14
    assert report["metrics"]["evidence_recall"]["value"] == 1
    assert report["metrics"]["citation_validity"]["value"] == 1
    assert report["metrics"]["answer_relevance"]["value"] is None
    assert report["metrics"]["faithfulness"]["value"] is None
    assert report["metrics"]["unsupported_claim_rate"]["value"] is None
    assert report["token_usage"]["input_tokens"]["total"] is None
    assert report["configuration"]["prompt_version"] == "v1"
    assert all("answer_text" not in row for row in report["per_case"])


def test_dataset_covers_required_grounding_and_abstention_scenarios() -> None:
    dataset, chunks = phase5_rag.load_assets()
    categories = {case["category"] for case in dataset["cases"]}

    assert len(dataset["cases"]) == 14
    assert {
        "multi_passage_answerable",
        "incomplete_evidence",
        "conflicting_evidence",
        "unsupported-claim-trap",
        "no-evidence",
    } <= categories
    assert {
        "token-policy-conflict-15m",
        "token-policy-conflict-60m",
    } <= set(chunks)
    assert all(case.get("grading_rationale") for case in dataset["cases"])


def test_report_writes_machine_and_human_readable_outputs(tmp_path) -> None:
    dataset, chunks = phase5_rag.load_assets()
    settings, rows = asyncio.run(phase5_rag.evaluate_mock(dataset, chunks))
    report = phase5_rag.build_report(
        dataset,
        settings,
        rows,
        {},
        execution_mode="mock",
    )

    json_path, summary_path = phase5_rag.write_report(
        report,
        tmp_path / "answer-evaluation.json",
    )

    assert json.loads(json_path.read_text(encoding="utf-8"))["dataset_id"] == (
        dataset["dataset_id"]
    )
    summary = summary_path.read_text(encoding="utf-8")
    assert "# RAG evaluation:" in summary
    assert "unsupported_claim_rate" in summary
    assert "not a quality benchmark" in summary


def test_real_evaluation_requires_credentials_before_side_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, chunks = phase5_rag.load_assets()
    settings = phase5_rag.Settings(_env_file=None, environment="local")

    async def fail_if_seeded(*_args):
        raise AssertionError("database corpus must not be seeded without credentials")

    monkeypatch.setattr(phase5_rag, "_seed_real_corpus", fail_if_seeded)

    with pytest.raises(RuntimeError, match="requires GEMINI_API_KEY"):
        asyncio.run(phase5_rag.evaluate_real(dataset, chunks, settings))


def test_human_judgment_file_is_versioned_and_validated(tmp_path) -> None:
    dataset, _ = phase5_rag.load_assets()
    path = tmp_path / "judgments.json"
    path.write_text(
        json.dumps(
            {
                "dataset_id": dataset["dataset_id"],
                "judgments": [
                    {
                        "case_id": "ingestion-lifecycle",
                        "answer_relevance_score": 2,
                        "supported_claim_count": 2,
                        "unsupported_claim_count": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    judgments = phase5_rag.load_human_judgments(path, dataset)

    assert judgments["ingestion-lifecycle"]["answer_relevance_score"] == 2
    assert phase5_rag.answer_quality_metrics(judgments)[
        "faithfulness"
    ]["value"] == pytest.approx(2 / 3)

    path.write_text(
        json.dumps(
            {
                "dataset_id": dataset["dataset_id"],
                "judgments": [
                    {
                        "case_id": "ingestion-lifecycle",
                        "supported_claim_count": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be supplied"):
        phase5_rag.load_human_judgments(path, dataset)

    path.write_text(
        json.dumps(
            {
                "dataset_id": dataset["dataset_id"],
                "judgments": [{"case_id": "ingestion-lifecycle"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least one score"):
        phase5_rag.load_human_judgments(path, dataset)


@pytest.mark.parametrize(
    ("error", "expected_category"),
    [
        (phase5_rag.ProviderTimeoutError("timeout"), "provider_timeout"),
        (phase5_rag.ProviderRateLimitError("quota"), "provider_rate_limit"),
        (phase5_rag.ProviderOutputError("invalid output"), "invalid_structured_output"),
        (phase5_rag.ProviderConfigurationError("missing key"), "missing_credentials"),
        (phase5_rag.GenerationProviderError("provider failed"), "provider_failure"),
    ],
)
def test_runner_classifies_provider_failures_without_raw_details(
    error: Exception,
    expected_category: str,
) -> None:
    category, reason = phase5_rag._failure_category(error)

    assert category == expected_category
    assert reason is None
