import json
from pathlib import Path

import pytest

from evaluation.metrics import (
    macro_average,
    metrics_for_ranking,
    mrr,
    ndcg_at_k,
    ndcg_at_k_grades,
    precision_at_k,
    recall_at_k,
)


def test_retrieval_metrics() -> None:
    ranked = ["irrelevant", "relevant-a", "relevant-b"]
    relevant = {"relevant-a", "relevant-b"}

    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert mrr(ranked, relevant) == 0.5
    assert 0.0 < ndcg_at_k(ranked, relevant, 3) < 1.0


def test_graded_ndcg_uses_gain_and_rank() -> None:
    grades = {"high": 3, "marginal": 1, "irrelevant": 0}
    high_first = ndcg_at_k_grades(["high", "marginal"], grades, 2)
    high_second = ndcg_at_k_grades(["marginal", "high"], grades, 2)
    expected_high_second = (
        1 + 7 / 1.584962500721156
    ) / (7 + 1 / 1.584962500721156)

    assert high_first == pytest.approx(1.0)
    assert high_second == pytest.approx(expected_high_second)
    assert ndcg_at_k_grades(["irrelevant"], grades, 2) == 0.0


def test_zero_relevant_and_zero_results_at_five() -> None:
    no_relevant = metrics_for_ranking(["ordinary"], {}, 5)
    no_results = metrics_for_ranking([], {"relevant": 3}, 5)

    assert no_relevant == {
        "recall_at_5": 0.0,
        "precision_at_5": 0.0,
        "mrr_full": 0.0,
        "mrr_at_5": 0.0,
        "ndcg_at_5": 0.0,
    }
    assert no_results == {
        "recall_at_5": 0.0,
        "precision_at_5": 0.0,
        "mrr_full": 0.0,
        "mrr_at_5": 0.0,
        "ndcg_at_5": 0.0,
    }


def test_one_result_uses_fixed_precision_denominator() -> None:
    scores = metrics_for_ranking(["relevant"], {"relevant": 3}, 5)

    assert scores["recall_at_5"] == 1.0
    assert scores["precision_at_5"] == 0.2
    assert scores["mrr_full"] == 1.0
    assert scores["mrr_at_5"] == 1.0
    assert scores["ndcg_at_5"] == 1.0


def test_mrr_at_five_excludes_relevant_result_beyond_rank_five() -> None:
    ranked = ["n1", "n2", "n3", "n4", "n5", "relevant"]
    grades = {chunk_id: 0 for chunk_id in ranked}
    grades["relevant"] = 3
    scores = metrics_for_ranking(ranked, grades, 5)

    assert scores["recall_at_5"] == 0.0
    assert scores["precision_at_5"] == 0.0
    assert scores["mrr_full"] == pytest.approx(1 / 6)
    assert scores["mrr_at_5"] == 0.0
    assert scores["ndcg_at_5"] == 0.0


def test_macro_average_includes_no_relevant_query_as_zero() -> None:
    relevant_query = metrics_for_ranking(["relevant"], {"relevant": 3}, 5)
    no_answer_query = metrics_for_ranking(["ordinary"], {}, 5)

    assert macro_average([relevant_query, no_answer_query]) == {
        "recall_at_5": 0.5,
        "precision_at_5": 0.1,
        "mrr_full": 0.5,
        "mrr_at_5": 0.5,
        "ndcg_at_5": 0.5,
    }


def test_phase4_dataset_has_judged_coverage_and_hard_negatives() -> None:
    dataset_path = (
        Path(__file__).parents[1]
        / "datasets"
        / "phase4_synthetic_retrieval_v1.json"
    )
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    chunk_ids = {chunk["id"] for chunk in dataset["chunks"]}

    assert len(dataset["queries"]) >= 20
    assert len(chunk_ids) == len(dataset["chunks"])
    assert {chunk["filename"] for chunk in dataset["chunks"]} == set(
        dataset["corpus_snapshot"]["documents"]
    )

    assert dataset["evaluation_protocol"]["unlisted_chunk_category"] == "ordinary_irrelevant"
    total_hard_negatives = 0
    for query in dataset["queries"]:
        assert query["grades"]
        assert set(query["grades"]) <= chunk_ids
        assert all(
            isinstance(grade, int) and 0 <= grade <= 3
            for grade in query["grades"].values()
        )
        assert any(grade > 0 for grade in query["grades"].values())
        hard_negative_ids = set(query["hard_negative_ids"])
        rationales = query["hard_negative_rationales"]
        total_hard_negatives += len(hard_negative_ids)
        assert hard_negative_ids <= chunk_ids
        assert set(rationales) == hard_negative_ids
        assert all(rationale.strip() for rationale in rationales.values())
        assert all(query["grades"].get(chunk_id, 0) == 0 for chunk_id in hard_negative_ids)
    assert total_hard_negatives >= 10

    historical_path = Path(__file__).parents[1] / "phase4_synthetic_v1_results.json"
    historical = json.loads(historical_path.read_text(encoding="utf-8"))
    historical_queries = {query["query_id"]: query for query in historical["per_query"]}
    assert {
        query["id"]: query["grades"] for query in dataset["queries"]
    } == {
        query_id: historical_query["grades"]
        for query_id, historical_query in historical_queries.items()
    }

    categories = {query["category"] for query in dataset["queries"]}
    assert {
        "asynchronous-processing",
        "celery",
        "redis-caching",
        "redis-locks",
        "document-ingestion",
        "jwt-authentication",
        "workspace-authorization",
        "postgresql-indexes",
        "hnsw-vector-search",
        "hybrid-retrieval",
        "reciprocal-rank-fusion",
        "cross-encoder-reranking",
    } <= categories


def test_graded_metric_rejects_nonpositive_k() -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        ndcg_at_k_grades([], {}, 0)


@pytest.mark.parametrize("k", [0, -1])
def test_recall_rejects_nonpositive_k(k: int) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        recall_at_k([], {"relevant"}, k)
