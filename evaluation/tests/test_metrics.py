from evaluation.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k


def test_retrieval_metrics() -> None:
    ranked = ["irrelevant", "relevant-a", "relevant-b"]
    relevant = {"relevant-a", "relevant-b"}

    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert mrr(ranked, relevant) == 0.5
    assert 0.0 < ndcg_at_k(ranked, relevant, 3) < 1.0
