import math


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_ids) / len(relevant_ids)


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return len(set(ranked_ids[:k]) & relevant_ids) / k


def mrr(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for index, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / index
    return 0.0


def mrr_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return mrr(ranked_ids[:k], relevant_ids)


def ndcg_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(ranked_ids[:k], start=1)
        if chunk_id in relevant_ids
    )
    ideal_count = min(len(relevant_ids), k)
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )
    return dcg / ideal_dcg if ideal_dcg else 0.0


def metrics_for_ranking(
    ranked_ids: list[str],
    relevance_grades: dict[str, int],
    k: int,
) -> dict[str, float]:
    relevant_ids = {
        chunk_id for chunk_id, grade in relevance_grades.items() if grade > 0
    }
    return {
        f"recall_at_{k}": recall_at_k(ranked_ids, relevant_ids, k),
        f"precision_at_{k}": precision_at_k(ranked_ids, relevant_ids, k),
        "mrr_full": mrr(ranked_ids, relevant_ids),
        f"mrr_at_{k}": mrr_at_k(ranked_ids, relevant_ids, k),
        f"ndcg_at_{k}": ndcg_at_k_grades(ranked_ids, relevance_grades, k),
    }


def ndcg_at_k_grades(ranked_ids: list[str], relevance_grades: dict[str, int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")

    def gain(grade: int) -> float:
        return (2**grade) - 1

    dcg = sum(
        gain(relevance_grades.get(chunk_id, 0)) / math.log2(rank + 1)
        for rank, chunk_id in enumerate(ranked_ids[:k], start=1)
    )
    ideal_grades = sorted(
        (grade for grade in relevance_grades.values() if grade > 0),
        reverse=True,
    )[:k]
    ideal_dcg = sum(
        gain(grade) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / ideal_dcg if ideal_dcg else 0.0


def macro_average(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("at least one query row is required")
    metric_names = rows[0].keys()
    return {
        name: sum(row[name] for row in rows) / len(rows)
        for name in metric_names
    }
