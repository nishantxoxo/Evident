# Hybrid retrieval

The search endpoint supports four retrieval modes:

- `vector`: existing Phase 3 pgvector cosine retrieval.
- `keyword`: PostgreSQL English full-text search using `ts_rank_cd`.
- `hybrid`: vector and keyword candidates fused with reciprocal rank fusion (RRF).
- `hybrid_reranked`: RRF candidates reranked by a local cross-encoder.

Example:

```json
{
  "query": "How does the system handle background document processing?",
  "top_k": 5,
  "document_ids": [],
  "retrieval_mode": "hybrid_reranked"
}
```

## Full-text index

`document_chunks.search_vector` is a PostgreSQL generated `tsvector` column derived
from `content` with the `english` configuration. It is backfilled by the generated
column for all existing rows and maintained automatically for new or updated chunks.
A GIN index supports `@@` matching. `ts_rank_cd` ranks lexical matches; it is not
BM25.

Stop-word-only and empty queries return no lexical matches. Workspace and optional
document filters are applied in the same SQL query.

## Reciprocal rank fusion

RRF uses:

`score(chunk) = sum(1 / (k + rank_i(chunk)))`

The default `k` is `60`. Semantic and keyword ranks are independent, so cosine
similarity and `ts_rank_cd` values are not treated as directly comparable scales.
Duplicate chunk IDs are removed. The fused candidate pool is configurable.

## Cross-encoder reranking

Reranking uses `BAAI/bge-reranker-base` pinned to revision
`2cfc18c9415c912f9d8155881c133215df768a70`. It is a local
`XLMRobertaForSequenceClassification` cross-encoder. Evident constructs raw
`(query, passage)` pairs and uses raw logit ordering rather than treating logits as
probabilities. The model uses CPU by default and is loaded lazily and cached per
process.

If the reranker is disabled or cannot load or infer, `reranker_status` identifies
`disabled_fallback_rrf` or `fallback_rrf`, and the API returns clearly identified RRF
results rather than silently claiming reranking succeeded.

## Fallback behavior

- Missing or incompatible embeddings do not prevent keyword-only or RRF keyword
  fallback. Vector-only mode retains the existing Phase 3 compatibility and
  completed-vector checks.
- No semantic or keyword matches returns an empty result set.
- Reranker failures return RRF-ranked results with explicit status metadata.
- Stop-word-only FTS queries return no keyword matches.

## Evaluation

The versioned Phase 4 dataset at
`evaluation/datasets/phase4_synthetic_retrieval_v1.json` snapshots the nine
persisted chunks from the three synthetic evaluation PDFs. It excludes the
unrelated `phase2-verification.pdf`. Its 24 queries use passage-level grades
from 0 (irrelevant) to 3 (direct evidence); unlisted chunks are grade 0, and
explicit hard negatives share query terms without answering the question.

Run the Phase 4 benchmark from the backend directory:

```powershell
cd backend
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe ..\evaluation\phase4_benchmark.py
```

The benchmark creates a temporary database workspace, indexes the snapshot with
the configured local embedding model, and runs vector, keyword, RRF hybrid, and
hybrid-reranked retrieval. It prints per-query rankings and metrics, macro-average
Recall@5, fixed-denominator Precision@5, full-candidate-pool MRR (`mrr_full`),
MRR@5 (`mrr_at_5`), and graded nDCG@5. Full-pool MRR uses the entire ranking
returned by each mode; MRR@5 considers only its first five results. Precision@5
always divides by 5, including when fewer than five results are returned.
Queries with no positively judged chunks receive zero scores and remain in the
macro-average denominator.

The report includes active model revisions, retrieval configuration, corpus
identity, hard-negative rationales, and tie policies. Within each returned
candidate set, the evaluator applies a stable snapshot-ID secondary ordering:
score then snapshot ID for vector and keyword; RRF score, semantic rank, keyword
rank, then snapshot ID for hybrid; reranker score, RRF score, then snapshot ID
for hybrid-reranked. This is evaluation-only and does not change production
retrieval. The database chooses the candidate pool before evaluator ordering, so
an exact tie at a truncated vector or keyword candidate boundary is not
controlled by this policy.

Explicit grade-0 hard negatives are passages with query-term or concept overlap
that still do not answer the query; each has a short rationale. Other unlisted
grade-0 chunks are ordinary irrelevant passages. These judgments cover a small
synthetic corpus and should not be treated as evidence of general retrieval
quality.

The measured CPU/PostgreSQL baseline from this corpus is recorded in
`evaluation/phase4_synthetic_v1_results.json`.
