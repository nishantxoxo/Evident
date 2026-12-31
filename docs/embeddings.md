# Local embeddings and semantic vector search

## Model identity

Evident pins `BAAI/bge-small-en-v1.5` to Hugging Face revision
`9b09f79fe618f3969e13e52f12c01de64145ebc0`, which configures a 384-dimensional
BERT encoder with CLS pooling. The model identity persisted per vector includes model
name, immutable revision, dimensions, preprocessing version, and normalization mode.
Retrieval filters on every identity field and never mixes incompatible vectors.

The pinned `config_sentence_transformers.json` contains no automatic prompts. BGE's
model documentation recommends `Represent this sentence for searching relevant
passages: ` on queries only, and no prefix for passages. Evident therefore calls
`encode_query()` with that explicit prompt once, and `encode_document()` without a
prompt. If a loaded model unexpectedly defines the query prompt, the service delegates
to its saved prompt; a different configured prompt or a document prompt is rejected.
Both paths use L2 normalization by default.

## Why a separate embedding table

`ChunkEmbedding` is separate from `DocumentChunk` so embeddings can be regenerated or
compared across immutable model revisions and preprocessing versions without changing
the source chunk. The unique constraint includes chunk, model, revision, preprocessing,
and normalization identity. `embedding` is `vector(384)` and has an HNSW cosine index.

## Lifecycle and recovery

After the chunk transaction commits, the ingestion task creates pending embedding rows
inside that same commit, then enqueues batches of embedding row IDs. The independent
Celery task marks rows processing, loads chunk text, generates batches locally, and
commits completed vectors only while holding its Redis lock. Duplicate tasks cannot
reserve rows already processing, and a worker checks lock ownership before saving.
Transient model/database errors retry up to the configured limit; exhaustion persists
a failed status and error. The lock expires after 30 minutes. Processing rows older
than 31 minutes are considered abandoned and can be reclaimed by backfill.
Unqueued pending rows remain durable and can be dispatched by the backfill command.

```powershell
cd backend
.\.venv\Scripts\python.exe -m app.cli backfill-embeddings --batch-size 250
# Optionally target one isolated or known document:
.\.venv\Scripts\python.exe -m app.cli backfill-embeddings --document-id <document-id>
```

The backfill discovers missing, pending, failed, and stale processing rows for the
active identity, inserts missing rows safely, and submits bounded Celery batches.
Repeated dispatch is at-least-once by design; the identity uniqueness constraint and
worker reservation make duplicate messages safe.

## Search and status

- `POST /api/v1/workspaces/{workspace_id}/search` runs a workspace-scoped pgvector
  cosine-distance query and can optionally filter by document IDs. Similarity is
  `1 - cosine_distance`, clamped to `[-1, 1]`.
- `GET /api/v1/documents/{document_id}/embeddings/status` reports total chunks and
  counts for pending, processing, completed, and failed active-identity embeddings.
  Chunks without an active-identity embedding count as pending.

The API produces query vectors lazily on the first semantic-search request. The API
process does not load model weights at startup. Celery loads and caches document
inference weights lazily inside each worker process.

## Evaluation

The small curated dataset lives in `evaluation/datasets/semantic_search_smoke.json`.
Run its reproducible PostgreSQL-backed benchmark from the backend directory:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe ..\evaluation\run.py
```

It temporarily creates a workspace and chunk set, times query encoding and database
retrieval separately, reports Recall@K, Precision@K, MRR, and nDCG@K, and removes the
temporary database records afterward. It downloads the pinned model the first time.

## Limitations

- Only English BGE Small is configured; switching models or preprocessing requires
  a new identity and regenerated vectors.
- Search is semantic-only; keyword search, BM25, hybrid fusion, reranking, and RAG
  are deferred.
- There is no transactional outbox. Pending embedding rows and the backfill command
  provide recovery if Redis enqueue fails, but recovery is operator-triggered.
- HNSW retrieval is approximate and currently uses its default query-time search
  settings.
