# Evident

**Answers you can verify.**

Evident is an evidence-grounded document intelligence platform for searching PDF collections and generating answers with precise citations. The foundation emphasizes high-quality retrieval architecture, reproducibility, and measurable engineering trade-offs.

## Planned capabilities

- PDF ingestion and structured document extraction
- Hybrid semantic and keyword retrieval
- Reciprocal Rank Fusion and cross-encoder reranking
- Evidence-grounded answer generation
- Claim verification and contradiction detection
- Explicit abstention when evidence is insufficient
- Reproducible RAG evaluation

## Technology stack

- Frontend: Next.js App Router, TypeScript, Tailwind CSS, shadcn-style components, TanStack Query
- Backend: Python 3.12+, FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic
- Data: PostgreSQL, pgvector, Redis
- Processing: Celery, Redis broker
- Storage: MinIO locally with an S3-compatible abstraction planned
- AI: Gemini API, BGE embeddings, BGE reranker, Docling/PyMuPDF

## Repository layout

The repository is organized as a modular monorepo with separately runnable frontend and backend applications.

## Prerequisites

- Python 3.12 or newer
- Node.js 20 or newer
- npm
- Docker Desktop or Docker Compose

## Setup

```powershell
Copy-Item .env.example .env
Copy-Item apps/web/.env.example apps/web/.env.local
```

Start infrastructure:

```powershell
docker compose up -d postgres redis minio
```

Backend:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload
```

Frontend:

```powershell
cd apps/web
npm install
npm run dev
```

## Verify services

- Frontend: http://localhost:3000
- Backend root: http://localhost:8000/
- Health: http://localhost:8000/api/v1/health
- API docs: http://localhost:8000/docs
- MinIO console: http://localhost:9001

Stop infrastructure:

```powershell
docker compose down
```

## Current implementation status
Implemented in Phase 1: monorepo structure, Next.js shell, FastAPI application factory, versioned routing, structured health checks, SQLAlchemy/Alembic foundation, initial entities, PostgreSQL/pgvector infrastructure, Redis, and MinIO configuration.

Implemented in Phase 2: PDF upload validation and SHA-256 deduplication, MinIO storage abstraction, DocumentChunk persistence, PyMuPDF parsing, fixed-size and structure-aware chunking, Celery ingestion tasks, processing/status/reprocess/delete APIs, and ingestion tests.

Implemented in Phase 3: local BGE Small embeddings, model-versioned `ChunkEmbedding` records, Celery embedding tasks and backfill, workspace-scoped pgvector cosine search, embedding status, and a small retrieval evaluation suite.

Implemented in Phase 4: semantic, keyword, hybrid/RRF, and cross-encoder
reranked search with a versioned synthetic retrieval benchmark.

Implemented in Phase 5.1–5.6: Gemini-backed structured generation, versioned
prompts, bounded evidence context, the local-development Ask API, and
server-side evidence-ID and quotation provenance validation.

Start the Celery worker on Windows:

```powershell

Semantic search:

```powershell
Invoke-RestMethod `
  -Uri "http://localhost:8000/api/v1/workspaces/<workspace-id>/search" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"query":"How are uploaded PDFs processed?","top_k":5}'
```

Embedding status and backfill:

```powershell
Invoke-RestMethod "http://localhost:8000/api/v1/documents/<document-id>/embeddings/status"
cd backend
.\.venv\Scripts\python.exe -m app.cli backfill-embeddings --batch-size 250
# Optionally target one isolated or known document:
.\.venv\Scripts\python.exe -m app.cli backfill-embeddings --document-id <document-id>
```

The sample retrieval benchmark requires PostgreSQL, the model weights, and the same configured model identity:

```powershell
cd backend
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe ..\evaluation\run.py
```

Phase 4 supports `vector`, `keyword`, `hybrid`, and `hybrid_reranked` retrieval:

```powershell
Invoke-RestMethod `
  -Uri "http://localhost:8000/api/v1/workspaces/<workspace-id>/search" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"query":"ABC-123 2027-01-01","top_k":5,"retrieval_mode":"hybrid_reranked"}'
```

The hybrid benchmark is documented in [hybrid-retrieval.md](docs/hybrid-retrieval.md).
The Phase 5.7 RAG evaluation dataset, metric definitions, mocked runner, and
opt-in real-Gemini workflow are documented in [evaluation.md](docs/evaluation.md).

## Ask API (local development only)

The Ask API combines the existing workspace search, bounded evidence context,
versioned prompt, and structured answer generation:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/api/v1/workspaces/<workspace-id>/answers" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"question":"How are uploaded PDFs processed?","retrieval_mode":"hybrid_reranked","top_k":5}'
```

Optional `document_ids` can restrict retrieval to documents in the workspace.
The response's `verified_citations` contain only server-resolved source
metadata. The server requires each evidence ID to match retrieved context and
each supporting quotation to match the original passage exactly or after
whitespace collapsing. This establishes provenance, not semantic entailment or
the factual correctness of the full answer. Invalid citations fail the request
instead of being silently omitted; duplicate evidence IDs and non-abstaining
answers without citations also fail. An empty citation list is accepted only
when the answer abstains for insufficient evidence.

The API has no caller authentication or workspace authorization and is
disabled unless `ENVIRONMENT` is `local` or `development`. Do not expose it
publicly; bind the development server to loopback and use only with trusted
local data. This is not production-ready security.

Start the Celery worker:

```powershell
cd backend
.venv\Scripts\Activate.ps1
celery -A app.workers.celery_app.celery_app worker --pool=solo --loglevel=INFO
```

Upload a PDF:

```powershell
Invoke-RestMethod `
  -Uri "http://localhost:8000/api/v1/workspaces/<workspace-id>/documents" `
  -Method Post `
  -Form @{ file = Get-Item ".\document.pdf" }
```

List documents and inspect processing:

```powershell
Invoke-RestMethod "http://localhost:8000/api/v1/workspaces/<workspace-id>/documents?page=1&page_size=20"
Invoke-RestMethod "http://localhost:8000/api/v1/documents/<document-id>/status"
```
