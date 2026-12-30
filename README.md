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

Not implemented: embeddings, vector search, hybrid retrieval, RRF, reranking, Gemini generation, claim verification, contradiction detection, and evaluation tooling.

Start the Celery worker on Windows:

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
