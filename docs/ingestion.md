# PDF ingestion

## Architecture

The ingestion pipeline is isolated from API handlers and future retrieval logic:

- Upload route validates and stores the original PDF.
- A SHA-256 hash deduplicates documents inside a workspace.
- Celery receives only document and workspace identifiers.
- The worker downloads the PDF from MinIO and executes the parser.
- The configured chunker produces a common `DocumentChunkData` structure.
- SQLAlchemy persists chunks transactionally and updates processing status.

```mermaid
flowchart LR
    Client -->|multipart PDF| API
    API -->|validate and hash| API
    API -->|store bytes| MinIO
    API -->|persist metadata| PostgreSQL
    API -->|send identifiers| Redis
    Redis --> Celery
    Celery -->|download| MinIO
    Celery --> PyMuPDF
    PyMuPDF --> Chunker
    Chunker --> PostgreSQL
```

## Processing states

`uploaded -> queued -> processing -> completed`

Failure states are `failed` and `requires_ocr`. Reprocessing is limited to failed or OCR-required documents. OCR is not implemented in this phase.

## Deduplication

Documents are unique by `(workspace_id, content_hash)`. A duplicate upload does not create a second record or task. The same PDF can exist in separate workspaces. Race conditions are protected by the database unique constraint and cleanup of the losing object key.

## Chunking

Fixed-size chunking uses `cl100k_base` token IDs from `tiktoken`, with 512-token chunks and 64-token overlap by default. Structure-aware chunking groups parser text blocks and paragraphs, preserves page and character metadata, and uses headings only as an optional section path.

Both strategies implement the same `ChunkingStrategy` protocol and return `DocumentChunkData`.

## Retry behavior

Permanent parsing errors mark the document failed immediately. Storage and database failures retry with bounded exponential backoff. The distributed Redis lock prevents concurrent processing of the same document. Chunk replacement uses a single transaction, and repeated tasks replace rather than append chunks.

## API endpoints

- `POST /api/v1/workspaces/{workspace_id}/documents`
- `GET /api/v1/workspaces/{workspace_id}/documents`
- `GET /api/v1/documents/{document_id}`
- `GET /api/v1/documents/{document_id}/status`
- `DELETE /api/v1/documents/{document_id}`
- `POST /api/v1/documents/{document_id}/reprocess`

## Local testing

```powershell
cd backend
.venv\Scripts\Activate.ps1
pytest -q
alembic current
alembic upgrade head
```

Generated PDF fixtures use PyMuPDF. External PostgreSQL, Redis, and MinIO services are mocked in unit tests; live integration tests require the Docker Compose infrastructure.
