# Evident architecture

## Implemented foundation

Evident currently uses a modular monolith:

- Next.js serves the web application shell.
- FastAPI exposes versioned HTTP endpoints.
- SQLAlchemy manages PostgreSQL sessions and foundational entities.
- Alembic owns schema migrations.
- Celery is configured for independent background processing.
- Redis serves as the cache/broker dependency.
- MinIO provides local S3-compatible object storage.

The backend is split across API, core, database, model, schema, repository, service, and worker boundaries.

## Runtime components

- `apps/web`: user-facing application shell and future document/workspace experiences.
- `backend/app/api`: HTTP routes and request handling.
- `backend/app/services`: future document, retrieval, ranking, generation, and verification orchestration.
- `backend/app/repositories`: future database access.
- `backend/app/models`: SQLAlchemy persistence entities.
- `backend/app/workers`: independent Celery tasks.
- `postgres`: operational data and future pgvector storage.
- `redis`: broker, cache, and transient state.
- `minio`: local document and artifact object storage.

## Initial database

The first migration enables `pgvector` and creates `users`, `workspaces`, and `documents`. Embedding dimensions and chunk structures are intentionally not fixed yet.

## Planned processing architecture

Future document ingestion will extract document structure and text, create chunk records, generate embeddings, and store artifacts. Retrieval will combine semantic and keyword search, fuse ranked lists with RRF, rerank candidates, generate grounded answers, verify claims, detect contradictions, and return explicit evidence or abstention.
