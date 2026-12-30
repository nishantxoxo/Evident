import asyncio
import uuid

import fitz
from fastapi.testclient import TestClient
from sqlalchemy import delete
from sqlalchemy.pool import NullPool

from app.api.v1 import documents as documents_api
from app.core.exceptions import PermanentParsingError
from app.db.session import AsyncSessionLocal, engine
from app.main import app
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.models.workspace import Workspace
from app.services.ingestion import parser as parser_module
from app.services.storage import MinioStorage
from app.workers.celery_app import celery_app
from app.workers.tasks import ingest_document


def create_pdf() -> bytes:
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "A controlled document ingestion recovery test.")
    data = pdf.tobytes()
    pdf.close()
    return data


def run_database_operation(coroutine):
    async def run_and_dispose():
        try:
            return await coroutine
        finally:
            await engine.dispose()

    return asyncio.run(run_and_dispose())


def test_failed_ingestion_can_be_reprocessed_without_duplicate_chunks(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        engine.sync_engine,
        "pool",
        NullPool(engine.sync_engine.pool._creator),
    )

    async def create_workspace() -> tuple[uuid.UUID, uuid.UUID]:
        async with AsyncSessionLocal() as session:
            user = User(
                email=f"ingestion-recovery-{uuid.uuid4()}@example.test",
                display_name="Ingestion recovery integration test",
            )
            session.add(user)
            await session.flush()
            workspace = Workspace(name="Isolated ingestion recovery test", owner_id=user.id)
            session.add(workspace)
            await session.commit()
            return user.id, workspace.id

    user_id, workspace_id = run_database_operation(create_workspace())
    storage = MinioStorage(documents_api.get_settings())
    uploaded_document_id: uuid.UUID | None = None

    def enqueue_task(task_name: str, args: list[str]) -> None:
        assert task_name == "app.workers.tasks.ingest_document"
        assert len(args) == 2

    monkeypatch.setattr(celery_app, "send_task", enqueue_task)
    app.dependency_overrides[documents_api.get_storage] = lambda: storage

    try:
        with TestClient(app) as client:
            upload_response = client.post(
                f"/api/v1/workspaces/{workspace_id}/documents",
                files={"file": ("recovery-test.pdf", create_pdf(), "application/pdf")},
            )
            assert upload_response.status_code == 200, upload_response.text
            uploaded_document_id = uuid.UUID(upload_response.json()["id"])

            def seed_leftover_chunk() -> None:
                async def add_chunk() -> None:
                    async with AsyncSessionLocal() as session:
                        session.add(
                            DocumentChunk(
                                document_id=uploaded_document_id,
                                workspace_id=workspace_id,
                                chunk_index=0,
                                content="stale chunk from an interrupted prior attempt",
                                token_count=9,
                                page_start=1,
                                page_end=1,
                                char_start=0,
                                char_end=49,
                                section_path=None,
                                bounding_boxes=None,
                                chunking_strategy="fixed",
                                chunking_version="1",
                            )
                        )
                        await session.commit()

                run_database_operation(add_chunk())

            seed_leftover_chunk()

            normal_parser = parser_module.PyMuPdfParser.parse

            def permanent_failure(_self, _data: bytes):
                assert isinstance(_self, parser_module.PyMuPdfParser)
                assert _data.startswith(b"%PDF-")
                raise PermanentParsingError("Controlled parser failure for recovery test")

            monkeypatch.setattr(parser_module.PyMuPdfParser, "parse", permanent_failure)
            failed_result = ingest_document.apply(
                args=[str(uploaded_document_id), str(workspace_id)]
            ).get()

            failed_status_response = client.get(
                f"/api/v1/documents/{uploaded_document_id}/status"
            )
            failed_status = failed_status_response.json()
            assert failed_result["status"] == "failed"
            assert failed_status_response.status_code == 200
            assert failed_status["processing_status"] == "failed"
            assert "Controlled parser failure" in failed_status["processing_error"]
            assert failed_status["chunk_count"] == 1

            monkeypatch.setattr(parser_module.PyMuPdfParser, "parse", normal_parser)
            reprocess_response = client.post(
                f"/api/v1/documents/{uploaded_document_id}/reprocess"
            )
            assert reprocess_response.status_code == 200, reprocess_response.text
            assert reprocess_response.json()["processing_status"] == "queued"

            after_reprocess = client.get(
                f"/api/v1/documents/{uploaded_document_id}/status"
            ).json()
            assert after_reprocess["chunk_count"] == 0

            completed_result = ingest_document.apply(
                args=[str(uploaded_document_id), str(workspace_id)]
            ).get()
            completed_status = client.get(
                f"/api/v1/documents/{uploaded_document_id}/status"
            ).json()
            assert completed_result["status"] == "completed"
            assert completed_status["processing_status"] == "completed"
            assert completed_status["page_count"] == 1
            assert completed_status["chunk_count"] == 1

            repeated_result = ingest_document.apply(
                args=[str(uploaded_document_id), str(workspace_id)]
            ).get()
            repeated_status = client.get(
                f"/api/v1/documents/{uploaded_document_id}/status"
            ).json()
            assert repeated_result["status"] == "completed"
            assert repeated_status["chunk_count"] == 1

            async def read_chunks() -> list[DocumentChunk]:
                from sqlalchemy import select

                async with AsyncSessionLocal() as session:
                    result = await session.scalars(
                        select(DocumentChunk).where(
                            DocumentChunk.document_id == uploaded_document_id
                        )
                    )
                    return list(result.all())

            chunks = run_database_operation(read_chunks())
            assert len(chunks) == 1
            assert "controlled document ingestion recovery test" in chunks[0].content.lower()
    finally:
        app.dependency_overrides.pop(documents_api.get_storage, None)
        if uploaded_document_id is not None:
            with TestClient(app) as cleanup_client:
                cleanup_client.delete(f"/api/v1/documents/{uploaded_document_id}")

        async def cleanup_workspace() -> None:
            async with AsyncSessionLocal() as session:
                await session.execute(delete(Workspace).where(Workspace.id == workspace_id))
                await session.execute(delete(User).where(User.id == user_id))
                await session.commit()

        run_database_operation(cleanup_workspace())
