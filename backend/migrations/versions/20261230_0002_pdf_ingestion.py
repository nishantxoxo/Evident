"""Add PDF ingestion and document chunks.

Revision ID: 20261230_0002
Revises: 20261229_0001
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "20261230_0002"
down_revision: Union[str, None] = "20261229_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("filename", sa.String(length=500), nullable=True))
    op.add_column("documents", sa.Column("content_hash", sa.String(length=64), nullable=True))
    op.add_column("documents", sa.Column("storage_key", sa.String(length=1000), nullable=True))
    op.add_column("documents", sa.Column("file_size", sa.BigInteger(), nullable=True))
    op.add_column("documents", sa.Column("mime_type", sa.String(length=100), nullable=True))
    op.add_column("documents", sa.Column("page_count", sa.Integer(), nullable=True))
    op.add_column("documents", sa.Column("processing_status", sa.String(length=50), nullable=True))
    op.add_column("documents", sa.Column("processing_error", sa.String(length=4000), nullable=True))
    op.add_column("documents", sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True))

    op.execute("""
        UPDATE documents
        SET
            filename = COALESCE(title, 'legacy-document.pdf'),
            content_hash = md5(id::text),
            storage_key = COALESCE(object_key, 'legacy/' || id::text),
            file_size = 0,
            mime_type = 'application/pdf',
            processing_status = CASE
                WHEN status = 'completed' THEN 'completed'
                WHEN status = 'failed' THEN 'failed'
                ELSE 'uploaded'
            END
        WHERE filename IS NULL
    """)

    op.alter_column("documents", "filename", nullable=False)
    op.alter_column("documents", "content_hash", nullable=False)
    op.alter_column("documents", "storage_key", nullable=False)
    op.alter_column("documents", "file_size", nullable=False)
    op.alter_column("documents", "mime_type", nullable=False)
    op.alter_column("documents", "processing_status", nullable=False)
    op.create_unique_constraint("uq_documents_workspace_hash", "documents", ["workspace_id", "content_hash"])
    op.create_unique_constraint("uq_documents_storage_key", "documents", ["storage_key"])
    op.create_index("ix_documents_content_hash", "documents", ["content_hash"])

    op.create_table(
        "document_chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("page_start", sa.Integer(), nullable=False),
        sa.Column("page_end", sa.Integer(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("section_path", sa.String(length=1000), nullable=True),
        sa.Column("bounding_boxes", postgresql.JSONB(), nullable=True),
        sa.Column("chunking_strategy", sa.String(length=100), nullable=False),
        sa.Column("chunking_version", sa.String(length=50), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_document_chunks_document_index"),
    )
    op.create_index("ix_document_chunks_document_id", "document_chunks", ["document_id"])
    op.create_index("ix_document_chunks_workspace_id", "document_chunks", ["workspace_id"])


def downgrade() -> None:
    op.drop_index("ix_document_chunks_workspace_id", table_name="document_chunks")
    op.drop_index("ix_document_chunks_document_id", table_name="document_chunks")
    op.drop_table("document_chunks")
    op.drop_index("ix_documents_content_hash", table_name="documents")
    op.drop_constraint("uq_documents_storage_key", "documents", type_="unique")
    op.drop_constraint("uq_documents_workspace_hash", "documents", type_="unique")
    op.drop_column("documents", "processed_at")
    op.drop_column("documents", "processing_error")
    op.drop_column("documents", "processing_status")
    op.drop_column("documents", "page_count")
    op.drop_column("documents", "mime_type")
    op.drop_column("documents", "file_size")
    op.drop_column("documents", "storage_key")
    op.drop_column("documents", "content_hash")
    op.drop_column("documents", "filename")
