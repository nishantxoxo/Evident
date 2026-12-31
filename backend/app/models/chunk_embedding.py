import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.config import get_settings
from app.db.base import Base
from app.models.base import TimestampMixin, UUIDMixin


_embedding_dimensions = get_settings().embedding_dimensions


class ChunkEmbedding(UUIDMixin, TimestampMixin, Base):
    __tablename__ = "chunk_embeddings"

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("document_chunks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String(200), nullable=False)
    model_revision: Mapped[str] = mapped_column(String(64), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    preprocessing_version: Mapped[str] = mapped_column(String(100), nullable=False)
    normalization_config: Mapped[str] = mapped_column(String(32), nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(_embedding_dimensions),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    processing_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    chunk: Mapped["DocumentChunk"] = relationship()

    __table_args__ = (
        UniqueConstraint(
            "chunk_id",
            "model_name",
            "model_revision",
            "preprocessing_version",
            "normalization_config",
            name="uq_chunk_embedding_identity",
        ),
        Index(
            "ix_chunk_embeddings_identity_status",
            "model_name",
            "model_revision",
            "dimensions",
            "preprocessing_version",
            "normalization_config",
            "status",
        ),
        Index(
            "ix_chunk_embeddings_hnsw_cosine",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
