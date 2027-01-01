
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Evident"
    environment: str = "development"
    database_url: str = Field(
        default="postgresql+asyncpg://evident:evident_dev_password@localhost:5433/evident"
    )
    redis_url: str = "redis://localhost:6379/0"
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "evident"
    minio_secret_key: str = "evident_dev_password"
    minio_bucket: str = "evident-documents"
    minio_secure: bool = False
    max_upload_size_bytes: int = 50 * 1024 * 1024
    fixed_chunk_size_tokens: int = 512
    fixed_chunk_overlap_tokens: int = 64
    chunking_strategy: str = "fixed"
    chunking_version: str = "1"
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_model_revision: str = "9b09f79fe618f3969e13e52f12c01de64145ebc0"
    embedding_dimensions: int = 384
    embedding_device: str = "cpu"
    embedding_batch_size: int = 32
    embedding_normalize: bool = True
    embedding_preprocessing_version: str = "bge-query-instruction-v1"
    fts_language: str = "english"
    rrf_constant: int = Field(default=60, ge=1, le=1000)
    semantic_candidate_count: int = Field(default=30, ge=1, le=200)
    keyword_candidate_count: int = Field(default=30, ge=1, le=200)
    fused_candidate_count: int = Field(default=30, ge=1, le=200)
    rerank_candidate_count: int = Field(default=20, ge=1, le=100)
    reranker_model_name: str = "BAAI/bge-reranker-base"
    reranker_model_revision: str = "2cfc18c9415c912f9d8155881c133215df768a70"
    reranker_device: str = "cpu"
    reranker_batch_size: int = Field(default=16, ge=1, le=128)
    reranker_enabled: bool = True
    cors_origins: str = "http://localhost:3000"
    gemini_api_key: str = ""
    gemini_model_name: str = Field(default="gemini-3.8-flash", min_length=1)
    gemini_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    gemini_max_output_tokens: int = Field(default=1024, ge=1, le=65536)
    gemini_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    generation_context_token_budget: int = Field(default=6000, ge=1, le=32000)

    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
