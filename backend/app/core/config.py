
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
    cors_origins: str = "http://localhost:3000"
    gemini_api_key: str = ""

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
