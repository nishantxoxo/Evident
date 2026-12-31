from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, cast

import numpy as np

from app.core.config import Settings, get_settings
from app.core.exceptions import EmbeddingError


MODEL_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class EmbeddingIdentity:
    model_name: str
    model_revision: str
    dimensions: int
    preprocessing_version: str
    normalization_config: str


def get_embedding_identity(settings: Settings | None = None) -> EmbeddingIdentity:
    config = settings or get_settings()
    if config.embedding_dimensions != 384:
        raise ValueError("BAAI/bge-small-en-v1.5 requires 384-dimensional embeddings")
    return EmbeddingIdentity(
        model_name=config.embedding_model_name,
        model_revision=config.embedding_model_revision,
        dimensions=config.embedding_dimensions,
        preprocessing_version=config.embedding_preprocessing_version,
        normalization_config="l2" if config.embedding_normalize else "none",
    )


class SentenceEncoder(Protocol):
    prompts: dict[str, str]

    def get_sentence_embedding_dimension(self) -> int:
        ...

    def encode_document(self, sentences: list[str], **kwargs) -> np.ndarray:
        ...

    def encode_query(self, sentences: list[str], **kwargs) -> np.ndarray:
        ...


@lru_cache(maxsize=2)
def _load_model(model_name: str, revision: str, device: str) -> SentenceEncoder:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            model_name,
            revision=revision,
            device=device,
        )
    except Exception as exc:
        raise EmbeddingError(
            f"Unable to load embedding model {model_name} at revision {revision}"
        ) from exc
    return cast(SentenceEncoder, model)


class EmbeddingService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.identity = get_embedding_identity(self.settings)

    @property
    def model(self) -> SentenceEncoder:
        model = _load_model(
            self.identity.model_name,
            self.identity.model_revision,
            self.settings.embedding_device,
        )
        dimension = model.get_sentence_embedding_dimension()
        if dimension != self.identity.dimensions:
            raise EmbeddingError(
                f"Model returned dimension {dimension}; expected {self.identity.dimensions}"
            )
        return model

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self.model
        if model.prompts.get("document"):
            raise EmbeddingError(
                "Pinned BGE configuration unexpectedly defines a document prompt"
            )
        try:
            vectors = model.encode_document(
                texts,
                batch_size=self.settings.embedding_batch_size,
                normalize_embeddings=self.settings.embedding_normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Document embedding inference failed") from exc
        return self._validate_vectors(vectors, len(texts))

    def encode_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("Search query must not be empty")
        model = self.model
        configured_prompt = model.prompts.get("query")
        if configured_prompt and configured_prompt != MODEL_QUERY_INSTRUCTION:
            raise EmbeddingError(
                "Pinned BGE configuration contains an incompatible query prompt"
            )

        kwargs: dict[str, object] = {
            "normalize_embeddings": self.settings.embedding_normalize,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
        if not configured_prompt:
            kwargs["prompt"] = MODEL_QUERY_INSTRUCTION

        try:
            vectors = model.encode_query([query], **kwargs)
        except Exception as exc:
            raise EmbeddingError("Query embedding inference failed") from exc
        return self._validate_vectors(vectors, 1)[0]

    def _validate_vectors(self, vectors: np.ndarray, expected_count: int) -> list[list[float]]:
        values = np.asarray(vectors, dtype=np.float32)
        if values.shape != (expected_count, self.identity.dimensions):
            raise EmbeddingError(
                "Embedding model returned an invalid shape "
                f"{values.shape}; expected ({expected_count}, {self.identity.dimensions})"
            )
        if not np.isfinite(values).all():
            raise EmbeddingError("Embedding model returned non-finite values")
        if self.settings.embedding_normalize:
            norms = np.linalg.norm(values, axis=1)
            if not np.allclose(norms, 1.0, atol=1e-4):
                raise EmbeddingError("Embedding model returned non-normalized vectors")
        return values.tolist()


def clear_model_cache() -> None:
    _load_model.cache_clear()
