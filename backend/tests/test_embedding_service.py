import sys
from types import ModuleType

import numpy as np
import pytest

from app.core.config import Settings
from app.core.exceptions import EmbeddingError
from app.services.embeddings import service as embedding_service
from app.services.embeddings.service import EmbeddingService, MODEL_QUERY_INSTRUCTION


class FakeEncoder:
    def __init__(self) -> None:
        self.prompts: dict[str, str] = {}
        self.document_calls: list[tuple[list[str], dict]] = []
        self.query_calls: list[tuple[list[str], dict]] = []
        self.output = np.tile(
            np.asarray([[1.0] + [0.0] * 383], dtype=np.float32),
            (1, 1),
        )

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode_document(self, sentences: list[str], **kwargs) -> np.ndarray:
        self.document_calls.append((sentences, kwargs))
        return np.tile(self.output, (len(sentences), 1))

    def encode_query(self, sentences: list[str], **kwargs) -> np.ndarray:
        self.query_calls.append((sentences, kwargs))
        return self.output


@pytest.fixture
def fake_encoder(monkeypatch):
    encoder = FakeEncoder()
    module = ModuleType("sentence_transformers")
    construction_calls: list[tuple[str, dict]] = []

    def create_model(model_name: str, **kwargs):
        construction_calls.append((model_name, kwargs))
        return encoder

    module.SentenceTransformer = create_model
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    embedding_service.clear_model_cache()
    yield encoder, construction_calls
    embedding_service.clear_model_cache()


def settings() -> Settings:
    return Settings(
        _env_file=None,
        embedding_model_name="BAAI/bge-small-en-v1.5",
        embedding_model_revision="9b09f79fe618f3969e13e52f12c01de64145ebc0",
        embedding_dimensions=384,
        embedding_device="cpu",
        embedding_batch_size=4,
        embedding_normalize=True,
        embedding_preprocessing_version="bge-query-instruction-v1",
    )


def test_encodes_document_without_query_prompt_and_normalizes(fake_encoder) -> None:
    encoder, construction_calls = fake_encoder
    service = EmbeddingService(settings())

    vectors = service.encode_documents(["document passage"])

    assert len(vectors) == 1
    assert len(vectors[0]) == 384
    assert encoder.document_calls[0][0] == ["document passage"]
    assert encoder.document_calls[0][1]["normalize_embeddings"] is True
    assert construction_calls[0][1]["revision"] == service.identity.model_revision
    assert construction_calls[0][1]["device"] == "cpu"


def test_encodes_query_with_instruction_exactly_once(fake_encoder) -> None:
    encoder, _ = fake_encoder
    service = EmbeddingService(settings())

    vector = service.encode_query("find a relevant passage")

    assert len(vector) == 384
    args = encoder.query_calls[0][1]
    assert args["prompt"] == MODEL_QUERY_INSTRUCTION
    assert encoder.query_calls[0][0] == ["find a relevant passage"]


def test_model_is_cached_per_identity_and_device(fake_encoder) -> None:
    encoder, construction_calls = fake_encoder
    service = EmbeddingService(settings())

    assert service.model is encoder
    assert service.model is encoder
    assert len(construction_calls) == 1


def test_model_configured_query_prompt_is_not_added_twice(fake_encoder) -> None:
    encoder, _ = fake_encoder
    encoder.prompts["query"] = MODEL_QUERY_INSTRUCTION

    EmbeddingService(settings()).encode_query("query text")

    assert "prompt" not in encoder.query_calls[0][1]


def test_invalid_embedding_dimensions_are_rejected(fake_encoder) -> None:
    encoder, _ = fake_encoder
    encoder.output = np.zeros((1, 12), dtype=np.float32)

    with pytest.raises(EmbeddingError, match="invalid shape"):
        EmbeddingService(settings()).encode_query("query")


def test_non_normalized_output_is_rejected(fake_encoder) -> None:
    encoder, _ = fake_encoder
    encoder.output = np.full((1, 384), 0.1, dtype=np.float32)

    with pytest.raises(EmbeddingError, match="non-normalized"):
        EmbeddingService(settings()).encode_query("query")


def test_empty_query_is_rejected_without_model_load(fake_encoder) -> None:
    encoder, construction_calls = fake_encoder

    with pytest.raises(ValueError, match="must not be empty"):
        EmbeddingService(settings()).encode_query("  ")

    assert construction_calls == []
    assert encoder.query_calls == []
