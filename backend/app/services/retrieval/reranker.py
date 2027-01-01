from functools import lru_cache
from typing import Protocol

import numpy as np

from app.core.config import Settings
from app.core.exceptions import EvidentError


class RerankerError(EvidentError):
    pass


class CrossEncoderProtocol(Protocol):
    def predict(self, sentences: list[tuple[str, str]], **kwargs) -> np.ndarray:
        ...


@lru_cache(maxsize=2)
def _load_reranker(model_name: str, revision: str, device: str) -> CrossEncoderProtocol:
    try:
        import torch
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(
            model_name,
            revision=revision,
            device=device,
            activation_fn=torch.nn.Identity(),
        )
        return model
    except Exception as exc:
        raise RerankerError(
            f"Unable to load reranker {model_name} at revision {revision}"
        ) from exc


class RerankerService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def model(self) -> CrossEncoderProtocol:
        return _load_reranker(
            self.settings.reranker_model_name,
            self.settings.reranker_model_revision,
            self.settings.reranker_device,
        )

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not query.strip():
            raise RerankerError("Reranker query must not be empty")
        if not passages:
            return []

        pairs = [(query, passage) for passage in passages]
        try:
            scores = self.model.predict(
                pairs,
                batch_size=self.settings.reranker_batch_size,
                show_progress_bar=False,
                apply_softmax=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise RerankerError("Cross-encoder reranking inference failed") from exc

        values = np.asarray(scores, dtype=np.float64)
        if values.shape != (len(pairs),):
            raise RerankerError(
                f"Reranker returned invalid shape {values.shape}; "
                f"expected ({len(pairs)},)"
            )
        if not np.isfinite(values).all():
            raise RerankerError("Reranker returned non-finite scores")
        return values.tolist()


def clear_reranker_cache() -> None:
    _load_reranker.cache_clear()
