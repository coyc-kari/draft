"""DistilUSE multilingual embedding model wrapper.

Model: sentence-transformers/distiluse-base-multilingual-cased-v2 (512-dim).
Uses sentence-transformers.  No special query/passage prefix required.
"""

from __future__ import annotations

from loguru import logger

from src.embedding.base import BaseEmbedder

_MODEL_NAME = "sentence-transformers/distiluse-base-multilingual-cased-v2"
_DIMENSION = 512


class DistilUSEEmbedder(BaseEmbedder):
    """sentence-transformers wrapper for DistilUSE-base-multilingual-cased-v2.

    Parameters
    ----------
    device:
        PyTorch device string.  *None* lets the library choose.
    batch_size:
        Texts per forward pass.
    normalize:
        L2-normalise output vectors.
    """

    def __init__(
        self,
        device: str | None = None,
        batch_size: int = 64,
        normalize: bool = True,
    ) -> None:
        self._device = device
        self._batch_size = batch_size
        self._normalize = normalize
        self._model = None  # lazy load

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer  # type: ignore

        logger.info("Loading DistilUSE model '{}' …", _MODEL_NAME)
        kwargs: dict = {"model_name_or_path": _MODEL_NAME}
        if self._device is not None:
            kwargs["device"] = self._device
        self._model = SentenceTransformer(**kwargs)
        logger.info("DistilUSE model loaded (dim={}).", _DIMENSION)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        self._load()
        vecs = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vecs]

    # ------------------------------------------------------------------
    # BaseEmbedder interface
    # ------------------------------------------------------------------

    def embed(self, text: str) -> list[float]:
        return self._encode([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def get_dimension(self) -> int:
        return _DIMENSION
