"""GTE multilingual base embedding model wrapper (Alibaba-NLP/gte-multilingual-base, 768-dim).

Uses sentence-transformers.  No special query/passage prefix is required.
"""

from __future__ import annotations

from loguru import logger

from src.embedding.base import BaseEmbedder

_MODEL_NAME = "Alibaba-NLP/gte-multilingual-base"
_DIMENSION = 768


class GTEEmbedder(BaseEmbedder):
    """sentence-transformers wrapper for GTE-Multilingual-Base.

    Parameters
    ----------
    device:
        PyTorch device string.  *None* lets the library choose.
    batch_size:
        Texts per forward pass.
    normalize:
        L2-normalise output vectors (recommended for cosine similarity).
    """

    def __init__(
        self,
        device: str | None = None,
        batch_size: int = 32,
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

        logger.info("Loading GTE model '{}' …", _MODEL_NAME)
        kwargs: dict = {"model_name_or_path": _MODEL_NAME}
        if self._device is not None:
            kwargs["device"] = self._device
        self._model = SentenceTransformer(**kwargs)
        logger.info("GTE model loaded (dim={}).", _DIMENSION)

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
