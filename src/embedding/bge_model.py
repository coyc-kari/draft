"""BGE-M3 embedding model wrapper (BAAI/bge-m3, 1024-dim).

Prefers the FlagEmbedding library for full BGE-M3 support; falls back to
sentence-transformers if FlagEmbedding is not installed.  Only dense vectors
are used (no sparse / ColBERT outputs).
"""

from __future__ import annotations

from loguru import logger

from src.embedding.base import BaseEmbedder

_MODEL_NAME = "BAAI/bge-m3"
_DIMENSION = 1024
_MAX_LENGTH = 512


class BGEEmbedder(BaseEmbedder):
    """Dense-only BGE-M3 embedder.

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
        batch_size: int = 16,
        normalize: bool = True,
    ) -> None:
        self._device = device
        self._batch_size = batch_size
        self._normalize = normalize
        self._model = None
        self._backend: str = "unknown"  # "flag" | "st"

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from FlagEmbedding import FlagModel  # type: ignore

            logger.info("Loading BGE-M3 via FlagEmbedding …")
            kwargs: dict = {"model_name_or_path": _MODEL_NAME, "use_fp16": False}
            if self._device is not None:
                kwargs["device"] = self._device
            self._model = FlagModel(**kwargs)
            self._backend = "flag"
            logger.info("BGE-M3 loaded via FlagEmbedding (dim={}).", _DIMENSION)
        except ImportError:
            logger.warning(
                "FlagEmbedding not available — falling back to sentence-transformers for BGE-M3."
            )
            from sentence_transformers import SentenceTransformer  # type: ignore

            st_kwargs: dict = {"model_name_or_path": _MODEL_NAME}
            if self._device is not None:
                st_kwargs["device"] = self._device
            self._model = SentenceTransformer(**st_kwargs)
            self._backend = "st"
            logger.info("BGE-M3 loaded via sentence-transformers (dim={}).", _DIMENSION)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        self._load()
        if self._backend == "flag":
            result = self._model.encode(
                texts,
                batch_size=self._batch_size,
                max_length=_MAX_LENGTH,
            )
            # FlagModel returns a dict; dense_vecs is a numpy array
            vecs = result["dense_vecs"]
            return [v.tolist() for v in vecs]
        else:
            # sentence-transformers fallback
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
