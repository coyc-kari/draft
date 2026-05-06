"""E5 multilingual embedding model wrapper (intfloat/multilingual-e5-base, 768-dim).

Passages are prefixed with "passage: " and queries with "query: " as required
by the E5 training recipe.  Uses sentence-transformers under the hood.
"""

from __future__ import annotations

from loguru import logger

from src.embedding.base import BaseEmbedder

_MODEL_NAME = "intfloat/multilingual-e5-base"
_DIMENSION = 768
_PASSAGE_PREFIX = "passage: "
_QUERY_PREFIX = "query: "


class E5Embedder(BaseEmbedder):
    """Sentence-transformers wrapper for multilingual-E5-base.

    Parameters
    ----------
    device:
        PyTorch device string, e.g. ``"cpu"`` or ``"cuda"``.  When *None* the
        sentence-transformers library picks the best available device.
    batch_size:
        Number of texts to encode per forward pass.
    normalize:
        Whether to L2-normalise the output vectors (recommended for cosine
        similarity search).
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

    def _load(self):
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer  # type: ignore

        logger.info("Loading E5 model '{}' …", _MODEL_NAME)
        kwargs: dict = {"model_name_or_path": _MODEL_NAME}
        if self._device is not None:
            kwargs["device"] = self._device
        self._model = SentenceTransformer(**kwargs)
        logger.info("E5 model loaded (dim={}).", _DIMENSION)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        self._load()
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vectors]

    # ------------------------------------------------------------------
    # BaseEmbedder interface
    # ------------------------------------------------------------------

    def embed(self, text: str) -> list[float]:
        """Embed a single passage (adds 'passage: ' prefix)."""
        return self._encode([_PASSAGE_PREFIX + text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of passages (adds 'passage: ' prefix to each)."""
        prefixed = [_PASSAGE_PREFIX + t for t in texts]
        return self._encode(prefixed)

    def embed_query(self, query: str) -> list[float]:
        """Embed a query (adds 'query: ' prefix)."""
        return self._encode([_QUERY_PREFIX + query])[0]

    def get_dimension(self) -> int:
        return _DIMENSION
