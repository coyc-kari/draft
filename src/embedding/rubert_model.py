"""RuBERT embedding model wrapper (DeepPavlov/rubert-base-cased, 768-dim).

Uses Hugging Face ``transformers`` directly (AutoTokenizer + AutoModel) with
mean-pooling of the last hidden state.  No sentence-transformers dependency.
"""

from __future__ import annotations

import torch
from loguru import logger

from src.embedding.base import BaseEmbedder

_MODEL_NAME = "DeepPavlov/rubert-base-cased"
_DIMENSION = 768
_MAX_LENGTH = 512


def _mean_pool(last_hidden: "torch.Tensor", attention_mask: "torch.Tensor") -> "torch.Tensor":
    """Compute attention-mask-weighted mean of token embeddings."""
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


class RuBERTEmbedder(BaseEmbedder):
    """Direct-transformers wrapper for DeepPavlov/rubert-base-cased.

    Parameters
    ----------
    device:
        PyTorch device string, e.g. ``"cpu"`` or ``"cuda"``.  Defaults to
        ``"cuda"`` when a GPU is available, otherwise ``"cpu"``.
    batch_size:
        Texts per forward pass.
    normalize:
        L2-normalise output vectors.
    """

    def __init__(
        self,
        device: str | None = None,
        batch_size: int = 32,
        normalize: bool = True,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        self._batch_size = batch_size
        self._normalize = normalize
        self._tokenizer = None
        self._model = None  # lazy load

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer  # type: ignore

        logger.info("Loading RuBERT model '{}' on device='{}' …", _MODEL_NAME, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
        self._model = AutoModel.from_pretrained(_MODEL_NAME)
        self._model.eval()
        self._model.to(self._device)
        logger.info("RuBERT model loaded (dim={}).", _DIMENSION)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        self._load()
        all_vecs: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=_MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {k: v.to(self._device) for k, v in encoded.items()}
            with torch.no_grad():
                output = self._model(**encoded)
            pooled = _mean_pool(output.last_hidden_state, encoded["attention_mask"])
            if self._normalize:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_vecs.extend(pooled.cpu().tolist())
        return all_vecs

    # ------------------------------------------------------------------
    # BaseEmbedder interface
    # ------------------------------------------------------------------

    def embed(self, text: str) -> list[float]:
        return self._encode([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def get_dimension(self) -> int:
        return _DIMENSION
