"""Factory function for creating embedding model instances from a config dict."""

from __future__ import annotations

from src.embedding.base import BaseEmbedder

# Mapping from config key to (module, class) for lazy imports
_REGISTRY: dict[str, tuple[str, str]] = {
    "e5":       ("src.embedding.e5_model",       "E5Embedder"),
    "bge":      ("src.embedding.bge_model",      "BGEEmbedder"),
    "gte":      ("src.embedding.gte_model",      "GTEEmbedder"),
    "distiluse": ("src.embedding.distiluse_model", "DistilUSEEmbedder"),
    "rubert":   ("src.embedding.rubert_model",   "RuBERTEmbedder"),
}


def create_embedder(config: dict) -> BaseEmbedder:
    """Instantiate an embedder from a config dict.

    Config keys
    -----------
    model : str
        One of ``e5``, ``bge``, ``gte``, ``distiluse``, ``rubert``.
    device : str | None
        PyTorch device (``"cpu"``, ``"cuda"``, …).  *None* = auto.
    batch_size : int
        Texts per forward pass (default varies per model).
    normalize : bool
        L2-normalise output vectors (default ``True``).

    Raises
    ------
    ValueError
        If ``model`` is not a known key.
    """
    model_key = config.get("model", "e5").lower()
    if model_key not in _REGISTRY:
        raise ValueError(
            f"Unknown embedding model '{model_key}'. "
            f"Valid options: {', '.join(_REGISTRY)}"
        )

    module_path, class_name = _REGISTRY[model_key]
    import importlib
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)

    # Collect common constructor kwargs; unknown keys are silently ignored so
    # that callers can pass the entire pipeline config section safely.
    kwargs: dict = {}
    if "device" in config:
        kwargs["device"] = config["device"]
    if "batch_size" in config:
        kwargs["batch_size"] = int(config["batch_size"])
    if "normalize" in config:
        kwargs["normalize"] = bool(config["normalize"])

    return cls(**kwargs)
