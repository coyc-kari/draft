from .base import BaseChunker


def create_chunker(config: dict) -> BaseChunker:
    """
    Создаёт чанкер из словаря конфигурации.

    Ожидаемая структура (повторяет chunking.yaml):
      strategy: recursive | fixed_size | semantic | parent_child | late
      recursive:    {chunk_size, overlap, separators}
      fixed_size:   {chunk_size, overlap}
      semantic:     {threshold, min_chunk_size, max_chunk_size, model}
      parent_child: {parent_size, child_size, parent_overlap, child_overlap}
      late_chunking: {model, max_tokens}
    """
    strategy = config.get("strategy", "recursive")

    if strategy == "fixed_size":
        from .fixed_size import FixedSizeChunker
        cfg = config.get("fixed_size", {})
        return FixedSizeChunker(
            chunk_size=cfg.get("chunk_size", 1000),
            overlap=cfg.get("overlap", 100),
        )

    if strategy == "recursive":
        from .recursive import RecursiveChunker
        cfg = config.get("recursive", {})
        return RecursiveChunker(
            chunk_size=cfg.get("chunk_size", 1000),
            overlap=cfg.get("overlap", 100),
            separators=cfg.get("separators"),
        )

    if strategy == "semantic":
        from .semantic import SemanticChunker
        cfg = config.get("semantic", {})
        return SemanticChunker(
            threshold=cfg.get("threshold", 0.3),
            min_chunk_size=cfg.get("min_chunk_size", 100),
            max_chunk_size=cfg.get("max_chunk_size"),
            model=cfg.get("model"),
        )

    if strategy == "parent_child":
        from .parent_child import ParentChildChunker
        cfg = config.get("parent_child", {})
        return ParentChildChunker(
            parent_size=cfg.get("parent_size", 1000),
            child_size=cfg.get("child_size", 250),
            parent_overlap=cfg.get("parent_overlap", 100),
            child_overlap=cfg.get("child_overlap", 25),
        )

    if strategy in ("late", "late_chunking"):
        from .late_chunking import LateChunkingChunker
        cfg = config.get("late_chunking", {})
        return LateChunkingChunker(
            model=cfg.get("model", "jinaai/jina-embeddings-v2-base-en"),
            max_tokens=cfg.get("max_tokens", 8192),
            chunk_size=cfg.get("chunk_size", 512),
            allow_fallback=cfg.get("allow_fallback", True),
        )

    raise ValueError(
        f"Неизвестная стратегия чанкинга '{strategy}'. "
        "Допустимые значения: fixed_size, recursive, semantic, parent_child, late"
    )
