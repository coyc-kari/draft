"""Factory for retrieval stage implementations."""

from __future__ import annotations

from src.retrieval.retrieval.dense_retriever import DenseRetriever
from src.retrieval.retrieval.sparse_retriever import SparseRetriever
from src.retrieval.retrieval.hybrid_retriever import HybridRetriever


def create_retriever(config: dict, embedder, qdrant_client):
    retrieval_cfg = config.get("retrieval", config)
    mode = retrieval_cfg.get("mode", "hybrid")
    dense = DenseRetriever(embedder, qdrant_client)
    sparse = SparseRetriever(qdrant_client)

    if mode == "dense":
        return dense
    if mode == "sparse":
        return sparse
    if mode == "hybrid":
        return HybridRetriever(dense, sparse, rrf_k=int(retrieval_cfg.get("rrf_k", 60)))
    raise ValueError(f"Unsupported retrieval mode: {mode}")
