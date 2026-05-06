"""Dense retriever over Qdrant."""

from __future__ import annotations

from src.retrieval.base import BaseRetriever, RetrievalResult


class DenseRetriever(BaseRetriever):
    def __init__(self, embedder, qdrant_client):
        self.embedder = embedder
        self.qdrant = qdrant_client

    def retrieve(self, query: str, limit: int = 10) -> list[RetrievalResult]:
        vector = self.embedder.embed_query(query)
        hits = self.qdrant.search(vector, limit=limit)
        results: list[RetrievalResult] = []
        for rank, hit in enumerate(hits, start=1):
            payload = hit.get("payload", {}) or {}
            results.append(
                RetrievalResult(
                    chunk_id=payload.get("chunk_id", hit.get("id", "")),
                    text=payload.get("text", ""),
                    score=float(hit.get("score", 0.0)),
                    source_id=payload.get("source_id", ""),
                    parent_chunk_id=payload.get("parent_chunk_id"),
                    rank=rank,
                    metadata=payload,
                )
            )
        return results
