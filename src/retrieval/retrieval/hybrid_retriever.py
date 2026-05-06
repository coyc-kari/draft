"""Hybrid retriever combining dense and sparse results."""

from __future__ import annotations

from src.retrieval.base import BaseRetriever, RetrievalResult


class HybridRetriever(BaseRetriever):
    def __init__(self, dense_retriever, sparse_retriever, rrf_k: int = 60):
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k

    def retrieve(self, query: str, limit: int = 10) -> list[RetrievalResult]:
        dense = self.dense_retriever.retrieve(query, limit=limit)
        sparse = self.sparse_retriever.retrieve(query, limit=limit)
        return self._rrf_fuse(dense, sparse, limit=limit)

    def _rrf_fuse(
        self,
        dense: list[RetrievalResult],
        sparse: list[RetrievalResult],
        limit: int,
    ) -> list[RetrievalResult]:
        by_chunk: dict[str, RetrievalResult] = {}
        scores: dict[str, float] = {}

        for items in (dense, sparse):
            for rank, item in enumerate(items, start=1):
                cid = item.chunk_id
                if cid not in by_chunk:
                    by_chunk[cid] = item
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        fused = []
        for cid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            item = by_chunk[cid]
            item.original_score = item.score
            item.score = score
            fused.append(item)
            if len(fused) >= limit:
                break
        return fused
