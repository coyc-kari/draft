"""Fetch parent chunks for parent-child retrieval mode."""

from __future__ import annotations

from src.retrieval.base import RetrievalResult
from src.retrieval.post_retrieval.base import BasePostProcessor
from src.storage.db_client import get_session
from src.storage import chunks_repo


class ParentFetcher(BasePostProcessor):
    def process(self, query: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        parent_ids = [r.parent_chunk_id for r in results if r.parent_chunk_id]
        if not parent_ids:
            return results

        with get_session() as session:
            parents = chunks_repo.get_by_ids(session, [pid for pid in parent_ids if pid is not None])
        parent_text_by_id = {p.id: p.text for p in parents}

        updated: list[RetrievalResult] = []
        for item in results:
            if item.parent_chunk_id and item.parent_chunk_id in parent_text_by_id:
                item.text = parent_text_by_id[item.parent_chunk_id]
                item.chunk_type = "parent"
            updated.append(item)
        return updated
