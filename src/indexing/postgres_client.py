"""PostgreSQL helper client used by the indexing pipeline."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy.orm import Session

from src.storage.db_client import get_session
from src.storage import chunks_repo, sources_repo


class IndexingPostgresClient:
    """Small adapter around storage repositories for index builder."""

    @contextmanager
    def session(self) -> Iterator[Session]:
        with get_session() as session:
            yield session

    def replace_parent_chunks(self, session: Session, source_id: str, parents: list[dict]) -> int:
        chunks_repo.delete_by_source(session, source_id)
        if not parents:
            return 0
        rows = []
        for parent in parents:
            rows.append(
                {
                    "source_id": source_id,
                    "text": parent["text"],
                    "chunk_type": "parent",
                    "chunk_index": parent.get("chunk_index"),
                    "chunk_total": parent.get("chunk_total"),
                    "metadata": parent.get("metadata", {}),
                }
            )
        chunks_repo.bulk_create(session, rows)
        return len(rows)

    def mark_source_indexed(
        self,
        session: Session,
        source_id: str,
        *,
        chunk_count: int,
        content_hash: str | None = None,
    ) -> None:
        source = sources_repo.update_status(session, source_id, "indexed", chunk_count=chunk_count)
        if source is not None and content_hash:
            source.content_hash = content_hash
