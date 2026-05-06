"""Builds/updates vector index for a source."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from loguru import logger

from src.chunking.factory import create_chunker
from src.chunking.base import Chunk
from src.storage.db_client import get_session
from src.storage import chunks_repo, sources_repo


@dataclass
class BuildResult:
    source_id: str
    chunks_count: int
    parents_count: int = 0


class IndexBuilder:
    """Hash-check -> chunk -> embed -> upsert."""

    def __init__(self, embedder, qdrant_client, postgres_client, chunking_config: dict):
        self.embedder = embedder
        self.qdrant = qdrant_client
        self.pg = postgres_client
        self.chunking_config = chunking_config or {}

    def build_source(self, source_id: str, text: str, metadata: dict | None = None) -> int:
        metadata = metadata or {}
        content_hash = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()

        with get_session() as session:
            source = sources_repo.get_by_id(session, source_id)
            if source and source.content_hash == content_hash and source.status == "indexed":
                logger.info("Source {} unchanged, skipping reindex", source_id)
                return source.chunk_count or 0

        page = SimpleNamespace(text=text, metadata=metadata)
        chunker = create_chunker(self.chunking_config)
        if hasattr(chunker, "split_parent") and hasattr(chunker, "split_child"):
            parent_chunks = chunker.split_parent(page)
            child_or_single_chunks = chunker.split_child(page)
        elif hasattr(chunker, "split_with_parents"):
            parent_chunks, child_or_single_chunks = chunker.split_with_parents(page)
        else:
            chunks: list[Chunk] = chunker.split(page)
            parent_chunks = [c for c in chunks if c.chunk_type == "parent"]
            child_or_single_chunks = [c for c in chunks if c.chunk_type in ("child", "single")]
            if not child_or_single_chunks:
                child_or_single_chunks = chunks

        vectors = self.embedder.embed_batch([c.text for c in child_or_single_chunks])
        points: list[dict[str, Any]] = []
        for chunk, vector in zip(child_or_single_chunks, vectors):
            payload = dict(chunk.metadata)
            payload.update(
                {
                    "chunk_id": chunk.chunk_id,
                    "parent_chunk_id": chunk.parent_id,
                    "source_id": source_id,
                    "text": chunk.text,
                }
            )
            points.append({"id": chunk.chunk_id, "vector": vector, "payload": payload})

        self.qdrant.delete_by_source(source_id)
        self.qdrant.upsert(points)

        with self.pg.session() as session:
            if parent_chunks:
                parent_rows = []
                for p in parent_chunks:
                    parent_rows.append(
                        {
                            "text": p.text,
                            "chunk_index": p.index,
                            "chunk_total": p.total,
                            "metadata": p.metadata,
                        }
                    )
                self.pg.replace_parent_chunks(session, source_id, parent_rows)
            else:
                chunks_repo.delete_by_source(session, source_id)

            self.pg.mark_source_indexed(
                session,
                source_id,
                chunk_count=len(child_or_single_chunks),
                content_hash=content_hash,
            )
        return len(child_or_single_chunks)

    def build_all_pending(self) -> dict[str, int]:
        processed = 0
        total_chunks = 0
        with get_session() as session:
            pending = sources_repo.list_all(session, status="pending", limit=10_000)

        for source in pending:
            with get_session() as session:
                source_chunks = chunks_repo.get_by_source(session, source.id)
                if source_chunks:
                    text = "\n\n".join(c.text for c in source_chunks if c.text)
                else:
                    text = ""
                metadata = source.metadata_ or {}
            if not text:
                continue
            total_chunks += self.build_source(source.id, text, metadata)
            processed += 1

        return {"processed_sources": processed, "indexed_chunks": total_chunks}
