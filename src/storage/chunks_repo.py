"""CRUD-репозиторий для таблицы raw_chunks."""
from __future__ import annotations

from typing import Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from src.storage.models import RawChunk


def create(
    session: Session,
    *,
    source_id: str,
    text: str,
    chunk_type: str = "single",
    parent_chunk_id: Optional[str] = None,
    chunk_index: Optional[int] = None,
    chunk_total: Optional[int] = None,
    metadata: Optional[dict] = None,
) -> RawChunk:
    chunk = RawChunk(
        source_id=source_id,
        text=text,
        chunk_type=chunk_type,
        parent_chunk_id=parent_chunk_id,
        chunk_index=chunk_index,
        chunk_total=chunk_total,
        char_count=len(text),
        metadata_=metadata,
    )
    session.add(chunk)
    session.flush()
    return chunk


def bulk_create(session: Session, rows: list[dict]) -> list[RawChunk]:
    """Создать несколько чанков за один flush.

    Каждый элемент rows — словарь с теми же ключами что и create().
    """
    chunks = []
    for row in rows:
        text = row["text"]
        chunk = RawChunk(
            source_id=row["source_id"],
            text=text,
            chunk_type=row.get("chunk_type", "single"),
            parent_chunk_id=row.get("parent_chunk_id"),
            chunk_index=row.get("chunk_index"),
            chunk_total=row.get("chunk_total"),
            char_count=len(text),
            metadata_=row.get("metadata"),
        )
        session.add(chunk)
        chunks.append(chunk)
    session.flush()
    return chunks


def get_by_id(session: Session, chunk_id: str) -> Optional[RawChunk]:
    return session.get(RawChunk, chunk_id)


def get_by_source(
    session: Session,
    source_id: str,
    *,
    chunk_type: Optional[str] = None,
) -> list[RawChunk]:
    q = (
        select(RawChunk)
        .where(RawChunk.source_id == source_id)
        .order_by(RawChunk.chunk_index)
    )
    if chunk_type:
        q = q.where(RawChunk.chunk_type == chunk_type)
    return list(session.execute(q).scalars().all())


def get_parent(session: Session, child: RawChunk) -> Optional[RawChunk]:
    if child.parent_chunk_id is None:
        return None
    return session.get(RawChunk, child.parent_chunk_id)


def get_children(session: Session, parent_id: str) -> list[RawChunk]:
    return list(
        session.execute(
            select(RawChunk)
            .where(RawChunk.parent_chunk_id == parent_id)
            .order_by(RawChunk.chunk_index)
        ).scalars().all()
    )


def get_by_ids(session: Session, chunk_ids: list[str]) -> list[RawChunk]:
    if not chunk_ids:
        return []
    return list(
        session.execute(
            select(RawChunk).where(RawChunk.id.in_(chunk_ids))
        ).scalars().all()
    )


def delete_by_source(session: Session, source_id: str) -> int:
    result = session.execute(
        delete(RawChunk).where(RawChunk.source_id == source_id)
    )
    session.flush()
    return result.rowcount


def count_by_source(session: Session, source_id: str) -> int:
    result = session.execute(
        select(func.count(RawChunk.id)).where(RawChunk.source_id == source_id)
    )
    return result.scalar_one()
