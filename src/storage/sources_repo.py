"""CRUD-репозиторий для таблицы sources."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from src.storage.models import Source


def create(
    session: Session,
    *,
    source_type: str,
    url: Optional[str] = None,
    file_path: Optional[str] = None,
    title: Optional[str] = None,
    content_hash: Optional[str] = None,
    metadata: Optional[dict] = None,
) -> Source:
    source = Source(
        url=url,
        file_path=file_path,
        title=title,
        source_type=source_type,
        content_hash=content_hash,
        metadata_=metadata,
        status="pending",
    )
    session.add(source)
    session.flush()
    return source


def get_by_id(session: Session, source_id: str) -> Optional[Source]:
    return session.get(Source, source_id)


def get_by_url(session: Session, url: str) -> Optional[Source]:
    return session.execute(
        select(Source).where(Source.url == url)
    ).scalar_one_or_none()


def get_by_hash(session: Session, content_hash: str) -> Optional[Source]:
    return session.execute(
        select(Source).where(Source.content_hash == content_hash)
    ).scalar_one_or_none()


def list_all(
    session: Session,
    *,
    status: Optional[str] = None,
    source_type: Optional[str] = None,
    limit: int = 1000,
    offset: int = 0,
) -> list[Source]:
    q = select(Source).order_by(Source.created_at.desc())
    if status:
        q = q.where(Source.status == status)
    if source_type:
        q = q.where(Source.source_type == source_type)
    return list(session.execute(q.limit(limit).offset(offset)).scalars().all())


def update_status(
    session: Session,
    source_id: str,
    status: str,
    *,
    chunk_count: Optional[int] = None,
    error_hint: Optional[str] = None,
) -> Optional[Source]:
    source = session.get(Source, source_id)
    if source is None:
        return None
    source.status = status
    if chunk_count is not None:
        source.chunk_count = chunk_count
    if status == "indexed":
        source.last_indexed_at = datetime.now(timezone.utc)
    if error_hint and source.metadata_ is not None:
        source.metadata_ = {**source.metadata_, "last_error": error_hint}
    elif error_hint:
        source.metadata_ = {"last_error": error_hint}
    session.flush()
    return source


def delete(session: Session, source_id: str) -> bool:
    source = session.get(Source, source_id)
    if source is None:
        return False
    session.delete(source)
    session.flush()
    return True


def count_by_status(session: Session) -> dict[str, int]:
    rows = session.execute(
        select(Source.status, func.count(Source.id)).group_by(Source.status)
    ).all()
    counts = {"pending": 0, "indexed": 0, "failed": 0}
    for status, cnt in rows:
        counts[status] = cnt
    counts["total"] = sum(counts.values())
    return counts
