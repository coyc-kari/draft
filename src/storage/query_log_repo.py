"""CRUD-репозиторий для таблицы query_log."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.storage.models import QueryLog


def create(
    session: Session,
    *,
    question: str,
    user_id: Optional[str] = None,
    username: Optional[str] = None,
    answer: Optional[str] = None,
    retrieval_mode: Optional[str] = None,
    latency_ms: Optional[int] = None,
    no_answer: bool = False,
    metadata: Optional[dict] = None,
) -> QueryLog:
    log = QueryLog(
        user_id=user_id,
        username=username,
        question=question,
        answer=answer,
        retrieval_mode=retrieval_mode,
        latency_ms=latency_ms,
        no_answer=no_answer,
        metadata_=metadata,
    )
    session.add(log)
    session.flush()
    return log


def get_by_id(session: Session, log_id: str) -> Optional[QueryLog]:
    return session.get(QueryLog, log_id)


def list_recent(
    session: Session,
    *,
    limit: int = 50,
    offset: int = 0,
) -> list[QueryLog]:
    return list(
        session.execute(
            select(QueryLog)
            .order_by(QueryLog.created_at.desc())
            .limit(limit)
            .offset(offset)
        ).scalars().all()
    )


def list_by_user(
    session: Session,
    user_id: str,
    *,
    limit: int = 50,
) -> list[QueryLog]:
    return list(
        session.execute(
            select(QueryLog)
            .where(QueryLog.user_id == user_id)
            .order_by(QueryLog.created_at.desc())
            .limit(limit)
        ).scalars().all()
    )


def count_today(session: Session) -> int:
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    result = session.execute(
        select(func.count(QueryLog.id)).where(QueryLog.created_at >= start)
    )
    return result.scalar_one()


def count_no_answer(session: Session, *, days: int = 7) -> int:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    result = session.execute(
        select(func.count(QueryLog.id)).where(
            QueryLog.no_answer.is_(True),
            QueryLog.created_at >= since,
        )
    )
    return result.scalar_one()


def avg_latency_ms(session: Session, *, days: int = 7) -> Optional[float]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    result = session.execute(
        select(func.avg(QueryLog.latency_ms)).where(
            QueryLog.latency_ms.is_not(None),
            QueryLog.created_at >= since,
        )
    )
    val = result.scalar_one()
    return float(val) if val is not None else None


def top_questions(
    session: Session,
    *,
    days: int = 7,
    limit: int = 20,
) -> list[tuple[str, int]]:
    """Вернуть топ вопросов по частоте: [(question, count), ...]."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = session.execute(
        select(QueryLog.question, func.count(QueryLog.id).label("cnt"))
        .where(QueryLog.created_at >= since)
        .group_by(QueryLog.question)
        .order_by(func.count(QueryLog.id).desc())
        .limit(limit)
    ).all()
    return [(r.question, r.cnt) for r in rows]
