"""CRUD-репозиторий для таблицы feedback."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.storage.models import Feedback


def create(
    session: Session,
    *,
    query_log_id: str,
    rating: int,
    user_id: Optional[str] = None,
    comment: Optional[str] = None,
) -> Feedback:
    if rating not in (1, -1):
        raise ValueError("rating must be 1 (👍) or -1 (👎)")
    fb = Feedback(
        query_log_id=query_log_id,
        user_id=user_id,
        rating=rating,
        comment=comment,
    )
    session.add(fb)
    session.flush()
    return fb


def get_by_id(session: Session, feedback_id: str) -> Optional[Feedback]:
    return session.get(Feedback, feedback_id)


def get_by_query(session: Session, query_log_id: str) -> list[Feedback]:
    return list(
        session.execute(
            select(Feedback)
            .where(Feedback.query_log_id == query_log_id)
            .order_by(Feedback.created_at.desc())
        ).scalars().all()
    )


def list_all(
    session: Session,
    *,
    rating: Optional[int] = None,
    days: Optional[int] = None,
    limit: int = 200,
    offset: int = 0,
) -> list[Feedback]:
    q = select(Feedback).order_by(Feedback.created_at.desc())
    if rating is not None:
        q = q.where(Feedback.rating == rating)
    if days is not None:
        since = datetime.now(timezone.utc) - timedelta(days=days)
        q = q.where(Feedback.created_at >= since)
    return list(session.execute(q.limit(limit).offset(offset)).scalars().all())


def count_stats(session: Session, *, days: Optional[int] = None) -> dict:
    """Вернуть {total, positive, negative, pct_positive}."""
    q_base = select(Feedback)
    if days is not None:
        since = datetime.now(timezone.utc) - timedelta(days=days)
        q_base = q_base.where(Feedback.created_at >= since)

    total = session.execute(
        select(func.count(Feedback.id)).select_from(
            q_base.subquery()
        )
    ).scalar_one()

    positive = session.execute(
        select(func.count(Feedback.id)).where(
            Feedback.rating == 1,
            *(
                [Feedback.created_at >= datetime.now(timezone.utc) - timedelta(days=days)]
                if days is not None
                else []
            ),
        )
    ).scalar_one()

    negative = total - positive
    pct = round(positive / total * 100, 1) if total > 0 else 0.0
    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "pct_positive": pct,
    }
