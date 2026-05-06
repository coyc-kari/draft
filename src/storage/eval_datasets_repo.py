"""Repository for eval_datasets and eval_dataset_items tables."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session


def list_datasets(session: Session, limit: int = 100) -> list[dict]:
    rows = session.execute(
        text(
            """
            SELECT id, name, dataset_type, total_questions, valid_questions, created_at
            FROM eval_datasets
            ORDER BY created_at DESC
            LIMIT :limit
            """
        ),
        {"limit": limit},
    ).mappings().all()
    return [dict(r) for r in rows]
