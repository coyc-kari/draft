"""Repository for eval_runs and eval_run_details tables."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session


def list_runs(session: Session, limit: int = 100) -> list[dict]:
    rows = session.execute(
        text(
            """
            SELECT id, dataset_id, status, created_at, started_at, finished_at
            FROM eval_runs
            ORDER BY created_at DESC
            LIMIT :limit
            """
        ),
        {"limit": limit},
    ).mappings().all()
    return [dict(r) for r in rows]
