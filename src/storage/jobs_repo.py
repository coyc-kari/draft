"""Repository for processing jobs."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session


def list_recent(session: Session, limit: int = 100) -> list[dict]:
    rows = session.execute(
        text(
            """
            SELECT id, source_id, job_type, status, created_at
            FROM processing_jobs
            ORDER BY created_at DESC
            LIMIT :limit
            """
        ),
        {"limit": limit},
    ).mappings().all()
    return [dict(r) for r in rows]
