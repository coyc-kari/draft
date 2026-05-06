"""Repository for bot admins table."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session


def list_active(session: Session) -> list[dict]:
    rows = session.execute(
        text(
            """
            SELECT id, telegram_id, telegram_username, display_name, is_primary, is_active
            FROM bot_admins
            WHERE is_active = true
            ORDER BY is_primary DESC, created_at ASC
            """
        )
    ).mappings().all()
    return [dict(r) for r in rows]
