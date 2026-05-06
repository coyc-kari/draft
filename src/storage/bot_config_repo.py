"""Repository for singleton bot_config table."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session


def get(session: Session) -> dict:
    row = session.execute(text("SELECT * FROM bot_config WHERE id = 1")).mappings().first()
    return dict(row) if row else {}
