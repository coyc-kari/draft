"""Create sources table.

Revision ID: 001_create_sources
Revises:
"""

from alembic import op

revision = "001_create_sources"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Covered by 001_initial_schema in current repository state.
    pass


def downgrade() -> None:
    pass
