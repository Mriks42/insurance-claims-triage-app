"""Job priority: work someone is waiting on runs ahead of the seeded backlog.

Revision ID: 0003_job_priority
Revises: 0002_roles_and_grants
Create Date: 2026-12-10
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_job_priority"
down_revision: str | Sequence[str] | None = "0002_roles_and_grants"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("jobs", sa.Column("priority", sa.Integer(), nullable=False, server_default="0"))


def downgrade() -> None:
    op.drop_column("jobs", "priority")
