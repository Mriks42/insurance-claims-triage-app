"""The vehicle model name is optional: the source data has none, and the seed no longer invents one.

Revision ID: 0004_vehicle_model_optional
Revises: 0003_job_priority
Create Date: 2026-12-14
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_vehicle_model_optional"
down_revision: str | Sequence[str] | None = "0003_job_priority"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column("policies", "vehicle_model", existing_type=sa.String(40), nullable=True)


def downgrade() -> None:
    op.execute("UPDATE policies SET vehicle_model = '' WHERE vehicle_model IS NULL")
    op.alter_column("policies", "vehicle_model", existing_type=sa.String(40), nullable=False)
