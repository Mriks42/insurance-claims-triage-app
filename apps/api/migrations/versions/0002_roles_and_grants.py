"""Least-privilege grants: the app role can't see labels; the audit log is append-only.

Revision ID: 0002_roles_and_grants
Revises: dfefe13678cd
Create Date: 2026-12-10

Roles are created outside migrations (infra/postgres/init). Each block is skipped when its role
doesn't exist, so migrations also run on a managed Postgres that doesn't allow extra roles.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0002_roles_and_grants"
down_revision: str | Sequence[str] | None = "dfefe13678cd"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("REVOKE ALL ON SCHEMA truth FROM PUBLIC")
    op.execute(
        """
        DO $$
        BEGIN
          IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'triage_app') THEN
            GRANT USAGE ON SCHEMA public TO triage_app;
            GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO triage_app;
            GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO triage_app;
            REVOKE UPDATE, DELETE, TRUNCATE ON audit_log FROM triage_app;
            REVOKE ALL ON SCHEMA truth FROM triage_app;
          END IF;
          IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'triage_truth') THEN
            GRANT USAGE ON SCHEMA truth TO triage_truth;
            GRANT SELECT, INSERT, UPDATE, DELETE ON truth.ground_truth TO triage_truth;
            -- the outcome simulator writes cases, decisions and audit entries for past claims
            GRANT USAGE ON SCHEMA public TO triage_truth;
            GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO triage_truth;
            GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO triage_truth;
            REVOKE UPDATE, DELETE, TRUNCATE ON audit_log FROM triage_truth;
          END IF;
        END $$;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DO $$
        BEGIN
          IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'triage_app') THEN
            REVOKE ALL ON ALL TABLES IN SCHEMA public FROM triage_app;
            REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM triage_app;
          END IF;
          IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'triage_truth') THEN
            REVOKE ALL ON ALL TABLES IN SCHEMA truth FROM triage_truth;
            REVOKE ALL ON SCHEMA truth FROM triage_truth;
            REVOKE ALL ON ALL TABLES IN SCHEMA public FROM triage_truth;
            REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM triage_truth;
          END IF;
        END $$;
        """
    )
