"""Database fixtures: a migrated `triage_test` database, reached as each role.

Needs the docker compose `db` service (port 5433). Tests are skipped when it isn't running.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, text

REPO = Path(__file__).resolve().parents[3]
OWNER = os.environ.get(
    "TEST_OWNER_DATABASE_URL",
    "postgresql+psycopg://triage_owner:triage_owner@localhost:5433/triage_test",
)
APP = os.environ.get(
    "TEST_APP_DATABASE_URL", "postgresql+psycopg://triage_app:triage_app@localhost:5433/triage_test"
)
TRUTH = os.environ.get(
    "TEST_TRUTH_DATABASE_URL",
    "postgresql+psycopg://triage_truth:triage_truth@localhost:5433/triage_test",
)


def _reachable(url: str) -> bool:
    try:
        with create_engine(url).connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def migrated() -> Iterator[None]:
    if not _reachable(OWNER):
        if os.environ.get("REQUIRE_TEST_DB"):  # CI: a missing database is a failure, not a skip
            pytest.fail("REQUIRE_TEST_DB is set but the test database is not reachable")
        pytest.skip("test database not running (docker compose up -d db)")
    env = {**os.environ, "OWNER_DATABASE_URL": OWNER}
    cfg = str(REPO / "apps" / "api" / "alembic.ini")
    subprocess.run(
        ["alembic", "-c", cfg, "downgrade", "base"], check=True, env=env, capture_output=True
    )
    subprocess.run(
        ["alembic", "-c", cfg, "upgrade", "head"], check=True, env=env, capture_output=True
    )
    yield


@pytest.fixture(scope="session")
def owner_engine(migrated: None) -> Engine:
    return create_engine(OWNER)


@pytest.fixture(scope="session")
def app_engine(migrated: None) -> Engine:
    return create_engine(APP)


@pytest.fixture(scope="session")
def truth_engine(migrated: None) -> Engine:
    return create_engine(TRUTH)
