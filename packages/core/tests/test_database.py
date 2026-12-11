"""Database-level guarantees: label isolation by role, append-only audit log, the job queue."""

from __future__ import annotations

import datetime as dt

import pytest
from claims_core import jobs
from claims_core.enums import JobStatus
from claims_core.models import Job
from sqlalchemy import Engine, text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session


def test_app_role_cannot_read_or_write_labels(app_engine: Engine) -> None:
    with app_engine.connect() as c, pytest.raises(ProgrammingError, match="permission denied"):
        c.execute(text("SELECT * FROM truth.ground_truth"))
    with app_engine.connect() as c, pytest.raises(ProgrammingError, match="permission denied"):
        c.execute(
            text(
                "INSERT INTO truth.ground_truth (claim_id, fraud_found, dataset_row_id) VALUES (1, true, 1)"
            )
        )


def test_truth_role_can_read_labels(truth_engine: Engine) -> None:
    with truth_engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM truth.ground_truth")).scalar() is not None


def test_no_public_table_has_a_label_column(owner_engine: Engine) -> None:
    with owner_engine.connect() as c:
        cols = c.execute(
            text(
                "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'public'"
            )
        ).all()
    leaky = [
        (t, col)
        for t, col in cols
        if any(w in col.lower() for w in ("fraud", "label", "ground_truth"))
    ]
    assert leaky == []


def test_audit_log_is_append_only_for_the_app_role(app_engine: Engine) -> None:
    with app_engine.begin() as c:
        c.execute(
            text(
                "INSERT INTO audit_log (actor_type, action, details, is_simulated) VALUES ('system', 'test.event', '{}', false)"
            )
        )
    for stmt in ("UPDATE audit_log SET action = 'x'", "DELETE FROM audit_log"):
        with app_engine.connect() as c, pytest.raises(ProgrammingError, match="permission denied"):
            c.execute(text(stmt))


def test_jobs_are_claimed_once_with_skip_locked(app_engine: Engine) -> None:
    with Session(app_engine) as s, s.begin():
        s.execute(text("DELETE FROM jobs"))
        for i in range(3):
            jobs.enqueue(s, "test_job", {"i": i})
        jobs.enqueue(s, "test_job", {"i": 99}, run_after=jobs.utcnow() + dt.timedelta(hours=1))
    s1, s2 = Session(app_engine), Session(app_engine)
    try:
        s1.begin()
        s2.begin()
        a = jobs.claim_next(s1, "w1", ["test_job"])
        b = jobs.claim_next(s2, "w2", ["test_job"])  # must skip the row s1 holds locked
        assert a is not None and b is not None and a.id != b.id
        s1.commit()
        s2.commit()
    finally:
        s1.close()
        s2.close()
    with Session(app_engine) as s, s.begin():
        c = jobs.claim_next(s, "w3", ["test_job"])
        assert c is not None and c.payload["i"] in (0, 1, 2)
        c_id = c.id
        assert jobs.claim_next(s, "w3", ["test_job"]) is None  # the future job isn't ready yet
        jobs.mark_failed(s, c_id, "boom")
    with Session(app_engine) as s:
        failed = s.get(Job, c_id)
        assert (
            failed is not None
            and failed.status == JobStatus.QUEUED
            and failed.run_after > jobs.utcnow()
        )


def test_interactive_jobs_run_ahead_of_the_backlog(app_engine: Engine) -> None:
    with Session(app_engine) as s, s.begin():
        s.execute(text("DELETE FROM jobs"))
        for i in range(3):
            jobs.enqueue(s, "test_job", {"i": i})
        jobs.enqueue(s, "test_job", {"i": "urgent"}, priority=jobs.PRIORITY_INTERACTIVE)
    with Session(app_engine) as s, s.begin():
        order = [jobs.claim_next(s, "w", ["test_job"]) for _ in range(4)]
        assert [j.payload["i"] for j in order if j] == ["urgent", 0, 1, 2]
