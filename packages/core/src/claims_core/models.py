"""SQLAlchemy models for every table. Migrations live in apps/api/migrations.

The fraud label lives only in `truth.ground_truth`, a separate schema the app database role
cannot read. No model in the `public` schema has a label column.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from claims_core.enums import (
    ActorType,
    AttachmentType,
    CaseStatus,
    ClaimSource,
    DecisionOutcome,
    Fault,
    JobStatus,
    Role,
    TaskStatus,
    TaskType,
    Tier,
)

NAMING = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)


def str_enum(enum: type[StrEnum], name: str) -> Enum:
    return Enum(
        enum,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=32,
        values_callable=lambda e: [m.value for m in e],
        validate_strings=True,
    )


def now_column() -> Mapped[dt.datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True)
    full_name: Mapped[str] = mapped_column(String(120))
    role: Mapped[Role] = mapped_column(str_enum(Role, "role"))
    password_hash: Mapped[str | None] = mapped_column(String(255))
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    can_login: Mapped[bool] = mapped_column(Boolean, default=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[dt.datetime] = now_column()


class Claimant(Base):
    __tablename__ = "claimants"

    id: Mapped[int] = mapped_column(primary_key=True)
    full_name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str | None] = mapped_column(String(255))
    phone: Mapped[str | None] = mapped_column(String(40))
    address_line1: Mapped[str | None] = mapped_column(String(200))
    city: Mapped[str | None] = mapped_column(String(100))
    state: Mapped[str | None] = mapped_column(String(2))
    postal_code: Mapped[str | None] = mapped_column(String(12))
    date_of_birth: Mapped[dt.date | None] = mapped_column(Date)
    created_at: Mapped[dt.datetime] = now_column()


class Policy(Base):
    __tablename__ = "policies"

    id: Mapped[int] = mapped_column(primary_key=True)
    policy_number: Mapped[str] = mapped_column(String(20), unique=True)
    claimant_id: Mapped[int] = mapped_column(ForeignKey("claimants.id"))
    start_date: Mapped[dt.date | None] = mapped_column(Date)  # null when not on record
    coverage: Mapped[str] = mapped_column(
        String(20)
    )  # dataset BasePolicy: All Perils / Collision / Liability
    vehicle_make: Mapped[str] = mapped_column(String(40))  # dataset value (model input)
    vehicle_make_display: Mapped[str] = mapped_column(String(40))
    # The source data has no model name; a real policy feed may supply one.
    vehicle_model: Mapped[str | None] = mapped_column(String(40))
    vehicle_year: Mapped[int] = mapped_column(Integer)  # not shown; intake derives the age band
    vehicle_category: Mapped[str] = mapped_column(String(20))
    vehicle_price_band: Mapped[str] = mapped_column(String(20))
    vehicle_value: Mapped[int] = mapped_column(Integer)
    vehicle_age_band: Mapped[str] = mapped_column(String(20))
    deductible: Mapped[int] = mapped_column(Integer)
    agent_type: Mapped[str] = mapped_column(String(20))
    number_of_cars: Mapped[int] = mapped_column(Integer)
    number_of_cars_band: Mapped[str] = mapped_column(String(20))
    address_changed_on: Mapped[dt.date | None] = mapped_column(Date)
    address_change_band: Mapped[str] = mapped_column(String(20))
    past_claims_count: Mapped[int] = mapped_column(Integer)
    past_claims_band: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[dt.datetime] = now_column()

    claimant: Mapped[Claimant] = relationship()


class Claim(Base):
    __tablename__ = "claims"

    id: Mapped[int] = mapped_column(primary_key=True)
    claim_number: Mapped[str] = mapped_column(String(20), unique=True)
    claimant_id: Mapped[int] = mapped_column(ForeignKey("claimants.id"))
    policy_id: Mapped[int] = mapped_column(ForeignKey("policies.id"))
    source: Mapped[ClaimSource] = mapped_column(str_enum(ClaimSource, "claim_source"))
    accident_date: Mapped[dt.date] = mapped_column(Date)
    filed_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), index=True)
    accident_city: Mapped[str | None] = mapped_column(String(100))
    accident_state: Mapped[str | None] = mapped_column(String(2))
    accident_area: Mapped[str] = mapped_column(String(10))  # Urban / Rural (dataset value)
    description: Mapped[str | None] = mapped_column(Text)
    description_generated_by: Mapped[str | None] = mapped_column(String(60))
    fault: Mapped[Fault] = mapped_column(str_enum(Fault, "fault"))
    fault_provisional: Mapped[bool] = mapped_column(Boolean, default=False)
    police_report_filed: Mapped[bool] = mapped_column(Boolean)
    witness_present: Mapped[bool] = mapped_column(Boolean)
    injuries_reported: Mapped[bool | None] = mapped_column(
        Boolean
    )  # not in the dataset: null for seeded claims
    claim_amount: Mapped[Decimal] = mapped_column(Numeric(12, 2))
    is_seeded: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = now_column()

    claimant: Mapped[Claimant] = relationship()
    policy: Mapped[Policy] = relationship()
    case: Mapped[Case] = relationship(back_populates="claim", uselist=False)


class Case(Base):
    __tablename__ = "cases"

    id: Mapped[int] = mapped_column(primary_key=True)
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id"), unique=True)
    status: Mapped[CaseStatus] = mapped_column(str_enum(CaseStatus, "case_status"), index=True)
    previous_status: Mapped[CaseStatus | None] = mapped_column(
        str_enum(CaseStatus, "case_previous_status")
    )
    assignee_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), index=True)
    priority: Mapped[int] = mapped_column(Integer, default=3)  # 1 highest
    opened_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    closed_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    paused_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    paused_seconds: Mapped[int] = mapped_column(Integer, default=0)
    sla_due_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __mapper_args__ = {"version_id_col": version}  # noqa: RUF012

    claim: Mapped[Claim] = relationship(back_populates="case")
    assignee: Mapped[User | None] = relationship()


class ClaimFeatures(Base):
    """The original dataset-format model inputs, exactly what the scorer receives."""

    __tablename__ = "claim_features"

    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id"), primary_key=True)
    features: Mapped[dict[str, Any]] = mapped_column(JSONB)
    feature_sources: Mapped[dict[str, str]] = mapped_column(JSONB)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector()
    )  # scorer's standardised feature vector
    model_version: Mapped[str | None] = mapped_column(String(40))


class Score(Base):
    __tablename__ = "scores"

    id: Mapped[int] = mapped_column(primary_key=True)
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id"), index=True)
    model_version: Mapped[str] = mapped_column(String(40))
    risk_score: Mapped[float] = mapped_column(
        Float
    )  # calibrated probability: never shown in the UI
    raw_score: Mapped[float] = mapped_column(Float)
    tier: Mapped[Tier] = mapped_column(str_enum(Tier, "tier"), index=True)
    percentile: Mapped[int] = mapped_column(Integer)
    reason_codes: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    tier_basis: Mapped[str] = mapped_column(String(30))
    is_current: Mapped[bool] = mapped_column(Boolean, default=True)
    scored_at: Mapped[dt.datetime] = now_column()

    __table_args__ = (Index("ix_scores_current", "claim_id", "is_current"),)


class ScoreReference(Base):
    """Score distribution of the claims being triaged, used for tier cut-offs and percentiles.

    Built from scores only (no labels) so that roughly 5% / 15% / 80% of claims land in
    High / Medium / Low even when the population drifts from the training data.
    """

    __tablename__ = "score_references"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_version: Mapped[str] = mapped_column(String(40), index=True)
    source: Mapped[str] = mapped_column(String(80))
    claims_count: Mapped[int] = mapped_column(Integer)
    margins: Mapped[list[float]] = mapped_column(JSONB)  # sorted raw scores
    thresholds: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[dt.datetime] = now_column()


class Brief(Base):
    __tablename__ = "briefs"

    id: Mapped[int] = mapped_column(primary_key=True)
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id"), index=True)
    text_md: Mapped[str] = mapped_column(Text)
    cited_passages: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    generated_by: Mapped[str] = mapped_column(String(60))
    prompt_version: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[dt.datetime] = now_column()


class Decision(Base):
    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(primary_key=True)
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id"), index=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("cases.id"))
    outcome: Mapped[DecisionOutcome] = mapped_column(str_enum(DecisionOutcome, "decision_outcome"))
    reason: Mapped[str] = mapped_column(Text)
    decided_by: Mapped[int] = mapped_column(ForeignKey("users.id"))  # every decision has a person
    decided_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)


class Note(Base):
    __tablename__ = "notes"

    id: Mapped[int] = mapped_column(primary_key=True)
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id"), index=True)
    author_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    body: Mapped[str] = mapped_column(Text)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = now_column()


class Attachment(Base):
    """Documents now; call recordings and transcripts from the future voice intake."""

    __tablename__ = "attachments"

    id: Mapped[int] = mapped_column(primary_key=True)
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id"), index=True)
    type: Mapped[AttachmentType] = mapped_column(str_enum(AttachmentType, "attachment_type"))
    url: Mapped[str] = mapped_column(Text)
    meta: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, default=dict)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[dt.datetime] = now_column()


class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[int] = mapped_column(primary_key=True)
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id"), index=True)
    type: Mapped[TaskType] = mapped_column(str_enum(TaskType, "task_type"))
    title: Mapped[str] = mapped_column(String(200))
    priority: Mapped[int] = mapped_column(Integer, default=3)
    due_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[TaskStatus] = mapped_column(
        str_enum(TaskStatus, "task_status"), default=TaskStatus.OPEN
    )
    assignee_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[dt.datetime] = now_column()
    completed_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))


class AuditLog(Base):
    """Append-only: the app role has no UPDATE or DELETE on this table."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    actor_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    actor_type: Mapped[ActorType] = mapped_column(str_enum(ActorType, "actor_type"))
    action: Mapped[str] = mapped_column(String(60), index=True)
    claim_id: Mapped[int | None] = mapped_column(ForeignKey("claims.id"), index=True)
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    type: Mapped[str] = mapped_column(String(40))
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    status: Mapped[JobStatus] = mapped_column(
        str_enum(JobStatus, "job_status"), default=JobStatus.QUEUED
    )
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=5)
    priority: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    run_after: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    locked_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    locked_by: Mapped[str | None] = mapped_column(String(80))
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = now_column()
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (Index("ix_jobs_ready", "status", "run_after"),)


class GuidelineChunk(Base):
    __tablename__ = "guideline_chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    doc_slug: Mapped[str] = mapped_column(String(80))
    doc_title: Mapped[str] = mapped_column(String(200))
    section_path: Mapped[str] = mapped_column(String(300))
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(384))
    retrievable: Mapped[bool] = mapped_column(Boolean, default=True)
    content_hash: Mapped[str] = mapped_column(String(64))


class SeedRun(Base):
    __tablename__ = "seed_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    data_sha256: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(40))
    date_shift_days: Mapped[int] = mapped_column(Integer)
    counts: Mapped[dict[str, Any]] = mapped_column(JSONB)
    notes: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[dt.datetime] = now_column()


class GroundTruth(Base):
    """Fraud labels. Separate schema; the app role has no privileges on it."""

    __tablename__ = "ground_truth"
    __table_args__ = {"schema": "truth"}  # noqa: RUF012

    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id"), primary_key=True)
    fraud_found: Mapped[bool] = mapped_column(Boolean)
    dataset_row_id: Mapped[int] = mapped_column(
        Integer
    )  # the dataset's PolicyNumber, for offline evaluation
    created_at: Mapped[dt.datetime] = now_column()
