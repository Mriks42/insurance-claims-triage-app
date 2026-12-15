"""Response and request models. No response ever includes a raw probability or a label."""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from claims_core.models import User
from pydantic import BaseModel, Field


class UserOut(BaseModel):
    id: int
    name: str
    email: str
    role: str
    is_demo: bool

    @staticmethod
    def of(u: User) -> UserOut:
        return UserOut(
            id=u.id, name=u.full_name, email=u.email, role=u.role.value, is_demo=u.is_demo
        )


class PersonRef(BaseModel):
    id: int
    name: str
    role: str


class QueueRow(BaseModel):
    id: int
    claim_number: str
    claimant_name: str
    filed_at: dt.datetime
    claim_amount: float
    tier: str | None
    percentile: int | None
    top_reason: str | None
    reasons: list[str] = []  # the top two, for the queue
    status: str
    assignee: PersonRef | None
    days_open: int
    overdue: bool
    source: str


class QueuePage(BaseModel):
    total: int
    page: int
    page_size: int
    view: str
    rows: list[QueueRow]


class RiskOut(BaseModel):
    tier: str
    percentile: int
    reasons: list[str]
    model_version: str
    scored_at: dt.datetime


class DecisionOut(BaseModel):
    outcome: str
    reason: str
    decided_by: PersonRef
    decided_at: dt.datetime
    simulated: bool


class TimelineItem(BaseModel):
    at: dt.datetime
    action: str
    label: str
    actor: str | None
    simulated: bool


class TaskOut(BaseModel):
    id: int
    type: str
    title: str
    status: str
    due_at: dt.datetime | None


class CaseOut(BaseModel):
    status: str
    previous_status: str | None
    assignee: PersonRef | None
    priority: int
    opened_at: dt.datetime
    closed_at: dt.datetime | None
    sla_due_at: dt.datetime | None
    days_open: int
    overdue: bool
    version: int


class ClaimDetail(BaseModel):
    id: int
    claim_number: str
    source: str
    filed_at: dt.datetime
    accident_date: dt.date
    accident_location: str
    accident_area: str
    fault: str
    fault_provisional: bool
    police_report_filed: bool
    witness_present: bool
    injuries_reported: bool | None
    claim_amount: float
    description: str | None
    claimant: dict[str, Any]
    policy: dict[str, Any]
    case: CaseOut
    risk: RiskOut | None
    decision: DecisionOut | None
    allowed_actions: list[str]
    timeline: list[TimelineItem]
    tasks: list[TaskOut]
    seeded: bool


class ActionIn(BaseModel):
    reason: str | None = Field(default=None, max_length=2000)
    version: int | None = None  # optimistic lock: the case version the user was looking at


class AssignIn(ActionIn):
    assignee_id: int


class RequestInfoIn(ActionIn):
    reason: str = Field(min_length=5, max_length=2000)
    due_days: int = Field(default=7, ge=1, le=30)


class ReferIn(ActionIn):
    reason: str = Field(min_length=5, max_length=2000)


class DecisionIn(ActionIn):
    outcome: Literal["approved", "denied_fraud", "closed_insufficient_info"]
    reason: str = Field(min_length=10, max_length=2000)
    confirm_high_risk: bool = False


class NoteIn(BaseModel):
    body: str = Field(min_length=1, max_length=4000)


class FileClaimIn(BaseModel):
    policy_number: str
    accident_date: dt.date
    accident_city: str = Field(min_length=1, max_length=100)
    accident_state: str = Field(min_length=2, max_length=2)
    accident_area: Literal["urban", "rural"]
    description: str = Field(min_length=10, max_length=4000)
    police_report_filed: bool
    witness_present: bool
    injuries_reported: bool
    fault: Literal["me", "other_driver", "not_sure"]
    claim_amount: float | None = Field(default=None, ge=0, le=1_000_000)
    source: Literal["web", "phone", "import"] = "web"


class FiledClaimOut(BaseModel):
    id: int
    claim_number: str
    status: str


class AttachmentIn(BaseModel):
    type: Literal["document", "photo", "call_recording", "transcript", "other"]
    url: str = Field(min_length=1, max_length=2000)
    metadata: dict[str, Any] = {}


class TaskIn(BaseModel):
    type: Literal["callback", "request_info", "follow_up"]
    title: str = Field(min_length=3, max_length=200)
    priority: int = Field(default=3, ge=1, le=3)
    due_at: dt.datetime | None = None
