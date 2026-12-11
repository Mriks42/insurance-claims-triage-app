"""Domain vocabularies, stored as short strings with CHECK constraints."""

from __future__ import annotations

from enum import StrEnum


class Role(StrEnum):
    ADJUSTER = "adjuster"
    INVESTIGATOR = "investigator"
    SUPERVISOR = "supervisor"


class ClaimSource(StrEnum):
    WEB = "web"
    IMPORT = "import"
    PHONE = "phone"


class CaseStatus(StrEnum):
    NEW = "new"
    SCORED = "scored"
    IN_REVIEW = "in_review"
    REFERRED_TO_SIU = "referred_to_siu"
    PENDING_INFO = "pending_info"
    APPROVED = "approved"
    DENIED_FRAUD = "denied_fraud"
    CLOSED_INSUFFICIENT_INFO = "closed_insufficient_info"


OPEN_STATUSES = (
    CaseStatus.NEW,
    CaseStatus.SCORED,
    CaseStatus.IN_REVIEW,
    CaseStatus.REFERRED_TO_SIU,
    CaseStatus.PENDING_INFO,
)
CLOSED_STATUSES = (
    CaseStatus.APPROVED,
    CaseStatus.DENIED_FRAUD,
    CaseStatus.CLOSED_INSUFFICIENT_INFO,
)


class Tier(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class DecisionOutcome(StrEnum):
    APPROVED = "approved"
    DENIED_FRAUD = "denied_fraud"
    CLOSED_INSUFFICIENT_INFO = "closed_insufficient_info"


class Fault(StrEnum):
    POLICY_HOLDER = "policy_holder"
    THIRD_PARTY = "third_party"
    UNKNOWN = "unknown"


class AttachmentType(StrEnum):
    DOCUMENT = "document"
    PHOTO = "photo"
    CALL_RECORDING = "call_recording"
    TRANSCRIPT = "transcript"
    OTHER = "other"


class TaskType(StrEnum):
    CALLBACK = "callback"
    REQUEST_INFO = "request_info"
    FOLLOW_UP = "follow_up"


class TaskStatus(StrEnum):
    OPEN = "open"
    DONE = "done"
    CANCELLED = "cancelled"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class ActorType(StrEnum):
    USER = "user"
    SYSTEM = "system"
    SIMULATOR = "simulator"
