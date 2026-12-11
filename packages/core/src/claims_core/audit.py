"""Audit log helper: every state change (and every claim view) goes through here."""

from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy.orm import Session

from claims_core.enums import ActorType
from claims_core.models import AuditLog


def record(
    session: Session,
    action: str,
    *,
    claim_id: int | None = None,
    actor_id: int | None = None,
    actor_type: ActorType = ActorType.USER,
    details: dict[str, Any] | None = None,
    at: dt.datetime | None = None,
    is_simulated: bool = False,
) -> AuditLog:
    entry = AuditLog(
        action=action,
        claim_id=claim_id,
        actor_id=actor_id,
        actor_type=actor_type,
        details=details or {},
        is_simulated=is_simulated,
    )
    if at is not None:
        entry.at = at
    session.add(entry)
    return entry
