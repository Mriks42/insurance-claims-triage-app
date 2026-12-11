"""Claim lifecycle: who may do what, from which state, and what it changes.

    new → scored → in_review (adjuster) or referred_to_siu → decided:
        approved / denied_fraud / closed_insufficient_info
    Requesting info pauses a claim (pending_info) and resume returns it to where it was.

The model only ranks claims: every decision is taken by a signed-in person and recorded.
"""

from __future__ import annotations

from enum import StrEnum

from claims_core.enums import CaseStatus, Role, Tier
from claims_core.models import Case, User


class Action(StrEnum):
    ASSIGN = "assign"
    REFER_TO_SIU = "refer_to_siu"
    REQUEST_INFO = "request_info"
    RESUME = "resume"
    APPROVE = "approve"
    DENY_FRAUD = "deny_fraud"
    CLOSE_INSUFFICIENT = "close_insufficient_info"
    ADD_NOTE = "add_note"


class LifecycleError(Exception):
    status_code = 409


class NotAllowed(LifecycleError):
    status_code = 403


class WrongState(LifecycleError):
    status_code = 409


def in_siu_lane(case: Case) -> bool:
    return case.status == CaseStatus.REFERRED_TO_SIU or (
        case.status == CaseStatus.PENDING_INFO
        and case.previous_status == CaseStatus.REFERRED_TO_SIU
    )


def _mine_or_unassigned(case: Case, user: User) -> bool:
    return case.assignee_id in (None, user.id)


def check(user: User, case: Case, action: Action, tier: Tier | None = None) -> None:
    """Raise NotAllowed (role) or WrongState (status) unless `user` may take `action` now."""
    role, status = user.role, case.status
    closed = status in (
        CaseStatus.APPROVED,
        CaseStatus.DENIED_FRAUD,
        CaseStatus.CLOSED_INSUFFICIENT_INFO,
    )

    if action == Action.ADD_NOTE:
        return
    if closed:
        raise WrongState("This claim has already been decided")
    if status == CaseStatus.NEW:
        raise WrongState("This claim is still being scored")

    if action == Action.ASSIGN:
        if role == Role.SUPERVISOR:
            return
        if role == Role.ADJUSTER and not in_siu_lane(case) and _mine_or_unassigned(case, user):
            return
        if role == Role.INVESTIGATOR and in_siu_lane(case) and _mine_or_unassigned(case, user):
            return
        raise NotAllowed("You can only take unassigned claims in your own queue")

    if action == Action.REFER_TO_SIU:
        if role not in (Role.ADJUSTER, Role.SUPERVISOR):
            raise NotAllowed("Only adjusters and supervisors refer claims to SIU")
        if status not in (CaseStatus.SCORED, CaseStatus.IN_REVIEW):
            raise WrongState("Only claims waiting for or in review can be referred to SIU")
        if role == Role.ADJUSTER and not _mine_or_unassigned(case, user):
            raise NotAllowed("This claim is assigned to someone else")
        return

    if action == Action.REQUEST_INFO:
        if role == Role.ADJUSTER and status == CaseStatus.IN_REVIEW and case.assignee_id == user.id:
            return
        if (
            role == Role.INVESTIGATOR
            and status == CaseStatus.REFERRED_TO_SIU
            and case.assignee_id == user.id
        ):
            return
        if role == Role.SUPERVISOR:
            raise NotAllowed("Supervisors don't work claims directly")
        raise WrongState(
            "Take the claim first; information can be requested on claims you are reviewing"
        )

    if action == Action.RESUME:
        if status != CaseStatus.PENDING_INFO:
            raise WrongState("This claim isn't waiting for information")
        needed = (
            Role.INVESTIGATOR
            if case.previous_status == CaseStatus.REFERRED_TO_SIU
            else Role.ADJUSTER
        )
        if role != needed or case.assignee_id not in (None, user.id):
            raise NotAllowed("Only the person who requested the information can resume this claim")
        return

    if action in (Action.APPROVE, Action.DENY_FRAUD, Action.CLOSE_INSUFFICIENT):
        if role == Role.SUPERVISOR:
            raise NotAllowed("Supervisors don't decide claims")
        if action == Action.DENY_FRAUD and role != Role.INVESTIGATOR:
            raise NotAllowed("Only SIU investigators can deny a claim as fraud")
        if role == Role.ADJUSTER:
            ok = status in (CaseStatus.SCORED, CaseStatus.IN_REVIEW) or (
                action == Action.CLOSE_INSUFFICIENT
                and status == CaseStatus.PENDING_INFO
                and not in_siu_lane(case)
            )
            if not ok:
                raise WrongState("Adjusters decide claims that are waiting for or in review")
        if role == Role.INVESTIGATOR:
            ok = status == CaseStatus.REFERRED_TO_SIU or (
                action == Action.CLOSE_INSUFFICIENT
                and status == CaseStatus.PENDING_INFO
                and in_siu_lane(case)
            )
            if not ok:
                raise WrongState("Investigators decide claims referred to SIU")
        if not _mine_or_unassigned(case, user):
            raise NotAllowed("This claim is assigned to someone else")
        return

    raise NotAllowed(f"Unknown action {action}")


def allowed_actions(user: User, case: Case, tier: Tier | None = None) -> list[str]:
    out = []
    for action in Action:
        try:
            check(user, case, action, tier)
            out.append(action.value)
        except LifecycleError:
            continue
    return out
