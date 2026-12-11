"""Sign-in: email and password, or the demo button (DEMO_MODE only)."""

from __future__ import annotations

from claims_core.audit import record
from claims_core.enums import Role
from claims_core.models import User
from claims_core.security import verify_password
from claims_core.settings import get_settings
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select

from triage_api.deps import DB, CurrentUser, issue_token
from triage_api.schemas import UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginIn(BaseModel):
    email: str
    password: str


class DemoIn(BaseModel):
    role: Role


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: str
    user: UserOut


def _token(db: DB, user: User, how: str) -> TokenOut:
    token, expires = issue_token(user)
    record(db, "auth.signed_in", actor_id=user.id, details={"method": how})
    return TokenOut(access_token=token, expires_at=expires.isoformat(), user=UserOut.of(user))


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, db: DB) -> TokenOut:
    user = db.scalars(select(User).where(User.email == body.email.strip().lower())).first()
    if (
        user is None
        or not user.can_login
        or not user.is_active
        or not verify_password(body.password, user.password_hash)
    ):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Email or password is incorrect")
    return _token(db, user, "password")


@router.post("/demo", response_model=TokenOut)
def demo(body: DemoIn, db: DB) -> TokenOut:
    if not get_settings().demo_mode:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Demo sign-in is switched off")
    user = db.scalars(select(User).where(User.role == body.role, User.is_demo.is_(True))).first()
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="No demo user for that role")
    return _token(db, user, "demo")


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser) -> UserOut:
    return UserOut.of(user)
