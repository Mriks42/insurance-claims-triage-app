"""Request dependencies: database session, the signed-in user, role checks, JWTs."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Annotated

import jwt
from claims_core.db import app_engine
from claims_core.enums import Role
from claims_core.models import User
from claims_core.settings import get_settings
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session, sessionmaker

bearer = HTTPBearer(auto_error=False)
ALGORITHM = "HS256"


def get_db() -> Iterator[Session]:
    session = sessionmaker(bind=app_engine(), expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


DB = Annotated[Session, Depends(get_db)]


def issue_token(user: User) -> tuple[str, dt.datetime]:
    s = get_settings()
    expires = dt.datetime.now(dt.UTC) + dt.timedelta(hours=s.jwt_hours)
    token = jwt.encode(
        {"sub": str(user.id), "role": user.role.value, "exp": expires},
        s.jwt_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )
    return token, expires


def _unauthorised(detail: str = "Sign in to continue") -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"}
    )


def current_user(
    db: DB, creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
) -> User:
    if creds is None:
        raise _unauthorised()
    try:
        claims = jwt.decode(
            creds.credentials, get_settings().jwt_secret.get_secret_value(), algorithms=[ALGORITHM]
        )
    except jwt.ExpiredSignatureError as exc:
        raise _unauthorised("Your session has expired; sign in again") from exc
    except jwt.InvalidTokenError as exc:
        raise _unauthorised() from exc
    user = db.get(User, int(claims["sub"]))
    if user is None or not user.is_active or not user.can_login:
        raise _unauthorised()
    return user


CurrentUser = Annotated[User, Depends(current_user)]


def require(*roles: Role) -> Callable[[User], User]:
    def check(user: CurrentUser) -> User:
        if user.role not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Your role can't do this")
        return user

    return check


@dataclass(frozen=True)
class IntakeActor:
    """Either a signed-in adjuster/supervisor or the machine intake (future phone agent)."""

    user: User | None
    service: bool


def intake_actor(
    db: DB, creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
) -> IntakeActor:
    token = get_settings().intake_service_token
    if creds is not None and token is not None and creds.credentials == token.get_secret_value():
        return IntakeActor(user=None, service=True)
    user = current_user(db, creds)
    if user.role not in (Role.ADJUSTER, Role.SUPERVISOR):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Your role can't file claims")
    return IntakeActor(user=user, service=False)
