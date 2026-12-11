"""Engines and sessions. Each process uses the least-privileged database role it needs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from claims_core.settings import get_settings


@lru_cache(maxsize=8)
def engine_for(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True, future=True)


def app_engine() -> Engine:
    return engine_for(get_settings().database_url)


def truth_engine() -> Engine:
    url = get_settings().truth_database_url
    if not url:
        raise RuntimeError("TRUTH_DATABASE_URL is not set; only the seed and simulator use it")
    return engine_for(url)


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    factory = sessionmaker(bind=engine or app_engine(), expire_on_commit=False)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
