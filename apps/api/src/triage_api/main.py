"""HTTP API for the Insurance Claims Triage App. Run: uvicorn --factory triage_api.main:create_app

All routes live under /api/v1 (plus /health). No route can read labels: the app's database role
has no access to the truth schema, and tests check every route's responses.
"""

from __future__ import annotations

from typing import Any

import httpx
from claims_core.db import app_engine
from claims_core.settings import get_settings
from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from triage_api.routers import auth, claims, misc, team

API_PREFIX = "/api/v1"


def health() -> dict[str, Any]:
    out: dict[str, Any] = {"status": "ok"}
    try:
        with app_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        out["database"] = "ok"
    except Exception:
        out["database"] = "unavailable"
        out["status"] = "degraded"
    try:
        r = httpx.get(f"{get_settings().scorer_url}/health", timeout=2.0)
        out["scorer"] = r.json() if r.status_code == 200 else "unavailable"
    except httpx.HTTPError:
        out["scorer"] = "unavailable"
        out["status"] = "degraded"
    return out


def create_app() -> FastAPI:
    app = FastAPI(title="Insurance Claims Triage App API", version="0.3.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_api_route("/health", health, methods=["GET"], tags=["health"])
    api = APIRouter(prefix=API_PREFIX)
    api.add_api_route("/health", health, methods=["GET"], tags=["health"])
    for r in (auth.router, claims.router, team.router, misc.router):
        api.include_router(r)
    app.include_router(api)
    return app
