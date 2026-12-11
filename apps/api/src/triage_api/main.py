"""HTTP API. M2 ships the skeleton (health); auth, claims and the lifecycle arrive in M3.

Run with: uvicorn --factory triage_api.main:create_app
"""

from __future__ import annotations

from typing import Any

import httpx
from claims_core.db import app_engine
from claims_core.settings import get_settings
from fastapi import FastAPI
from sqlalchemy import text


def create_app() -> FastAPI:
    app = FastAPI(title="Insurance Claims Triage App API", version="0.1.0")

    @app.get("/health")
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

    return app
