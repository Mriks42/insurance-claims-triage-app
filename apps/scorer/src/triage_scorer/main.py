"""Scoring service: the only process that loads the model bundle.

Run with: uvicorn --factory triage_scorer.main:create_app

POST /score   dataset-format features in; tier, percentile, reasons, model_version out
GET  /model   model card summary (version, test-period results, fairness, thresholds in use)
GET  /health  liveness and loaded model version

Tiers and percentiles come from the deployment score reference (scores of the claims being
triaged, no labels) when one exists in the database for this model version, otherwise from the
bundle's own validation-time thresholds. Every response says which one it used.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from model_runtime import FeatureError, ScoringModel, load_bundle, resolve_bundle_dir
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from sqlalchemy import create_engine, text

log = logging.getLogger("triage_scorer")


class ScorerSettings(BaseSettings):
    artifacts_dir: str = "ml/artifacts"
    model_version: str | None = None
    database_url: str | None = None
    reference_ttl_seconds: float = 60.0


class ModelState:
    def __init__(self, settings: ScorerSettings):
        self.settings = settings
        self.bundle_dir: Path = resolve_bundle_dir(settings.artifacts_dir, settings.model_version)
        self.base: ScoringModel = load_bundle(self.bundle_dir)
        self.model: ScoringModel = self.base
        self.tier_basis = "bundle"
        self.reference_id: int | None = None
        self.reference_claims: int | None = None
        self._checked_at = 0.0
        self._lock = threading.Lock()
        self._engine = (
            create_engine(settings.database_url, pool_pre_ping=True)
            if settings.database_url
            else None
        )

    @property
    def version(self) -> str:
        return self.base.version

    def refresh(self, force: bool = False) -> None:
        if self._engine is None:
            return
        if not force and time.monotonic() - self._checked_at < self.settings.reference_ttl_seconds:
            return
        with self._lock:
            self._checked_at = time.monotonic()
            try:
                with self._engine.connect() as conn:
                    row = conn.execute(
                        text(
                            "SELECT id, margins, thresholds FROM score_references "
                            "WHERE model_version = :v ORDER BY created_at DESC, id DESC LIMIT 1"
                        ),
                        {"v": self.version},
                    ).first()
            except Exception as exc:  # the database may not be migrated yet; keep serving
                log.warning("Could not read the score reference: %s", exc)
                return
            if row is None or row.id == self.reference_id:
                return
            shares = row.thresholds.get("target_shares", {}) if row.thresholds else {}
            self.model = self.base.with_reference(
                row.margins, shares.get("high", 0.05), shares.get("medium", 0.15)
            )
            self.tier_basis = "deployment_reference"
            self.reference_id = row.id
            self.reference_claims = len(row.margins)
            log.info("Using deployment score reference %s (%d claims)", row.id, len(row.margins))


class ClaimIn(BaseModel):
    id: str | int | None = None
    features: dict[str, Any]


class ScoreRequest(BaseModel):
    claims: list[ClaimIn] = Field(max_length=10_000)


class ReasonOut(BaseModel):
    feature: str
    value: Any
    sentence: str
    contribution: float


class ScoreOut(BaseModel):
    id: str | int | None
    ok: bool
    error: str | None = None
    risk_score: float | None = None
    raw_score: float | None = None
    tier: str | None = None
    percentile: int | None = None
    reasons: list[ReasonOut] = []
    model_version: str
    tier_basis: str
    feature_vector: list[float] | None = None


class ScoreResponse(BaseModel):
    model_version: str
    tier_basis: str
    results: list[ScoreOut]


def create_app(settings: ScorerSettings | None = None) -> FastAPI:
    state = ModelState(settings or ScorerSettings())
    app = FastAPI(title="Insurance Claims Triage App: scorer", version=state.version)
    app.state.model_state = state

    def _ok(claim: ClaimIn, result: Any, basis: str) -> ScoreOut:
        d = result.to_dict()
        return ScoreOut(
            id=claim.id,
            ok=True,
            risk_score=d["risk_score"],
            raw_score=d["raw_margin"],
            tier=d["tier"],
            percentile=d["percentile"],
            reasons=[ReasonOut(**r) for r in d["reasons"]],
            model_version=d["model_version"],
            tier_basis=basis,
            feature_vector=d["feature_vector"],
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        state.refresh()
        return {
            "status": "ok",
            "model_version": state.version,
            "tier_basis": state.tier_basis,
            "reference_claims": state.reference_claims,
        }

    @app.post("/reference/reload")
    def reload_reference() -> dict[str, Any]:
        state.refresh(force=True)
        return {
            "model_version": state.version,
            "tier_basis": state.tier_basis,
            "reference_claims": state.reference_claims,
        }

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        state.refresh()
        model, basis = state.model, state.tier_basis
        records = [c.features for c in req.claims]
        try:
            results = [
                _ok(c, r, basis) for c, r in zip(req.claims, model.score(records), strict=True)
            ]
        except FeatureError:
            # one bad claim shouldn't fail the batch: score one by one and report per claim
            results = []
            for c in req.claims:
                try:
                    results.append(_ok(c, model.score([c.features])[0], basis))
                except FeatureError as exc:
                    results.append(
                        ScoreOut(
                            id=c.id,
                            ok=False,
                            error=str(exc),
                            model_version=state.version,
                            tier_basis=basis,
                        )
                    )
        return ScoreResponse(model_version=state.version, tier_basis=basis, results=results)

    @app.get("/model")
    def model_summary() -> dict[str, Any]:
        state.refresh()
        root = state.bundle_dir
        try:
            manifest = json.loads((root / "manifest.json").read_text())
            metrics = json.loads((root / "metrics.json").read_text())
            fairness = json.loads((root / "fairness.json").read_text())
            history = (
                json.loads((root / "test_evaluations.json").read_text())
                if (root / "test_evaluations.json").exists()
                else []
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=500, detail=f"Model card files unreadable: {exc}"
            ) from exc
        t = metrics["test"]
        return {
            "model_version": state.version,
            "model": metrics["model"]["label"],
            "trained_on": metrics["model"].get("trained_on"),
            "created_at": manifest["created_at"],
            "git_commit": manifest["git_commit"],
            "features": manifest["features"],
            "tier_basis": state.tier_basis,
            "thresholds_in_use": state.model.thresholds,
            "reference_claims": state.reference_claims,
            "test_period": {
                "rows": t["rows"],
                "fraud": t["fraud"],
                "base_rate": t["base_rate"],
                "pr_auc": t["pr_auc"],
                "roc_auc": t["roc_auc"],
                "top_5pct": t["top_5pct"],
                "top_20pct": t["top_20pct"],
                "tiers": t["tiers"],
                "baseline_pr_auc": t["baseline"]["pr_auc"],
                "brier": {"before": t["brier_uncalibrated"], "after": t["brier_calibrated"]},
            },
            "cross_validation": {"mean_pr_auc": metrics["cv"]["mean_pr_auc"]},
            "random_split": {
                "pr_auc_mean": metrics["random_split"]["pr_auc_mean"],
                "pr_auc_sd": metrics["random_split"]["pr_auc_sd"],
            },
            "fairness": {
                outcome: {
                    attr: {
                        "min_max_ratio": g["min_max_ratio"],
                        "passes_80_rule": g["passes_80_rule"],
                    }
                    for attr, g in groups.items()
                }
                for outcome, groups in fairness.items()
                if outcome in ("siu_referral", "siu_or_manual_review")
            },
            "test_evaluations": len(history),
        }

    return app
