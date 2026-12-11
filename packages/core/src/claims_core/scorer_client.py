"""HTTP client for the scorer service (SCORER_URL). Nothing but the scorer loads the model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from claims_core.settings import get_settings


class ScorerError(RuntimeError):
    pass


def score(
    claims: Sequence[tuple[Any, dict[str, Any]]], *, timeout: float = 120.0
) -> dict[str, Any]:
    """Score (id, features) pairs. Returns the scorer's response: model_version, tier_basis, results."""
    url = f"{get_settings().scorer_url}/score"
    payload = {"claims": [{"id": cid, "features": feats} for cid, feats in claims]}
    try:
        r = httpx.post(url, json=payload, timeout=timeout)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        raise ScorerError(f"Scorer request failed: {exc}") from exc
    return dict(r.json())


def reload_reference(*, timeout: float = 30.0) -> dict[str, Any]:
    r = httpx.post(f"{get_settings().scorer_url}/reference/reload", timeout=timeout)
    r.raise_for_status()
    return dict(r.json())


def model_summary(*, timeout: float = 10.0) -> dict[str, Any]:
    r = httpx.get(f"{get_settings().scorer_url}/model", timeout=timeout)
    r.raise_for_status()
    return dict(r.json())
