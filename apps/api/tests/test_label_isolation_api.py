"""No API route returns ground truth. M2 has only /health; M3 extends this to every route."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from triage_api.main import create_app

FORBIDDEN = ("fraudfound", "fraud_found", "ground_truth", "is_fraud")


def test_every_get_route_without_parameters_is_label_free() -> None:
    app = create_app()
    client = TestClient(app)
    checked = 0
    for route in app.routes:
        path = getattr(route, "path", "")
        if (
            "GET" in getattr(route, "methods", set())
            and "{" not in path
            and not path.startswith(("/docs", "/redoc", "/openapi"))
        ):
            body = json.dumps(client.get(path).json()).lower()
            assert not any(word in body for word in FORBIDDEN), path
            checked += 1
    assert checked >= 1
