from __future__ import annotations

import datetime as dt

import jwt
import pytest
from claims_core.settings import get_settings
from fastapi.testclient import TestClient


def test_password_login_and_me(client: TestClient) -> None:
    r = client.post(
        "/api/v1/auth/login", json={"email": "adjuster@example.com", "password": "demo"}
    )
    assert r.status_code == 200
    token = r.json()["access_token"]
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}).json()
    assert me["role"] == "adjuster" and me["name"] == "Dana Reyes"


@pytest.mark.parametrize(
    "email,password",
    [
        ("adjuster@example.com", "nope"),
        ("nobody@example.com", "demo"),
        ("adjuster2@example.com", "demo"),
    ],
)  # adjuster2 can't sign in
def test_bad_credentials_are_rejected(client: TestClient, email: str, password: str) -> None:
    assert (
        client.post("/api/v1/auth/login", json={"email": email, "password": password}).status_code
        == 401
    )


@pytest.mark.parametrize("role", ["adjuster", "investigator", "supervisor"])
def test_demo_sign_in_for_each_role(client: TestClient, role: str) -> None:
    r = client.post("/api/v1/auth/demo", json={"role": role})
    assert r.status_code == 200 and r.json()["user"]["role"] == role


def test_demo_sign_in_can_be_switched_off(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), "demo_mode", False)
    assert client.post("/api/v1/auth/demo", json={"role": "adjuster"}).status_code == 404


def test_routes_need_a_valid_token(client: TestClient) -> None:
    assert client.get("/api/v1/claims").status_code == 401
    assert (
        client.get("/api/v1/claims", headers={"Authorization": "Bearer garbage"}).status_code == 401
    )
    expired = jwt.encode(
        {"sub": "1", "exp": dt.datetime.now(dt.UTC) - dt.timedelta(minutes=1)},
        get_settings().jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    r = client.get("/api/v1/claims", headers={"Authorization": f"Bearer {expired}"})
    assert r.status_code == 401 and "expired" in r.json()["detail"]
