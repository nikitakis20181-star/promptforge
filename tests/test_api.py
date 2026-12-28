import asyncio
import hashlib
import hmac
import json
import time

import pytest
from fastapi.testclient import TestClient

from promptforge.api import create_app
from promptforge.config import PLANS, Settings
from promptforge.llm import MockLLM

BODY = {"task": "Summarise a support ticket in one sentence", "population": 10,
        "generations": 1}


@pytest.fixture
def client(tmp_path):
    settings = Settings(provider="mock", db_path=str(tmp_path / "t.db"),
                        stripe_webhook_secret="whsec_test")
    with TestClient(create_app(settings)) as c:
        yield c


def auth(client, plan="freelancer", active=True):
    account_id, key = client.app.state.db.create_account("a@b.co", plan, active)
    return account_id, {"Authorization": f"Bearer {key}"}


def wait(client, headers, run_id):
    for _ in range(200):
        run = client.get(f"/v1/optimizations/{run_id}", headers=headers).json()
        if run["status"] != "running":
            return run
        time.sleep(0.02)
    raise AssertionError("run did not finish")


def test_full_run_and_isolation(client):
    _, headers = auth(client)
    run_id = client.post("/v1/optimizations", json=BODY, headers=headers).json()["id"]
    run = wait(client, headers, run_id)
    assert run["status"] == "done", run["error"]
    assert len(run["result"]["top"]) == 3
    _, other = auth(client)
    assert client.get(f"/v1/optimizations/{run_id}", headers=other).status_code == 404


def test_auth_limits_and_quota(client, monkeypatch):
    assert client.post("/v1/optimizations", json=BODY).status_code == 401
    _, headers = auth(client)
    big = {**BODY, "population": 150}
    assert client.post("/v1/optimizations", json=big, headers=headers).status_code == 403
    monkeypatch.setitem(PLANS["freelancer"], "runs_per_month", 1)
    run_id = client.post("/v1/optimizations", json=BODY, headers=headers).json()["id"]
    assert client.post("/v1/optimizations", json=BODY, headers=headers).status_code == 429
    wait(client, headers, run_id)


def test_team_seats(client):
    _, solo = auth(client)
    assert client.post("/v1/team/keys", headers=solo).status_code == 403
    _, team = auth(client, "team")
    assert client.post("/v1/team/keys", headers=team).status_code == 201


def send(client, event, secret="whsec_test"):
    payload = json.dumps(event).encode()
    ts = str(int(time.time()))
    sig = hmac.new(secret.encode(), ts.encode() + b"." + payload, hashlib.sha256).hexdigest()
    return client.post("/billing/webhook", content=payload,
                       headers={"Stripe-Signature": f"t={ts},v1={sig}"})


def test_stripe_webhook_activates_and_cancels(client):
    account_id, headers = auth(client, active=False)
    assert client.get("/v1/me", headers=headers).status_code == 401
    paid = {"type": "checkout.session.completed", "data": {"object": {
        "client_reference_id": str(account_id), "payment_status": "paid",
        "subscription": "sub_1"}}}
    assert send(client, paid, secret="wrong").status_code == 400
    assert send(client, paid).status_code == 200
    assert client.get("/v1/me", headers=headers).status_code == 200
    send(client, {"type": "customer.subscription.deleted",
                  "data": {"object": {"id": "sub_1"}}})
    assert client.get("/v1/me", headers=headers).status_code == 401


def test_checkout_unconfigured(client):
    r = client.post("/billing/checkout", json={"email": "a@b.co", "plan": "team"})
    assert r.status_code == 503


def test_history_delete_keeps_quota_and_audit(client):
    _, headers = auth(client)
    run_id = client.post("/v1/optimizations", json=BODY, headers=headers).json()["id"]
    wait(client, headers, run_id)
    assert client.get("/v1/optimizations", headers=headers).json()[0]["id"] == run_id
    assert client.delete(f"/v1/optimizations/{run_id}", headers=headers).status_code == 204
    assert client.get("/v1/optimizations", headers=headers).json() == []
    assert client.get("/v1/me", headers=headers).json()["runs_used"] == 1
    actions = [a["action"] for a in client.get("/v1/audit", headers=headers).json()]
    assert actions == ["run.delete", "run.create"]


def test_cancel(client, monkeypatch):
    async def slow(self, system, user, *, meta=False):
        await asyncio.sleep(30)

    monkeypatch.setattr(MockLLM, "complete", slow)
    _, headers = auth(client)
    run_id = client.post("/v1/optimizations", json=BODY, headers=headers).json()["id"]
    url = f"/v1/optimizations/{run_id}"
    assert client.delete(url, headers=headers).status_code == 409
    assert client.post(url + "/cancel", headers=headers).status_code == 200
    assert client.get(url, headers=headers).json()["status"] == "cancelled"
    _, other = auth(client)
    assert client.post(url + "/cancel", headers=other).status_code == 404


def test_rotate_key(client):
    _, headers = auth(client)
    new = client.post("/v1/keys/rotate", headers=headers).json()["api_key"]
    assert client.get("/v1/me", headers=headers).status_code == 401
    assert client.get("/v1/me", headers={"Authorization": f"Bearer {new}"}).status_code == 200
