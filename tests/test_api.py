import pytest
from fastapi.testclient import TestClient

from fraud_agents import api

ANALYST, APPROVER = {"x-api-key": "local-analyst"}, {"x-api-key": "local-approver"}


@pytest.fixture
def client():
    api.deps.cache_clear()
    return TestClient(api.app)


def test_keys_and_roles(client):
    assert client.get("/alerts").status_code == 422
    assert client.get("/alerts", headers={"x-api-key": "wrong"}).status_code == 401
    assert len(client.get("/alerts", headers=ANALYST).json()) == 27


def test_full_case(client):
    opened = client.post("/cases", json={"alert_id": "AL-001"}, headers=ANALYST)
    assert opened.status_code == 202 and opened.json()["status"] == "AWAITING_APPROVAL"
    assert client.post("/cases", json={"alert_id": "AL-001"}, headers=ANALYST).json()["created"] is False
    url, body = "/cases/case-AL-001/decision", {"action": "freeze_account", "comment": "clear takeover"}
    assert client.post(url, json=body, headers=ANALYST).status_code == 403
    assert client.post(url, json=body, headers=APPROVER).json()["status"] == "DONE"
    assert client.post(url, json=body, headers=APPROVER).status_code == 409
    case = client.get("/cases/case-AL-001", headers=ANALYST).json()
    assert case["result"]["decision"]["decided_by"] == "approver" and case["result"]["outcome"] == "freeze_account"


def test_bad_requests(client):
    assert client.post("/cases", json={"alert_id": "AL-999"}, headers=ANALYST).status_code == 404
    assert client.post("/cases", json={"alert_id": "x"}, headers=ANALYST).status_code == 422
    assert client.get("/cases/none", headers=ANALYST).status_code == 404
