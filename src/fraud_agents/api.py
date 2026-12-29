"""Module 6c. The HTTP API. It only validates, records and queues. The slow agent work happens in the worker,
because API Gateway gives up on a request after 30 seconds."""

import hmac
import logging
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import store as st
from .config import Settings
from .detection import load_alerts

logging.basicConfig(format="%(message)s")
logging.getLogger("fraud_agents").setLevel(logging.INFO)

app = FastAPI(title="Fraud investigation agents", version="1.0")


@lru_cache(maxsize=1)
def deps():
    s = Settings()
    store = st.make_store(s)
    if s.queue_url:
        return s, store, st.SqsQueue(s.queue_url, s.region)
    from .service import CaseService, InlineQueue  # imported late: the API Lambda never loads LangGraph

    return s, store, InlineQueue(CaseService(s, store))


def role(x_api_key: Annotated[str, Header()]) -> str:
    s = deps()[0]
    for name, key in (("analyst", s.analyst_key), ("approver", s.approver_key)):
        if key and hmac.compare_digest(x_api_key.encode(), key.encode()):
            return name
    raise HTTPException(401, "Invalid API key")


Role = Annotated[str, Depends(role)]


class OpenCase(BaseModel):
    alert_id: str = Field(pattern=r"^AL-\d{3}$", examples=["AL-001"])


class Decision(BaseModel):
    action: Literal["freeze_account", "monitor", "close_alert"]
    comment: str = Field(min_length=5, max_length=500, description="Why. Kept in the audit trail.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/alerts")
def alerts(_: Role):
    return load_alerts()


@app.get("/cases")
def cases(_: Role):
    return [{k: c[k] for k in ("case_id", "alert_id", "status")} for c in deps()[1].list()]


@app.post("/cases", status_code=202)
def open_case(body: OpenCase, _: Role):
    _, store, queue = deps()
    if body.alert_id not in {a["alert_id"] for a in load_alerts()}:
        raise HTTPException(404, "No such alert")
    case_id = f"case-{body.alert_id}"
    created = store.create(case_id, body.alert_id)
    # Also re-queue a case that is still QUEUED: if an earlier send failed, calling again repairs it.
    if created or store.get(case_id)["status"] == st.QUEUED:
        queue.send({"type": "start", "case_id": case_id})
    return {"case_id": case_id, "status": store.get(case_id)["status"], "created": created}


@app.get("/cases/{case_id}")
def get_case(case_id: str, _: Role):
    case = deps()[1].get(case_id)
    if not case:
        raise HTTPException(404, "No such case")
    return {k: v for k, v in case.items() if k != "lease"}


@app.post("/cases/{case_id}/decision", status_code=202)
def decide(case_id: str, body: Decision, who: Role):
    if who != "approver":
        raise HTTPException(403, "Only an approver can decide a case")
    _, store, queue = deps()
    case = store.get(case_id)
    if not case:
        raise HTTPException(404, "No such case")
    if case["status"] != st.WAITING:
        raise HTTPException(409, f"Case is {case['status']}, not awaiting approval")
    queue.send({"type": "decision", "case_id": case_id, "decision": {**body.model_dump(), "decided_by": who}})
    return {"case_id": case_id, "status": store.get(case_id)["status"]}
