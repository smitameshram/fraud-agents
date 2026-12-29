"""A pretend Gemini server. It checks what we send and answers like the real one, without a network or a key."""

import json

import httpx
import pytest
from conftest import alert_for

from fraud_agents.config import Settings
from fraud_agents.llm import GeminiLLM, ScriptedLLM

USAGE = {"promptTokenCount": 1000, "cachedContentTokenCount": 400, "candidatesTokenCount": 50, "thoughtsTokenCount": 30}


def call_part(name, args, i):
    return {"functionCall": {"id": f"g{i}", "name": name, "args": args}, "thoughtSignature": "c2ln"}


class FakeGemini:
    def __init__(self):
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        names = [f["name"] for t in body.get("tools", []) for f in t["functionDeclarations"]]
        if "submit_review" in names:
            parts = [call_part("submit_review", {"approved": True, "issues": []}, 9)]
        elif not names:
            parts = [{"text": "thinking", "thought": True}, {"text": "## Summary\nA takeover."}]
        elif len(body["contents"]) == 1:
            parts = [call_part("trace_funds", {"account_id": "A001"}, 1), call_part("device_links", {"device_id": "D901"}, 2)]
        else:
            finding = {"verdict": "fraud", "typology": "account_takeover", "confidence": 0.9, "recommended_action": "freeze_account",
                       "claims": [{"text": "The payment was 12.2 times the median.", "evidence_ids": ["E2"]}]}
            parts = [call_part("submit_finding", finding, 3)]
        return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": parts}}], "usageMetadata": USAGE})


@pytest.fixture
def server():
    return FakeGemini()


def make(server, **kw):
    return GeminiLLM(Settings(gemini_api_key="x", gemini_rpm=60_000, **kw), transport=httpx.MockTransport(server))


def test_whole_case_runs_on_gemini(run, server):
    state, *_ = run(alert_for("account_takeover"), make(server))
    assert state["finding"]["typology"] == "account_takeover" and state["report"].startswith("## Summary\nA takeover")
    assert state["llm_calls"] == 4 and state["tokens_cached"] == 1600 and state["tokens_out"] == 320


def test_tool_calls_go_back_signed_and_answered(run, server):
    run(alert_for("account_takeover"), make(server))
    user, model, answers = server.requests[1]["contents"]
    assert [p["thoughtSignature"] for p in model["parts"]] == ["c2ln", "c2ln"]
    assert [(p["functionResponse"]["id"], p["functionResponse"]["name"]) for p in answers["parts"]] == \
           [("g1", "trace_funds"), ("g2", "device_links")]


def test_reviewer_is_forced_to_answer_with_its_tool(run, server):
    run(alert_for("account_takeover"), make(server))
    config = server.requests[2]["toolConfig"]["functionCallingConfig"]
    assert config == {"mode": "ANY", "allowedFunctionNames": ["submit_review"]}


def test_calls_are_spaced_out(monkeypatch, server):
    llm, waits = make(server), []
    llm.gap = 6
    monkeypatch.setattr("fraud_agents.llm.time.sleep", waits.append)
    for _ in range(3):
        llm._wait_for_slot()
    assert waits[0] == 0 and 5 < waits[1] <= 6 and 11 < waits[2] <= 12


def test_missing_key_is_explained_and_never_printed():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiLLM(Settings(gemini_api_key=""))
    assert "s3cret" not in repr(Settings(gemini_api_key="s3cret"))


def test_scripted_is_still_the_default():
    from fraud_agents.llm import make_llm
    assert isinstance(make_llm(Settings(llm_provider="scripted")), ScriptedLLM)
