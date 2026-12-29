"""Module 6b. Runs a case. The worker, the command line and the tests all come through here."""

import json
import logging

from langgraph.types import Command

from . import store as st
from .config import Settings
from .detection import load_alerts
from .graph import build_graph
from .llm import LLM, make_llm
from .memory import CaseMemory, entities, make_memory

log = logging.getLogger("fraud_agents")


class CaseService:
    def __init__(self, s: Settings, store: st.CaseStore, llm: LLM | None = None, checkpointer=None,
                 memory: CaseMemory | None = None):
        self.s, self.store = s, store
        self.memory = memory or make_memory(s)
        self.graph = build_graph(llm or make_llm(s), s, checkpointer or st.make_checkpointer(s), memory=self.memory)
        self.alerts = {a["alert_id"]: a for a in load_alerts()}

    def handle(self, message: dict, last_attempt: bool = False) -> None:
        """message = {"type": "start" | "decision", "case_id": ..., "decision": {...}}. Safe to deliver twice."""
        case_id, starting = message["case_id"], message["type"] == "start"
        expected = st.QUEUED if starting else st.WAITING
        if not self.store.claim(case_id, expected):
            log.info(json.dumps({"event": "duplicate_ignored", "case_id": case_id}))
            return
        try:
            self._run(case_id, None if starting else message["decision"])
        except Exception:
            # Put the case back so the queue's retry can claim it, or mark it failed on the last attempt.
            self.store.save(case_id, st.FAILED if last_attempt else expected)
            raise

    def _run(self, case_id: str, decision: dict | None) -> None:
        config = {"configurable": {"thread_id": case_id}}
        snapshot = self.graph.get_state(config)
        waiting = any(t.interrupts for t in snapshot.tasks)
        if decision and waiting:
            state = Command(resume=decision)
        elif snapshot.next and not waiting:
            state = None  # a previous attempt died part way: carry on from the last saved step
        elif snapshot.values:
            state = False  # already finished or already waiting; only the case row is behind
        else:
            state = {"alert": self.alerts[self.store.get(case_id)["alert_id"]]}
        if state is not False:
            self.graph.invoke(state, config)
        snapshot = self.graph.get_state(config)
        if not snapshot.next:
            self._learn(case_id, snapshot.values)
        self.store.save(case_id, st.WAITING if snapshot.next else st.DONE, self._result(snapshot.values))

    def _learn(self, case_id: str, v: dict) -> None:
        if "decision" in v:  # a person decided. Automatic closures are not remembered.
            alert = v["evidence"]["E1"]["facts"]
            fact = {"alert_id": alert["alert_id"], "decision": v["decision"]["action"],
                    "typology": v["finding"]["typology"] if v.get("finding") else "none"}
            self.memory.remember(case_id, entities(alert), fact)

    def _result(self, v: dict) -> dict:
        cost = self.s.cost(v["tokens_in"], v["tokens_cached"], v["tokens_out"])
        return {
            "finding": v.get("finding"), "report": v.get("report"), "evidence": v.get("evidence"),
            "approval_reasons": v.get("approval_reasons", []), "decision": v.get("decision"), "outcome": v.get("outcome"),
            "audit": v.get("audit", []),
            "usage": {"llm_calls": v["llm_calls"], "tokens_in": v["tokens_in"], "tokens_cached": v["tokens_cached"],
                      "tokens_out": v["tokens_out"],
                      "estimated_usd": round(cost, 5), "model": self.s.model_name},
        }


class InlineQueue:
    """Local stand-in for SQS: runs the work at once, in the same process."""

    def __init__(self, service: CaseService):
        self.service = service

    def send(self, message: dict) -> None:
        self.service.handle(message)
