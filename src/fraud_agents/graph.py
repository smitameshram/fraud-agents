"""Module 5. The workflow. LangGraph decides the order; the agents only fill in their own step.

investigate -> fact_check -> review -> report -> policy -> (human_approval) -> act
     ^------------- issues -------------'
"""

import json
import logging
import operator
from datetime import UTC, datetime
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import agents
from .agents import BudgetExceeded, Meter
from .config import Settings
from .data import load_bank
from .guardrails import approval_reasons, check_finding, check_report
from .llm import LLM
from .memory import CaseMemory, entities
from .tools import CaseTools

log = logging.getLogger("fraud_agents")


class CaseState(TypedDict, total=False):
    alert: dict
    evidence: dict
    finding: dict | None
    issues: list[str]
    revisions: int
    report: str
    approval_reasons: list[str]
    decision: dict
    outcome: str
    # Reducers: each node returns only what it added, and LangGraph appends or sums it.
    tokens_in: Annotated[int, operator.add]
    tokens_out: Annotated[int, operator.add]
    tokens_cached: Annotated[int, operator.add]
    llm_calls: Annotated[int, operator.add]
    audit: Annotated[list[dict], operator.add]


def _audit(step: str, **detail) -> list[dict]:
    entry = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "step": step, **detail}
    log.info(json.dumps({"event": "case_step", **entry}, default=str))
    return [entry]


def build_graph(llm: LLM, s: Settings, checkpointer, with_review: bool = True, memory: CaseMemory | None = None):
    bank = load_bank()

    def meter(state: CaseState) -> Meter:
        return Meter(state.get("tokens_in", 0) + state.get("tokens_out", 0), s.max_case_tokens)

    def usage(m: Meter) -> dict:
        return {"tokens_in": m.tokens_in, "tokens_cached": m.tokens_cached, "tokens_out": m.tokens_out, "llm_calls": m.calls}

    def first_evidence(tools: CaseTools) -> dict:
        alert = tools.alert_context()
        found = [{"tool": "alert", "facts": alert}]
        if s.prefetch:
            found += tools.prefetch()
        if memory and (past := memory.recall(entities(alert))):
            found.append({"tool": "past_decisions", "facts": {"cases": past}})
        return {f"E{i}": e for i, e in enumerate(found, 1)}

    def reasons_for_a_person(state: CaseState) -> list[str]:
        amount = state["evidence"]["E1"]["facts"]["flagged_txn"]["amount"]
        return approval_reasons(state.get("finding"), state["evidence"], amount, state.get("issues", []), s)

    def investigate(state: CaseState) -> dict:
        tools, m = CaseTools(bank, state["alert"]), meter(state)
        evidence = state.get("evidence") or first_evidence(tools)
        try:
            finding, evidence = agents.investigate(llm, m, tools, evidence, state.get("issues", []),
                                                   state.get("finding"), s)
            issues = [] if finding else ["No valid finding within the allowed tool rounds."]
        except BudgetExceeded as e:
            finding, issues = state.get("finding"), [f"Token budget reached: {e}"]
        return {"evidence": evidence, "finding": finding, "issues": issues, **usage(m),
                "audit": _audit("investigate", verdict=finding and finding["verdict"], evidence=sorted(evidence), issues=issues)}

    def fact_check(state: CaseState) -> dict:
        issues = check_finding(state["finding"], state["evidence"])
        return {"issues": issues, "revisions": state.get("revisions", 0) + bool(issues),
                "audit": _audit("fact_check", issues=issues)}

    def review(state: CaseState) -> dict:
        m = meter(state)
        try:
            issues = agents.review(llm, m, state["finding"], state["evidence"])["issues"]
        except BudgetExceeded as e:
            issues = [f"Token budget reached: {e}"]
        return {"issues": issues, "revisions": state.get("revisions", 0) + bool(issues), **usage(m),
                "audit": _audit("review", issues=issues)}

    def report(state: CaseState) -> dict:
        finding, issues, m = state.get("finding"), state.get("issues", []), meter(state)
        text, source = agents.template_report(finding, issues), "template"
        # Nobody is waiting to read a case that will close by itself, so the template will do and a model call is saved.
        if finding and not issues and reasons_for_a_person(state):
            try:
                draft = agents.write_report(llm, m, finding, state["evidence"])
                if draft and not check_report(draft, finding, state["evidence"]):
                    text, source = draft, "model"
            except BudgetExceeded:
                pass
        return {"report": text, **usage(m), "audit": _audit("report", source=source)}

    def policy(state: CaseState) -> dict:
        reasons = reasons_for_a_person(state)
        return {"approval_reasons": reasons, "audit": _audit("policy", needs_human=bool(reasons), reasons=reasons)}

    def human_approval(state: CaseState) -> dict:
        # interrupt() saves the state and ends the run. Later, Command(resume=decision) re-runs this node from its
        # first line and interrupt() returns the decision. So nothing with a side effect may come before it.
        decision = interrupt({"report": state["report"], "reasons": state["approval_reasons"]})
        return {"decision": decision, "audit": _audit("human_decision", **decision)}

    def act(state: CaseState) -> dict:
        if "decision" in state:
            action = state["decision"]["action"]
        else:
            action = state["finding"]["recommended_action"]
        # Simulated. A real system would call the core banking API here with the case ID as an idempotency key.
        return {"outcome": action, "audit": _audit("act", action=action, by="human" if "decision" in state else "policy")}

    def after_check(next_step: str):
        def route(state: CaseState) -> str:
            if not state["issues"]:
                return next_step
            return "investigate" if state["revisions"] <= s.max_revisions else "report"
        return route

    g = StateGraph(CaseState)
    for node in (investigate, fact_check, review, report, policy, human_approval, act):
        g.add_node(node.__name__, node)
    g.add_edge(START, "investigate")
    g.add_conditional_edges("investigate", lambda st: "report" if st["issues"] else "fact_check", ["report", "fact_check"])
    checked = "review" if with_review else "report"
    g.add_conditional_edges("fact_check", after_check(checked), list({"investigate", "report", checked}))
    g.add_conditional_edges("review", after_check("report"), ["investigate", "report"])
    g.add_edge("report", "policy")
    g.add_conditional_edges("policy", lambda st: "human_approval" if st["approval_reasons"] else "act", ["human_approval", "act"])
    g.add_edge("human_approval", "act")
    g.add_edge("act", END)
    return g.compile(checkpointer=checkpointer)
