from conftest import alert_for
from langgraph.types import Command

from fraud_agents.llm import Reply, ScriptedLLM, ToolCall


def steps(state):
    return [x["step"] for x in state["audit"]]


def test_fraud_waits_for_a_person_then_acts(run):
    state, graph, config = run(alert_for("account_takeover"))
    assert graph.get_state(config).next == ("human_approval",) and "outcome" not in state
    state = graph.invoke(Command(resume={"action": "freeze_account", "comment": "ok", "decided_by": "a"}), config)
    assert state["outcome"] == "freeze_account" and steps(state)[-2:] == ["human_decision", "act"]


def test_small_legitimate_case_closes_without_a_person(run):
    state, *_ = run(alert_for("none", 5))
    assert state["outcome"] == "close_alert"


def test_made_up_figure_is_sent_back_and_fixed(run):
    state, *_ = run(alert_for("account_takeover"), ScriptedLLM("bad_number"))
    assert steps(state)[:4] == ["investigate", "fact_check", "investigate", "fact_check"]
    assert state["revisions"] == 1 and state["issues"] == []


def test_revisions_are_limited_then_a_person_decides(run):
    state, *_ = run(alert_for("none"), ScriptedLLM("always_bad"))
    assert steps(state).count("investigate") == 3
    assert state["approval_reasons"] and "outcome" not in state and "do not rely" in state["report"]


def test_token_budget_stops_the_case_and_asks_a_person(run):
    state, *_ = run(alert_for("account_takeover"), max_case_tokens=500)
    assert "budget" in state["issues"][0] and state["approval_reasons"] and "outcome" not in state


class Reviewing(ScriptedLLM):
    """Reviewer behaviour is set by the test."""
    def __init__(self, *answers):
        super().__init__()
        self.answers = list(answers)

    def converse(self, role, system, messages, tools, force):
        if role != "reviewer":
            return super().converse(role, system, messages, tools, force)
        args = self.answers.pop(0)
        return Reply({"role": "assistant", "content": []}, tool_calls=[ToolCall("r", "submit_review", args)])


def test_reviewer_can_send_work_back(run):
    llm = Reviewing({"approved": False, "issues": ["Explain the innocent case."]}, {"approved": True, "issues": []})
    state, *_ = run(alert_for("account_takeover"), llm)
    assert state["revisions"] == 1 and steps(state).count("review") == 2


def test_broken_reviewer_fails_closed(run):
    llm = Reviewing(*[{"nonsense": 1}] * 6)
    state, *_ = run(alert_for("none", 5), llm)
    assert "outcome" not in state and state["approval_reasons"]


class BadToolUser(ScriptedLLM):
    """Asks for an out-of-scope customer and a broken finding first, then behaves."""
    def __init__(self):
        super().__init__()
        self.seen = []

    def converse(self, role, system, messages, tools, force):
        if role == "investigator" and len(messages) == 1:
            calls = [ToolCall("x1", "customer_baseline", {"customer_id": "C060"}), ToolCall("x2", "submit_finding", {"verdict": "?"})]
            blocks = [{"toolUse": {"toolUseId": c.id, "name": c.name, "input": c.args}} for c in calls]
            return Reply({"role": "assistant", "content": blocks}, tool_calls=calls)
        if role == "investigator" and len(messages) == 3:
            self.seen = [b["toolResult"] for b in messages[2]["content"]]
            messages = messages[:1]
        return super().converse(role, system, messages, tools, force)


def test_model_mistakes_are_returned_as_errors_it_can_fix(run):
    llm = BadToolUser()
    state, *_ = run(alert_for("account_takeover"), llm)
    assert [r["toolUseId"] for r in llm.seen] == ["x1", "x2"] and {r["status"] for r in llm.seen} == {"error"}
    assert state["finding"]["verdict"] == "fraud"
