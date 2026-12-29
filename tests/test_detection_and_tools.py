import json

import pytest
from conftest import ALERTS, alert_for

from fraud_agents.data import load_bank
from fraud_agents.detection import detect
from fraud_agents.tools import CaseTools, ToolError


def test_alert_file_is_up_to_date():
    fresh = {a["alert_id"]: a for a in detect(load_bank())}
    assert {k: (a["customer_id"], a["rules"]) for k, a in fresh.items()} == \
           {k: (a["customer_id"], a["rules"]) for k, a in ALERTS.items()}


def test_detector_catches_all_fraud():
    fraud = {c for c, kind in load_bank().ground_truth.items() if kind != "none"}
    assert fraud <= {a["customer_id"] for a in ALERTS.values()}


def _tools(alert):
    t = CaseTools(load_bank(), alert)
    return t, {"E1": {"tool": "alert", "facts": t.alert_context()}}


def test_tools_never_see_the_future():
    t, _ = _tools(alert_for("account_takeover"))
    assert max(x.ts for x in t.txns) <= t.as_of


def test_structuring_window_covers_the_deposits():
    """Regression: the window was once anchored on as_of and slid past the deposits for one customer."""
    for i in range(4):
        t, ev = _tools(alert_for("structuring", i))
        facts = t.call("recent_activity", {"account_id": t.alert["account_id"]}, ev)
        assert facts["cash_deposits_45000_to_50000"] >= 3


@pytest.mark.parametrize("name,args", [
    ("customer_baseline", {"customer_id": "C060"}),           # a real customer, but not part of this case
    ("customer_baseline", {"customer_id": "C001 OR 1=1"}),
    ("customer_baseline", {}),
    ("delete_account", {"account_id": "A001"}),
])
def test_tools_reject_what_the_model_should_not_ask(name, args):
    t, ev = _tools(ALERTS["AL-001"])
    with pytest.raises(ToolError):
        t.call(name, args, ev)


def test_mule_money_is_traced_from_every_member_of_the_ring():
    for i in range(6):
        t, ev = _tools(alert_for("mule_network", i))
        assert t.call("trace_funds", {"account_id": t.alert["account_id"]}, ev)["rapid_hop_count"] == 3


def test_labels_never_reach_the_agents():
    for alert in ALERTS.values():
        _, ev = _tools(alert)
        assert not any(w in json.dumps(ev) for w in ("account_takeover", "mule_network", "structuring", "ground_truth"))
