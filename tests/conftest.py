import pytest
from langgraph.checkpoint.memory import InMemorySaver

from fraud_agents.config import Settings
from fraud_agents.data import load_bank
from fraud_agents.detection import load_alerts
from fraud_agents.graph import build_graph
from fraud_agents.llm import ScriptedLLM

ALERTS = {a["alert_id"]: a for a in load_alerts()}


def alert_for(typology: str, skip: int = 0) -> dict:
    truth = load_bank().ground_truth
    return [a for a in ALERTS.values() if truth[a["customer_id"]] == typology][skip]


@pytest.fixture
def run():
    def _run(alert, llm=None, **settings):
        graph = build_graph(llm or ScriptedLLM(), Settings(**settings), InMemorySaver())
        config = {"configurable": {"thread_id": "t"}}
        return graph.invoke({"alert": alert}, config), graph, config
    return _run
