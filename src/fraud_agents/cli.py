"""Try one case in the terminal:  python -m fraud_agents.cli AL-001 [--gemini | --bedrock] [--fault bad_number]"""

import argparse
import json
import os

from . import store as st
from .config import Settings
from .llm import ScriptedLLM, make_llm
from .memory import LocalMemory
from .service import CaseService


def main():
    p = argparse.ArgumentParser()
    p.add_argument("alert_id")
    p.add_argument("--gemini", action="store_true", help="use Google Gemini (needs GEMINI_API_KEY)")
    p.add_argument("--bedrock", action="store_true", help="use Amazon Bedrock (needs aws login and a quota)")
    p.add_argument("--fault", choices=["bad_number", "always_bad"], help="scripted model only: make it misbehave")
    p.add_argument("--evidence", action="store_true", help="print the evidence too")
    a = p.parse_args()
    if a.gemini or a.bedrock:
        os.environ["LLM_PROVIDER"] = "gemini" if a.gemini else "bedrock"
    s, store = Settings(), st.MemoryStore()
    service = CaseService(s, store, llm=ScriptedLLM(a.fault) if a.fault else make_llm(s),
                          memory=LocalMemory(".case_memory.json"))  # delete this file to forget
    if a.alert_id not in service.alerts:
        p.error(f"unknown alert, choose from {', '.join(service.alerts)}")

    store.create("local", a.alert_id)
    service.handle({"type": "start", "case_id": "local"})
    case = store.get("local")
    show(case, a.evidence)
    if case["status"] == st.WAITING:
        print("\nA person must decide:", " ".join(case["result"]["approval_reasons"]))
        action = input("freeze_account / monitor / close_alert > ").strip()
        if action not in ("freeze_account", "monitor", "close_alert"):
            p.error("not a valid action")
        comment = input("why > ").strip()
        service.handle({"type": "decision", "case_id": "local",
                        "decision": {"action": action, "comment": comment, "decided_by": "you"}})
        print("\nOutcome:", store.get("local")["result"]["outcome"])


def show(case: dict, evidence: bool):
    r = case["result"]
    if evidence:
        print(json.dumps(r["evidence"], indent=1))
    print("--- steps ---")
    for x in r["audit"]:
        print(f"{x['step']:<12}", {k: v for k, v in x.items() if k not in ("at", "step")})
    print(f"--- report ---\n{r['report']}\n--- usage ---\n{r['usage']}\nstatus: {case['status']}")


if __name__ == "__main__":
    main()
