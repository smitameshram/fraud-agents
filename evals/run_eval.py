"""Module 5b. Scores the whole workflow against ground truth and fails the build if it drops below the gates.

python evals/run_eval.py                       scripted model, free: proves the pipeline works, not the model
python evals/run_eval.py --llm gemini          the real score (or --llm bedrock)
python evals/run_eval.py --llm gemini --no-review    is the reviewer worth its cost?

Practise measuring speed for free, with a stand-in that takes 300 ms a call:
SCRIPTED_LATENCY_MS=300 python evals/run_eval.py --workers 4
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GATES = {"fraud_recall": 0.90, "false_positives_cleared": 0.60, "typology_accuracy": 0.80, "auto_closed_fraud": 0}


def percentile(rows: list[dict], q: float) -> float:
    """Nearest rank. An average hides the slow cases; p95 shows them."""
    ordered = sorted(r["seconds"] for r in rows)
    return ordered[math.ceil(q * len(ordered)) - 1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llm", choices=["scripted", "gemini", "bedrock"], default="scripted")
    p.add_argument("--no-review", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="only every k-th alert, to give about this many")
    p.add_argument("--workers", type=int, default=1, help="cases at once. Try 1, 2, 4 and watch throughput and p95")
    p.add_argument("--out", default="eval_results.json")
    a = p.parse_args()
    os.environ["LLM_PROVIDER"] = a.llm

    from langgraph.checkpoint.memory import InMemorySaver

    from fraud_agents.config import Settings
    from fraud_agents.data import load_bank
    from fraud_agents.detection import load_alerts
    from fraud_agents.graph import build_graph
    from fraud_agents.llm import make_llm

    s = Settings()
    graph = build_graph(make_llm(s), s, InMemorySaver(), with_review=not a.no_review)
    truth, alerts = load_bank().ground_truth, load_alerts()
    if a.limit:
        alerts = alerts[:: max(1, len(alerts) // a.limit)]

    def run_case(alert: dict) -> dict:
        t0 = time.time()
        r = graph.invoke({"alert": alert}, {"configurable": {"thread_id": alert["alert_id"]}})
        finding = r.get("finding") or {"verdict": "inconclusive", "typology": "none"}
        row = {
            "alert_id": alert["alert_id"], "truth": truth.get(alert["customer_id"], "none"), "verdict": finding["verdict"],
            "typology": finding["typology"], "outcome": r.get("outcome", "human"), "revisions": r.get("revisions", 0),
            "open_issues": r["issues"], "seconds": round(time.time() - t0, 3), "tokens_in": r["tokens_in"],
            "tokens_cached": r["tokens_cached"], "tokens_out": r["tokens_out"], "llm_calls": r["llm_calls"],
        }
        print(f"{row['alert_id']}  truth={row['truth']:<17} verdict={row['verdict']:<13} {row['typology']:<17} -> {row['outcome']}")
        return row

    started = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(run_case, alerts))
    minutes = (time.time() - started) / 60

    fraud = [r for r in rows if r["truth"] != "none"]
    legit = [r for r in rows if r["truth"] == "none"]
    share = lambda xs, f: round(sum(map(f, xs)) / len(xs), 3) if xs else 1.0  # noqa: E731
    cost = sum(s.cost(r["tokens_in"], r["tokens_cached"], r["tokens_out"]) for r in rows)
    metrics = {
        "fraud_recall": share(fraud, lambda r: r["verdict"] == "fraud"),
        "false_positives_cleared": share(legit, lambda r: r["verdict"] == "legitimate"),
        "typology_accuracy": share(fraud, lambda r: r["typology"] == r["truth"]),
        "auto_closed_fraud": sum(r["outcome"] == "close_alert" for r in fraud),
        "handled_without_human": share(rows, lambda r: r["outcome"] != "human"),
        "average_revisions": round(sum(r["revisions"] for r in rows) / len(rows), 2),
        "model_calls_per_case": round(sum(r["llm_calls"] for r in rows) / len(rows), 1),
        "input_tokens_from_cache": round(sum(r["tokens_cached"] for r in rows) / sum(r["tokens_in"] for r in rows), 3),
        "p50_seconds": percentile(rows, 0.50),
        "p95_seconds": percentile(rows, 0.95),
        "cases_per_minute": round(len(rows) / minutes, 1),
        "estimated_usd_per_case": round(cost / len(rows), 5),
    }
    failed = [k for k, gate in GATES.items() if (metrics[k] > gate if k == "auto_closed_fraud" else metrics[k] < gate)]
    model = s.model_name if a.llm != "scripted" else "scripted (NOT a model score)"
    Path(a.out).write_text(json.dumps({"model": model, "review": not a.no_review, "metrics": metrics, "failed_gates": failed,
                                       "rows": rows}, indent=1))
    print(f"\nModel: {model}   cases: {len(rows)}")
    for k, v in metrics.items():
        print(f"  {k:<34}{v:<9}{'gate ' + str(GATES[k]) if k in GATES else ''}{'  FAILED' if k in failed else ''}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
