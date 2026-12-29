"""Module 1. Finds suspicious customers with rules plus an Isolation Forest, then writes the alert queue.

This runs as a batch job (`make alerts`). The API and worker only read alerts.json, so the
deployed image does not need scikit-learn and starts faster.
"""

import json
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from statistics import median

from .data import Bank, load_bank

ALERTS_FILE = Path(__file__).with_name("alerts.json")
MIN_HISTORY = 10


def build_features(bank: Bank) -> list[dict]:
    """One row per transaction per bank customer, using only what was known at that moment.

    Walking the transactions in time order prevents leakage: a payment never sees its own future.
    """
    history: dict = defaultdict(lambda: {"amounts": [], "devices": set(), "payees": set(), "out": [], "in": []})
    rows = []
    for t in bank.txns:
        for account, outbound in ((t.src, True), (t.dst, False)):
            if account not in bank.owner:
                continue
            h = history[account]
            med = median(h["amounts"]) if h["amounts"] else t.amount
            hour_ago, two_hours_ago, three_days_ago = (t.ts - timedelta(hours=x) for x in (1, 2, 72))
            recent_in = [x for x in h["in"] if x.ts >= two_hours_ago]
            near_limit = [x for x in h["in"] if x.ts >= three_days_ago and x.src == "CASH" and 45_000 <= x.amount < 50_000]
            rows.append({
                "txn": t, "account": account, "outbound": outbound,
                "enough_history": len(h["amounts"]) >= MIN_HISTORY,
                "amount_ratio": t.amount / med,
                "new_device": outbound and t.device not in h["devices"],
                "new_payee": outbound and t.dst not in h["payees"],
                "night": t.ts.hour < 6,
                "out_last_hour": 1 + sum(x.ts >= hour_ago for x in h["out"]) if outbound else 0,
                "pass_through": outbound and any(0.9 <= t.amount / x.amount <= 1 for x in recent_in),
                "near_limit_cash": len(near_limit) + int(t.src == "CASH" and 45_000 <= t.amount < 50_000),
            })
            if outbound:
                h["amounts"].append(t.amount)
                h["devices"].add(t.device)
                h["payees"].add(t.dst)
            h["out" if outbound else "in"].append(t)
    return rows


def rule_hits(r: dict) -> list[str]:
    hits = []
    if r["enough_history"]:
        if r["new_device"] and r["amount_ratio"] > 2:
            hits.append("new_device_high_amount")
        if r["night"] and r["new_payee"]:
            hits.append("night_new_payee")
        if r["outbound"] and r["amount_ratio"] > 6:
            hits.append("amount_spike")
        if r["pass_through"]:
            hits.append("rapid_pass_through")
        if r["out_last_hour"] >= 3 and r["amount_ratio"] > 2:
            hits.append("burst")
    if r["txn"].src == "CASH" and r["near_limit_cash"] >= 3:
        hits.append("cash_near_reporting_limit")
    return hits


def anomaly_scores(rows: list[dict]) -> list[float]:
    """Isolation Forest percentile: 1.0 is the most unusual transaction in the bank."""
    import numpy as np
    from sklearn.ensemble import IsolationForest

    x = np.array([[
        np.log1p(r["amount_ratio"]), r["new_device"], r["new_payee"], r["night"],
        r["out_last_hour"], r["pass_through"], r["near_limit_cash"],
    ] for r in rows], dtype=float)
    raw = -IsolationForest(n_estimators=200, random_state=7).fit(x).score_samples(x)
    return list(raw.argsort().argsort() / (len(raw) - 1))


def detect(bank: Bank) -> list[dict]:
    """At most one alert per customer, built from that customer's riskiest transaction."""
    rows = build_features(bank)
    best: dict = {}
    for r, iso in zip(rows, anomaly_scores(rows), strict=True):
        hits = rule_hits(r)
        if not hits:
            continue  # the forest ranks alerts; it does not raise them, because it cannot explain itself
        customer = bank.owner[r["account"]]
        score = round(0.6 * min(1, len(hits) / 3) + 0.4 * float(iso), 3)
        found = best.setdefault(customer, {"score": -1.0, "rules": set()})
        found["rules"].update(hits)
        found["last_ts"] = r["txn"].ts
        if score > found["score"]:
            found.update(score=score, txn=r["txn"], account=r["account"])
    ranked = sorted(best.items(), key=lambda kv: (-kv[1]["score"], kv[0]))
    return [{
        "alert_id": f"AL-{i:03d}", "customer_id": c, "account_id": a["account"], "txn_id": a["txn"].id,
        "score": a["score"], "rules": sorted(a["rules"]),
        "as_of": (a["last_ts"] + timedelta(hours=6)).strftime("%Y-%m-%d %H:%M"),
    } for i, (c, a) in enumerate(ranked, 1)]


def load_alerts() -> list[dict]:
    return json.loads(ALERTS_FILE.read_text())


if __name__ == "__main__":
    bank = load_bank()
    alerts = detect(bank)
    ALERTS_FILE.write_text(json.dumps(alerts, indent=1) + "\n")
    found = {a["customer_id"] for a in alerts}
    fraud = {c for c, kind in bank.ground_truth.items() if kind != "none"}
    print(f"{len(bank.txns)} transactions -> {len(alerts)} alerts")
    print(f"fraud customers caught: {len(found & fraud)}/{len(fraud)}   alert precision: {len(found & fraud) / len(found):.0%}")
