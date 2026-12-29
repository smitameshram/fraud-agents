"""Module 2. The investigator's tools: read-only, scoped to the case, blind to anything after the alert.

Every successful call returns facts that are stored as numbered evidence (E1, E2, ...). Agents must cite those numbers.
"""

import re
import threading
from collections import Counter, OrderedDict
from datetime import datetime, timedelta
from statistics import median

from .data import Bank, Txn

ENTITY = re.compile(r"\b[ACDMX]\d{3}\b")


class ToolError(Exception):
    """A mistake the model can fix. It is returned to the model as an error result."""


def _spec(name: str, description: str, arg: str, pattern: str) -> dict:
    schema = {"type": "object", "properties": {arg: {"type": "string", "pattern": pattern}}, "required": [arg]}
    return {"toolSpec": {"name": name, "description": description, "inputSchema": {"json": schema}}}


TOOL_SPECS = [
    _spec("customer_baseline", "Compare the flagged transaction with this customer's earlier behaviour: amounts, "
          "devices, payees, active hours.", "customer_id", "^C\\d{3}$"),
    _spec("recent_activity", "List the account's transactions from 72 hours before the flagged one up to the alert, with totals. Use it "
          "for bursts and repeated cash deposits.", "account_id", "^A\\d{3}$"),
    _spec("device_links", "List every customer who used a device. Many unrelated customers on one device suggests a "
          "mule ring; two may be a family.", "device_id", "^D\\d{3}$"),
    _spec("trace_funds", "Follow large money through an account and onwards, hop by hop, with the share passed on and "
          "the minutes between hops.", "account_id", "^A\\d{3}$"),
]


class ToolCache:
    """Remembers recent tool results in this process, dropping the least recently used.

    The key holds the alert's flagged transaction and time. A key of only (tool, customer) would be wrong: it could
    hand one case facts from after its own alert. Verdicts are never cached.
    """

    def __init__(self, size: int = 512):
        self.size, self.rows, self.lock = size, OrderedDict(), threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: tuple, compute):
        with self.lock:
            if key in self.rows:
                self.hits += 1
                self.rows.move_to_end(key)
                return self.rows[key]
            self.misses += 1
        value = compute()
        with self.lock:
            self.rows[key] = value
            if len(self.rows) > self.size:
                self.rows.popitem(last=False)
        return value


CACHE = ToolCache()


class CaseTools:
    def __init__(self, bank: Bank, alert: dict):
        self.alert = alert
        self.as_of = datetime.strptime(alert["as_of"], "%Y-%m-%d %H:%M")
        self.owner = bank.owner
        # Point-in-time view: nothing after as_of exists for the agents.
        self.txns = [t for t in bank.txns if t.ts <= self.as_of]
        self.flagged = next(t for t in self.txns if t.id == alert["txn_id"])

    def alert_context(self) -> dict:
        return {**{k: v for k, v in self.alert.items() if k != "txn_id"}, "flagged_txn": self.flagged.public()}

    def call(self, name: str, args: dict, evidence: dict | str) -> dict:
        """Run a tool the model asked for. The model's input is never trusted."""
        spec = next((s["toolSpec"] for s in TOOL_SPECS if s["toolSpec"]["name"] == name), None)
        if spec is None:
            raise ToolError(f"unknown tool {name}")
        (arg, rule), = spec["inputSchema"]["json"]["properties"].items()
        value = args.get(arg)
        if not isinstance(value, str) or not re.fullmatch(rule["pattern"], value):
            raise ToolError(f"{arg} must match {rule['pattern']}")
        # Case scope: only entities already seen in this case may be looked up.
        if value not in set(ENTITY.findall(str(evidence))):
            raise ToolError(f"{value} is outside this case")
        return self.lookup(name, value)

    def lookup(self, name: str, value: str) -> dict:
        key = (name, value, self.alert["as_of"], self.flagged.id)
        return CACHE.get(key, lambda: getattr(self, name)(value))

    def prefetch(self) -> list[dict]:
        """Facts that every investigation needs. Fetching them in code saves the model calls that would ask for them."""
        return [{"tool": n, "facts": self.lookup(n, self.alert[k])}
                for n, k in (("customer_baseline", "customer_id"), ("recent_activity", "account_id"))]

    def _outgoing(self, account: str) -> list[Txn]:
        return [t for t in self.txns if t.src == account]

    def customer_baseline(self, customer_id: str) -> dict:
        account = next(a for a, c in self.owner.items() if c == customer_id)
        cutoff = self.flagged.ts - timedelta(hours=72)  # keep the suspicious burst itself out of "normal"
        past = [t for t in self._outgoing(account) if t.ts < cutoff]
        f = self.flagged
        med = int(median(t.amount for t in past))
        out = {
            "customer_id": customer_id, "past_payments": len(past), "median_amount": med,
            "largest_past_amount": max(t.amount for t in past),
            "active_hours": [min(t.ts.hour for t in past), max(t.ts.hour for t in past)],
            "known_devices": sorted({t.device for t in past}),
        }
        if f.src == account:
            out |= {
                "flagged_amount": f.amount, "flagged_amount_vs_median": round(f.amount / med, 1),
                "flagged_hour": f.ts.hour, "flagged_device_known": f.device in out["known_devices"],
                "flagged_payee_known": f.dst in {t.dst for t in past},
            }
        return out

    def recent_activity(self, account_id: str) -> dict:
        # Anchor on the flagged transaction. Anchoring on as_of can slide the window past the evidence.
        start = self.flagged.ts - timedelta(hours=72)
        rows = [t for t in self.txns if account_id in (t.src, t.dst) and t.ts >= start]
        cash = [t.amount for t in rows if t.src == "CASH" and 45_000 <= t.amount < 50_000]
        return {
            "account_id": account_id, "from": start.strftime("%Y-%m-%d %H:%M"), "to": self.alert["as_of"],
            "count": len(rows),
            "total_in": sum(t.amount for t in rows if t.dst == account_id),
            "total_out": sum(t.amount for t in rows if t.src == account_id),
            "cash_deposits_45000_to_50000": len(cash), "cash_deposits_total": sum(cash),
            "transactions": [t.public() for t in rows[-12:]],
        }

    def device_links(self, device_id: str) -> dict:
        use = Counter(self.owner[t.src] for t in self.txns if t.device == device_id and t.src in self.owner)
        return {
            "device_id": device_id, "customer_count": len(use),
            "customers": [{"customer_id": c, "payments": n} for c, n in sorted(use.items())],
        }

    def trace_funds(self, account_id: str) -> dict:
        """Step back to where the money came from, then follow it forward while it keeps moving."""
        def onward(t: Txn) -> Txn | None:
            return next((o for o in self._outgoing(t.dst)
                         if t.ts < o.ts <= t.ts + timedelta(hours=2) and 0.9 <= o.amount / t.amount <= 1), None)

        def source(t: Txn) -> Txn | None:
            return next((i for i in self.txns if i.dst == t.src
                         and t.ts - timedelta(hours=2) <= i.ts < t.ts and 0.9 <= t.amount / i.amount <= 1), None)

        step = max((t for t in self.txns if account_id in (t.src, t.dst)), key=lambda t: t.amount)
        for _ in range(5):
            step = source(step) or step
        path = [step]
        while len(path) < 6 and (nxt := onward(path[-1])):
            path.append(nxt)
        hops = [{"from": a.dst, "to": b.dst, "received": a.amount, "sent": b.amount,
                 "passed_on_percent": round(100 * b.amount / a.amount, 1),
                 "minutes_held": int((b.ts - a.ts).total_seconds() // 60)}
                for a, b in zip(path, path[1:], strict=False)]
        return {"account_id": account_id, "origin": path[0].src, "rapid_hop_count": len(hops), "hops": hops}
