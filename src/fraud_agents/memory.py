"""Module 6e. Long-term memory: what people decided about a customer, device or payee in earlier cases.

Short-term memory is the LangGraph state, saved per case. This is the other kind: it outlives a case.
Rules that keep it safe:
- Only a person's decision is remembered. If agents remembered their own verdicts, one mistake would feed the next.
- Only fixed fields are kept, never free text, so nobody can plant an instruction for a later case.
- It is a hint. guardrails.py rejects a finding that rests on memory alone.
- The evaluation runs without it, so scores do not depend on the order of the cases.
"""

import json
from pathlib import Path
from typing import Protocol

from .config import Settings

KEEP_DAYS = 365


def entities(alert_facts: dict) -> list[str]:
    """What a case is remembered by. Merchants (M...) are left out: everybody shares them."""
    t = alert_facts["flagged_txn"]
    return [alert_facts["customer_id"], *(x for x in (t["device"], t["src"], t["dst"]) if x[0] in "DX" and x[1:].isdigit())]


class CaseMemory(Protocol):
    def remember(self, case_id: str, about: list[str], fact: dict) -> None: ...
    def recall(self, about: list[str], limit: int = 5) -> list[dict]: ...


class LocalMemory:
    """A dictionary, kept in a JSON file if a path is given so that it survives between command-line runs."""

    def __init__(self, path: str | None = None):
        self.path = Path(path) if path else None
        self.rows: dict = json.loads(self.path.read_text()) if self.path and self.path.exists() else {}

    def remember(self, case_id, about, fact):
        for entity in about:
            self.rows.setdefault(entity, {})[case_id] = fact
        if self.path:
            self.path.write_text(json.dumps(self.rows, indent=1))

    def recall(self, about, limit=5):
        return _merge([(e, c, f) for e in about for c, f in self.rows.get(e, {}).items()], limit)


class DynamoMemory:
    """Partition key = entity, sort key = case. One cheap query per entity, and writing twice changes nothing."""

    def __init__(self, table: str, region: str):
        import boto3

        self.table = boto3.resource("dynamodb", region_name=region).Table(table)

    def remember(self, case_id, about, fact):
        import time

        with self.table.batch_writer() as batch:
            for entity in about:
                batch.put_item(Item={"entity": entity, "case_id": case_id, **fact, "ttl": int(time.time()) + KEEP_DAYS * 86400})

    def recall(self, about, limit=5):
        from boto3.dynamodb.conditions import Key

        found = []
        for entity in about:
            for i in self.table.query(KeyConditionExpression=Key("entity").eq(entity), Limit=limit)["Items"]:
                found.append((entity, i["case_id"], {k: i[k] for k in ("alert_id", "decision", "typology")}))
        return _merge(found, limit)


def _merge(found: list[tuple], limit: int) -> list[dict]:
    """One line per earlier case, listing everything it shares with this one."""
    cases: dict = {}
    for entity, case_id, fact in found:
        cases.setdefault(case_id, {**fact, "shared": []})["shared"].append(entity)
    return list(cases.values())[:limit]


def make_memory(s: Settings) -> CaseMemory:
    return DynamoMemory(s.memory_table, s.region) if s.memory_table else LocalMemory()
