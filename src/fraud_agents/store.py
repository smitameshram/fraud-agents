"""Module 6a. Where cases live and how work is queued. In-memory for local use, DynamoDB and SQS on AWS."""

import json
import time
from typing import Protocol

from .config import Settings

QUEUED, RUNNING, WAITING, DONE, FAILED = "QUEUED", "RUNNING", "AWAITING_APPROVAL", "DONE", "FAILED"
LEASE_SECONDS = 330  # a little longer than the worker's 300-second timeout


class CaseStore(Protocol):
    def create(self, case_id: str, alert_id: str) -> bool: ...
    def get(self, case_id: str) -> dict | None: ...
    def list(self) -> list[dict]: ...
    def claim(self, case_id: str, expected: str) -> bool: ...
    def save(self, case_id: str, status: str, result: dict | None = None) -> None: ...


class MemoryStore:
    def __init__(self):
        self.rows: dict[str, dict] = {}

    def create(self, case_id, alert_id):
        if case_id in self.rows:
            return False
        self.rows[case_id] = {"case_id": case_id, "alert_id": alert_id, "status": QUEUED, "lease": 0, "result": {}}
        return True

    def get(self, case_id):
        return self.rows.get(case_id)

    def list(self):
        return list(self.rows.values())

    def claim(self, case_id, expected):
        row, now = self.rows.get(case_id), time.time()
        if not row or not (row["status"] == expected or (row["status"] == RUNNING and row["lease"] < now)):
            return False
        row.update(status=RUNNING, lease=now + LEASE_SECONDS)
        return True

    def save(self, case_id, status, result=None):
        self.rows[case_id].update({"status": status} | ({"result": result} if result is not None else {}))


class DynamoStore:
    def __init__(self, table: str, region: str):
        import boto3

        self.table = boto3.resource("dynamodb", region_name=region).Table(table)
        self.conflict = self.table.meta.client.exceptions.ConditionalCheckFailedException

    @staticmethod
    def _row(item: dict) -> dict:
        return {**item, "lease": int(item["lease"]), "result": json.loads(item["result"])}

    def create(self, case_id, alert_id):
        """The condition makes this safe to repeat: opening the same alert twice gives one case."""
        try:
            self.table.put_item(
                Item={"case_id": case_id, "alert_id": alert_id, "status": QUEUED, "lease": 0, "result": "{}"},
                ConditionExpression="attribute_not_exists(case_id)")
            return True
        except self.conflict:
            return False

    def get(self, case_id):
        item = self.table.get_item(Key={"case_id": case_id}, ConsistentRead=True).get("Item")
        return self._row(item) if item else None

    def list(self):
        return [self._row(i) for i in self.table.scan(Limit=100)["Items"]]  # demo only: use an index at scale

    def claim(self, case_id, expected):
        """SQS can deliver a message twice. Only one worker wins this conditional update. The lease lets a retry
        take over if the first worker died half way."""
        now = int(time.time())
        try:
            self.table.update_item(
                Key={"case_id": case_id}, UpdateExpression="SET #s = :running, #l = :lease",
                ConditionExpression="#s = :expected OR (#s = :running AND #l < :now)",
                ExpressionAttributeNames={"#s": "status", "#l": "lease"},
                ExpressionAttributeValues={":running": RUNNING, ":expected": expected, ":now": now,
                                           ":lease": now + LEASE_SECONDS})
            return True
        except self.conflict:
            return False

    def save(self, case_id, status, result=None):
        update, values = "SET #s = :s", {":s": status}
        names = {"#s": "status"}
        if result is not None:
            update, names["#r"], values[":r"] = update + ", #r = :r", "result", json.dumps(result)
        self.table.update_item(Key={"case_id": case_id}, UpdateExpression=update,
                               ExpressionAttributeNames=names, ExpressionAttributeValues=values)


class SqsQueue:
    def __init__(self, url: str, region: str):
        import boto3

        self.url, self.client = url, boto3.client("sqs", region_name=region)

    def send(self, message: dict) -> None:
        self.client.send_message(QueueUrl=self.url, MessageBody=json.dumps(message))


def make_store(s: Settings) -> CaseStore:
    return DynamoStore(s.cases_table, s.region) if s.cases_table else MemoryStore()


def make_checkpointer(s: Settings):
    if s.checkpoints_table:
        from langgraph_checkpoint_aws import DynamoDBSaver

        # Consistent reads: a worker that resumes a case must see the last step the previous worker saved.
        return DynamoDBSaver(table_name=s.checkpoints_table, region_name=s.region,
                             ttl_seconds=30 * 86400, consistent_read=True)
    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver()
