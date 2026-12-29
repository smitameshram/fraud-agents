"""The AWS path, against moto's in-memory AWS. The Bedrock request is checked against the real API schema."""

import json

import boto3
import pytest
from botocore.stub import Stubber
from conftest import alert_for
from moto import mock_aws

from fraud_agents import agents, api, lambdas
from fraud_agents.config import Settings
from fraud_agents.llm import BedrockLLM
from fraud_agents.tools import TOOL_SPECS

REGION = "ap-south-1"


@pytest.fixture
def aws(monkeypatch):
    for k, v in {"AWS_ACCESS_KEY_ID": "x", "AWS_SECRET_ACCESS_KEY": "x", "AWS_REGION": REGION, "AWS_DEFAULT_REGION": REGION,
                 "CASES_TABLE": "cases", "CHECKPOINTS_TABLE": "checkpoints", "MEMORY_TABLE": "memory", "ANALYST_KEY": "a" * 20,
                 "APPROVER_KEY": "b" * 20}.items():
        monkeypatch.setenv(k, v)
    with mock_aws():
        db, sqs = boto3.client("dynamodb", region_name=REGION), boto3.client("sqs", region_name=REGION)
        for name, keys in (("cases", ["case_id"]), ("checkpoints", ["PK", "SK"]), ("memory", ["entity", "case_id"])):
            db.create_table(TableName=name, BillingMode="PAY_PER_REQUEST",
                            AttributeDefinitions=[{"AttributeName": k, "AttributeType": "S"} for k in keys],
                            KeySchema=[{"AttributeName": k, "KeyType": t} for k, t in zip(keys, ("HASH", "RANGE"), strict=False)])
        url = sqs.create_queue(QueueName="q")["QueueUrl"]
        monkeypatch.setenv("QUEUE_URL", url)
        caches = (api.deps, lambdas._api, lambdas._service)
        [c.cache_clear() for c in caches]
        yield sqs, url
        [c.cache_clear() for c in caches]


def http(method, path, body=None, key="a" * 20):
    event = {
        "version": "2.0", "routeKey": "$default", "rawPath": path, "rawQueryString": "", "isBase64Encoded": False,
        "headers": {"x-api-key": key, "content-type": "application/json"}, "body": json.dumps(body) if body else None,
        "requestContext": {"http": {"method": method, "path": path, "protocol": "HTTP/1.1", "sourceIp": "1.1.1.1"},
                           "stage": "$default"},
    }
    r = lambdas.api_handler(event, None)
    return r["statusCode"], json.loads(r["body"])


def drain(aws, receives="1"):
    """Do what the SQS trigger does. A fresh service each time stands in for a different Lambda container."""
    sqs, url = aws
    messages = sqs.receive_message(QueueUrl=url).get("Messages", [])
    for m in messages:
        lambdas._service.cache_clear()
        event = {"Records": [{"body": m["Body"], "attributes": {"ApproximateReceiveCount": receives}}]}
        lambdas.worker_handler(event, None)
        sqs.delete_message(QueueUrl=url, ReceiptHandle=m["ReceiptHandle"])
    return messages


def test_case_survives_from_api_to_worker_to_approval(aws):
    assert http("POST", "/cases", {"alert_id": "AL-001"})[1]["status"] == "QUEUED"
    drain(aws)
    assert http("GET", "/cases/case-AL-001")[1]["status"] == "AWAITING_APPROVAL"
    decision = {"action": "freeze_account", "comment": "clear takeover"}
    assert http("POST", "/cases/case-AL-001/decision", decision, key="b" * 20)[0] == 202
    drain(aws)  # a different container resumes from the DynamoDB checkpoint
    case = http("GET", "/cases/case-AL-001")[1]
    assert case["status"] == "DONE" and case["result"]["outcome"] == "freeze_account"


def test_a_decision_is_remembered_for_a_related_case(aws):
    """AL-006 and another alert belong to the same mule ring, which shares one phone."""
    first, second = (alert_for("mule_network", i)["alert_id"] for i in (0, 1))
    http("POST", "/cases", {"alert_id": first})
    drain(aws)
    http("POST", f"/cases/case-{first}/decision", {"action": "freeze_account", "comment": "mule ring"}, key="b" * 20)
    drain(aws)
    http("POST", "/cases", {"alert_id": second})
    drain(aws)
    evidence = http("GET", f"/cases/case-{second}")[1]["result"]["evidence"]
    past = [e["facts"]["cases"] for e in evidence.values() if e["tool"] == "past_decisions"]
    assert past[0][0]["alert_id"] == first and past[0][0]["decision"] == "freeze_account"


def test_duplicate_delivery_does_nothing(aws):
    http("POST", "/cases", {"alert_id": "AL-020"})
    message = drain(aws)[0]
    before = http("GET", "/cases/case-AL-020")[1]
    lambdas.worker_handler({"Records": [{"body": message["Body"], "attributes": {"ApproximateReceiveCount": "2"}}]}, None)
    assert http("GET", "/cases/case-AL-020")[1] == before


def test_retry_continues_from_the_last_saved_step(aws, monkeypatch):
    http("POST", "/cases", {"alert_id": "AL-020"})
    good = agents.review
    monkeypatch.setattr(agents, "review", lambda *a: (_ for _ in ()).throw(RuntimeError("Bedrock is down")))
    with pytest.raises(RuntimeError):
        drain(aws)
    assert http("GET", "/cases/case-AL-020")[1]["status"] == "QUEUED"
    monkeypatch.setattr(agents, "review", good)
    lambdas._service.cache_clear()
    body = json.dumps({"type": "start", "case_id": "case-AL-020"})
    lambdas.worker_handler({"Records": [{"body": body, "attributes": {"ApproximateReceiveCount": "2"}}]}, None)
    case = http("GET", "/cases/case-AL-020")[1]
    assert case["status"] == "DONE"
    assert [x["step"] for x in case["result"]["audit"]].count("investigate") == 1  # not paid for twice


def test_last_attempt_marks_the_case_failed(aws, monkeypatch):
    http("POST", "/cases", {"alert_id": "AL-020"})
    monkeypatch.setattr(agents, "investigate", lambda *a: (_ for _ in ()).throw(RuntimeError("down")))
    with pytest.raises(RuntimeError):
        drain(aws, receives="3")
    assert http("GET", "/cases/case-AL-020")[1]["status"] == "FAILED"


def test_bedrock_request_matches_the_api_and_reply_is_parsed(aws):
    llm = BedrockLLM(Settings())
    assert llm.client.meta.region_name == "us-east-1"  # the model's region, not the stack's
    answer = {"role": "assistant", "content": [
        {"text": "Looking."}, {"toolUse": {"toolUseId": "t1", "name": "customer_baseline", "input": {"customer_id": "C001"}}}]}
    with Stubber(llm.client) as stub:  # raises if the request breaks the Converse schema
        stub.add_response("converse", {"output": {"message": answer}, "stopReason": "tool_use", "metrics": {"latencyMs": 1},
                                       "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 1015,
                                                 "cacheReadInputTokens": 900, "cacheWriteInputTokens": 100}})
        result = {"toolResult": {"toolUseId": "t0", "content": [{"json": {"E1": {}}}], "status": "success"}}
        reply = llm.converse("investigator", "system", [{"role": "user", "content": [{"text": "hi"}, result]}],
                             [*TOOL_SPECS, agents.SUBMIT_FINDING], "submit_finding")
    assert reply.tool_calls[0].args == {"customer_id": "C001"}
    assert (reply.tokens_in, reply.tokens_cached, reply.tokens_out) == (1010, 900, 5)
    assert "$ref" not in json.dumps(agents.SUBMIT_FINDING)


def test_lambda_log_lines_are_plain_json():
    """Regression: Lambda's default prefix would stop the metric filter from matching."""
    import importlib
    import logging

    root, handler = logging.getLogger(), logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s]\t%(message)s"))
    root.addHandler(handler)
    try:
        importlib.reload(lambdas)
        record = logging.LogRecord("fraud_agents", logging.INFO, "", 0, '{"event": "llm_call"}', None, None)
        assert json.loads(handler.format(record)) == {"event": "llm_call"}
    finally:
        root.removeHandler(handler)
