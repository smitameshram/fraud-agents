"""After a deploy: open one case through the live API and wait for the agents. Needs API_URL and API_KEY."""

import json
import os
import sys
import time
import urllib.request

ALERT = os.environ.get("ALERT_ID", "AL-020")


def call(method: str, path: str, body: dict | None = None):
    request = urllib.request.Request(
        os.environ["API_URL"] + path, method=method, data=json.dumps(body).encode() if body else None,
        headers={"x-api-key": os.environ["API_KEY"], "content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


print(call("GET", "/health"))
case_id = call("POST", "/cases", {"alert_id": ALERT})["case_id"]  # a repeat deploy finds the finished case
for _ in range(60):
    case = call("GET", f"/cases/{case_id}")
    if case["status"] in ("DONE", "AWAITING_APPROVAL"):
        print(case["status"], json.dumps(case["result"]["usage"]), case["result"]["report"], sep="\n")
        sys.exit(0)
    if case["status"] == "FAILED":
        break
    time.sleep(5)
sys.exit(f"Case ended as {case['status']}. See the worker's CloudWatch logs.")
