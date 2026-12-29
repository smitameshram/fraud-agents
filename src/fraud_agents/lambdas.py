"""Module 6d. Lambda entry points. One image, two functions."""

import json
import logging
from functools import lru_cache

from .config import Settings

logging.getLogger().setLevel(logging.INFO)
for _handler in logging.getLogger().handlers:
    # Lambda adds "[INFO] time id" before each line. Plain JSON lines are what the metric filter and log queries need.
    _handler.setFormatter(logging.Formatter("%(message)s"))
MAX_RECEIVES = 3  # keep equal to maxReceiveCount in template.yaml


@lru_cache(maxsize=1)
def _api():
    from mangum import Mangum

    from .api import app

    return Mangum(app, lifespan="off")


def api_handler(event, context):
    return _api()(event, context)


@lru_cache(maxsize=1)
def _service():
    from .service import CaseService
    from .store import make_store

    s = Settings()
    return CaseService(s, make_store(s))


def worker_handler(event, context):
    """Batch size is 1. Raising returns the message to the queue; after three tries SQS moves it to the DLQ."""
    for record in event["Records"]:
        last = int(record["attributes"]["ApproximateReceiveCount"]) >= MAX_RECEIVES
        _service().handle(json.loads(record["body"]), last_attempt=last)
