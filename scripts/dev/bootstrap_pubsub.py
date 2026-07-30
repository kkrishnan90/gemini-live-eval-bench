#!/usr/bin/env python3
"""Bootstrap Pub/Sub resources against the local emulator.

Creates:
  - topic gemini-live-eval-trials
  - dead-letter topic gemini-live-eval-trials-dlq
  - subscription gemini-live-eval-trials-worker (with dead-letter policy)

Requires PUBSUB_EMULATOR_HOST (e.g. localhost:8085) and google-cloud-pubsub.
Run via: uv run --with google-cloud-pubsub python scripts/dev/bootstrap_pubsub.py
"""

import os
import sys

from google.api_core.exceptions import AlreadyExists
from google.cloud import pubsub_v1
from google.pubsub_v1.types import DeadLetterPolicy

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "account-pocs")
PREFIX = os.environ.get("RESOURCE_PREFIX", "gemini-live-eval")

TRIALS_TOPIC = f"{PREFIX}-trials"
DLQ_TOPIC = f"{PREFIX}-trials-dlq"
WORKER_SUB = f"{PREFIX}-trials-worker"


def main() -> int:
    if not os.environ.get("PUBSUB_EMULATOR_HOST"):
        print(
            "error: PUBSUB_EMULATOR_HOST is not set (expected e.g. localhost:8085); "
            "refusing to run against real GCP.",
            file=sys.stderr,
        )
        return 1

    publisher = pubsub_v1.PublisherClient()
    subscriber = pubsub_v1.SubscriberClient()

    for topic_id in (TRIALS_TOPIC, DLQ_TOPIC):
        topic_path = publisher.topic_path(PROJECT, topic_id)
        try:
            publisher.create_topic(request={"name": topic_path})
            print(f"created topic {topic_path}")
        except AlreadyExists:
            print(f"topic {topic_path} already exists")

    sub_path = subscriber.subscription_path(PROJECT, WORKER_SUB)
    request = {
        "name": sub_path,
        "topic": publisher.topic_path(PROJECT, TRIALS_TOPIC),
        "ack_deadline_seconds": 60,
        "dead_letter_policy": DeadLetterPolicy(
            dead_letter_topic=publisher.topic_path(PROJECT, DLQ_TOPIC),
            max_delivery_attempts=5,
        ),
    }
    try:
        subscriber.create_subscription(request=request)
        print(f"created subscription {sub_path}")
    except AlreadyExists:
        print(f"subscription {sub_path} already exists")

    print("pubsub bootstrap complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
