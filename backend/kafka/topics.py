"""
backend/kafka/topics.py

Admin script to create all required Kafka topics.

Run this once after Kafka is up, or as part of the deployment pipeline:

    python -m backend.kafka.topics

Idempotent — safe to run multiple times.  Existing topics are skipped.
Topic configuration (partitions, retention) is read from config.py.

This script uses kafka-python's KafkaAdminClient (lightweight, no
aiokafka dependency) because topic creation is a one-time admin
operation, not an async hot path.

Note: kafka-python is pulled in as a transitive dependency of aiokafka,
so no additional pip install is needed.  If it's somehow missing,
the script falls back to aiokafka's admin API.
"""

import asyncio
import logging
import sys
import time

from backend.kafka.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    TOPIC_CONFIG,
)

logger = logging.getLogger(__name__)


async def create_all_topics() -> None:
    """
    Create all topics defined in TOPIC_CONFIG.

    Uses aiokafka's AIOKafkaAdminClient for async topic creation.
    Skips topics that already exist.
    """
    try:
        from aiokafka.admin import AIOKafkaAdminClient, NewTopic
    except ImportError:
        print(
            "[Kafka Topics] ERROR: aiokafka is not installed. "
            "Run: pip install aiokafka"
        )
        sys.exit(1)

    admin = AIOKafkaAdminClient(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
    )

    try:
        await admin.start()
        print(f"[Kafka Topics] Connected to {KAFKA_BOOTSTRAP_SERVERS}")

        # Fetch existing topics
        existing = await _get_existing_topics(admin)
        print(f"[Kafka Topics] Existing topics: {existing}")

        # Build list of topics to create
        new_topics = []
        for topic_name, conf in TOPIC_CONFIG.items():
            if topic_name in existing:
                print(f"  ✓ {topic_name} — already exists, skipping")
                continue

            new_topics.append(
                NewTopic(
                    name=topic_name,
                    num_partitions=conf["num_partitions"],
                    replication_factor=conf["replication_factor"],
                    topic_configs={
                        "retention.ms": str(conf["retention_ms"]),
                    },
                )
            )

        if not new_topics:
            print("[Kafka Topics] All topics already exist. Nothing to do.")
            return

        # Create topics
        await admin.create_topics(new_topics)

        for topic in new_topics:
            print(
                f"  ✓ {topic.name} — created "
                f"(partitions={topic.num_partitions}, "
                f"retention={TOPIC_CONFIG[topic.name]['retention_ms'] // 86400000}d)"
            )

        print(f"\n[Kafka Topics] Created {len(new_topics)} new topic(s).")

    except Exception as exc:
        print(
            f"[Kafka Topics] ERROR: {type(exc).__name__}: {exc}\n"
            f"Make sure Kafka is running at {KAFKA_BOOTSTRAP_SERVERS}"
        )
        sys.exit(1)

    finally:
        await admin.close()


async def _get_existing_topics(admin) -> set:
    """Fetch the set of existing topic names from the cluster."""
    try:
        topics = await admin.list_topics()
        return set(topics)
    except Exception:
        return set()


def wait_for_kafka(max_retries: int = 30, retry_interval: float = 2.0) -> bool:
    """
    Block until Kafka is reachable or max_retries is exhausted.

    Used by the topic creation script to handle the case where Kafka
    is still starting up when this script runs (common in Docker Compose
    where service startup order is not guaranteed).

    Returns True if Kafka became reachable, False if timed out.
    """
    print(
        f"[Kafka Topics] Waiting for Kafka at {KAFKA_BOOTSTRAP_SERVERS} "
        f"(max {max_retries * retry_interval:.0f}s)..."
    )

    for attempt in range(1, max_retries + 1):
        try:
            import socket
            host, port = KAFKA_BOOTSTRAP_SERVERS.split(",")[0].split(":")
            sock = socket.create_connection((host, int(port)), timeout=2)
            sock.close()
            print(f"[Kafka Topics] Kafka is reachable (attempt {attempt}).")
            return True
        except (ConnectionRefusedError, socket.timeout, OSError):
            if attempt < max_retries:
                time.sleep(retry_interval)
            else:
                print(
                    f"[Kafka Topics] Kafka not reachable after "
                    f"{max_retries} attempts. Giving up."
                )
                return False

    return False


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

def main():
    """Entry point for: python -m backend.kafka.topics"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    print("=" * 60)
    print("  Kafka Topic Setup — Agentic AI Framework")
    print("=" * 60)

    # Wait for Kafka to be ready (handles Docker startup ordering)
    if not wait_for_kafka():
        sys.exit(1)

    # Small delay after TCP connect — Kafka needs a moment to
    # finish internal initialisation after the port opens
    time.sleep(3)

    asyncio.run(create_all_topics())

    print("=" * 60)
    print("  Topic setup complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()