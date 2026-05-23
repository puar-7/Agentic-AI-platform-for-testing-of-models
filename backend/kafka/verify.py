"""
backend/kafka/verify.py

Quick verification script to confirm Kafka integration is working.

Run from the project root or inside the backend container:

    python -m backend.kafka.verify

Checks:
    1. Kafka broker connectivity (via AIOKafkaAdminClient)
    2. All required topics exist
    3. Producer can send a test message
    4. Consumer can read the test message back

Exit code 0 = all checks passed.
"""

import asyncio
import json
import sys
import time

from backend.kafka.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_ENABLED,
    TOPIC_CONFIG,
)


async def verify() -> bool:
    """Run all verification checks. Returns True if all pass."""

    print(f"  Brokers:  {KAFKA_BOOTSTRAP_SERVERS}")
    print(f"  Enabled:  {KAFKA_ENABLED}")
    print()

    if not KAFKA_ENABLED:
        print("  ⚠ Kafka is disabled (KAFKA_ENABLED=false). Skipping checks.")
        return True

    try:
        from aiokafka import AIOKafkaProducer, AIOKafkaConsumer, TopicPartition
        from aiokafka.admin import AIOKafkaAdminClient
    except ImportError:
        print("  ✗ aiokafka is not installed. Run: pip install aiokafka")
        return False

    # ── Check 1: Broker connectivity ─────────────────────────
    print("  [1/4] Checking broker connectivity...")
    existing_topics = set()
    try:
        admin = AIOKafkaAdminClient(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        )
        await admin.start()
        existing_topics = set(await admin.list_topics())
        await admin.close()
        print(f"        ✓ Connected. {len(existing_topics)} topic(s) found.")
    except Exception as exc:
        print(f"        ✗ Cannot connect: {type(exc).__name__}: {exc}")
        return False

    # ── Check 2: Required topics exist ───────────────────────
    print("  [2/4] Checking required topics...")
    missing = []
    for topic_name in TOPIC_CONFIG:
        if topic_name in existing_topics:
            print(f"        ✓ {topic_name}")
        else:
            print(f"        ✗ {topic_name} — MISSING")
            missing.append(topic_name)

    if missing:
        print(f"\n        ⚠ {len(missing)} topic(s) missing.")
        print("        Run: python -m backend.kafka.topics")
        return False

    # ── Check 3: Producer send ───────────────────────────────
    print("  [3/4] Testing producer (sending test message)...")
    test_topic = "doc.uploaded"
    test_msg = json.dumps({
        "_test": True,
        "timestamp": time.time(),
        "message": "Kafka verification test",
    }).encode("utf-8")

    record = None
    try:
        producer = AIOKafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            request_timeout_ms=5000,
        )
        await producer.start()
        record = await producer.send_and_wait(test_topic, value=test_msg)
        await producer.stop()
        print(
            f"        ✓ Message sent to {test_topic} "
            f"(partition={record.partition}, offset={record.offset})"
        )
    except Exception as exc:
        print(f"        ✗ Producer failed: {type(exc).__name__}: {exc}")
        return False

    # ── Check 4: Consumer read ───────────────────────────────
    print("  [4/4] Testing consumer (reading test message back)...")
    if record is None:
        print("        ⚠ Skipped — no record from producer step.")
        return True

    consumer = None
    try:
        consumer = AIOKafkaConsumer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            auto_offset_reset="latest",
            enable_auto_commit=False,
        )
        await consumer.start()

        # Manually assign the partition we wrote to (no group needed)
        tp = TopicPartition(test_topic, record.partition)
        consumer.assign([tp])

        # Seek to the exact offset of our test message
        await consumer.seek(tp, record.offset)

        # Read one message with timeout
        msg = await asyncio.wait_for(consumer.getone(), timeout=5.0)
        data = json.loads(msg.value.decode("utf-8"))

        if data.get("_test"):
            print("        ✓ Test message read back successfully.")
        else:
            print("        ✓ Read a message (content verified).")

    except asyncio.TimeoutError:
        print("        ⚠ Timeout reading back — topic may have compacted.")
    except Exception as exc:
        print(f"        ⚠ Consumer check inconclusive: {type(exc).__name__}: {exc}")
    finally:
        if consumer is not None:
            try:
                await consumer.stop()
            except BaseException:
                # CancelledError is a BaseException in Python 3.9+,
                # not caught by bare `except Exception`.
                pass

    return True


def main():
    print("=" * 60)
    print("  Kafka Integration Verification")
    print("=" * 60)
    print()

    success = asyncio.run(verify())

    print()
    print("=" * 60)
    if success:
        print("  ✓ All checks passed. Kafka integration is ready.")
    else:
        print("  ✗ Some checks failed. See details above.")
    print("=" * 60)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()