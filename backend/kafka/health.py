"""
backend/kafka/health.py

Kafka connectivity health check.

Used by:
    - server.py startup to verify Kafka is reachable
    - GET /health endpoint to report Kafka status
    - Monitoring/alerting scripts

Non-blocking, fast, and safe to call frequently.
"""

import logging
from typing import Dict

from backend.kafka.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_ENABLED,
)

logger = logging.getLogger(__name__)


async def check_kafka_health() -> Dict[str, str]:
    """
    Check if Kafka is reachable and return a status dict.

    Returns:
        {
            "kafka_enabled": "true" | "false",
            "kafka_status":  "connected" | "unavailable" | "disabled",
            "kafka_brokers": "kafka:9092",
        }
    """
    result = {
        "kafka_enabled": str(KAFKA_ENABLED).lower(),
        "kafka_brokers": KAFKA_BOOTSTRAP_SERVERS,
    }

    if not KAFKA_ENABLED:
        result["kafka_status"] = "disabled"
        return result

    try:
        from aiokafka import AIOKafkaConsumer

        consumer = AIOKafkaConsumer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            request_timeout_ms=5000,
            # Don't join any group — just check connectivity
        )
        await consumer.start()
        topics = consumer.topics()
        await consumer.stop()

        result["kafka_status"] = "connected"
        result["kafka_topics"] = str(len(topics))

    except ImportError:
        result["kafka_status"] = "unavailable"
        result["kafka_error"] = "aiokafka not installed"

    except Exception as exc:
        result["kafka_status"] = "unavailable"
        result["kafka_error"] = f"{type(exc).__name__}: {exc}"

    return result


def check_kafka_health_sync() -> Dict[str, str]:
    """
    Synchronous version for use in non-async contexts (e.g. Celery).

    Uses a raw socket check instead of the full Kafka client.
    """
    import socket

    result = {
        "kafka_enabled": str(KAFKA_ENABLED).lower(),
        "kafka_brokers": KAFKA_BOOTSTRAP_SERVERS,
    }

    if not KAFKA_ENABLED:
        result["kafka_status"] = "disabled"
        return result

    try:
        host, port = KAFKA_BOOTSTRAP_SERVERS.split(",")[0].split(":")
        sock = socket.create_connection((host, int(port)), timeout=3)
        sock.close()
        result["kafka_status"] = "connected"
    except (ConnectionRefusedError, socket.timeout, OSError) as exc:
        result["kafka_status"] = "unavailable"
        result["kafka_error"] = str(exc)

    return result
