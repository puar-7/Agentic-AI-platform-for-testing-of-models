"""
backend/kafka/producer.py

Async Kafka producer singleton for the Agentic AI Framework.

Usage:
    # In FastAPI startup:
    from backend.kafka.producer import start_producer, stop_producer, get_producer

    @app.on_event("startup")
    async def startup():
        await start_producer()

    @app.on_event("shutdown")
    async def shutdown():
        await stop_producer()

    # In any async route or service:
    producer = get_producer()
    if producer:
        await producer.send(topic, value=event_bytes, key=key_bytes)

Design decisions:
    - Singleton pattern: one producer per process. Created on startup,
      reused across all requests, stopped on shutdown. Creating a new
      producer per request would be prohibitively expensive.
    - JSON serialization: events are Pydantic models serialised via
      .model_dump_json().encode("utf-8") at the call site. The producer
      sends raw bytes — it does not impose a serializer.
    - Graceful degradation: if KAFKA_ENABLED is False or Kafka is
      unreachable, get_producer() returns None. Callers must check
      for None before sending. This ensures the system works without
      Kafka during development.
    - acks="all": every message waits for all in-sync replicas to
      acknowledge. This is appropriate for document ingestion events
      that must not be lost. For fire-and-forget audit events, callers
      can wrap the send in try/except and ignore failures.
"""

import logging
from typing import Optional

from backend.kafka.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_ENABLED,
    PRODUCER_ACKS,
    PRODUCER_RETRIES,
    PRODUCER_LINGER_MS,
    PRODUCER_MAX_REQUEST_SIZE,
)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Module-level singleton
# ------------------------------------------------------------------

_producer = None  # Will hold the AIOKafkaProducer instance


async def start_producer() -> None:
    """
    Create and start the global Kafka producer.

    Called once during FastAPI startup. If Kafka is disabled or
    unreachable, logs a warning and leaves _producer as None.
    """
    global _producer

    if not KAFKA_ENABLED:
        logger.info("[KafkaProducer] Kafka is disabled (KAFKA_ENABLED=false). "
                     "Producer will not be started.")
        return

    try:
        from aiokafka import AIOKafkaProducer

        _producer = AIOKafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            acks=PRODUCER_ACKS,
            retries=PRODUCER_RETRIES,
            linger_ms=PRODUCER_LINGER_MS,
            max_request_size=PRODUCER_MAX_REQUEST_SIZE,
            # Retry backoff — wait 100ms between retries
            retry_backoff_ms=100,
            # Request timeout — fail fast if broker is unresponsive
            request_timeout_ms=10000,
            # Metadata refresh — detect new brokers/partitions
            metadata_max_age_ms=300000,  # 5 minutes
        )

        await _producer.start()
        logger.info(
            f"[KafkaProducer] Started — brokers={KAFKA_BOOTSTRAP_SERVERS}, "
            f"acks={PRODUCER_ACKS}"
        )

    except Exception as exc:
        logger.warning(
            f"[KafkaProducer] Failed to start: {type(exc).__name__}: {exc}. "
            f"Kafka event publishing will be unavailable. "
            f"The system will continue to function without Kafka."
        )
        _producer = None


async def stop_producer() -> None:
    """
    Flush pending messages and close the global Kafka producer.

    Called during FastAPI shutdown. Safe to call even if the producer
    was never started (e.g. Kafka disabled).
    """
    global _producer

    if _producer is not None:
        try:
            await _producer.stop()
            logger.info("[KafkaProducer] Stopped gracefully.")
        except Exception as exc:
            logger.warning(
                f"[KafkaProducer] Error during shutdown: "
                f"{type(exc).__name__}: {exc}"
            )
        finally:
            _producer = None


def get_producer():
    """
    Return the global Kafka producer instance, or None if unavailable.

    Callers MUST check for None before calling send():

        producer = get_producer()
        if producer:
            await producer.send(topic, value=data)

    This pattern ensures the application works without Kafka.
    """
    return _producer


# ------------------------------------------------------------------
# Convenience helper
# ------------------------------------------------------------------

async def publish_event(topic: str, event, key: Optional[str] = None) -> bool:
    """
    Publish a Pydantic event model to a Kafka topic.

    Args:
        topic: Kafka topic name (use constants from config.py).
        event: Pydantic BaseModel instance. Serialised via model_dump_json().
        key:   Optional partition key (e.g. user_id). Ensures ordering
               for events with the same key.

    Returns:
        True if published successfully, False if Kafka is unavailable
        or the send failed.

    This is a fire-and-forget helper — it never raises exceptions.
    Use it for non-critical events (audit, notifications). For
    critical events (document ingestion), call producer.send()
    directly and handle exceptions at the call site.
    """
    producer = get_producer()
    if producer is None:
        return False

    try:
        value_bytes = event.model_dump_json().encode("utf-8")
        key_bytes = key.encode("utf-8") if key else None

        await producer.send(
            topic,
            value=value_bytes,
            key=key_bytes,
        )
        return True

    except Exception as exc:
        logger.warning(
            f"[KafkaProducer] Failed to publish to {topic}: "
            f"{type(exc).__name__}: {exc}"
        )
        return False
