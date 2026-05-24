"""
backend/kafka/consumers/query_audit_consumer.py

Kafka consumer that persists query audit events to MongoDB.

Subscribes to: query.audit
Writes to:     MongoDB collection "query_audit"

This provides a queryable audit trail for:
    - Query volume over time
    - Latency distribution per LLM provider
    - Retrieval effectiveness (has_context rate)
    - User activity patterns

Design:
    - Fire-and-forget on the producer side — if this consumer is
      down, audit events accumulate in Kafka (30-day retention)
      and get processed when it comes back up.
    - Batch insert for efficiency — collects messages for up to
      2 seconds or 50 messages, whichever comes first, then
      bulk-writes to MongoDB.
"""

import asyncio
import json
import logging
import os
from typing import List, Dict

import pymongo
from pymongo.database import Database

from backend.kafka.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    TOPIC_QUERY_AUDIT,
    GROUP_QUERY_AUDIT,
)

logger = logging.getLogger(__name__)

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "agentic_framework")

_COLLECTION = "query_audit"


class QueryAuditConsumer:
    """
    Async Kafka consumer that persists query audit events
    to a MongoDB collection for analytics.
    """

    def __init__(self):
        self._running = False
        self._mongo_client = None
        self._db: Database = None
        self._col = None

    def _init_mongodb(self):
        """Connect to MongoDB and set up the audit collection."""
        self._mongo_client = pymongo.MongoClient(MONGODB_URI)
        self._db = self._mongo_client[MONGODB_DB]
        self._col = self._db[_COLLECTION]

        # Create indexes for common query patterns
        self._col.create_index("event_id", unique=True)
        self._col.create_index("user_id")
        self._col.create_index("timestamp")
        self._col.create_index([("user_id", 1), ("timestamp", -1)])
        self._col.create_index("llm_provider")

        logger.info(
            f"[QueryAudit] Connected to MongoDB, "
            f"collection={_COLLECTION}"
        )

    async def run(self):
        """Start consuming query.audit events."""
        from aiokafka import AIOKafkaConsumer

        logger.info("[QueryAudit] Starting query audit consumer...")

        self._init_mongodb()

        consumer = AIOKafkaConsumer(
            TOPIC_QUERY_AUDIT,
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            group_id=GROUP_QUERY_AUDIT,
            auto_offset_reset="earliest",
            enable_auto_commit=True,
            auto_commit_interval_ms=5000,
            value_deserializer=lambda v: v.decode("utf-8"),
        )

        await consumer.start()
        self._running = True

        logger.info(
            f"[QueryAudit] Consuming from '{TOPIC_QUERY_AUDIT}' "
            f"(group={GROUP_QUERY_AUDIT})"
        )

        batch: List[Dict] = []
        last_flush = asyncio.get_event_loop().time()

        try:
            async for msg in consumer:
                if not self._running:
                    break

                try:
                    data = json.loads(msg.value)

                    # Skip test messages
                    if data.get("_test"):
                        continue

                    batch.append(data)

                    # Flush if batch is full or 2 seconds have passed
                    now = asyncio.get_event_loop().time()
                    if len(batch) >= 50 or (now - last_flush) >= 2.0:
                        self._flush_batch(batch)
                        batch = []
                        last_flush = now

                except Exception as exc:
                    logger.error(
                        f"[QueryAudit] Error processing message: "
                        f"{type(exc).__name__}: {exc}"
                    )

            # Flush remaining on shutdown
            if batch:
                self._flush_batch(batch)

        finally:
            try:
                await consumer.stop()
            except BaseException:
                pass
            if self._mongo_client:
                self._mongo_client.close()
            logger.info("[QueryAudit] Consumer stopped.")

    def _flush_batch(self, batch: List[Dict]) -> None:
        """Write a batch of audit events to MongoDB."""
        if not batch or self._col is None:
            return

        try:
            # Use ordered=False so one duplicate doesn't block the rest
            self._col.insert_many(batch, ordered=False)
            logger.info(
                f"[QueryAudit] Flushed {len(batch)} audit event(s) to MongoDB."
            )
        except pymongo.errors.BulkWriteError as bwe:
            # Duplicate key errors are expected on reprocessing
            n_inserted = bwe.details.get("nInserted", 0)
            n_errors = len(bwe.details.get("writeErrors", []))
            logger.info(
                f"[QueryAudit] Flushed {n_inserted} event(s), "
                f"skipped {n_errors} duplicate(s)."
            )
        except Exception as exc:
            logger.error(
                f"[QueryAudit] Failed to flush batch: "
                f"{type(exc).__name__}: {exc}"
            )

    def stop(self):
        """Signal the consumer to stop."""
        self._running = False
