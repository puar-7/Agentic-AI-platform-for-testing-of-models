"""
backend/kafka/consumers/startup.py

Entry point for starting all Kafka consumer workers.

Run as a standalone process:
    python -m backend.kafka.consumers.startup

Or via Docker:
    command: python -m backend.kafka.consumers.startup

Starts all registered consumers as concurrent asyncio tasks.
Handles SIGTERM/SIGINT for graceful Docker shutdown.
"""

import asyncio
import logging
import signal
import sys

from backend.kafka.config import KAFKA_ENABLED

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)

logger = logging.getLogger(__name__)


async def run_consumers():
    """Start all Kafka consumers and wait for shutdown signal."""

    if not KAFKA_ENABLED:
        logger.info("[ConsumerStartup] Kafka is disabled. Exiting.")
        return

    from backend.kafka.consumers.doc_indexer import DocIndexerConsumer
    from backend.kafka.consumers.query_audit_consumer import QueryAuditConsumer

    # Instantiate consumers
    doc_indexer = DocIndexerConsumer()
    query_audit = QueryAuditConsumer()

    # Register shutdown handlers
    loop = asyncio.get_event_loop()

    def _signal_handler():
        logger.info("[ConsumerStartup] Shutdown signal received.")
        doc_indexer.stop()
        query_audit.stop()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            signal.signal(sig, lambda s, f: _signal_handler())

    # Start consumers as concurrent tasks
    logger.info("[ConsumerStartup] Starting Kafka consumers...")
    logger.info("  • DocIndexerConsumer  → doc.uploaded")
    logger.info("  • QueryAuditConsumer  → query.audit")

    tasks = [
        asyncio.create_task(doc_indexer.run()),
        asyncio.create_task(query_audit.run()),
    ]

    # Wait for shutdown or task completion
    done, pending = await asyncio.wait(
        tasks,
        return_when=asyncio.FIRST_COMPLETED,
    )

    # If a task crashed, log the error
    for task in done:
        if task.exception():
            logger.error(
                f"[ConsumerStartup] Consumer crashed: {task.exception()}",
                exc_info=task.exception(),
            )

    # Cancel remaining tasks
    for task in pending:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, BaseException):
            pass

    logger.info("[ConsumerStartup] All consumers stopped.")


def main():
    print("=" * 60)
    print("  Kafka Consumer Workers — Agentic AI Framework")
    print("=" * 60)

    asyncio.run(run_consumers())


if __name__ == "__main__":
    main()
