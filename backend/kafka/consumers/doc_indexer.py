"""
backend/kafka/consumers/doc_indexer.py

Kafka consumer that processes document ingestion events.

Subscribes to: doc.uploaded
Publishes to:  doc.indexed, doc.index_failed

Flow:
    1. Receive DocUploadedEvent from Kafka
    2. Update MongoDB status → "indexing"
    3. Load file from disk (shared volume)
    4. Chunk → embed → add to FAISS+BM25 index
    5. Save updated index.pkl to disk
    6. Update MongoDB metadata (DocumentMetadataStore)
    7. Update MongoDB status → "indexed"
    8. Publish DocIndexedEvent to Kafka

On failure:
    - Update MongoDB status → "failed"
    - Publish DocIndexFailedEvent to Kafka
    - Continue processing next message (no crash)

Design:
    - Runs as a standalone async process (not inside FastAPI)
    - Has its OWN DocumentStore instance (loads index from disk on startup)
    - Uses a threading lock around index mutations (load/add/save)
      since FAISS is not thread-safe
    - The FastAPI backend detects index changes via file mtime and
      reloads lazily on next retrieval
"""

import asyncio
import json
import logging
import os
import signal
import sys
import threading
import time
from typing import Optional

import pymongo

from backend.kafka.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    TOPIC_DOC_UPLOADED,
    TOPIC_DOC_INDEXED,
    TOPIC_DOC_INDEX_FAILED,
    GROUP_DOC_INDEXER,
)
from backend.kafka.events import (
    DocUploadedEvent,
    DocIndexedEvent,
    DocIndexFailedEvent,
)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Paths (must match backend/api/upload_routes.py)
# ------------------------------------------------------------------
INDEX_PATH = os.path.abspath("backend/storage/index/index.pkl")
UPLOAD_DIR = os.path.abspath("backend/storage/uploads")

# MongoDB
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "agentic_framework")


class DocIndexerConsumer:
    """
    Async Kafka consumer that indexes documents into the shared
    FAISS+BM25 store.
    """

    def __init__(self):
        self._running = False
        self._lock = threading.Lock()  # protects DocumentStore mutations

        # Lazily initialised
        self._store = None
        self._mongo_client = None
        self._db = None
        self._meta_store = None
        self._ingestion_store = None
        self._producer = None

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_document_store(self):
        """Load or create the shared DocumentStore."""
        from backend.services.document_store import DocumentStore

        if os.path.exists(INDEX_PATH):
            logger.info(f"[DocIndexer] Loading existing index from {INDEX_PATH}")
            self._store = DocumentStore.load(INDEX_PATH)
        else:
            logger.info("[DocIndexer] No existing index found. Starting fresh.")
            self._store = DocumentStore()

    def _init_mongodb(self):
        """Connect to MongoDB and initialise stores."""
        from backend.db.document_metadata_store import DocumentMetadataStore
        from backend.db.ingestion_event_store import IngestionEventStore

        self._mongo_client = pymongo.MongoClient(MONGODB_URI)
        self._db = self._mongo_client[MONGODB_DB]
        self._meta_store = DocumentMetadataStore(self._db)
        self._ingestion_store = IngestionEventStore(self._db)
        logger.info(f"[DocIndexer] Connected to MongoDB at {MONGODB_URI}")

    # ------------------------------------------------------------------
    # Main consumer loop
    # ------------------------------------------------------------------

    async def run(self):
        """Start consuming doc.uploaded events."""
        from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

        logger.info("[DocIndexer] Starting document indexer consumer...")

        # Init dependencies
        self._init_document_store()
        self._init_mongodb()

        # Kafka consumer
        consumer = AIOKafkaConsumer(
            TOPIC_DOC_UPLOADED,
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            group_id=GROUP_DOC_INDEXER,
            auto_offset_reset="earliest",
            enable_auto_commit=True,
            auto_commit_interval_ms=5000,
            value_deserializer=lambda v: v.decode("utf-8"),
        )

        # Kafka producer (for publishing indexed/failed events)
        self._producer = AIOKafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            acks="all",
        )

        await consumer.start()
        await self._producer.start()
        self._running = True

        logger.info(
            f"[DocIndexer] Consuming from '{TOPIC_DOC_UPLOADED}' "
            f"(group={GROUP_DOC_INDEXER})"
        )

        try:
            async for msg in consumer:
                if not self._running:
                    break

                try:
                    await self._process_message(msg)
                except Exception as exc:
                    logger.error(
                        f"[DocIndexer] Unhandled error processing message "
                        f"at offset {msg.offset}: {type(exc).__name__}: {exc}",
                        exc_info=True,
                    )
        finally:
            await consumer.stop()
            await self._producer.stop()
            if self._mongo_client:
                self._mongo_client.close()
            logger.info("[DocIndexer] Consumer stopped.")

    # ------------------------------------------------------------------
    # Message processing
    # ------------------------------------------------------------------

    async def _process_message(self, msg):
        """Process a single doc.uploaded message."""
        raw = msg.value
        data = json.loads(raw)

        # Skip test messages from verify.py
        if data.get("_test"):
            logger.debug("[DocIndexer] Skipping test message.")
            return

        event = DocUploadedEvent.model_validate(data)
        logger.info(
            f"[DocIndexer] Processing: {event.filename} "
            f"(event_id={event.event_id[:8]}...)"
        )

        # Update status → indexing
        if self._ingestion_store:
            try:
                self._ingestion_store.update_status(event.event_id, "indexing")
            except Exception:
                pass  # non-fatal

        start_time = time.monotonic()

        try:
            chunk_count = await asyncio.get_event_loop().run_in_executor(
                None, self._index_file, event
            )

            elapsed_ms = int((time.monotonic() - start_time) * 1000)

            # Publish success event
            success_event = DocIndexedEvent(
                source_event_id=event.event_id,
                user_id=event.user_id,
                session_id=event.session_id,
                filename=event.filename,
                chunk_count=chunk_count,
                index_duration_ms=elapsed_ms,
                is_persistent=event.is_persistent,
            )
            await self._publish_event(
                TOPIC_DOC_INDEXED, success_event, key=event.user_id
            )

            # Update status → indexed
            if self._ingestion_store:
                self._ingestion_store.update_status(
                    event.event_id, "indexed", chunk_count=chunk_count
                )

            logger.info(
                f"[DocIndexer] ✓ Indexed {event.filename}: "
                f"{chunk_count} chunks in {elapsed_ms}ms"
            )

        except Exception as exc:
            elapsed_ms = int((time.monotonic() - start_time) * 1000)

            # Publish failure event
            fail_event = DocIndexFailedEvent(
                source_event_id=event.event_id,
                user_id=event.user_id,
                session_id=event.session_id,
                filename=event.filename,
                file_path=event.file_path,
                error=str(exc),
                error_type=type(exc).__name__,
            )
            await self._publish_event(
                TOPIC_DOC_INDEX_FAILED, fail_event, key=event.user_id
            )

            # Update status → failed
            if self._ingestion_store:
                self._ingestion_store.update_status(
                    event.event_id, "failed", error=str(exc)
                )

            logger.error(
                f"[DocIndexer] ✗ Failed to index {event.filename}: "
                f"{type(exc).__name__}: {exc}"
            )

    # ------------------------------------------------------------------
    # Synchronous indexing (runs in thread pool)
    # ------------------------------------------------------------------

    def _index_file(self, event: DocUploadedEvent) -> int:
        """
        Load, chunk, embed, and index a single file.
        Returns the number of chunks created.

        Thread-safe: acquires self._lock before mutating the store.
        """
        from backend.services.file_dispatcher import load_file

        file_path = event.file_path

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Load documents from file
        docs = load_file(file_path)
        if not docs:
            raise ValueError(f"No extractable text in {event.filename}")

        # Index under lock (FAISS is not thread-safe)
        with self._lock:
            if self._store.vector_store is None:
                self._store.build_indexes(docs)
            else:
                self._store.add_documents(docs)

            # Count chunks
            chunk_count = len(self._store.chunk_documents(docs))

            # Save index to disk
            os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
            self._store.save(INDEX_PATH)

        # Update MongoDB metadata
        if self._meta_store:
            self._meta_store.add_document(event.filename, event.file_hash)

        # Sync index to storage backend (MinIO) if applicable
        try:
            from backend.services.storage_sync import sync_index_to_storage
            sync_index_to_storage(INDEX_PATH)
        except Exception:
            pass  # non-fatal

        return chunk_count

    # ------------------------------------------------------------------
    # Kafka publishing
    # ------------------------------------------------------------------

    async def _publish_event(self, topic: str, event, key: Optional[str] = None):
        """Publish an event to a Kafka topic."""
        if self._producer is None:
            return

        try:
            value = event.model_dump_json().encode("utf-8")
            key_bytes = key.encode("utf-8") if key else None
            await self._producer.send(topic, value=value, key=key_bytes)
        except Exception as exc:
            logger.warning(
                f"[DocIndexer] Failed to publish to {topic}: "
                f"{type(exc).__name__}: {exc}"
            )

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def stop(self):
        """Signal the consumer to stop."""
        self._running = False
