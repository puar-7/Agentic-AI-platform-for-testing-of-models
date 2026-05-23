"""
backend/db/ingestion_event_store.py

MongoDB-backed store for tracking Kafka-driven document ingestion events.

Lifecycle:
    1. upload_routes.py creates a record with status="queued"
    2. doc_indexer consumer updates to status="indexing"
    3. doc_indexer consumer updates to status="indexed" or "failed"
    4. Frontend polls GET /upload-status to check progress

Collection: ingestion_events
    {
        "event_id":     str,        # UUID — matches DocUploadedEvent.event_id
        "user_id":      str,
        "filename":     str,
        "file_hash":    str,
        "status":       str,        # queued | indexing | indexed | failed
        "error":        str | None, # error message if status=failed
        "chunk_count":  int | None, # set on success
        "created_at":   str,        # ISO 8601
        "updated_at":   str,        # ISO 8601
    }
"""

import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

from pymongo.database import Database

logger = logging.getLogger(__name__)

_COLLECTION = "ingestion_events"


class IngestionEventStore:
    """
    All ingestion event tracking operations against MongoDB.
    Thread-safe via the MongoDB driver.
    """

    def __init__(self, db: Database):
        self.db = db
        self.col = db[_COLLECTION]
        self.col.create_index("event_id", unique=True)
        self.col.create_index("user_id")
        self.col.create_index([("user_id", 1), ("created_at", -1)])

    # ------------------------------------------------------------------
    # WRITE
    # ------------------------------------------------------------------

    def create_event(
        self,
        event_id: str,
        user_id: str,
        filename: str,
        file_hash: str,
    ) -> None:
        """Called by upload_routes when a file is queued for indexing."""
        now = datetime.now(timezone.utc).isoformat()
        self.col.insert_one({
            "event_id":    event_id,
            "user_id":     user_id,
            "filename":    filename,
            "file_hash":   file_hash,
            "status":      "queued",
            "error":       None,
            "chunk_count": None,
            "created_at":  now,
            "updated_at":  now,
        })

    def update_status(
        self,
        event_id: str,
        status: str,
        error: Optional[str] = None,
        chunk_count: Optional[int] = None,
    ) -> None:
        """Called by the doc_indexer consumer to update progress."""
        now = datetime.now(timezone.utc).isoformat()
        update = {
            "$set": {
                "status":     status,
                "updated_at": now,
            }
        }
        if error is not None:
            update["$set"]["error"] = error
        if chunk_count is not None:
            update["$set"]["chunk_count"] = chunk_count

        self.col.update_one({"event_id": event_id}, update)

    # ------------------------------------------------------------------
    # READ
    # ------------------------------------------------------------------

    def get_event(self, event_id: str) -> Optional[Dict]:
        """Get a single event by ID."""
        doc = self.col.find_one({"event_id": event_id}, {"_id": 0})
        return doc

    def get_batch_status(self, event_ids: List[str]) -> List[Dict]:
        """Get status for multiple events (one upload batch)."""
        docs = self.col.find(
            {"event_id": {"$in": event_ids}},
            {"_id": 0},
        )
        return list(docs)

    def get_recent_for_user(self, user_id: str, limit: int = 20) -> List[Dict]:
        """Get recent ingestion events for a user."""
        cursor = (
            self.col.find({"user_id": user_id}, {"_id": 0})
            .sort("created_at", -1)
            .limit(limit)
        )
        return list(cursor)
