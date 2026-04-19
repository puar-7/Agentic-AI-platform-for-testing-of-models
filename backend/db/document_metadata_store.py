"""
backend/db/document_metadata_store.py

MongoDB-backed store for global document metadata.

Replaces the flat backend/storage/index/index_metadata.json file.

The persistent vector store is intentionally shared across all users,
so this collection is also global (no user_id scoping). Each record
represents one file that has been successfully indexed into the shared
FAISS+BM25 index.

Injected into:
    - upload_routes.py  (read/write during uploads)
    - clear_routes.py   (clear on global system reset)
    - server.py         app.state.doc_metadata_store
"""

from typing import List, Set
from datetime import datetime, timezone

from pymongo.database import Database
from pymongo.errors import BulkWriteError, DuplicateKeyError

_COLLECTION = "document_metadata"


class DocumentMetadataStore:
    """
    All global document metadata operations against MongoDB.

    Thread-safe: the MongoDB driver handles concurrent writes internally.
    All methods are synchronous — metadata operations are fast and do not
    warrant the complexity of async here.
    """

    def __init__(self, db: Database):
        self.db  = db
        self.col = db[_COLLECTION]
        # Unique index on hash prevents re-indexing identical file content
        # sparse=True allows documents without a hash field to coexist safely
        self.col.create_index("hash", unique=True, sparse=True)
        # Secondary index for fast listing by filename
        self.col.create_index("filename")

    # ------------------------------------------------------------------
    # READ
    # ------------------------------------------------------------------

    def get_indexed_hashes(self) -> Set[str]:
        """
        Return the set of SHA-256 hashes for all files in the global index.
        Used for content-based deduplication on upload.
        Filters out empty-string hashes left by legacy code.
        """
        docs = self.col.find(
            {"hash": {"$exists": True, "$ne": ""}},
            {"hash": 1, "_id": 0},
        )
        return {d["hash"] for d in docs if d.get("hash")}

    def get_all_filenames(self) -> List[str]:
        """
        Return all filenames currently indexed in the global persistent store.
        Used by GET /documents when no session_id is provided.
        """
        docs = self.col.find({}, {"filename": 1, "_id": 0})
        return [d["filename"] for d in docs if d.get("filename")]

    def hash_exists(self, file_hash: str) -> bool:
        """
        Quick single-hash existence check.
        Slightly faster than fetching the full hash set when checking
        one file at a time.
        """
        return (
            self.col.find_one({"hash": file_hash}, {"_id": 1}) is not None
        )

    # ------------------------------------------------------------------
    # WRITE
    # ------------------------------------------------------------------

    def add_document(self, filename: str, file_hash: str) -> None:
        """
        Record a single newly indexed file.
        Silently ignores duplicate hashes — idempotent by design.
        """
        now = datetime.now(timezone.utc).isoformat()
        try:
            self.col.insert_one({
                "filename":   filename,
                "hash":       file_hash,
                "indexed_at": now,
            })
        except DuplicateKeyError:
            # Hash already indexed — not an error
            pass

    def add_documents_bulk(self, entries: List[dict]) -> None:
        """
        Bulk-insert a list of {"filename": str, "hash": str} dicts.

        ordered=False instructs MongoDB to continue past individual
        duplicate-key errors, so a partial batch succeeds rather than
        rolling back. Remaining errors are absorbed silently.
        """
        if not entries:
            return
        now = datetime.now(timezone.utc).isoformat()
        docs = [
            {
                "filename":   e["filename"],
                "hash":       e["hash"],
                "indexed_at": now,
            }
            for e in entries
        ]
        try:
            self.col.insert_many(docs, ordered=False)
        except BulkWriteError:
            # Some duplicates in the batch — partial success is acceptable
            pass

    # ------------------------------------------------------------------
    # DELETE
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """
        Remove all metadata records from the global index registry.

        Called by POST /clear when clearing the shared persistent store.
        Does NOT touch the FAISS/BM25 in-memory or on-disk index —
        DocumentStore.reset() and deleting index.pkl handle that.
        """
        self.col.delete_many({})