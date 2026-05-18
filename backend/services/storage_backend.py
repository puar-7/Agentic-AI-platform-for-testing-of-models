"""
backend/services/storage_backend.py

Abstract storage backend interface.

All file I/O in the system flows through this contract so the underlying
storage engine (local filesystem, MinIO, S3, …) can be swapped via a
single environment variable without touching business logic.

Design principles:
  - Bucket semantics: callers address objects as (bucket, key) pairs.
    On local disk, bucket → top-level directory.  On MinIO/S3, bucket
    → real S3 bucket.
  - Binary-first: put/get operate on raw bytes.  JSON helpers are
    convenience wrappers only.
  - No exceptions for "not found": get/exists return None/False.
    Callers decide how to handle missing objects.
  - Thread-safe: implementations must be safe for concurrent use from
    FastAPI async workers and Celery tasks.

Buckets used by this project (see storage_factory.py for creation):
    uploads          — user-uploaded documents
    reports          — generated .docx report files
    job-artifacts    — per-job outputs (heatmaps, embeddings, FAISS indexes)
    rag-indexes      — persistent RAG FAISS+BM25 pickles
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class StorageBackend(ABC):
    """Abstract contract for all storage backends."""

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    @abstractmethod
    def put(self, bucket: str, key: str, data: bytes) -> None:
        """
        Store raw bytes at (bucket, key).
        Creates the bucket/directory transparently if it does not exist.
        Overwrites silently if the key already exists.
        """

    @abstractmethod
    def get(self, bucket: str, key: str) -> Optional[bytes]:
        """
        Retrieve raw bytes for (bucket, key).
        Returns None if the object does not exist.
        """

    @abstractmethod
    def exists(self, bucket: str, key: str) -> bool:
        """Return True if (bucket, key) exists."""

    @abstractmethod
    def delete(self, bucket: str, key: str) -> bool:
        """
        Delete the object at (bucket, key).
        Returns True if something was deleted, False if it did not exist.
        """

    @abstractmethod
    def list_keys(self, bucket: str, prefix: str = "") -> List[str]:
        """
        List all keys in *bucket* whose name starts with *prefix*.
        Returns an empty list if the bucket does not exist.
        """

    @abstractmethod
    def get_url(self, bucket: str, key: str, expires: int = 3600) -> Optional[str]:
        """
        Return a URL through which the object can be fetched.

        For local storage this is a relative path suitable for
        StaticFiles or a proxy endpoint.  For MinIO/S3 this is a
        presigned URL valid for *expires* seconds.

        Returns None if the object does not exist.
        """

    @abstractmethod
    def get_local_path(self, bucket: str, key: str) -> Optional[str]:
        """
        Return an absolute filesystem path to the object, downloading
        to a temporary location if the backend is remote.

        This exists because python-docx and other libraries need a
        real file path (not bytes) for image embedding.

        Returns None if the object does not exist.
        """

    # ------------------------------------------------------------------
    # Convenience: JSON helpers
    # ------------------------------------------------------------------

    def put_json(self, bucket: str, key: str, obj: Any) -> None:
        """Serialize *obj* as JSON and store it."""
        data = json.dumps(obj, indent=2, default=str).encode("utf-8")
        self.put(bucket, key, data)

    def get_json(self, bucket: str, key: str) -> Optional[Dict]:
        """Retrieve and parse a JSON object.  Returns None on miss."""
        raw = self.get(bucket, key)
        if raw is None:
            return None
        return json.loads(raw.decode("utf-8"))

    # ------------------------------------------------------------------
    # Convenience: file-like helpers
    # ------------------------------------------------------------------

    def put_file(self, bucket: str, key: str, local_path: str) -> None:
        """Read a local file and store it at (bucket, key)."""
        with open(local_path, "rb") as fh:
            self.put(bucket, key, fh.read())

    def get_to_file(self, bucket: str, key: str, local_path: str) -> bool:
        """
        Download (bucket, key) to *local_path*.
        Returns True on success, False if the object does not exist.
        """
        data = self.get(bucket, key)
        if data is None:
            return False
        import os
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        with open(local_path, "wb") as fh:
            fh.write(data)
        return True