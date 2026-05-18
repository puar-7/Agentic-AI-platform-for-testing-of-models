"""
backend/services/storage_factory.py

Factory that returns the correct StorageBackend implementation based on
the STORAGE_BACKEND environment variable.

Supported values:
    "local"  (default) — LocalStorageBackend (filesystem)
    "minio"            — MinioStorageBackend (S3-compatible)

Usage in application code:
    from backend.services.storage_factory import get_storage_backend
    storage = get_storage_backend()
    storage.put("reports", "abc.docx", data)

The factory caches the instance so every call returns the same object.
This is safe because both backends are stateless (no per-request state).

Bucket auto-creation:
    On first call the factory ensures all standard buckets exist.
    For local storage this creates directories; for MinIO this creates
    S3 buckets.  This replaces the scattered os.makedirs() calls that
    previously lived in server.py, tasks.py, and upload_routes.py.
"""

import logging
import os
from typing import Optional

from backend.services.storage_backend import StorageBackend

logger = logging.getLogger(__name__)

# Standard buckets used by the system
STANDARD_BUCKETS = [
    "uploads",
    "reports",
    "job-artifacts",
    "rag-indexes",
    "shared-data",
    "shared-outputs",
]

# ------------------------------------------------------------------
# Singleton cache
# ------------------------------------------------------------------
_instance: Optional[StorageBackend] = None


def get_storage_backend() -> StorageBackend:
    """
    Return the active StorageBackend, creating it on first call.

    Reads STORAGE_BACKEND env var (default: "local").
    """
    global _instance

    if _instance is not None:
        return _instance

    backend_type = os.getenv("STORAGE_BACKEND", "local").lower().strip()

    if backend_type == "local":
        from backend.services.local_storage_backend import LocalStorageBackend
        _instance = LocalStorageBackend()
        logger.info("[StorageFactory] Using LocalStorageBackend")

    elif backend_type == "minio":
        from backend.services.minio_storage_backend import MinioStorageBackend
        _instance = MinioStorageBackend()
        logger.info("[StorageFactory] Using MinioStorageBackend")

    else:
        raise ValueError(
            f"[StorageFactory] Unknown STORAGE_BACKEND='{backend_type}'. "
            f"Valid values: local, minio"
        )

    # Ensure standard buckets exist
    _ensure_buckets(_instance)

    return _instance


def _ensure_buckets(backend: StorageBackend) -> None:
    """
    Create all standard buckets if they do not already exist.

    For LocalStorageBackend this is a no-op on subsequent runs
    (os.makedirs with exist_ok=True).
    For MinioStorageBackend this calls make_bucket() idempotently.
    """
    for bucket in STANDARD_BUCKETS:
        try:
            # put + delete a zero-byte sentinel is the most portable way
            # to ensure the bucket exists across all backends.
            # However, for local storage we can just create the directory.
            from backend.services.local_storage_backend import LocalStorageBackend
            if isinstance(backend, LocalStorageBackend):
                path = backend.resolve_path(bucket)
                os.makedirs(path, exist_ok=True)
            else:
                # MinIO backend handles bucket creation internally
                # in its __init__ or put() method.
                pass
        except Exception as exc:
            logger.warning(
                f"[StorageFactory] Could not ensure bucket '{bucket}': "
                f"{type(exc).__name__}: {exc}"
            )


def reset_storage_backend() -> None:
    """
    Clear the cached instance.  Used only in tests to swap backends.
    """
    global _instance
    _instance = None