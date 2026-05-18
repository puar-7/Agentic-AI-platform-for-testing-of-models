"""
backend/services/minio_storage_backend.py

MinIO/S3-compatible implementation of StorageBackend.

Uses the official minio-py SDK to communicate with the MinIO server.
Presigned URLs replace FastAPI StaticFiles mounts for serving images
(heatmaps, overlays) to the frontend.

Configuration (environment variables):
    MINIO_ENDPOINT    — host:port of the MinIO server (default: minio:9000)
    MINIO_ACCESS_KEY  — access key  (default: minioadmin)
    MINIO_SECRET_KEY  — secret key  (default: minioadmin)
    MINIO_SECURE      — "true" for HTTPS (default: "false")
    MINIO_REGION      — bucket region (default: us-east-1)

Bucket naming:
    MinIO bucket names must be DNS-compatible (lowercase, 3-63 chars,
    no underscores).  The bucket names defined in storage_factory.py
    already satisfy this ("uploads", "reports", "job-artifacts", etc.).

Temporary file caching:
    get_local_path() downloads the object to a temp directory so that
    python-docx and similar libraries can open it by path.  The temp
    files live for the duration of the process — acceptable for both
    FastAPI (short-lived request) and Celery (task restarts after each
    job via max_tasks_per_child=1).

Dependencies:
    pip install minio
    (add to requirements_main.txt and requirements_blackbox.txt)
"""

import io
import logging
import os
import tempfile
from typing import List, Optional

from backend.services.storage_backend import StorageBackend

logger = logging.getLogger(__name__)

# Temp directory for downloaded files (get_local_path)
_TEMP_DIR = os.path.join(tempfile.gettempdir(), "minio_cache")
os.makedirs(_TEMP_DIR, exist_ok=True)


class MinioStorageBackend(StorageBackend):
    """
    S3-compatible storage backend backed by MinIO.

    The client is created once at init and reused for all operations.
    Thread-safe: the minio-py Minio client is documented as thread-safe.
    """

    def __init__(self):
        try:
            from minio import Minio
        except ImportError:
            raise ImportError(
                "minio package is required for MinIO backend. "
                "Install it with: pip install minio"
            )

        self._endpoint   = os.getenv("MINIO_ENDPOINT",   "minio:9000")
        self._access_key = os.getenv("MINIO_ACCESS_KEY",  "minioadmin")
        self._secret_key = os.getenv("MINIO_SECRET_KEY",  "minioadmin")
        self._secure     = os.getenv("MINIO_SECURE", "false").lower() == "true"
        self._region     = os.getenv("MINIO_REGION", "us-east-1")

        self._client = Minio(
            endpoint=self._endpoint,
            access_key=self._access_key,
            secret_key=self._secret_key,
            secure=self._secure,
            region=self._region,
        )

        logger.info(
            f"[MinioStorageBackend] Connected to {self._endpoint} "
            f"(secure={self._secure})"
        )

        # Ensure all standard buckets exist on startup
        self._ensure_standard_buckets()

    # ------------------------------------------------------------------
    # Bucket management
    # ------------------------------------------------------------------

    # Standard buckets — duplicated from storage_factory.py to avoid
    # a circular import (storage_factory imports us, we import it).
    _STANDARD_BUCKETS = [
        "uploads",
        "reports",
        "job-artifacts",
        "rag-indexes",
        "shared-data",
        "shared-outputs",
    ]

    def _ensure_standard_buckets(self) -> None:
        """Create standard buckets if they do not already exist."""
        for bucket in self._STANDARD_BUCKETS:
            try:
                if not self._client.bucket_exists(bucket):
                    self._client.make_bucket(bucket)
                    logger.info(
                        f"[MinioStorageBackend] Created bucket: {bucket}"
                    )
            except Exception as exc:
                logger.warning(
                    f"[MinioStorageBackend] Could not create bucket "
                    f"'{bucket}': {type(exc).__name__}: {exc}"
                )

    def _ensure_bucket(self, bucket: str) -> None:
        """Ensure a single bucket exists (idempotent)."""
        try:
            if not self._client.bucket_exists(bucket):
                self._client.make_bucket(bucket)
        except Exception:
            pass  # Swallow — put() will fail with a clear error if needed

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def put(self, bucket: str, key: str, data: bytes) -> None:
        self._ensure_bucket(bucket)
        stream = io.BytesIO(data)
        self._client.put_object(
            bucket_name=bucket,
            object_name=key,
            data=stream,
            length=len(data),
        )

    def get(self, bucket: str, key: str) -> Optional[bytes]:
        try:
            response = self._client.get_object(bucket, key)
            data = response.read()
            response.close()
            response.release_conn()
            return data
        except Exception as exc:
            # minio raises S3Error for not-found; we normalise to None
            if "NoSuchKey" in str(exc) or "NoSuchBucket" in str(exc):
                return None
            # Log unexpected errors but still return None to match contract
            logger.warning(
                f"[MinioStorageBackend] get({bucket}, {key}) failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return None

    def exists(self, bucket: str, key: str) -> bool:
        try:
            self._client.stat_object(bucket, key)
            return True
        except Exception:
            return False

    def delete(self, bucket: str, key: str) -> bool:
        if not self.exists(bucket, key):
            return False
        try:
            self._client.remove_object(bucket, key)
            return True
        except Exception as exc:
            logger.warning(
                f"[MinioStorageBackend] delete({bucket}, {key}) failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return False

    def list_keys(self, bucket: str, prefix: str = "") -> List[str]:
        try:
            objects = self._client.list_objects(
                bucket,
                prefix=prefix,
                recursive=True,
            )
            return sorted([obj.object_name for obj in objects])
        except Exception:
            return []

    def get_url(self, bucket: str, key: str, expires: int = 3600) -> Optional[str]:
        """
        Generate a presigned GET URL valid for *expires* seconds.

        The frontend fetches heatmap images via these URLs instead of
        the previous StaticFiles mounts.  For reports, the backend's
        download endpoint streams the file — presigned URLs are used
        only when direct browser access is needed.
        """
        if not self.exists(bucket, key):
            return None

        try:
            from datetime import timedelta
            url = self._client.presigned_get_object(
                bucket,
                key,
                expires=timedelta(seconds=expires),
            )
            return url
        except Exception as exc:
            logger.warning(
                f"[MinioStorageBackend] presign({bucket}, {key}) failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return None

    def get_local_path(self, bucket: str, key: str) -> Optional[str]:
        """
        Download the object to a temp file and return its path.

        The temp file lives in /tmp/minio_cache/{bucket}/{key}.
        It is NOT cleaned up automatically — Celery's
        max_tasks_per_child=1 restarts the process after each task,
        and FastAPI requests are short-lived.  For long-running
        processes, call cleanup_temp_cache() periodically.
        """
        data = self.get(bucket, key)
        if data is None:
            return None

        local_path = os.path.join(_TEMP_DIR, bucket, key)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        with open(local_path, "wb") as fh:
            fh.write(data)
        return local_path

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def cleanup_temp_cache(self) -> None:
        """Remove all locally cached temp files."""
        import shutil
        if os.path.isdir(_TEMP_DIR):
            shutil.rmtree(_TEMP_DIR)
            os.makedirs(_TEMP_DIR, exist_ok=True)