"""
backend/services/local_storage_backend.py

Filesystem-backed implementation of StorageBackend.

Bucket → directory mapping:
    uploads       → {base_dir}/uploads/
    reports       → {base_dir}/reports/
    job-artifacts → {base_dir}/shared_workspace/jobs/
    rag-indexes   → {base_dir}/index/

This is the default backend.  It preserves 100% of the existing
behaviour — every path that the system currently reads/writes resolves
to the same location it always did.  The only difference is that the
I/O is routed through the StorageBackend interface so it can be swapped
to MinIO later.

Thread-safety:
    os.makedirs(exist_ok=True) is atomic on Linux.
    open() + write is safe for non-overlapping keys (different job_ids).
    Concurrent writes to the *same* key are last-writer-wins, which
    matches S3 semantics and is acceptable for this project.
"""

import logging
import os
import shutil
from typing import List, Optional

from backend.services.storage_backend import StorageBackend

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Bucket → subdirectory mapping
#
# This mapping centralises the previously scattered path constants
# (REPORTS_DIR, SHARED_OUTPUTS_DIR, UPLOAD_DIR, INDEX_PATH, JOBS_DIR)
# into one place.  If a bucket name is not in the map, it becomes a
# literal subdirectory under base_dir.
# ------------------------------------------------------------------
_BUCKET_DIR_MAP = {
    "uploads":       "uploads",
    "reports":       "reports",
    "job-artifacts": os.path.join("shared_workspace", "jobs"),
    "rag-indexes":   "index",
    "shared-data":   os.path.join("shared_workspace", "data"),
    "shared-outputs": os.path.join("shared_workspace", "outputs"),
}


class LocalStorageBackend(StorageBackend):
    """
    Stores objects as plain files under a base directory.

    Args:
        base_dir: Root of all storage.  Defaults to ``backend/storage``
                  (resolved at import time so it works from both the
                  project root and inside Docker at /app).
    """

    def __init__(self, base_dir: str = None):
        if base_dir is None:
            # Resolve relative to the file's location so it works
            # regardless of CWD (important for Celery workers that
            # chdir into job workspaces).
            base_dir = os.path.abspath(
                os.path.join(
                    os.path.dirname(__file__),  # backend/services/
                    "..",                        # backend/
                    "storage",                   # backend/storage/
                )
            )
        self._base = os.path.abspath(base_dir)
        logger.info(f"[LocalStorageBackend] base_dir = {self._base}")

    # ------------------------------------------------------------------
    # Path resolution
    # ------------------------------------------------------------------

    def _resolve(self, bucket: str, key: str = "") -> str:
        """
        Map (bucket, key) → absolute filesystem path.

        Examples:
            ("reports", "abc.docx")
                → /app/backend/storage/reports/abc.docx
            ("job-artifacts", "j123/outputs/heatmaps/img.jpg")
                → /app/backend/storage/shared_workspace/jobs/j123/outputs/heatmaps/img.jpg
        """
        subdir = _BUCKET_DIR_MAP.get(bucket, bucket)
        if key:
            return os.path.join(self._base, subdir, key)
        return os.path.join(self._base, subdir)

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def put(self, bucket: str, key: str, data: bytes) -> None:
        path = self._resolve(bucket, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)

    def get(self, bucket: str, key: str) -> Optional[bytes]:
        path = self._resolve(bucket, key)
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as fh:
            return fh.read()

    def exists(self, bucket: str, key: str) -> bool:
        return os.path.exists(self._resolve(bucket, key))

    def delete(self, bucket: str, key: str) -> bool:
        path = self._resolve(bucket, key)
        if os.path.isfile(path):
            os.remove(path)
            return True
        if os.path.isdir(path):
            shutil.rmtree(path)
            return True
        return False

    def list_keys(self, bucket: str, prefix: str = "") -> List[str]:
        base = self._resolve(bucket)
        search_root = os.path.join(base, prefix) if prefix else base

        if not os.path.isdir(search_root):
            # If prefix points to a directory that doesn't exist
            # try the parent and filter manually
            if prefix and not os.path.isdir(base):
                return []
            # Walk the base directory and filter by prefix
            if not os.path.isdir(base):
                return []
            search_root = base

        keys = []
        for dirpath, _, filenames in os.walk(search_root):
            for fname in filenames:
                full = os.path.join(dirpath, fname)
                rel = os.path.relpath(full, base)
                # Normalise to forward slashes (S3 convention)
                rel = rel.replace(os.sep, "/")
                if not prefix or rel.startswith(prefix):
                    keys.append(rel)
        return sorted(keys)

    def get_url(self, bucket: str, key: str, expires: int = 3600) -> Optional[str]:
        """
        Return a URL path suitable for FastAPI's StaticFiles mounts.

        Mapping mirrors what server.py currently mounts:
            job-artifacts  → /jobs/{key}
            shared-outputs → /outputs/{key}
            reports        → /reports/{key}  (if mounted)

        For buckets without a mount, returns None.
        """
        if not self.exists(bucket, key):
            return None

        if bucket == "job-artifacts":
            return f"/jobs/{key}"
        if bucket == "shared-outputs":
            return f"/outputs/{key}"
        if bucket == "reports":
            return f"/reports/{key}"
        # Fallback — no URL available for unmounted buckets
        return None

    def get_local_path(self, bucket: str, key: str) -> Optional[str]:
        path = self._resolve(bucket, key)
        if os.path.exists(path):
            return path
        return None

    # ------------------------------------------------------------------
    # Extra: direct path access (migration helper)
    #
    # During the transition period, some code may still need raw paths.
    # This method makes those callsites explicit and grep-able so they
    # can be migrated later.
    # ------------------------------------------------------------------

    def resolve_path(self, bucket: str, key: str = "") -> str:
        """
        Return the raw filesystem path for (bucket, key).
        USE SPARINGLY — this couples the caller to local storage.
        Prefer get_local_path() which returns None for missing objects.
        """
        return self._resolve(bucket, key)