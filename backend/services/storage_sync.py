"""
backend/services/storage_sync.py

Syncs local pipeline outputs to the active StorageBackend after a
Celery job completes.

WHY THIS EXISTS:
    The ML pipeline (Runner) writes all outputs to local disk via
    os.chdir() into the job workspace.  That code is deep inside
    black_box_core and cannot be abstracted without a massive refactor.

    This module runs AFTER the pipeline finishes.  It walks the job's
    local output directory and uploads every file to the storage backend
    under the "job-artifacts" bucket with the key pattern:
        {job_id}/outputs/heatmaps/overlays/img_001_overlay.jpg

    When STORAGE_BACKEND=local, this is a no-op — the files are already
    on the filesystem where LocalStorageBackend expects them.

    When STORAGE_BACKEND=minio, this uploads the local files to MinIO
    so that presigned URLs and get_local_path() work for downstream
    consumers (report_builder, frontend image display).

Called by:
    backend/black_box_service/tasks.py — after run_blackbox_build() returns
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def sync_job_outputs_to_storage(
    job_id: str,
    workspace_dir: str,
    subdirs: Optional[list] = None,
) -> int:
    """
    Upload all files from a job's local workspace to the storage backend.

    Args:
        job_id:        Celery task ID (used as the key prefix)
        workspace_dir: Absolute path to jobs/{job_id}/ on local disk
        subdirs:       Subdirectories to sync (default: ["outputs"]).
                       Relative to workspace_dir.

    Returns:
        Number of files uploaded.  Returns 0 if backend is local
        (skip — files are already in place).

    This function is idempotent — re-running it overwrites existing
    objects with the same data.
    """
    from backend.services.storage_factory import get_storage_backend
    from backend.services.local_storage_backend import LocalStorageBackend

    storage = get_storage_backend()

    # No-op for local storage — files are already where they need to be
    if isinstance(storage, LocalStorageBackend):
        logger.debug(
            f"[StorageSync] Skipping sync for job {job_id} — "
            f"using local storage backend"
        )
        return 0

    if subdirs is None:
        subdirs = ["outputs"]

    uploaded = 0

    for subdir in subdirs:
        local_root = os.path.join(workspace_dir, subdir)
        if not os.path.isdir(local_root):
            continue

        for dirpath, _, filenames in os.walk(local_root):
            for fname in filenames:
                local_path = os.path.join(dirpath, fname)
                # Key: {job_id}/outputs/heatmaps/overlays/img_001.jpg
                rel = os.path.relpath(local_path, workspace_dir)
                key = f"{job_id}/{rel.replace(os.sep, '/')}"

                try:
                    with open(local_path, "rb") as fh:
                        storage.put("job-artifacts", key, fh.read())
                    uploaded += 1
                except Exception as exc:
                    logger.warning(
                        f"[StorageSync] Failed to upload {key}: "
                        f"{type(exc).__name__}: {exc}"
                    )

    logger.info(
        f"[StorageSync] Job {job_id}: synced {uploaded} files to "
        f"{type(storage).__name__}"
    )
    return uploaded


def sync_report_to_storage(report_path: str) -> Optional[str]:
    """
    Upload a generated .docx report to the storage backend.

    Args:
        report_path: Absolute local path to the .docx file.

    Returns:
        The storage key (e.g. "xai_report_abc123.docx") if uploaded,
        or None if already on local storage or upload failed.
    """
    from backend.services.storage_factory import get_storage_backend
    from backend.services.local_storage_backend import LocalStorageBackend

    storage = get_storage_backend()

    if isinstance(storage, LocalStorageBackend):
        return None  # Already on disk

    if not os.path.isfile(report_path):
        return None

    key = os.path.basename(report_path)
    try:
        storage.put_file("reports", key, report_path)
        logger.info(f"[StorageSync] Report uploaded: reports/{key}")
        return key
    except Exception as exc:
        logger.warning(
            f"[StorageSync] Failed to upload report {key}: "
            f"{type(exc).__name__}: {exc}"
        )
        return None