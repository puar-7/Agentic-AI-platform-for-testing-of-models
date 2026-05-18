"""
backend/black_box_service/tasks.py

Phase 1 multi-user changes:
    - Each task creates an isolated workspace at:
          shared_workspace/jobs/{celery_task_id}/
    - A symlink 'data' inside the job workspace points to the shared
      read-only dataset directory (shared_workspace/data/) so that
      dataset_loader.py can resolve os.path.abspath("data") correctly
      after os.chdir() moves CWD into the job workspace. No changes
      to dataset_loader.py are required.
    - Build lock completely removed — jobs queue naturally in Celery's
      Redis queue.  release_build_lock() is gone from the finally block.
    - run_blackbox_build() now receives job_id so harvest_results()
      can generate correctly-scoped image URLs.

CONCURRENCY WARNING — still applies in Phase 1:
    safe_workspace() calls os.chdir() which is PROCESS-WIDE.
    --concurrency=1 is MANDATORY in Phase 1.  Do NOT increase it.
    Increasing concurrency requires Phase 2 (eliminating os.chdir).

    Safeguards that must remain through Phase 1:
        1. celery_app.conf: worker_prefetch_multiplier = 1
        2. celery_app.conf: worker_max_tasks_per_child = 1
        3. docker-compose: celery-worker uses --concurrency=1
"""

import os
import sys

# ------------------------------------------------------------------
# PATH HACK — mirrors adapter.py so Celery worker finds black_box_core
# ------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
core_dir    = os.path.abspath(os.path.join(current_dir, "..", "black_box_core"))
if core_dir not in sys.path:
    sys.path.insert(0, core_dir)

from backend.celery_app import celery_app
from backend.black_box_service.adapter import run_blackbox_build

# ------------------------------------------------------------------
# Directory constants — computed at import time while CWD is still /app
# ------------------------------------------------------------------

# Root directory for all per-job isolated workspaces
JOBS_BASE_DIR = os.path.abspath("./backend/storage/shared_workspace/jobs")

# Shared read-only dataset directory.
# Each job workspace gets a 'data/' symlink pointing here so that
# dataset_loader.py finds the datasets after os.chdir() into the job dir.
SHARED_DATA_DIR = os.path.abspath("./backend/storage/shared_workspace/data")


# ------------------------------------------------------------------
# Workspace setup helper
# ------------------------------------------------------------------

def _setup_job_workspace(job_id: str) -> str:
    """
    Create an isolated workspace directory for one pipeline execution.

    Directory structure created:
        jobs/{job_id}/
            data  →  ../../data   (symlink to shared dataset directory)
            [embeddings/]         (created by Runner on demand)
            [faiss_indexes/]      (created by Runner on demand)
            [outputs/]            (created by Runner on demand)
            [metadata/]           (created by Runner on demand)

    The symlink is the key mechanism: when safe_workspace() does
    os.chdir(jobs/{job_id}/) and dataset_loader.py calls
    os.path.abspath("data"), it resolves to jobs/{job_id}/data which
    follows the symlink to the shared dataset directory.

    Returns:
        Absolute path to the job workspace directory.

    Notes on symlink handling:
        - os.path.lexists() detects any existing entry at the path,
          including broken symlinks, without following them.
        - os.path.isdir() follows symlinks; returns False for a broken
          symlink. If a broken symlink exists (e.g. from a previous
          failed run where SHARED_DATA_DIR was temporarily missing),
          we remove it and recreate it so the pipeline gets a working
          link on retry.
        - If SHARED_DATA_DIR does not exist, we skip symlink creation
          and let the pipeline fail with DatasetLoader's clear
          "Dataset folder not found" error rather than a confusing
          OSError about a broken symlink.
    """
    workspace = os.path.join(JOBS_BASE_DIR, job_id)
    os.makedirs(workspace, exist_ok=True)

    data_link = os.path.join(workspace, "data")

    # Remove a broken symlink left by a previous failed run so we can
    # recreate it cleanly. os.path.isdir follows the link — if it
    # returns False for an existing lexists entry, the link is broken.
    if os.path.lexists(data_link) and not os.path.isdir(data_link):
        os.unlink(data_link)
        print(
            f"[Task:{job_id}] Removed broken data symlink at {data_link}. "
            "Will recreate."
        )

    if not os.path.lexists(data_link):
        if os.path.isdir(SHARED_DATA_DIR):
            os.symlink(SHARED_DATA_DIR, data_link)
            print(
                f"[Task:{job_id}] Created data symlink: "
                f"{data_link} → {SHARED_DATA_DIR}"
            )
        else:
            # Data directory not present yet — pipeline will fail with a
            # clear error from DatasetLoader. Log a warning here so the
            # system logs indicate the root cause before the pipeline starts.
            print(
                f"[Task:{job_id}] WARNING: Shared data directory not found at "
                f"{SHARED_DATA_DIR}. Dataset loading will fail. "
                f"Place datasets under shared_workspace/data/<dataset_name>/ "
                f"and resubmit the job."
            )

    return workspace


# ------------------------------------------------------------------
# Celery task
# ------------------------------------------------------------------

@celery_app.task(
    bind=True,
    name="blackbox.run_pipeline",

    # Never auto-retry — the pipeline is expensive, stateful, and writes
    # to the filesystem. A retry would likely fail for the same reason.
    max_retries=0,

    # Emit STARTED state immediately when the worker picks up the task
    # so get_job_status can distinguish "queued" from "running".
    track_started=True,
)
def run_blackbox_pipeline(
    self,
    dataset_name: str,
    model_name:   str,
    similarity:   str,
    explainer:    str,
) -> dict:
    """
    Full black-box build pipeline as a Celery task.

    Each invocation creates its own isolated workspace so outputs from
    concurrent (queued) users never collide.  Jobs queue naturally when
    the worker is busy — no rejection occurs.

    Celery state progression:
        PENDING   → registered in Redis, worker has not picked it up yet
        STARTED   → worker picked it up (emitted automatically)
        PROGRESS  → emitted via self.update_state() below
        SUCCESS   → pipeline returned; .result contains metrics + images
        FAILURE   → pipeline raised; .result contains the exception

    Returns:
        dict with keys: dataset_name, model_name, similarity, explainer,
                        metrics (dict), images (list of dicts)

    Raises:
        Any exception from the pipeline — Celery stores it as FAILURE.
        No lock release is needed — the build lock was removed in Phase 1.
    """
    job_id = self.request.id  # Celery task ID doubles as the unique job ID

    # Emit initial PROGRESS state so polling clients see meaningful status
    # before the heavy pipeline steps begin.
    self.update_state(
        state="PROGRESS",
        meta={
            "step": (
                f"Initializing pipeline — "
                f"{model_name} on {dataset_name} "
                f"({similarity} / {explainer})"
            ),
            "dataset_name": dataset_name,
            "model_name":   model_name,
            "similarity":   similarity,
            "explainer":    explainer,
        },
    )

    print(
        f"[Task:{job_id}] Starting — "
        f"dataset={dataset_name} model={model_name} "
        f"similarity={similarity} explainer={explainer}"
    )

    # Create the isolated workspace and data symlink BEFORE os.chdir()
    # so the absolute path computations use CWD = /app (the correct base).
    workspace_dir = _setup_job_workspace(job_id)
    print(f"[Task:{job_id}] Workspace: {workspace_dir}")

    # Run the full pipeline — raises on failure so Celery marks FAILURE.
    # No try/finally needed for lock release (lock removed in Phase 1).
    result = run_blackbox_build(
        workspace_dir=workspace_dir,
        dataset_name=dataset_name,
        model_name=model_name,
        similarity=similarity,
        explainer=explainer,
        job_id=job_id,
    )

    print(
        f"[Task:{job_id}] Completed — "
        f"images={len(result.get('images', []))}"
    )

    # ------------------------------------------------------------------
    # Sync pipeline outputs to storage backend.
    # When STORAGE_BACKEND=local this is a no-op (files already in place).
    # When STORAGE_BACKEND=minio this uploads heatmaps, metrics, etc.
    # Non-fatal: a sync failure must never mark the pipeline as FAILED.
    # ------------------------------------------------------------------
    try:
        from backend.services.storage_sync import sync_job_outputs_to_storage
        synced = sync_job_outputs_to_storage(
            job_id=job_id,
            workspace_dir=workspace_dir,
        )
        if synced > 0:
            print(f"[Task:{job_id}] Synced {synced} output files to storage backend")
    except Exception as exc:
        print(
            f"[Task:{job_id}] WARNING: Storage sync failed (non-fatal): "
            f"{type(exc).__name__}: {exc}"
        )

    # Return value is stored in Redis by Celery.
    # AsyncResult(job_id).result == this dict when state == SUCCESS.
    return result