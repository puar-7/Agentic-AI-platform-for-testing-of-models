# backend/black_box_service/mcp_tools.py
#
# Exposes the black-box pipeline as three MCP tools.
# Pure interface layer — no ML pipeline code lives here.
#
# Changes from original version:
#   - _build_lock (threading.Lock) REMOVED.
#     Concurrency control is now a Redis SETNX lock — survives restarts,
#     visible across processes, atomically set-if-not-exists.
#
#   - run_build now:
#       1. Checks Redis for an active build (non-blocking)
#       2. Acquires Redis lock with a temp placeholder (atomic)
#       3. Dispatches run_blackbox_pipeline.delay() (Celery)
#       4. Updates lock to real task_id
#       5. Registers task_id so get_job_status can detect PENDING vs unknown
#
#   - get_job_status now reads AsyncResult(task_id) from Celery/Redis
#     instead of reading a JSON file from disk.
#
#   - run_inference is UNCHANGED.

import os

from celery.result import AsyncResult
from fastmcp import FastMCP

from backend.celery_app import celery_app
from backend.black_box_service.adapter import run_blackbox_inference
from backend.black_box_service.redis_utils import (
    acquire_build_lock,
    update_build_lock,
    release_build_lock,
    get_active_task_id,
    register_task,
    get_redis_client,
    get_task_status_dict,
    BUILD_LOCK_KEY,
    BUILD_LOCK_TTL,
)

# Must match WORKSPACE_DIR in server.py
WORKSPACE_DIR = os.path.abspath("./backend/storage/shared_workspace")

# ----------------------------------------------------------
# MCP server instance
# ----------------------------------------------------------
mcp = FastMCP(
    name="black-box-pipeline",
    instructions=(
        "Provides tools to run the XAI black-box face recognition pipeline. "
        "Use run_build to start a pipeline job and receive a job_id. "
        "Poll get_job_status until status is 'completed' or 'failed'. "
        "Use run_inference for single-image retrieval after a build."
    ),
)


# ----------------------------------------------------------
# Tool 1 — run_build
# ----------------------------------------------------------

@mcp.tool()
def run_build(
    dataset_name: str,
    model_name: str,
    similarity: str,
    explainer: str,
) -> dict:
    """
    Start the full black-box build pipeline as a background Celery job.

    Steps fired in the background:
        embedding extraction → FAISS indexing → evaluation → LIME explanations

    Returns a job_id immediately. The pipeline may take 10–30 minutes.
    Poll get_job_status with this job_id to track progress.

    Only one build may run at a time. A second concurrent call returns
    status "rejected" with the active_job_id — poll that instead of
    starting a new build.

    Concurrency control uses a Redis SETNX lock (not a threading.Lock)
    so it survives service restarts and is visible across processes.
    """
    # Lazy import avoids circular import at module load time.
    # (tasks.py imports from adapter.py which imports from this file's
    # sibling modules — lazy import breaks the cycle at runtime.)
    from backend.black_box_service.tasks import run_blackbox_pipeline

    # ----------------------------------------------------------
    # Step 1 — Non-blocking check: is another build running?
    #
    # This is a fast-path rejection before attempting lock acquisition.
    # Not strictly necessary (acquire_build_lock handles the real race),
    # but gives a cleaner error message with the active_job_id included.
    # ----------------------------------------------------------
    active_task_id = get_active_task_id()
    if active_task_id:
        return {
            "status": "rejected",
            "message": (
                "A build is already in progress. "
                "Poll get_job_status with the existing job_id, "
                "or wait for it to complete before starting a new build."
            ),
            "active_job_id": active_task_id,
        }

    # ----------------------------------------------------------
    # Step 2 — Atomic lock acquisition
    #
    # SET NX EX: set key only if it doesn't exist, with TTL.
    # Atomic at the Redis level — no race condition possible.
    # We use a temporary placeholder so that even if dispatch fails
    # below, any concurrent caller sees the lock as held.
    # ----------------------------------------------------------
    if not acquire_build_lock(placeholder="acquiring"):
        # Another request acquired the lock between our check and here.
        active_task_id = get_active_task_id()
        return {
            "status": "rejected",
            "message": (
                "A build started concurrently. "
                "Poll get_job_status with the existing job_id."
            ),
            "active_job_id": active_task_id or "unknown",
        }

    # ----------------------------------------------------------
    # Step 3 — Dispatch Celery task
    #
    # .delay() is asynchronous — returns immediately with a task
    # handle. The task is placed in the Redis queue and picked up
    # by the Celery worker (running as a separate Docker service).
    # ----------------------------------------------------------
    try:
        task = run_blackbox_pipeline.delay(
            dataset_name=dataset_name,
            model_name=model_name,
            similarity=similarity,
            explainer=explainer,
        )
        task_id = task.id

    except Exception as e:
        # Dispatch failed (e.g. Redis unreachable) — release lock
        # so the caller can retry rather than being permanently blocked.
        release_build_lock()
        print(f"[MCP:run_build] Dispatch failed: {e}")
        return {
            "status": "failed",
            "message": f"Failed to dispatch build task: {type(e).__name__}: {e}",
        }

    # ----------------------------------------------------------
    # Step 4 — Update lock with real task_id
    #
    # Now that we have the Celery-assigned task_id, replace the
    # "acquiring" placeholder so get_active_task_id() returns
    # the real job_id that callers can poll.
    # ----------------------------------------------------------
    update_build_lock(task_id)

    # ----------------------------------------------------------
    # Step 5 — Register task_id
    #
    # Celery returns PENDING for both "task is queued" and "unknown
    # task ID". We add the task_id to our known-tasks Redis set so
    # get_job_status can distinguish them.
    # ----------------------------------------------------------
    register_task(task_id)

    print(
        f"[MCP:run_build] Dispatched — task_id={task_id} | "
        f"dataset={dataset_name} model={model_name} "
        f"similarity={similarity} explainer={explainer}"
    )

    return {
        "status":  "processing",
        "job_id":  task_id,
        "message": (
            f"Build started in background. "
            f"Poll get_job_status with job_id='{task_id}'."
        ),
    }


# ----------------------------------------------------------
# Tool 2 — get_job_status
# ----------------------------------------------------------

@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """
    Return the current status of a build job.

    Reads from Celery's Redis result backend via AsyncResult.
    No file I/O — status is always in Redis.

    Possible status values:
        processing  — pipeline is queued or actively running
        completed   — pipeline finished; metrics and image URLs included
        failed      — pipeline crashed; error message included
        not_found   — job_id was never registered or has expired (24h)
    """
    async_result = AsyncResult(job_id, app=celery_app)
    return get_task_status_dict(async_result, job_id)


# ----------------------------------------------------------
# Tool 3 — run_inference
# ----------------------------------------------------------

@mcp.tool()
def run_inference(query_image_path: str) -> dict:
    """
    Run face retrieval inference for a single query image.

    Searches the FAISS index built by a previous run_build call.
    Requires the build to have completed successfully at least once.

    Returns top-k matches with similarity scores and matched image paths.
    """
    if not os.path.exists(query_image_path):
        return {
            "status": "failed",
            "error":  f"Image not found at path: {query_image_path}",
        }

    try:
        result = run_blackbox_inference(
            workspace_dir=WORKSPACE_DIR,
            query_image_path=query_image_path,
        )
        return result

    except FileNotFoundError as e:
        return {
            "status": "failed",
            "error":  f"Index or model not found — run build first: {e}",
        }

    except Exception as e:
        return {
            "status": "failed",
            "error":  f"{type(e).__name__}: {e}",
        }