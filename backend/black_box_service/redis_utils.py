"""
backend/black_box_service/redis_utils.py

Shared Redis helpers for:
    - Build lock management  (only one build at a time)
    - Task ID registry       (distinguish PENDING vs not_found)
    - Celery → status dict   (used by both mcp_tools.py and server.py)

Kept in a separate module to avoid circular imports:
    mcp_tools.py  imports: acquire_build_lock, register_task, get_task_status_dict
    tasks.py      imports: release_build_lock
    server.py     imports: everything above
"""

import os
from typing import Optional

import redis
from celery.result import AsyncResult

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# ------------------------------------------------------------------
# Key names
# ------------------------------------------------------------------

# Stores the task_id of the currently running build.
# Value is "acquiring" during the brief window between lock acquisition
# and task dispatch, then updated to the real Celery task_id.
BUILD_LOCK_KEY = "blackbox:build_lock"

# Auto-expiry: if the worker crashes without releasing, the lock
# self-releases after 2 hours so new builds are not permanently blocked.
BUILD_LOCK_TTL = 7200  # seconds

# Redis set containing all task_ids ever submitted.
# Used to distinguish Celery's PENDING (genuinely queued) from
# PENDING (unknown task ID — Celery returns PENDING for both).
KNOWN_TASKS_KEY = "blackbox:known_tasks"
KNOWN_TASKS_TTL = 86400  # 24 hours — matches result_expires in celery_app.py


# ------------------------------------------------------------------
# Client factory
# ------------------------------------------------------------------

def get_redis_client() -> redis.Redis:
    """
    Returns a Redis client instance.
    decode_responses=True means all values come back as str, not bytes.
    """
    return redis.Redis.from_url(REDIS_URL, decode_responses=True)


# ------------------------------------------------------------------
# Build lock helpers
# ------------------------------------------------------------------

def acquire_build_lock(placeholder: str = "acquiring") -> bool:
    """
    Atomically acquire the build lock using SET NX EX.

    SET NX  — set only if key does not exist (atomic, no race condition)
    EX TTL  — auto-expire so a crashed worker never leaves a stuck lock

    Args:
        placeholder: Initial value stored in the lock key.
                     Caller should update this to the real task_id
                     using update_build_lock() after task dispatch.

    Returns:
        True  — lock acquired; this caller has exclusive access.
        False — lock already held; another build is running.
    """
    r = get_redis_client()
    return bool(r.set(BUILD_LOCK_KEY, placeholder, nx=True, ex=BUILD_LOCK_TTL))


def update_build_lock(task_id: str) -> None:
    """
    Update the lock value from the temporary placeholder to the real
    Celery task_id. Does NOT change NX — we already hold the lock.
    Refreshes TTL to full 2 hours from now.
    """
    r = get_redis_client()
    r.set(BUILD_LOCK_KEY, task_id, ex=BUILD_LOCK_TTL)


def release_build_lock() -> None:
    """
    Release the build lock.
    Called by the Celery task in its finally block on success or failure.
    """
    r = get_redis_client()
    r.delete(BUILD_LOCK_KEY)
    print("[RedisUtils] Build lock released.")


def get_active_task_id() -> Optional[str]:
    """
    Returns the task_id of the currently running or queued build.
    Returns None if no build is active.
    """
    r = get_redis_client()
    value = r.get(BUILD_LOCK_KEY)
    # Ignore the temporary placeholder value set during lock acquisition
    if value == "acquiring":
        return None
    return value


# ------------------------------------------------------------------
# Task registry helpers
# ------------------------------------------------------------------

def register_task(task_id: str) -> None:
    """
    Add task_id to the known tasks set.
    Must be called immediately after dispatching a Celery task so that
    get_task_status_dict() can distinguish PENDING (queued) from
    PENDING (unknown ID).
    """
    r = get_redis_client()
    r.sadd(KNOWN_TASKS_KEY, task_id)
    r.expire(KNOWN_TASKS_KEY, KNOWN_TASKS_TTL)


def is_known_task(task_id: str) -> bool:
    """
    Returns True if this task_id was registered via register_task().
    Returns False for random/unknown task IDs.
    """
    r = get_redis_client()
    return bool(r.sismember(KNOWN_TASKS_KEY, task_id))


# ------------------------------------------------------------------
# Celery state → status dict
# ------------------------------------------------------------------

def get_task_status_dict(async_result: AsyncResult, task_id: str) -> dict:
    """
    Maps a Celery AsyncResult to the canonical status dict consumed by:
        - BlackBoxNode's polling loop (black_box_node.py)
        - The REST /status/{job_id} endpoint (server.py)
        - The MCP get_job_status tool (mcp_tools.py)

    Celery state → our status mapping:
        PENDING  + unknown ID  → "not_found"
        PENDING  + known ID   → "processing"  (genuinely queued)
        STARTED               → "processing"  (worker picked it up)
        PROGRESS              → "processing"  (custom state from task)
        SUCCESS               → "completed"   (result = metrics + images)
        FAILURE               → "failed"      (result = exception)
        REVOKED               → "failed"      (task was cancelled)

    The returned dict always contains "status" and "job_id".
    "completed" additionally contains metrics and images.
    "failed" additionally contains error.
    "processing" optionally contains step (human-readable progress string).
    """
    state = async_result.state

    # ------------------------------------------------------------------
    # SUCCESS — pipeline ran to completion
    # ------------------------------------------------------------------
    if state == "SUCCESS":
        result = async_result.result or {}
        return {
            "job_id": task_id,
            "status": "completed",
            # Spread the task return value — contains:
            # dataset_name, model_name, similarity, explainer, metrics, images
            **result,
        }

    # ------------------------------------------------------------------
    # FAILURE — task raised an unhandled exception
    # ------------------------------------------------------------------
    if state == "FAILURE":
        exc = async_result.result
        return {
            "job_id": task_id,
            "status": "failed",
            "error": str(exc) if exc else "Unknown pipeline error.",
        }

    # ------------------------------------------------------------------
    # REVOKED — task was cancelled (e.g. duplicate dispatch rejection)
    # ------------------------------------------------------------------
    if state == "REVOKED":
        return {
            "job_id": task_id,
            "status": "failed",
            "error": "Task was revoked before execution.",
        }

    # ------------------------------------------------------------------
    # PENDING — either genuinely queued or unknown task ID
    # Celery returns PENDING for both cases — we disambiguate via the
    # known tasks registry.
    # ------------------------------------------------------------------
    if state == "PENDING":
        if not is_known_task(task_id):
            return {
                "job_id": task_id,
                "status": "not_found",
                "message": (
                    "No task found with this ID. It may not have been "
                    "registered yet if polled immediately after run_build."
                ),
            }
        return {
            "job_id": task_id,
            "status": "processing",
            "step": "Task is queued, waiting for Celery worker.",
        }

    # ------------------------------------------------------------------
    # STARTED or PROGRESS — task is actively running
    # ------------------------------------------------------------------
    info = async_result.info
    step = "Running pipeline..."
    if isinstance(info, dict):
        step = info.get("step", step)

    return {
        "job_id": task_id,
        "status": "processing",
        "step": step,
    }