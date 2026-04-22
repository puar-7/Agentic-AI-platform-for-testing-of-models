"""
backend/black_box_service/redis_utils.py

Phase 1 multi-user refactor:
    Build lock (Redis SETNX) removed entirely.
    Jobs queue naturally via Celery — no rejection, no global mutex.

    Remaining responsibilities:
        - Task ID registry: distinguish PENDING (genuinely queued) from
          PENDING (unknown ID — Celery returns PENDING for both cases).
        - Celery state → canonical status dict consumed by polling clients.
"""

import os
from typing import Optional

import redis
from celery.result import AsyncResult

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# Redis set containing all task_ids ever submitted via run_build.
# Used by get_task_status_dict to distinguish:
#   PENDING + known ID   → "processing"  (genuinely queued)
#   PENDING + unknown ID → "not_found"   (bad ID or result expired)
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
# Task registry helpers
# ------------------------------------------------------------------

def register_task(task_id: str) -> None:
    """
    Add task_id to the known tasks set immediately after dispatch.
    Must be called right after task = some_task.delay(...).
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
# Celery state → canonical status dict
# ------------------------------------------------------------------

def get_task_status_dict(async_result: AsyncResult, task_id: str) -> dict:
    """
    Maps a Celery AsyncResult to the canonical status dict consumed by:
        - BlackBoxNode's polling loop (black_box_node.py)
        - REST /status/{job_id} endpoint (server.py on port 8001)
        - MCP get_job_status tool (mcp_tools.py)

    Celery state → our status mapping:
        PENDING  + unknown ID  → "not_found"
        PENDING  + known ID   → "processing"  (queued, worker hasn't started)
        STARTED               → "processing"  (worker picked it up)
        PROGRESS              → "processing"  (custom state from task)
        SUCCESS               → "completed"   (result = metrics + images)
        FAILURE               → "failed"      (result = exception)
        REVOKED               → "failed"      (task was cancelled)

    The returned dict always contains "status" and "job_id".
    "completed" additionally contains metrics, images, and config echo.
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
    # REVOKED — task was cancelled before execution
    # ------------------------------------------------------------------
    if state == "REVOKED":
        return {
            "job_id": task_id,
            "status": "failed",
            "error": "Task was revoked before execution.",
        }

    # ------------------------------------------------------------------
    # PENDING — either genuinely queued or unknown task ID
    # ------------------------------------------------------------------
    if state == "PENDING":
        if not is_known_task(task_id):
            return {
                "job_id": task_id,
                "status": "not_found",
                "message": (
                    "No task found with this ID. It may not have been "
                    "registered yet (poll again in a moment) or the result "
                    "has expired (24 hour TTL)."
                ),
            }
        return {
            "job_id": task_id,
            "status": "processing",
            "step": "Task is queued, waiting for Celery worker to pick it up.",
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