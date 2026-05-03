"""
backend/celery_app.py

Celery application instance and configuration.

Imported by:
    - Celery worker process  (discovers tasks via include=[])
    - mcp_tools.py           (dispatches tasks, checks AsyncResult)
    - tasks.py               (task definitions)
    - server.py              (REST status endpoint)

Broker + result backend both point to Redis.
REDIS_URL is read from env var — defaults to localhost for local dev,
overridden to redis://redis:6379/0 in Docker Compose via .env.
"""

import os
from celery import Celery

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "blackbox_tasks",
    broker=REDIS_URL,
    backend=REDIS_URL,
    # Auto-discover task definitions so the worker finds them on startup.
    include=[
        "backend.black_box_service.tasks",
        "backend.black_box_service.analysis_tasks",
    ],
)

celery_app.conf.update(
    # ------------------------------------------------------------------
    # Broker Transport Options
    # ------------------------------------------------------------------
    # Extend Redis visibility timeout to 24 hours to prevent tasks that take 
    # longer than 1 hour from being duplicated and retried by another worker.
    broker_transport_options={'visibility_timeout': 86400},

    # ------------------------------------------------------------------
    # Result storage
    # ------------------------------------------------------------------
    # Keep results in Redis for 24 hours.
    # After this, AsyncResult.state returns PENDING (ambiguous).
    result_expires=86400,

    # ------------------------------------------------------------------
    # Reliability
    # ------------------------------------------------------------------
    # Task only acknowledged AFTER it completes (success or failure).
    # If the worker process dies mid-task, the task is re-queued.
    # Important for long-running ML pipelines.
    task_acks_late=True,

    # Worker fetches exactly one task at a time.
    # Prevents a second task from being pre-fetched while one is running.
    # Critical because safe_workspace() uses os.chdir() which is
    # process-wide — two concurrent tasks would corrupt each other's CWD.
    worker_prefetch_multiplier=1,

    # ------------------------------------------------------------------
    # Concurrency hard limit
    # ------------------------------------------------------------------
    # Restart the worker process after each completed task.
    # Guarantees clean process state (no lingering CWD changes, no
    # memory leaks from PyTorch/FAISS between builds).
    # Acceptable cost: startup overhead is trivial vs 20-min pipeline.
    worker_max_tasks_per_child=1,

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],

    # ------------------------------------------------------------------
    # Timezone
    # ------------------------------------------------------------------
    timezone="Asia/Kolkata",
    enable_utc=True,

    # ------------------------------------------------------------------
    # Time limits
    # ------------------------------------------------------------------
    # Hard kill after 24 hours — prevents zombie tasks if pipeline hangs.
    task_time_limit=86400,
    # Soft warning at 24 hours — raises SoftTimeLimitExceeded inside task.
    task_soft_time_limit=86400,

    # ------------------------------------------------------------------
    # Task tracking
    # ------------------------------------------------------------------
    # Emit STARTED state when worker picks up a task.
    # Needed so get_job_status can distinguish "queued" from "running".
    task_track_started=True,
)

# ------------------------------------------------------------------
# Module-level alias required by the Celery CLI.
#
# When you run:
#   celery -A backend.celery_app worker
# Celery looks for an object called "app" OR "celery_app" at the
# module's top level. Having both names avoids any ambiguity and
# makes the module work regardless of which convention is assumed.
# ------------------------------------------------------------------
app = celery_app
