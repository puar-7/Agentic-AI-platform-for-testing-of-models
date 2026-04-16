"""
backend/black_box_service/tasks.py

Celery task wrapping the full black-box build pipeline.

CONCURRENCY WARNING — READ BEFORE MODIFYING:
    run_blackbox_build() calls safe_workspace() which internally calls
    os.chdir(). os.chdir() is PROCESS-WIDE — not thread-safe, not
    coroutine-safe. If two tasks ran in the same process concurrently,
    they would overwrite each other's working directory and corrupt
    relative path resolution throughout the pipeline.

    Safeguards in place (ALL must remain):
        1. celery_app.conf: worker_prefetch_multiplier = 1
        2. celery_app.conf: worker_max_tasks_per_child = 1
        3. docker-compose: celery-worker command uses --concurrency=1
        4. Redis build lock: only one run_build call dispatches a task
           at a time (enforced in mcp_tools.py and server.py)

    DO NOT increase --concurrency without first replacing os.chdir()
    in adapter.py with a thread/process-local CWD mechanism.
"""

import os
import sys

# ------------------------------------------------------------------
# PATH HACK — makes black_box_core importable
# Mirrors the same sys.path manipulation in adapter.py.
# Both files live in black_box_service/ so the relative path is identical.
# ------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
core_dir = os.path.abspath(os.path.join(current_dir, "..", "black_box_core"))
if core_dir not in sys.path:
    sys.path.insert(0, core_dir)

from backend.celery_app import celery_app
from backend.black_box_service.adapter import run_blackbox_build
from backend.black_box_service.redis_utils import release_build_lock

WORKSPACE_DIR = os.path.abspath("./backend/storage/shared_workspace")


@celery_app.task(
    bind=True,
    name="blackbox.run_pipeline",

    # Never auto-retry — the pipeline is expensive, stateful, and
    # writes to the filesystem. A retry would likely fail for the same
    # reason (missing data, OOM, etc.) and waste significant time.
    max_retries=0,

    # Emit STARTED state immediately when the worker picks up the task.
    # Without this, the state stays PENDING until the first
    # self.update_state() call, making "queued vs running" indistinguishable.
    track_started=True,
)
def run_blackbox_pipeline(
    self,
    dataset_name: str,
    model_name: str,
    similarity: str,
    explainer: str,
) -> dict:
    """
    Full black-box build pipeline as a Celery task.

    Celery state progression during this task's lifetime:
        PENDING   → queued in Redis, worker hasn't picked it up
        STARTED   → worker picked it up (emitted automatically)
        PROGRESS  → emitted via self.update_state() below
        SUCCESS   → task returned normally; .result = metrics + images dict
        FAILURE   → task raised an exception; .result = exception string

    The build lock acquired in mcp_tools.run_build() / server.trigger_build()
    is ALWAYS released in the finally block, whether the task succeeds,
    fails, or is killed by the time limit.

    Args:
        dataset_name: One of CELEBA, VGGFACE2, DIGIFACE
        model_name:   One of RESNET, FACENET
        similarity:   One of COSINE, EUCLIDEAN
        explainer:    One of LIME, SHAP, RISE

    Returns:
        dict with keys: dataset_name, model_name, similarity, explainer,
                        metrics (dict), images (list of dicts)

    Raises:
        Any exception from the pipeline — Celery stores it in the result
        backend and marks the task FAILURE.
    """
    try:
        # ----------------------------------------------------------
        # Emit initial progress — visible in Flower and via
        # get_job_status before the heavy pipeline steps start.
        # ----------------------------------------------------------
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
            f"[Task:{self.request.id}] Starting pipeline — "
            f"dataset={dataset_name} model={model_name} "
            f"similarity={similarity} explainer={explainer}"
        )

        # ----------------------------------------------------------
        # Run the pipeline.
        #
        # run_blackbox_build() is a synchronous blocking call that can
        # take 10–30 minutes. It handles:
        #   Step 1 — Embedding extraction (ResNet or FaceNet)
        #   Step 2 — FAISS index build
        #   Step 3 — Metadata generation
        #   Step 4 — Retrieval evaluation (10k random queries)
        #   Step 5 — LIME / SHAP / RISE explanation generation
        #
        # Raises on any failure — caught by Celery's task machinery.
        # ----------------------------------------------------------
        result = run_blackbox_build(
            workspace_dir=WORKSPACE_DIR,
            dataset_name=dataset_name,
            model_name=model_name,
            similarity=similarity,
            explainer=explainer,
        )

        print(
            f"[Task:{self.request.id}] Pipeline completed — "
            f"images={len(result.get('images', []))}"
        )

        # Return value is stored in Redis by Celery.
        # AsyncResult(task_id).result == this dict when state == SUCCESS.
        return result

    except Exception:
        # Re-raise so Celery marks this task FAILURE and stores the
        # full exception (type + message + traceback) in Redis.
        # redis_utils.get_task_status_dict() surfaces this as:
        #   {"status": "failed", "error": str(exc)}
        raise

    finally:
        # ----------------------------------------------------------
        # ALWAYS release the build lock.
        #
        # This runs regardless of success, failure, or soft time limit.
        # It does NOT run if the hard time limit kills the worker process
        # (SIGKILL), but the TTL on the Redis lock handles that case
        # by auto-expiring after BUILD_LOCK_TTL seconds.
        # ----------------------------------------------------------
        release_build_lock()
        print(f"[Task:{self.request.id}] Build lock released.")