# backend/black_box_service/mcp_tools.py
#
# Exposes the black-box pipeline as three MCP tools.
#
# Phase 1 multi-user changes:
#   - Build lock (Redis SETNX) completely removed.
#   - run_build dispatches directly to Celery. Multiple calls are accepted;
#     jobs queue in Redis and execute one at a time (--concurrency=1).
#   - "rejected" status is gone — every submission gets a job_id immediately.
#   - run_inference now requires job_id to locate the correct per-job workspace.
#   - WORKSPACE_DIR replaced by JOBS_BASE_DIR.

import os

from celery.result import AsyncResult
from fastmcp import FastMCP

from backend.celery_app import celery_app
from backend.black_box_service.adapter import run_blackbox_inference
from backend.black_box_service.redis_utils import (
    register_task,
    get_task_status_dict,
)

# Base directory that contains one sub-directory per job.
# Computed at import time while CWD is still /app.
JOBS_BASE_DIR = os.path.abspath("./backend/storage/shared_workspace/jobs")

# ----------------------------------------------------------
# MCP server instance
# ----------------------------------------------------------
mcp = FastMCP(
    name="black-box-pipeline",
    instructions=(
        "Provides tools to run the XAI black-box face recognition pipeline. "
        "Use run_build to start a pipeline job and receive a job_id immediately. "
        "Supported datasets: CELEBA, VGGFACE2, DIGIFACE, LFW. "
        "Supported models: RESNET, FACENET, VGGFACE. "
        "Supported explainers: LIME, SHAP, RISE. "
        "Multiple jobs can be submitted concurrently — they queue and execute "
        "sequentially. Poll get_job_status with the job_id to track progress. "
        "Use run_inference with a completed job_id for single-image retrieval."
    ),
)


# ----------------------------------------------------------
# Tool 1 — run_build
# ----------------------------------------------------------

@mcp.tool()
def run_build(
    dataset_name: str,
    model_name:   str,
    similarity:   str,
    explainer:    str,
) -> dict:
    """
    Start the full black-box build pipeline as a background Celery job.

    Multiple calls are accepted without rejection. Jobs queue in the
    Celery/Redis queue and execute one at a time in submission order.

    Steps fired in the background:
        embedding extraction → FAISS indexing → evaluation
        → explainability (LIME/SHAP/RISE) → XAI metrics (faithfulness + localisation)

    Supported values:
        dataset_name: CELEBA, VGGFACE2, DIGIFACE, LFW
        model_name:   RESNET, FACENET, VGGFACE
        similarity:   COSINE, EUCLIDEAN
        explainer:    LIME, SHAP, RISE

    Returns a job_id immediately. Pipeline may take 10–30 minutes.
    Poll get_job_status with this job_id to track progress.
    """
    # Lazy import avoids circular import at module load time.
    from backend.black_box_service.tasks import run_blackbox_pipeline

    try:
        task    = run_blackbox_pipeline.delay(
            dataset_name=dataset_name,
            model_name=model_name,
            similarity=similarity,
            explainer=explainer,
        )
        task_id = task.id

    except Exception as e:
        # Dispatch failed (e.g. Redis unreachable) — report immediately
        # rather than leaving the caller with no feedback.
        print(f"[MCP:run_build] Dispatch failed: {e}")
        return {
            "status":  "failed",
            "message": f"Failed to dispatch build task: {type(e).__name__}: {e}",
        }

    # Register task_id so get_task_status_dict can distinguish PENDING
    # (genuinely queued) from PENDING (unknown ID).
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
            f"Build queued. Poll get_job_status with job_id='{task_id}'. "
            f"If another job is running, this one will start automatically "
            f"when the worker is free."
        ),
    }


# ----------------------------------------------------------
# Tool 2 — get_job_status
# ----------------------------------------------------------

@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """
    Return the current status of a build job.

    Reads from Celery's Redis result backend — no file I/O.

    Possible status values:
        processing  — pipeline is queued or actively running
        completed   — pipeline finished; metrics and image URLs included
        failed      — pipeline crashed; error message included
        not_found   — job_id never registered or result expired (24h TTL)
    """
    async_result = AsyncResult(job_id, app=celery_app)
    return get_task_status_dict(async_result, job_id)


# ----------------------------------------------------------
# Tool 3 — run_inference
# ----------------------------------------------------------

@mcp.tool()
def run_inference(
    query_image_path: str,
    job_id: str,
    dataset_name: str = "CELEBA",
    model_name: str = "RESNET",
    similarity: str = "COSINE",
) -> dict:
    """
    Run face retrieval inference for a single query image against the
    FAISS index built by the specified job.

    job_id:            the job_id returned by a completed run_build call.
    query_image_path:  absolute path to the query image on the server.
    dataset_name:      must match what was used in run_build (e.g. CELEBA).
    model_name:        must match what was used in run_build (e.g. RESNET).
    similarity:        must match what was used in run_build (COSINE or EUCLIDEAN).

    P2-B FIX: dataset_name / model_name / similarity are now explicit
    parameters so the adapter can locate the correct embedding and index
    files (e.g. resnet_celeba_cosine.index) regardless of what config
    was used to build the job. Previously these defaulted to
    CELEBA/RESNET/COSINE, causing FileNotFoundError for any other config.

    Requires the build to have completed successfully (status = completed).
    Returns top-k matches with similarity scores and matched image paths.
    """
    if not os.path.exists(query_image_path):
        return {
            "status": "failed",
            "error":  f"Image not found at path: {query_image_path}",
        }

    workspace = os.path.join(JOBS_BASE_DIR, job_id)

    if not os.path.isdir(workspace):
        return {
            "status": "failed",
            "error": (
                f"No workspace found for job_id='{job_id}'. "
                "Submit a build via run_build and wait for it to complete."
            ),
        }

    try:
        result = run_blackbox_inference(
            workspace_dir=workspace,
            query_image_path=query_image_path,
            dataset_name=dataset_name,
            model_name=model_name,
            similarity=similarity,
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