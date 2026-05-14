"""
backend/black_box_service/server.py

Phase 1 multi-user changes:
    - AppState singleton inference engine removed entirely.
      There is no longer a server-wide "loaded" model. Each /infer call
      uses the workspace of the specific completed build job.
    - POST /infer now requires job_id and optional dataset/model/similarity
      parameters so the right per-job FAISS index is loaded.
    - POST /build and GET /status lock logic removed — dispatch is direct.
    - WORKSPACE_DIR constant replaced by JOBS_BASE_DIR.
    - Startup event simplified: just ensures the jobs directory exists.
"""

import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# safe_workspace is not used directly in this file — inference calls
# run_blackbox_inference() which calls safe_workspace() internally.
from backend.black_box_service.adapter import run_blackbox_inference

from celery.result import AsyncResult
from backend.celery_app import celery_app
from backend.black_box_service.redis_utils import (
    register_task,
    get_task_status_dict,
)

from backend.black_box_service.mcp_tools import mcp as black_box_mcp

from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(title="Black-Box Integration Service")

# Base directory for all per-job isolated workspaces.
# Computed at import time while CWD is /app.
JOBS_BASE_DIR = os.path.abspath("./backend/storage/shared_workspace/jobs")

# ----------------------------------------------------------
# Mount MCP server at /mcp
# Exposes SSE endpoint at  GET  /mcp/sse
# Message endpoint at      POST /mcp/messages/
# ----------------------------------------------------------
mcp_app = black_box_mcp.http_app(transport="sse")
app.mount("/mcp", mcp_app)

# ------------------------------------------------------------------
# Prometheus metrics
# ------------------------------------------------------------------
Instrumentator().instrument(app).expose(app)
# ---------------------------------------------------------
# SCHEMAS
# ---------------------------------------------------------

class BuildRequest(BaseModel):
    dataset_name: str = "CELEBA"    # CELEBA, VGGFACE2, DIGIFACE, LFW
    model_name:   str = "RESNET"    # RESNET, FACENET, VGGFACE
    similarity:   str = "COSINE"    # COSINE, EUCLIDEAN
    explainer:    str = "LIME"      # LIME, SHAP, RISE


class InferRequest(BaseModel):
    query_image_path: str
    job_id:           str          # which completed build's index to search
    dataset_name:     str = "CELEBA"
    model_name:       str = "RESNET"
    similarity:       str = "COSINE"


# ---------------------------------------------------------
# STARTUP
# ---------------------------------------------------------

@app.on_event("startup")
def startup_event():
    """
    Ensure the jobs root directory exists.
    No model is pre-loaded — each /infer call loads its own workspace.
    """
    os.makedirs(JOBS_BASE_DIR, exist_ok=True)
    print(f"[Server 8001] Jobs base directory: {JOBS_BASE_DIR}")
    print("[Server 8001] Job tracking: Celery + Redis (per-job workspaces)")
    print("[Server 8001] No singleton inference model — job_id required for /infer")
    print("[Server 8001] MCP server mounted at /mcp  (SSE: GET /mcp/sse)")


# ---------------------------------------------------------
# ENDPOINT: BUILD  POST /build
#
# Direct dispatch to Celery — no rejection, no lock.
# Jobs queue automatically.
# ---------------------------------------------------------

@app.post("/build")
async def trigger_build(req: BuildRequest):
    """
    Dispatch a black-box build pipeline as a Celery task.

    Returns immediately with job_id.
    Poll GET /status/{job_id} to track progress.

    Multiple concurrent submissions are accepted — each gets its own
    job_id and isolated workspace. Jobs execute sequentially (one
    worker, --concurrency=1).
    """
    from backend.black_box_service.tasks import run_blackbox_pipeline

    try:
        task    = run_blackbox_pipeline.delay(
            dataset_name=req.dataset_name,
            model_name=req.model_name,
            similarity=req.similarity,
            explainer=req.explainer,
        )
        task_id = task.id

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to dispatch Celery task: {type(e).__name__}: {e}",
        )

    register_task(task_id)

    print(f"[Server 8001] Build dispatched via REST — task_id={task_id}")

    return {
        "status":  "processing",
        "job_id":  task_id,
        "message": (
            f"Build queued successfully. "
            f"Poll GET /status/{task_id} to track progress. "
            f"Jobs execute sequentially if multiple are submitted."
        ),
    }


# ---------------------------------------------------------
# ENDPOINT: STATUS  GET /status/{job_id}
#
# Reads from Celery/Redis via AsyncResult. No file I/O.
# ---------------------------------------------------------

@app.get("/status/{job_id}")
async def get_build_status(job_id: str):
    """
    Returns the current status of a build job.

    Possible status values: processing | completed | failed | not_found
    """
    async_result = AsyncResult(job_id, app=celery_app)
    return get_task_status_dict(async_result, job_id)


# ---------------------------------------------------------
# ENDPOINT: INFER  POST /infer
#
# Phase 1: requires job_id to locate the right workspace.
# No singleton model — each call loads from the job workspace.
# ---------------------------------------------------------

@app.post("/infer")
async def trigger_inference(req: InferRequest):
    """
    Run face retrieval inference using the FAISS index from a specific
    completed build job.

    job_id: returned by POST /build after the job reaches 'completed' status.
    query_image_path: absolute path to the query image on the server.

    Note: Loading the model and index from disk takes a few seconds per
    call. This is acceptable for a research system — a production system
    would pre-load the model into a singleton after the build completes.
    """
    workspace = os.path.join(JOBS_BASE_DIR, req.job_id)

    if not os.path.isdir(workspace):
        raise HTTPException(
            status_code=404,
            detail=(
                f"No workspace found for job_id='{req.job_id}'. "
                "Submit a build via POST /build and wait for status=completed."
            ),
        )

    if not os.path.exists(req.query_image_path):
        raise HTTPException(
            status_code=400,
            detail=f"Query image not found at path: {req.query_image_path}",
        )

    try:
        results = run_blackbox_inference(
            workspace_dir=workspace,
            query_image_path=req.query_image_path,
            dataset_name=req.dataset_name,
            model_name=req.model_name,
            similarity=req.similarity,
        )
        return results

    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Index or model not found in job workspace — "
                f"ensure the build completed successfully: {e}"
            ),
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"{type(e).__name__}: {e}",
        )