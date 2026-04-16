import os
import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# Import adapter — inference only now (build is Celery's job)
from .adapter import (
    run_blackbox_inference,
    safe_workspace,
)

# ----------------------------------------------------------
# Celery + Redis imports for REST endpoints
# ----------------------------------------------------------
from celery.result import AsyncResult
from backend.celery_app import celery_app
from backend.black_box_service.redis_utils import (
    acquire_build_lock,
    update_build_lock,
    release_build_lock,
    get_active_task_id,
    register_task,
    get_task_status_dict,
)

# ----------------------------------------------------------
# Import the MCP server instance from mcp_tools
# ----------------------------------------------------------
from .mcp_tools import mcp as black_box_mcp

from inference import Inference

app = FastAPI(title="Black-Box Integration Service")

# Shared workspace — all build outputs live here
WORKSPACE_DIR = os.path.abspath("./backend/storage/shared_workspace")

# ----------------------------------------------------------
# Mount MCP server at /mcp
# Exposes SSE endpoint at  GET  /mcp/sse
# Message endpoint at      POST /mcp/messages/
# ----------------------------------------------------------
mcp_app = black_box_mcp.http_app(transport='sse')
app.mount("/mcp", mcp_app)


# ---------------------------------------------------------
# SINGLETON STATE (Heavy model held in RAM after startup)
# ---------------------------------------------------------
class AppState:
    inference_engine: Inference = None
    is_loaded: bool = False

state = AppState()


# ---------------------------------------------------------
# SCHEMAS
# ---------------------------------------------------------
class BuildRequest(BaseModel):
    dataset_name: str = "CELEBA"
    model_name: str = "RESNET"
    similarity: str = "COSINE"
    explainer: str = "LIME"


class InferRequest(BaseModel):
    query_image_path: str


# ---------------------------------------------------------
# STARTUP
# ---------------------------------------------------------
@app.on_event("startup")
def startup_event():
    # Create workspace directories
    os.makedirs(WORKSPACE_DIR, exist_ok=True)
    print(f"[Server 8001] Workspace ready: {WORKSPACE_DIR}")
    print("[Server 8001] Job tracking: Celery + Redis (no local job files)")

    # Load inference model into RAM
    print("[Server 8001] Loading models into RAM...")
    with safe_workspace(WORKSPACE_DIR):
        try:
            state.inference_engine = Inference(
                dataset_name="CELEBA",
                model_name="RESNET",
                similarity="COSINE",
                top_k=5,
            )
            state.inference_engine.load_system()
            state.is_loaded = True
            print("[Server 8001] Models loaded successfully.")
        except Exception as e:
            print(
                f"[Server 8001] Could not load models on startup "
                f"(run /build first): {e}"
            )

    print("[Server 8001] MCP server mounted at /mcp  (SSE: GET /mcp/sse)")


# ---------------------------------------------------------
# ENDPOINT: BUILD  POST /build
#
# Kept for direct testing without an MCP client.
# Now dispatches a Celery task instead of a background thread.
# ---------------------------------------------------------
@app.post("/build")
async def trigger_build(req: BuildRequest):
    """
    Dispatch a black-box build pipeline as a Celery task.

    Returns immediately with job_id.
    Poll GET /status/{job_id} to track progress.
    Only one build may run at a time — returns 409 if one is active.
    """
    # Lazy import to avoid circular imports at module load
    from backend.black_box_service.tasks import run_blackbox_pipeline

    # Fast-path check
    active = get_active_task_id()
    if active:
        raise HTTPException(
            status_code=409,
            detail={
                "status":        "rejected",
                "message":       "A build is already in progress.",
                "active_job_id": active,
            },
        )

    # Acquire Redis lock (atomic SETNX)
    if not acquire_build_lock(placeholder="acquiring"):
        active = get_active_task_id()
        raise HTTPException(
            status_code=409,
            detail={
                "status":        "rejected",
                "message":       "A build started concurrently.",
                "active_job_id": active or "unknown",
            },
        )

    # Dispatch Celery task
    try:
        task = run_blackbox_pipeline.delay(
            dataset_name=req.dataset_name,
            model_name=req.model_name,
            similarity=req.similarity,
            explainer=req.explainer,
        )
        task_id = task.id

    except Exception as e:
        release_build_lock()
        raise HTTPException(
            status_code=500,
            detail=f"Failed to dispatch Celery task: {type(e).__name__}: {e}",
        )

    # Update lock to real task_id and register
    update_build_lock(task_id)
    register_task(task_id)

    print(f"[Server 8001] Build dispatched via REST — task_id={task_id}")

    return {
        "status":  "processing",
        "job_id":  task_id,
        "message": (
            f"Build started in background. "
            f"Poll GET /status/{task_id} to track progress."
        ),
    }


# ---------------------------------------------------------
# ENDPOINT: STATUS  GET /status/{job_id}
#
# Now reads from Celery/Redis via AsyncResult.
# No file I/O — always fast.
# ---------------------------------------------------------
@app.get("/status/{job_id}")
async def get_build_status(job_id: str):
    """
    Returns the current status of a build job from Celery's Redis backend.

    Possible status values:
        processing — queued or running
        completed  — finished; metrics and images included
        failed     — pipeline raised an exception; error included
        not_found  — job_id unknown or expired (results expire after 24h)
    """
    async_result = AsyncResult(job_id, app=celery_app)
    return get_task_status_dict(async_result, job_id)


# ---------------------------------------------------------
# ENDPOINT: INFER  POST /infer
# Unchanged from original.
# ---------------------------------------------------------
@app.post("/infer")
async def trigger_inference(req: InferRequest):
    if not state.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "Models are not loaded. "
                "Run POST /build first, then restart the server."
            ),
        )

    if not os.path.exists(req.query_image_path):
        raise HTTPException(
            status_code=400,
            detail=f"Image not found at path: {req.query_image_path}",
        )

    with safe_workspace(WORKSPACE_DIR):
        results = state.inference_engine.predict(req.query_image_path)

    return {
        "status":  "success",
        "matches": results,
    }


# ---------------------------------------------------------
# Run independently:
# uvicorn backend.black_box_service.server:app --port 8001 --reload
# ---------------------------------------------------------