"""
backend/api/workflow_history_routes.py

Endpoints for querying past workflow execution history.

All endpoints require authentication (JWT via get_current_user).
Users can only access their own workflow executions.

Endpoints:
    GET /workflow/history          — list user's past workflow runs
    GET /workflow/history/{run_id} — get details of a specific run
"""

from typing import List, Optional, Dict, Any

from fastapi import APIRouter, HTTPException, Request, Depends
from pydantic import BaseModel

from backend.api.auth_middleware import get_current_user

router = APIRouter()


# ------------------------------------------------------------------
# Response schemas
# ------------------------------------------------------------------

class WorkflowRunSummary(BaseModel):
    """Lightweight summary for the history list."""
    run_id: str
    status: str
    execution_timestamp: str
    dataset_name: Optional[str] = None
    model_name: Optional[str] = None
    execution_mode: Optional[str] = None


class WorkflowRunDetail(BaseModel):
    """Full execution snapshot."""
    run_id: str
    snapshot: Dict[str, Any]


# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------

def _get_db(request: Request):
    """Get the MongoDB database from app.state."""
    db = getattr(request.app.state, "mongo_db", None)
    if db is None:
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not connected — check server logs.",
        )
    return db


# ------------------------------------------------------------------
# LIST WORKFLOW HISTORY
# ------------------------------------------------------------------

@router.get("/history", response_model=List[WorkflowRunSummary])
def list_workflow_history(
    request: Request,
    user: dict = Depends(get_current_user),
    limit: int = 50,
):
    """
    List past workflow executions for the authenticated user.
    Ordered by most recent first.
    """
    db = _get_db(request)
    col = db["workflow_executions"]

    cursor = (
        col.find(
            {"user_id": user["user_id"]},
            {
                "_id": 0,
                "run_id": 1,
                "user_id": 1,
                "metadata.execution_timestamp": 1,
                "status.state": 1,
                "input.parsed": 1,
            },
        )
        .sort("metadata.execution_timestamp", -1)
        .limit(limit)
    )

    results = []
    for doc in cursor:
        parsed = doc.get("input", {}).get("parsed") or {}
        metadata = doc.get("metadata", {})
        status = doc.get("status", {})

        results.append(WorkflowRunSummary(
            run_id=doc.get("run_id", "unknown"),
            status=status.get("state", "unknown"),
            execution_timestamp=metadata.get("execution_timestamp", "unknown"),
            dataset_name=parsed.get("dataset_name"),
            model_name=parsed.get("model_name"),
            execution_mode=parsed.get("execution_mode"),
        ))

    return results


# ------------------------------------------------------------------
# GET WORKFLOW RUN DETAIL
# ------------------------------------------------------------------

@router.get("/history/{run_id}", response_model=WorkflowRunDetail)
def get_workflow_run(
    run_id: str,
    request: Request,
    user: dict = Depends(get_current_user),
):
    """
    Get full execution snapshot for a specific workflow run.
    Returns 404 if the run doesn't exist or isn't owned by the user.
    """
    db = _get_db(request)
    col = db["workflow_executions"]

    doc = col.find_one(
        {"run_id": run_id, "user_id": user["user_id"]},
        {"_id": 0},
    )

    if doc is None:
        raise HTTPException(
            status_code=404,
            detail=f"Workflow run '{run_id}' not found.",
        )

    return WorkflowRunDetail(
        run_id=doc.get("run_id", run_id),
        snapshot=doc,
    )
