"""
backend/api/analysis_routes.py

FastAPI routes for the Analysis Module framework.
Provides endpoints for discovering modules, triggering runs,
polling status, retrieving history, and downloading reports.
"""

import os
from typing import List, Any
from fastapi import APIRouter, HTTPException, Request, Depends
from fastapi.responses import FileResponse
from pydantic import ValidationError

from backend.api.auth_middleware import get_current_user
from backend.schemas.analysis import (
    AnalysisModuleDefinition,
    AnalysisRunRequest,
    AnalysisRunStatus,
    AnalysisReportMeta
)
from backend.analysis.registry import AnalysisModuleRegistry
from backend.black_box_service.analysis_tasks import run_analysis_module
from backend.services.analysis_report_builder import REPORTS_DIR

router = APIRouter()

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _get_analysis_store(request: Request):
    store = getattr(request.app.state, "analysis_store", None)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Analysis store unavailable. Check MongoDB connection."
        )
    return store

def _get_run_store(request: Request):
    store = getattr(request.app.state, "analysis_run_store", None)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Analysis run store unavailable. Check MongoDB connection."
        )
    return store


# ------------------------------------------------------------------
# Discovery
# ------------------------------------------------------------------

@router.get("/modules", response_model=List[AnalysisModuleDefinition])
def list_modules(request: Request):
    """
    List all registered and enabled analysis modules.
    Used by the frontend to build the UI for module configuration.
    """
    store = _get_analysis_store(request)
    return store.get_all(enabled_only=True)


# ------------------------------------------------------------------
# Execution
# ------------------------------------------------------------------

@router.post("/run", response_model=AnalysisRunStatus)
def trigger_analysis(
    data: AnalysisRunRequest,
    request: Request,
    user: dict = Depends(get_current_user),
):
    """
    Trigger a new analysis module run.
    Validates config against the module's declared schema, then
    dispatches a Celery task.
    """
    run_store = _get_run_store(request)
    
    # 1. Verify module is registered
    module = AnalysisModuleRegistry.get_module(data.module_name)
    if not module:
        raise HTTPException(
            status_code=404,
            detail=f"Analysis module '{data.module_name}' is not registered."
        )
        
    # 2. Validate module-specific config
    is_valid, err_msg = module.validate_config(data.config)
    if not is_valid:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid configuration for {data.module_name}: {err_msg}"
        )
        
    # 3. Dispatch Celery task
    user_id = user["user_id"]
    try:
        task = run_analysis_module.delay(
            module_name=data.module_name,
            config=data.config,
            user_id=user_id,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to dispatch Celery task: {str(e)}"
        )
        
    # 4. Save run record to DB
    run_store.save_run(
        job_id=task.id,
        user_id=user_id,
        module_name=data.module_name,
        config=data.config,
    )
    
    return AnalysisRunStatus(
        job_id=task.id,
        status="PENDING",
        module_name=data.module_name,
    )


# ------------------------------------------------------------------
# Polling
# ------------------------------------------------------------------

@router.get("/status/{job_id}", response_model=AnalysisRunStatus)
def get_analysis_status(
    job_id: str,
    request: Request,
    user: dict = Depends(get_current_user),
):
    """
    Poll the status of a running analysis job.
    Reads from Celery's AsyncResult, updates the MongoDB record if finished.
    """
    run_store = _get_run_store(request)
    user_id = user["user_id"]
    
    # Verify ownership
    record = run_store.get_run(job_id)
    if not record:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record["user_id"] != user_id:
        raise HTTPException(status_code=403, detail="Not authorized to view this job.")
        
    # If already finished in DB, return that (saves querying Redis)
    db_status = record.get("status", "PENDING")
    if db_status in ("SUCCESS", "FAILURE"):
        return AnalysisRunStatus(
            job_id=job_id,
            status=db_status,
            module_name=record["module_name"],
            result=record.get("result"),
            error=record.get("error")
        )

    # Query Celery
    from backend.celery_app import celery_app
    from celery.result import AsyncResult
    task_result = AsyncResult(job_id, app=celery_app)
    
    status = task_result.state
    progress = None
    result = None
    error = None
    report_path = None
    
    if status == "PROGRESS":
        progress = task_result.info if isinstance(task_result.info, dict) else None
    elif status == "SUCCESS":
        res_dict = task_result.result or {}
        result = res_dict.get("results")
        report_path = res_dict.get("report_path")
        run_store.update_status(job_id, status, result, report_path)
    elif status == "FAILURE":
        error = str(task_result.info)
        run_store.update_status(job_id, status, error=error)
        
    return AnalysisRunStatus(
        job_id=job_id,
        status=status,
        module_name=record["module_name"],
        progress=progress,
        result=result,
        error=error,
    )


# ------------------------------------------------------------------
# History & Reports
# ------------------------------------------------------------------

@router.get("/history", response_model=List[Any])
def get_run_history(
    request: Request,
    user: dict = Depends(get_current_user),
):
    """Get the user's past analysis runs."""
    run_store = _get_run_store(request)
    return run_store.get_runs_for_user(user["user_id"])


@router.get("/report/{job_id}")
def download_analysis_report(
    job_id: str,
    request: Request,
    user: dict = Depends(get_current_user),
) -> FileResponse:
    """Download the .docx report for a completed run."""
    run_store = _get_run_store(request)
    
    if any(c in job_id for c in ("/", "\\", "..", ":")):
        raise HTTPException(status_code=400, detail="Invalid job ID.")
        
    record = run_store.get_run(job_id)
    if not record:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record["user_id"] != user["user_id"]:
        raise HTTPException(status_code=403, detail="Not authorized.")
        
    report_path = record.get("report_path")
    if not report_path or not os.path.isfile(report_path):
        raise HTTPException(
            status_code=404, 
            detail="Report not found. It may not have been generated yet."
        )
        
    return FileResponse(
        path=report_path,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=f"analysis_report_{job_id}.docx",
    )
