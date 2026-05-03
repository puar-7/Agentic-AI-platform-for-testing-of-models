import os
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Depends
from pydantic import BaseModel

from backend.graph.state import GraphState
from backend.schemas.execution_result import ExecutionResult
from backend.persistence.snapshot_builder import build_execution_snapshot
from backend.persistence.snapshot_validator import validate_snapshot
from backend.api.auth_middleware import get_current_user

router = APIRouter()


class WorkflowRequest(BaseModel):
    config_text: str


def make_json_safe(obj: Any) -> Any:
    """
    Recursively convert ExecutionResult (and nested structures)
    into JSON-serializable Python primitives.
    """
    if isinstance(obj, ExecutionResult):
        return obj.dict()
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    return obj


@router.post("/")
async def run_workflow(
    request: WorkflowRequest,
    http_request: Request,
    user: dict = Depends(get_current_user),
):
    """
    Async workflow endpoint.

    unified_graph.run() is now async and uses LangGraph's ainvoke()
    internally, so BlackBoxNode's asyncio.sleep polling works correctly.
    No run_in_executor needed — the entire call chain is properly async.
    """

    if not request.config_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Workflow configuration cannot be empty.",
        )

    unified_graph = http_request.app.state.unified_graph

    state = GraphState(
        mode="workflow",
        user_message=request.config_text,
    )

    # Direct await — no thread executor needed
    result = await unified_graph.run(state)

    # graph.run() returns a GraphState object — convert to dict
    if isinstance(result, GraphState):
        result = result.dict()

    # ----------------------------------------------------------
    # MongoDB persistence — identical to original
    # ----------------------------------------------------------
    try:
        if result.get("error") is None:
            serializable_result = make_json_safe(result)
            run_id = str(uuid.uuid4())
            workflow_input_data = result.get("workflow_input")
            parsed_input = None
            if isinstance(workflow_input_data, dict):
                parsed_input = workflow_input_data
            elif hasattr(workflow_input_data, "dict"):
                parsed_input = workflow_input_data.dict()
            snapshot = build_execution_snapshot(
                raw_input_text=request.config_text,
                parsed_input=parsed_input,
                final_state=serializable_result,
                execution_timestamp=datetime.now(timezone.utc).isoformat(),
                user_id=user["user_id"],
            )
            snapshot["run_id"] = run_id
            validate_snapshot(snapshot)

            mongodb = http_request.app.state.mongodb
            if mongodb is not None and mongodb.db is not None:
                mongodb.db.workflow_executions.insert_one(snapshot)

    except Exception as e:
        print(f"[Persistence] Snapshot insert failed (non-fatal): {e}")

    # ----------------------------------------------------------
    # Error response — identical to original
    # ----------------------------------------------------------
    if result.get("error"):
        raise HTTPException(
            status_code=400,
            detail=result["error"],
        )

    # ----------------------------------------------------------
    # Attach report download metadata if a .docx was generated.
    #
    # report_path is an absolute filesystem path such as:
    #   /app/backend/storage/reports/550e8400-...-446655440000.docx
    #
    # The report_id is the filename stem (the UUID), which the
    # GET /report/{report_id} endpoint uses to locate the file.
    #
    # If report_path is None (generation failed or was not attempted),
    # these keys are simply not added — the frontend checks for
    # report_available before showing the download button.
    # ----------------------------------------------------------
    report_path = result.get("report_path")
    if report_path:
        report_id = os.path.splitext(os.path.basename(report_path))[0]
        result["report_available"] = True
        result["report_id"]        = report_id

    return result