"""
backend/api/clear_routes.py

Multi-user aware clear endpoint.

Changes from original:
    - Requires JWT authentication.
    - Accepts optional session_id to clear only a specific session's
      ephemeral document store (if using non-persistent storage).
    - Without session_id, clears only the shared persistent store
      (uploads and index directories).
    - Never clears another user's session data.

Endpoints:
    POST /clear — clear documents and index
"""

from fastapi import APIRouter, Request, Depends
from pydantic import BaseModel, Field
from typing import Optional
import shutil
import os

from backend.api.auth_middleware import get_current_user

router = APIRouter()


class ClearRequest(BaseModel):
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "If provided, clears only this session's ephemeral document "
            "store. If None, clears the shared persistent store."
        ),
    )


def clear_directory_contents(dir_path: str):
    """Deletes all files and subfolders inside a directory without deleting the directory itself."""
    if not os.path.exists(dir_path):
        return

    for filename in os.listdir(dir_path):
        file_path = os.path.join(dir_path, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print(f"Failed to delete {file_path}. Reason: {e}")


@router.post("/clear")
def clear_all(
    request: Request,
    data: ClearRequest = ClearRequest(),
    user: dict = Depends(get_current_user),
):
    """
    Clear documents and indexes.

    If session_id is provided:
        - Clears only that session's ephemeral document store.
        - Does NOT touch the shared persistent store or disk.

    If session_id is NOT provided:
        - Clears the shared persistent store (uploads/ and index/).
        - Resets the global in-memory DocumentStore.
    """
    if data.session_id:
        # Clear session-scoped ephemeral store only
        session_doc_manager = getattr(
            request.app.state, "session_doc_manager", None
        )
        if session_doc_manager:
            destroyed = session_doc_manager.destroy(data.session_id)
            if destroyed:
                return {
                    "message": f"Session {data.session_id} document store cleared.",
                    "scope": "session",
                }
            else:
                return {
                    "message": f"No ephemeral store found for session {data.session_id}.",
                    "scope": "session",
                }
        return {
            "message": "Session document manager not available.",
            "scope": "session",
        }

    # Clear the shared persistent store
    clear_directory_contents("backend/storage/uploads")
    clear_directory_contents("backend/storage/index")

    if hasattr(request.app.state, "document_store"):
        request.app.state.document_store.reset()

    return {"message": "All shared documents and index cleared.", "scope": "global"}
