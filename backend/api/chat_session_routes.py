"""
backend/api/chat_session_routes.py

RESTful endpoints for managing chat sessions and retrieving message history.

All endpoints require authentication (JWT via get_current_user).
Users can only access their own sessions.

Endpoints:
    GET    /chat/sessions                    — list user's chat sessions
    GET    /chat/sessions/{session_id}       — get session details + messages
    DELETE /chat/sessions/{session_id}       — delete session and its messages
    PUT    /chat/sessions/{session_id}       — update session (e.g. model, title)
"""

from typing import List, Optional, Dict, Any

from fastapi import APIRouter, HTTPException, Request, Depends
from pydantic import BaseModel, Field

from backend.api.auth_middleware import get_current_user

router = APIRouter()


# ------------------------------------------------------------------
# Response schemas
# ------------------------------------------------------------------

class SessionSummary(BaseModel):
    session_id: str
    title: str
    model: Optional[str] = None
    persistent_storage: bool = False
    created_at: str
    updated_at: str


class MessageItem(BaseModel):
    message_id: str
    role: str
    content: str
    sources: List[Dict[str, Any]] = []
    created_at: str


class SessionDetail(BaseModel):
    session_id: str
    title: str
    model: Optional[str] = None
    persistent_storage: bool = False
    created_at: str
    updated_at: str
    messages: List[MessageItem] = []


class SessionUpdate(BaseModel):
    title: Optional[str] = None
    model: Optional[str] = None


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _get_chat_store(request: Request):
    store = getattr(request.app.state, "chat_store", None)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Chat store is not available. "
                "MongoDB may not be connected — check server logs."
            ),
        )
    return store


# ------------------------------------------------------------------
# LIST SESSIONS
# ------------------------------------------------------------------

@router.get("/sessions", response_model=List[SessionSummary])
def list_sessions(
    request: Request,
    user: dict = Depends(get_current_user),
    limit: int = 50,
):
    """
    List all chat sessions for the authenticated user.
    Ordered by most recently updated first.
    """
    store = _get_chat_store(request)
    sessions = store.list_sessions(user["user_id"], limit=limit)
    return [SessionSummary(**s) for s in sessions]


# ------------------------------------------------------------------
# GET SESSION DETAIL (with messages)
# ------------------------------------------------------------------

@router.get("/sessions/{session_id}", response_model=SessionDetail)
def get_session(
    session_id: str,
    request: Request,
    user: dict = Depends(get_current_user),
):
    """
    Get session info and all messages for a specific session.
    Returns 404 if the session doesn't exist or isn't owned by the user.
    """
    store = _get_chat_store(request)
    session = store.get_session(session_id, user["user_id"])
    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found.",
        )

    messages = store.get_messages(session_id)
    return SessionDetail(
        **session,
        messages=[MessageItem(**m) for m in messages],
    )


# ------------------------------------------------------------------
# UPDATE SESSION
# ------------------------------------------------------------------

@router.put("/sessions/{session_id}")
def update_session(
    session_id: str,
    data: SessionUpdate,
    request: Request,
    user: dict = Depends(get_current_user),
):
    """
    Update session properties (title, model).
    Only supplied fields are changed.
    """
    store = _get_chat_store(request)

    updates = {}
    if data.title is not None:
        updates["title"] = data.title
    if data.model is not None:
        updates["model"] = data.model

    if not updates:
        raise HTTPException(
            status_code=400,
            detail="No fields to update.",
        )

    success = store.update_session(session_id, user["user_id"], updates)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found.",
        )

    return {"message": "Session updated.", "session_id": session_id}


# ------------------------------------------------------------------
# DELETE SESSION
# ------------------------------------------------------------------

@router.delete("/sessions/{session_id}")
def delete_session(
    session_id: str,
    request: Request,
    user: dict = Depends(get_current_user),
):
    """
    Delete a session and all its messages.

    If the session used non-persistent (ephemeral) storage, also
    destroys the session-scoped document store to free memory.
    """
    store = _get_chat_store(request)

    # Check session exists and get its config before deleting
    session = store.get_session(session_id, user["user_id"])
    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found.",
        )

    # Clean up ephemeral document store if applicable
    if not session.get("persistent_storage", False):
        session_doc_manager = getattr(
            request.app.state, "session_doc_manager", None
        )
        if session_doc_manager:
            session_doc_manager.destroy(session_id)

    success = store.delete_session(session_id, user["user_id"])
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found.",
        )

    return {"message": "Session deleted.", "session_id": session_id}
