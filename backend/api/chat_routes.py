"""
backend/api/chat_routes.py

Chat endpoint with multi-user support.

Changes from original:
    - Requires authentication (JWT via get_current_user dependency).
    - Accepts session_id to associate messages with a chat session.
    - Accepts model override for per-request LLM selection.
    - Persists both user and assistant messages to MongoDB via ChatStore.
    - Resolves the correct DocumentStore (session-scoped or shared)
      based on the session's persistent_storage flag.
    - Creates a session automatically if session_id is not provided.

Endpoint:
    POST /chat/ — send a message and receive an AI response
"""

from fastapi import APIRouter, Request, Depends
from pydantic import BaseModel, Field
from typing import List, Dict, Optional

from backend.graph.state import GraphState
from backend.api.auth_middleware import get_current_user

router = APIRouter()


class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "Chat session ID. If None, a new session is created automatically."
        ),
    )
    model: Optional[str] = Field(
        default=None,
        description=(
            "LLM provider override for this request. "
            "e.g. 'llama', 'sarvam', 'ollama'. "
            "If None, uses the session's model or server default."
        ),
    )
    persistent_storage: bool = Field(
        default=False,
        description=(
            "Only used when creating a new session (session_id is None). "
            "If True, uploaded docs go to the shared vector DB. "
            "If False (default), docs are session-scoped and ephemeral."
        ),
    )
    history: List[Dict[str, str]] = []


@router.post("/")
async def chat(
    request: ChatRequest,
    http_request: Request,
    user: dict = Depends(get_current_user),
):
    user_id = user["user_id"]
    unified_graph = http_request.app.state.unified_graph

    # ------------------------------------------------------------------
    # Resolve or create chat session
    # ------------------------------------------------------------------
    chat_store = getattr(http_request.app.state, "chat_store", None)
    session = None
    session_id = request.session_id

    if chat_store is not None:
        if session_id:
            session = chat_store.get_session(session_id, user_id)
            if session is None:
                # Session not found or not owned by user — create new
                session = chat_store.create_session(
                    user_id=user_id,
                    model=request.model,
                    persistent_storage=request.persistent_storage,
                )
                session_id = session["session_id"]
        else:
            # No session_id provided — create new session
            session = chat_store.create_session(
                user_id=user_id,
                model=request.model,
                persistent_storage=request.persistent_storage,
            )
            session_id = session["session_id"]

        # Save user message
        chat_store.add_message(
            session_id=session_id,
            user_id=user_id,
            role="user",
            content=request.query,
        )

    # ------------------------------------------------------------------
    # Resolve document store (session-scoped vs shared)
    # ------------------------------------------------------------------
    session_doc_manager = getattr(
        http_request.app.state, "session_doc_manager", None
    )

    # Determine if this session uses persistent (shared) storage
    is_persistent = True  # default: use shared store
    if session and not session.get("persistent_storage", False):
        is_persistent = False

    # For non-persistent sessions, set the session-scoped store as active
    # so LocalRetrieverNode uses it instead of the global one
    original_store = http_request.app.state.document_store
    if not is_persistent and session_doc_manager and session_id:
        session_store = session_doc_manager.get_or_create(session_id)
        http_request.app.state.document_store = session_store

    # ------------------------------------------------------------------
    # Resolve LLM provider
    # ------------------------------------------------------------------
    llm_provider = request.model
    if not llm_provider and session:
        llm_provider = session.get("model")

    # ------------------------------------------------------------------
    # Run the graph
    # ------------------------------------------------------------------
    try:
        state = GraphState(
            mode="chat",
            user_message=request.query,
            chat_history=request.history,
            llm_provider=llm_provider,
        )

        final_state = await unified_graph.run(state)
    finally:
        # Always restore the original shared store
        if not is_persistent and session_doc_manager and session_id:
            http_request.app.state.document_store = original_store

    # Build sources list
    sources = []
    for doc in (final_state.retrieved_docs or []):
        sources.append({
            "content":  doc.page_content,
            "metadata": doc.metadata,
        })

    # ------------------------------------------------------------------
    # Save assistant message to MongoDB
    # ------------------------------------------------------------------
    if chat_store is not None and session_id:
        chat_store.add_message(
            session_id=session_id,
            user_id=user_id,
            role="assistant",
            content=final_state.chat_response or "",
            sources=sources,
        )

    return {
        "answer":     final_state.chat_response,
        "sources":    sources,
        "session_id": session_id,
    }