"""
backend/api/chat_routes.py

Chat endpoint with multi-user support.

Phase 2 (Kafka) addition:
    After every chat query completes, a QueryAuditEvent is published
    to the "query.audit" Kafka topic. This is fire-and-forget — if
    Kafka is down, the chat still works normally. The audit consumer
    persists events to MongoDB for analytics dashboards.

Changes from previous version:
    - Added time tracking around unified_graph.run()
    - Added Kafka audit event publishing after response is built
    - Import of publish_event, QueryAuditEvent, TOPIC_QUERY_AUDIT

Endpoint:
    POST /chat/ — send a message and receive an AI response
"""

import time
from fastapi import APIRouter, Request, Depends
from pydantic import BaseModel, Field
from typing import List, Dict, Optional

from backend.graph.state import GraphState
from backend.api.auth_middleware import get_current_user

# Kafka imports — used for query audit trail
from backend.kafka.producer import publish_event
from backend.kafka.events import QueryAuditEvent
from backend.kafka.config import TOPIC_QUERY_AUDIT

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
    user_id       = user["user_id"]
    unified_graph = http_request.app.state.unified_graph

    # ------------------------------------------------------------------
    # Resolve or create chat session
    # ------------------------------------------------------------------
    chat_store = getattr(http_request.app.state, "chat_store", None)
    session    = None
    session_id = request.session_id

    if chat_store is not None:
        if session_id:
            session = chat_store.get_session(session_id, user_id)
            if session is None:
                # Session not found or not owned by this user — create a new one
                session = chat_store.create_session(
                    user_id=user_id,
                    model=request.model,
                    persistent_storage=request.persistent_storage,
                )
                session_id = session["session_id"]
        else:
            # No session_id provided — create a new session automatically
            session = chat_store.create_session(
                user_id=user_id,
                model=request.model,
                persistent_storage=request.persistent_storage,
            )
            session_id = session["session_id"]

        # Persist the user's message before running the graph
        chat_store.add_message(
            session_id=session_id,
            user_id=user_id,
            role="user",
            content=request.query,
        )

    # ------------------------------------------------------------------
    # Determine storage mode from session config
    # ------------------------------------------------------------------
    is_persistent = True
    if session and not session.get("persistent_storage", False):
        is_persistent = False

    # ------------------------------------------------------------------
    # Resolve LLM provider override
    # ------------------------------------------------------------------
    llm_provider = request.model
    if not llm_provider and session:
        llm_provider = session.get("model")

    # ------------------------------------------------------------------
    # Run the graph (with latency tracking for audit)
    # ------------------------------------------------------------------
    state = GraphState(
        mode="chat",
        user_message=request.query,
        chat_history=request.history,
        llm_provider=llm_provider,
        session_id=session_id,
        user_id=user_id,
        is_persistent=is_persistent,
    )

    start_time = time.monotonic()
    final_state = await unified_graph.run(state)
    elapsed_ms = int((time.monotonic() - start_time) * 1000)

    # ------------------------------------------------------------------
    # Build sources list
    # ------------------------------------------------------------------
    sources = []
    for doc in (final_state.retrieved_docs or []):
        sources.append({
            "content":  doc.page_content,
            "metadata": doc.metadata,
        })

    # ------------------------------------------------------------------
    # Persist assistant message to MongoDB
    # ------------------------------------------------------------------
    if chat_store is not None and session_id:
        chat_store.add_message(
            session_id=session_id,
            user_id=user_id,
            role="assistant",
            content=final_state.chat_response or "",
            sources=sources,
        )

    # ------------------------------------------------------------------
    # Publish query audit event to Kafka (fire-and-forget)
    #
    # This never blocks or fails the chat response. If Kafka is down,
    # publish_event returns False silently.
    # ------------------------------------------------------------------
    try:
        audit_event = QueryAuditEvent(
            user_id=user_id,
            session_id=session_id,
            query_text=request.query,
            doc_count=len(final_state.retrieved_docs or []),
            llm_provider=llm_provider or "default",
            latency_ms=elapsed_ms,
            has_context=bool(final_state.retrieved_docs),
        )
        await publish_event(
            TOPIC_QUERY_AUDIT,
            audit_event,
            key=user_id,
        )
    except Exception:
        pass  # Never let audit fail the chat response

    return {
        "answer":     final_state.chat_response,
        "sources":    sources,
        "session_id": session_id,
    }
