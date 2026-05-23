"""
backend/kafka/events.py

Pydantic event schemas for all Kafka messages.

These models are the single source of truth for event structure.
Every producer serialises via .model_dump_json() and every consumer
deserialises via Model.model_validate_json().  If a field changes
here, both sides see it immediately — no silent contract drift.

Design decisions:
    - event_id: UUID4 string — globally unique, useful for idempotency
      checks and tracing across systems.
    - timestamp: ISO 8601 string — human-readable, timezone-aware.
      Kafka's own record timestamp is broker-assigned and separate.
    - source_event_id: links derived events (e.g. doc.indexed) back
      to their trigger (doc.uploaded) for end-to-end tracing.
"""

from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _utc_now() -> str:
    """ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _new_event_id() -> str:
    """UUID4 as string."""
    return str(uuid4())


# ==================================================================
# Document Ingestion Events
# ==================================================================


class DocUploadedEvent(BaseModel):
    """
    Published by upload_routes.py after a file is saved to disk and
    passes deduplication.  The doc-indexer consumer picks this up,
    loads the file, chunks it, embeds it, and updates the FAISS index.

    Partition key: user_id (ensures ordering per user).
    """
    event_id: str = Field(default_factory=_new_event_id)
    timestamp: str = Field(default_factory=_utc_now)
    user_id: str
    session_id: Optional[str] = None
    filename: str
    file_path: str                  # absolute path on shared volume
    file_hash: str                  # SHA-256 for dedup verification
    is_persistent: bool             # True = shared store, False = session store
    content_type: str               # file extension, e.g. ".pdf"


class DocIndexedEvent(BaseModel):
    """
    Published by the doc-indexer consumer after successful indexing.

    Consumed by:
        - Backend background task (triggers FAISS index reload)
        - Optionally: frontend notification via SSE/WebSocket
    """
    event_id: str = Field(default_factory=_new_event_id)
    timestamp: str = Field(default_factory=_utc_now)
    source_event_id: str            # traces back to DocUploadedEvent.event_id
    user_id: str
    session_id: Optional[str] = None
    filename: str
    chunk_count: int                # number of chunks created
    index_duration_ms: int          # time spent indexing (ms)
    is_persistent: bool


class DocIndexFailedEvent(BaseModel):
    """
    Published by the doc-indexer consumer when indexing fails.

    Acts as a dead-letter record — the event is preserved in Kafka
    for 14 days (per topic config) for debugging and retry.
    """
    event_id: str = Field(default_factory=_new_event_id)
    timestamp: str = Field(default_factory=_utc_now)
    source_event_id: str            # traces back to DocUploadedEvent.event_id
    user_id: str
    session_id: Optional[str] = None
    filename: str
    file_path: str
    error: str                      # error message
    error_type: str                 # exception class name


# ==================================================================
# Chat Query Audit Events
# ==================================================================


class QueryAuditEvent(BaseModel):
    """
    Published by chat_routes.py after every chat query completes.

    Fire-and-forget — failure to publish must never block the chat
    response.  The audit consumer persists these to MongoDB for
    analytics dashboards (query volume, latency distribution,
    retrieval effectiveness).
    """
    event_id: str = Field(default_factory=_new_event_id)
    timestamp: str = Field(default_factory=_utc_now)
    user_id: str
    session_id: Optional[str] = None
    query_text: str
    doc_count: int                  # number of docs retrieved by RAG
    llm_provider: str               # e.g. "ollama", "sarvam", "vllm"
    latency_ms: int                 # total query-to-response time
    has_context: bool               # True if retriever returned docs


# ==================================================================
# Workflow Lifecycle Events (Phase 3 — future use)
# ==================================================================


class WorkflowSubmittedEvent(BaseModel):
    """Published when a workflow run is submitted via POST /workflow."""
    event_id: str = Field(default_factory=_new_event_id)
    timestamp: str = Field(default_factory=_utc_now)
    user_id: str
    run_id: str
    dataset_name: str
    model_name: str
    execution_mode: str
    similarity: str
    explainer: str


class WorkflowCompletedEvent(BaseModel):
    """Published after a workflow run finishes successfully."""
    event_id: str = Field(default_factory=_new_event_id)
    timestamp: str = Field(default_factory=_utc_now)
    run_id: str
    user_id: str
    dataset_name: str
    model_name: str
    execution_mode: str
    report_path: Optional[str] = None


class WorkflowFailedEvent(BaseModel):
    """Published when a workflow run fails."""
    event_id: str = Field(default_factory=_new_event_id)
    timestamp: str = Field(default_factory=_utc_now)
    run_id: str
    user_id: str
    error: str
    error_type: str
