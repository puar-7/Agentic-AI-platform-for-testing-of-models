"""
backend/nodes/chat/local_retriever_node.py

Changes from original:
    - Constructor now accepts shared_document_store and an optional
      session_doc_manager instead of a single document_store.
    - _resolve_store() selects the correct DocumentStore per request
      by reading the immutable GraphState — no app.state mutation occurs.
    - __call__ is fully safe for concurrent async requests because each
      invocation reads its own GraphState and never touches global state.

Monitoring enhancement:
    - Added rag_retrieval_duration_seconds Prometheus histogram to track
      retrieval latency per store type (shared vs session).
    - Added rag_chunks_returned Prometheus gauge to track how many chunks
      are returned per retrieval call.

Why the original was broken:
    The previous version mutated app.state.document_store in chat_routes.py
    before calling the graph, and restored it in a finally block. Because
    unified_graph.run() is awaited, the Python event loop can service other
    requests between the mutation and the restore, causing cross-user data
    bleed. Additionally, LocalRetrieverNode captured the store reference at
    construction time, so the mutation never actually reached the node anyway.
    Both problems are eliminated here.
"""

from typing import Dict, Optional, TYPE_CHECKING
import time

from backend.graph.state import GraphState
from backend.services.document_store import DocumentStore

from prometheus_client import Histogram, Gauge

if TYPE_CHECKING:
    # Avoid circular import at runtime; used only for type annotations
    from backend.services.session_document_store import SessionDocumentStoreManager

# ------------------------------------------------------------------
# Prometheus metrics — declared at module level (singleton per process)
# ------------------------------------------------------------------

RAG_RETRIEVAL_DURATION = Histogram(
    "rag_retrieval_duration_seconds",
    "Time spent performing hybrid document retrieval (FAISS + BM25)",
    labelnames=["store_type"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)

RAG_CHUNKS_RETURNED = Gauge(
    "rag_chunks_returned",
    "Number of document chunks returned by the last retrieval call",
    labelnames=["store_type"],
)

INDEX_PATH = "backend/storage/index/index.pkl"

class LocalRetrieverNode:
    """
    LangGraph node responsible for retrieving relevant local documents
    using hybrid retrieval (dense + sparse).

    Document store resolution (per-request, zero shared-state mutation):

        state.is_persistent = True  (or no session context)
            → self.shared_document_store  (global FAISS+BM25 index)

        state.is_persistent = False  AND  state.session_id is set
            → session_doc_manager.get_or_create(state.session_id)
              (per-session in-memory FAISS+BM25 index)

    Tags each returned doc with metadata["source_type"] = "document"
    so downstream nodes and the frontend can distinguish local docs
    from other source types.
    """

    def __init__(
        self,
        shared_document_store: DocumentStore,
        session_doc_manager: Optional["SessionDocumentStoreManager"] = None,
    ):
        self.shared_document_store = shared_document_store
        self.session_doc_manager   = session_doc_manager

    # ------------------------------------------------------------------
    # Store resolution
    # ------------------------------------------------------------------

    def _resolve_store(self, state: GraphState) -> DocumentStore:
        """
        Return the correct DocumentStore for this request.

        Rules (evaluated in order):
            1. is_persistent=False + session_id provided + manager available
               → session-scoped ephemeral store
            2. Everything else → shared global store

        This method is a pure function of its inputs and never mutates
        any shared state.
        """
        if (
            not state.is_persistent
            and state.session_id
            and self.session_doc_manager is not None
        ):
            # get_or_create uses a threading.Lock — safe for concurrent calls
            return self.session_doc_manager.get_or_create(state.session_id)

        return self.shared_document_store

    # ------------------------------------------------------------------
    # Node entry point
    # ------------------------------------------------------------------

    def __call__(self, state: GraphState) -> Dict:
        """
        Executes local document retrieval.

        Reads:  state.user_message, state.session_id, state.is_persistent
        Writes: state.retrieved_docs (each doc tagged source_type="document")
        """
        if not state.user_message:
            raise ValueError("No user_message found in GraphState.")

        store = self._resolve_store(state)

        # Diagnostic label for logs and metrics
        store_label = (
            "session"
            if not state.is_persistent and state.session_id
            else "shared"
        )
        # Check if the Kafka doc-indexer consumer has written a newer
        # index to disk. If so, reload it into memory. This is a
        # no-op if the index hasn't changed (compares file mtime).
        if store_label == "shared" and hasattr(store, "reload_if_changed"):
            store.reload_if_changed(INDEX_PATH)
            
        print(
            f"[LocalRetrieverNode] store={store_label} "
            f"query={state.user_message[:80]!r}"
        )

        if store.vector_store is None or store.bm25 is None:
            print("[LocalRetrieverNode] No indexes found. Skipping retrieval.")
            RAG_CHUNKS_RETURNED.labels(store_type=store_label).set(0)
            return {"retrieved_docs": []}

        # ----------------------------------------------------------
        # Hybrid retrieval — timed for Prometheus
        # ----------------------------------------------------------
        start = time.perf_counter()
        retrieved_docs = store.hybrid_retrieve(state.user_message)
        elapsed = time.perf_counter() - start

        RAG_RETRIEVAL_DURATION.labels(store_type=store_label).observe(elapsed)
        RAG_CHUNKS_RETURNED.labels(store_type=store_label).set(len(retrieved_docs))

        for doc in retrieved_docs:
            doc.metadata["source_type"] = "document"

        print(
            f"[LocalRetrieverNode] Retrieved {len(retrieved_docs)} chunks "
            f"from {store_label} in {elapsed:.3f}s."
        )
        return {"retrieved_docs": retrieved_docs}