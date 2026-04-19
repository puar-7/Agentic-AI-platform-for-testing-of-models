"""
backend/services/session_document_store.py

Manages per-session ephemeral DocumentStore instances.

When persistent_storage is unchecked (the default), each chat session
gets its own in-memory FAISS+BM25 index. Uploaded documents go into
this session-scoped index and are destroyed when the session ends.

When persistent_storage is checked, the global shared DocumentStore
(already in app.state.document_store) is used instead — this module
is not involved.

Architecture:
    ┌──────────────────────────────────────────────────┐
    │ SessionDocumentStoreManager                       │
    │                                                   │
    │   stores: {                                       │
    │     "session-id-1": DocumentStore(...),           │
    │     "session-id-2": DocumentStore(...),           │
    │   }                                              │
    │                                                   │
    │   get_or_create(session_id) → DocumentStore      │
    │   get(session_id) → DocumentStore | None         │
    │   destroy(session_id)                            │
    │   active_count() → int                           │
    └──────────────────────────────────────────────────┘

Memory management:
    Each DocumentStore holds a FAISS index + BM25 state in RAM.
    For a few hundred documents this is ~10-50 MB per session.
    Sessions are cleaned up explicitly via destroy() when:
        - The user deletes the session
        - The user logs out
    A periodic cleanup could be added later for abandoned sessions.
"""

import threading
from typing import Optional, Dict

from backend.services.document_store import DocumentStore


class SessionDocumentStoreManager:
    """
    Thread-safe manager for per-session DocumentStore instances.

    Usage:
        manager = SessionDocumentStoreManager()

        # Get or create a session-scoped store
        store = manager.get_or_create("session-123")
        store.add_documents(docs)
        results = store.hybrid_retrieve("query")

        # Clean up when session ends
        manager.destroy("session-123")
    """

    def __init__(self):
        self._stores: Dict[str, DocumentStore] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str) -> DocumentStore:
        """
        Return the DocumentStore for a session, creating a new empty
        one if it doesn't exist yet.

        Thread-safe: uses a lock to prevent double-creation.
        """
        # Fast path — no lock needed for reads
        if session_id in self._stores:
            return self._stores[session_id]

        with self._lock:
            # Double-check inside lock
            if session_id in self._stores:
                return self._stores[session_id]

            print(
                f"[SessionDocStore] Creating ephemeral store for "
                f"session={session_id}"
            )
            store = DocumentStore()
            self._stores[session_id] = store
            return store

    def get(self, session_id: str) -> Optional[DocumentStore]:
        """
        Return the DocumentStore for a session, or None if it doesn't exist.
        Does not create a new one.
        """
        return self._stores.get(session_id)

    def destroy(self, session_id: str) -> bool:
        """
        Destroy a session's DocumentStore, freeing memory.

        Returns True if the session existed and was destroyed.
        """
        with self._lock:
            store = self._stores.pop(session_id, None)
            if store is not None:
                print(
                    f"[SessionDocStore] Destroyed ephemeral store for "
                    f"session={session_id}"
                )
                return True
            return False

    def active_count(self) -> int:
        """Return the number of active session stores."""
        return len(self._stores)

    def active_sessions(self) -> list:
        """Return list of session IDs with active stores."""
        return list(self._stores.keys())
