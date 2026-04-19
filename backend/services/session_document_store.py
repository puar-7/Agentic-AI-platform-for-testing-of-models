"""
backend/services/session_document_store.py

Manages per-session ephemeral DocumentStore instances.

Changes from original:
    - Added _filenames: Dict[str, List[str]] — records which filenames have
      been indexed into each session's store.
    - add_filenames(session_id, filenames): called by upload_routes after
      successful ephemeral indexing so the frontend can list session documents.
    - get_filenames(session_id): called by GET /documents?session_id=...
    - destroy() now also clears the filename registry for the session.

Architecture:
    ┌──────────────────────────────────────────────────────┐
    │ SessionDocumentStoreManager                           │
    │                                                       │
    │   _stores:    {session_id: DocumentStore, ...}       │
    │   _filenames: {session_id: [filename, ...], ...}     │
    │   _lock:      threading.Lock  (protects both dicts)  │
    │                                                       │
    │   get_or_create(session_id) → DocumentStore          │
    │   get(session_id) → DocumentStore | None             │
    │   destroy(session_id) → bool                         │
    │   active_count() → int                               │
    │   active_sessions() → list                           │
    │   add_filenames(session_id, filenames)               │  NEW
    │   get_filenames(session_id) → List[str]              │  NEW
    └──────────────────────────────────────────────────────┘

Memory management:
    Each DocumentStore holds a FAISS index + BM25 state in RAM.
    For a few hundred documents this is ~10–50 MB per session.
    Sessions are cleaned up explicitly via destroy() when:
        - The user deletes the session (chat_session_routes.py)
        - POST /clear is called with a session_id (clear_routes.py)
"""

import threading
from typing import Optional, Dict, List

from backend.services.document_store import DocumentStore


class SessionDocumentStoreManager:
    """
    Thread-safe manager for per-session DocumentStore instances.
    Also maintains a per-session filename registry for the frontend.
    """

    def __init__(self):
        self._stores:    Dict[str, DocumentStore] = {}
        self._filenames: Dict[str, List[str]]     = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Store management
    # ------------------------------------------------------------------

    def get_or_create(self, session_id: str) -> DocumentStore:
        """
        Return the DocumentStore for a session, creating a new empty
        one if it does not yet exist.

        Thread-safe: double-checked locking pattern.
        """
        # Fast path — no lock needed for reads on already-existing sessions
        if session_id in self._stores:
            return self._stores[session_id]

        with self._lock:
            # Re-check inside lock to handle concurrent first-creation
            if session_id in self._stores:
                return self._stores[session_id]

            print(
                f"[SessionDocStore] Creating ephemeral store for "
                f"session={session_id}"
            )
            store = DocumentStore()
            self._stores[session_id]    = store
            self._filenames[session_id] = []
            return store

    def get(self, session_id: str) -> Optional[DocumentStore]:
        """
        Return the DocumentStore for a session, or None if it does not exist.
        Does not create a new store.
        """
        return self._stores.get(session_id)

    def destroy(self, session_id: str) -> bool:
        """
        Destroy a session's DocumentStore and filename registry, freeing RAM.

        Returns True if the session existed and was destroyed,
        False if it was not found (idempotent).
        """
        with self._lock:
            store = self._stores.pop(session_id, None)
            _     = self._filenames.pop(session_id, None)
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

    # ------------------------------------------------------------------
    # Filename tracking (NEW)
    # ------------------------------------------------------------------

    def add_filenames(self, session_id: str, filenames: List[str]) -> None:
        """
        Record one or more filenames as successfully indexed into a
        session's store.

        Called by upload_routes after the indexing step succeeds.
        Duplicates are silently ignored — the deduplication in upload_routes
        prevents this in practice, but the guard here is cheap insurance.

        Thread-safe: uses the same lock as get_or_create / destroy.
        """
        if not filenames:
            return
        with self._lock:
            existing = self._filenames.get(session_id, [])
            existing_set = set(existing)
            new_names = [f for f in filenames if f not in existing_set]
            if new_names:
                self._filenames[session_id] = existing + new_names

    def get_filenames(self, session_id: str) -> List[str]:
        """
        Return the list of filenames indexed into a session's store.
        Returns an empty list if the session does not exist or has no files.

        Called by GET /documents?session_id=... to populate the frontend
        document sidebar for ephemeral sessions.
        """
        return list(self._filenames.get(session_id, []))