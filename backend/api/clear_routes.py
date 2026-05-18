"""
backend/api/clear_routes.py

Multi-user aware clear endpoint.

Changes from previous version:
    - Global clear now calls doc_metadata_store.clear() instead of
      clear_directory_contents("backend/storage/index"). The flat
      index_metadata.json has been replaced by MongoDB, so clearing
      the index directory is no longer the right mechanism.
    - The index.pkl file (FAISS+BM25 on-disk snapshot) is explicitly
      deleted so a restarted server does not reload a stale index.
    - Storage backend buckets ("uploads", "rag-indexes") are cleared
      when STORAGE_BACKEND=minio so MinIO stays consistent with local
      disk state. No-op for local backend.
    - All other behaviour (session-scoped clear, uploads dir clear,
      in-memory store reset) is unchanged.

Endpoints:
    POST /clear — clear documents and index (global or session-scoped)
"""

import os
import shutil

from fastapi import APIRouter, Request, Depends
from pydantic import BaseModel, Field
from typing import Optional

from backend.api.auth_middleware import get_current_user

router = APIRouter()

# Path to the on-disk FAISS+BM25 index snapshot for the global store
_INDEX_PKL = "backend/storage/index/index.pkl"


class ClearRequest(BaseModel):
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "If provided, clears only this session's ephemeral document "
            "store. If None, clears the shared persistent store."
        ),
    )


def _clear_directory_contents(dir_path: str) -> None:
    """Delete all files and subfolders inside a directory without removing it."""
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
            print(f"[ClearRoutes] Failed to delete {file_path}: {e}")


def _clear_storage_buckets() -> None:
    """
    Clear MinIO buckets that correspond to the local directories
    being wiped. No-op for LocalStorageBackend.
    """
    try:
        from backend.services.storage_sync import clear_storage_bucket
        cleared_uploads = clear_storage_bucket("uploads")
        cleared_indexes = clear_storage_bucket("rag-indexes")
        if cleared_uploads or cleared_indexes:
            print(
                f"[ClearRoutes] Storage buckets cleared: "
                f"uploads={cleared_uploads}, rag-indexes={cleared_indexes}"
            )
    except Exception as e:
        print(f"[ClearRoutes] WARNING: Storage bucket clear failed (non-fatal): {e}")


@router.post("/clear")
def clear_all(
    request: Request,
    data: ClearRequest = ClearRequest(),
    user: dict = Depends(get_current_user),
):
    """
    Clear documents and indexes.

    Session-scoped clear (session_id provided):
        - Destroys the session's in-memory ephemeral DocumentStore.
        - Does NOT touch the shared persistent store or any disk files.

    Global clear (no session_id):
        - Deletes all files in backend/storage/uploads/.
        - Deletes index.pkl (the on-disk FAISS+BM25 snapshot).
        - Clears MongoDB document metadata via DocumentMetadataStore.
        - Resets the global in-memory DocumentStore to an empty state.
        - Clears "uploads" and "rag-indexes" MinIO buckets (if MinIO backend).
    """
    if data.session_id:
        # ── Session-scoped clear ────────────────────────────────────
        session_doc_manager = getattr(
            request.app.state, "session_doc_manager", None
        )
        if session_doc_manager:
            destroyed = session_doc_manager.destroy(data.session_id)
            if destroyed:
                return {
                    "message": f"Session {data.session_id} document store cleared.",
                    "scope":   "session",
                }
            return {
                "message": f"No ephemeral store found for session {data.session_id}.",
                "scope":   "session",
            }
        return {
            "message": "Session document manager not available.",
            "scope":   "session",
        }

    # ── Global persistent store clear ──────────────────────────────

    # 1. Remove all uploaded files from disk
    _clear_directory_contents("backend/storage/uploads")

    # 2. Delete the on-disk FAISS+BM25 index snapshot so a restarted
    #    server does not reload stale data
    if os.path.exists(_INDEX_PKL):
        try:
            os.remove(_INDEX_PKL)
        except Exception as e:
            print(f"[ClearRoutes] Could not delete index.pkl: {e}")

    # 3. Clear MongoDB document metadata (replaces the old JSON file deletion)
    doc_metadata_store = getattr(request.app.state, "doc_metadata_store", None)
    if doc_metadata_store:
        try:
            doc_metadata_store.clear()
        except Exception as e:
            print(f"[ClearRoutes] Could not clear DocumentMetadataStore: {e}")

    # 4. Reset the shared in-memory DocumentStore
    if hasattr(request.app.state, "document_store"):
        request.app.state.document_store.reset()

    # 5. Clear storage backend buckets (MinIO — no-op for local)
    _clear_storage_buckets()

    return {
        "message": "All shared documents and index cleared.",
        "scope":   "global",
    }