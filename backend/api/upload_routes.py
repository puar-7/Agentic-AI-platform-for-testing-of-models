"""
backend/api/upload_routes.py

Changes from previous version:

1. Metadata storage migrated from flat JSON to MongoDB (DocumentMetadataStore).
   The file backend/storage/index/index_metadata.json is no longer written.

2. Persistent upload path (persistent_storage="true"):
   - Files saved to UPLOAD_DIR on disk (unchanged behaviour).
   - Deduplication and metadata via DocumentMetadataStore (MongoDB).
   - FAISS+BM25 index saved to disk after successful indexing.

3. Ephemeral upload path (persistent_storage="false", default):
   - Files are NOT saved to disk. Each file is loaded via a temp file
     that is deleted immediately after loading.
   - Deduplication by filename against the session's existing file list
     (session_doc_manager.get_filenames).
   - After indexing, filenames are registered via
     session_doc_manager.add_filenames so GET /documents?session_id=...
     can return them to the frontend.
   - Nothing is persisted to disk (no UPLOAD_DIR write, no index.pkl write).

4. GET /documents now accepts an optional session_id query parameter:
   - Without session_id: returns globally indexed filenames (persistent store).
   - With    session_id: returns session-scoped filenames (ephemeral store).
"""

import os
import shutil
import zipfile
import tempfile
from typing import List, Optional

from fastapi import APIRouter, UploadFile, File, Form, Request, Depends

from backend.api.auth_middleware import get_current_user
from backend.services.document_store import DocumentStore
from backend.services.file_dispatcher import (
    load_file,
    UnsupportedFileTypeError,
    FileLoadError,
    SUPPORTED_EXTENSIONS,
)
from backend.services.utils import compute_file_hash

router = APIRouter()

UPLOAD_DIR = "backend/storage/uploads"
INDEX_PATH = "backend/storage/index/index.pkl"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs("backend/storage/index", exist_ok=True)


# ------------------------------------------------------------------
# Storage sync helpers (non-fatal — never break the upload flow)
# ------------------------------------------------------------------

def _sync_uploaded_file(save_path: str) -> None:
    """Sync a single uploaded file to the storage backend."""
    try:
        from backend.services.storage_sync import sync_uploaded_file_to_storage
        sync_uploaded_file_to_storage(save_path)
    except Exception as exc:
        print(
            f"[UploadRoutes] WARNING: Storage sync failed for "
            f"{os.path.basename(save_path)} (non-fatal): "
            f"{type(exc).__name__}: {exc}"
        )


def _sync_index(index_path: str) -> None:
    """Sync the RAG index pickle to the storage backend."""
    try:
        from backend.services.storage_sync import sync_index_to_storage
        sync_index_to_storage(index_path)
    except Exception as exc:
        print(
            f"[UploadRoutes] WARNING: Index storage sync failed (non-fatal): "
            f"{type(exc).__name__}: {exc}"
        )

# ------------------------------------------------------------------
# App-state helpers
# ------------------------------------------------------------------

def _get_doc_metadata_store(request: Request):
    """DocumentMetadataStore from app.state, or None if unavailable."""
    return getattr(request.app.state, "doc_metadata_store", None)


def _get_session_doc_manager(request: Request):
    """SessionDocumentStoreManager from app.state, or None if unavailable."""
    return getattr(request.app.state, "session_doc_manager", None)


# ------------------------------------------------------------------
# GET /documents
# ------------------------------------------------------------------

@router.get("/documents")
def get_documents(
    request: Request,
    session_id: Optional[str] = None,
    user: dict = Depends(get_current_user),
):
    """
    Returns the list of indexed filenames.

    Without session_id (or session_id=None):
        Returns filenames from the global persistent store.
        Source: DocumentMetadataStore (MongoDB).

    With session_id:
        Returns filenames uploaded during that ephemeral session.
        Source: SessionDocumentStoreManager (in-memory).
    """
    if session_id:
        manager = _get_session_doc_manager(request)
        if manager:
            return {"documents": manager.get_filenames(session_id)}
        return {"documents": []}

    meta_store = _get_doc_metadata_store(request)
    if meta_store:
        return {"documents": meta_store.get_all_filenames()}
    return {"documents": []}


# ------------------------------------------------------------------
# POST /upload-docs
# ------------------------------------------------------------------

@router.post("/upload-docs")
def upload_docs(
    request: Request,
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = Form(default=None),
    persistent_storage: Optional[str] = Form(default="false"),
    user: dict = Depends(get_current_user),
):
    """
    Handles direct file uploads and ZIP folder uploads.

    See module docstring for persistent vs ephemeral behaviour details.

    Response schema (both paths return this shape):
        {
            "source":               "direct" | "zip",
            "indexed":              [filenames successfully indexed],
            "skipped_duplicates":   [filenames already in index],
            "skipped_unsupported":  [filenames with unsupported extension],
            "failed":               [{"file": name, "reason": str}],
            "total_indexed":        int,
            "session_id":           str | null
        }
    """
    zip_files    = [f for f in files if f.filename.lower().endswith(".zip")]
    direct_files = [f for f in files if not f.filename.lower().endswith(".zip")]

    # Only one ZIP processed per request — treat extras as unsupported
    extra_zips = zip_files[1:] if len(zip_files) > 1 else []

    is_persistent = persistent_storage.lower().strip() == "true"

    results = {
        "source":              "zip" if zip_files else "direct",
        "indexed":             [],
        "skipped_duplicates":  [],
        "skipped_unsupported": [f.filename for f in extra_zips],
        "failed":              [],
        "total_indexed":       0,
        "session_id":          session_id,
    }

    # ------------------------------------------------------------------
    # Resolve which stores to use
    # ------------------------------------------------------------------
    if is_persistent or not session_id:
        # Persistent: use the global shared DocumentStore
        store           = request.app.state.document_store
        meta_store      = _get_doc_metadata_store(request)
        session_manager = None
        persist_to_disk = True
    else:
        # Ephemeral: use the session-scoped in-memory DocumentStore
        session_manager = _get_session_doc_manager(request)
        if session_manager:
            store = session_manager.get_or_create(session_id)
        else:
            # Fallback: session manager unavailable — use global store
            store = request.app.state.document_store
        meta_store      = None
        persist_to_disk = False

    # ------------------------------------------------------------------
    # Process uploads
    # ------------------------------------------------------------------
    if direct_files:
        _handle_direct_uploads(
            files           = direct_files,
            store           = store,
            results         = results,
            is_persistent   = is_persistent,
            session_id      = session_id,
            meta_store      = meta_store,
            session_manager = session_manager,
        )

    if zip_files:
        _handle_zip_upload(
            zip_file        = zip_files[0],
            store           = store,
            results         = results,
            is_persistent   = is_persistent,
            session_id      = session_id,
            meta_store      = meta_store,
            session_manager = session_manager,
        )

    # Persist FAISS+BM25 index to disk only for the shared persistent store
    if results["indexed"] and persist_to_disk:
        store.save(INDEX_PATH)
        _sync_index(INDEX_PATH)

    results["total_indexed"] = len(results["indexed"])
    return results


# ------------------------------------------------------------------
# Direct upload dispatcher
# ------------------------------------------------------------------

def _handle_direct_uploads(
    files:           List[UploadFile],
    store:           DocumentStore,
    results:         dict,
    is_persistent:   bool,
    session_id:      Optional[str],
    meta_store,
    session_manager,
) -> None:
    if is_persistent:
        _process_direct_persistent(files, store, results, meta_store)
    else:
        _process_direct_ephemeral(files, store, results, session_id, session_manager)


# ------------------------------------------------------------------
# Direct upload — persistent path
# ------------------------------------------------------------------

def _process_direct_persistent(
    files:      List[UploadFile],
    store:      DocumentStore,
    results:    dict,
    meta_store,
) -> None:
    """
    Persistent path: save files to UPLOAD_DIR, deduplicate by SHA-256
    hash via DocumentMetadataStore, index in the shared store, commit
    metadata to MongoDB.
    """
    # Fetch all known hashes up front to avoid per-file DB calls
    indexed_hashes: set = meta_store.get_indexed_hashes() if meta_store else set()

    all_new_docs   = []
    new_entries    = []   # [{filename, hash}]

    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()

        if ext not in SUPPORTED_EXTENSIONS:
            results["skipped_unsupported"].append(file.filename)
            continue

        save_path = os.path.join(UPLOAD_DIR, file.filename)

        try:
            with open(save_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
        except Exception as e:
            results["failed"].append({
                "file":   file.filename,
                "reason": f"Could not save file: {e}",
            })
            continue
        _sync_uploaded_file(save_path)

        file_hash = compute_file_hash(save_path)

        

        if file_hash in indexed_hashes:
            os.remove(save_path)
            results["skipped_duplicates"].append(file.filename)
            continue

        try:
            docs = load_file(save_path)

            if not docs:
                results["failed"].append({
                    "file":   file.filename,
                    "reason": "No extractable text found in file.",
                })
                os.remove(save_path)
                continue

            all_new_docs.extend(docs)
            new_entries.append({"filename": file.filename, "hash": file_hash})
            results["indexed"].append(file.filename)
            # Update local set so subsequent files in this batch are also deduped
            indexed_hashes.add(file_hash)

        except (UnsupportedFileTypeError, FileLoadError) as e:
            results["failed"].append({"file": file.filename, "reason": str(e)})
            if os.path.exists(save_path):
                os.remove(save_path)
        except Exception as e:
            results["failed"].append({
                "file":   file.filename,
                "reason": f"Unexpected error: {type(e).__name__}: {e}",
            })
            if os.path.exists(save_path):
                os.remove(save_path)

    if not all_new_docs:
        return

    try:
        if store.vector_store is None:
            store.build_indexes(all_new_docs)
        else:
            store.add_documents(all_new_docs)

        if meta_store:
            meta_store.add_documents_bulk(new_entries)

    except Exception as e:
        # Indexing failed — roll back the indexed list and report failures
        for entry in new_entries:
            if entry["filename"] in results["indexed"]:
                results["indexed"].remove(entry["filename"])
            results["failed"].append({
                "file":   entry["filename"],
                "reason": f"Indexing failed: {type(e).__name__}: {e}",
            })


# ------------------------------------------------------------------
# Direct upload — ephemeral path
# ------------------------------------------------------------------

def _process_direct_ephemeral(
    files:           List[UploadFile],
    store:           DocumentStore,
    results:         dict,
    session_id:      Optional[str],
    session_manager,
) -> None:
    """
    Ephemeral path: load files through temp files (not UPLOAD_DIR),
    deduplicate by filename against the session's existing file list,
    index in the session-scoped store, register filenames with
    SessionDocumentStoreManager.
    """
    # Existing filenames in this session (for deduplication)
    existing_names: set = set(
        session_manager.get_filenames(session_id)
        if session_manager and session_id
        else []
    )

    all_new_docs  = []
    newly_indexed = []

    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()

        if ext not in SUPPORTED_EXTENSIONS:
            results["skipped_unsupported"].append(file.filename)
            continue

        if file.filename in existing_names:
            results["skipped_duplicates"].append(file.filename)
            continue

        tmp_path = None
        try:
            # Write to a named temp file so load_file (which takes a path)
            # can open it. The temp file is deleted in the finally block.
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                shutil.copyfileobj(file.file, tmp)
                tmp_path = tmp.name

            docs = load_file(tmp_path)

            if not docs:
                results["failed"].append({
                    "file":   file.filename,
                    "reason": "No extractable text found in file.",
                })
                continue

            # Rewrite source metadata to the original filename, not the temp path
            for doc in docs:
                doc.metadata["source"] = file.filename

            all_new_docs.extend(docs)
            newly_indexed.append(file.filename)
            results["indexed"].append(file.filename)
            # Update local set so subsequent files in this batch are also deduped
            existing_names.add(file.filename)

        except (UnsupportedFileTypeError, FileLoadError) as e:
            results["failed"].append({"file": file.filename, "reason": str(e)})
        except Exception as e:
            results["failed"].append({
                "file":   file.filename,
                "reason": f"Unexpected error: {type(e).__name__}: {e}",
            })
        finally:
            # Always clean up the temp file regardless of success or failure
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if not all_new_docs:
        return

    try:
        if store.vector_store is None:
            store.build_indexes(all_new_docs)
        else:
            store.add_documents(all_new_docs)

        # Register filenames so GET /documents?session_id=... can return them
        if session_manager and session_id and newly_indexed:
            session_manager.add_filenames(session_id, newly_indexed)

    except Exception as e:
        for name in newly_indexed:
            if name in results["indexed"]:
                results["indexed"].remove(name)
            results["failed"].append({
                "file":   name,
                "reason": f"Indexing failed: {type(e).__name__}: {e}",
            })


# ------------------------------------------------------------------
# ZIP upload handler
# ------------------------------------------------------------------

def _handle_zip_upload(
    zip_file:        UploadFile,
    store:           DocumentStore,
    results:         dict,
    is_persistent:   bool,
    session_id:      Optional[str],
    meta_store,
    session_manager,
) -> None:
    """
    Saves the ZIP to a temp file, extracts it to a TemporaryDirectory,
    then delegates per-file processing to _process_extracted_directory.

    Using a temp file for the ZIP itself (rather than UPLOAD_DIR) keeps
    the ephemeral and persistent code paths identical at this layer —
    the ZIP is always transient and deleted after extraction regardless
    of the storage mode.
    """
    tmp_zip_path = None

    try:
        # Save ZIP to a temp path (always transient — deleted in finally)
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            shutil.copyfileobj(zip_file.file, tmp)
            tmp_zip_path = tmp.name

    except Exception as e:
        results["failed"].append({
            "file":   zip_file.filename,
            "reason": f"Could not save uploaded ZIP: {e}",
        })
        return

    try:
        if not zipfile.is_zipfile(tmp_zip_path):
            results["failed"].append({
                "file":   zip_file.filename,
                "reason": "File is not a valid ZIP archive.",
            })
            return

        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                with zipfile.ZipFile(tmp_zip_path, "r") as zf:
                    _validate_zip_members(zf, tmp_dir)
                    zf.extractall(tmp_dir)

            except zipfile.BadZipFile:
                results["failed"].append({
                    "file":   zip_file.filename,
                    "reason": "ZIP archive is corrupted or unreadable.",
                })
                return

            except RuntimeError:
                results["failed"].append({
                    "file":   zip_file.filename,
                    "reason": "ZIP is password-protected and cannot be extracted.",
                })
                return

            except ValueError as e:
                results["failed"].append({
                    "file":   zip_file.filename,
                    "reason": str(e),
                })
                return

            _process_extracted_directory(
                tmp_dir         = tmp_dir,
                zip_filename    = zip_file.filename,
                store           = store,
                results         = results,
                is_persistent   = is_persistent,
                session_id      = session_id,
                meta_store      = meta_store,
                session_manager = session_manager,
            )
        # TemporaryDirectory cleaned up here automatically

    except Exception as e:
        results["failed"].append({
            "file":   zip_file.filename,
            "reason": f"Unexpected error during ZIP processing: {type(e).__name__}: {e}",
        })

    finally:
        if tmp_zip_path and os.path.exists(tmp_zip_path):
            os.unlink(tmp_zip_path)


# ------------------------------------------------------------------
# ZIP Slip validation (unchanged from original)
# ------------------------------------------------------------------

def _validate_zip_members(zf: zipfile.ZipFile, extract_dir: str) -> None:
    """
    Validates that no ZIP member would extract outside extract_dir.
    Prevents the ZIP Slip path-traversal vulnerability.

    Raises:
        ValueError: If any member path escapes extract_dir.
    """
    abs_extract_dir = os.path.realpath(extract_dir)

    for member in zf.namelist():
        member_path = os.path.realpath(
            os.path.join(abs_extract_dir, member)
        )
        if not member_path.startswith(abs_extract_dir + os.sep):
            raise ValueError(
                f"ZIP Slip detected: member '{member}' would extract "
                f"outside the target directory. Upload rejected."
            )


# ------------------------------------------------------------------
# ZIP content processor
# ------------------------------------------------------------------

def _process_extracted_directory(
    tmp_dir:         str,
    zip_filename:    str,
    store:           DocumentStore,
    results:         dict,
    is_persistent:   bool,
    session_id:      Optional[str],
    meta_store,
    session_manager,
) -> None:
    """
    Walks the extracted ZIP directory and processes each supported file.

    Persistent path:
        - Deduplication by SHA-256 hash via meta_store.get_indexed_hashes().
        - Post-indexing metadata written via meta_store.add_documents_bulk().

    Ephemeral path:
        - Deduplication by filename via session_manager.get_filenames().
        - Post-indexing filenames registered via session_manager.add_filenames().

    Files are loaded directly from the temp extraction directory in both
    cases — no individual file is ever saved to UPLOAD_DIR from a ZIP.
    """
    if is_persistent:
        _process_zip_persistent(tmp_dir, zip_filename, store, results, meta_store)
    else:
        _process_zip_ephemeral(
            tmp_dir, zip_filename, store, results, session_id, session_manager
        )


# ------------------------------------------------------------------
# ZIP content processor — persistent path
# ------------------------------------------------------------------

def _process_zip_persistent(
    tmp_dir:      str,
    zip_filename: str,
    store:        DocumentStore,
    results:      dict,
    meta_store,
) -> None:
    """Persistent ZIP path: deduplicate by hash, track in MongoDB."""
    # Fetch all known hashes once for the entire directory walk
    indexed_hashes: set = meta_store.get_indexed_hashes() if meta_store else set()

    all_new_docs      = []
    newly_indexed     = []
    name_to_hash: dict = {}

    for root, dirs, files in os.walk(tmp_dir):
        dirs.sort()
        files.sort()

        for filename in files:
            abs_path     = os.path.join(root, filename)
            rel_path     = os.path.relpath(abs_path, tmp_dir)
            display_name = rel_path.replace("\\", "/")
            ext          = os.path.splitext(filename)[1].lower()

            if ext == ".zip":
                results["skipped_unsupported"].append(
                    f"{display_name} (nested ZIP — not extracted)"
                )
                continue

            if ext not in SUPPORTED_EXTENSIONS:
                results["skipped_unsupported"].append(display_name)
                continue

            try:
                file_hash = compute_file_hash(abs_path)
            except Exception as e:
                results["failed"].append({
                    "file":   display_name,
                    "reason": f"Could not hash file: {e}",
                })
                continue

            if file_hash in indexed_hashes:
                results["skipped_duplicates"].append(display_name)
                continue

            try:
                docs = load_file(abs_path)

                if not docs:
                    results["failed"].append({
                        "file":   display_name,
                        "reason": "No extractable text found in file.",
                    })
                    continue

                # Rewrite source to ZIP-relative path (temp path will not exist later)
                for doc in docs:
                    doc.metadata["source"] = display_name

                all_new_docs.extend(docs)
                newly_indexed.append(display_name)
                # Track hash locally to dedup within this ZIP
                indexed_hashes.add(file_hash)
                name_to_hash[display_name] = file_hash

            except UnsupportedFileTypeError:
                results["skipped_unsupported"].append(display_name)
            except FileLoadError as e:
                results["failed"].append({"file": display_name, "reason": e.reason})
            except Exception as e:
                results["failed"].append({
                    "file":   display_name,
                    "reason": f"Unexpected error: {type(e).__name__}: {e}",
                })

    if not all_new_docs:
        if not results["failed"] and not results["skipped_unsupported"]:
            results["failed"].append({
                "file":   zip_filename,
                "reason": "ZIP contained no files with indexable content.",
            })
        return

    try:
        if store.vector_store is None:
            store.build_indexes(all_new_docs)
        else:
            store.add_documents(all_new_docs)

        results["indexed"].extend(newly_indexed)

        if meta_store:
            entries = [
                {"filename": name, "hash": name_to_hash.get(name, "")}
                for name in newly_indexed
            ]
            meta_store.add_documents_bulk(entries)

    except Exception as e:
        for name in newly_indexed:
            results["failed"].append({
                "file":   name,
                "reason": f"Indexing failed: {type(e).__name__}: {e}",
            })


# ------------------------------------------------------------------
# ZIP content processor — ephemeral path
# ------------------------------------------------------------------

def _process_zip_ephemeral(
    tmp_dir:         str,
    zip_filename:    str,
    store:           DocumentStore,
    results:         dict,
    session_id:      Optional[str],
    session_manager,
) -> None:
    """Ephemeral ZIP path: deduplicate by filename, track in session manager."""
    # Existing filenames in this session
    existing_names: set = set(
        session_manager.get_filenames(session_id)
        if session_manager and session_id
        else []
    )

    all_new_docs  = []
    newly_indexed = []

    for root, dirs, files in os.walk(tmp_dir):
        dirs.sort()
        files.sort()

        for filename in files:
            abs_path     = os.path.join(root, filename)
            rel_path     = os.path.relpath(abs_path, tmp_dir)
            display_name = rel_path.replace("\\", "/")
            ext          = os.path.splitext(filename)[1].lower()

            if ext == ".zip":
                results["skipped_unsupported"].append(
                    f"{display_name} (nested ZIP — not extracted)"
                )
                continue

            if ext not in SUPPORTED_EXTENSIONS:
                results["skipped_unsupported"].append(display_name)
                continue

            if display_name in existing_names:
                results["skipped_duplicates"].append(display_name)
                continue

            try:
                docs = load_file(abs_path)

                if not docs:
                    results["failed"].append({
                        "file":   display_name,
                        "reason": "No extractable text found in file.",
                    })
                    continue

                for doc in docs:
                    doc.metadata["source"] = display_name

                all_new_docs.extend(docs)
                newly_indexed.append(display_name)
                # Track locally to dedup within this ZIP
                existing_names.add(display_name)

            except UnsupportedFileTypeError:
                results["skipped_unsupported"].append(display_name)
            except FileLoadError as e:
                results["failed"].append({"file": display_name, "reason": e.reason})
            except Exception as e:
                results["failed"].append({
                    "file":   display_name,
                    "reason": f"Unexpected error: {type(e).__name__}: {e}",
                })

    if not all_new_docs:
        if not results["failed"] and not results["skipped_unsupported"]:
            results["failed"].append({
                "file":   zip_filename,
                "reason": "ZIP contained no files with indexable content.",
            })
        return

    try:
        if store.vector_store is None:
            store.build_indexes(all_new_docs)
        else:
            store.add_documents(all_new_docs)

        results["indexed"].extend(newly_indexed)

        if session_manager and session_id and newly_indexed:
            session_manager.add_filenames(session_id, newly_indexed)

    except Exception as e:
        for name in newly_indexed:
            results["failed"].append({
                "file":   name,
                "reason": f"Indexing failed: {type(e).__name__}: {e}",
            })