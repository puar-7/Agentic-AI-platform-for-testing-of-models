"""
backend/api/upload_routes.py

Phase 2 (Kafka integration) changes:

    Persistent uploads are now EVENT-DRIVEN via Kafka:
        1. File saved to disk + dedup check (unchanged)
        2. DocUploadedEvent published to Kafka topic "doc.uploaded"
        3. HTTP response returns immediately with status="queued"
        4. Doc-indexer consumer processes the event asynchronously
        5. Frontend polls GET /upload-status to track progress

    Ephemeral uploads remain SYNCHRONOUS:
        - Session-scoped, in-memory only
        - Consumer can't access session-scoped stores (different process)
        - Fast enough for interactive use (no disk persistence)

    New endpoints:
        GET /upload-status          — batch status for event_ids
        GET /upload-status/{id}     — single event status

    Backward compatibility:
        - Response schema is extended, not changed
        - "indexed" list still populated (for ephemeral path)
        - New "queued" list added (for Kafka persistent path)
        - Frontend can check for "queued" key to detect Kafka mode
"""

import os
import shutil
import zipfile
import tempfile
from typing import List, Optional

from fastapi import APIRouter, UploadFile, File, Form, Request, Depends, Query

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


def _get_ingestion_store(request: Request):
    """IngestionEventStore from app.state, or None if unavailable."""
    return getattr(request.app.state, "ingestion_event_store", None)


def _get_kafka_producer(request: Request):
    """Kafka producer from app.state, or None if unavailable."""
    return getattr(request.app.state, "kafka_producer", None)


def _kafka_available(request: Request) -> bool:
    """Check if Kafka producer is available for async ingestion."""
    return _get_kafka_producer(request) is not None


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
# GET /upload-status (batch)
# ------------------------------------------------------------------

@router.get("/upload-status")
def get_upload_status_batch(
    request: Request,
    event_ids: str = Query(
        ...,
        description="Comma-separated list of event IDs to check",
    ),
    user: dict = Depends(get_current_user),
):
    """
    Check ingestion status for a batch of event IDs.
    Returns a list of status objects.
    """
    ingestion_store = _get_ingestion_store(request)
    if not ingestion_store:
        return {"events": [], "error": "Ingestion tracking unavailable."}

    ids = [eid.strip() for eid in event_ids.split(",") if eid.strip()]
    if not ids:
        return {"events": []}

    events = ingestion_store.get_batch_status(ids)
    return {"events": events}


# ------------------------------------------------------------------
# GET /upload-status/{event_id}
# ------------------------------------------------------------------

@router.get("/upload-status/{event_id}")
def get_upload_status_single(
    event_id: str,
    request: Request,
    user: dict = Depends(get_current_user),
):
    """Check ingestion status for a single event."""
    ingestion_store = _get_ingestion_store(request)
    if not ingestion_store:
        return {"status": "unknown", "error": "Ingestion tracking unavailable."}

    event = ingestion_store.get_event(event_id)
    if not event:
        return {"status": "not_found", "event_id": event_id}

    return event


# ------------------------------------------------------------------
# POST /upload-docs
# ------------------------------------------------------------------

@router.post("/upload-docs")
async def upload_docs(
    request: Request,
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = Form(default=None),
    persistent_storage: Optional[str] = Form(default="false"),
    user: dict = Depends(get_current_user),
):
    """
    Handles direct file uploads and ZIP folder uploads.

    Persistent path (persistent_storage="true"):
        If Kafka is available: files are queued for async indexing.
        If Kafka is unavailable: falls back to synchronous indexing.

    Ephemeral path (persistent_storage="false"):
        Always synchronous (in-memory, session-scoped).
    """
    zip_files = [f for f in files if f.filename.lower().endswith(".zip")]
    direct_files = [f for f in files if not f.filename.lower().endswith(".zip")]
    extra_zips = zip_files[1:] if len(zip_files) > 1 else []

    is_persistent = persistent_storage.lower().strip() == "true"

    results = {
        "source":              "zip" if zip_files else "direct",
        "indexed":             [],
        "queued":              [],      # NEW — files queued for async indexing
        "event_ids":           [],      # NEW — Kafka event IDs for polling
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
        store = request.app.state.document_store
        meta_store = _get_doc_metadata_store(request)
        session_manager = None
        persist_to_disk = True
    else:
        session_manager = _get_session_doc_manager(request)
        if session_manager:
            store = session_manager.get_or_create(session_id)
        else:
            store = request.app.state.document_store
        meta_store = None
        persist_to_disk = False

    # ------------------------------------------------------------------
    # Determine if Kafka is available for persistent path
    # ------------------------------------------------------------------
    use_kafka = is_persistent and _kafka_available(request)

    # ------------------------------------------------------------------
    # Process uploads
    # ------------------------------------------------------------------
    if direct_files:
        await _handle_direct_uploads(
            files           = direct_files,
            store           = store,
            results         = results,
            is_persistent   = is_persistent,
            session_id      = session_id,
            meta_store      = meta_store,
            session_manager = session_manager,
            use_kafka       = use_kafka,
            request         = request,
            user_id         = user["user_id"],
        )

    if zip_files:
        await _handle_zip_upload(
            zip_file        = zip_files[0],
            store           = store,
            results         = results,
            is_persistent   = is_persistent,
            session_id      = session_id,
            meta_store      = meta_store,
            session_manager = session_manager,
            use_kafka       = use_kafka,
            request         = request,
            user_id         = user["user_id"],
        )

    # Persist FAISS+BM25 index to disk only for synchronous persistent path
    if results["indexed"] and persist_to_disk and not use_kafka:
        store.save(INDEX_PATH)
        _sync_index(INDEX_PATH)

    results["total_indexed"] = len(results["indexed"])
    return results


# ------------------------------------------------------------------
# Direct upload dispatcher
# ------------------------------------------------------------------

async def _handle_direct_uploads(
    files:           List[UploadFile],
    store:           DocumentStore,
    results:         dict,
    is_persistent:   bool,
    session_id:      Optional[str],
    meta_store,
    session_manager,
    use_kafka:       bool = False,
    request:         Request = None,
    user_id:         str = "",
) -> None:
    if is_persistent:
        if use_kafka:
            await _process_direct_persistent_kafka(
                files, results, meta_store, request, user_id
            )
        else:
            _process_direct_persistent_sync(files, store, results, meta_store)
    else:
        _process_direct_ephemeral(files, store, results, session_id, session_manager)


# ------------------------------------------------------------------
# Direct upload — persistent path (KAFKA — async)
# ------------------------------------------------------------------

async def _process_direct_persistent_kafka(
    files:      List[UploadFile],
    results:    dict,
    meta_store,
    request:    Request,
    user_id:    str,
) -> None:
    """
    Kafka path: save files to disk, dedup, publish DocUploadedEvent
    for each new file. Indexing happens asynchronously in the consumer.
    """
    import asyncio
    from backend.kafka.events import DocUploadedEvent
    from backend.kafka.config import TOPIC_DOC_UPLOADED

    producer = _get_kafka_producer(request)
    ingestion_store = _get_ingestion_store(request)
    indexed_hashes: set = meta_store.get_indexed_hashes() if meta_store else set()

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

        # Build Kafka event
        event = DocUploadedEvent(
            user_id=user_id,
            filename=file.filename,
            file_path=os.path.abspath(save_path),
            file_hash=file_hash,
            is_persistent=True,
            content_type=ext,
        )

        # Publish to Kafka
        try:
            import asyncio
            await producer.send(
                    TOPIC_DOC_UPLOADED,
                    value=event.model_dump_json().encode("utf-8"),
                    key=user_id.encode("utf-8"),
                
                )
            

            results["queued"].append(file.filename)
            results["event_ids"].append(event.event_id)
            indexed_hashes.add(file_hash)

            # Track status in MongoDB
            if ingestion_store:
                try:
                    ingestion_store.create_event(
                        event_id=event.event_id,
                        user_id=user_id,
                        filename=file.filename,
                        file_hash=file_hash,
                    )
                except Exception:
                    pass  # non-fatal

            print(
                f"[UploadRoutes] Queued for Kafka indexing: {file.filename} "
                f"(event_id={event.event_id[:8]}...)"
            )

        except Exception as e:
            results["failed"].append({
                "file":   file.filename,
                "reason": f"Kafka publish failed: {type(e).__name__}: {e}",
            })
            # Don't delete the file — it might be recoverable


# ------------------------------------------------------------------
# Direct upload — persistent path (SYNC — fallback when no Kafka)
# ------------------------------------------------------------------

def _process_direct_persistent_sync(
    files:      List[UploadFile],
    store:      DocumentStore,
    results:    dict,
    meta_store,
) -> None:
    """
    Synchronous fallback: identical to the original behaviour.
    Used when Kafka is unavailable.
    """
    indexed_hashes: set = meta_store.get_indexed_hashes() if meta_store else set()

    all_new_docs = []
    new_entries = []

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
                "file": file.filename,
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
                    "file": file.filename,
                    "reason": "No extractable text found in file.",
                })
                os.remove(save_path)
                continue

            all_new_docs.extend(docs)
            new_entries.append({"filename": file.filename, "hash": file_hash})
            results["indexed"].append(file.filename)
            indexed_hashes.add(file_hash)

        except (UnsupportedFileTypeError, FileLoadError) as e:
            results["failed"].append({"file": file.filename, "reason": str(e)})
            if os.path.exists(save_path):
                os.remove(save_path)
        except Exception as e:
            results["failed"].append({
                "file": file.filename,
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
        for entry in new_entries:
            if entry["filename"] in results["indexed"]:
                results["indexed"].remove(entry["filename"])
            results["failed"].append({
                "file": entry["filename"],
                "reason": f"Indexing failed: {type(e).__name__}: {e}",
            })


# ------------------------------------------------------------------
# Direct upload — ephemeral path (UNCHANGED)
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
    existing_names: set = set(
        session_manager.get_filenames(session_id)
        if session_manager and session_id
        else []
    )

    all_new_docs = []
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
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                shutil.copyfileobj(file.file, tmp)
                tmp_path = tmp.name

            docs = load_file(tmp_path)
            if not docs:
                results["failed"].append({
                    "file": file.filename,
                    "reason": "No extractable text found in file.",
                })
                continue

            for doc in docs:
                doc.metadata["source"] = file.filename

            all_new_docs.extend(docs)
            newly_indexed.append(file.filename)
            results["indexed"].append(file.filename)
            existing_names.add(file.filename)

        except (UnsupportedFileTypeError, FileLoadError) as e:
            results["failed"].append({"file": file.filename, "reason": str(e)})
        except Exception as e:
            results["failed"].append({
                "file": file.filename,
                "reason": f"Unexpected error: {type(e).__name__}: {e}",
            })
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if not all_new_docs:
        return

    try:
        if store.vector_store is None:
            store.build_indexes(all_new_docs)
        else:
            store.add_documents(all_new_docs)

        if session_manager and session_id and newly_indexed:
            session_manager.add_filenames(session_id, newly_indexed)

    except Exception as e:
        for name in newly_indexed:
            if name in results["indexed"]:
                results["indexed"].remove(name)
            results["failed"].append({
                "file": name,
                "reason": f"Indexing failed: {type(e).__name__}: {e}",
            })


# ------------------------------------------------------------------
# ZIP upload handler
# ------------------------------------------------------------------

async def _handle_zip_upload(
    zip_file:        UploadFile,
    store:           DocumentStore,
    results:         dict,
    is_persistent:   bool,
    session_id:      Optional[str],
    meta_store,
    session_manager,
    use_kafka:       bool = False,
    request:         Request = None,
    user_id:         str = "",
) -> None:
    """
    Saves the ZIP to a temp file, extracts it to a TemporaryDirectory,
    then delegates per-file processing.
    """
    zip_filename = zip_file.filename
    tmp_zip_path = None

    try:
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            shutil.copyfileobj(zip_file.file, tmp)
            tmp_zip_path = tmp.name

        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                with zipfile.ZipFile(tmp_zip_path, "r") as zf:
                    zf.extractall(tmp_dir)
            except zipfile.BadZipFile:
                results["failed"].append({
                    "file": zip_filename,
                    "reason": "Invalid or corrupted ZIP file.",
                })
                return

            if is_persistent:
                if use_kafka:
                    await _process_zip_persistent_kafka(
                        tmp_dir, zip_filename, results,
                        meta_store, request, user_id
                    )
                else:
                    _process_zip_persistent_sync(
                        tmp_dir, zip_filename, store, results, meta_store
                    )
            else:
                _process_zip_ephemeral(
                    tmp_dir, zip_filename, store, results,
                    session_id, session_manager
                )
    finally:
        if tmp_zip_path and os.path.exists(tmp_zip_path):
            os.unlink(tmp_zip_path)


# ------------------------------------------------------------------
# ZIP content processor — persistent path (KAFKA)
# ------------------------------------------------------------------

async def _process_zip_persistent_kafka(
    tmp_dir:      str,
    zip_filename: str,
    results:      dict,
    meta_store,
    request:      Request,
    user_id:      str,
) -> None:
    """
    Kafka ZIP path: extract files, save individually to UPLOAD_DIR,
    dedup, publish DocUploadedEvent per file.
    """

    from backend.kafka.events import DocUploadedEvent
    from backend.kafka.config import TOPIC_DOC_UPLOADED

    producer = _get_kafka_producer(request)
    ingestion_store = _get_ingestion_store(request)
    indexed_hashes: set = meta_store.get_indexed_hashes() if meta_store else set()

    for root, dirs, files in os.walk(tmp_dir):
        dirs.sort()
        files.sort()

        for filename in files:
            abs_path = os.path.join(root, filename)
            rel_path = os.path.relpath(abs_path, tmp_dir)
            display_name = rel_path.replace("\\", "/")
            ext = os.path.splitext(filename)[1].lower()

            if ext == ".zip":
                results["skipped_unsupported"].append(
                    f"{display_name} (nested ZIP)"
                )
                continue

            if ext not in SUPPORTED_EXTENSIONS:
                results["skipped_unsupported"].append(display_name)
                continue

            try:
                file_hash = compute_file_hash(abs_path)
            except Exception as e:
                results["failed"].append({
                    "file": display_name,
                    "reason": f"Could not hash file: {e}",
                })
                continue

            if file_hash in indexed_hashes:
                results["skipped_duplicates"].append(display_name)
                continue

            # Copy file to UPLOAD_DIR for the consumer to access
            dest_path = os.path.join(UPLOAD_DIR, filename)
            try:
                shutil.copy2(abs_path, dest_path)
            except Exception as e:
                results["failed"].append({
                    "file": display_name,
                    "reason": f"Could not copy file: {e}",
                })
                continue

            event = DocUploadedEvent(
                user_id=user_id,
                filename=display_name,
                file_path=os.path.abspath(dest_path),
                file_hash=file_hash,
                is_persistent=True,
                content_type=ext,
            )

            try:
                await producer.send(
                    TOPIC_DOC_UPLOADED,
                    value=event.model_dump_json().encode("utf-8"),
                    key=user_id.encode("utf-8"),
                    )
                

                results["queued"].append(display_name)
                results["event_ids"].append(event.event_id)
                indexed_hashes.add(file_hash)

                if ingestion_store:
                    try:
                        ingestion_store.create_event(
                            event_id=event.event_id,
                            user_id=user_id,
                            filename=display_name,
                            file_hash=file_hash,
                        )
                    except Exception:
                        pass

            except Exception as e:
                results["failed"].append({
                    "file": display_name,
                    "reason": f"Kafka publish failed: {type(e).__name__}: {e}",
                })


# ------------------------------------------------------------------
# ZIP content processor — persistent path (SYNC fallback)
# ------------------------------------------------------------------

def _process_zip_persistent_sync(
    tmp_dir:      str,
    zip_filename: str,
    store:        DocumentStore,
    results:      dict,
    meta_store,
) -> None:
    """Synchronous ZIP persistent path — unchanged from original."""
    indexed_hashes: set = meta_store.get_indexed_hashes() if meta_store else set()

    all_new_docs = []
    newly_indexed = []
    name_to_hash: dict = {}

    for root, dirs, files in os.walk(tmp_dir):
        dirs.sort()
        files.sort()

        for filename in files:
            abs_path = os.path.join(root, filename)
            rel_path = os.path.relpath(abs_path, tmp_dir)
            display_name = rel_path.replace("\\", "/")
            ext = os.path.splitext(filename)[1].lower()

            if ext == ".zip":
                results["skipped_unsupported"].append(
                    f"{display_name} (nested ZIP)"
                )
                continue

            if ext not in SUPPORTED_EXTENSIONS:
                results["skipped_unsupported"].append(display_name)
                continue

            try:
                file_hash = compute_file_hash(abs_path)
            except Exception as e:
                results["failed"].append({
                    "file": display_name,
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
                        "file": display_name,
                        "reason": "No extractable text found in file.",
                    })
                    continue

                for doc in docs:
                    doc.metadata["source"] = display_name

                all_new_docs.extend(docs)
                newly_indexed.append(display_name)
                indexed_hashes.add(file_hash)
                name_to_hash[display_name] = file_hash

            except UnsupportedFileTypeError:
                results["skipped_unsupported"].append(display_name)
            except FileLoadError as e:
                results["failed"].append({
                    "file": display_name, "reason": e.reason
                })
            except Exception as e:
                results["failed"].append({
                    "file": display_name,
                    "reason": f"Unexpected error: {type(e).__name__}: {e}",
                })

    if not all_new_docs:
        if not results["failed"] and not results["skipped_unsupported"]:
            results["failed"].append({
                "file": zip_filename,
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
                "file": name,
                "reason": f"Indexing failed: {type(e).__name__}: {e}",
            })


# ------------------------------------------------------------------
# ZIP content processor — ephemeral path (UNCHANGED)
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
    existing_names: set = set(
        session_manager.get_filenames(session_id)
        if session_manager and session_id
        else []
    )

    all_new_docs = []
    newly_indexed = []

    for root, dirs, files in os.walk(tmp_dir):
        dirs.sort()
        files.sort()

        for filename in files:
            abs_path = os.path.join(root, filename)
            rel_path = os.path.relpath(abs_path, tmp_dir)
            display_name = rel_path.replace("\\", "/")
            ext = os.path.splitext(filename)[1].lower()

            if ext == ".zip":
                results["skipped_unsupported"].append(
                    f"{display_name} (nested ZIP)"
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
                        "file": display_name,
                        "reason": "No extractable text found in file.",
                    })
                    continue

                for doc in docs:
                    doc.metadata["source"] = display_name

                all_new_docs.extend(docs)
                newly_indexed.append(display_name)
                existing_names.add(display_name)

            except UnsupportedFileTypeError:
                results["skipped_unsupported"].append(display_name)
            except FileLoadError as e:
                results["failed"].append({
                    "file": display_name, "reason": e.reason
                })
            except Exception as e:
                results["failed"].append({
                    "file": display_name,
                    "reason": f"Unexpected error: {type(e).__name__}: {e}",
                })

    if not all_new_docs:
        if not results["failed"] and not results["skipped_unsupported"]:
            results["failed"].append({
                "file": zip_filename,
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
                "file": name,
                "reason": f"Indexing failed: {type(e).__name__}: {e}",
            })
