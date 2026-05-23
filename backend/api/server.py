"""
backend/api/server.py

Phase 1 multi-user change:
    Added a /jobs static file mount that serves files from
    backend/storage/shared_workspace/jobs/.

    The blackbox pipeline now writes LIME heatmaps and overlays into
    per-job subdirectories (jobs/{job_id}/outputs/heatmaps/...) instead
    of the shared global outputs directory.  The frontend fetches images
    via /jobs/{job_id}/outputs/heatmaps/... which this mount handles.

    The existing /outputs mount is kept for backward compatibility with
    any paths that may have been stored in the database from before the
    Phase 1 refactor.  New jobs only produce /jobs/... URLs.

    All other startup steps are unchanged.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# --- Existing route imports ---
from backend.api.chat_routes      import router as chat_router
from backend.api.workflow_routes  import router as workflow_router
from backend.api.upload_routes    import router as upload_router
from backend.api.clear_routes     import router as clear_router
from backend.api.report_routes    import router as report_router
from backend.api.plugin_routes    import router as plugin_router
from backend.api.analysis_routes  import router as analysis_router

# --- Auth / session / model routes ---
from backend.api.auth_routes             import router as auth_router
from backend.api.chat_session_routes     import router as chat_session_router
from backend.api.model_routes            import router as model_router
from backend.api.workflow_history_routes import router as workflow_history_router

# --- DB imports ---
from backend.db.mongo                   import MongoDB
from backend.db.plugin_store            import PluginStore
from backend.db.user_store              import UserStore
from backend.db.chat_store              import ChatStore
from backend.db.document_metadata_store import DocumentMetadataStore
from backend.db.analysis_store          import AnalysisStore
from backend.db.analysis_run_store      import AnalysisRunStore

# --- Service imports ---
from backend.services.document_store           import DocumentStore
from backend.services.session_document_store   import SessionDocumentStoreManager
from backend.nodes.chat.local_retriever_node   import LocalRetrieverNode
from backend.nodes.chat.chat_llm_node          import ChatLLMNode
from backend.llm.hf_client                    import get_llm
from backend.graph.unified_graph               import UnifiedGraph

from prometheus_fastapi_instrumentator import Instrumentator
import os
# --- Kafka imports ---
from backend.kafka.producer import start_producer, stop_producer, get_producer
from backend.kafka.health import check_kafka_health
from backend.kafka.config import KAFKA_ENABLED

from backend.db.ingestion_event_store import IngestionEventStore

INDEX_PATH = "backend/storage/index/index.pkl"

# Shared workspace directories
SHARED_WORKSPACE_DIR = os.path.abspath("./backend/storage/shared_workspace")

# Legacy global outputs directory (kept for backward compat)
SHARED_OUTPUTS_DIR   = os.path.join(SHARED_WORKSPACE_DIR, "outputs")

# Per-job outputs directory (Phase 1 — each job has its own sub-directory)
JOBS_DIR = os.path.join(SHARED_WORKSPACE_DIR, "jobs")

REPORTS_DIR = os.path.abspath("backend/storage/reports")

app = FastAPI(
    title="Agentic Framework Backend",
    version="0.2.0",
    description=(
        "Multi-user agentic AI framework with JWT auth, session management, "
        "and dynamic plugins."
    ),
)


# ------------------------------------------------------------------
# CORS
# ------------------------------------------------------------------
_cors_origins_env = os.getenv("CORS_ORIGINS", "").strip()
_cors_origins = (
    [o.strip() for o in _cors_origins_env.split(",") if o.strip()]
    if _cors_origins_env
    else [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8501",
    ]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------
# Prometheus metrics — auto-instruments all endpoints
# ------------------------------------------------------------------
Instrumentator().instrument(app).expose(app)
# ------------------------------------------------------------------
# Static file mounts
# ------------------------------------------------------------------

# Legacy mount — global outputs directory.
# Kept for any /outputs/... URLs stored in the DB before Phase 1.
os.makedirs(SHARED_OUTPUTS_DIR, exist_ok=True)
app.mount(
    "/outputs",
    StaticFiles(directory=SHARED_OUTPUTS_DIR, html=False),
    name="outputs",
)

# Phase 1 mount — per-job outputs.
# Each job writes to jobs/{job_id}/outputs/heatmaps/...
# The frontend fetches images via /jobs/{job_id}/outputs/heatmaps/...
os.makedirs(JOBS_DIR, exist_ok=True)
app.mount(
    "/jobs",
    StaticFiles(directory=JOBS_DIR, html=False),
    name="jobs",
)


# ------------------------------------------------------------------
# MongoDB connection
# ------------------------------------------------------------------
MONGO_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGO_DB  = os.getenv("MONGODB_DB",  "agentic_framework")

mongodb = MongoDB(uri=MONGO_URI, db_name=MONGO_DB)


# ------------------------------------------------------------------
# Non-fatal Ollama connectivity check (unchanged)
# ------------------------------------------------------------------

def _ping_ollama() -> None:
    provider = os.getenv("LLM_PROVIDER", "llama").lower().strip()

    if provider != "ollama":
        print(
            f"\n[LLM Config] Provider = '{provider}' "
            f"(connectivity check skipped for non-Ollama providers)\n"
        )
        return

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model    = os.getenv("OLLAMA_MODEL",    "llama3.2:3b")

    print(
        f"\n[LLM Config] ─────────────────────────────────────\n"
        f"  Provider        = {provider}\n"
        f"  Ollama base URL = {base_url}\n"
        f"  Model           = {model}\n"
        f"[LLM Config] ─────────────────────────────────────"
    )

    try:
        import httpx
        resp = httpx.get(f"{base_url}/api/tags", timeout=5.0)
        if resp.status_code == 200:
            print("[LLM Config] Ollama is reachable ✓\n")
        else:
            print(
                f"[LLM Config] WARNING: Ollama responded with "
                f"HTTP {resp.status_code}. Check Ollama logs.\n"
            )
    except Exception as e:
        print(
            f"[LLM Config] WARNING: Could not reach Ollama at {base_url}.\n"
            f"  Error: {type(e).__name__}: {e}\n"
            f"  The server will start anyway. Chat requests will fail until "
            f"Ollama is running and the model is loaded.\n"
        )


# ------------------------------------------------------------------
# Application lifecycle
# ------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():

    # Step 1 — Non-fatal LLM connectivity check
    _ping_ollama()

    # Step 2 — MongoDB
    mongodb.connect()
    app.state.mongodb  = mongodb
    app.state.mongo_db = mongodb.db

    # Step 3 — User store
    app.state.user_store = None
    if mongodb.db is not None:
        try:
            app.state.user_store = UserStore(mongodb.db)
            print("[UserStore] User registry initialised.")
        except Exception as exc:
            print(
                f"[UserStore] WARNING: Could not initialise user store: "
                f"{type(exc).__name__}: {exc}. "
                "Auth features will be unavailable this session."
            )

    # Step 4 — Chat store
    app.state.chat_store = None
    if mongodb.db is not None:
        try:
            app.state.chat_store = ChatStore(mongodb.db)
            print("[ChatStore] Chat session store initialised.")
        except Exception as exc:
            print(
                f"[ChatStore] WARNING: Could not initialise chat store: "
                f"{type(exc).__name__}: {exc}. "
                "Chat persistence will be unavailable this session."
            )

    # Step 5 — Plugin store
    plugin_store = None
    if mongodb.db is not None:
        try:
            plugin_store = PluginStore(mongodb.db)
            print("[PluginStore] Plugin registry initialised.")
        except Exception as exc:
            print(
                f"[PluginStore] WARNING: Could not initialise plugin store: "
                f"{type(exc).__name__}: {exc}. "
                "Plugin features will be unavailable this session."
            )

    app.state.plugin_store = plugin_store

    # Step 5b — Analysis module stores
    app.state.analysis_store = None
    app.state.analysis_run_store = None
    if mongodb.db is not None:
        try:
            app.state.analysis_store = AnalysisStore(mongodb.db)
            app.state.analysis_run_store = AnalysisRunStore(mongodb.db)
            print("[AnalysisStore] Analysis registry and run stores initialised.")
            
            # Sync in-memory registry to MongoDB
            import backend.analysis  # noqa: F401
            from backend.analysis.registry import AnalysisModuleRegistry
            for defn in AnalysisModuleRegistry.list_modules():
                app.state.analysis_store.upsert(defn)
        except Exception as exc:
            print(
                f"[AnalysisStore] WARNING: Could not initialise analysis stores: "
                f"{type(exc).__name__}: {exc}. "
                "Analysis features will be unavailable this session."
            )

    # Step 5c — Ingestion event store (Kafka document tracking)
    app.state.ingestion_event_store = None
    if mongodb.db is not None:
        try:
            app.state.ingestion_event_store = IngestionEventStore(mongodb.db)
            print("[IngestionEventStore] Ingestion tracking initialised.")
        except Exception as exc:
            print(
                f"[IngestionEventStore] WARNING: Could not initialise: "
                f"{type(exc).__name__}: {exc}. "
                "Upload status tracking will be unavailable."
            )
    # Step 6 — Document metadata store
    app.state.doc_metadata_store = None
    if mongodb.db is not None:
        try:
            app.state.doc_metadata_store = DocumentMetadataStore(mongodb.db)
            print("[DocMetadataStore] Global document metadata store initialised.")
        except Exception as exc:
            print(
                f"[DocMetadataStore] WARNING: Could not initialise metadata store: "
                f"{type(exc).__name__}: {exc}. "
                "Upload deduplication will be disabled this session."
            )

    # Step 7 — Global document store
    if os.path.exists(INDEX_PATH):
        print("[DocumentStore] Loading persisted index from disk...")
        store = DocumentStore.load(INDEX_PATH)
    else:
        print("[DocumentStore] No index found. Initialising empty store.")
        store = DocumentStore()

    app.state.document_store = store

    # Step 8 — Session document store manager
    app.state.session_doc_manager = SessionDocumentStoreManager()
    print("[SessionDocStore] Ephemeral session store manager initialised.")

    from backend.services.storage_factory import get_storage_backend
    try:
        app.state.storage = get_storage_backend()
        print(f"[Storage] Backend initialised: {type(app.state.storage).__name__}")
    except Exception as exc:
        print(
            f"[Storage] WARNING: Could not initialise storage backend: "
            f"{type(exc).__name__}: {exc}. "
            "Falling back to local filesystem."
        )
        from backend.services.local_storage_backend import LocalStorageBackend
        app.state.storage = LocalStorageBackend()


    # Step 9 — Nodes and graph
    retriever = LocalRetrieverNode(
        shared_document_store=store,
        session_doc_manager=app.state.session_doc_manager,
    )

    llm       = get_llm()
    chat_node = ChatLLMNode(llm)

    app.state.unified_graph = UnifiedGraph(
        retriever_node=retriever,
        chat_llm_node=chat_node,
        plugin_store=plugin_store,
    )

    # Step 10 — Ensure output directories exist
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(SHARED_OUTPUTS_DIR, exist_ok=True)
    os.makedirs(JOBS_DIR, exist_ok=True)

    # Step 11 — Kafka producer (async — must be awaited)
    app.state.kafka_producer = None
    if KAFKA_ENABLED:
        try:
            await start_producer()
            app.state.kafka_producer = get_producer()
            if app.state.kafka_producer:
                print("[Kafka] Producer started successfully.")
            else:
                print("[Kafka] Producer unavailable — events will not be published.")
        except Exception as exc:
            print(
                f"[Kafka] WARNING: Could not start producer: "
                f"{type(exc).__name__}: {exc}. "
                "System will continue without Kafka."
            )
    else:
        print("[Kafka] Disabled (KAFKA_ENABLED=false). Skipping producer startup.")

    # Startup summary
    print("\n" + "=" * 60)
    print("  Agentic Framework Backend — Startup Complete")
    print("=" * 60)
    print(f"  Unified Graph:        initialised")
    print(f"  Static /outputs:      {SHARED_OUTPUTS_DIR}  (legacy)")
    print(f"  Static /jobs:         {JOBS_DIR}  (Phase 1 per-job)")
    print(f"  Reports directory:    {REPORTS_DIR}")
    print(f"  User store:           {'active' if app.state.user_store else 'unavailable'}")
    print(f"  Chat store:           {'active' if app.state.chat_store else 'unavailable'}")
    print(f"  Plugin registry:      {'active' if plugin_store else 'unavailable'}")
    print(f"  Doc metadata store:   {'active' if app.state.doc_metadata_store else 'unavailable'}")
    print(f"  Session doc manager:  active")
    print(f"  Kafka producer:       {'active' if app.state.kafka_producer else 'unavailable'}")
    print(f"  Ingestion tracking:   {'active' if app.state.ingestion_event_store else 'unavailable'}")
    print(f"  CORS origins:         {_cors_origins}")
    print("=" * 60 + "\n")


# ------------------------------------------------------------------
# Register routes
# ------------------------------------------------------------------

# Auth
app.include_router(auth_router,              prefix="/auth",     tags=["Auth"])

# Models
app.include_router(model_router,                                 tags=["Models"])

# Chat
app.include_router(chat_router,              prefix="/chat",     tags=["Chat"])
app.include_router(chat_session_router,      prefix="/chat",     tags=["Chat Sessions"])

# Documents
app.include_router(upload_router,                                tags=["Documents"])
app.include_router(clear_router,                                 tags=["Documents"])

# Workflow
app.include_router(workflow_router,          prefix="/workflow",  tags=["Workflow"])
app.include_router(workflow_history_router,  prefix="/workflow",  tags=["Workflow History"])

# Reports + Plugins + Analysis
app.include_router(report_router,                                tags=["Reports"])
app.include_router(plugin_router,                                tags=["Plugins"])
app.include_router(analysis_router,          prefix="/analysis", tags=["Analysis"])


@app.on_event("shutdown")
def shutdown_event():
        # Kafka producer shutdown
        if KAFKA_ENABLED and get_producer() is not None:
            import asyncio
            try:
                loop = asyncio.get_event_loop()
                loop.run_until_complete(stop_producer())
                print("[Kafka] Producer stopped.")
            except Exception as exc:
                print(f"[Kafka] Producer shutdown error: {exc}")

        mongodb.close()


@app.get("/health")
def health_check():
        session_doc_manager = getattr(app.state, "session_doc_manager", None)
        return {
            "status":                "ok",
            "user_store":            app.state.user_store is not None,
            "chat_store":            app.state.chat_store is not None,
            "plugin_registry":       app.state.plugin_store is not None,
            "storage_backend":       type(app.state.storage).__name__,
            "doc_metadata_store":    app.state.doc_metadata_store is not None,
            "active_session_stores": (
                session_doc_manager.active_count()
                if session_doc_manager
                else 0
            ),
            "kafka_producer":        getattr(app.state, "kafka_producer", None) is not None,
            "kafka_enabled":         KAFKA_ENABLED,
            "ingestion_tracking":    getattr(app.state, "ingestion_event_store", None) is not None,
        }
