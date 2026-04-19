from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.api.chat_routes     import router as chat_router
from backend.api.workflow_routes import router as workflow_router
from backend.api.upload_routes   import router as upload_router
from backend.api.clear_routes    import router as clear_router
from backend.api.report_routes   import router as report_router
from backend.api.plugin_routes   import router as plugin_router   # NEW

from backend.db.mongo       import MongoDB
from backend.db.plugin_store import PluginStore                   # NEW

from backend.services.document_store    import DocumentStore
from backend.nodes.chat.local_retriever_node import LocalRetrieverNode
from backend.nodes.chat.chat_llm_node        import ChatLLMNode
from backend.llm.hf_client                  import get_llm
from backend.graph.unified_graph             import UnifiedGraph

import os

INDEX_PATH = "backend/storage/index/index.pkl"

SHARED_OUTPUTS_DIR = os.path.abspath(
    "./backend/storage/shared_workspace/outputs"
)
REPORTS_DIR = os.path.abspath("backend/storage/reports")

app = FastAPI(
    title="Agentic Framework Backend",
    version="0.1.0"
)

os.makedirs(SHARED_OUTPUTS_DIR, exist_ok=True)
app.mount(
    "/outputs",
    StaticFiles(directory=SHARED_OUTPUTS_DIR, html=False),
    name="outputs",
)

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
def startup_event():

    # Step 1 — Non-fatal LLM connectivity check
    _ping_ollama()

    # Step 2 — MongoDB
    mongodb.connect()
    app.state.mongodb = mongodb

    # Step 3 — Plugin store
    # PluginStore is created only when MongoDB connected successfully.
    # If the DB is unavailable, plugin_store is None and the server
    # starts anyway — chat and static-mode workflows still work.
    # WorkflowInputParserNode and PluginDispatcherNode both handle
    # plugin_store=None gracefully.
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

    # Expose via app.state so plugin_routes can access it
    app.state.plugin_store = plugin_store

    # Step 4 — Document store
    if os.path.exists(INDEX_PATH):
        print("Loading Document Store...")
        store = DocumentStore.load(INDEX_PATH)
    else:
        print("No index found. Initialising empty store.")
        store = DocumentStore()

    app.state.document_store = store

    # Step 5 — Nodes and graph
    # UnifiedGraph receives plugin_store so it can wire it into
    # WorkflowInputParserNode and PluginDispatcherNode at construction.
    retriever  = LocalRetrieverNode(store)
    llm        = get_llm()
    chat_node  = ChatLLMNode(llm)

    app.state.unified_graph = UnifiedGraph(
        retriever_node=retriever,
        chat_llm_node=chat_node,
        plugin_store=plugin_store,          # NEW
    )

    # Step 6 — Ensure reports directory exists
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print("Unified Graph initialised successfully.")
    print(f"Static outputs mounted from: {SHARED_OUTPUTS_DIR}")
    print(f"Reports directory ready:     {REPORTS_DIR}")
    print(
        f"Plugin registry:             "
        f"{'active' if plugin_store else 'unavailable (MongoDB not connected)'}\n"
    )


# ------------------------------------------------------------------
# Register routes
# ------------------------------------------------------------------
app.include_router(chat_router,     prefix="/chat",    tags=["Chat"])
app.include_router(workflow_router, prefix="/workflow", tags=["Workflow"])
app.include_router(upload_router,                       tags=["Documents"])
app.include_router(clear_router,                        tags=["Documents"])
app.include_router(report_router,                       tags=["Reports"])
app.include_router(plugin_router,                       tags=["Plugins"])   # NEW


@app.on_event("shutdown")
def shutdown_event():
    mongodb.close()


@app.get("/health")
def health_check():
    return {
        "status":         "ok",
        "plugin_registry": app.state.plugin_store is not None,
    }