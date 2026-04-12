from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.api.chat_routes import router as chat_router
from backend.api.workflow_routes import router as workflow_router
from backend.api.upload_routes import router as upload_router
from backend.api.clear_routes import router as clear_router
from backend.api.report_routes import router as report_router   # NEW
from backend.db.mongo import MongoDB

from backend.services.document_store import DocumentStore
from backend.nodes.chat.local_retriever_node import LocalRetrieverNode
from backend.nodes.chat.chat_llm_node import ChatLLMNode
from backend.llm.hf_client import get_llm
from backend.graph.unified_graph import UnifiedGraph
import os

INDEX_PATH = "backend/storage/index/index.pkl"

SHARED_OUTPUTS_DIR = os.path.abspath(
    "./backend/storage/shared_workspace/outputs"
)

# Reports directory — generated .docx files are stored here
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

# ------------------------------------------------------------------
# Connection config — read from environment.
# Defaults preserve existing local dev behaviour.
# Docker Compose overrides these via the .env file.
# ------------------------------------------------------------------
MONGO_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGO_DB  = os.getenv("MONGODB_DB",  "agentic_framework")

mongodb = MongoDB(uri=MONGO_URI, db_name=MONGO_DB)


# ------------------------------------------------------------------
# Non-fatal Ollama connectivity check
# ------------------------------------------------------------------

def _ping_ollama() -> None:
    """
    Checks whether Ollama is reachable at startup.

    This is informational only — a failure here does NOT crash the
    server. This replaces the previous validate_llm_providers() call
    which made a live inference API call and raised on failure.

    Only runs when LLM_PROVIDER=ollama (the Ollama-backed provider).
    Skipped for LLM_PROVIDER=llama (HuggingFace — checked lazily on
    first request, which is the original behaviour).
    """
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

    # Step 3 — Document store
    if os.path.exists(INDEX_PATH):
        print("Loading Document Store...")
        store = DocumentStore.load(INDEX_PATH)
    else:
        print("No index found. Initializing empty store.")
        store = DocumentStore()

    app.state.document_store = store

    # Step 4 — Nodes and graph
    retriever = LocalRetrieverNode(store)
    llm       = get_llm()
    chat_node = ChatLLMNode(llm)

    app.state.unified_graph = UnifiedGraph(
        retriever_node=retriever,
        chat_llm_node=chat_node,
    )

    # Step 5 — Ensure reports directory exists
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print("Unified Graph initialized successfully.")
    print(f"Static outputs mounted from: {SHARED_OUTPUTS_DIR}")
    print(f"Reports directory ready:     {REPORTS_DIR}\n")


# Register routes
app.include_router(chat_router,     prefix="/chat",    tags=["Chat"])
app.include_router(workflow_router, prefix="/workflow", tags=["Workflow"])
app.include_router(upload_router,                       tags=["Documents"])
app.include_router(clear_router,                        tags=["Documents"])
app.include_router(report_router,                       tags=["Reports"])   # NEW


@app.on_event("shutdown")
def shutdown_event():
    mongodb.close()


@app.get("/health")
def health_check():
    return {"status": "ok"}