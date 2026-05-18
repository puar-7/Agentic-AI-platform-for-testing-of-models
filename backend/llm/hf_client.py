"""
backend/llm/hf_client.py

LLM provider factory with caching.

Supported providers (selected via LLM_PROVIDER env var):
    "llama"   — HuggingFace Serverless Inference API (requires internet)
    "sarvam"  — Sarvam API (cloud, requires SARVAM_API_KEY)
    "ollama"  — Local Ollama instance (offline capable)
    "vllm"    — Self-hosted vLLM server (GPU, OpenAI-compatible API)  ← NEW

vLLM integration notes:
    vLLM exposes an OpenAI-compatible /v1/chat/completions endpoint.
    LangChain's ChatOpenAI class works out of the box — no custom
    wrapper needed.  The API key is set to "dummy" because vLLM does
    not require authentication by default (pass a real key if you
    configured --api-key on the vLLM server).

    Environment variables:
        VLLM_BASE_URL  — e.g. http://192.168.1.50:8000/v1
                         (your guide's GPU machine IP)
        VLLM_MODEL     — model name loaded in vLLM
                         (must match --model arg on server)

    The vLLM server runs on the GPU machine only.  On machines without
    a GPU (your laptop), keep LLM_PROVIDER=ollama or sarvam.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------------
# Model registry
#
# Each entry maps a provider name to the config needed to serve it.
# "source" tells the factory which backend to use:
#   "hf"     → HuggingFace Serverless Inference API (requires internet)
#   "sarvam" → Sarvam API (cloud)
#   "ollama" → Local Ollama instance (offline capable)
#   "vllm"   → Self-hosted vLLM server (GPU)
#
# LLM_PROVIDER env var selects the active provider.
# Default is "llama" (HF) for local development where a HF token exists.
# Docker deployments set LLM_PROVIDER=ollama to use Ollama.
# GPU deployments set LLM_PROVIDER=vllm to use vLLM.
# ------------------------------------------------------------------
_MODEL_REGISTRY = {
    "llama": {
        "source":  "hf",
        "repo_id": "meta-llama/Meta-Llama-3-8B-Instruct",
        "display": "Llama 3 8B Instruct (HuggingFace Serverless)",
    },
    "sarvam": {
        "source":  "sarvam",
        "repo_id": "sarvam-m",
        "display": "Sarvam (sarvam-m via Sarvam API)",
    },
    "ollama": {
        "source":  "ollama",
        "repo_id": "llama3.2:3b",
        "display": "Ollama local (model set by OLLAMA_MODEL env var)",
    },
    # ── NEW: vLLM provider ────────────────────────────────────
    "vllm": {
        "source":  "vllm",
        "repo_id": "meta-llama/Meta-Llama-3-8B-Instruct",
        "display": "vLLM self-hosted GPU inference",
    },
}

_VALID_PROVIDERS = set(_MODEL_REGISTRY.keys())


# ------------------------------------------------------------------
# Backend: HuggingFace Serverless Inference
# ------------------------------------------------------------------

def _create_hf_chat(repo_id: str, temperature: float, max_new_tokens: int):
    """
    Instantiates a model via HuggingFace Serverless Inference API.
    Requires HUGGINGFACEHUB_API_TOKEN in environment.
    Not available in offline/Docker deployment.
    """
    from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token:
        raise EnvironmentError(
            "HUGGINGFACEHUB_API_TOKEN not found in .env."
        )

    endpoint_llm = HuggingFaceEndpoint(
        repo_id=repo_id,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        huggingfacehub_api_token=hf_token,
    )

    return ChatHuggingFace(llm=endpoint_llm)


# ------------------------------------------------------------------
# Backend: Ollama (local, offline-capable)
# ------------------------------------------------------------------

def _create_ollama_chat(repo_id: str, temperature: float, max_new_tokens: int):
    """
    Instantiates a model via a locally running Ollama instance.

    The model served is determined by (in order of priority):
        1. OLLAMA_MODEL env var  — e.g. "llama3.2:3b"
        2. repo_id from registry — defaults to "llama3.2:3b"
    """
    from langchain_ollama import ChatOllama

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    effective_model = os.getenv("OLLAMA_MODEL", repo_id)

    print(
        f"[LLM Factory] Ollama — base_url={base_url}  "
        f"model={effective_model}"
    )

    return ChatOllama(
        model=effective_model,
        base_url=base_url,
        temperature=temperature,
        num_predict=max_new_tokens,
    )


# ------------------------------------------------------------------
# Backend: Sarvam API
# ------------------------------------------------------------------

def _create_sarvam_chat(repo_id: str, temperature: float, max_new_tokens: int):
    """
    Instantiates a model via the Sarvam API (OpenAI-compatible).

    The model served is determined by (in order of priority):
        1. SARVAM_MODEL env var  — e.g. "sarvam-1" or "sarvam-m"
        2. repo_id from registry — defaults to "sarvam-m"
    """
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ImportError(
            "langchain-openai is required for Sarvam backend. "
            "Run: pip install langchain-openai"
        )

    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "SARVAM_API_KEY not found in .env."
        )

    effective_model = os.getenv("SARVAM_MODEL", repo_id)
    base_url        = "https://api.sarvam.ai/v1"

    print(
        f"[LLM Factory] Sarvam — base_url={base_url}  "
        f"model={effective_model}"
    )

    return ChatOpenAI(
        model=effective_model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_new_tokens,
    )


# ------------------------------------------------------------------
# Backend: vLLM (self-hosted GPU, OpenAI-compatible API)
# ------------------------------------------------------------------

def _create_vllm_chat(repo_id: str, temperature: float, max_new_tokens: int):
    """
    Instantiates a model via a self-hosted vLLM inference server.

    vLLM exposes an OpenAI-compatible /v1/chat/completions endpoint,
    so we reuse LangChain's ChatOpenAI class — no custom wrapper needed.

    The model served is determined by (in order of priority):
        1. VLLM_MODEL env var    — must match the --model arg on the
                                   vLLM server exactly
        2. repo_id from registry — defaults to Meta-Llama-3-8B-Instruct

    Environment variables:
        VLLM_BASE_URL — full URL including /v1 suffix
                        e.g. http://192.168.1.50:8000/v1
        VLLM_MODEL    — model identifier loaded on the server
        VLLM_API_KEY  — optional, only if --api-key was set on server
    """
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ImportError(
            "langchain-openai is required for vLLM backend. "
            "Run: pip install langchain-openai"
        )

    base_url = os.getenv(
        "VLLM_BASE_URL",
        "http://localhost:8100/v1",
    )
    effective_model = os.getenv("VLLM_MODEL", repo_id)
    api_key         = os.getenv("VLLM_API_KEY", "dummy")

    print(
        f"[LLM Factory] vLLM — base_url={base_url}  "
        f"model={effective_model}"
    )

    return ChatOpenAI(
        model=effective_model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_new_tokens,
    )


# ------------------------------------------------------------------
# Internal dispatcher
# ------------------------------------------------------------------

def _create_llm(provider: str, temperature: float, max_new_tokens: int):
    config = _MODEL_REGISTRY[provider]
    source = config["source"]

    if source == "hf":
        return _create_hf_chat(config["repo_id"], temperature, max_new_tokens)

    if source == "sarvam":
        return _create_sarvam_chat(config["repo_id"], temperature, max_new_tokens)

    if source == "ollama":
        return _create_ollama_chat(config["repo_id"], temperature, max_new_tokens)

    if source == "vllm":
        return _create_vllm_chat(config["repo_id"], temperature, max_new_tokens)

    raise ValueError(
        f"Unknown source '{source}' in registry for provider '{provider}'."
    )


# ------------------------------------------------------------------
# LLM instance cache
#
# LangChain LLM clients (ChatOllama, ChatHuggingFace, ChatOpenAI) are
# stateless for inference — they hold connection config but no
# per-request state. Caching them avoids re-creating expensive client
# objects when multiple users select the same model.
# ------------------------------------------------------------------
_llm_cache: dict = {}


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

def get_llm(
    provider: str = None,
    temperature: float = 0.2,
    max_new_tokens: int = 1500,
):
    """
    Returns an LLM client, creating it on first call and caching for reuse.

    Args:
        provider:       LLM provider name ("llama", "sarvam", "ollama", "vllm").
                        If None, reads from LLM_PROVIDER env var.
                        This parameter enables per-request model selection
                        for multi-user chat.
        temperature:    Sampling temperature.
        max_new_tokens: Maximum new tokens to generate.

    Returns:
        A LangChain chat model instance.

    Backward compatibility:
        Calling get_llm() with no arguments behaves identically to the
        original implementation. The provider parameter is additive.
    """
    if provider is None:
        provider = os.getenv("LLM_PROVIDER", "llama").lower().strip()
    else:
        provider = provider.lower().strip()

    if provider not in _VALID_PROVIDERS:
        raise ValueError(
            f"[LLM Factory] Unknown provider='{provider}'. "
            f"Valid options: {sorted(_VALID_PROVIDERS)}"
        )

    # Check cache first
    cache_key = f"{provider}:{temperature}:{max_new_tokens}"
    if cache_key in _llm_cache:
        return _llm_cache[cache_key]

    # Create and cache
    try:
        print(
            f"[LLM Factory] Loading "
            f"{_MODEL_REGISTRY[provider]['display']}..."
        )
        llm = _create_llm(provider, temperature, max_new_tokens)
        _llm_cache[cache_key] = llm
        return llm

    except Exception as e:
        if provider == "llama":
            raise   # no further fallback from the default
        print(
            f"\n[LLM Factory] WARNING: '{provider}' unavailable — "
            f"falling back to Llama 3.\n"
            f"  Reason: {type(e).__name__}: {e}\n"
        )
        llm = _create_llm("llama", temperature, max_new_tokens)
        _llm_cache[cache_key] = llm
        return llm