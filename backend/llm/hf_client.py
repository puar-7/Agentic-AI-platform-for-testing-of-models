import os
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------------
# Model registry
#
# Each entry maps a provider name to the config needed to serve it.
# "source" tells the factory which backend to use:
#   "hf"     → HuggingFace Serverless Inference API (requires internet)
#   "ollama" → Local Ollama instance (offline capable)
#
# LLM_PROVIDER env var selects the active provider.
# Default is "llama" (HF) for local development where a HF token exists.
# Docker deployments set LLM_PROVIDER=ollama to use Ollama.
# ------------------------------------------------------------------
_MODEL_REGISTRY = {
    "llama": {
        "source":  "hf",
        "repo_id": "meta-llama/Meta-Llama-3-8B-Instruct",
        "display": "Llama 3 8B Instruct (HuggingFace Serverless)",
    },
    "sarvam": {
        "source":  "sarvam",
        "repo_id": "sarvam-m",          # override via SARVAM_MODEL in .env
        "display": "Sarvam (sarvam-m via Sarvam API)",
    },
    "ollama": {
        "source":  "ollama",
        "repo_id": "llama3.2:3b",
        "display": "Ollama local (model set by OLLAMA_MODEL env var)",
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
        1. OLLAMA_MODEL env var  — runtime override, useful for switching
                                   models without code changes
        2. repo_id from registry — the default for this provider entry

    Connection target:
        OLLAMA_BASE_URL env var (default: http://localhost:11434)
        In Docker Compose this is set to http://ollama:11434

    Requires: pip install langchain-ollama
    """
    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        raise ImportError(
            "langchain-ollama is required for Ollama backend. "
            "Run: pip install langchain-ollama"
        )

    base_url        = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    effective_model = os.getenv("OLLAMA_MODEL", repo_id)

    print(
        f"[LLM Factory] Ollama — base_url={base_url}  "
        f"model={effective_model}"
    )

    return ChatOllama(
        model=effective_model,
        temperature=temperature,
        num_predict=max_new_tokens,
        base_url=base_url,
    )


def _create_sarvam_chat(repo_id: str, temperature: float, max_new_tokens: int):
    """
    Instantiates a Sarvam model via Sarvam's OpenAI-compatible API.
    Requires SARVAM_API_KEY in environment.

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
        provider:       LLM provider name ("llama", "sarvam", "ollama").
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