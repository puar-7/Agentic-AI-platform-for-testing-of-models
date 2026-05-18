"""
backend/api/model_routes.py

Exposes the list of available LLM providers to the frontend.

The React frontend uses this to populate a model selection dropdown.
Each model entry includes whether it's likely available (has required
API keys configured) so the UI can disable unavailable options.

Endpoints:
    GET /models — list all registered LLM providers
"""

import os
from typing import List

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class ModelInfo(BaseModel):
    id: str
    display_name: str
    available: bool
    description: str = ""


class ModelListResponse(BaseModel):
    models: List[ModelInfo]


@router.get("/models", response_model=ModelListResponse)
def list_models():
    """
    Return all registered LLM providers with availability status.

    Availability is determined by checking whether required API keys
    and environment variables are configured. This does not verify
    actual connectivity — it only checks configuration.
    """
    models = []

    # Llama (HuggingFace Serverless)
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip()
    models.append(ModelInfo(
        id="llama",
        display_name="Llama 3 8B Instruct",
        available=bool(hf_token),
        description="Meta Llama 3 via HuggingFace Serverless Inference API",
    ))

    # Sarvam
    sarvam_key = os.getenv("SARVAM_API_KEY", "").strip()
    sarvam_model = os.getenv("SARVAM_MODEL", "sarvam-m")
    models.append(ModelInfo(
        id="sarvam",
        display_name=f"Sarvam ({sarvam_model})",
        available=bool(sarvam_key),
        description="Sarvam AI model via Sarvam API",
    ))

    # Ollama (local)
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    # Ollama is considered available if the env var is configured
    # OR if the LLM_PROVIDER is set to ollama (default local setup)
    ollama_configured = (
        os.getenv("OLLAMA_BASE_URL", "").strip() != ""
        or os.getenv("LLM_PROVIDER", "").lower().strip() == "ollama"
    )
    models.append(ModelInfo(
        id="ollama",
        display_name=f"Ollama Local ({ollama_model})",
        available=ollama_configured,
        description="Local Ollama instance (offline capable)",
    ))

    # vLLM (self-hosted GPU inference, OpenAI-compatible API)
    vllm_url = os.getenv("VLLM_BASE_URL", "").strip()
    vllm_model = os.getenv("VLLM_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
    vllm_configured = (
        bool(vllm_url)
        or os.getenv("LLM_PROVIDER", "").lower().strip() == "vllm"
    )
    models.append(ModelInfo(
        id="vllm",
        display_name=f"vLLM ({vllm_model})",
        available=vllm_configured,
        description="Self-hosted vLLM GPU inference server (OpenAI-compatible)",
    ))

    return ModelListResponse(models=models)