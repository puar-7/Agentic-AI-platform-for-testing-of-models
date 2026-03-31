"""
scripts/download_embedding_model.py

Pre-downloads the sentence-transformers embedding model used by DocumentStore
into the directory pointed at by HF_HOME. This script is run as a RUN step
in the backend Dockerfile so the model is baked into the image and never
fetched at server startup.

Usage (in Dockerfile):
    ENV HF_HOME=/app/.cache/huggingface
    RUN python scripts/download_embedding_model.py

Usage (local):
    HF_HOME=/some/path python scripts/download_embedding_model.py
"""

import os
import sys

# ---------------------------------------------------------------
# Resolve cache directory.
# Mirrors what DocumentStore.__init__() uses at runtime so that
# the baked cache is found without any extra config.
# ---------------------------------------------------------------
cache_dir = os.environ.get("HF_HOME", "/app/.cache/huggingface")
os.makedirs(cache_dir, exist_ok=True)

# Tell HuggingFace libraries to use this directory
os.environ["HF_HOME"]            = cache_dir
os.environ["TRANSFORMERS_CACHE"] = cache_dir
os.environ["SENTENCE_TRANSFORMERS_HOME"] = cache_dir

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print(f"[download_embedding_model] Cache directory : {cache_dir}")
print(f"[download_embedding_model] Downloading     : {MODEL_NAME}")
print("[download_embedding_model] This may take a minute on first run (~90 MB)...")

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        cache_folder=cache_dir,
    )

    # Run a trivial encode to confirm the model loaded end-to-end
    _ = embeddings.embed_query("test")

    print(f"[download_embedding_model] Done. Model cached at: {cache_dir}")

except Exception as e:
    print(f"[download_embedding_model] ERROR: {type(e).__name__}: {e}")
    sys.exit(1)