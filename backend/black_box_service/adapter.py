# backend/black_box_service/adapter.py
#
# Phase 1 multi-user changes:
#   - run_blackbox_build() accepts a job_id parameter, forwarded to
#     harvest_results() so image URLs are scoped to the job's workspace.
#   - harvest_results() produces /jobs/{job_id}/outputs/... URLs instead
#     of /outputs/... so the frontend reads images from the per-job static
#     mount rather than a shared global directory.
#   - WORKSPACE_DIR constant removed — callers always pass workspace_dir
#     explicitly.
#   - safe_workspace(), SafeMetadataGenerator, load_metrics(), and
#     run_blackbox_inference() are otherwise unchanged.

import os
import sys
import json
from contextlib import contextmanager

# ---------------------------------------------------------
# PATH HACK — makes black_box_core importable
# ---------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
core_dir = os.path.abspath(os.path.join(current_dir, "..", "black_box_core"))

if core_dir not in sys.path:
    sys.path.insert(0, core_dir)

# ---------------------------------------------------------
# IMPORT BLACK BOX CODE
# ---------------------------------------------------------
import runner
from runner import Runner
from inference import Inference
from generate_metadata import MetadataGenerator


# ---------------------------------------------------------
# 1. CONTEXT MANAGER — Safe Working Directory
# ---------------------------------------------------------
@contextmanager
def safe_workspace(workspace_path: str):
    """
    Temporarily changes CWD so all relative paths inside black_box_core
    resolve correctly within the job's isolated workspace directory.

    IMPORTANT: os.chdir() is process-wide. This is safe ONLY because
    --concurrency=1 guarantees one Celery task runs at a time.
    Do NOT increase concurrency without completing Phase 2 first
    (replacing every relative path in black_box_core with explicit
    base_dir parameters).
    """
    original_cwd = os.getcwd()
    os.makedirs(workspace_path, exist_ok=True)
    os.chdir(workspace_path)
    try:
        yield
    finally:
        os.chdir(original_cwd)


# ---------------------------------------------------------
# 2. CLASS OVERRIDE — Fix Hardcoded Metadata Output Path
# ---------------------------------------------------------
class SafeMetadataGenerator(MetadataGenerator):
    """
    Overrides the hardcoded metadata output path in MetadataGenerator
    with a path relative to the current CWD (i.e. the job workspace)
    so metadata files land in jobs/{job_id}/metadata/ not a global dir.
    """
    def __init__(self, dataset_path: str, dataset_name: str):
        super().__init__(dataset_path, dataset_name)
        self.output_dir = os.path.abspath("./metadata")
        os.makedirs(self.output_dir, exist_ok=True)
        self.output_path = os.path.join(
            self.output_dir, f"{self.dataset_name}_metadata.pkl"
        )

# Inject our safe class so runner.py picks it up transparently
runner.MetadataGenerator = SafeMetadataGenerator


# ---------------------------------------------------------
# 3. IMAGE HARVESTING — job-scoped URLs
# ---------------------------------------------------------

def harvest_results(workspace_dir: str, job_id: str, n: int = 5) -> list:
    """
    Scans the job's outputs/heatmaps directory for completed LIME
    explanation image pairs (overlay + heatmap).

    Returns up to n dicts with URL paths scoped to /jobs/{job_id}/...
    so the frontend resolves them through the /jobs static mount on
    port 8000 rather than the old global /outputs mount.

    Both files must exist for a pair to be included — partial outputs
    (e.g. from a worker crash mid-LIME) are silently skipped.
    """
    overlay_dir = os.path.join(
        workspace_dir, "outputs", "heatmaps", "overlays"
    )
    heatmap_dir = os.path.join(
        workspace_dir, "outputs", "heatmaps", "heatmap_images"
    )

    if not os.path.exists(overlay_dir):
        return []

    pairs = []

    for fname in sorted(os.listdir(overlay_dir)):
        if not fname.endswith("_overlay.jpg"):
            continue

        stem = fname.replace("_overlay.jpg", "")
        heatmap_fname = f"{stem}_heatmap.jpg"
        heatmap_full  = os.path.join(heatmap_dir, heatmap_fname)

        # Only include pairs where BOTH files exist
        if not os.path.exists(heatmap_full):
            continue

        pairs.append({
            "image_id":    stem,
            # Job-scoped URL paths — served by the /jobs static mount
            "overlay_url": f"/jobs/{job_id}/outputs/heatmaps/overlays/{fname}",
            "heatmap_url": f"/jobs/{job_id}/outputs/heatmaps/heatmap_images/{heatmap_fname}",
        })

        if len(pairs) == n:
            break

    return pairs


# ---------------------------------------------------------
# 4. METRICS LOADER
# ---------------------------------------------------------

def load_metrics(
    workspace_dir: str,
    model_name: str,
    dataset_name: str,
    similarity: str,
) -> dict:
    """
    Reads the metrics JSON produced by the evaluation step.
    Returns an empty dict if the file does not exist yet.
    """
    metrics_file = os.path.join(
        workspace_dir,
        "outputs", "reports", "metric_reports",
        f"{model_name.lower()}_{dataset_name.lower()}_{similarity.lower()}_metrics.json"
    )
    if not os.path.exists(metrics_file):
        return {}
    with open(metrics_file, "r") as f:
        return json.load(f)


# ---------------------------------------------------------
# 5. BUILD — The Heavy Pipeline
# ---------------------------------------------------------

def run_blackbox_build(
    workspace_dir: str,
    dataset_name:  str = "CELEBA",
    model_name:    str = "RESNET",
    similarity:    str = "COSINE",
    explainer:     str = "LIME",
    job_id:        str = "",
) -> dict:
    """
    Runs the full black-box build pipeline synchronously inside an
    isolated per-job workspace.

    job_id is threaded through to harvest_results() so the returned
    image URLs correctly reference /jobs/{job_id}/outputs/...

    Called exclusively by the Celery task (run_blackbox_pipeline in
    tasks.py). Raises on any pipeline failure — Celery marks FAILURE.
    """
    print(
        f"[Adapter] Build starting — "
        f"dataset={dataset_name} model={model_name} "
        f"similarity={similarity} explainer={explainer} "
        f"workspace={workspace_dir}"
    )

    with safe_workspace(workspace_dir):
        pipeline_runner = Runner()

        # Bypass CLI prompts by injecting values directly
        pipeline_runner.dataset_name       = dataset_name
        pipeline_runner.model_name         = model_name
        pipeline_runner.similarity_measure = similarity
        pipeline_runner.explain_model      = explainer

        # THE HEAVY WORK — may take 10–30 minutes
        pipeline_runner.run()

    # Harvest outputs after CWD is restored to /app
    metrics = load_metrics(workspace_dir, model_name, dataset_name, similarity)
    images  = harvest_results(workspace_dir, job_id=job_id, n=5)

    print(
        f"[Adapter] Build completed — images_harvested={len(images)}"
    )

    return {
        "dataset_name": dataset_name,
        "model_name":   model_name,
        "similarity":   similarity,
        "explainer":    explainer,
        "metrics":      metrics,
        "images":       images,
    }


# ---------------------------------------------------------
# 6. INFERENCE
# ---------------------------------------------------------

def run_blackbox_inference(
    workspace_dir:    str,
    query_image_path: str,
    dataset_name:     str = "CELEBA",
    model_name:       str = "RESNET",
    similarity:       str = "COSINE",
) -> dict:
    """
    Runs face retrieval inference against the FAISS index built in
    the given job workspace.

    workspace_dir must point to a completed build's workspace so that
    embeddings/ and faiss_indexes/ sub-directories exist.
    """
    print(
        f"[Adapter] Starting inference — "
        f"dataset={dataset_name} model={model_name} "
        f"workspace={workspace_dir}"
    )

    with safe_workspace(workspace_dir):
        infer = Inference(
            dataset_name=dataset_name,
            model_name=model_name,
            similarity=similarity,
            top_k=5,
        )
        infer.load_system()
        results = infer.predict(query_image_path)

    return {
        "status":  "success",
        "matches": results,
    }