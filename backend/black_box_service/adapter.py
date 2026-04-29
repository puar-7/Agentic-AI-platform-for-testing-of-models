# backend/black_box_service/adapter.py
#
# Service adapter — bridges the Celery task layer with black_box_core.
#
# DRDO XAI integration changes:
#   - Runner now uses path-based model_path + model_name fallback
#   - Runner uses explain_method instead of explain_model
#   - SafeMetadataGenerator updated for dict return format
#   - harvest_results supports LIME / SHAP / RISE output directories
#   - load_xai_metrics reads XAI evaluation reports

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
# 3. IMAGE HARVESTING — job-scoped URLs (multi-method)
# ---------------------------------------------------------

def harvest_results(workspace_dir: str, job_id: str, explainer: str = "LIME", n: int = 5) -> list:
    """
    Scans the job's outputs/heatmaps directory for completed
    explanation image pairs.

    Supports LIME, SHAP, and RISE output directories:
        LIME → outputs/heatmaps/
        SHAP → outputs/heatmaps_shap/
        RISE → outputs/heatmaps_rise/

    Returns up to n dicts with URL paths scoped to /jobs/{job_id}/...
    so the frontend resolves them through the /jobs static mount.
    """
    explainer_upper = explainer.upper()

    if explainer_upper == "LIME":
        heatmap_base = os.path.join(workspace_dir, "outputs", "heatmaps")
    elif explainer_upper == "SHAP":
        heatmap_base = os.path.join(workspace_dir, "outputs", "heatmaps_shap")
    elif explainer_upper == "RISE":
        heatmap_base = os.path.join(workspace_dir, "outputs", "heatmaps_rise")
    else:
        heatmap_base = os.path.join(workspace_dir, "outputs", "heatmaps")

    # LIME uses overlays + heatmap_images dirs
    # SHAP/RISE use only heatmap_images dir
    if explainer_upper == "LIME":
        overlay_dir = os.path.join(heatmap_base, "overlays")
        heatmap_dir = os.path.join(heatmap_base, "heatmap_images")

        if not os.path.exists(overlay_dir):
            return []

        pairs = []
        for fname in sorted(os.listdir(overlay_dir)):
            if not fname.endswith("_overlay.jpg"):
                continue

            stem = fname.replace("_overlay.jpg", "")
            heatmap_fname = f"{stem}_heatmap.jpg"
            heatmap_full = os.path.join(heatmap_dir, heatmap_fname)

            if not os.path.exists(heatmap_full):
                continue

            # Compute URL path relative component
            overlay_relpath = os.path.relpath(os.path.join(overlay_dir, fname), workspace_dir)
            heatmap_relpath = os.path.relpath(heatmap_full, workspace_dir)

            pairs.append({
                "image_id": stem,
                "overlay_url": f"/jobs/{job_id}/{overlay_relpath.replace(os.sep, '/')}",
                "heatmap_url": f"/jobs/{job_id}/{heatmap_relpath.replace(os.sep, '/')}",
            })

            if len(pairs) == n:
                break

        return pairs

    else:
        # SHAP / RISE — only heatmap images
        heatmap_dir = os.path.join(heatmap_base, "heatmap_images")

        if not os.path.exists(heatmap_dir):
            return []

        pairs = []
        for fname in sorted(os.listdir(heatmap_dir)):
            if not fname.endswith("_heatmap.jpg"):
                continue

            stem = fname.replace("_heatmap.jpg", "")

            heatmap_relpath = os.path.relpath(os.path.join(heatmap_dir, fname), workspace_dir)

            pairs.append({
                "image_id": stem,
                "heatmap_url": f"/jobs/{job_id}/{heatmap_relpath.replace(os.sep, '/')}",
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
# 4.5 XAI METRICS LOADER
# ---------------------------------------------------------

def load_xai_metrics(
    workspace_dir: str,
    model_name: str,
    dataset_name: str,
    explainer: str,
) -> dict:
    """
    Reads the XAI evaluation metrics JSON (faithfulness + localisation).
    Returns an empty dict if not available.
    """
    xai_file = os.path.join(
        workspace_dir,
        "outputs", "reports", "xai_reports",
        f"{model_name.lower()}_{dataset_name.lower()}_{explainer.lower()}_xai_metrics.json"
    )
    if not os.path.exists(xai_file):
        return {}
    with open(xai_file, "r") as f:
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

        # Inject values directly (bypass CLI prompts)
        pipeline_runner.dataset_name       = dataset_name
        pipeline_runner.model_name         = model_name
        pipeline_runner.similarity_measure = similarity
        pipeline_runner.explain_method     = explainer

        # P1-B FIX: Explicitly set dataset_path as a plain relative path
        # ("data/<dataset>") so runner.py's fallback does NOT fire.
        # After safe_workspace() calls os.chdir(workspace_dir), the job
        # workspace contains a "data" symlink → shared dataset directory.
        # Setting this here prevents DatasetLoader from prepending BASE_DATA_DIR
        # (from DATA_DIR env var), which would produce data/data/<dataset>.
        pipeline_runner.dataset_path = os.path.join("data", dataset_name.lower())

        # THE HEAVY WORK — may take 10–30 minutes
        pipeline_runner.run()

    # Harvest outputs after CWD is restored to /app
    metrics     = load_metrics(workspace_dir, model_name, dataset_name, similarity)
    xai_metrics = load_xai_metrics(workspace_dir, model_name, dataset_name, explainer)
    images      = harvest_results(workspace_dir, job_id=job_id, explainer=explainer, n=5)

    print(
        f"[Adapter] Build completed — images_harvested={len(images)}"
    )

    return {
        "dataset_name": dataset_name,
        "model_name":   model_name,
        "similarity":   similarity,
        "explainer":    explainer,
        "metrics":      metrics,
        "xai_metrics":  xai_metrics,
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