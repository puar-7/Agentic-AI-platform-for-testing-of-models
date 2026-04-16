# backend/black_box_service/adapter.py
#
# Pure pipeline orchestration layer.
#
# Changes from original version:
#   - JOBS_DIR, _jobs_dir(), _job_path(), write_job(), read_job() REMOVED.
#     Job status is now tracked by Celery + Redis, not JSON files on disk.
#
#   - run_blackbox_build() signature simplified: job_id parameter removed.
#     The function now just runs the pipeline and returns a result dict.
#     It raises on failure — the Celery task handles marking FAILURE state.
#
#   - harvest_results(), load_metrics(), safe_workspace(),
#     SafeMetadataGenerator, run_blackbox_inference() are UNCHANGED.

import os
import sys
import json
from contextlib import contextmanager

# ---------------------------------------------------------
# PATH HACK (Fixes internal "core" and "explainability" imports)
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
def safe_workspace(workspace_path):
    """
    Temporarily changes CWD so all relative paths inside the
    black_box_core code resolve correctly inside our workspace.

    IMPORTANT: os.chdir() is process-wide. This context manager is
    safe only when used in a single-threaded, single-task context.
    The Celery worker enforces --concurrency=1 to guarantee this.
    Do not use this in any async or multi-threaded context.
    """
    original_cwd = os.getcwd()
    os.makedirs(workspace_path, exist_ok=True)
    os.chdir(workspace_path)
    try:
        yield
    finally:
        os.chdir(original_cwd)


# ---------------------------------------------------------
# 2. CLASS OVERRIDE — Fix Hardcoded Output Path
# ---------------------------------------------------------
class SafeMetadataGenerator(MetadataGenerator):
    """
    Overrides the hardcoded metadata output path with a path
    relative to the current safe workspace.
    """
    def __init__(self, dataset_path, dataset_name):
        super().__init__(dataset_path, dataset_name)
        self.output_dir = os.path.abspath("./metadata")
        os.makedirs(self.output_dir, exist_ok=True)
        self.output_path = os.path.join(
            self.output_dir, f"{self.dataset_name}_metadata.pkl"
        )

# Inject our safe class so runner.py uses it transparently
runner.MetadataGenerator = SafeMetadataGenerator


# ---------------------------------------------------------
# 3. IMAGE HARVESTING
# ---------------------------------------------------------

def harvest_results(workspace_dir: str, n: int = 5) -> list:
    """
    Scans the outputs/heatmaps directory and returns up to n image pairs
    where BOTH the overlay AND the heatmap exist.

    Returns a list of dicts with URL paths (not OS paths) so the
    frontend can render them via the static file server on port 8000.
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
        heatmap_full = os.path.join(heatmap_dir, heatmap_fname)

        # Only include this image if BOTH files exist
        if not os.path.exists(heatmap_full):
            continue

        pairs.append({
            "image_id": stem,
            # URL paths served by port 8000's static mount at /outputs
            "overlay_url": f"/outputs/heatmaps/overlays/{fname}",
            "heatmap_url": f"/outputs/heatmaps/heatmap_images/{heatmap_fname}",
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
    Returns an empty dict if the file doesn't exist yet.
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
    dataset_name: str = "CELEBA",
    model_name: str = "RESNET",
    similarity: str = "COSINE",
    explainer: str = "LIME",
) -> dict:
    """
    Runs the full black-box build pipeline synchronously.

    Called by the Celery task (run_blackbox_pipeline in tasks.py).

    Pipeline steps (delegated to Runner.run()):
        1. Embedding extraction
        2. FAISS index build
        3. Metadata generation
        4. Retrieval evaluation
        5. Explainability (LIME / SHAP / RISE)

    Returns:
        dict with keys:
            dataset_name, model_name, similarity, explainer — config echo
            metrics  — dict loaded from JSON report (empty if not generated)
            images   — list of {image_id, overlay_url, heatmap_url}

    Raises:
        Any exception from the pipeline.
        The Celery task re-raises to mark the task FAILURE.
        No exception is swallowed here — the caller (Celery) handles
        all exception-to-state mapping.

    NOTE: This function is NOT responsible for job tracking.
    Status is entirely managed by Celery + Redis.
    """
    print(
        f"[Adapter] Build starting — "
        f"dataset={dataset_name} model={model_name} "
        f"similarity={similarity} explainer={explainer}"
    )

    with safe_workspace(workspace_dir):
        pipeline_runner = Runner()

        # Bypass CLI prompts by injecting values directly
        pipeline_runner.dataset_name     = dataset_name
        pipeline_runner.model_name       = model_name
        pipeline_runner.similarity_measure = similarity
        pipeline_runner.explain_model    = explainer

        # THE HEAVY WORK — may take 10–30 minutes
        pipeline_runner.run()

    # Harvest outputs after CWD is restored
    metrics = load_metrics(workspace_dir, model_name, dataset_name, similarity)
    images  = harvest_results(workspace_dir, n=5)

    print(
        f"[Adapter] Build completed — "
        f"images_harvested={len(images)}"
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
# 6. INFERENCE (Unchanged from original)
# ---------------------------------------------------------

def run_blackbox_inference(
    workspace_dir: str,
    query_image_path: str,
    dataset_name: str = "CELEBA",
    model_name: str = "RESNET",
    similarity: str = "COSINE",
) -> dict:
    """
    Runs inference using the pre-built index.
    Unchanged from original — infer mode is not affected by Celery migration.
    """
    print("[Adapter] Starting Black-Box Inference")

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
        "status": "success",
        "matches": results,
    }