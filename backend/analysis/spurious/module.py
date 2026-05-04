"""
backend/analysis/spurious/module.py

Changes from previous version:
    1. JOBS_BASE_DIR constant added — needed to build /jobs/... URLs for
       visualization images so the frontend can fetch them via HTTP.
    2. _resolve_pairs_csv_path: raises FileNotFoundError instead of
       silently falling through to auto-generation when a pairs_csv_path
       is supplied but cannot be found. Prevents confusing "0 pairs
       processed" results when a typo or missing mount causes the lookup
       to fail.
    3. run(): skip logging added at each silent-skip point, and a
       `pairs_skipped` counter is tracked and returned in the results dict
       so the UI can display it without requiring Celery log access.
    4. _build_summary: image dicts now include both "path" (absolute
       filesystem path, used by AnalysisReportBuilder) and "url" (HTTP
       path served via the /jobs/ static mount, used by the Streamlit UI).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

from backend.analysis.base_module import AnalysisModule, ProgressCallback
from backend.schemas.analysis import AnalysisModuleDefinition

current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(current_dir, "..", "..", ".."))
spurious_dir = os.path.join(repo_root, "spurious")
shared_workspace_dir = os.path.abspath(
    os.path.join(repo_root, "backend", "storage", "shared_workspace")
)
# Fix 1: JOBS_BASE_DIR — used to build /jobs/{job_id}/... URLs for the frontend
JOBS_BASE_DIR = os.path.join(shared_workspace_dir, "jobs")


class SpuriousCorrelationModule(AnalysisModule):
    NAME = "spurious_correlation"
    DEFAULT_MODELS = ["arcface", "facenet", "vggface"]
    DEFAULT_EXPLAINERS = ["rise", "occlusion"]
    DEFAULT_CAUSAL_REGIONS = ["face"]
    DEFAULT_SPURIOUS_REGIONS = [
        "glasses",
        "hair",
        "beard",
        "cloth_mask",
        "scarf",
        "monkey_cap",
    ]
    ALLOWED_MODELS = {"arcface", "facenet", "vggface", "vitface"}
    ALLOWED_EXPLAINERS = {"rise", "occlusion"}
    ATTRIBUTE_REGION_MAP = {
        "beard": ["beard"],
        "eyeglasses": ["glasses"],
        "hair_type": ["hair"],
        "mustache": ["beard"],
        "glasses": ["glasses"],
        "hair": ["hair"],
        "mask": ["cloth_mask"],
    }

    def get_definition(self) -> AnalysisModuleDefinition:
        return AnalysisModuleDefinition(
            name=self.NAME,
            display_name="Spurious Correlation Analysis",
            description=(
                "Evaluates whether face-recognition similarity judgments rely on "
                "causal face regions or spurious context regions."
            ),
            version="1.1",
            enabled=True,
            input_schema={
                "type": "object",
                "required": ["dataset_path"],
                "properties": {
                    "dataset_path": {
                        "type": "string",
                        "description": (
                            "Path relative to shared_workspace/, e.g. "
                            "'data/celeba_full'."
                        ),
                    },
                    "pairs_csv_path": {
                        "type": "string",
                        "description": (
                            "Optional path to a pairs CSV relative to "
                            "shared_workspace/, e.g. "
                            "'data/celeba_balanced_pairs.csv'. "
                            "Also resolved against the spurious/ directory "
                            "inside the container."
                        ),
                    },
                    "models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "default": self.DEFAULT_MODELS,
                    },
                    "explainers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "default": self.DEFAULT_EXPLAINERS,
                    },
                    "causal_regions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "default": self.DEFAULT_CAUSAL_REGIONS,
                    },
                    "spurious_regions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "default": self.DEFAULT_SPURIOUS_REGIONS,
                    },
                    "face_landmarker_path": {
                        "type": "string",
                        "default": "face_landmarker.task",
                    },
                    "max_pairs": {"type": "integer", "default": 50},
                },
            },
        )

    def validate_config(self, config: Dict[str, Any]) -> Tuple[bool, str]:
        dataset_path = config.get("dataset_path")
        if not dataset_path:
            return False, "dataset_path is required"

        resolved_dataset = self._resolve_shared_workspace_path(dataset_path)
        if not os.path.isdir(resolved_dataset):
            return False, f"Dataset path not found: {resolved_dataset}"

        pairs_csv_path = config.get("pairs_csv_path")
        if pairs_csv_path:
            resolved_pairs_csv = self._resolve_shared_workspace_path(pairs_csv_path)
            if not os.path.isfile(resolved_pairs_csv):
                # Also check spurious_dir — it may be mounted there
                spurious_candidate = os.path.join(spurious_dir, pairs_csv_path)
                if not os.path.isfile(spurious_candidate):
                    return False, (
                        f"Pairs CSV not found at '{resolved_pairs_csv}' "
                        f"or '{spurious_candidate}'. "
                        "Mount the file via docker-compose volume or copy it to "
                        "backend/storage/shared_workspace/."
                    )

        max_pairs = config.get("max_pairs", 50)
        if not isinstance(max_pairs, int) or max_pairs <= 0:
            return False, "max_pairs must be a positive integer"

        models = config.get("models", self.DEFAULT_MODELS)
        if not isinstance(models, list) or not models:
            return False, "models must be a non-empty list"
        invalid_models = sorted({str(model).lower() for model in models} - self.ALLOWED_MODELS)
        if invalid_models:
            return False, f"Unsupported models: {', '.join(invalid_models)}"

        explainers = config.get("explainers", self.DEFAULT_EXPLAINERS)
        if not isinstance(explainers, list) or not explainers:
            return False, "explainers must be a non-empty list"
        invalid_explainers = sorted(
            {str(explainer).lower() for explainer in explainers} - self.ALLOWED_EXPLAINERS
        )
        if invalid_explainers:
            return False, f"Unsupported explainers: {', '.join(invalid_explainers)}"

        return True, ""

    def run(
        self,
        workspace_dir: str,
        config: Dict[str, Any],
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Dict[str, Any]:
        self._ensure_spurious_on_path()

        import cv2
        import pandas as pd
        import torch

        from backend.analysis.spurious.pair_generator import generate_pairs_from_directory
        from backend.analysis.spurious.result_serializer import make_json_safe
        from counterfactual import CounterfactualSensitivityEvaluator
        from face_models import MultiFaceEmbedding
        from faithfulness import evaluate_faithfulness
        from localization import localization_report
        from masks_celeba import FaceRegionExtractor
        from occlusion import OcclusionSensitivity
        from reliability import ReliabilityEvaluator
        from rise import RISE
        from robustness import StabilityEvaluator
        from similaritywrapper import SimilarityWrapper

        spurious_utils = self._load_spurious_utils_module()
        load_image = spurious_utils.load_image
        normalize_map = spurious_utils.normalize_map
        overlay_heatmap = spurious_utils.overlay_heatmap

        dataset_path = self._resolve_shared_workspace_path(config["dataset_path"])
        pairs_csv_path = self._resolve_pairs_csv_path(
            config=config,
            dataset_path=dataset_path,
            workspace_dir=workspace_dir,
            progress_callback=progress_callback,
            generate_pairs_from_directory=generate_pairs_from_directory,
        )

        output_root = os.path.join(workspace_dir, "outputs")
        rise_overlay_dir = os.path.join(output_root, "rise_overlays")
        occ_overlay_dir = os.path.join(output_root, "occlusion_overlays")
        counterfactual_dir = os.path.join(output_root, "counterfactual")
        os.makedirs(rise_overlay_dir, exist_ok=True)
        os.makedirs(occ_overlay_dir, exist_ok=True)
        os.makedirs(counterfactual_dir, exist_ok=True)

        if progress_callback:
            progress_callback("Loading face models")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        landmarker_path = self._resolve_landmarker_path(
            config.get(
                "face_landmarker_path",
                os.path.join(spurious_dir, "face_landmarker.task"),
            )
        )
        if not os.path.isfile(landmarker_path):
            raise RuntimeError(f"MediaPipe model missing at {landmarker_path}")

        models = [str(model).lower() for model in config.get("models", self.DEFAULT_MODELS)]
        explainers = [str(explainer).lower() for explainer in config.get("explainers", self.DEFAULT_EXPLAINERS)]
        configured_causal_regions = config.get("causal_regions", self.DEFAULT_CAUSAL_REGIONS)
        configured_spurious_regions = config.get(
            "spurious_regions",
            self.DEFAULT_SPURIOUS_REGIONS,
        )

        extractor = FaceRegionExtractor(model_path=landmarker_path)
        face_models = MultiFaceEmbedding(device=device, target_models=models)

        if progress_callback:
            progress_callback("Loading image pairs")

        df = pd.read_csv(pairs_csv_path)
        max_pairs = min(config.get("max_pairs", 50), len(df))
        df = df.head(max_pairs)

        results: Dict[str, Any] = {
            "module_name": self.NAME,
            "dataset_path": dataset_path,
            "pairs_csv_path": pairs_csv_path,
            "pairs_requested": max_pairs,
            "pairs_processed": 0,
            # Fix 3: track skipped pairs so the UI can display them
            "pairs_skipped": 0,
            "models": models,
            "explainers": explainers,
            "causal_regions": configured_causal_regions,
            "spurious_regions": configured_spurious_regions,
            "pair_results": [],
        }

        for pair_index, row in df.iterrows():
            pair_label = pair_index + 1
            pair_id = str(row.get("identity", f"pair_{pair_label}"))
            if progress_callback:
                progress_callback(
                    f"Processing pair {pair_label}/{max_pairs}",
                    {"pair_id": pair_id},
                )

            img_a_name = row.get("img_A")
            img_b_name = row.get("img_B")
            if not img_a_name or not img_b_name:
                # Fix 3: log missing image names
                print(
                    f"[SpuriousModule] Pair {pair_label}: "
                    f"img_A or img_B missing in CSV row, skipping."
                )
                results["pairs_skipped"] += 1
                continue

            img_a_path = os.path.join(dataset_path, str(img_a_name))
            img_b_path = os.path.join(dataset_path, str(img_b_name))
            if not os.path.isfile(img_a_path) or not os.path.isfile(img_b_path):
                # Fix 3: log missing files
                print(
                    f"[SpuriousModule] Pair {pair_label}: "
                    f"image file not found "
                    f"(A={img_a_path} exists={os.path.isfile(img_a_path)}, "
                    f"B={img_b_path} exists={os.path.isfile(img_b_path)}), skipping."
                )
                results["pairs_skipped"] += 1
                continue

            img_a, _ = load_image(img_a_path)
            img_b, _ = load_image(img_b_path)

            landmarks = extractor.get_landmarks(img_a)
            if landmarks is None:
                # Fix 3: log failed landmark detection
                print(
                    f"[SpuriousModule] Pair {pair_label}: "
                    f"no face detected in {img_a_name}, skipping."
                )
                results["pairs_skipped"] += 1
                continue

            region_masks = extractor.extract_regions(img_a, landmarks)
            causal_regions, spurious_regions = self._resolve_pair_regions(
                attribute=row.get("attribute"),
                available_regions=region_masks.keys(),
                configured_causal_regions=configured_causal_regions,
                configured_spurious_regions=configured_spurious_regions,
            )
            if not causal_regions or not spurious_regions:
                # Fix 3: log empty region resolution
                print(
                    f"[SpuriousModule] Pair {pair_label}: "
                    f"region resolution returned empty list — "
                    f"causal={causal_regions} spurious={spurious_regions} "
                    f"available={list(region_masks.keys())}, skipping."
                )
                results["pairs_skipped"] += 1
                continue

            pair_results: Dict[str, Any] = {
                "pair_id": pair_id,
                "attribute": row.get("attribute", "unknown"),
                "img_A": str(img_a_name),
                "img_B": str(img_b_name),
                "causal_regions": causal_regions,
                "spurious_regions": spurious_regions,
                "model_results": {},
            }

            for model_name in models:
                sim_fn = SimilarityWrapper(face_models, img_b, model_name)
                cosine_similarity = sim_fn(img_a)
                if isinstance(cosine_similarity, torch.Tensor):
                    cosine_similarity = float(cosine_similarity.item())

                explainer_results: Dict[str, Any] = {}
                for explainer_name in explainers:
                    if explainer_name == "rise":
                        explainer = RISE(sim_fn, device=device)
                    elif explainer_name == "occlusion":
                        explainer = OcclusionSensitivity(sim_fn, device=device)
                    else:
                        continue

                    tag = (
                        f"{pair_index}_{model_name}_{explainer_name}_"
                        f"{os.path.splitext(str(img_a_name))[0]}_"
                        f"{os.path.splitext(str(img_b_name))[0]}"
                    )
                    saliency = normalize_map(explainer.explain(img_a))
                    overlay_dir = rise_overlay_dir if explainer_name == "rise" else occ_overlay_dir
                    overlay_path = os.path.join(overlay_dir, f"{tag}.jpg")
                    cv2.imwrite(
                        overlay_path,
                        overlay_heatmap(img_a, saliency)[:, :, ::-1],
                    )

                    metrics = self._compute_metrics(
                        sim_fn=sim_fn,
                        explainer=explainer,
                        image=img_a,
                        attribution=saliency,
                        region_masks=region_masks,
                        causal_regions=causal_regions,
                        spurious_regions=spurious_regions,
                        counterfactual_dir=counterfactual_dir,
                        image_id=tag,
                        evaluate_faithfulness=evaluate_faithfulness,
                        localization_report=localization_report,
                        StabilityEvaluator=StabilityEvaluator,
                        ReliabilityEvaluator=ReliabilityEvaluator,
                        CounterfactualSensitivityEvaluator=CounterfactualSensitivityEvaluator,
                    )
                    metrics["cosine_similarity"] = cosine_similarity
                    metrics["artifacts"] = {
                        "overlay_path": overlay_path,
                        "counterfactual_dir": os.path.join(counterfactual_dir, tag),
                    }
                    explainer_results[explainer_name] = metrics

                pair_results["model_results"][model_name] = explainer_results

            if any(pair_results["model_results"].values()):
                results["pair_results"].append(pair_results)
                results["pairs_processed"] += 1

        safe_results = make_json_safe(results)
        safe_results["summary"] = self._build_summary(safe_results, workspace_dir)
        return make_json_safe(safe_results)

    def get_report_data(self, results: Dict[str, Any]) -> Dict[str, Any]:
        summary = results.get("summary", {})
        per_model_summary = summary.get("per_model_summary", [])
        region_breakdown = summary.get("region_breakdown", [])
        attribute_distribution = summary.get("attribute_distribution", [])
        visuals = summary.get("visualizations", [])
        conclusion = summary.get("conclusion", "No conclusion could be generated.")

        metric_rows = []
        for row in per_model_summary:
            metric_rows.append(
                {
                    "Model": row["Model"],
                    "Explainer": row["Explainer"],
                    "Pairs": row["Pairs"],
                    "CF Gap": row["Avg Counterfactual Gap"],
                    "Loc Ratio": row["Avg Localization Ratio"],
                    "Faithfulness": row["Avg AOPC"],
                    "Stability": row["Avg Spearman Stability"],
                }
            )

        explainer_rows = []
        for row in per_model_summary:
            explainer_rows.append(
                {
                    "Model": row["Model"],
                    "Explainer": row["Explainer"],
                    "Counterfactual Ratio": row["Avg Counterfactual Ratio"],
                    "Localization Overlap": row["Avg Top-k Spurious Overlap"],
                    "Reliability Gap": row["Avg Reliability Gap"],
                    "Cosine Similarity": row["Avg Cosine Similarity"],
                }
            )

        config_table = [
            ("Dataset Path", results.get("dataset_path", "N/A")),
            ("Pairs CSV", results.get("pairs_csv_path", "Generated")),
            ("Pairs Requested", str(results.get("pairs_requested", 0))),
            ("Pairs Processed", str(results.get("pairs_processed", 0))),
            ("Pairs Skipped", str(results.get("pairs_skipped", 0))),
            ("Models", ", ".join(results.get("models", [])) or "N/A"),
            ("Explainers", ", ".join(results.get("explainers", [])) or "N/A"),
            ("Causal Regions", ", ".join(results.get("causal_regions", [])) or "N/A"),
            ("Spurious Regions", ", ".join(results.get("spurious_regions", [])) or "N/A"),
        ]

        return {
            "title": "Spurious Correlation Analysis Report",
            "subtitle": "Causal vs spurious feature reliance in face similarity models",
            "config_table": config_table,
            "sections": [
                {
                    "heading": "Execution Overview",
                    "type": "metrics_table",
                    "data": [
                        {"Metric": "Pairs Requested", "Value": str(results.get("pairs_requested", 0))},
                        {"Metric": "Pairs Processed", "Value": str(results.get("pairs_processed", 0))},
                        {"Metric": "Pairs Skipped",   "Value": str(results.get("pairs_skipped", 0))},
                        {"Metric": "Models",    "Value": ", ".join(results.get("models", [])) or "N/A"},
                        {"Metric": "Explainers","Value": ", ".join(results.get("explainers", [])) or "N/A"},
                    ],
                },
                {
                    "heading": "Per-Model Summary",
                    "type": "metrics_table",
                    "data": metric_rows or [{"Status": "No model summary available"}],
                },
                {
                    "heading": "Per-Explainer Metrics",
                    "type": "metrics_table",
                    "data": explainer_rows or [{"Status": "No explainer metrics available"}],
                },
                {
                    "heading": "Region-Level Breakdown",
                    "type": "metrics_table",
                    "data": region_breakdown or [{"Status": "No region breakdown available"}],
                },
                {
                    "heading": "Attribute Distribution",
                    "type": "metrics_table",
                    "data": attribute_distribution or [{"Status": "No attribute metadata available"}],
                },
                {
                    "heading": "Visualizations",
                    "type": "image_grid",
                    "data": visuals,
                },
                {
                    "heading": "Conclusion",
                    "type": "text",
                    "data": conclusion,
                },
            ],
        }

    def _compute_metrics(
        self,
        sim_fn,
        explainer,
        image,
        attribution,
        region_masks,
        causal_regions,
        spurious_regions,
        counterfactual_dir: str,
        image_id: str,
        evaluate_faithfulness,
        localization_report,
        StabilityEvaluator,
        ReliabilityEvaluator,
        CounterfactualSensitivityEvaluator,
    ) -> Dict[str, Any]:
        return {
            "counterfactual": CounterfactualSensitivityEvaluator(
                sim_fn,
                explainer,
            ).evaluate_all_regions(
                image,
                region_masks,
                causal_regions,
                spurious_regions,
                save_root=counterfactual_dir,
                image_id=image_id,
            ),
            "localization": localization_report(
                attribution,
                region_masks,
                causal_regions,
                spurious_regions,
                topk=0.1,
            ),
            "faithfulness": evaluate_faithfulness(sim_fn, image, attribution),
            "stability": StabilityEvaluator(explainer, image, region_masks).evaluate_all_regions(
                causal_regions,
                spurious_regions,
            ),
            "reliability": ReliabilityEvaluator(explainer, image, region_masks).evaluate_all_regions(
                causal_regions,
                spurious_regions,
            ),
        }

    def _build_summary(
        self,
        results: Dict[str, Any],
        workspace_dir: str,
    ) -> Dict[str, Any]:
        """
        Fix 4: image dicts now include both:
            "path"  — absolute filesystem path (for AnalysisReportBuilder)
            "url"   — /jobs/{job_id}/... HTTP path (for Streamlit frontend)

        workspace_dir is the per-job directory, e.g.:
            .../shared_workspace/jobs/{job_id}
        Its parent's parent is JOBS_BASE_DIR, so the URL prefix is
        /jobs/{job_id}/...
        """
        model_buckets: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        region_buckets: Dict[Tuple[str, str, str], Dict[str, List[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        attribute_counter: Counter[str] = Counter()
        visualizations: List[Dict[str, Any]] = []

        for pair in results.get("pair_results", []):
            attribute_counter[str(pair.get("attribute", "unknown"))] += 1

            for model_name, explainer_results in pair.get("model_results", {}).items():
                for explainer_name, metrics in explainer_results.items():
                    bucket = model_buckets[(model_name, explainer_name)]
                    bucket["pairs"].append(1.0)
                    self._append_metric(
                        bucket["cosine_similarity"],
                        metrics.get("cosine_similarity"),
                    )

                    cf_scores = metrics.get("counterfactual", {}).get("ConsolidatedScores", {})
                    self._append_metric(
                        bucket["counterfactual_gap"],
                        cf_scores.get("CausalSpuriousGap"),
                    )
                    self._append_metric(
                        bucket["counterfactual_ratio"],
                        cf_scores.get("CausalSpuriousRatio"),
                    )

                    loc_scores = metrics.get("localization", {}).get("global", {})
                    self._append_metric(
                        bucket["localization_ratio"],
                        loc_scores.get("causal_spurious_ratio"),
                    )
                    self._append_metric(
                        bucket["topk_spurious_overlap"],
                        loc_scores.get("spurious_topk_overlap"),
                    )

                    faithfulness = metrics.get("faithfulness", {})
                    self._append_metric(bucket["aopc"], faithfulness.get("AOPC"))
                    self._append_metric(
                        bucket["deletion_auc"],
                        faithfulness.get("deletion_auc"),
                    )

                    stability = metrics.get("stability", {}).get("aggregated", {})
                    self._append_metric(
                        bucket["spearman_stability"],
                        stability.get("spearman_stability"),
                    )

                    reliability = metrics.get("reliability", {}).get("consolidated_scores", {})
                    self._append_metric(
                        bucket["reliability_gap"],
                        reliability.get("causal_vs_spurious_gap"),
                    )

                    per_region = metrics.get("counterfactual", {}).get("PerRegionMetrics", {})
                    for region_name, region_metrics in per_region.items():
                        region_bucket = region_buckets[(model_name, explainer_name, region_name)]
                        self._append_metric(
                            region_bucket["region_drop"],
                            region_metrics.get("RegionDrop"),
                        )
                        self._append_metric(
                            region_bucket["fractional_drop"],
                            region_metrics.get("FractionalDrop"),
                        )

                    artifacts = metrics.get("artifacts", {})
                    overlay_path = artifacts.get("overlay_path")
                    cf_dir = artifacts.get("counterfactual_dir")
                    visual_group = {
                        "title": f"{pair.get('pair_id')} | {model_name} | {explainer_name}",
                        "images": [],
                    }
                    if overlay_path and os.path.isfile(overlay_path):
                        # Fix 4: build /jobs/... URL alongside the fs path
                        rel = os.path.relpath(overlay_path, JOBS_BASE_DIR)
                        visual_group["images"].append(
                            {
                                "path": overlay_path,
                                "url": f"/jobs/{rel.replace(os.sep, '/')}",
                                "caption": "Attribution Overlay",
                            }
                        )
                    if cf_dir and os.path.isdir(cf_dir):
                        for filename in sorted(os.listdir(cf_dir)):
                            if filename.lower().endswith(".png"):
                                fs_path = os.path.join(cf_dir, filename)
                                rel_cf = os.path.relpath(fs_path, JOBS_BASE_DIR)
                                visual_group["images"].append(
                                    {
                                        "path": fs_path,
                                        "url": f"/jobs/{rel_cf.replace(os.sep, '/')}",
                                        "caption": filename.replace(".png", "").replace("_", " "),
                                    }
                                )
                                break  # one counterfactual image per group is enough
                    if visual_group["images"]:
                        visualizations.append(visual_group)

        per_model_summary = []
        for (model_name, explainer_name), bucket in sorted(model_buckets.items()):
            per_model_summary.append(
                {
                    "Model": model_name,
                    "Explainer": explainer_name,
                    "Pairs": int(len(bucket["pairs"])),
                    "Avg Counterfactual Gap": self._format_mean(bucket["counterfactual_gap"]),
                    "Avg Counterfactual Ratio": self._format_mean(bucket["counterfactual_ratio"]),
                    "Avg Localization Ratio": self._format_mean(bucket["localization_ratio"]),
                    "Avg Top-k Spurious Overlap": self._format_mean(bucket["topk_spurious_overlap"]),
                    "Avg AOPC": self._format_mean(bucket["aopc"]),
                    "Avg Deletion AUC": self._format_mean(bucket["deletion_auc"]),
                    "Avg Spearman Stability": self._format_mean(bucket["spearman_stability"]),
                    "Avg Reliability Gap": self._format_mean(bucket["reliability_gap"]),
                    "Avg Cosine Similarity": self._format_mean(bucket["cosine_similarity"]),
                }
            )

        region_breakdown = []
        for (model_name, explainer_name, region_name), bucket in sorted(region_buckets.items()):
            region_breakdown.append(
                {
                    "Model": model_name,
                    "Explainer": explainer_name,
                    "Region": region_name,
                    "Avg Region Drop": self._format_mean(bucket["region_drop"]),
                    "Avg Fractional Drop": self._format_mean(bucket["fractional_drop"]),
                }
            )

        attribute_distribution = [
            {"Attribute": attribute, "Pairs": count}
            for attribute, count in attribute_counter.most_common()
        ]

        conclusion = self._build_conclusion(per_model_summary)

        return {
            "per_model_summary": per_model_summary,
            "region_breakdown": region_breakdown,
            "attribute_distribution": attribute_distribution,
            "visualizations": visualizations[:6],
            "conclusion": conclusion,
        }

    def _build_conclusion(self, per_model_summary: List[Dict[str, Any]]) -> str:
        if not per_model_summary:
            return (
                "No usable pair results were produced, so the analysis could not "
                "estimate whether the configured models relied on causal or "
                "spurious regions."
            )

        strongest = max(
            per_model_summary,
            key=lambda row: self._sortable_value(row.get("Avg Counterfactual Gap")),
        )
        weakest = min(
            per_model_summary,
            key=lambda row: self._sortable_value(row.get("Avg Counterfactual Gap")),
        )

        strongest_gap = strongest.get("Avg Counterfactual Gap", "N/A")
        weakest_gap   = weakest.get("Avg Counterfactual Gap",   "N/A")

        return (
            "The strongest causal-over-spurious separation was observed for "
            f"{strongest['Model']} with {strongest['Explainer']} "
            f"(average counterfactual gap {strongest_gap}). "
            "A positive gap indicates that removing causal regions changed the "
            "similarity score more than removing spurious regions. "
            f"The weakest separation was {weakest['Model']} with "
            f"{weakest['Explainer']} (average gap {weakest_gap}), which should "
            "be reviewed first for potential spurious reliance."
        )

    @staticmethod
    def _ensure_spurious_on_path() -> None:
        if spurious_dir not in sys.path:
            sys.path.insert(0, spurious_dir)

    @staticmethod
    def _load_spurious_utils_module():
        utils_path = os.path.join(spurious_dir, "utils.py")
        spec = importlib.util.spec_from_file_location("spurious_legacy_utils", utils_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load spurious utils module from {utils_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def _resolve_shared_workspace_path(path: str) -> str:
        if os.path.isabs(path):
            return path
        return os.path.abspath(os.path.join(shared_workspace_dir, path))

    def _resolve_pairs_csv_path(
        self,
        config: Dict[str, Any],
        dataset_path: str,
        workspace_dir: str,
        progress_callback: Optional[ProgressCallback],
        generate_pairs_from_directory,
    ) -> str:
        pairs_csv_path = config.get("pairs_csv_path")
        if pairs_csv_path:
            # Fix 2: explicit candidate list; RAISE (not fall through) on miss
            if os.path.isabs(pairs_csv_path):
                candidates = [pairs_csv_path]
            else:
                candidates = [
                    os.path.abspath(os.path.join(shared_workspace_dir, pairs_csv_path)),
                    os.path.abspath(os.path.join(spurious_dir,          pairs_csv_path)),
                    os.path.abspath(os.path.join(repo_root,             pairs_csv_path)),
                ]

            for candidate in candidates:
                if os.path.isfile(candidate):
                    print(f"[SpuriousModule] Using pairs CSV: {candidate}")
                    return candidate

            # No candidate found — raise a clear error instead of silently
            # auto-generating. This makes misconfigured paths immediately
            # visible rather than producing misleading "0 pairs processed"
            # results.
            checked = "\n  ".join(candidates)
            raise FileNotFoundError(
                f"pairs_csv_path='{pairs_csv_path}' not found. Checked:\n  {checked}\n"
                "Options:\n"
                "  1. Copy the file to backend/storage/shared_workspace/ on the host\n"
                "     and reference it as 'celeba_balanced_pairs.csv'.\n"
                "  2. Mount via docker-compose volume:\n"
                "       - ./spurious:/app/spurious:ro\n"
                "     then enter 'celeba_balanced_pairs.csv' in the UI.\n"
                "  3. Pass the absolute container path, e.g.\n"
                "     '/app/spurious/celeba_balanced_pairs.csv'."
            )

        # No pairs_csv_path supplied → auto-generate (intentional, not fallback)
        if progress_callback:
            progress_callback(
                "No pairs_csv_path supplied — auto-generating pairs from dataset directory"
            )

        print(f"[SpuriousModule] Auto-generating pairs from {dataset_path}")
        generated_pairs_path = os.path.join(workspace_dir, "generated_pairs.csv")
        generate_pairs_from_directory(
            dataset_path,
            generated_pairs_path,
            max_pairs=config.get("max_pairs", 50),
        )
        return generated_pairs_path

    def _resolve_landmarker_path(self, configured_path: str) -> str:
        if os.path.isabs(configured_path):
            return configured_path

        candidates = [
            os.path.abspath(os.path.join(spurious_dir,          configured_path)),
            os.path.abspath(os.path.join(shared_workspace_dir,  configured_path)),
            os.path.abspath(os.path.join(repo_root,             configured_path)),
        ]
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
        return candidates[0]

    def _resolve_pair_regions(
        self,
        attribute: Any,
        available_regions: Iterable[str],
        configured_causal_regions: List[str],
        configured_spurious_regions: List[str],
    ) -> Tuple[List[str], List[str]]:
        available = {str(region) for region in available_regions}
        causal_regions = [
            str(region) for region in configured_causal_regions if str(region) in available
        ]

        attribute_key = str(attribute or "").strip().lower()
        mapped_spurious = self.ATTRIBUTE_REGION_MAP.get(attribute_key)
        if mapped_spurious:
            spurious_source = mapped_spurious
        else:
            spurious_source = configured_spurious_regions

        spurious_regions = [
            str(region)
            for region in spurious_source
            if str(region) in available and str(region) not in causal_regions
        ]
        return causal_regions, spurious_regions

    @staticmethod
    def _to_float(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    @classmethod
    def _format_mean(cls, values: List[float]) -> str:
        if not values:
            return "N/A"
        return f"{sum(values) / len(values):.4f}"

    @classmethod
    def _append_metric(cls, bucket: List[float], value: Any) -> None:
        if value is None:
            return
        try:
            bucket.append(float(value))
        except (TypeError, ValueError):
            return

    @staticmethod
    def _sortable_value(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("-inf")