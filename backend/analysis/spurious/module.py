"""
backend/analysis/spurious/module.py

Spurious Correlation Analysis Module.

Implements the AnalysisModule contract to plug the legacy spurious
pipeline into the modern framework.

Injects the spurious/ folder into sys.path at runtime so the original
files can be imported without modification.
"""

import os
import sys
import pandas as pd
import torch
import shutil

# ------------------------------------------------------------------
# PATH HACK — Make spurious/ importable
# ------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
# The 'spurious' folder is at the repo root
repo_root = os.path.abspath(os.path.join(current_dir, "..", "..", ".."))
spurious_dir = os.path.join(repo_root, "spurious")

if spurious_dir not in sys.path:
    sys.path.insert(0, spurious_dir)

# Now we can import from the untouched spurious files
from face_models import MultiFaceEmbedding
from similaritywrapper import SimilarityWrapper
from rise import RISE
from occlusion import OcclusionSensitivity
from masks_celeba import FaceRegionExtractor
from counterfactual import CounterfactualSensitivityEvaluator
from faithfulness import evaluate_faithfulness
from localization import localization_report
from robustness import StabilityEvaluator
from reliability import ReliabilityEvaluator

from backend.analysis.base_module import AnalysisModule
from backend.schemas.analysis import AnalysisModuleDefinition
from backend.analysis.spurious.result_serializer import make_json_safe
from backend.analysis.spurious.pair_generator import generate_pairs_from_directory


class SpuriousCorrelationModule(AnalysisModule):

    def get_definition(self) -> AnalysisModuleDefinition:
        return AnalysisModuleDefinition(
            name="spurious_correlation",
            display_name="Spurious Correlation Analysis",
            description="Evaluates whether face models rely on causal features (face) or spurious features (glasses, beard, etc.) for similarity judgments.",
            version="1.0",
            input_schema={
                "type": "object",
                "required": ["dataset_path"],
                "properties": {
                    "dataset_path": {"type": "string", "description": "Path to the dataset directory inside shared_workspace/data"},
                    "pairs_csv_path": {"type": "string", "description": "Optional: Path to pairs CSV. If not provided, dummy pairs will be generated."},
                    "models": {
                        "type": "array", 
                        "items": {"type": "string"},
                        "default": ["facenet", "vggface"]
                    },
                    "explainers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "default": ["rise", "occlusion"]
                    },
                    "causal_regions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "default": ["face"]
                    },
                    "spurious_regions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "default": ["glasses", "hair", "beard", "scarf"]
                    },
                    "max_pairs": {"type": "integer", "default": 5}
                }
            }
        )

    def validate_config(self, config: dict) -> tuple[bool, str]:
        if not config.get("dataset_path"):
            return False, "dataset_path is required"
        return True, ""

    def run(self, workspace_dir: str, config: dict, progress_callback=None) -> dict:
        """
        Orchestrates the spurious pipeline. Replaces main_celeba.py.
        """
        # 1. Setup paths
        dataset_path = config["dataset_path"]
        # Ensure path is absolute if it's relative to shared_workspace
        if not os.path.isabs(dataset_path):
            dataset_path = os.path.abspath(os.path.join("backend/storage/shared_workspace", dataset_path))
            
        if not os.path.exists(dataset_path):
            raise ValueError(f"Dataset path not found: {dataset_path}")

        pairs_csv = config.get("pairs_csv_path")
        if not pairs_csv or not os.path.exists(pairs_csv):
            if progress_callback:
                progress_callback("Generating image pairs")
            pairs_csv = os.path.join(workspace_dir, "generated_pairs.csv")
            generate_pairs_from_directory(dataset_path, pairs_csv, max_pairs=config.get("max_pairs", 5))

        # Output directories
        out_masks = os.path.join(workspace_dir, "outputs", "masks")
        out_eval = os.path.join(workspace_dir, "outputs", "eval")
        os.makedirs(out_masks, exist_ok=True)
        os.makedirs(out_eval, exist_ok=True)

        # 2. Load Models
        if progress_callback:
            progress_callback("Loading models")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Look for MediaPipe model
        landmarker_path = os.path.join(spurious_dir, "face_landmarker.task")
        if not os.path.exists(landmarker_path):
            raise RuntimeError(f"MediaPipe model missing at {landmarker_path}")
            
        # Instantiate FaceRegionExtractor
        extractor = FaceRegionExtractor(model_path=landmarker_path)
        
        # Instantiate MultiFaceEmbedding
        target_models = config.get("models", ["facenet", "vggface"])
        face_models = MultiFaceEmbedding(device=device, target_models=target_models)

        # 3. Read Pairs
        df = pd.read_csv(pairs_csv)
        max_pairs = min(config.get("max_pairs", 5), len(df))
        df = df.head(max_pairs)

        causal_regions = config.get("causal_regions", ["face"])
        spurious_regions = config.get("spurious_regions", ["glasses", "hair"])
        explainers = config.get("explainers", ["rise"])

        results = {
            "pairs_processed": 0,
            "metrics": []
        }

        # 4. Process Pairs (The main loop)
        for idx, row in df.iterrows():
            if progress_callback:
                progress_callback(f"Processing pair {idx + 1}/{max_pairs}", {"pair_id": str(row["identity"])})
                
            img_A_path = os.path.join(dataset_path, row['img_A'])
            img_B_path = os.path.join(dataset_path, row['img_B'])
            
            if not os.path.exists(img_A_path) or not os.path.exists(img_B_path):
                continue
                
            # Extract masks
            masks_A = extractor.extract_regions(img_A_path)
            
            pair_results = {
                "pair_id": str(row["identity"]),
                "attribute": row["attribute"],
                "model_results": {}
            }

            for model_name in target_models:
                wrapper = SimilarityWrapper(
                    multi_embedder=face_models,
                    model_name=model_name,
                    target_image_path=img_B_path
                )
                
                model_metrics = {}
                
                for explainer_name in explainers:
                    # Generate attribution
                    if explainer_name.lower() == "rise":
                        explainer = RISE(wrapper)
                        sal_map = explainer.explain(img_A_path, num_masks=100) # Reduced for speed
                    elif explainer_name.lower() == "occlusion":
                        explainer = OcclusionSensitivity(wrapper)
                        sal_map = explainer.explain(img_A_path, patch_size=16, stride=16)
                    else:
                        continue
                        
                    # Evaluate Counterfactual
                    evaluator = CounterfactualSensitivityEvaluator(
                        similarity_fn=wrapper,
                        causal_regions=causal_regions,
                        spurious_regions=spurious_regions,
                        output_dir=os.path.join(workspace_dir, "outputs", "counterfactual")
                    )
                    
                    try:
                        cf_metrics = evaluator.evaluate(
                            image_path=img_A_path,
                            sal_map=sal_map,
                            masks=masks_A,
                            prefix=f"{idx}_{model_name}_{explainer_name}"
                        )
                        model_metrics[explainer_name] = make_json_safe(cf_metrics)
                    except Exception as e:
                        print(f"Failed counterfactual eval for {model_name} {explainer_name}: {e}")
                        
                pair_results["model_results"][model_name] = model_metrics
            
            results["metrics"].append(pair_results)
            results["pairs_processed"] += 1

        return results

    def get_report_data(self, results: dict) -> dict:
        """
        Formats the results into the standard report structure.
        """
        pairs_count = results.get("pairs_processed", 0)
        
        # Build summary table of average causal vs spurious gap
        # Very simplified for the skeleton
        summary_data = [
            {"Metric": "Pairs Processed", "Value": str(pairs_count)}
        ]
        
        if results.get("metrics") and len(results["metrics"]) > 0:
            first_pair = results["metrics"][0]
            summary_data.append({"Metric": "Sample Attribute", "Value": first_pair.get("attribute", "N/A")})
        
        return {
            "title": "Spurious Correlation Analysis Report",
            "subtitle": "Region-based causal vs spurious feature attribution",
            "config_table": [
                ("Pairs Evaluated", str(pairs_count)),
            ],
            "sections": [
                {
                    "heading": "Execution Summary",
                    "type": "metrics_table",
                    "data": summary_data
                },
                {
                    "heading": "Analytical Interpretation",
                    "type": "text",
                    "data": (
                        "This report summarizes the counterfactual sensitivity of the tested models.\n\n"
                        "**Causal Features**: The regions corresponding to the actual face (eyes, nose, mouth).\n"
                        "**Spurious Features**: Contextual regions like glasses, hair, or beard.\n\n"
                        "Detailed region metrics have been collected and serialized to the job workspace."
                    )
                }
            ]
        }
