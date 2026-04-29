# runner.py
#
# Main pipeline orchestrator — DRDO XAI integrated version.
#
# Changes from original:
#   - Path-based model loading via model_path (model_name as fallback)
#   - ExplainerFactory pattern for LIME/SHAP/RISE
#   - Auto XAI evaluation metrics (faithfulness + localisation)
#   - Generic dataset_path (no hardcoded dataset map)
#   - Structured returns from metadata generator
#   - Centralized transforms
#   - Resume-safe throughout

import os
import json
import numpy as np
import torch

from core.dataset_loader import DatasetLoader
from core.model_loader import ModelLoader
from core.embedding_extractor import EmbeddingExtractor
from core.faiss_index import FaissIndex
from evaluation.metrics_report import evaluate_retrieval, save_results
from generate_metadata import MetadataGenerator
from explainability.explainer_factory import ExplainerFactory


class Runner:
    """
    Main pipeline orchestrator.

    Supports:
        - Path-based model loading (model_path) with name-based fallback
        - Dynamic explainability (LIME / SHAP / RISE via factory)
        - Auto XAI evaluation metrics (faithfulness + localisation)
        - Generic dataset path
        - Resume-safe at every stage
    """

    def __init__(self):
        self.dataset_name = None
        self.dataset_path = None
        self.model_name = None
        self.model_path = None
        self.similarity_measure = None
        self.explain_method = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    # ----------------------------------------------------------
    # INPUT HANDLING (CLI mode — not used in service layer)
    # ----------------------------------------------------------

    def _get_choice(self, title, options):
        print(f"\n{title}")
        for key, value in options.items():
            print(f"{key}. {value}")

        while True:
            choice = input("ENTER YOUR CHOICE: ").strip()
            if choice in options:
                print(f"✅ SELECTED: {options[choice]}\n")
                return options[choice]
            else:
                print("❌ Invalid choice. Try again.")

    def inputs(self):
        self.dataset_name = self._get_choice(
            "SELECT DATASET",
            {"1": "CELEBA", "2": "VGGFACE2", "3": "DIGIFACE", "4": "LFW"}
        )

        self.model_name = self._get_choice(
            "SELECT MODEL",
            {"1": "RESNET", "2": "FACENET", "3": "VGGFACE"}
        )

        self.similarity_measure = self._get_choice(
            "SELECT SIMILARITY",
            {"1": "COSINE", "2": "EUCLIDEAN"}
        )

        self.explain_method = self._get_choice(
            "SELECT EXPLAINABILITY METHOD",
            {"1": "LIME", "2": "SHAP", "3": "RISE"}
        )

    # ----------------------------------------------------------
    # MAIN PIPELINE
    # ----------------------------------------------------------

    def run(self):

        os.makedirs("embeddings", exist_ok=True)
        os.makedirs("faiss_indexes", exist_ok=True)

        embedding_prefix = f"{self.model_name.lower()}_{self.dataset_name.lower()}"
        final_embedding_file = os.path.join(
            "embeddings",
            f"{embedding_prefix}_final.npz"
        )

        # Resolve dataset path if not explicitly set
        if not self.dataset_path:
            self.dataset_path = os.path.join("data", self.dataset_name.lower())

        # ------------------------------------------------------
        # STEP 1 — EMBEDDING EXTRACTION
        # ------------------------------------------------------

        if not os.path.exists(final_embedding_file):

            print("🚀 Embeddings not found. Starting extraction...")

            dataset_loader = DatasetLoader(
                dataset_path=self.dataset_path,
                model_name=self.model_name,
                batch_size=8
            )

            dataloader, _ = dataset_loader.get_loader()

            # Load model (path-based or name-based)
            model_loader = ModelLoader(
                model_name=self.model_name,
                model_path=self.model_path
            )
            model = model_loader.get_model()

            extractor = EmbeddingExtractor(
                model=model,
                dataloader=dataloader,
                device=self.device,
                output_dir="embeddings",
                file_prefix=embedding_prefix
            )

            extract_result = extractor.extract_and_save()
            if extract_result.get("status") == "failure":
                raise RuntimeError(f"Extraction failed: {extract_result['summary']}")

            merge_result = extractor.merge_batches(
                output_filename=f"{embedding_prefix}_final.npz"
            )
            if merge_result.get("status") == "failure":
                raise RuntimeError(f"Merge failed: {merge_result['summary']}")

        else:
            print("✅ Final embeddings already exist. Skipping extraction.")

        # ------------------------------------------------------
        # STEP 2 — LOAD EMBEDDINGS
        # ------------------------------------------------------

        print("📦 Loading embeddings...")
        data = np.load(final_embedding_file, allow_pickle=True)

        embeddings = data["embeddings"].astype("float32")
        paths = data["paths"]

        # P2-A FIX: L2-normalize embeddings for COSINE similarity.
        # FAISS's IndexFlatIP requires unit vectors for cosine to be
        # mathematically correct. For EUCLIDEAN, raw magnitudes must be
        # preserved so L2 distances remain meaningful.
        if self.similarity_measure.upper() == "COSINE":
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1e-10
            embeddings = embeddings / norms

        embedding_dim = embeddings.shape[1]
        print(f"✅ Embeddings loaded. Shape: {embeddings.shape}")

        # ------------------------------------------------------
        # STEP 3 — BUILD / LOAD FAISS INDEX
        # ------------------------------------------------------

        index_path = os.path.join(
            "faiss_indexes",
            f"{embedding_prefix}_{self.similarity_measure.lower()}.index"
        )

        faiss_idx = FaissIndex(
            dim=embedding_dim,
            similarity=self.similarity_measure,
            use_gpu=False
        )

        if not os.path.exists(index_path):

            print("🚀 Building FAISS index...")
            faiss_idx.add(embeddings)
            faiss_idx.save(index_path)

        else:
            print("✅ FAISS index already exists. Loading...")
            faiss_idx.load(index_path)

        # ------------------------------------------------------
        # STEP 4 — SANITY RETRIEVAL
        # ------------------------------------------------------

        print("\n🔍 Performing sanity retrieval test...")

        query_idx = np.random.randint(0, len(embeddings))
        query_embedding = embeddings[query_idx].reshape(1, -1)

        distances, indices = faiss_idx.search(query_embedding, k=1)
        matched_idx = indices[0][0]

        print(f"🔎 Query Image  : {paths[query_idx]}")
        print(f"🎯 Matched Image: {paths[matched_idx]}")
        print(f"📏 Similarity Score: {distances[0][0]}")

        print("\n✅ Retrieval pipeline completed successfully.")

        # ------------------------------------------------------
        # STEP 4.5 — GENERATE METADATA
        # ------------------------------------------------------

        print("\n📁 Checking / Generating Metadata...")

        metadata_generator = MetadataGenerator(
            dataset_path=self.dataset_path,
            dataset_name=self.dataset_name
        )

        metadata_result = metadata_generator.generate()

        if metadata_result.get("status") == "failure":
            raise RuntimeError(f"Metadata generation failed: {metadata_result['summary']}")

        metadata_path = metadata_result["raw_output"]["metadata_path"]

        # ------------------------------------------------------
        # STEP 5 — RETRIEVAL EVALUATION (10K RANDOM)
        # ------------------------------------------------------

        print("\n📊 Running Retrieval Evaluation (10,000 RANDOM queries)...")

        results, total_samples = evaluate_retrieval(
            index_path=index_path,
            embeddings_path=final_embedding_file,
            metadata_path=metadata_path,
            similarity=self.similarity_measure,
            top_k=5,
            num_eval_queries=10000
        )

        print("\n===== 📊 Evaluation Results =====")
        for key, value in results.items():
            print(f"{key}: {value:.6f}")

        save_results(
            results=results,
            model_name=self.model_name,
            dataset_name=self.dataset_name,
            similarity=self.similarity_measure,
            total_samples=total_samples,
            top_k=5
        )

        print("✅ Evaluation reports saved inside outputs/reports/metric_reports/")

        # ------------------------------------------------------
        # STEP 6 — EXPLAINABILITY (via Factory)
        # ------------------------------------------------------

        print(f"\n🔥 Starting {self.explain_method} Explainability...")

        # Load model fresh for explainability
        model_loader = ModelLoader(
            model_name=self.model_name,
            model_path=self.model_path
        )
        model = model_loader.get_model()

        explainer = ExplainerFactory.get_explainer(
            method=self.explain_method,
            model=model,
            model_name=self.model_name,
            similarity=self.similarity_measure  # P3-F: thread similarity to explainers
        )

        explainer.explain_dataset(
            image_paths=paths,
            embeddings=embeddings,
            index=faiss_idx,
            max_images=200,
            num_samples=150 if self.explain_method.upper() != "RISE" else 500
        )

        print(f"\n✅ {self.explain_method} explainability completed.")

        # ------------------------------------------------------
        # STEP 7 — XAI EVALUATION METRICS (auto-run)
        # ------------------------------------------------------

        print("\n📊 Running XAI Evaluation Metrics...")

        xai_metrics = self._run_xai_evaluation(
            model=model,
            paths=paths,
            embeddings=embeddings,
            index=faiss_idx
        )

        # Save XAI metrics
        xai_report_dir = os.path.join("outputs", "reports", "xai_reports")
        os.makedirs(xai_report_dir, exist_ok=True)

        xai_report_file = os.path.join(
            xai_report_dir,
            f"{self.model_name.lower()}_{self.dataset_name.lower()}_"
            f"{self.explain_method.lower()}_xai_metrics.json"
        )

        with open(xai_report_file, "w") as f:
            json.dump(xai_metrics, f, indent=4)

        print(f"📂 XAI metrics saved to: {xai_report_file}")

        print("\n🎯 Pipeline fully completed.")

    # ----------------------------------------------------------
    # XAI EVALUATION (faithfulness + localisation)
    # ----------------------------------------------------------

    def _run_xai_evaluation(self, model, paths, embeddings, index):
        """
        Runs faithfulness and localisation evaluators on the generated
        importance maps. Returns a combined metrics dict.
        """

        xai_metrics = {}

        # Determine importance dir based on method
        method_lower = self.explain_method.lower()
        if method_lower == "lime":
            importance_dir = os.path.join("outputs", "heatmaps", "importance_maps")
        else:
            importance_dir = os.path.join(f"outputs", f"heatmaps_{method_lower}", "importance_maps")

        if not os.path.exists(importance_dir):
            print(f"⚠ No importance maps found at {importance_dir}. Skipping XAI evaluation.")
            return xai_metrics

        # --- Faithfulness ---
        try:
            from evaluation.faithfulness import FaithfulnessEvaluator

            faith_eval = FaithfulnessEvaluator(
                model=model,
                model_name=self.model_name,
                image_paths=paths,
                embeddings=embeddings,
                index=index,
                importance_dir=importance_dir,
                top_percent=0.1,
                similarity=self.similarity_measure  # P3-F: thread similarity to faithfulness
            )

            faith_results = faith_eval.evaluate(max_images=50)
            xai_metrics["faithfulness"] = faith_results
            print(f"  Faithfulness: mean={faith_results['faithfulness_mean']:.4f}")

        except Exception as e:
            print(f"⚠ Faithfulness evaluation failed: {e}")
            xai_metrics["faithfulness"] = {"error": str(e)}

        # --- Localisation ---
        try:
            from evaluation.localisation import LocalisationEvaluator

            loc_eval = LocalisationEvaluator(
                importance_dir=importance_dir,
                top_percent=0.1
            )

            loc_results = loc_eval.evaluate()
            xai_metrics["localisation"] = loc_results
            print(f"  Localisation: mean={loc_results['localisation_mean']:.4f}")

        except Exception as e:
            print(f"⚠ Localisation evaluation failed: {e}")
            xai_metrics["localisation"] = {"error": str(e)}

        return xai_metrics
