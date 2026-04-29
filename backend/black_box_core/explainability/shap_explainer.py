# explainability/shap_explainer.py
#
# SHAP Explainer for Retrieval Systems.
# Uses SimilarityWrapper for consistent scoring across all methods.

import os
import numpy as np
import torch
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

from utils.transforms import get_transform
from core.similarity_wrapper import SimilarityWrapper


class ShapSimilarityExplainer:
    """
    SHAP Explainer for Retrieval Systems

    - Uses SimilarityWrapper (consistent with LIME/RISE)
    - Saves importance map (.npy)  <-- REQUIRED for metrics
    - Saves heatmap image
    - Resume-safe
    - Stable normalization
    - Works for ResNet / FaceNet / VGGFace
    """

    # ----------------------------------------------------------
    # INIT
    # ----------------------------------------------------------

    def __init__(self, model, model_name="RESNET", similarity: str = "COSINE"):

        self.device = torch.device("cpu")

        self.model = model.to(self.device)
        self.model.eval()

        self.model_name = model_name.upper()
        self.transform = get_transform(self.model_name)

        # P3-A: store similarity so SimilarityWrapper uses the correct metric
        self.similarity = similarity.upper()

        # ------------------------------------------------------
        # OUTPUT DIRECTORIES
        # ------------------------------------------------------

        self.base_dir = os.path.join("outputs", "heatmaps_shap")

        self.importance_dir = os.path.join(self.base_dir, "importance_maps")
        self.heatmap_img_dir = os.path.join(self.base_dir, "heatmap_images")

        os.makedirs(self.importance_dir, exist_ok=True)
        os.makedirs(self.heatmap_img_dir, exist_ok=True)

    # ----------------------------------------------------------
    # NORMALIZE EMBEDDINGS
    # ----------------------------------------------------------

    @staticmethod
    def _normalize_embeddings(embeddings):
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)
        return embeddings / norms

    # ----------------------------------------------------------
    # SINGLE IMAGE EXPLANATION
    # ----------------------------------------------------------

    def explain_image(
        self,
        image_path,
        target_embedding,
        num_samples=50
    ):

        filename = os.path.splitext(os.path.basename(image_path))[0]

        importance_path = os.path.join(
            self.importance_dir,
            f"{filename}_importance.npy"
        )

        # ------------------------------------------------------
        # RESUME SAFE
        # ------------------------------------------------------
        if os.path.exists(importance_path):
            return

        # ------------------------------------------------------
        # LOAD IMAGE
        # ------------------------------------------------------
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        # ------------------------------------------------------
        # BUILD SIMILARITY WRAPPER
        # ------------------------------------------------------
        # P3-A FIX: pass self.similarity so Euclidean jobs score correctly
        wrapper = SimilarityWrapper(
            model=self.model,
            target_embedding=target_embedding.cpu().numpy(),
            similarity=self.similarity,
            transform=self.transform
        )

        # ------------------------------------------------------
        # SHAP EXPLAINER
        # ------------------------------------------------------
        masker = shap.maskers.Image("inpaint_telea", image_np.shape)

        explainer = shap.Explainer(wrapper, masker)

        shap_values = explainer(
            np.expand_dims(image_np, axis=0),
            max_evals=num_samples,
            batch_size=10
        )

        # ------------------------------------------------------
        # EXTRACT IMPORTANCE MAP
        # ------------------------------------------------------
        values = shap_values.values[0]  # (H, W, C)

        # Convert to grayscale importance
        importance_map = np.mean(np.abs(values), axis=2)

        # ------------------------------------------------------
        # NORMALIZE [0, 1]
        # ------------------------------------------------------
        min_val = importance_map.min()
        max_val = importance_map.max()

        if max_val - min_val > 1e-8:
            importance_map = (importance_map - min_val) / (max_val - min_val)
        else:
            importance_map = np.zeros_like(importance_map)

        importance_map = importance_map.astype(np.float32)

        # ------------------------------------------------------
        # SAVE NUMERICAL MAP
        # ------------------------------------------------------
        np.save(importance_path, importance_map)

        # ------------------------------------------------------
        # SAVE HEATMAP IMAGE
        # ------------------------------------------------------
        plt.figure()
        plt.imshow(importance_map, cmap="jet")
        plt.axis("off")

        heatmap_path = os.path.join(
            self.heatmap_img_dir,
            f"{filename}_heatmap.jpg"
        )

        plt.savefig(heatmap_path, bbox_inches="tight", pad_inches=0)
        plt.close()

    # ----------------------------------------------------------
    # DATASET EXPLANATION
    # ----------------------------------------------------------

    def explain_dataset(
        self,
        image_paths,
        embeddings,
        index,
        max_images=100,
        num_samples=50
    ):

        total_images = min(len(image_paths), max_images)

        print(f"Generating SHAP explanations for {total_images} images...")

        # P3-A FIX: only L2-normalize for COSINE; for EUCLIDEAN keep raw
        # magnitudes so the index and SimilarityWrapper agree on distances.
        if self.similarity == "COSINE":
            embeddings = self._normalize_embeddings(embeddings)

        for idx in tqdm(range(total_images)):

            image_path = image_paths[idx]

            # ------------------------------------------------------
            # GET NON-SELF NEAREST NEIGHBOR
            # ------------------------------------------------------
            query_embedding = embeddings[idx].reshape(1, -1).astype(np.float32)

            D, I = index.search(query_embedding, 2)

            # Safety check
            if len(I[0]) < 2:
                continue

            top_index = None
            for candidate in I[0]:
                if candidate != idx:
                    top_index = candidate
                    break

            if top_index is None:
                continue

            # ------------------------------------------------------
            # TARGET EMBEDDING
            # ------------------------------------------------------
            target_embedding = torch.tensor(
                embeddings[top_index],
                dtype=torch.float32
            ).unsqueeze(0)

            # ------------------------------------------------------
            # RUN EXPLANATION
            # ------------------------------------------------------
            self.explain_image(
                image_path=image_path,
                target_embedding=target_embedding,
                num_samples=num_samples
            )

        print("All SHAP outputs saved successfully.")
