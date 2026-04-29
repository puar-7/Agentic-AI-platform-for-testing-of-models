# explainability/lime_explainer.py
#
# LIME explainer for similarity-based retrieval systems.
# Uses centralized get_transform() and fixes the self-match bug.
#
# P3-C: Replaced hardcoded _cosine_similarity() + _similarity_predict()
# with SimilarityWrapper so Euclidean jobs are explained correctly.
# The similarity param is now accepted and threaded through to the wrapper.

import os
import numpy as np
import torch
from lime import lime_image
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.transforms import get_transform
from core.similarity_wrapper import SimilarityWrapper


class LimeSimilarityExplainer:

    def __init__(self, model, model_name="FACENET", similarity: str = "COSINE"):

        self.device = torch.device("cpu")
        torch.set_num_threads(os.cpu_count())

        self.model = model.to(self.device)
        self.model.eval()

        self.model_name = model_name.upper()
        self.explainer = lime_image.LimeImageExplainer()

        self.transform = get_transform(self.model_name)

        # P3-C: store similarity so SimilarityWrapper uses the correct metric
        self.similarity = similarity.upper()

        # Output dirs
        self.base_dir = os.path.join("outputs", "heatmaps")
        self.overlay_dir = os.path.join(self.base_dir, "overlays")
        self.mask_dir = os.path.join(self.base_dir, "masks")
        self.importance_dir = os.path.join(self.base_dir, "importance_maps")
        self.heatmap_img_dir = os.path.join(self.base_dir, "heatmap_images")

        for d in [self.overlay_dir, self.mask_dir, self.importance_dir, self.heatmap_img_dir]:
            os.makedirs(d, exist_ok=True)

    @staticmethod
    def _normalize_embeddings(embeddings):
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)
        return embeddings / norms

    def explain_image(self, image_path, target_embedding, num_samples=200, num_features=6):

        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        # P3-C FIX: build a SimilarityWrapper once per explain_image call
        # and capture it in the closure passed to LIME. This replaces the
        # hardcoded _cosine_similarity() path so Euclidean jobs are scored
        # with the correct metric.
        target_emb_numpy = target_embedding.cpu().numpy() if hasattr(target_embedding, "cpu") else target_embedding

        wrapper = SimilarityWrapper(
            model=self.model,
            target_embedding=target_emb_numpy,
            similarity=self.similarity,
            transform=self.transform,
            device=str(self.device),
        )

        def _predict(images_batch):
            """
            LIME prediction function.
            images_batch: numpy (N, H, W, C)
            Returns: (N, 1) float32 similarity scores
            """
            scores = wrapper(images_batch)
            scores = np.atleast_1d(np.array(scores, dtype=np.float32))
            return scores.reshape(-1, 1)

        explanation = self.explainer.explain_instance(
            image_np,
            _predict,
            top_labels=1,
            hide_color=0,
            num_samples=num_samples
        )

        highlighted, segmentation_mask = explanation.get_image_and_mask(
            label=0,
            positive_only=False,
            num_features=num_features,
            hide_rest=False
        )

        filename = os.path.splitext(os.path.basename(image_path))[0]

        Image.fromarray(highlighted).save(
            os.path.join(self.overlay_dir, f"{filename}_overlay.jpg")
        )

        np.save(
            os.path.join(self.mask_dir, f"{filename}_mask.npy"),
            segmentation_mask.astype(np.int32)
        )

        # Importance map
        importance_map = np.zeros(segmentation_mask.shape, dtype=np.float32)

        for sp, w in explanation.local_exp[0]:
            importance_map[segmentation_mask == sp] = w

        # Normalize
        min_val, max_val = importance_map.min(), importance_map.max()
        if max_val - min_val > 1e-8:
            importance_map = (importance_map - min_val) / (max_val - min_val)
        else:
            importance_map = np.zeros_like(importance_map)

        np.save(
            os.path.join(self.importance_dir, f"{filename}_importance.npy"),
            importance_map
        )

        plt.figure()
        plt.imshow(importance_map, cmap="jet")
        plt.axis("off")
        plt.savefig(
            os.path.join(self.heatmap_img_dir, f"{filename}_heatmap.jpg"),
            bbox_inches="tight", pad_inches=0
        )
        plt.close()

    def explain_dataset(self, image_paths, embeddings, index, max_images=1000, num_samples=200):

        total = min(len(image_paths), max_images)

        # P3-C FIX: only L2-normalize for COSINE; for EUCLIDEAN keep raw
        # magnitudes so the index and SimilarityWrapper agree on distances.
        if self.similarity == "COSINE":
            embeddings = self._normalize_embeddings(embeddings)

        for idx in tqdm(range(total)):

            image_path = image_paths[idx]
            filename = os.path.splitext(os.path.basename(image_path))[0]

            importance_path = os.path.join(self.importance_dir, f"{filename}_importance.npy")
            if os.path.exists(importance_path):
                continue

            query = embeddings[idx].reshape(1, -1).astype(np.float32)

            # FIX: Search for 2 to skip self-match
            D, I = index.search(query, 2)

            if len(I[0]) < 2:
                continue

            top_index = next((c for c in I[0] if c != idx), None)
            if top_index is None:
                continue

            target_embedding = torch.tensor(
                embeddings[top_index], dtype=torch.float32
            ).unsqueeze(0)

            self.explain_image(image_path, target_embedding, num_samples)
