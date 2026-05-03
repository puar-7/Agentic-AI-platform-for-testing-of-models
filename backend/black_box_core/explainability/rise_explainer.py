# explainability/rise_explainer.py
#
# RISE Explainer for Similarity-Based Retrieval Systems.
# Sampling-based saliency maps using random binary masks.

import os
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.transforms import get_transform
from core.similarity_wrapper import SimilarityWrapper


class RiseSimilarityExplainer:
    """
    RISE Explainer for Similarity-Based Retrieval Systems

    - Sampling-based saliency maps
    - Uses SimilarityWrapper (consistent pipeline)
    - Saves importance map (.npy)  <-- REQUIRED for metrics
    - Saves heatmap image
    - Resume-safe
    - Efficient batching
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

        # P3-B: store similarity so SimilarityWrapper uses the correct metric
        self.similarity = similarity.upper()

        # ------------------------------------------------------
        # OUTPUT DIRECTORIES
        # ------------------------------------------------------

        self.base_dir = os.path.join("outputs", "heatmaps_rise")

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
    # GENERATE RANDOM MASKS
    # ----------------------------------------------------------

    def _generate_masks(self, h, w, N=500, s=8, p=0.5):
        """
        Generate random binary masks (RISE core idea)
        """
        cell_size = np.ceil(np.array([h, w]) / s).astype(int)

        masks = []

        for _ in range(N):
            grid = (np.random.rand(s, s) < p).astype(np.float32)

            mask = np.kron(grid, np.ones((cell_size[0], cell_size[1])))

            mask = mask[:h, :w]

            masks.append(mask)

        return np.stack(masks, axis=0)  # (N, H, W)

    # ----------------------------------------------------------
    # SINGLE IMAGE EXPLANATION
    # ----------------------------------------------------------

    def explain_image(
        self,
        image_path,
        target_embedding,
        num_samples=500,
        mask_prob=0.5,
        batch_size=32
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
        image_np = np.array(image).astype(np.float32)

        h, w, _ = image_np.shape

        # ------------------------------------------------------
        # GENERATE MASKS
        # ------------------------------------------------------
        masks = self._generate_masks(h, w, N=num_samples, p=mask_prob)

        # ------------------------------------------------------
        # BUILD WRAPPER
        # ------------------------------------------------------
        # P3-B FIX: pass self.similarity so Euclidean jobs score correctly
        wrapper = SimilarityWrapper(
            model=self.model,
            target_embedding=target_embedding.cpu().numpy(),
            similarity=self.similarity,
            transform=self.transform
        )

        # ------------------------------------------------------
        # APPLY MASKS IN BATCHES
        # ------------------------------------------------------
        scores_list = []

        for i in range(0, num_samples, batch_size):

            batch_masks = masks[i:i + batch_size]

            masked_images = image_np * batch_masks[..., None]
            masked_images = masked_images.astype(np.uint8)

            scores = wrapper(masked_images)
            scores = np.array(scores, dtype=np.float32)

            scores_list.append(scores)

        scores = np.concatenate(scores_list, axis=0).reshape(-1, 1, 1)

        # ------------------------------------------------------
        # COMPUTE IMPORTANCE MAP
        # ------------------------------------------------------
        importance_map = np.sum(masks * scores, axis=0)

        importance_map = importance_map / (num_samples * mask_prob)

        # ------------------------------------------------------
        # NORMALIZE [0,1]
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
        num_samples=500
    ):

        total_images = min(len(image_paths), max_images)

        print(f"Generating RISE explanations for {total_images} images...")

        # P3-B FIX: only L2-normalize for COSINE; for EUCLIDEAN keep raw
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

        print("All RISE outputs saved successfully.")
