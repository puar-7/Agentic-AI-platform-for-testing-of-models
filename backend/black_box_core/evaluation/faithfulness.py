# evaluation/faithfulness.py
#
# Faithfulness metric for explanation maps.
# Measures whether removing important pixels causes similarity to drop.
# Higher drop = better (more faithful) explanation.

import os
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from utils.transforms import get_transform
from core.similarity_wrapper import SimilarityWrapper


class FaithfulnessEvaluator:
    """
    Faithfulness Metric for Explanation Maps

    Idea:
        Remove important pixels → similarity should decrease

    Output:
        Higher drop → better explanation
    """

    def __init__(
        self,
        model,
        model_name,
        image_paths,
        embeddings,
        index,
        importance_dir,
        device=None,
        top_percent=0.1,
        similarity: str = "COSINE",
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(self.device)
        self.model.eval()

        self.model_name = model_name.upper()
        self.transform = get_transform(self.model_name)

        self.image_paths = image_paths
        self.embeddings = embeddings
        self.index = index
        self.importance_dir = importance_dir
        self.top_percent = top_percent

        # P3-D: store similarity so SimilarityWrapper uses the correct metric
        self.similarity = similarity.upper()

    # ----------------------------------------------------------
    # GET NON-SELF NEIGHBOR
    # ----------------------------------------------------------

    def _get_target_embedding(self, idx):
        query_embedding = self.embeddings[idx].reshape(1, -1).astype(np.float32)

        D, I = self.index.search(query_embedding, 2)

        for candidate in I[0]:
            if candidate != idx:
                return self.embeddings[candidate]

        return None

    # ----------------------------------------------------------
    # APPLY MASK (REMOVE IMPORTANT PIXELS)
    # ----------------------------------------------------------

    def _mask_image(self, image_np, importance_map):
        """
        Remove top important pixels (set to 0)
        """

        flat = importance_map.flatten()
        k = int(len(flat) * self.top_percent)

        if k == 0:
            return image_np

        threshold = np.partition(flat, -k)[-k]

        mask = importance_map >= threshold

        # Remove important pixels (black them out)
        masked_image = image_np.copy()
        masked_image[mask] = 0

        return masked_image

    # ----------------------------------------------------------
    # SINGLE IMAGE SCORE
    # ----------------------------------------------------------

    def _compute_faithfulness(self, image_path, importance_map, target_embedding):
        """
        Computes similarity drop
        """

        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)

        # P3-D FIX: pass self.similarity so Euclidean jobs score correctly
        wrapper = SimilarityWrapper(
            model=self.model,
            target_embedding=target_embedding.reshape(1, -1),
            similarity=self.similarity,
            transform=self.transform
        )

        # Original score
        original_score = wrapper(image_np)

        # Masked image
        masked_image = self._mask_image(image_np, importance_map)

        # New score
        masked_score = wrapper(masked_image)

        # Drop
        drop = original_score - masked_score

        return float(drop)

    # ----------------------------------------------------------
    # RUN OVER DATASET
    # ----------------------------------------------------------

    def evaluate(self, max_images=100):

        scores = []

        total = min(len(self.image_paths), max_images)

        print(f"Evaluating faithfulness on {total} images...")

        for idx in tqdm(range(total)):

            image_path = self.image_paths[idx]

            filename = os.path.splitext(os.path.basename(image_path))[0]

            importance_path = os.path.join(
                self.importance_dir,
                f"{filename}_importance.npy"
            )

            if not os.path.exists(importance_path):
                continue

            importance_map = np.load(importance_path)

            # Get correct target (non-self)
            target_embedding = self._get_target_embedding(idx)

            if target_embedding is None:
                continue

            score = self._compute_faithfulness(
                image_path,
                importance_map,
                target_embedding
            )

            scores.append(score)

        # ------------------------------------------------------
        # FINAL RESULTS
        # ------------------------------------------------------

        if len(scores) == 0:
            return {
                "faithfulness_mean": 0.0,
                "faithfulness_std": 0.0,
                "num_samples": 0
            }

        results = {
            "faithfulness_mean": float(np.mean(scores)),
            "faithfulness_std": float(np.std(scores)),
            "num_samples": len(scores)
        }

        return results
