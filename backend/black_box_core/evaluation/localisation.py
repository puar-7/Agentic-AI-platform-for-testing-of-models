# evaluation/localisation.py
#
# Computes localisation quality of explanation heatmaps.
# Measures how spatially concentrated the important regions are.
# HIGH score → focused explanation (good)
# LOW score  → scattered explanation (bad)

import os
import numpy as np
from tqdm import tqdm


class LocalisationEvaluator:
    """
    Computes localisation quality of explanation heatmaps.

    Metric:
        - Take top-K% important pixels
        - Measure spatial concentration

    Output:
        score in [0,1]
            HIGH → focused explanation (good)
            LOW  → scattered explanation (bad)
    """

    def __init__(self, importance_dir, top_percent=0.1):
        self.importance_dir = importance_dir
        self.top_percent = top_percent

    # ----------------------------------------------------------
    # CORE METRIC
    # ----------------------------------------------------------

    def _compute_localisation_score(self, importance_map):
        """
        Measures how concentrated high-importance pixels are.
        """

        flat = importance_map.flatten()

        # Number of top pixels
        k = int(len(flat) * self.top_percent)

        if k == 0:
            return 0.0

        # Get threshold for top-k pixels
        threshold = np.partition(flat, -k)[-k]

        # Binary mask of top pixels
        mask = importance_map >= threshold

        # Get coordinates
        coords = np.column_stack(np.where(mask))

        if len(coords) < 2:
            return 0.0

        # Compute spatial spread (variance)
        variance = np.var(coords, axis=0).mean()

        # Normalize
        h, w = importance_map.shape
        max_variance = (h ** 2 + w ** 2) / 12  # theoretical max

        score = 1.0 - (variance / max_variance)

        # Clamp
        score = float(np.clip(score, 0.0, 1.0))

        return score

    # ----------------------------------------------------------
    # RUN OVER DIRECTORY
    # ----------------------------------------------------------

    def evaluate(self):
        """
        Computes localisation score for all saved heatmaps
        """

        files = [
            f for f in os.listdir(self.importance_dir)
            if f.endswith(".npy")
        ]

        if len(files) == 0:
            return {
                "localisation_mean": 0.0,
                "localisation_std": 0.0,
                "num_samples": 0
            }

        scores = []

        print(f"Evaluating localisation on {len(files)} images...")

        for file in tqdm(files):
            path = os.path.join(self.importance_dir, file)

            importance_map = np.load(path)

            score = self._compute_localisation_score(importance_map)
            scores.append(score)

        # ------------------------------------------------------
        # FINAL METRICS
        # ------------------------------------------------------

        results = {
            "localisation_mean": float(np.mean(scores)),
            "localisation_std": float(np.std(scores)),
            "num_samples": len(scores)
        }

        return results
