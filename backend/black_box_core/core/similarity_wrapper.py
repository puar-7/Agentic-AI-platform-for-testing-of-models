# similarity_wrapper.py
#
# Converts embedding model into scalar similarity function.
# Used by LIME, SHAP, RISE, and faithfulness evaluation.
#
# Key fixes over original:
#   - Converts numpy images to PIL before transform (prevents crash)
#   - Explicitly places model on device at init

import torch
import numpy as np
import faiss
from PIL import Image


class SimilarityWrapper:
    """
    Converts embedding model into scalar similarity function.

    Used in:
        - LIME
        - SHAP
        - RISE
        - Faithfulness evaluation

    Input:
        image (numpy H,W,3 or batch N,H,W,3)

    Output:
        similarity score (scalar or batch)
    """

    SUPPORTED_SIMILARITIES = ["COSINE", "EUCLIDEAN"]

    def __init__(
        self,
        model,
        target_embedding: np.ndarray,
        similarity: str = "COSINE",
        device: str = None,
        transform=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()

        self.similarity = similarity.upper()
        self.transform = transform  # MUST come from outside

        if self.similarity not in self.SUPPORTED_SIMILARITIES:
            raise ValueError(
                f"Similarity must be one of {self.SUPPORTED_SIMILARITIES}"
            )

        # Store target embedding
        self.target_embedding = target_embedding.astype("float32").reshape(1, -1)

        if self.similarity == "COSINE":
            faiss.normalize_L2(self.target_embedding)

    # ----------------------------------------------------------
    # CORE CALL
    # ----------------------------------------------------------

    @torch.no_grad()
    def __call__(self, image_numpy: np.ndarray):
        """
        Handles both single image and batch input.
        """

        # ------------------------------------------------------
        # Ensure batch format
        # ------------------------------------------------------
        if image_numpy.ndim == 3:
            image_numpy = np.expand_dims(image_numpy, axis=0)

        batch_size = image_numpy.shape[0]

        # ------------------------------------------------------
        # Preprocess images
        # ------------------------------------------------------
        processed_images = []

        for img in image_numpy:
            # CRITICAL FIX: Always convert to PIL before transform
            img_pil = Image.fromarray(img.astype(np.uint8))

            if self.transform:
                img_tensor = self.transform(img_pil)
            else:
                img_tensor = torch.tensor(img).permute(2, 0, 1).float() / 255.0

            processed_images.append(img_tensor)

        image_tensor = torch.stack(processed_images).to(self.device)

        # ------------------------------------------------------
        # Extract embeddings
        # ------------------------------------------------------
        embeddings = self.model(image_tensor)
        embeddings = embeddings.detach().cpu().numpy().astype("float32")

        # ------------------------------------------------------
        # Compute similarity
        # ------------------------------------------------------
        if self.similarity == "COSINE":
            faiss.normalize_L2(embeddings)
            scores = np.dot(embeddings, self.target_embedding.T).squeeze()

        else:  # EUCLIDEAN
            distances = np.linalg.norm(
                embeddings - self.target_embedding, axis=1
            )
            scores = -distances  # higher is better

        # ------------------------------------------------------
        # Output formatting
        # ------------------------------------------------------
        if batch_size == 1:
            return np.atleast_1d(scores)

        return scores
