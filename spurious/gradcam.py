import torch
import numpy as np
import cv2
from tqdm import tqdm

class GradCAM:
    """
    Grad-CAM explainer adapted for face verification (cosine similarity)
    with channel weighting.
    """

    def __init__(
        self,
        model,
        similarity_fn,
        input_size=(112, 112),
        device="cuda"
    ):
        self.model = model.to(device)
        self.similarity_fn = similarity_fn
        self.H, self.W = input_size
        self.device = device

    def explain(self, img):
        """
        img: torch.Tensor [3, H, W]
        returns: saliency map [H, W]
        """
        self.model.eval()
        img = img.unsqueeze(0).to(self.device)
        img.requires_grad_()

        # Compute similarity
        score = self.similarity_fn(img[0], grad=True)

        # Backprop
        self.model.zero_grad()
        score.backward()

        # Gradients wrt input
        grads = img.grad.data[0]  # [C, H, W]

        # Compute channel weights (global average of gradients)
        weights = grads.view(grads.shape[0], -1).mean(dim=1)  # [C]

        # Weighted sum across channels
        saliency = (grads * weights[:, None, None]).sum(dim=0)

        # Absolute value & normalization
        saliency = saliency.abs()
        saliency = saliency / (saliency.max() + 1e-8)

        return saliency.detach().cpu()
