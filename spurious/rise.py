import torch
import numpy as np
import cv2
from tqdm import tqdm

def to_tensor_img(x, device):
    """
    Converts [H,W,C] numpy → [C,H,W] torch on device
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).permute(2,0,1).float()
    x = torch.clamp(x, 0.0, 1.0)
    return x.to(device)

class RISE:
    """
    RISE explainer adapted for face verification (cosine similarity).
    """

    def __init__(
        self,
        similarity_fn,
        input_size=(112, 112),
        n_masks=500,
        mask_resolution=8,
        p=0.5,
        device="cuda"
    ):
        """
        similarity_fn: callable(img_tensor) -> scalar similarity
        """
        self.similarity_fn = similarity_fn
        self.H, self.W = input_size
        self.n_masks = n_masks
        self.mask_resolution = mask_resolution
        self.p = p
        self.device = device

    def _generate_masks(self):
        """
        Generate random binary masks and upsample to input resolution.
        """
        masks = torch.bernoulli(
            torch.full(
                (self.n_masks, self.mask_resolution, self.mask_resolution),
                self.p
            )
        )

        masks = torch.nn.functional.interpolate(
            masks.unsqueeze(1),
            size=(self.H, self.W),
            mode="bilinear",
            align_corners=False
        ).squeeze(1)

        return masks.to(self.device)

    @torch.no_grad()
    def explain(self, img):
        """
        img: torch.Tensor [3, H, W]
        returns: saliency map [H, W]
        """
        img = to_tensor_img(img, device=self.device)
        masks = self._generate_masks()

        scores = []
        for m in tqdm(masks, desc="RISE masks"):
            masked_img = img * m.unsqueeze(0)
            score = self.similarity_fn(masked_img)
            scores.append(score)

        scores = torch.tensor(scores, device=self.device)

        # Weighted sum
        saliency = torch.sum(masks * scores[:, None, None], dim=0)
        saliency = saliency / (scores.sum() + 1e-8)
        print(saliency.shape)
        return saliency.detach().cpu()