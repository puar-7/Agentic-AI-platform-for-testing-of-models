import torch
import numpy as np
import cv2
from tqdm import tqdm


class OcclusionSensitivity:
    """
    Smooth Occlusion Sensitivity for face verification (cosine similarity).
    Produces smooth, normalized saliency maps.
    """

    def __init__(
        self,
        similarity_fn,
        input_size=(112, 112),
        patch_size=16,
        stride=8,
        occlusion_value=0.0,
        device="cuda",
        smooth=True
    ):
        self.similarity_fn = similarity_fn
        self.H, self.W = input_size
        self.patch_size = patch_size
        self.stride = stride
        self.occlusion_value = occlusion_value
        self.device = device
        self.smooth = smooth

    def _to_tensor(self, img):
        """
        Converts input to torch.Tensor [3,H,W]
        """
        if isinstance(img, np.ndarray):
            if img.ndim == 3:  # HWC
                img = torch.from_numpy(img).permute(2, 0, 1).float()
            else:
                raise ValueError("Expected image shape (H, W, C)")
        return img

    @torch.no_grad()
    def explain(self, img):
        """
        Returns smooth saliency map [H, W] (numpy)
        """
        img = self._to_tensor(img).to(self.device)

        base_score = self.similarity_fn(img)
        if isinstance(base_score, torch.Tensor):
            base_score = base_score.item()

        saliency = torch.zeros(self.H, self.W, device=self.device)
        count = torch.zeros_like(saliency)

        ps = self.patch_size

        for y in tqdm(range(0, self.H - ps + 1, self.stride), desc="Rows"):
            for x in range(0, self.W - ps + 1, self.stride):

                occluded = img.clone()
                occluded[:, y:y+ps, x:x+ps] = self.occlusion_value

                score = self.similarity_fn(occluded)
                if isinstance(score, torch.Tensor):
                    score = score.item()

                delta = base_score - score

                saliency[y:y+ps, x:x+ps] += delta
                count[y:y+ps, x:x+ps] += 1

        # 🔑 Normalize overlapping contributions
        saliency = saliency / (count + 1e-8)

        saliency = saliency.detach().cpu().numpy()

        # 🔥 Normalize to [0,1]
        saliency = saliency - saliency.min()
        saliency = saliency / (saliency.max() + 1e-8)

        # ✨ Smooth for visualization
        if self.smooth:
            saliency = cv2.GaussianBlur(saliency, (11, 11), 0)

        return saliency

    def overlay(self, img, saliency, alpha=0.5):
        """
        Creates smooth heatmap overlay on image
        img: numpy (H,W,C) [0-255]
        saliency: [H,W]
        """
        if isinstance(img, torch.Tensor):
            img = img.permute(1, 2, 0).cpu().numpy()

        img = img.astype(np.uint8)

        heatmap = cv2.applyColorMap(
            np.uint8(255 * saliency),
            cv2.COLORMAP_JET
        )

        overlay = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)

        return overlay

'''import torch
import numpy as np
import cv2
from tqdm import tqdm

class OcclusionSensitivity:
    """
    Occlusion Sensitivity explainer adapted for face verification
    using cosine similarity.
    """

    def __init__(
        self,
        similarity_fn,
        input_size=(112, 112),
        patch_size=8,
        stride=8,
        occlusion_value=0.0,
        device="cuda"
    ):
        """
        similarity_fn: callable(img_tensor) -> scalar similarity
        """
        self.similarity_fn = similarity_fn
        self.H, self.W = input_size
        self.patch_size = patch_size
        self.stride = stride
        self.occlusion_value = occlusion_value
        self.device = device

    @torch.no_grad()
    def explain(self, img):
        """
        img: torch.Tensor [3, H, W]
        returns: saliency map [H, W]
        """
        img = img.to(self.device)

        # Baseline similarity (no occlusion)
        base_score = self.similarity_fn(img)

        saliency = torch.zeros(self.H, self.W, device=self.device)

        for y in tqdm(
            range(0, self.H - self.patch_size + 1, self.stride),
            desc="Occlusion rows"
        ):
            for x in range(0, self.W - self.patch_size + 1, self.stride):
                occluded_img = img.clone()
                occluded_img[
                    :,
                    y:y + self.patch_size,
                    x:x + self.patch_size
                ] = self.occlusion_value

                score = self.similarity_fn(occluded_img)
                delta = base_score - score

                saliency[
                    y:y + self.patch_size,
                    x:x + self.patch_size
                ] += delta

        return saliency.detach().cpu()'''
