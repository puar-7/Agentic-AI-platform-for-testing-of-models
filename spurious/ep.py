import torch
import torch.nn.functional as F
from tqdm import tqdm

class ExtremalPerturbation:
    def __init__(self, similarity_fn, input_size=(112,112), num_steps=200, lr=0.1, l1_weight=0.2, tv_weight=0.1, device="cuda"):
        self.similarity_fn = similarity_fn
        self.H, self.W = input_size
        self.num_steps = num_steps
        self.lr = lr
        self.l1_weight = l1_weight
        self.tv_weight = tv_weight
        self.device = device

    def tv_loss(self, mask):
        # Total variation loss for smooth mask
        dh = torch.abs(mask[:,:,1:,:] - mask[:,:,:-1,:]).mean()
        dw = torch.abs(mask[:,:,:,1:] - mask[:,:,:,:-1]).mean()
        return dh + dw

    def explain(self, img):
        if isinstance(img, torch.Tensor):
            img = img.float()
        else:
            img = torch.from_numpy(img).float()
        img = img.to(self.device)
        if img.dim() == 3:
            img = img.unsqueeze(0)  # [1,3,H,W]

        baseline = torch.zeros_like(img)  # black baseline
        mask = torch.rand(1,1,self.H,self.W,device=self.device,requires_grad=True)

        optimizer = torch.optim.Adam([mask], lr=self.lr)

        for _ in tqdm(range(self.num_steps), desc="Extremal Perturbation"):
            optimizer.zero_grad()
            mask_clamped = mask.clamp(0,1)
            mask_exp = mask_clamped.expand_as(img)
            masked_img = img * mask_exp + baseline * (1 - mask_exp)
            score = self.similarity_fn(masked_img)
            if score.dim() > 0:
                score = score.mean()
            loss = -score + self.l1_weight * mask.mean() + self.tv_weight * self.tv_loss(mask)
            loss.backward()
            optimizer.step()

        saliency = mask.squeeze().detach()
        saliency = torch.sigmoid(10*(saliency-0.5))
        saliency = (saliency - saliency.min()) / (saliency.max()-saliency.min() + 1e-8)
        return saliency

'''import torch
import numpy as np
from tqdm import tqdm


class ExtremalPerturbation:
    """
    Extremal Perturbation explainer adapted for face verification (cosine similarity).

    Optimizes a soft mask to preserve similarity while being sparse.
    """

    def __init__(
        self,
        similarity_fn,
        input_size=(112, 112),
        num_steps=300,
        lr=0.1,
        l1_weight=0.01,
        device="cuda"
    ):
        """
        similarity_fn: callable(img_tensor) -> scalar torch tensor (requires grad)
        """
        self.similarity_fn = similarity_fn
        self.H, self.W = input_size
        self.num_steps = num_steps
        self.lr = lr
        self.l1_weight = l1_weight
        self.device = device

    def explain(self, img):
        """
        img: torch.Tensor [3, H, W]
        returns: saliency map [H, W]
        """
        img = img.to(self.device)

        # Learnable soft mask
        mask = torch.rand(
            1, 1, self.H, self.W,
            device=self.device,
            requires_grad=True
        )

        optimizer = torch.optim.Adam([mask], lr=self.lr)

        for _ in tqdm(range(self.num_steps), desc="Extremal Perturbation"):
            optimizer.zero_grad()

            # Broadcast mask to image
            masked_img = img * mask.squeeze(0)

            # Similarity must be differentiable
            score = self.similarity_fn(masked_img)

            # Loss: maximize similarity + sparsity
            loss = -score.mean() + self.l1_weight * mask.mean()
            loss.backward()

            optimizer.step()
            mask.data.clamp_(0.0, 1.0)

        # Use soft mask as saliency
        saliency = mask.squeeze().detach().cpu()
        return saliency
'''