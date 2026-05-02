import torch
from typing import Callable
from scipy.stats import spearmanr

# =========================================================
# Utilities
# =========================================================

def to_tensor(x):
    """Safely convert numpy → torch"""
    if isinstance(x, torch.Tensor):
        return x.clone()
    return torch.from_numpy(x).float()

def normalize(x: torch.Tensor):
    x_min = x.min()
    x_max = x.max()
    return (x - x_min) / (x_max - x_min + 1e-8)

def ensure_2d_attribution(A: torch.Tensor):
    """
    Ensure attribution is [H,W]
    Accepts: [H,W], [1,H,W], [3,H,W], [H,W,3]
    """
    if A.ndim == 3:
        if A.shape[0] in [1, 3]:  # [C,H,W]
            A = A.mean(dim=0)
        else:  # [H,W,C]
            A = A.mean(dim=-1)
    return A

def apply_mask(img: torch.Tensor, keep_mask_2d: torch.Tensor, mode="blur"):
    """
    img: [3,H,W]
    keep_mask_2d: [H,W]
    """
    if keep_mask_2d.ndim == 2:
        keep_mask = keep_mask_2d.unsqueeze(0).repeat(3,1,1)
    else:
        keep_mask = keep_mask_2d

    if mode == "zero":
        return img * keep_mask

    elif mode == "blur":
        import cv2
        img_cv = img.permute(1,2,0).cpu().numpy()
        blurred = cv2.GaussianBlur(img_cv, (31,31), 0)
        blurred = torch.from_numpy(blurred).permute(2,0,1).to(img.device)
        return img * keep_mask + blurred * (1 - keep_mask)

    else:
        raise ValueError(f"Unknown mode: {mode}")


# =========================================================
# Core Evaluator
# =========================================================

class FaithfulnessEvaluator:

    def __init__(self,
                 sim_fn: Callable,
                 image,
                 attribution,
                 perturb_mode="blur"):

        self.sim_fn = sim_fn

        # -------------------------
        # Safe conversions
        # -------------------------
        self.x = to_tensor(image)

        A = to_tensor(attribution)
        A = ensure_2d_attribution(A)
        A = normalize(A)

        # Optional denoising (recommended)
        A = torch.where(A > A.mean(), A, torch.zeros_like(A))

        self.A = A
        self.mode = perturb_mode

        self.S0 = float(sim_fn(self.x))

        self.H, self.W = A.shape
        self.N = self.H * self.W

        # Pre-sort attribution indices
        self.indices = torch.argsort(self.A.flatten(), descending=True)


    # -----------------------------------------------------
    # Top-k Drop
    # -----------------------------------------------------
    def topk_drop(self, k_frac):
        k = max(1, int(k_frac * self.N))

        mask = torch.ones(self.N, device=self.x.device)
        mask[self.indices[:k]] = 0
        mask = mask.view(self.H, self.W)

        x_pert = apply_mask(self.x, mask, self.mode)

        drop = self.S0 - self.sim_fn(x_pert)
        return drop / (abs(self.S0) + 1e-8)


    # -----------------------------------------------------
    # Deletion Curve
    # -----------------------------------------------------
    def deletion_curve(self, steps=50):
        fractions = torch.linspace(0, 1, steps)
        sims = []

        for f in fractions:
            k = int(f.item() * self.N)

            mask = torch.ones(self.N, device=self.x.device)
            if k > 0:
                mask[self.indices[:k]] = 0

            mask = mask.view(self.H, self.W)
            x_pert = apply_mask(self.x, mask, self.mode)

            sims.append(self.sim_fn(x_pert))

        sims = torch.tensor(sims)

        # Normalize similarity
        sims_norm = sims / (abs(self.S0) + 1e-8)

        return fractions, sims_norm


    # -----------------------------------------------------
    # Insertion Curve
    # -----------------------------------------------------
    def insertion_curve(self, steps=50):
        fractions = torch.linspace(0, 1, steps)
        sims = []

        for f in fractions:
            k = int(f.item() * self.N)

            mask = torch.zeros(self.N, device=self.x.device)
            if k > 0:
                mask[self.indices[:k]] = 1

            mask = mask.view(self.H, self.W)
            x_ins = apply_mask(self.x, mask, "zero")

            sims.append(self.sim_fn(x_ins))

        sims = torch.tensor(sims)

        sims_norm = sims / (abs(self.S0) + 1e-8)

        return fractions, sims_norm


    # -----------------------------------------------------
    # AOPC
    # -----------------------------------------------------
    def compute_aopc(self, deletion_sims):
        return torch.mean(1 - deletion_sims)


    # -----------------------------------------------------
    # Spearman Correlation
    # -----------------------------------------------------
    def compute_spearman(self, fractions, deletion_sims):
        return spearmanr(fractions.numpy(), deletion_sims.numpy()).correlation


    # -----------------------------------------------------
    # Master Evaluation
    # -----------------------------------------------------
    def evaluate(self, steps=50):

        f_del, sim_del = self.deletion_curve(steps)
        f_ins, sim_ins = self.insertion_curve(steps)

        top5 = self.topk_drop(0.05)
        top10 = self.topk_drop(0.10)
        top20 = self.topk_drop(0.20)

        auc_del = torch.trapz(sim_del, f_del)
        auc_ins = torch.trapz(sim_ins, f_ins)

        aopc = self.compute_aopc(sim_del)
        spearman_corr = self.compute_spearman(f_del, sim_del)

        return {
            "top5_drop": float(top5),
            "top10_drop": float(top10),
            "top20_drop": float(top20),

            "AOPC": float(aopc),

            "deletion_auc": float(auc_del),
            "insertion_auc": float(auc_ins),

            "spearman": float(spearman_corr),

            "curves": {
                "fractions": f_del,
                "deletion": sim_del,
                "insertion": sim_ins
            }
        }


# =========================================================
# Master API
# =========================================================

def evaluate_faithfulness(sim_fn, image, attribution, perturb_mode="blur"):
    evaluator = FaithfulnessEvaluator(sim_fn, image, attribution, perturb_mode)
    return evaluator.evaluate()


# =========================================================
# Dummy Driver
# =========================================================

if __name__ == "__main__":
    import numpy as np

    H, W = 112, 112

    img = np.random.rand(3, H, W).astype(np.float32)
    attribution = np.random.rand(H, W).astype(np.float32)

    def sim_fn(x: torch.Tensor):
        x_flat = x.flatten()
        y_flat = torch.tensor(img).flatten()

        sim = torch.dot(x_flat, y_flat) / (torch.norm(x_flat) * torch.norm(y_flat) + 1e-8)
        return float(torch.clamp(sim, 0, 1))

    out = evaluate_faithfulness(sim_fn, img, attribution)

    for k, v in out.items():
        if k != "curves":
            print(f"{k}: {v}")

'''import torch
from typing import Dict, Callable
from scipy.stats import spearmanr
from tqdm import tqdm

# =========================================================
# Utilities
# =========================================================

def normalize(x: torch.Tensor):
    x_min = x.min()
    x_max = x.max()
    return (x - x_min) / (x_max - x_min + 1e-8)

def normalize_region_mask(mask: torch.Tensor, H: int, W: int):
    """
    Ensures region mask is strictly [H, W]
    Accepts: [H,W], [1,H,W], [3,H,W], [H,W,3]
    """
    if mask.ndim == 3:
        mask = mask.mean(dim=0)
    if mask.shape != (H, W):
        mask = torch.nn.functional.interpolate(mask.unsqueeze(0).unsqueeze(0),
                                               size=(H, W),
                                               mode='nearest').squeeze(0).squeeze(0)
    return (mask > 0.5).float()

def apply_mask(img: torch.Tensor, keep_mask_2d: torch.Tensor, mode="zero"):
    """
    img: [3,H,W] tensor
    keep_mask_2d: [H,W] tensor
    """
    if keep_mask_2d.ndim == 2:
        keep_mask = keep_mask_2d.unsqueeze(0).repeat(3,1,1)
    elif keep_mask_2d.ndim == 3 and keep_mask_2d.shape[0] != 3:
        keep_mask = keep_mask_2d.permute(2,0,1)
    else:
        keep_mask = keep_mask_2d

    if mode == "zero":
        return img * keep_mask
    elif mode == "blur":
        # Convert to CPU float for OpenCV blur
        img_cv = img.permute(1,2,0).cpu().numpy()
        blurred = torch.from_numpy(cv2.GaussianBlur(img_cv, (31,31), 0)).permute(2,0,1).to(img.device)
        return img * keep_mask + blurred * (1 - keep_mask)
    else:
        raise ValueError(f"Unknown mode: {mode}")

def topk_from_region(attr: torch.Tensor, region_mask: torch.Tensor, frac: float):
    """
    Select top-k attribution pixels inside a region
    attr, region_mask: [H,W] tensors
    """
    scores = attr * region_mask
    flat = scores[region_mask > 0]
    if flat.numel() == 0:
        return torch.zeros_like(region_mask)
    k = max(1, int(flat.numel() * frac))
    thresh = torch.topk(flat, k=k).values.min()
    return ((scores >= thresh) & (region_mask > 0)).float()


# =========================================================
# Region-wise Faithfulness Evaluator (Tensor Version)
# =========================================================

class RegionFaithfulnessEvaluator:

    def __init__(self,
                 sim_fn: Callable,
                 image: torch.Tensor,         # [3,H,W]
                 attribution: torch.Tensor,   # [H,W]
                 region_masks: Dict[str, torch.Tensor],
                 perturb_mode="zero"):

        self.sim_fn = sim_fn
        self.x = image.clone()
        H, W = attribution.shape
        self.A = normalize(attribution.clone())

        # Normalize all region masks ONCE
        self.regions = {k: normalize_region_mask(v.clone(), H, W)
                        for k,v in region_masks.items()}

        self.S0 = float(sim_fn(self.x))
        self.mode = perturb_mode

    # -----------------------------------------------------
    def faithfulness_correlation(self, region, steps=15):
        M = self.regions[region]
        scores, drops = [], []

        for frac in torch.linspace(0.05, 0.5, steps):
            m = topk_from_region(self.A, M, frac.item())
            x_pert = apply_mask(self.x, 1 - m, self.mode)
            drop = self.S0 - self.sim_fn(x_pert)
            scores.append(float(self.A[m==1].mean()) if torch.any(m) else 0.0)
            drops.append(drop)
        return spearmanr(scores, drops).correlation

    def deletion_curve(self, region, steps=20):
        M = self.regions[region]
        sims = []
        for frac in torch.linspace(0.05, 1.0, steps):
            m = topk_from_region(self.A, M, frac.item())
            x_pert = apply_mask(self.x, 1 - m, self.mode)
            sims.append(self.sim_fn(x_pert))
        return torch.tensor(sims)

    def insertion_curve(self, region, steps=20):
        M = self.regions[region]
        base = torch.zeros_like(self.x)
        sims = []
        for frac in torch.linspace(0.05,1.0,steps):
            m = topk_from_region(self.A, M, frac.item())
            x_ins = apply_mask(self.x, m, "zero")
            sims.append(self.sim_fn(x_ins))
        return torch.tensor(sims)

    def region_perturbation(self, region, frac=0.3):
        M = self.regions[region]
        m = topk_from_region(self.A, M, frac)
        x_pert = apply_mask(self.x, 1 - m, self.mode)
        return self.S0 - self.sim_fn(x_pert)

    def selectivity(self, region, frac=0.3):
        M = self.regions[region]
        m = topk_from_region(self.A, M, frac)
        drop = self.S0 - self.sim_fn(apply_mask(self.x, 1 - m, self.mode))
        mass = float((self.A * m).sum())
        return drop / (mass + 1e-8)

    def sensitivity_n(self, region, frac=0.1):
        M = self.regions[region]
        m = topk_from_region(self.A, M, frac)
        return self.S0 - self.sim_fn(apply_mask(self.x, 1 - m, self.mode))

    def sufficiency(self, region, frac=0.3):
        M = self.regions[region]
        m = topk_from_region(self.A, M, frac)
        x_keep = apply_mask(self.x, m, "zero")
        return self.sim_fn(x_keep)

    def infidelity(self, region, trials=20, noise_std=0.1):
        M = self.regions[region]
        errs = []
        for _ in range(trials):
            noise = torch.randn_like(M) * noise_std
            delta = noise * M
            x_pert = apply_mask(self.x, 1 - M, self.mode)
            pred_diff = self.S0 - self.sim_fn(x_pert)
            attr_term = float(torch.sum(self.A * delta))
            errs.append((attr_term - pred_diff) ** 2)
        return float(torch.mean(torch.tensor(errs)))

    def evaluate_all_regions(self):
        results = {}
        for region in self.regions:
            results[region] = {
                "faithfulness_correlation": self.faithfulness_correlation(region),
                "region_drop": self.region_perturbation(region),
                "selectivity": self.selectivity(region),
                "sensitivity_n": self.sensitivity_n(region),
                "sufficiency": self.sufficiency(region),
                "infidelity": self.infidelity(region),
                "deletion_curve": self.deletion_curve(region),
                "insertion_curve": self.insertion_curve(region),
            }
        return results

# =========================================================
# Consolidation Functions
# =========================================================

def consolidated_region_score(region_metrics):
    vals = []
    for k,v in region_metrics.items():
        if isinstance(v, float):
            vals.append(v / (abs(v) + 1e-8))
    return float(torch.mean(torch.tensor(vals))) if vals else 0.0

def causal_vs_spurious_gap(results, causal_regions, spurious_regions):
    S_causal = torch.mean(torch.tensor([consolidated_region_score(results[r]) for r in causal_regions]))
    S_spurious = torch.mean(torch.tensor([consolidated_region_score(results[r]) for r in spurious_regions]))
    return float(S_causal), float(S_spurious), float(S_causal - S_spurious)


# =========================================================
# Master API
# =========================================================

def evaluate_faithfulness(sim_fn,
                          image: torch.Tensor,
                          attribution: torch.Tensor,
                          region_masks: Dict[str, torch.Tensor],
                          causal_regions, spurious_regions,
                          perturb_mode="zero"):

    evaluator = RegionFaithfulnessEvaluator(sim_fn, image, attribution, region_masks, perturb_mode)
    per_region = evaluator.evaluate_all_regions()
    consolidated = {r: consolidated_region_score(per_region[r]) for r in per_region}
    S_causal, S_spurious, gap = causal_vs_spurious_gap(per_region, causal_regions, spurious_regions)

    return {
        "per_region_metrics": per_region,
        "consolidated_scores": consolidated,
        "causal_score": S_causal,
        "spurious_score": S_spurious,
        "causal_vs_spurious_gap": gap
    }


# =========================================================
# Dummy Driver
# =========================================================

if __name__ == "__main__":
    H, W = 112, 112
    img = torch.rand(3,H,W)
    attribution = torch.rand(H,W)

    region_masks = {
        "eyes": torch.zeros(H,W),
        "mouth": torch.zeros(H,W),
        "jaw_beard": torch.zeros(H,W),
        "hair": torch.zeros(H,W)
    }
    region_masks["eyes"][30:45, 40:75] = 1
    region_masks["mouth"][65:85, 45:75] = 1
    region_masks["jaw_beard"][85:110, 35:80] = 1
    region_masks["hair"][0:20, 20:90] = 1

    def sim_fn(x: torch.Tensor):
        x_flat = x.flatten()
        y_flat = img.flatten()
        return float(torch.dot(x_flat, y_flat) / (torch.norm(x_flat) * torch.norm(y_flat) + 1e-8))

    causal = ["eyes", "mouth"]
    spurious = ["hair", "jaw_beard"]

    out = evaluate_faithfulness(sim_fn, img, attribution, region_masks, causal, spurious)
    print(out)


import torch
import numpy as np
from tqdm import tqdm
import os

def perturb_image(img, saliency, fraction, mode="deletion"):
    img_pert = img.clone()
    H, W = saliency.shape
    N = H * W
    k = int(fraction * N)

    indices = torch.argsort(saliency.flatten(), descending=True)

    if mode == "deletion":
        mask = torch.ones(N)
        mask[indices[:k]] = 0
    elif mode == "insertion":
        mask = torch.zeros(N)
        mask[indices[:k]] = 1
    else:
        raise ValueError("mode must be deletion or insertion")

    mask = mask.reshape(H, W).unsqueeze(0)
    mask = mask.repeat(3,1,1)

    if mode=="deletion":
        img_pert = img_pert * mask
    else:
        img_pert = img_pert * mask

    return img_pert

def deletion_curve(sim_fn, img, saliency, steps=20):
    fractions = np.linspace(0,1,steps)
    sims = []

    for f in tqdm(fractions, desc="Deletion curve"):
        img_pert = perturb_image(img, saliency, f, mode="deletion")
        sims.append(sim_fn(img_pert))

    return fractions, np.array(sims)

def insertion_curve(sim_fn, img, saliency, steps=20):
    fractions = np.linspace(0,1,steps)
    sims = []

    for f in tqdm(fractions, desc="Insertion curve"):
        img_pert = perturb_image(img, saliency, f, mode="insertion")
        sims.append(sim_fn(img_pert))

    return fractions, np.array(sims)

def compute_faithfulness(sim_fn, img, saliency, steps=20, save_dir=None, tag=None):
    """
    Returns:
      - deletion_auc
      - insertion_auc
      - AOPC
      - curves (for plotting)
    If save_dir + tag are provided, saves curves as .npz
    """
    # Deletion
    f_del, sim_del = deletion_curve(sim_fn, img, saliency, steps=steps)
    deletion_auc = np.trapz(sim_del, f_del) / (f_del[-1]-f_del[0])

    # Insertion
    f_ins, sim_ins = insertion_curve(sim_fn, img, saliency, steps=steps)
    insertion_auc = np.trapz(sim_ins, f_ins) / (f_ins[-1]-f_ins[0])

    base_sim = sim_fn(img)
    aopc = base_sim - sim_del.mean()

    # Save curves if requested
    if save_dir is not None and tag is not None:
        os.makedirs(save_dir, exist_ok=True)
        np.savez(
            os.path.join(save_dir, f"{tag}_faithfulness.npz"),
            f_del=f_del, sim_del=sim_del,
            f_ins=f_ins, sim_ins=sim_ins,
            base_sim=base_sim
        )

    return {
        "deletion_auc": deletion_auc,
        "insertion_auc": insertion_auc,
        "AOPC": aopc,
        "curves": {
            "fractions_deletion": f_del,
            "sim_deletion": sim_del,
            "fractions_insertion": f_ins,
            "sim_insertion": sim_ins
        }
    }
'''