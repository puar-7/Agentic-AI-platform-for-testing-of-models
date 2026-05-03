import numpy as np
from typing import Dict
import torch
import torch.nn.functional as F
from PIL import Image

# =====================================
# Device
# =====================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================
# Conversion Utilities
# =====================================

def to_tensor_img(x, device=DEVICE):
    """
    Converts [H,W,C] numpy → [C,H,W] torch
    Clamps to [0,1] to avoid PIL / uint8 issues
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).permute(2,0,1).float()
    x = torch.clamp(x, 0.0, 1.0)
    return x.to(device)

def to_numpy_img(x):
    """
    Converts [C,H,W] torch → [H,W,C] numpy
    Clamps to [0,1] for visualization
    """
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().permute(1,2,0)
        x = torch.clamp(x, 0.0, 1.0)
        x = x.numpy()
    return x

# =====================================
# Utilities
# =====================================

def normalize(x):
    x = torch.tensor(x) if not isinstance(x, torch.Tensor) else x
    x = x - x.min()
    x = x / (x.max() + 1e-8)
    x = torch.clamp(x, 0.0, 1.0)  # ensure values in [0,1]
    return x

def stack_and_mean(vals):
    vals = [v if isinstance(v, torch.Tensor) else torch.tensor(v) for v in vals]
    return torch.stack(vals).mean()

# =====================================
# Similarity Metrics
# =====================================
from scipy.stats import spearmanr
import torch
import numpy as np

def spearman_corr_torch(a, b):
    a = a.flatten()
    b = b.flatten()

    # ranks
    a_rank = torch.argsort(torch.argsort(a)).float()
    b_rank = torch.argsort(torch.argsort(b)).float()

    # normalize ranks
    a_rank = (a_rank - a_rank.mean()) / (a_rank.std() + 1e-8)
    b_rank = (b_rank - b_rank.mean()) / (b_rank.std() + 1e-8)

    corr = torch.mean(a_rank * b_rank)

    return corr  # naturally bounded

def cosine_similarity(a, b):
    a = a.flatten()
    b = b.flatten()
    return torch.dot(a, b) / (torch.norm(a) * torch.norm(b) + 1e-8)

def topk_overlap(a, b, k=0.1):
    n = a.numel()
    k = int(n * k)
    a_idx = torch.topk(a.flatten(), k).indices
    b_idx = torch.topk(b.flatten(), k).indices
    return len(set(a_idx.tolist()) & set(b_idx.tolist())) / (k + 1e-8)

# =====================================
# Perturbations
# =====================================

def add_noise(img, std=0.05):
    out = img + torch.randn_like(img) * std
    return torch.clamp(out, 0.0, 1.0)

def blur_image(img, k=5):
    C, H, W = img.shape
    img = img.unsqueeze(0)
    sigma = k / 3
    coords = torch.arange(k, device=img.device) - k // 2
    grid = coords.repeat(k,1)
    gaussian = torch.exp(-(grid**2 + grid.t()**2)/(2*sigma**2))
    gaussian /= gaussian.sum()
    kernel = gaussian.view(1,1,k,k).repeat(C,1,1,1)
    out = F.conv2d(img, kernel, padding=k//2, groups=C)
    return torch.clamp(out.squeeze(0), 0.0, 1.0)

# =====================================
# Stability Evaluator
# =====================================

class StabilityEvaluator:

    def __init__(self, explainer, image: np.ndarray, region_masks: Dict[str,np.ndarray]):
        self.explainer = explainer
        self.x_np = image
        self.x = to_tensor_img(image)
        # convert masks to tensor
        self.regions = {
            k: torch.tensor(v, device=self.x.device).float()
            for k,v in region_masks.items()
        }
        # baseline attribution
        _a0 = self.explainer.explain(to_numpy_img(self.x))
        if not isinstance(_a0, torch.Tensor):
            _a0 = torch.from_numpy(_a0).float()
        self.A0 = normalize(_a0).to(self.x.device)

    # -------------------------
    def get_perturbations(self):
        return [
            lambda x: add_noise(x,0.05),
            lambda x: blur_image(x,5),
        ]

    # -------------------------
    def region_metrics(self, region):
        M = self.regions[region]
        spearman_vals, cosine_vals, topk_vals, region_shift_vals = [], [], [], []

        for pf in self.get_perturbations():
            x_pert = pf(self.x)
            x_pert_np = to_numpy_img(x_pert)
            _a1 = self.explainer.explain(x_pert_np)
            if not isinstance(_a1, torch.Tensor):
                _a1 = torch.from_numpy(_a1).float()
            A1 = normalize(_a1).to(self.x.device)

            # Main: Spearman
            sp = spearman_corr_torch(self.A0.flatten(), A1.flatten())
            sp = torch.nan_to_num(sp, nan=0.0)
            spearman_vals.append(sp)

            # Supporting metrics
            cosine_vals.append(cosine_similarity(self.A0, A1))
            topk_vals.append(topk_overlap(self.A0, A1))

            # Region shift
            r0 = (self.A0 * M).sum()
            r1 = (A1 * M).sum()
            region_shift_vals.append(torch.abs(r0 - r1))

        return {
            "spearman_stability": stack_and_mean(spearman_vals),
            "cosine_stability": stack_and_mean(cosine_vals),
            "topk_stability": stack_and_mean(topk_vals),
            "region_shift": stack_and_mean(region_shift_vals),
        }

    # -------------------------
    def evaluate_all_regions(self, causal_regions, spurious_regions):
        results = {}
        for r in self.regions:
            results[r] = self.region_metrics(r)

        def mean_metric(metric):
            return torch.stack([results[r][metric] for r in self.regions]).mean()

        aggregated = {
            "spearman_stability": mean_metric("spearman_stability"),
            "cosine_stability": mean_metric("cosine_stability"),
            "topk_stability": mean_metric("topk_stability"),
            "region_shift": mean_metric("region_shift"),
        }

        return {
            "per_region_metrics": results,
            "aggregated": aggregated
        }

# =====================================
# Dummy Explainer
# =====================================

class DummyExplainer:
    def explain(self, x):
        return np.random.rand(x.shape[0], x.shape[1]).astype(np.float32)

# =====================================
# Driver
# =====================================

if __name__ == "__main__":
    img = np.random.rand(112,112,3).astype(np.float32)

    region_masks = {
        "face_core": np.zeros((112,112), np.float32),
        "eyes": np.zeros((112,112), np.float32),
        "mouth": np.zeros((112,112), np.float32),
        "jaw_beard": np.zeros((112,112), np.float32),
        "hair": np.zeros((112,112), np.float32),
        "glasses": np.zeros((112,112), np.float32),
        "mask": np.zeros((112,112), np.float32)
    }

    region_masks["eyes"][30:40,40:70] = 1.0
    region_masks["mouth"][70:85,45:70] = 1.0
    region_masks["hair"][0:20,20:90] = 1.0
    region_masks["jaw_beard"][85:105,35:75] = 1.0

    explainer = DummyExplainer()

    evaluator = StabilityEvaluator(explainer, img, region_masks)
    results = evaluator.evaluate_all_regions([], [])

    print("\n=== Stability Results ===")
    print(results["aggregated"])

'''import numpy as np
import cv2
from typing import Dict, Callable
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F
import math

# =====================================
# Utilities
# =====================================
def normalize(x):
    x = x - x.min()
    return x / (x.max() + 1e-8)

def ensure_3d_mask(img, mask):
    if mask.ndim == 2 and img.ndim == 3:
        return np.expand_dims(mask, axis=-1)
    return mask

def apply_mask(img, mask, mode="zero"):
    mask3d = ensure_3d_mask(img, mask)
    if mode == "zero":
        return img * mask3d
    elif mode == "blur":
        blurred = cv2.GaussianBlur(img, (31,31), 0)
        return img * mask3d + blurred * (1 - mask3d)
    else:
        raise ValueError(f"Unknown perturb mode: {mode}")

def stack_and_mean(vals):
    return torch.stack(vals).mean()

def stack_and_max(vals):
    return torch.stack(vals).max()


# =====================================
# Perturbations
# =====================================
def add_noise(img: torch.Tensor, std: float = 0.05):
    noise = torch.randn_like(img) * std
    return torch.clamp(img + noise, 0.0, 1.0)

def brightness_shift(img: torch.Tensor, factor: float = 0.1):
    return torch.clamp(img + factor, 0.0, 1.0)

def flip_horizontal(img: torch.Tensor):
    # flip width dimension
    return torch.flip(img, dims=[2])

def flip_vertical(img: torch.Tensor):
    # flip height dimension
    return torch.flip(img, dims=[1])

def rotate_image(img: torch.Tensor, angle: float = 10.0):
    """
    img: [C,H,W]
    angle: degrees (positive = counter-clockwise)
    """
    C, H, W = img.shape
    device = img.device

    angle_rad = -angle * math.pi / 180.0  # negative for grid_sample convention

    theta = torch.tensor([
        [ math.cos(angle_rad), -math.sin(angle_rad), 0.0],
        [ math.sin(angle_rad),  math.cos(angle_rad), 0.0],
    ], device=device, dtype=img.dtype)

    theta = theta.unsqueeze(0)  # [1,2,3]

    grid = F.affine_grid(
        theta,
        size=(1, C, H, W),
        align_corners=False
    )

    img_rot = F.grid_sample(
        img.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False
    )

    return img_rot.squeeze(0)

def blur_image(img: torch.Tensor, k: int = 5):
    """
    img: [C,H,W]
    k must be odd
    """
    assert k % 2 == 1, "Kernel size must be odd"

    C, H, W = img.shape
    img = img.unsqueeze(0)  # [1,C,H,W]

    sigma = k / 3
    coords = torch.arange(k, device=img.device) - k // 2
    grid = coords.repeat(k, 1)
    gaussian = torch.exp(-(grid**2 + grid.t()**2) / (2 * sigma**2))
    gaussian = gaussian / gaussian.sum()

    kernel = gaussian.view(1, 1, k, k)
    kernel = kernel.repeat(C, 1, 1, 1)  # depthwise

    img_blur = F.conv2d(
        img,
        kernel,
        padding=k // 2,
        groups=C
    )

    return img_blur.squeeze(0)

def spearman_corr_torch(a: torch.Tensor, b: torch.Tensor):
    """
    a, b: [N] tensors
    """
    a_rank = torch.argsort(torch.argsort(a))
    b_rank = torch.argsort(torch.argsort(b))

    a_rank = a_rank.float()
    b_rank = b_rank.float()

    a_rank = a_rank - a_rank.mean()
    b_rank = b_rank - b_rank.mean()

    denom = torch.norm(a_rank) * torch.norm(b_rank) + 1e-8
    return torch.sum(a_rank * b_rank) / denom

# =====================================
# Robustness Evaluator
# =====================================
class RobustnessEvaluator:
    """
    Compute robustness metrics using attribution maps and causal/spurious region masks
    """
    def __init__(self,
                 sim_fn: Callable,
                 explainer,
                 image: np.ndarray,
                 region_masks: Dict[str,np.ndarray]):
        self.sim_fn = sim_fn
        self.explainer = explainer
        self.x = image
        self.regions = region_masks
        self.A0 = normalize(self.explainer.explain(image))
        self.S0 = sim_fn(image)

    # -------------------------
    # perturbation functions
    # -------------------------
    def get_perturbations(self):
        return [
            lambda x: add_noise(x,0.05),
            #lambda x: brightness_shift(x,0.1),
            #lambda x: brightness_shift(x,-0.1),
            #flip_horizontal,
            #flip_vertical,
            #lambda x: rotate_image(x,10),
            #lambda x: rotate_image(x,-10),
            #lambda x: blur_image(x,3),
            lambda x: blur_image(x,5)
        ]

    # -------------------------
    # region metrics
    # -------------------------
    def region_metrics(self, region):
        M = self.regions[region]
        perturb_fns = self.get_perturbations()

        L_vals, max_vals, avg_vals, corr_vals = [], [], [], []
        rel_input_stab, rel_repr_stab, rel_output_stab = [], [], []

        for pf in perturb_fns:
            x_pert = pf(self.x)
            print(self.x.shape, x_pert.shape)
            A_pert = normalize(self.explainer.explain(x_pert))
            # attribution in region
            attr_orig = self.A0 * M
            attr_pert = A_pert * M
            # Δ attribution
            attr_diff = torch.abs(attr_orig - attr_pert)

            # Δ input
            input_diff_l2 = torch.norm(self.x - x_pert)
            input_diff_l1 = torch.sum(torch.abs(self.x - x_pert))

            # ------------------------------------------------
            # Local Lipschitz
            # ------------------------------------------------
            L_vals.append(
                torch.sum(attr_diff) / (input_diff_l2 + 1e-8)
            )

            # ------------------------------------------------
            # Max / Avg sensitivity
            # ------------------------------------------------
            max_vals.append(torch.max(attr_diff))
            avg_vals.append(torch.mean(attr_diff))

            # ------------------------------------------------
            # Consistency (Spearman)
            # ------------------------------------------------
            corr = spearman_corr_torch(
                attr_orig.flatten(),
                attr_pert.flatten()
            )

            # Handle NaN explicitly
            corr = torch.nan_to_num(corr, nan=0.0)
            corr_vals.append(corr)

            # ------------------------------------------------
            # Relative input stability
            # ------------------------------------------------
            rel_input_stab.append(
                torch.sum(attr_diff) / (input_diff_l1 + 1e-8)
            )

            # ------------------------------------------------
            # Relative representation stability
            # ------------------------------------------------
            S_pert = self.sim_fn(x_pert)
            S_pert = torch.as_tensor(S_pert, device=attr_orig.device)

            rel_repr_stab.append(
                torch.abs(self.S0 - S_pert) * torch.mean(attr_orig)
            )

            # ------------------------------------------------
            # Relative output stability
            # ------------------------------------------------
            rel_output_stab.append(
                torch.sum(attr_diff) / (torch.sum(attr_orig) + 1e-8)
            )

        metrics = {
            "local_lipschitz": stack_and_mean(L_vals),
            "max_sensitivity": stack_and_max(max_vals),
            "avg_sensitivity": stack_and_mean(avg_vals),
            "consistency": stack_and_mean(corr_vals),
            "relative_input_stability": stack_and_mean(rel_input_stab),
            "relative_representation_stability": stack_and_mean(rel_repr_stab),
            "relative_output_stability": stack_and_mean(rel_output_stab),
        }

        return metrics

    # -------------------------
    # evaluate all regions
    # -------------------------
    def evaluate_all_regions(self, causal_regions, spurious_regions):
        results = {}
        for region in self.regions:
            results[region] = self.region_metrics(region)
        return results

# =====================================
# Consolidation
# =====================================
def consolidated_region_score(region_metrics):
    return np.mean(list(region_metrics.values()))

def causal_vs_spurious_gap(results, causal_regions, spurious_regions):
    S_causal = np.mean([consolidated_region_score(results[r]) for r in causal_regions])
    S_spurious = np.mean([consolidated_region_score(results[r]) for r in spurious_regions])
    delta_S = S_causal - S_spurious
    return S_causal, S_spurious, delta_S

def evaluate_robustness(sim_fn, explainer, image, region_masks,
                        causal_regions, spurious_regions):
    evaluator = RobustnessEvaluator(sim_fn, explainer, image, region_masks)
    per_region_metrics = evaluator.evaluate_all_regions(causal_regions, spurious_regions)
    consolidated_scores = {r: consolidated_region_score(per_region_metrics[r]) for r in region_masks}
    S_causal, S_spurious, delta_S = causal_vs_spurious_gap(per_region_metrics, causal_regions, spurious_regions)
    final_results = {
        "per_region_metrics": per_region_metrics,
        "consolidated_scores": consolidated_scores,
        "causal_score": S_causal,
        "spurious_score": S_spurious,
        "causal_vs_spurious_gap": delta_S
    }
    return final_results

# =====================================
# Dummy Explainer
# =====================================
class DummyExplainer:
    def explain(self, x):
        return np.random.rand(x.shape[0], x.shape[1]).astype(np.float32)

# =====================================
# Dummy Driver
# =====================================
if __name__ == "__main__":
    img = np.random.rand(112,112,3).astype(np.float32)

    region_masks = {
        "face_core": np.zeros((112,112), np.float32),
        "eyes": np.zeros((112,112), np.float32),
        "mouth": np.zeros((112,112), np.float32),
        "jaw_beard": np.zeros((112,112), np.float32),
        "hair": np.zeros((112,112), np.float32),
        "glasses": np.zeros((112,112), np.float32),
        "mask": np.zeros((112,112), np.float32)
    }

    region_masks["eyes"][30:40,40:70] = 1.0
    region_masks["mouth"][70:85,45:70] = 1.0
    region_masks["hair"][0:20,20:90] = 1.0
    region_masks["jaw_beard"][85:105,35:75] = 1.0

    def sim_fn(x):
        x_flat = x.flatten()
        orig_flat = img.flatten()
        return float(np.dot(x_flat, orig_flat)/(np.linalg.norm(x_flat)*np.linalg.norm(orig_flat)+1e-8))

    explainer = DummyExplainer()

    causal_regions = ["face_core","eyes","mouth"]
    spurious_regions = ["hair","glasses","mask","jaw_beard"]

    final_results = evaluate_robustness(sim_fn, explainer, img, region_masks,
                                        causal_regions, spurious_regions)

    print(final_results)


import torch
import numpy as np
from tqdm import tqdm

def add_gaussian_noise(img, sigma=0.05):
    noisy = img + sigma * torch.randn_like(img)
    return torch.clamp(noisy, 0.0, 1.0)

def generate_horizontal_occlusion(img):
    """
    Divide image horizontally into 3 parts (top/mid/bottom)
    Return list of 3 counterfactual images
    """
    _, H, W = img.shape
    part_height = H // 3
    cf_imgs = []

    for i in range(3):
        mask = torch.ones_like(img)
        mask[:, i*part_height:(i+1)*part_height, :] = 0
        cf_imgs.append(img * mask)
    return cf_imgs

def prediction_consistency(sim_fn, img, n_samples=10, sigma=0.05):
    sims = []
    for _ in range(n_samples):
        noisy_img = add_gaussian_noise(img, sigma)
        sims.append(sim_fn(noisy_img))
    sims = np.array(sims)
    return sims.mean(), sims.std()

def noise_robustness(sim_fn, img, rise_sal, n_samples=5, sigma=0.05):
    base_sal = rise_sal.flatten().numpy()
    sims = []
    for _ in range(n_samples):
        noisy_img = add_gaussian_noise(img, sigma)
        noisy_sal = rise_sal.flatten().numpy()  # ideally recompute RISE
        sim = np.dot(base_sal, noisy_sal)/(np.linalg.norm(base_sal)*np.linalg.norm(noisy_sal)+1e-8)
        sims.append(sim)
    sims = np.array(sims)
    return sims.mean(), sims.std()

def counterfactual_sensitivity(sim_fn, img, cf_imgs):
    base_sim = sim_fn(img)
    diffs = []
    for cf in cf_imgs:
        diff = abs(base_sim - sim_fn(cf))
        diffs.append(diff)
    return np.mean(diffs), np.std(diffs)

def compute_robustness_with_horizontal_cf(sim_fn, img, rise_sal, n_noise_samples=10, sigma=0.05):
    """
    Compute robustness metrics using RISE + horizontal counterfactual slices
    """
    # Horizontal counterfactual slices: top, middle, bottom
    cf_imgs = generate_horizontal_occlusion(img)

    pred_mean, pred_std = prediction_consistency(sim_fn, img, n_samples=n_noise_samples, sigma=sigma)
    noise_mean, noise_std = noise_robustness(sim_fn, img, rise_sal, n_samples=n_noise_samples//2, sigma=sigma)
    cf_mean, cf_std = counterfactual_sensitivity(sim_fn, img, cf_imgs)

    return {
        "prediction_consistency_mean": pred_mean,
        "prediction_consistency_std": pred_std,
        "noise_robustness_mean": noise_mean,
        "noise_robustness_std": noise_std,
        "counterfactual_sensitivity_mean": cf_mean,
        "counterfactual_sensitivity_std": cf_std
    }
'''