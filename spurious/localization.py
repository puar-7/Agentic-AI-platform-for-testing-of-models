import numpy as np
from typing import Dict, List
import torch

EPS = 1e-8


# ---------------------------------------------------------
# Utility
# ---------------------------------------------------------
def to_tensor(x):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    return x


def normalize_attr(attr: torch.Tensor) -> torch.Tensor:
    """
    Normalize attribution map to sum = 1
    Handles negative values safely
    """
    attr = to_tensor(attr).float()

    # Option 1: only positive relevance
    attr = torch.clamp(attr, min=0)

    return attr / (attr.sum() + EPS)


def topk_mask(attr: torch.Tensor, k: float = 0.1) -> torch.Tensor:
    flat = attr.flatten()
    k_pixels = max(1, int(k * flat.numel()))

    vals, _ = torch.topk(flat, k_pixels)
    thresh = vals.min()

    return attr >= thresh


# ---------------------------------------------------------
# Core Localization Metrics
# ---------------------------------------------------------

def relevance_mass(attr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = to_tensor(mask).bool()
    return attr[mask].sum()


def topk_intersection(attr: torch.Tensor, mask: torch.Tensor, k=0.1):
    mask = to_tensor(mask).bool()
    tk = topk_mask(attr, k)

    inter = (tk & mask).sum().float()
    return inter / (tk.sum().float() + EPS)


def attribution_leakage(attr: torch.Tensor, mask: torch.Tensor):
    """
    How much attribution lies OUTSIDE region
    """
    mask = to_tensor(mask).bool()
    return attr[~mask].sum()


# ---------------------------------------------------------
# Causal vs Spurious Metrics (KEY PART)
# ---------------------------------------------------------

def compute_group_mass(attr, mask_dict, keys):
    vals = []
    for k in keys:
        m = to_tensor(mask_dict[k]).bool()
        vals.append(attr[m].sum())
    return torch.stack(vals).sum()


def spurious_metrics(attr, mask_dict, causal_keys, spurious_keys, topk=0.1):
    causal_mass = compute_group_mass(attr, mask_dict, causal_keys)
    spurious_mass = compute_group_mass(attr, mask_dict, spurious_keys)

    # 🔥 MAIN TRUST METRIC
    spurious_ratio = spurious_mass  # already normalized

    # Stability-friendly ratio
    cs_ratio = causal_mass / (spurious_mass + EPS)

    # ⭐ IMPORTANT: Top-k leakage into spurious
    tk = topk_mask(attr, topk)

    spurious_mask = torch.zeros_like(attr).bool()
    for k in spurious_keys:
        spurious_mask |= to_tensor(mask_dict[k]).bool()

    spurious_topk_overlap = (tk & spurious_mask).sum().float() / (tk.sum() + EPS)

    return {
        "causal_mass": causal_mass,
        "spurious_mass": spurious_mass,
        "spurious_ratio": spurious_ratio,  # ⭐ USE THIS IN RADAR
        "causal_spurious_ratio": cs_ratio,
        "spurious_topk_overlap": spurious_topk_overlap,  # ⭐ VERY IMPORTANT
    }


# ---------------------------------------------------------
# Full Localization Report
# ---------------------------------------------------------

def localization_report(
    attribution_map,
    mask_dict: Dict[str, torch.Tensor],
    causal_keys: List[str],
    spurious_keys: List[str],
    topk: float = 0.1,
):

    attr = normalize_attr(attribution_map)

    report = {}

    # Per-region stats (optional)
    for region, mask in mask_dict.items():
        mask = to_tensor(mask)

        report[region] = {
            "relevance_mass": relevance_mass(attr, mask),
            "topk_intersection": topk_intersection(attr, mask, topk),
            "leakage": attribution_leakage(attr, mask),
        }

    # 🔥 CORE TRUSTWORTHINESS METRICS
    report["global"] = spurious_metrics(
        attr, mask_dict, causal_keys, spurious_keys, topk
    )

    return report


# ---------------------------------------------------------
# Example usage
# ---------------------------------------------------------

if __name__ == "__main__":
    H, W = 224, 224

    attribution = np.random.rand(H, W)

    mask_dict = {
        "face": np.random.rand(H, W) > 0.5,
        "eyes": np.random.rand(H, W) > 0.8,
        "hair": np.random.rand(H, W) > 0.85,
        "beard_mouth": np.random.rand(H, W) > 0.75,
    }

    CAUSAL = ["eyes", "face"]
    SPURIOUS = ["hair", "beard_mouth"]

    report = localization_report(
        attribution,
        mask_dict,
        CAUSAL,
        SPURIOUS,
        topk=0.1
    )

    print(report["global"])
'''import numpy as np
from typing import Dict, List
import torch

EPS = 1e-8


# ---------------------------------------------------------
# Utility
# ---------------------------------------------------------
def normalize_attr(attr: torch.Tensor) -> torch.Tensor:
    """
    attr: [H,W] tensor
    """
    attr = torch.clamp(attr, min=0)
    return attr / (attr.sum() + EPS)

def topk_mask(attr: torch.Tensor, k: float = 0.1) -> torch.Tensor:
    """
    Returns boolean mask of top-k fraction pixels
    """
    flat = attr.flatten()
    numel = flat.numel()
    k_pixels = max(1, int(k * numel))

    vals, _ = torch.topk(flat, k_pixels)
    thresh = vals.min()

    return attr >= thresh


# ---------------------------------------------------------
# Core Localization Metrics
# ---------------------------------------------------------

def pointing_game(attr: torch.Tensor, mask: torch.Tensor) -> int:
    """
    1 if max attribution pixel lies inside mask
    """
    idx = torch.argmax(attr)
    y = idx // attr.shape[1]
    x = idx % attr.shape[1]
    return int(mask[y, x].item())

def relevance_mass(attr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return attr[mask.bool()].sum()


def topk_intersection(attr: torch.Tensor, mask: torch.Tensor, k=0.1) -> torch.Tensor:
    tk = topk_mask(attr, k)
    inter = (tk & mask.bool()).sum()
    return inter.float() / (tk.sum().float() + EPS)


def focus(attr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Attribution concentration inside region
    """
    return attr[mask.bool()].sum() / (mask.sum() + EPS)


def attribution_localization_error(attr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Attribution leakage outside region
    Lower is better
    """
    return attr[~mask.bool()].sum()


def relevance_rank(
    attr: torch.Tensor,
    mask_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:

    scores = {
        k: attr[v.bool()].sum().item()
        for k, v in mask_dict.items()
    }

    return dict(sorted(scores.items(), key=lambda x: -x[1]))


# ---------------------------------------------------------
# Causal vs Spurious Analysis
# ---------------------------------------------------------

def causal_spurious_ratio(
    attr: torch.Tensor,
    mask_dict: Dict[str, torch.Tensor],
    causal_keys: List[str],
    spurious_keys: List[str],
    ) -> torch.Tensor:

    causal_mass = torch.stack([
        attr[mask_dict[k].bool()].sum() for k in causal_keys
    ]).sum()

    spurious_mass = torch.stack([
        attr[mask_dict[k].bool()].sum() for k in spurious_keys
    ]).sum()

    return causal_mass / (spurious_mass + EPS)



# ---------------------------------------------------------
# Full Localization Report
# ---------------------------------------------------------

def localization_report(
    attribution_map: torch.Tensor,
    mask_dict: Dict[str, torch.Tensor],
    causal_keys: List[str],
    spurious_keys: List[str],
    topk: float = 0.1,
    ) -> Dict:

    attr = normalize_attr(attribution_map)

    report = {}

    for region, mask in mask_dict.items():
        report[region] = {
            "pointing_game": pointing_game(attr, mask),
            "relevance_mass": relevance_mass(attr, mask),
            "topk_intersection": topk_intersection(attr, mask, topk),
            "focus": focus(attr, mask),
            "localization_error": attribution_localization_error(attr, mask),
        }

    report["ranking"] = relevance_rank(attr, mask_dict)

    report["causal_spurious_ratio"] = causal_spurious_ratio(
        attr, mask_dict, causal_keys, spurious_keys
    )

    report["causal_mass"] = torch.stack([
        report[k]["relevance_mass"] for k in causal_keys
    ]).sum()

    report["spurious_mass"] = torch.stack([
        report[k]["relevance_mass"] for k in spurious_keys
    ]).sum()

    return report



# ---------------------------------------------------------
# Example usage
# ---------------------------------------------------------

if __name__ == "__main__":
    H, W = 224, 224

    attribution = np.random.rand(H, W)

    mask_dict = {
        "face": np.random.rand(H, W) > 0.5,
        "eyes": np.random.rand(H, W) > 0.8,
        "hair": np.random.rand(H, W) > 0.85,
        "beard_mouth": np.random.rand(H, W) > 0.75,
    }

    CAUSAL = ["eyes", "face"]
    SPURIOUS = ["hair", "beard_mouth"]

    report = localization_report(
        attribution,
        mask_dict,
        CAUSAL,
        SPURIOUS,
        topk=0.1
    )

    for k, v in report.items():
        print(k, ":", v)



# Assume img shape C x H x W
def get_facial_regions(img):
    H, W = img.shape[1], img.shape[2]
    regions = {
        "top": (0, H//3),
        "middle": (H//3, 2*H//3),
        "bottom": (2*H//3, H)
    }
    return regions

import torch
import numpy as np

def attribution_focus_score(saliency, img, region="middle", topk_fraction=0.2):
    """
    Fraction of top-k saliency pixels that lie within the given region
    """
    H, W = img.shape[1], img.shape[2]
    regions = get_facial_regions(img)
    start, end = regions[region]

    N = H * W
    k = int(topk_fraction * N)

    # Flatten and get top-k
    topk_idx = torch.argsort(saliency.flatten(), descending=True)[:k]

    # Create region mask
    mask = torch.zeros_like(saliency).bool()
    mask[start:end, :] = True
    mask_flat = mask.flatten()

    overlap = sum(mask_flat[topk_idx]).item() / k
    return overlap

def counterfactual_iou(saliency, cf_sals):
    """
    Compute average IoU of top-k saliency between original and counterfactuals
    """
    H, W = saliency.shape
    k = int(0.2 * H * W)  # top 20%
    orig_top = torch.argsort(saliency.flatten(), descending=True)[:k]
    orig_set = set(orig_top.tolist())
    
    ious = []
    for cf in cf_sals:
        cf_top = torch.argsort(cf.flatten(), descending=True)[:k]
        cf_set = set(cf_top.tolist())
        iou = len(orig_set & cf_set) / len(orig_set | cf_set)
        ious.append(iou)
    return np.mean(ious), np.std(ious)

def pointing_game(saliency, img, region="middle"):
    """
    Checks if the maximum saliency pixel falls within the given region
    """
    H, W = img.shape[1], img.shape[2]
    regions = get_facial_regions(img)
    start, end = regions[region]

    # Max saliency location
    y, x = torch.argmax(saliency).item() // W, torch.argmax(saliency).item() % W

    if start <= y < end:
        return 1
    else:
        return 0

def compute_localization_metrics(saliency, img, cf_sals):
    """
    Compute all three localization metrics
    """
    metrics = {}
    metrics["attribution_focus_top"] = attribution_focus_score(saliency, img, "top")
    metrics["attribution_focus_middle"] = attribution_focus_score(saliency, img, "middle")
    metrics["attribution_focus_bottom"] = attribution_focus_score(saliency, img, "bottom")

    iou_mean, iou_std = counterfactual_iou(saliency, cf_sals)
    metrics["counterfactual_iou_mean"] = iou_mean
    metrics["counterfactual_iou_std"] = iou_std

    metrics["pointing_top"] = pointing_game(saliency, img, "top")
    metrics["pointing_middle"] = pointing_game(saliency, img, "middle")
    metrics["pointing_bottom"] = pointing_game(saliency, img, "bottom")

    return metrics
'''