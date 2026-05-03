import numpy as np
from scipy.stats import rankdata
import torch
# =====================================
# Utilities
# =====================================
def normalize(x: torch.Tensor):
    """
    x: torch.Tensor (any shape)
    """
    x = x - x.min()
    return x / (x.max() + 1e-8)

def ensure_3d_mask(img: torch.Tensor, mask: torch.Tensor):
    """
    img:  [C,H,W] or [H,W,C]
    mask: [H,W]
    returns mask broadcastable to img
    """
    if mask.ndim == 2 and img.ndim == 3:
        if img.shape[0] == 3:        # [C,H,W]
            return mask.unsqueeze(0) # [1,H,W]
        else:                        # [H,W,C]
            return mask.unsqueeze(-1)
    return mask

def torch_rank(x: torch.Tensor):
    """
    Returns normalized ranks in [0,1]
    """
    flat = x.flatten()
    ranks = torch.argsort(torch.argsort(flat))
    return ranks.float() / (flat.numel() + 1e-8)


# =====================================
# Reliability Evaluator
# =====================================
class ReliabilityEvaluator:
    """
    Compute reliability metrics per region for causal vs spurious evaluation.
    Metrics:
        - variance: how concentrated attributions are in region
        - focus/mass: fraction of total attribution in region
        - coverage: fraction of region above threshold
        - rank_mean: mean normalized rank of attributions in region
        - causal vs spurious gap: difference between mean focus in causal vs spurious
    """
    def __init__(self, explainer, image: np.ndarray, region_masks: dict):
        self.explainer = explainer
        self.x = image
        self.regions = region_masks
        _a0 = self.explainer.explain(image)
        if not isinstance(_a0, torch.Tensor):
            _a0 = torch.from_numpy(_a0).float()
        self.A0 = normalize(_a0)

    # -------------------------
    # region metrics
    # -------------------------
    def region_metrics(self, region, coverage_thresh=0.1):
        """
        self.A0      : [H,W] attribution tensor
        self.regions : dict[str, [H,W]] binary masks
        """
        M = self.regions[region].float()     # [H,W]
        A = self.A0                          # [H,W]

        attr_region = A * M                  # [H,W]

        # Variance of attribution inside region
        variance = attr_region.var()

        # Focus / Mass
        focus = attr_region.sum() / (A.sum() + 1e-8)

        # Coverage
        coverage = (attr_region > coverage_thresh).float().sum() / (M.sum() + 1e-8)

        # Mean normalized rank inside region
        ranks = torch_rank(attr_region)      # [H*W]
        rank_mean = ranks[M.flatten() > 0].mean()

        return {
            "variance": variance,
            "focus": focus,
            "coverage": coverage,
            "rank_mean": rank_mean
        }


    # -------------------------
    # evaluate all regions and consolidated
    # -------------------------
    def evaluate_all_regions(self, causal_regions, spurious_regions):
        per_region_metrics = {}

        for region in self.regions:
            per_region_metrics[region] = self.region_metrics(region)

        mean_causal_focus = torch.stack(
            [per_region_metrics[r]["focus"] for r in causal_regions]
        ).mean()

        mean_spurious_focus = torch.stack(
            [per_region_metrics[r]["focus"] for r in spurious_regions]
        ).mean()

        causal_vs_spurious_gap = mean_causal_focus - mean_spurious_focus

        consolidated_scores = {
            "mean_causal_focus": mean_causal_focus,
            "mean_spurious_focus": mean_spurious_focus,
            "causal_vs_spurious_gap": causal_vs_spurious_gap
        }

        return {
            "per_region_metrics": per_region_metrics,
            "consolidated_scores": consolidated_scores
        }


# =====================================
# Dummy Explainer
# =====================================
class DummyExplainer:
    def explain(self, x):
        # Random attribution map
        return np.random.rand(x.shape[0], x.shape[1]).astype(np.float32)

# =====================================
# Dummy Driver
# =====================================
if __name__ == "__main__":
    # Dummy image
    img = np.random.rand(112,112,3).astype(np.float32)

    # Dummy region masks
    region_masks = {
        "face_core": np.zeros((112,112), np.float32),
        "eyes": np.zeros((112,112), np.float32),
        "mouth": np.zeros((112,112), np.float32),
        "jaw_beard": np.zeros((112,112), np.float32),
        "hair": np.zeros((112,112), np.float32),
        "glasses": np.zeros((112,112), np.float32),
        "mask": np.zeros((112,112), np.float32)
    }

    # Define simple regions
    region_masks["eyes"][30:40,40:70] = 1.0
    region_masks["mouth"][70:85,45:70] = 1.0
    region_masks["hair"][0:20,20:90] = 1.0
    region_masks["jaw_beard"][85:105,35:75] = 1.0
    region_masks["face_core"][20:85,30:80] = 1.0

    # Initialize explainer
    explainer = DummyExplainer()

    # Define causal and spurious regions
    causal_regions = ["face_core","eyes","mouth"]
    spurious_regions = ["hair","glasses","mask","jaw_beard"]

    # Evaluate reliability
    evaluator = ReliabilityEvaluator(explainer, img, region_masks)
    final_results = evaluator.evaluate_all_regions(causal_regions, spurious_regions)

    # Print results
    import pprint
    pprint.pprint(final_results)


'''import torch
import numpy as np
from rise import RISE
def attribution_overlap(saliency1, saliency2, topk_fraction=0.2):
    """
    Compute IoU overlap of top-k% pixels between two saliency maps
    """
    H, W = saliency1.shape
    N = H * W
    k = int(topk_fraction * N)

    idx1 = torch.argsort(saliency1.flatten(), descending=True)[:k]
    idx2 = torch.argsort(saliency2.flatten(), descending=True)[:k]

    overlap = len(set(idx1.tolist()) & set(idx2.tolist())) / k
    return overlap

def attribution_stability(sim_fn, img, rise, n_bootstrap=5):
    """
    Run RISE multiple times and measure variability
    """
    saliency_maps = []
    rise = RISE(sim_fn)
    for _ in range(n_bootstrap):
        sal = rise.explain(img)
        sal = sal.flatten()
        saliency_maps.append(sal.numpy())
    saliency_maps = np.stack(saliency_maps, axis=0)

    mean_map = saliency_maps.mean(axis=0)
    std_map = saliency_maps.std(axis=0)
    stability = 1 - (std_map.mean() / (mean_map.mean() + 1e-8))
    return stability

def generate_horizontal_occlusion(img):
    """
    Generate top/middle/bottom horizontal slices
    """
    _, H, W = img.shape
    part_height = H // 3
    cf_imgs = []

    for i in range(3):
        mask = torch.ones_like(img)
        mask[:, i*part_height:(i+1)*part_height, :] = 0
        cf_imgs.append(img * mask)
    return cf_imgs

def compute_reliability_with_ep(sim_fn, img, rise_map, ep_map, topk_fraction=0.2, n_bootstrap=5):
    """
    Compute reliability metrics:
    - attribution_overlap: RISE vs EP
    - attribution_stability: RISE bootstrap
    - worst_group_accuracy: min similarity across horizontal counterfactuals
    """
    metrics = {}

    # Attribution overlap
    overlap = attribution_overlap(rise_map, ep_map, topk_fraction=topk_fraction)
    metrics["attribution_overlap"] = overlap

    # Attribution stability / bootstrap
    stability = attribution_stability(sim_fn, img, rise_map, n_bootstrap=n_bootstrap)
    metrics["attribution_stability"] = stability

    # Worst-group accuracy
    cf_imgs = generate_horizontal_occlusion(img)
    base_sim = sim_fn(img)
    cf_sims = [sim_fn(cf) for cf in cf_imgs]
    wga = min(cf_sims)
    metrics["worst_group_accuracy"] = wga

    return metrics
'''