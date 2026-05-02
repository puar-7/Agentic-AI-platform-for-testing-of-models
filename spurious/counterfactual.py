import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict
import os
from PIL import Image
import cv2
def save_attribution_map(attr, save_path):
    """
    Saves attribution map as image
    """
    attr = attr.detach().cpu().numpy()

    # normalize to [0,255]
    attr = attr - attr.min()
    attr = attr / (attr.max() + 1e-8)
    attr = (attr * 255).astype("uint8")

    Image.fromarray(attr).save(save_path)

def save_overlay_heatmap(image, attr, save_path):
    """
    image: [C,H,W] tensor (0–1)
    attr:  [H,W] tensor
    """

    # to numpy
    img = image.detach().cpu().permute(1,2,0).numpy()
    attr = attr.detach().cpu().numpy()

    # normalize attribution
    attr = attr - attr.min()
    attr = attr / (attr.max() + 1e-8)

    # convert to heatmap
    heatmap = (attr * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # normalize image to 0–255
    img = img - img.min()
    img = img / (img.max() + 1e-8)
    img = (img * 255).astype(np.uint8)

    # overlay
    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    cv2.imwrite(save_path, overlay)


EPS = 1e-8

# =====================================
# Utilities
# =====================================
def to_device_tensor(x, device):
    """Convert anything → torch tensor on correct device"""
    if isinstance(x, torch.Tensor):
        return x.float().to(device)
    elif isinstance(x, np.ndarray):
        return torch.from_numpy(x).float().to(device)
    else:
        return torch.tensor(x, dtype=torch.float32, device=device)


def ensure_3d_mask(image: torch.Tensor, mask: torch.Tensor):
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)

    if mask.shape[0] == 1 and image.shape[0] > 1:
        mask = mask.repeat(image.shape[0], 1, 1)

    return mask


def apply_mask(image, mask, mode="zero"):
    mask = ensure_3d_mask(image, mask)

    if mode == "zero":
        return image * (1.0 - mask)
    elif mode == "keep":
        return image * mask
    else:
        raise ValueError


def normalize(x):
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float32)
    x = x - x.min()
    return x / (x.max() + EPS)


def cosine_similarity_between_maps(a1, a2):
    return F.cosine_similarity(a1.flatten(), a2.flatten(), dim=0)


# =====================================
# Evaluator
# =====================================
class CounterfactualSensitivityEvaluator:

    def __init__(self, similarity_function, explainer=None, device=None):
        self.similarity_function = similarity_function
        self.explainer = explainer
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def compute_region_metrics(self, image, region_mask, original, attr_orig=None, save_dir=None, region_name=None):

        device = image.device
        region_mask = to_device_tensor(region_mask, device)

        # -----------------------------
        # Remove region
        # -----------------------------
        removed_img = apply_mask(image, region_mask, "zero")

        with torch.no_grad():
            removed = to_device_tensor(
                self.similarity_function(removed_img),
                device
            )

        drop = (original - removed).clamp(min=0)

        # -----------------------------
        # Keep region
        # -----------------------------
        kept_img = apply_mask(image, region_mask, "keep")

        with torch.no_grad():
            kept = to_device_tensor(
                self.similarity_function(kept_img),
                device
            )

        frac_drop = drop / (original.abs() + EPS)

        metrics = {
            "RegionDrop": drop,
            "RegionKeep": kept,
            "FractionalDrop": frac_drop
        }

        # -----------------------------
        # Attribution metrics (SAFE)
        # -----------------------------
        if self.explainer is not None and attr_orig is not None:

            attr_removed = normalize(
                to_device_tensor(self.explainer.explain(removed_img), device)
            )
            # ===============================
            # 🔥 SAVE ATTRIBUTION MAP (NEW)
            # ===============================
            if save_dir is not None and region_name is not None:
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f"{region_name}.png")
                save_overlay_heatmap(removed_img, attr_removed, save_path)
            
            mask_2d = region_mask[0].bool().to(device)

            sim = cosine_similarity_between_maps(attr_orig, attr_removed)

            mass_shift = (
                torch.abs(attr_removed - attr_orig)[mask_2d].sum()
                / (attr_orig.sum() + EPS)
            )

            metrics["AttributionSimilarity"] = sim
            metrics["AttributionMassShift"] = mass_shift

        return metrics

    # =====================================
    # MAIN
    # =====================================
    def evaluate_all_regions(
        self,
        image,
        region_masks: Dict[str, torch.Tensor],
        causal_regions,
        spurious_regions, save_root=None, image_id="img"):
        image = to_device_tensor(image, self.device)

        # -----------------------------
        # Original similarity (ONCE)
        # -----------------------------
        with torch.no_grad():
            original = to_device_tensor(
                self.similarity_function(image),
                self.device
            )

        # -----------------------------
        # Compute attribution ONCE
        # -----------------------------
        attr_orig = None
        if self.explainer is not None:
            attr_orig = normalize(
                to_device_tensor(self.explainer.explain(image), self.device)
            )

        per_region = {}
        save_dir = None
        if save_root is not None:
            save_dir = os.path.join(save_root, image_id)
            # -----------------------------
        # Loop
        # -----------------------------
        for name, mask in region_masks.items():
            per_region[name] = self.compute_region_metrics(
                image,
                mask,
                original,
                attr_orig,
                save_dir=save_dir,
                region_name=name
            )

        # -----------------------------
        # Aggregate
        # -----------------------------
        causal_vals = torch.stack([
            per_region[r]["RegionDrop"] for r in causal_regions
        ])

        spurious_vals = torch.stack([
            per_region[r]["RegionDrop"] for r in spurious_regions
        ])

        mean_causal = causal_vals.mean()
        mean_spurious = spurious_vals.mean()

        # -----------------------------
        # FINAL METRICS
        # -----------------------------
        gap = mean_causal - mean_spurious
        ratio = mean_causal / (mean_spurious + EPS)
        normalized_gap = gap / (mean_causal + EPS)

        return {
            "PerRegionMetrics": per_region,
            "ConsolidatedScores": {
                "CausalSensitivity": mean_causal.item(),
                "SpuriousSensitivity": mean_spurious.item(),
                "CausalSpuriousGap": gap.item(),
                "CausalSpuriousRatio": ratio.item(),   # ⭐ USE THIS
                "NormalizedGapScore": normalized_gap.item()
            }
        }


# =====================================
# Dummy similarity
# =====================================
def dummy_similarity_function(image):
    return image.mean()


# =====================================
# Dummy explainer (works with torch)
# =====================================
class DummyExplainer:
    def explain(self, image):
        return torch.rand(image.shape[1], image.shape[2], device=image.device)


# =====================================
# Driver
# =====================================
if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image = torch.rand(3, 112, 112).to(device)

    region_masks = {
        "Eyes": np.zeros((112,112), dtype=np.float32),
        "Mouth": np.zeros((112,112), dtype=np.float32),
        "Hair": np.zeros((112,112), dtype=np.float32),
        "FaceCore": np.zeros((112,112), dtype=np.float32),
    }

    region_masks["Eyes"][30:40,40:70] = 1
    region_masks["Mouth"][70:85,45:70] = 1
    region_masks["Hair"][0:20,20:90] = 1
    region_masks["FaceCore"][20:85,30:80] = 1

    causal = ["FaceCore","Eyes","Mouth"]
    spurious = ["Hair"]

    evaluator = CounterfactualSensitivityEvaluator(
        dummy_similarity_function,
        DummyExplainer(),
        device=device
    )

    results = evaluator.evaluate_all_regions(
        image,
        region_masks,
        causal,
        spurious, save_root="counterfactual",
        image_id="sample_1"
    )

    import pprint
    pprint.pprint(results)

'''import numpy as np
from scipy.spatial.distance import cosine
import torch
import torch.nn.functional as F
from typing import Dict

# =====================================
# Utilities
# =====================================
def ensure_3d_mask(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Ensures mask has shape [C, H, W]
    """
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)              # [1,H,W]
    if mask.shape[0] == 1 and image.shape[0] > 1:
        mask = mask.repeat(image.shape[0], 1, 1)
    return mask

def apply_mask(image: torch.Tensor, mask: torch.Tensor, mode="zero") -> torch.Tensor:
    """
    image: [C,H,W]
    mask:  [H,W] or [1,H,W] or [C,H,W]
    """
    mask = ensure_3d_mask(image, mask).float()

    if mode == "zero":
        return image * (1.0 - mask)
    elif mode == "keep":
        return image * mask
    else:
        raise ValueError(f"Unknown mode: {mode}")

def normalize(x: torch.Tensor) -> torch.Tensor:
    x = x - x.min()
    return x / (x.max() + 1e-8)

def cosine_similarity_between_maps(a1: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
    """
    a1, a2: [H,W] or any shape
    """
    a1 = a1.flatten()
    a2 = a2.flatten()
    return F.cosine_similarity(a1, a2, dim=0)


# =====================================
# Counterfactual Sensitivity Evaluator
# =====================================
class CounterfactualSensitivityEvaluator:
    """
    Counterfactual sensitivity for causal vs spurious regions

    All operations are torch-only.
    """

    def __init__(self, similarity_function, explainer=None):
        """
        similarity_function: callable(image: Tensor[C,H,W]) -> scalar tensor
        explainer: optional object with explain(image) -> attribution map [H,W]
        """
        self.similarity_function = similarity_function
        self.explainer = explainer

    def compute_region_metrics(self, image: torch.Tensor, region_mask: torch.Tensor):
        metrics = {}

        # Original output
        original_similarity = self.similarity_function(image)

        # -----------------------------
        # Region Drop Sensitivity
        # -----------------------------
        image_removed = apply_mask(image, region_mask, mode="zero")
        similarity_removed = self.similarity_function(image_removed)
        region_drop_sensitivity = original_similarity - similarity_removed

        metrics["RegionDropSensitivity"] = region_drop_sensitivity

        # -----------------------------
        # Region Keep Sensitivity
        # -----------------------------
        image_kept = apply_mask(image, region_mask, mode="keep")
        region_keep_sensitivity = self.similarity_function(image_kept)

        metrics["RegionKeepSensitivity"] = region_keep_sensitivity

        # -----------------------------
        # Fractional Change
        # -----------------------------
        fractional_change = region_drop_sensitivity / (original_similarity + 1e-8)
        metrics["FractionalChangeInOutput"] = fractional_change
        if self.explainer is not None:
            attr_orig = normalize(self.explainer.explain(image))
            attr_removed = normalize(self.explainer.explain(image_removed))

            # Attribution similarity
            attr_similarity = cosine_similarity_between_maps(attr_orig, attr_removed)
            metrics["AttributionSimilarity"] = attr_similarity

            # Attribution mass shift inside region
            region_mask_2d = region_mask.bool()
            mass_shift = (
                torch.abs(attr_removed - attr_orig)[region_mask_2d].sum()
                / (attr_orig.sum() + 1e-8)
            )
            metrics["AttributionMassShift"] = mass_shift
        else:
            metrics["AttributionSimilarity"] = None
            metrics["AttributionMassShift"] = None

        return metrics

    # -------------------------
    # Evaluate all regions
    # -------------------------
    def evaluate_all_regions(
        self,
        image: torch.Tensor,
        region_masks: Dict[str, torch.Tensor],
        causal_region_names,
        spurious_region_names
        ):
        per_region_metrics = {}

        for name, mask in region_masks.items():
            per_region_metrics[name] = self.compute_region_metrics(image, mask)

        # -----------------------------
        # Consolidated causal vs spurious
        # -----------------------------
        mean_causal = torch.stack([
            torch.as_tensor(per_region_metrics[r]["RegionDropSensitivity"], device=image.device)
            for r in causal_region_names
        ]).mean()


        mean_spurious = torch.stack([
            torch.as_tensor(per_region_metrics[r]["RegionDropSensitivity"], device=image.device)
            for r in spurious_region_names
        ]).mean()

        gap = mean_causal - mean_spurious

        consolidated_scores = {
            "MeanCausalRegionDropSensitivity": mean_causal,
            "MeanSpuriousRegionDropSensitivity": mean_spurious,
            "CausalVsSpuriousGapRegionDropSensitivity": gap,
        }

        return {
            "PerRegionMetrics": per_region_metrics,
            "ConsolidatedScores": consolidated_scores
        }

# =====================================
# Dummy similarity function
# =====================================
def dummy_similarity_function(image):
    """Returns a scalar similarity (dummy implementation)"""
    return float(np.mean(image))

# =====================================
# Dummy explainer
# =====================================
class DummyExplainer:
    """Generates a random attribution map"""
    def explain(self, image):
        return np.random.rand(image.shape[0], image.shape[1]).astype(np.float32)

# =====================================
# Dummy driver
# =====================================
if __name__ == "__main__":
    # Dummy image
    image = np.random.rand(112,112,3).astype(np.float32)

    # Dummy region masks
    region_masks = {
        "FaceCore": np.zeros((112,112), np.float32),
        "Eyes": np.zeros((112,112), np.float32),
        "Mouth": np.zeros((112,112), np.float32),
        "JawBeard": np.zeros((112,112), np.float32),
        "Hair": np.zeros((112,112), np.float32),
        "Glasses": np.zeros((112,112), np.float32),
        "Mask": np.zeros((112,112), np.float32)
    }

    # Define simple example regions
    region_masks["Eyes"][30:40,40:70] = 1.0
    region_masks["Mouth"][70:85,45:70] = 1.0
    region_masks["Hair"][0:20,20:90] = 1.0
    region_masks["JawBeard"][85:105,35:75] = 1.0
    region_masks["FaceCore"][20:85,30:80] = 1.0

    # Define causal vs spurious
    causal_region_names = ["FaceCore","Eyes","Mouth"]
    spurious_region_names = ["Hair","Glasses","Mask","JawBeard"]

    explainer = DummyExplainer()
    evaluator = CounterfactualSensitivityEvaluator(dummy_similarity_function, explainer)
    results = evaluator.evaluate_all_regions(image, region_masks, causal_region_names, spurious_region_names)

    import pprint
    pprint.pprint(results)

import torch
import numpy as np

import mediapipe as mp
import cv2
import torch

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import torch
import numpy as np
import cv2


# 1. Base options: model path
base_options = python.BaseOptions(model_asset_path='face_landmarker.task')

# 2. FaceLandmarkerOptions (Tasks API)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE  # single image mode
)

# 3. Create detector
detector = vision.FaceLandmarker.create_from_options(options)

# --- assume 'detector' is already created from MediaPipe Tasks API ---

def get_landmarks(img_path):
    """
    Detects face landmarks using MediaPipe Tasks API

    Args:
        img_path (str): path to image

    Returns:
        landmarks: list of 468 NormalizedLandmark
        H, W: image height and width
    """
    mp_image = mp.Image.create_from_file(img_path)
    result = detector.detect(mp_image)

    if not result.face_landmarks:
        return None, None, None

    landmarks = result.face_landmarks[0]  # list of 468 landmarks
    H, W, _ = mp_image.numpy_view().shape

    return landmarks, H, W


def generate_concept_masks_mp(img_tensor, landmarks, H, W):
    """
    Generate counterfactual concept masks (smile, glasses, hair, mask)
    
    Args:
        img_tensor: torch.Tensor of shape (C,H,W)
        landmarks: list of 468 NormalizedLandmark
        H, W: image height and width

    Returns:
        cf_imgs: dict of concept_name -> masked torch.Tensor
    """
    if not isinstance(landmarks, (list, tuple)):
        raise TypeError(f"Expected landmarks as list, got {type(landmarks)}")

    cf_imgs = {}

    # --- canonical landmark indices ---
    MOUTH_IDX = [61, 291, 13, 14]
    LEFT_EYE_IDX = [33, 133]
    RIGHT_EYE_IDX = [362, 263]
    NOSE_IDX = [1, 2, 98]

    # --- helper: safe y-bounds extraction ---
    def y_bounds(indices, fallback):
        ys = []
        for idx in indices:
            lm = landmarks[idx]
            if 0.0 < lm.y < 1.0:
                ys.append(int(lm.y * H))
        if len(ys) == 0:
            return fallback
        return min(ys), max(ys)

    # ---------- SMILE / Mouth ----------
    y1, y2 = y_bounds(MOUTH_IDX, fallback=(int(0.55 * H), int(0.80 * H)))
    mask = torch.ones_like(img_tensor)
    mask[:, y1:y2, :] = 0
    cf_imgs["smile"] = img_tensor * mask

    # ---------- GLASSES / Eyes ----------
    left_eye = y_bounds(LEFT_EYE_IDX, fallback=None)
    right_eye = y_bounds(RIGHT_EYE_IDX, fallback=None)

    eye_ys = []
    if left_eye is not None:
        eye_ys.extend(left_eye)
    if right_eye is not None:
        eye_ys.extend(right_eye)

    if len(eye_ys) == 0:
        eye_y1, eye_y2 = int(0.25 * H), int(0.45 * H)
    else:
        eye_y1, eye_y2 = min(eye_ys), max(eye_ys)

    mask = torch.ones_like(img_tensor)
    mask[:, eye_y1:eye_y2, :] = 0
    cf_imgs["glasses"] = img_tensor * mask

    # ---------- HAIR (top region) ----------
    hair_y2 = eye_y1 if eye_y1 > 0 else int(0.30 * H)
    mask = torch.ones_like(img_tensor)
    mask[:, 0:hair_y2, :] = 0
    cf_imgs["hair"] = img_tensor * mask

    # ---------- MASK (nose + mouth) ----------
    nose_y1, nose_y2 = y_bounds(NOSE_IDX, fallback=(int(0.40 * H), int(0.60 * H)))
    mouth_y1, mouth_y2 = y_bounds(MOUTH_IDX, fallback=(int(0.55 * H), int(0.80 * H)))

    mask = torch.ones_like(img_tensor)
    mask[:, nose_y1:mouth_y2, :] = 0
    cf_imgs["mask"] = img_tensor * mask

    return cf_imgs


def generate_horizontal_occlusion(img):
    """
    Generate horizontal counterfactual slices: top/middle/bottom
    """
    _, H, W = img.shape
    part_height = H // 3
    cf_imgs = []
    for i in range(3):
        mask = torch.ones_like(img)
        mask[:, i*part_height:(i+1)*part_height, :] = 0
        cf_imgs.append(img * mask)
    return cf_imgs

def prediction_change(sim_fn, img, cf_imgs):
    """
    Absolute change in similarity between original image and counterfactuals
    """
    base_sim = sim_fn(img)
    changes = [abs(base_sim - sim_fn(cf)) for cf in cf_imgs]
    return np.mean(changes), np.std(changes)

def concept_sensitivity(sim_fn, img, concept_masks):
    """
    concept_masks: list of images where a concept is occluded (e.g., smile, glasses)
    Measure sensitivity of similarity to concept occlusion
    """
    return prediction_change(sim_fn, img, list(concept_masks.values()))

def alignment_correlation(sim_fn, img, rise_sal, cf_imgs):
    """
    Measure correlation between attribution change and prediction change
    across counterfactuals
    """
    base_sim = sim_fn(img)
    base_sal = rise_sal.flatten().numpy()
    sal_changes = []
    pred_changes = []

    for cf in cf_imgs:
        cf_sal = rise_sal  # Ideally run RISE on cf
        cf_sal = cf_sal.flatten().numpy()
        pred = sim_fn(cf)
        sal_change = np.linalg.norm(cf_sal - base_sal)
        pred_change = abs(base_sim - pred)
        sal_changes.append(sal_change)
        pred_changes.append(pred_change)

    # Pearson correlation
    if len(set(pred_changes)) <= 1:
        corr = 0.0  # avoid division by zero
    else:
        corr = np.corrcoef(sal_changes, pred_changes)[0,1]
    return corr

def compute_counterfactual_metrics(sim_fn, img, rise_sal, concept_masks=[]):
    """
    Compute all counterfactual alignment metrics:
    - prediction_change_mean/std
    - concept_sensitivity_mean/std
    - alignment_correlation
    """
    # Horizontal counterfactual slices
    cf_imgs = generate_horizontal_occlusion(img)

    pred_mean, pred_std = prediction_change(sim_fn, img, cf_imgs)
    concept_mean, concept_std = concept_sensitivity(sim_fn, img, concept_masks)
    align_corr = alignment_correlation(sim_fn, img, rise_sal, cf_imgs)

    return {
        "prediction_change_mean": pred_mean,
        "prediction_change_std": pred_std,
        "concept_sensitivity_mean": concept_mean,
        "concept_sensitivity_std": concept_std,
        "alignment_correlation": align_corr
    }
'''