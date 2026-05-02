# utils/image_utils.py
import cv2
import torch
# explainers/visualize_ep.py
import cv2
import numpy as np

import torch

def generate_horizontal_occlusion(img):
    """
    Generate 3 horizontal counterfactual slices: top/middle/bottom
    img: torch.Tensor (C x H x W)
    Returns: list of 3 counterfactual images with each slice occluded
    """
    _, H, W = img.shape
    part_height = H // 3
    cf_imgs = []

    for i in range(3):
        mask = torch.ones_like(img)
        mask[:, i*part_height:(i+1)*part_height, :] = 0
        cf_imgs.append(img * mask)
    return cf_imgs

def load_image(path, size=112):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    orig_size = img.shape
    img = cv2.resize(img, (size, size))
    img = torch.tensor(img).permute(2, 0, 1).float() / 255.0
    return img, orig_size

def normalize_map(saliency):
        saliency = saliency - saliency.min()
        saliency = saliency / (saliency.max() + 1e-8)
        return saliency


def overlay_heatmap(
    image,
    saliency,
    alpha=0.5,
    colormap=cv2.COLORMAP_JET
):
    """
    image: torch.Tensor [3, H, W] in [0,1]
    saliency: torch.Tensor OR np.ndarray [H, W] in [0,1]
    """

    # ---- IMAGE ----
    if isinstance(image, torch.Tensor):
        img = image.permute(1, 2, 0).cpu().numpy()
    else:
        img = image

    img = (img * 255).astype(np.uint8)

    # ---- SALIENCY ----
    if isinstance(saliency, torch.Tensor):
        sal = saliency.cpu().numpy()
    else:
        sal = saliency

    sal = (sal * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(sal, colormap)

    # ---- OVERLAY ----
    overlay = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)
    return overlay

def overlay_mask(img, mask, color=(0, 255, 0), alpha=0.5):
    """
    img: torch.Tensor or np.ndarray [3,H,W]
    mask: torch.Tensor or np.ndarray [H,W]
    """

    if isinstance(img, torch.Tensor):
        img = img.permute(1, 2, 0).cpu().numpy()

    img = (img * 255).astype(np.uint8)
    overlay = img.copy()

    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()

    overlay[mask > 0] = color
    return cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)

'''def overlay_heatmap(
    image,
    saliency,
    alpha=0.5,
    colormap=cv2.COLORMAP_JET
    ):
    """
    image: torch.Tensor [3, H, W] in [0,1]
    saliency: torch.Tensor [H, W] in [0,1]
    """

    img = image.permute(1, 2, 0).numpy()
    img = (img * 255).astype(np.uint8)

    heatmap = (saliency.numpy() * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, colormap)

    overlay = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)
    return overlay



def overlay_mask(img, mask, color=(0, 255, 0), alpha=0.5):
    """
    img: torch.Tensor [3,H,W]
    mask: torch.Tensor [H,W] binary
    """
    img = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    overlay = img.copy()

    overlay[mask.numpy() > 0] = color
    return cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)'''


