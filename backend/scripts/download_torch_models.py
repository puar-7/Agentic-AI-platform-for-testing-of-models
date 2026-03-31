"""
scripts/download_torch_models.py

Pre-downloads ResNet-50 and FaceNet (VGGFace2) weights into the directory
pointed at by TORCH_HOME. This script is run as a RUN step in the blackbox
Dockerfile so weights are baked into the image and never fetched at runtime.

Usage (in Dockerfile):
    ENV TORCH_HOME=/app/.cache/torch
    RUN python scripts/download_torch_models.py

Usage (local, to pre-populate a cache you can COPY into the image):
    TORCH_HOME=/some/path python scripts/download_torch_models.py

NOTE on FaceNet:
    facenet-pytorch downloads weights from a Google Drive URL. If Google
    Drive is blocked in your build environment, see the fallback comment
    below — you can manually download the .pt file and COPY it into the
    image instead, then remove the FaceNet section from this script.
"""

import os
import sys

# ---------------------------------------------------------------
# Resolve cache directory
# ---------------------------------------------------------------
torch_home = os.environ.get("TORCH_HOME", "/app/.cache/torch")
os.makedirs(torch_home, exist_ok=True)
os.environ["TORCH_HOME"] = torch_home

print(f"[download_torch_models] TORCH_HOME = {torch_home}")

# ---------------------------------------------------------------
# Step 1 — ResNet-50 (ImageNet pretrained)
# torchvision stores weights in TORCH_HOME/hub/checkpoints/
# ~100 MB download
# ---------------------------------------------------------------
print("\n[download_torch_models] Downloading ResNet-50 (ImageNet1K_V2)...")

try:
    import torch
    from torchvision import models

    # Explicitly set hub dir so torchvision uses our TORCH_HOME
    torch.hub.set_dir(torch_home)

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.eval()

    print("[download_torch_models] ResNet-50 done ✓")

except Exception as e:
    print(f"[download_torch_models] ERROR downloading ResNet-50: {type(e).__name__}: {e}")
    sys.exit(1)

# ---------------------------------------------------------------
# Step 2 — FaceNet / InceptionResnetV1 (VGGFace2 pretrained)
#
# facenet-pytorch downloads from Google Drive by default.
# The weights land in: ~/.cache/torch/facenet-pytorch/
# After download, they can be found at:
#   {torch_home}/facenet-pytorch/20180402-114759-vggface2.pt
#
# FALLBACK if Google Drive is blocked at build time:
#   1. Download manually from:
#      https://drive.google.com/open?id=1EXPBSXwTaqrSC0OhUdXNmKSh9qJUQ55-
#   2. Place at: {torch_home}/facenet-pytorch/20180402-114759-vggface2.pt
#   3. Comment out this section.
# ~90 MB download
# ---------------------------------------------------------------
print("\n[download_torch_models] Downloading FaceNet (VGGFace2)...")

try:
    from facenet_pytorch import InceptionResnetV1

    # Passing pretrained='vggface2' triggers the weight download.
    # cache_dir must match what ModelLoader uses at runtime.
    facenet_cache = os.path.join(torch_home, "facenet-pytorch")
    os.makedirs(facenet_cache, exist_ok=True)

    model = InceptionResnetV1(
        pretrained="vggface2",
        cache_dir=facenet_cache,
    )
    model.eval()

    print("[download_torch_models] FaceNet done ✓")

except ImportError:
    print(
        "[download_torch_models] WARNING: facenet-pytorch is not installed. "
        "Skipping FaceNet download. Install it with: pip install facenet-pytorch"
    )

except Exception as e:
    print(
        f"[download_torch_models] WARNING: FaceNet download failed: "
        f"{type(e).__name__}: {e}\n"
        f"  If Google Drive is blocked, see the FALLBACK comment in this script."
    )
    # Not a hard exit — ResNet succeeded. Docker build continues.
    # FaceNet will fail at runtime if the weights are missing.

print("\n[download_torch_models] Completed.")