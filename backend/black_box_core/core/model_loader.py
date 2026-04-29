# core/model_loader.py
#
# Production-ready Model Loader.
#
# Supports two modes:
#   1. Path-based: ModelLoader(model_path="model_resnet.pt")
#   2. Name-based fallback: ModelLoader(model_name="RESNET")
#
# Features:
#   - PyTorch 2.6+ weights_only=False fix
#   - Auto-infers embedding dimension
#   - Supports ResNet / FaceNet / VGGFace

import os
import torch
import torch.nn as nn
from torchvision import models


class ModelLoader:
    """
    Production-ready Model Loader.

    Features:
    1) Loads full model from disk (PyTorch 2.6+ safe)
    2) Optional fallback to named pretrained models
    3) Automatically infers embedding dimension
    4) Supports ResNet / FaceNet / VGGFace / any nn.Module

    Usage:
        # Path-based (preferred for production)
        loader = ModelLoader(model_path="model_resnet.pt")

        # Name-based fallback (downloads pretrained)
        loader = ModelLoader(model_name="RESNET")

    IMPORTANT:
    Uses weights_only=False for PyTorch 2.6+ compatibility.
    """

    SUPPORTED_MODELS = ["RESNET", "FACENET", "VGGFACE"]

    def __init__(self, model_name: str = None, model_path: str = None, device: str = None):
        self.model_name = model_name.upper() if model_name else None
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = None
        self.embedding_dim = None

        # Priority: model_path > model_name > error
        if self.model_path:
            self._load_from_file()
        elif self.model_name:
            self._load_by_name()
        else:
            raise ValueError(
                "Must provide either model_path or model_name."
            )

    # ----------------------------------------------------------
    # Load Model From File (PyTorch 2.6+ FIXED)
    # ----------------------------------------------------------

    def _load_from_file(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}"
            )

        try:
            # CRITICAL FIX FOR PYTORCH 2.6+
            loaded_obj = torch.load(
                self.model_path,
                map_location=self.device,
                weights_only=False  # REQUIRED
            )

            if not isinstance(loaded_obj, torch.nn.Module):
                raise ValueError(
                    "Saved object must be a full torch.nn.Module model."
                )

            self.model = loaded_obj
            self.model.eval()
            self.model.to(self.device)

            self._infer_embedding_dim()

        except Exception as e:
            raise RuntimeError(f"Failed to load model from file: {str(e)}")

    # ----------------------------------------------------------
    # Load By Name (Pretrained Fallback)
    # ----------------------------------------------------------

    def _load_by_name(self):
        if self.model_name not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model '{self.model_name}'. "
                f"Supported models: {self.SUPPORTED_MODELS}"
            )

        if self.model_name == "RESNET":
            self._load_resnet()

        elif self.model_name == "FACENET":
            self._load_facenet()

        elif self.model_name == "VGGFACE":
            self._load_vggface()

    def _load_resnet(self):
        model = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2
        )
        model.fc = nn.Identity()  # remove classifier
        model.eval()
        model.to(self.device)

        self.model = model
        self.embedding_dim = 2048

    def _load_facenet(self):
        try:
            from facenet_pytorch import InceptionResnetV1
        except ImportError:
            raise ImportError(
                "facenet-pytorch is not installed.\n"
                "Install it using: pip install facenet-pytorch"
            )

        model = InceptionResnetV1(pretrained="vggface2")
        model.eval()
        model.to(self.device)

        self.model = model
        self.embedding_dim = 512

    def _load_vggface(self):
        """
        Simplified VGGFace using ResNet50 backbone.
        No pretrained weights — used only as embedding extractor.
        """
        model = models.resnet50(weights=None)
        model.fc = nn.Identity()
        model.eval()
        model.to(self.device)

        self.model = model
        self.embedding_dim = 2048

    # ----------------------------------------------------------
    # Automatically Infer Embedding Dimension
    # ----------------------------------------------------------

    def _infer_embedding_dim(self):
        try:
            # Try standard image input first
            dummy = torch.randn(1, 3, 224, 224).to(self.device)

            with torch.no_grad():
                output = self.model(dummy)

            if len(output.shape) == 2:
                self.embedding_dim = output.shape[1]
            else:
                self.embedding_dim = output.view(output.size(0), -1).shape[1]

        except Exception:
            # If dummy forward fails (e.g. FaceNet size mismatch),
            # fallback to manual known cases
            model_name = self.model.__class__.__name__.lower()

            if "resnet" in model_name:
                self.embedding_dim = 2048
            elif "inceptionresnet" in model_name:
                self.embedding_dim = 512
            else:
                self.embedding_dim = None

    # ----------------------------------------------------------
    # Public Getters
    # ----------------------------------------------------------

    def get_model(self):
        return self.model

    def get_embedding_dim(self):
        return self.embedding_dim
