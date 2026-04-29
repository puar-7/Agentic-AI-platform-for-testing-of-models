# core/dataset_loader.py
#
# Merged version: DRDO XAI's generic path-based loading +
# your Celery daemon-safe num_workers logic.

import os
import multiprocessing
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch

from utils.transforms import get_transform


# ----------------------------------------------------------
# ENVIRONMENT-BASED DATA ROOT (PRODUCTION SAFE)
# ----------------------------------------------------------

BASE_DATA_DIR = os.getenv("DATA_DIR", None)


# ==============================================================
# FACE DATASET
# ==============================================================

class FaceDataset(Dataset):
    """
    Hybrid Face Dataset Loader

    Supports:
    1. Flat structure   (e.g., CelebA)
    2. Identity folder  (e.g., VGGFace2, LFW, DigiFace)

    Returns:
        image_tensor, label, image_path
    """

    SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

    def __init__(self, root_dir: str, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        self.samples = []
        self.label_to_index = {}
        self.index_to_label = {}

        self._load_dataset()

    # ----------------------------------------------------------

    def _load_dataset(self):
        if not os.path.exists(self.root_dir):
            raise RuntimeError(f"Dataset path does not exist: {self.root_dir}")

        entries = sorted(os.listdir(self.root_dir))

        subfolders = [
            d for d in entries
            if os.path.isdir(os.path.join(self.root_dir, d))
        ]

        image_files = [
            f for f in entries
            if f.lower().endswith(self.SUPPORTED_EXTENSIONS)
        ]

        # ------------------------------------------------------
        # CASE 1: Identity-based dataset (VGGFace2 / LFW / DigiFace)
        # ------------------------------------------------------
        if len(subfolders) > 0:

            for label_id, identity in enumerate(subfolders):
                identity_path = os.path.join(self.root_dir, identity)

                self.label_to_index[identity] = label_id
                self.index_to_label[label_id] = identity

                for file in os.listdir(identity_path):
                    if file.lower().endswith(self.SUPPORTED_EXTENSIONS):
                        img_path = os.path.join(identity_path, file)
                        self.samples.append((img_path, label_id))

        # ------------------------------------------------------
        # CASE 2: Flat dataset (CelebA)
        # ------------------------------------------------------
        elif len(image_files) > 0:

            for idx, file in enumerate(image_files):
                img_path = os.path.join(self.root_dir, file)

                self.samples.append((img_path, idx))
                self.label_to_index[file] = idx
                self.index_to_label[idx] = file

        else:
            raise RuntimeError("No images found in dataset.")

    # ----------------------------------------------------------

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label, img_path


# ==============================================================
# DATASET LOADER (MERGED — GENERIC PATH + CELERY-SAFE)
# ==============================================================

class DatasetLoader:
    """
    Production-ready Dataset Loader

    - Generic dataset_path (supports any folder structure)
    - Dynamic transforms (based on model via centralized get_transform)
    - Celery daemon-safe num_workers logic
    - No hardcoded dataset map
    """

    def __init__(
        self,
        dataset_path: str,
        model_name: str = "RESNET",
        batch_size: int = 8,
        shuffle: bool = True,
        num_workers: int = None
    ):
        # ------------------------------------------------------
        # PATH RESOLUTION
        # ------------------------------------------------------

        if BASE_DATA_DIR and not os.path.isabs(dataset_path):
            dataset_path = os.path.join(BASE_DATA_DIR, dataset_path)

        self.dataset_path = os.path.abspath(dataset_path)

        self.model_name = model_name.upper()

        self.batch_size = batch_size
        self.shuffle = shuffle

        # ------------------------------------------------------
        # CELERY DAEMON-SAFE NUM_WORKERS
        # Daemon processes cannot spawn child processes.
        # num_workers=0 forces DataLoader to load data in main thread.
        # ------------------------------------------------------
        if multiprocessing.current_process().daemon:
            self.num_workers = 0
        elif num_workers is not None:
            self.num_workers = num_workers
        else:
            self.num_workers = min(4, os.cpu_count())

        if not os.path.exists(self.dataset_path):
            raise RuntimeError(f"Dataset folder not found: {self.dataset_path}")

        # ------------------------------------------------------
        # DYNAMIC TRANSFORM (CENTRALIZED)
        # ------------------------------------------------------

        self.transform = get_transform(self.model_name)

    # ----------------------------------------------------------

    def get_loader(self):

        dataset = FaceDataset(
            root_dir=self.dataset_path,
            transform=self.transform
        )

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available() and self.num_workers > 0,
            drop_last=False
        )

        return dataloader, dataset
