# generate_metadata.py
#
# Production-safe metadata generator.
# Env-based paths, structured returns, resume-safe.

import os
import pickle


# ==========================================================
# Environment-Based Base Directory
# ==========================================================

BASE_METADATA_DIR = os.getenv("BASE_METADATA_DIR", "metadata")


class MetadataGenerator:
    """
    Production-safe metadata generator.

    - No hardcoded paths
    - Resume-safe
    - API structured response
    - Works for flat & identity-folder datasets
    """

    def __init__(self, dataset_path: str, dataset_name: str):

        self.dataset_path = os.path.abspath(dataset_path)
        self.dataset_name = dataset_name.lower()

        # Deployment-safe metadata directory
        self.output_dir = os.path.join(BASE_METADATA_DIR)
        os.makedirs(self.output_dir, exist_ok=True)

        self.output_path = os.path.join(
            self.output_dir,
            f"{self.dataset_name}_metadata.pkl"
        )

    # ----------------------------------------------------------
    # GENERATE METADATA
    # ----------------------------------------------------------

    def generate(self, overwrite: bool = False):
        try:

            # Resume-safe check
            if os.path.exists(self.output_path) and not overwrite:
                return {
                    "status": "success",
                    "summary": "Metadata already exists. Skipped generation.",
                    "raw_output": {
                        "metadata_path": self.output_path,
                        "dataset": self.dataset_name
                    }
                }

            if not os.path.exists(self.dataset_path):
                raise FileNotFoundError(
                    f"Dataset path not found: {self.dataset_path}"
                )

            paths = []
            labels = []
            label_counter = 0

            subfolders = [
                d for d in os.listdir(self.dataset_path)
                if os.path.isdir(os.path.join(self.dataset_path, d))
            ]

            # ------------------------------------------------------
            # CASE 1 — Identity Folder Dataset
            # ------------------------------------------------------
            if subfolders:

                for identity in sorted(subfolders):

                    identity_path = os.path.join(self.dataset_path, identity)

                    image_files = [
                        f for f in os.listdir(identity_path)
                        if f.lower().endswith((".jpg", ".jpeg", ".png"))
                    ]

                    for img in sorted(image_files):
                        full_path = os.path.abspath(
                            os.path.join(identity_path, img)
                        )
                        paths.append(full_path)
                        labels.append(label_counter)

                    label_counter += 1

                dataset_structure = "identity_folder"

            # ------------------------------------------------------
            # CASE 2 — Flat Dataset
            # ------------------------------------------------------
            else:

                image_files = [
                    f for f in os.listdir(self.dataset_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ]

                for idx, img in enumerate(sorted(image_files)):
                    full_path = os.path.abspath(
                        os.path.join(self.dataset_path, img)
                    )
                    paths.append(full_path)
                    labels.append(idx)

                dataset_structure = "flat"

            if len(paths) == 0:
                raise ValueError("No images found in dataset.")

            metadata = {
                "paths": paths,
                "labels": labels
            }

            with open(self.output_path, "wb") as f:
                pickle.dump(metadata, f)

            return {
                "status": "success",
                "summary": "Metadata generated successfully.",
                "raw_output": {
                    "metadata_path": self.output_path,
                    "dataset": self.dataset_name,
                    "dataset_structure": dataset_structure,
                    "total_images": len(paths),
                    "total_labels": len(set(labels))
                }
            }

        except Exception as e:
            return {
                "status": "failure",
                "summary": str(e),
                "raw_output": {}
            }
