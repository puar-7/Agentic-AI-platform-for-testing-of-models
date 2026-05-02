"""
backend/analysis/spurious/pair_generator.py

Auto-generates image pairs from a dataset if the user doesn't
provide a pairs CSV file.
"""

import csv
import os


def generate_pairs_from_directory(
    dataset_path: str,
    output_csv: str,
    max_pairs: int = 50,
):
    """
    Create a simple pairs CSV from the available images in a directory.
    """
    images = [
        filename
        for filename in os.listdir(dataset_path)
        if filename.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    images.sort()

    if len(images) < 2:
        raise ValueError(f"Need at least 2 images in {dataset_path} to generate pairs.")

    num_pairs = min(max_pairs, len(images) // 2)
    fieldnames = [
        "identity",
        "img_A",
        "img_B",
        "attribute",
        "attr_A",
        "attr_B",
        "distance",
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(num_pairs):
            writer.writerow(
                {
                    "identity": f"id_{index}",
                    "img_A": images[index * 2],
                    "img_B": images[index * 2 + 1],
                    "attribute": "Synthetic_Attr",
                    "attr_A": 0,
                    "attr_B": 1,
                    "distance": 1,
                }
            )

    return output_csv
