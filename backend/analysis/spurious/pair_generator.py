"""
backend/analysis/spurious/pair_generator.py

Auto-generates image pairs from a dataset if the user doesn't
provide a pairs CSV file.
"""

import os
import random
import pandas as pd


def generate_pairs_from_directory(dataset_path: str, output_csv: str, max_pairs: int = 50):
    """
    Creates a dummy pairs CSV from images in a directory.
    Note: Since we don't have ground-truth attribute annotations,
    we just randomly pair images and assign a dummy attribute "Attribute_X".
    This allows the spurious pipeline to run for testing, though the
    results won't mean much without real attribute pairs.
    """
    images = [f for f in os.listdir(dataset_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    images.sort()
    
    if len(images) < 2:
        raise ValueError(f"Need at least 2 images in {dataset_path} to generate pairs.")
        
    pairs = []
    num_pairs = min(max_pairs, len(images) // 2)
    
    for i in range(num_pairs):
        img_a = images[i * 2]
        img_b = images[i * 2 + 1]
        
        pairs.append({
            "identity": f"id_{i}",
            "img_A": img_a,
            "img_B": img_b,
            "attribute": "Synthetic_Attr",
            "attr_A": 0,
            "attr_B": 1,
            "distance": 1
        })
        
    df = pd.DataFrame(pairs)
    df.to_csv(output_csv, index=False)
    return output_csv
