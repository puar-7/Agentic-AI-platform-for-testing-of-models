"""
backend/scripts/test_report_builder.py

Standalone test for ReportBuilder.
Run from the project root directory:

    python backend/scripts/test_report_builder.py

Opens nothing automatically — inspect the output file manually in Word
or LibreOffice to verify layout before wiring into the graph.

The dummy data mirrors what the real pipeline produces so the test is
as representative as possible.
"""

import os
import sys

# Allow imports from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.services.report_builder import ReportBuilder

# ---------------------------------------------------------------
# Dummy data — mirrors real pipeline output shape
# ---------------------------------------------------------------

DUMMY_CONFIG = {
    "dataset_name":       "CELEBA",
    "model_name":         "RESNET",
    "similarity":         "COSINE",
    "explainer":          "LIME",
    "execution_mode":     "black",
    "target_variable":    None,
    "spurious_attribute": None,
}

DUMMY_METRICS = {
    "top1_accuracy":      0.8731,
    "top5_accuracy":      0.9412,
    "mrr":                0.9102,
    "avg_top2_score":     0.7843,
    "avg_similarity_gap": 0.0928,
}

# No real images available during testing — builder should insert
# placeholder text gracefully.
DUMMY_IMAGES = [
    {
        "image_id":    "img_000001",
        "overlay_url": "/outputs/heatmaps/overlays/img_000001_overlay.jpg",
        "heatmap_url": "/outputs/heatmaps/heatmap_images/img_000001_heatmap.jpg",
    },
    {
        "image_id":    "img_000002",
        "overlay_url": "/outputs/heatmaps/overlays/img_000002_overlay.jpg",
        "heatmap_url": "/outputs/heatmaps/heatmap_images/img_000002_heatmap.jpg",
    },
]

DUMMY_ANALYSIS = """
**1. Retrieval Quality Assessment**

The Top-1 accuracy of 87.31% and Top-5 accuracy of 94.12% indicate a strong embedding space for the CelebA dataset under a ResNet-50 backbone. The Mean Reciprocal Rank of 0.9102 confirms that when the top-1 match is incorrect, the correct identity typically appears within the first two results. The average similarity gap of 0.0928 is moderately healthy — it suggests the decision boundary between the nearest matching and non-matching identities is not trivially separable, and there may be edge cases where near-duplicate faces cause retrieval confusion.

**2. Explainability Coherence**

Given that LIME generated explanation images for sampled queries, the pipeline ran to completion. For face recognition tasks, coherent LIME outputs should highlight periocular regions (eyes, eyebrows), the nose bridge, and jaw contour — the regions most stable under illumination and pose change. If heatmaps concentrate on background or hair regions, this signals that the model may have learned spurious correlations from the CelebA dataset's controlled studio conditions. LIME's superpixel segmentation can over-smooth fine facial features, which is a known limitation for high-frequency identity-discriminating cues.

**3. Failure Mode Analysis**

The similarity gap of 0.0928, while positive, leaves room for near-identity confusion. The most likely failure mode is cross-identity retrieval for faces sharing strong demographic attributes (age, skin tone, facial structure). The CelebA dataset's celebrity-domain bias means the model may generalise poorly to non-celebrity or out-of-distribution face images. A Top-1 accuracy below 90% for a relatively controlled dataset also implies that pose variation and occlusion would cause meaningful degradation in real-world scenarios.

**4. Recommendations**

1. **Evaluate on LFW**: Cross-evaluate the trained index on Labeled Faces in the Wild to measure out-of-distribution generalisation before any deployment decision.
2. **Augment for pose variation**: Re-extract embeddings after adding random rotation, flip, and brightness jitter during the FAISS indexing phase to improve robustness.
3. **Increase LIME samples**: The current configuration uses a limited sample count. Increasing num_samples to 500+ will produce more stable superpixel importance maps and reduce variance in the heatmaps.
4. **Add SHAP comparison**: Running SHAP alongside LIME on the same query set will reveal whether both methods agree on the salient facial regions, which would strengthen the explainability conclusions.
5. **Inspect similarity gap distribution**: Compute the full distribution of per-query similarity gaps rather than just the mean. A bimodal distribution would indicate a subset of identities where the model is fundamentally uncertain.
"""

DUMMY_WHITE_BOX = {
    "status":  "success",
    "summary": "Placeholder white-box result",
    "raw_output": {},
}

# ---------------------------------------------------------------
# Run
# ---------------------------------------------------------------

def main():
    output_dir = "backend/storage/reports"
    os.makedirs(output_dir, exist_ok=True)

    builder   = ReportBuilder()
    report_id = "test_report_001"

    print(f"Building test report (id={report_id}) ...")

    path = builder.build(
        config           = DUMMY_CONFIG,
        metric_values    = DUMMY_METRICS,
        images           = DUMMY_IMAGES,
        analysis_text    = DUMMY_ANALYSIS.strip(),
        report_id        = report_id,
        white_box_result = DUMMY_WHITE_BOX,
    )

    print(f"\nReport saved to:\n  {path}")
    print("\nOpen this file in Word or LibreOffice to verify layout.")
    print("Expected structure:")
    print("  Page 1 — Cover page")
    print("  Page 2 — Experiment Configuration table")
    print("  Page 3 — Retrieval Metrics table")
    print("  Page 4 — Explainability Visualisations (placeholder text)")
    print("  Page 5 — LLM Analytical Assessment")


if __name__ == "__main__":
    main()