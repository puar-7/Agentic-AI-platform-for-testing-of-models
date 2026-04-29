# utils/transforms.py
#
# Centralized image transforms for all models.
# Used by: dataset_loader, inference, all explainers, evaluation metrics.
# Ensures every component uses the exact same preprocessing.

from torchvision import transforms


def get_transform(model_name: str):
    """
    Returns the appropriate torchvision transform pipeline
    for the given model name.

    Supported models:
        FACENET  → 160×160, VGGFace2 normalization
        RESNET   → 224×224, ImageNet normalization
        VGGFACE  → 224×224, ImageNet normalization
    """
    model_name = model_name.upper()

    if model_name == "FACENET":
        return transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

    elif model_name in ["RESNET", "VGGFACE"]:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    else:
        raise ValueError(f"Unsupported model: {model_name}")
