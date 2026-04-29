from pydantic import BaseModel, Field
from typing import Literal, Optional


class WorkflowInput(BaseModel):
    """
    Structured workflow configuration provided by the user in workflow mode.

    execution_mode is typed as str (not Literal) so that dynamically
    registered plugin names — which are not known at import time — pass
    Pydantic validation without error. The whitelist check (white / black /
    both / registered plugin name) is performed by WorkflowInputParserNode
    using the live MongoDB plugin registry.
    """

    dataset_name: Literal["CELEBA", "VGGFACE2", "DIGIFACE", "LFW"] = Field(
        ...,
        description="Supported datasets: CELEBA, VGGFACE2, DIGIFACE, LFW"
    )

    model_name: Literal["RESNET", "FACENET", "VGGFACE"] = Field(
        ...,
        description="Supported models: RESNET, FACENET, VGGFACE"
    )

    target_variable: Optional[str] = Field(
        default=None,
        description="Target variable for prediction (reserved for future use)"
    )

    spurious_attribute: Optional[str] = Field(
        default=None,
        description="Spurious attribute for bias analysis (reserved for future use)"
    )

    execution_mode: str = Field(
        ...,
        description=(
            "Execution mode: 'white', 'black', 'both', or the name slug "
            "of any registered plugin (e.g. 'gradcam_analysis', 'shap_v2'). "
            "Validated by WorkflowInputParserNode against the live plugin registry."
        )
    )

    similarity: Literal["COSINE", "EUCLIDEAN"] = Field(
        default="COSINE",
        description="Similarity measure for retrieval"
    )

    explainer: Literal["LIME", "SHAP", "RISE"] = Field(
        default="LIME",
        description="Explainability method"
    )