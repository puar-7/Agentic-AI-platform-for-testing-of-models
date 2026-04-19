from pydantic import BaseModel, Field
from typing import Optional, List, Literal


class PluginInputRequirements(BaseModel):
    """
    Declares which WorkflowInput fields this plugin needs forwarded
    to its MCP tool call payload.

    The dispatcher reads these flags and builds the payload dict from
    whatever WorkflowInput fields are marked True. Fields marked False
    are not sent — the plugin's MCP server never sees them, which keeps
    the interface narrow and explicit.
    """

    dataset_name: bool = Field(default=True)
    model_name: bool = Field(default=True)
    similarity: bool = Field(default=False)
    explainer: bool = Field(default=False)
    target_variable: bool = Field(default=False)
    spurious_attribute: bool = Field(default=False)


class PluginDefinition(BaseModel):
    """
    Full plugin record as stored in and returned from MongoDB.
    The `name` slug doubles as the execution_mode value the user
    submits in workflow configuration.
    """

    name: str = Field(
        ...,
        description=(
            "Unique slug used as execution_mode value. "
            "Lowercase alphanumeric + underscores only. "
            "e.g. 'gradcam_analysis', 'shap_v2', 'occlusion_sensitivity'"
        ),
    )
    display_name: str = Field(
        ...,
        description="Human-readable label shown in UI and reports",
    )
    description: str = Field(
        ...,
        description="What this plugin does — shown in plugin list and report header",
    )
    mcp_url: str = Field(
        ...,
        description=(
            "Full SSE endpoint URL of the plugin's MCP server. "
            "e.g. 'http://shap-service:8002/mcp/sse'"
        ),
    )
    input_requirements: PluginInputRequirements = Field(
        default_factory=PluginInputRequirements,
        description="Which WorkflowInput fields are forwarded to the plugin",
    )
    execution_type: Literal["sync", "async"] = Field(
        default="async",
        description=(
            "sync  — run_plugin tool returns result immediately.\n"
            "async — run_plugin returns job_id; dispatcher polls get_plugin_status."
        ),
    )
    poll_interval_seconds: int = Field(
        default=5,
        description="Seconds between status polls (async plugins only)",
        ge=1,
    )
    poll_timeout_seconds: int = Field(
        default=1800,
        description="Max seconds to wait before declaring timeout (async plugins only)",
        ge=30,
    )
    enabled: bool = Field(default=True)
    version: str = Field(default="1.0")
    created_at: Optional[str] = Field(default=None)
    updated_at: Optional[str] = Field(default=None)


class PluginCreate(BaseModel):
    """Request body for POST /plugins."""

    name: str
    display_name: str
    description: str
    mcp_url: str
    input_requirements: Optional[PluginInputRequirements] = None
    execution_type: Literal["sync", "async"] = "async"
    poll_interval_seconds: int = Field(default=5, ge=1)
    poll_timeout_seconds: int = Field(default=1800, ge=30)
    version: str = "1.0"


class PluginUpdate(BaseModel):
    """
    Request body for PUT /plugins/{name}.
    All fields are optional — only supplied fields are changed.
    """

    display_name: Optional[str] = None
    description: Optional[str] = None
    mcp_url: Optional[str] = None
    input_requirements: Optional[PluginInputRequirements] = None
    execution_type: Optional[Literal["sync", "async"]] = None
    poll_interval_seconds: Optional[int] = Field(default=None, ge=1)
    poll_timeout_seconds: Optional[int] = Field(default=None, ge=30)
    enabled: Optional[bool] = None
    version: Optional[str] = None


class PluginValidateResponse(BaseModel):
    """Response body for POST /plugins/{name}/validate."""

    reachable: bool
    message: str
    tools_discovered: List[str] = Field(default_factory=list)
    missing_required_tools: List[str] = Field(default_factory=list)