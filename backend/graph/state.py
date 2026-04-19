"""
backend/graph/state.py

Changes from previous version:
    - session_id  : carries the user's session ID through the graph so nodes
                    can perform session-aware operations.
    - user_id     : carries the authenticated user's ID for attribution.
    - is_persistent: controls which document store LocalRetrieverNode uses.
                    True  (default) → shared global store (all users).
                    False           → session-scoped ephemeral store for session_id.

    These three fields are set by chat_routes.py before graph invocation and
    read by LocalRetrieverNode._resolve_store(). No node ever writes to them.
    All other fields are unchanged from the previous version.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Literal, Any, Dict

from backend.schemas.workflow_input import WorkflowInput
from backend.schemas.execution_result import ExecutionResult


class GraphState(BaseModel):
    """
    Global state object passed between LangGraph nodes.
    Single source of truth for the entire pipeline execution.
    """

    # --- Mode control ---
    mode: Literal["chat", "workflow"] = Field(
        ...,
        description="Current operating mode of the system"
    )

    # --- Session identity (NEW) ---
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "Chat session ID. Read by LocalRetrieverNode to select the "
            "correct document store when is_persistent=False."
        )
    )
    user_id: Optional[str] = Field(
        default=None,
        description=(
            "Authenticated user ID for attribution and audit. "
            "Set from the JWT token in chat_routes.py."
        )
    )
    is_persistent: bool = Field(
        default=True,
        description=(
            "True  → use the shared global document store (all users share). "
            "False → use the session-scoped ephemeral store keyed by session_id. "
            "Defaults to True so workflow mode and any legacy caller is unaffected."
        )
    )

    # --- Chat-related state ---
    user_message: Optional[str] = Field(
        default=None,
        description="Latest user message from chat"
    )
    chat_history: List[Any] = Field(
        default_factory=list,
        description="Conversation history"
    )
    llm_provider: Optional[str] = Field(
        default=None,
        description=(
            "LLM provider override for this request. "
            "When set, ChatLLMNode uses this provider instead of the "
            "default server-wide LLM. Enables per-user model selection."
        )
    )
    uploaded_docs: List[Any] = Field(
        default_factory=list,
        description="Uploaded local documents"
    )
    retrieved_docs: Optional[List[Any]] = Field(
        default=None,
        description="Documents retrieved for chat-based QA"
    )
    chat_response: Optional[str] = Field(
        default=None,
        description="LLM-generated chat response"
    )

    # --- Workflow-related state ---
    workflow_input: Optional[WorkflowInput] = Field(
        default=None,
        description="Parsed workflow configuration"
    )
    route: Optional[str] = Field(
        default=None,
        description="Routing decision produced by RouterNode"
    )
    white_box_result: Optional[ExecutionResult] = Field(
        default=None,
        description="Result from white-box analysis"
    )
    black_box_result: Optional[ExecutionResult] = Field(
        default=None,
        description="Result from black-box analysis"
    )
    plugin_result: Optional[ExecutionResult] = Field(
        default=None,
        description=(
            "Result from a dynamically registered plugin. "
            "Set by PluginDispatcherNode when route='plugin_path'."
        )
    )
    plugin_name: Optional[str] = Field(
        default=None,
        description=(
            "Slug name of the plugin being executed. "
            "Written by WorkflowInputParserNode, read by RouterNode "
            "and PluginDispatcherNode."
        )
    )

    # --- Post-processing ---
    report: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Structured workflow report"
    )
    report_path: Optional[str] = Field(
        default=None,
        description=(
            "Absolute filesystem path to the generated .docx report file. "
            "None if report generation was not attempted or failed."
        )
    )
    evaluation: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Structured evaluation summary"
    )

    # --- Error handling ---
    error: Optional[str] = Field(
        default=None,
        description="Error message if any node fails"
    )