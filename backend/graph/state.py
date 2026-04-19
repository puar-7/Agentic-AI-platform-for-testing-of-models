from pydantic import BaseModel, Field
from typing import Optional, List, Literal, Any, Dict

from backend.schemas.workflow_input import WorkflowInput
from backend.schemas.execution_result import ExecutionResult


class GraphState(BaseModel):
    """
    Global state object passed between LangGraph nodes.
    This is the single source of truth for the entire system.

    Changes from original:
        - plugin_result: Optional[ExecutionResult] — result from plugin execution
        - plugin_name: Optional[str] — slug of the plugin being dispatched to,
          written by WorkflowInputParserNode and read by PluginDispatcherNode
    """

    # --- Mode control ---
    mode: Literal["chat", "workflow"] = Field(
        ...,
        description="Current operating mode of the system"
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
            "Written by WorkflowInputParserNode when execution_mode is a plugin. "
            "Read by RouterNode and PluginDispatcherNode."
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
        description="Error message, if any node fails"
    )