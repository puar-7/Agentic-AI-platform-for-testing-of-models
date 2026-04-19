"""
backend/nodes/workflow/router_node.py

Determines which workflow execution path to take based on execution_mode.

Change from original:
    - Any execution_mode that is not white/black/both is normalized to
      "plugin_path". The specific plugin name was already written to
      state.plugin_name by WorkflowInputParserNode, so RouterNode does
      not need to look it up — it just needs to route correctly.
    - "plugin_path" must be registered as a conditional edge target in
      UnifiedGraph._build_graph().
"""

from backend.graph.state import GraphState


class RouterNode:
    """
    Normalises execution_mode into one of four route strings:
        white_path  — WhiteBoxNode
        black_path  — BlackBoxNode
        both_path   — ParallelExecutionNode (fans to both)
        plugin_path — PluginDispatcherNode
    """

    def __call__(self, state: GraphState) -> dict:

        if not state.workflow_input:
            # Should not reach here if WorkflowInputParserNode ran correctly,
            # but guard anyway to avoid a silent None error.
            return {
                "error": "Workflow input missing during routing.",
            }

        mode = state.workflow_input.execution_mode

        if mode == "white":
            return {"route": "white_path"}

        if mode == "black":
            return {"route": "black_path"}

        if mode == "both":
            return {"route": "both_path"}

        # Any other value is a registered plugin name.
        # plugin_name was already set in state by WorkflowInputParserNode.
        # We only need to route; the dispatcher reads state.plugin_name.
        return {"route": "plugin_path"}