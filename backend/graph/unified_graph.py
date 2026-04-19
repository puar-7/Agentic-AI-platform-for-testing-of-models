"""
backend/graph/unified_graph.py

Single compiled LangGraph graph handling both Chat and Workflow modes.

Changes from original:
    - Accepts plugin_store: Optional[PluginStore] in constructor.
    - WorkflowInputParserNode receives plugin_store for dynamic mode validation.
    - PluginDispatcherNode is instantiated and registered as a graph node.
    - RouterNode conditional edges gain a "plugin_path" → "plugin_dispatcher" entry.
    - plugin_dispatcher connects to "report" (same as white_box and black_box).

Chat path is completely unchanged:
    local_retrieval → chat_generation → END

Workflow path:
    parse_input → route → [white_box | black_box | parallel | plugin_dispatcher]
                → report → evaluation → END
"""

from typing import Optional

from langgraph.graph import StateGraph, END

from backend.graph.state import GraphState
from backend.db.plugin_store import PluginStore

from backend.nodes.chat.local_retriever_node import LocalRetrieverNode
from backend.nodes.chat.chat_llm_node import ChatLLMNode

from backend.nodes.workflow.workflow_input_parser import WorkflowInputParserNode
from backend.nodes.workflow.router_node import RouterNode
from backend.nodes.workflow.white_box_node import WhiteBoxNode
from backend.nodes.workflow.black_box_node import BlackBoxNode
from backend.nodes.workflow.parallel_node import ParallelExecutionNode
from backend.nodes.workflow.plugin_dispatcher_node import PluginDispatcherNode
from backend.nodes.workflow.report_generation_node import ReportGenerationNode
from backend.nodes.workflow.evaluation_node import EvaluationNode


class UnifiedGraph:
    """
    A single graph that handles both Chat and Workflow modes.

    Chat path (web search removed for offline deployment):
        local_retrieval → chat_generation → END

    Workflow path:
        parse_input → route → [white_box | black_box | parallel | plugin_dispatcher]
                    → report → evaluation → END

    plugin_store is optional. When supplied, WorkflowInputParserNode validates
    execution_mode against the live plugin registry, and PluginDispatcherNode
    can look up plugin definitions to call MCP. When None, only the static
    modes (white / black / both) are accepted.
    """

    def __init__(
        self,
        retriever_node: LocalRetrieverNode,
        chat_llm_node: ChatLLMNode,
        plugin_store: Optional[PluginStore] = None,
    ):
        self.retriever_node = retriever_node
        self.chat_llm_node  = chat_llm_node

        # Workflow nodes
        # WorkflowInputParserNode and PluginDispatcherNode receive plugin_store
        # so they can validate and dispatch dynamically registered plugins.
        self.wf_parser  = WorkflowInputParserNode(plugin_store=plugin_store)
        self.wf_router  = RouterNode()
        self.white_box  = WhiteBoxNode()
        self.black_box  = BlackBoxNode()
        self.parallel   = ParallelExecutionNode()
        self.plugin_disp = PluginDispatcherNode(plugin_store=plugin_store)
        self.report     = ReportGenerationNode()
        self.eval       = EvaluationNode()

        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(GraphState)

        # ── Chat nodes ───────────────────────────────────────────────
        graph.add_node("local_retrieval", self.retriever_node)
        graph.add_node("chat_generation", self.chat_llm_node)

        # ── Workflow nodes ───────────────────────────────────────────
        graph.add_node("parse_input",        self.wf_parser)
        graph.add_node("route",              self.wf_router)
        graph.add_node("parallel",           self.parallel)
        graph.add_node("white_box",          self.white_box)
        graph.add_node("black_box",          self.black_box)
        graph.add_node("plugin_dispatcher",  self.plugin_disp)   # NEW
        graph.add_node("report",             self.report)
        graph.add_node("evaluation",         self.eval)

        # ── Entry point ──────────────────────────────────────────────
        graph.set_conditional_entry_point(
            lambda state: state.mode,
            {
                "chat":     "local_retrieval",
                "workflow": "parse_input",
            },
        )

        # ── Chat path ────────────────────────────────────────────────
        graph.add_edge("local_retrieval", "chat_generation")
        graph.add_edge("chat_generation", END)

        # ── Workflow: parse → route or END on error ──────────────────
        graph.add_conditional_edges(
            "parse_input",
            lambda state: "error" if state.error else "ok",
            {"error": END, "ok": "route"},
        )

        # ── Workflow: route → execution node ─────────────────────────
        # "plugin_path" is the normalised route for any registered plugin.
        # RouterNode always emits one of these four values.
        graph.add_conditional_edges(
            "route",
            lambda state: state.route,
            {
                "white_path":  "white_box",
                "black_path":  "black_box",
                "both_path":   "parallel",
                "plugin_path": "plugin_dispatcher",   # NEW
            },
        )

        # ── Parallel fan-out ─────────────────────────────────────────
        graph.add_edge("parallel", "white_box")
        graph.add_edge("parallel", "black_box")

        # ── Merge all execution paths into report ────────────────────
        graph.add_edge("white_box",         "report")
        graph.add_edge("black_box",         "report")
        graph.add_edge("plugin_dispatcher", "report")   # NEW

        # ── Finalisation ─────────────────────────────────────────────
        graph.add_edge("report",     "evaluation")
        graph.add_edge("evaluation", END)

        return graph.compile()

    async def run(self, state: GraphState) -> GraphState:
        result = await self.graph.ainvoke(state)
        return GraphState(**result)