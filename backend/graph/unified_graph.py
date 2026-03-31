from langgraph.graph import StateGraph, END
from backend.graph.state import GraphState

from backend.nodes.chat.local_retriever_node import LocalRetrieverNode
from backend.nodes.chat.chat_llm_node import ChatLLMNode
from backend.nodes.workflow.workflow_input_parser import WorkflowInputParserNode
from backend.nodes.workflow.router_node import RouterNode
from backend.nodes.workflow.white_box_node import WhiteBoxNode
from backend.nodes.workflow.black_box_node import BlackBoxNode
from backend.nodes.workflow.parallel_node import ParallelExecutionNode
from backend.nodes.workflow.report_generation_node import ReportGenerationNode
from backend.nodes.workflow.evaluation_node import EvaluationNode


class UnifiedGraph:
    """
    A single graph that handles both Chat and Workflow modes.

    Chat path (web search removed for offline deployment):
        local_retrieval → chat_generation → END

    Workflow path: unchanged.
        parse_input → route → [white_box | black_box | parallel]
                    → report → evaluation → END
    """

    def __init__(
        self,
        retriever_node: LocalRetrieverNode,
        chat_llm_node: ChatLLMNode,
    ):
        self.retriever_node = retriever_node
        self.chat_llm_node  = chat_llm_node

        # Workflow nodes
        self.wf_parser = WorkflowInputParserNode()
        self.wf_router = RouterNode()
        self.white_box = WhiteBoxNode()
        self.black_box = BlackBoxNode()
        self.parallel  = ParallelExecutionNode()
        self.report    = ReportGenerationNode()
        self.eval      = EvaluationNode()

        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(GraphState)

        # ── Chat nodes ───────────────────────────────────────────────
        graph.add_node("local_retrieval", self.retriever_node)
        graph.add_node("chat_generation", self.chat_llm_node)

        # ── Workflow nodes ───────────────────────────────────────────
        graph.add_node("parse_input", self.wf_parser)
        graph.add_node("route",       self.wf_router)
        graph.add_node("parallel",    self.parallel)
        graph.add_node("white_box",   self.white_box)
        graph.add_node("black_box",   self.black_box)
        graph.add_node("report",      self.report)
        graph.add_node("evaluation",  self.eval)

        # ── Entry point ──────────────────────────────────────────────
        graph.set_conditional_entry_point(
            lambda state: state.mode,
            {
                "chat":     "local_retrieval",
                "workflow": "parse_input",
            },
        )

        # ── Chat path — direct, no web search ────────────────────────
        graph.add_edge("local_retrieval", "chat_generation")
        graph.add_edge("chat_generation", END)

        # ── Workflow path — unchanged ─────────────────────────────────
        graph.add_conditional_edges(
            "parse_input",
            lambda state: "error" if state.error else "ok",
            {"error": END, "ok": "route"},
        )

        graph.add_conditional_edges(
            "route",
            lambda state: state.route,
            {
                "white_path": "white_box",
                "black_path": "black_box",
                "both_path":  "parallel",
            },
        )

        graph.add_edge("parallel",   "white_box")
        graph.add_edge("parallel",   "black_box")
        graph.add_edge("white_box",  "report")
        graph.add_edge("black_box",  "report")
        graph.add_edge("report",     "evaluation")
        graph.add_edge("evaluation", END)

        return graph.compile()

    async def run(self, state: GraphState) -> GraphState:
        result = await self.graph.ainvoke(state)
        return GraphState(**result)