"""
backend/nodes/chat/chat_llm_node.py

Monitoring enhancement:
    - Added llm_inference_duration_seconds Prometheus histogram to track
      LLM call latency per provider. Exposed automatically via the
      /metrics endpoint already registered by prometheus-fastapi-instrumentator.
"""

from typing import Dict, List
import re
import time
from backend.graph.state import GraphState
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage

from prometheus_client import Histogram

# ------------------------------------------------------------------
# Prometheus metrics — declared at module level (singleton per process)
# ------------------------------------------------------------------

LLM_INFERENCE_DURATION = Histogram(
    "llm_inference_duration_seconds",
    "Time spent waiting for the LLM to generate a chat response",
    labelnames=["provider"],
    buckets=(0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0),
)


class ChatLLMNode:
    """
    LangGraph node responsible for generating chat responses
    from locally retrieved document context.

    Web search and CRAG context paths removed — this node always
    answers from uploaded documents and conversation history only.
    """

    SYSTEM_PROMPT = """You are a helpful AI assistant operating in a document-grounded chat system.

You have access to TWO data sources:
1. Conversation History — prior user and assistant messages.
2. Document Context — content retrieved from the user's uploaded documents.

### INSTRUCTIONS
- Greetings, preferences, or acknowledgements: respond naturally. Do NOT use Document Context.
- Document questions: answer strictly using the provided Document Context.
  Do not use external knowledge or make up facts.
- Conversation references (e.g. "what did I say earlier?"): use Conversation History.
- If the answer is not in the Document Context, clearly state you do not know.
  Do not attempt to search the web or reference external sources.

Do NOT proactively introduce document information unless explicitly asked."""

    def __init__(self, llm):
        self.llm = llm
        self.MAX_INPUT_CHARS = 24000

    # ------------------------------------------------------------------
    # Context builder
    # ------------------------------------------------------------------

    def _build_doc_context(self, retrieved_docs: List) -> str:
        return "\n\n".join(
            doc.page_content for doc in retrieved_docs
        )

    # ------------------------------------------------------------------
    # History filter
    # ------------------------------------------------------------------

    def _filter_history(
        self,
        history: List[Dict],
        available_chars: int,
    ) -> List[BaseMessage]:
        selected = []
        current_chars = 0

        for msg in reversed(history):
            content = msg.get("content", "")
            role    = msg.get("role")
            msg_len = len(content)

            if current_chars + msg_len > available_chars:
                break

            if role == "user":
                selected.append(HumanMessage(content=content))
            elif role == "assistant":
                selected.append(AIMessage(content=content))

            current_chars += msg_len

        return list(reversed(selected))

    # ------------------------------------------------------------------
    # Node entry point
    # ------------------------------------------------------------------

    def __call__(self, state: GraphState) -> Dict:

        # Resolve LLM: use per-request provider if specified, else default
        llm = self.llm
        provider_label = "default"

        if state.llm_provider:
            provider_label = state.llm_provider
            try:
                from backend.llm.hf_client import get_llm
                llm = get_llm(provider=state.llm_provider)
            except Exception as e:
                print(
                    f"[ChatLLMNode] Could not load provider "
                    f"'{state.llm_provider}': {e}. Using default."
                )
                provider_label = "default"

        # Build document context (empty string if no docs retrieved)
        doc_context = ""
        if state.retrieved_docs:
            doc_context = self._build_doc_context(state.retrieved_docs)

        user_message_text = (
            f"Context:\n{doc_context}\n\n"
            f"User Message:\n{state.user_message}"
        )

        # ----------------------------------------------------------
        # Trim trailing user message from history.
        #
        # The frontend appends the current user message to chat_history
        # BEFORE sending the request. Including it in both history and
        # the final HumanMessage causes duplicate-user-turn errors on
        # strict providers. Drop trailing user entries from history.
        # ----------------------------------------------------------
        trimmed_history = list(state.chat_history or [])
        while trimmed_history and trimmed_history[-1].get("role") == "user":
            trimmed_history.pop()

        # History budget
        fixed_cost      = len(self.SYSTEM_PROMPT) + len(user_message_text)
        remaining_chars = self.MAX_INPUT_CHARS - fixed_cost

        messages = [SystemMessage(content=self.SYSTEM_PROMPT)]

        if trimmed_history and remaining_chars > 500:
            history_messages = self._filter_history(
                trimmed_history, remaining_chars
            )
            messages.extend(history_messages)

        messages.append(HumanMessage(content=user_message_text))

        # ----------------------------------------------------------
        # LLM invocation — timed for Prometheus
        # ----------------------------------------------------------
        start = time.perf_counter()
        response = llm.invoke(messages)
        elapsed = time.perf_counter() - start

        LLM_INFERENCE_DURATION.labels(provider=provider_label).observe(elapsed)

        # Strip <think>...</think> reasoning block exposed by reasoning models (e.g. sarvam-m)
        content = re.sub(r"<think>.*?</think>", "", response.content, flags=re.DOTALL).strip()

        return {"chat_response": content}