from fastapi import APIRouter
from pydantic import BaseModel
from fastapi import Request
from backend.graph.state import GraphState
from typing import List, Dict

router = APIRouter()


class ChatRequest(BaseModel):
    query: str
    history: List[Dict[str, str]] = []


@router.post("/")
async def chat(request: ChatRequest, http_request: Request):
    unified_graph = http_request.app.state.unified_graph

    state = GraphState(
        mode="chat",
        user_message=request.query,
        chat_history=request.history,
    )

    final_state = await unified_graph.run(state)

    # Build sources list from locally retrieved documents only.
    # Each doc is already tagged with metadata["source_type"] = "document"
    # by LocalRetrieverNode, so the frontend _group_sources() function
    # can identify them correctly.
    sources = []
    for doc in (final_state.retrieved_docs or []):
        sources.append({
            "content":  doc.page_content,
            "metadata": doc.metadata,
        })

    return {
        "answer":  final_state.chat_response,
        "sources": sources,
    }