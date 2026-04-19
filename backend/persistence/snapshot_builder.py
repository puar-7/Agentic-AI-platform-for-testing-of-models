# backend/persistence/snapshot_builder.py

from typing import Dict, Any, Optional


def build_execution_snapshot(
    *,
    raw_input_text: str,
    parsed_input: Optional[Dict[str, Any]],
    final_state: Dict[str, Any],
    execution_timestamp: str,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build an immutable execution snapshot from the final workflow state.
    Pure function: no side effects, no I/O.

    Args:
        user_id: Optional user ID for multi-user attribution.
                 When provided, enables user-scoped history queries.
    """

    metadata = {
        "execution_timestamp": execution_timestamp,
    }
    if user_id:
        metadata["user_id"] = user_id

    snapshot = {
        "user_id": user_id,
        "metadata": metadata,
        "input": {
            "raw_text": raw_input_text,
            "parsed": parsed_input
        },
        "nodes": {
            "router": final_state.get("route"),
            "white_box": final_state.get("white_box_result"),
            "black_box": final_state.get("black_box_result"),
            "report": final_state.get("report"),
            "evaluation": final_state.get("evaluation"),
        },
        "status": {
            "state": "failed" if final_state.get("error") else "success",
            "error": final_state.get("error")
        }
    }

    return snapshot
