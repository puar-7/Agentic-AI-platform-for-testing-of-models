"""
backend/nodes/workflow/workflow_input_parser.py

Entry node of the workflow graph.

Reads user_message from GraphState, extracts structured workflow config,
validates it against both the static built-in modes and the live MongoDB
plugin registry, then writes a WorkflowInput to state.

Change from original:
    - Accepts an optional PluginStore at construction time.
    - ALLOWED_EXECUTION_MODES is now built dynamically: static set
      {"white", "black", "both"} unioned with all enabled plugin names
      fetched from the registry on every call.
    - When plugin_store is None (MongoDB unavailable), falls back to
      static-only validation with a clear error for unknown plugin names.
    - Sets state.plugin_name when execution_mode is a plugin slug, so
      RouterNode and PluginDispatcherNode know which plugin to call.
    - All required/optional pattern extraction, required field validation,
      and dataset/model/similarity/explainer validation are unchanged.
"""

import re
from typing import Dict, Optional

from backend.graph.state import GraphState
from backend.schemas.workflow_input import WorkflowInput
from backend.db.plugin_store import PluginStore


class WorkflowInputParserNode:
    """
    Parses and validates structured workflow configuration from chat input
    using strict rule-based extraction.

    plugin_store is optional. When supplied:
        - Enabled plugin names are fetched and added to allowed modes.
        - A user can write  execution mode - gradcam_analysis  and it routes
          to the plugin dispatcher transparently.

    When plugin_store is None (MongoDB not connected at startup):
        - Only the static modes (white / black / both) are accepted.
        - A plugin name produces a clear error message instead of silently
          falling through.
    """

    REQUIRED_PATTERNS = {
        "dataset_name":   r"dataset name\s*-\s*(.+)",
        "model_name":     r"model name\s*-\s*(.+)",
        "execution_mode": r"execution mode\s*-\s*(.+)",
    }

    OPTIONAL_PATTERNS = {
        "target_variable":    r"target variable\s*-\s*(.+)",
        "spurious_attribute": r"spurious attribute\s*-\s*(.+)",
        "similarity":         r"similarity\s*-\s*(.+)",
        "explainer":          r"explainer\s*-\s*(.+)",
    }

    # Static built-in modes — always valid regardless of plugin registry
    STATIC_EXECUTION_MODES = {"white", "black", "both"}

    ALLOWED_DATASETS     = {"CELEBA", "VGGFACE2", "DIGIFACE", "LFW"}
    ALLOWED_MODELS       = {"RESNET", "FACENET", "VGGFACE"}
    ALLOWED_SIMILARITIES = {"COSINE", "EUCLIDEAN"}
    ALLOWED_EXPLAINERS   = {"LIME", "SHAP", "RISE"}

    def __init__(self, plugin_store: Optional[PluginStore] = None):
        self.plugin_store = plugin_store

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_dynamic_plugin_names(self) -> set:
        """
        Fetch enabled plugin name slugs from the registry.
        Returns an empty set if plugin_store is unavailable or the
        DB call fails — static modes still work in that case.
        """
        if self.plugin_store is None:
            return set()
        try:
            return self.plugin_store.get_enabled_names()
        except Exception as exc:
            print(
                f"[WorkflowInputParserNode] Could not fetch plugin names "
                f"from registry: {exc}. Falling back to static modes only."
            )
            return set()

    def _build_allowed_modes_message(self, dynamic_names: set) -> str:
        """
        Build a human-readable string of all valid execution_mode values
        to include in error messages.
        """
        static = sorted(self.STATIC_EXECUTION_MODES)
        dynamic = sorted(dynamic_names)
        if dynamic:
            return (
                f"Built-in modes: {static}. "
                f"Registered plugins: {dynamic}."
            )
        return f"Allowed: {static}."

    # ------------------------------------------------------------------
    # Node entry point
    # ------------------------------------------------------------------

    def __call__(self, state: GraphState) -> Dict:

        if not state.user_message:
            msg = "No workflow configuration found in the message."
            return {
                "error": msg,
                "chat_response": f"Workflow configuration error: {msg}",
            }

        extracted = {}

        # ---- Required fields ----
        for field, pattern in self.REQUIRED_PATTERNS.items():
            match = re.search(pattern, state.user_message, re.IGNORECASE)
            if not match:
                msg = f"Missing or invalid field: {field.replace('_', ' ')}"
                return {
                    "error": msg,
                    "chat_response": f"Workflow configuration error: {msg}",
                }
            extracted[field] = match.group(1).strip()

        # ---- Optional fields ----
        for field, pattern in self.OPTIONAL_PATTERNS.items():
            match = re.search(pattern, state.user_message, re.IGNORECASE)
            if match:
                extracted[field] = match.group(1).strip()

        # ---- Validate dataset_name ----
        dataset_name = extracted["dataset_name"].upper()
        if dataset_name not in self.ALLOWED_DATASETS:
            msg = (
                f"Invalid dataset name: '{dataset_name}'. "
                f"Allowed: {sorted(self.ALLOWED_DATASETS)}"
            )
            return {
                "error": msg,
                "chat_response": f"Workflow configuration error: {msg}",
            }

        # ---- Validate model_name ----
        model_name = extracted["model_name"].upper()
        if model_name not in self.ALLOWED_MODELS:
            msg = (
                f"Invalid model name: '{model_name}'. "
                f"Allowed: {sorted(self.ALLOWED_MODELS)}"
            )
            return {
                "error": msg,
                "chat_response": f"Workflow configuration error: {msg}",
            }

        # ---- Validate execution_mode (static + dynamic) ----
        execution_mode = extracted["execution_mode"].lower().strip()
        dynamic_names  = self._get_dynamic_plugin_names()
        all_modes      = self.STATIC_EXECUTION_MODES | dynamic_names

        if execution_mode not in all_modes:
            msg = (
                f"Invalid execution mode: '{execution_mode}'. "
                + self._build_allowed_modes_message(dynamic_names)
            )
            return {
                "error": msg,
                "chat_response": f"Workflow configuration error: {msg}",
            }

        # Determine whether this is a plugin mode
        is_plugin = execution_mode not in self.STATIC_EXECUTION_MODES
        plugin_name = execution_mode if is_plugin else None

        # ---- Validate optional similarity ----
        similarity = extracted.get("similarity", "COSINE").upper()
        if similarity not in self.ALLOWED_SIMILARITIES:
            msg = (
                f"Invalid similarity: '{similarity}'. "
                f"Allowed: {sorted(self.ALLOWED_SIMILARITIES)}"
            )
            return {
                "error": msg,
                "chat_response": f"Workflow configuration error: {msg}",
            }

        # ---- Validate optional explainer ----
        explainer = extracted.get("explainer", "LIME").upper()
        if explainer not in self.ALLOWED_EXPLAINERS:
            msg = (
                f"Invalid explainer: '{explainer}'. "
                f"Allowed: {sorted(self.ALLOWED_EXPLAINERS)}"
            )
            return {
                "error": msg,
                "chat_response": f"Workflow configuration error: {msg}",
            }

        workflow_input = WorkflowInput(
            dataset_name=dataset_name,
            model_name=model_name,
            target_variable=extracted.get("target_variable"),
            spurious_attribute=extracted.get("spurious_attribute"),
            execution_mode=execution_mode,
            similarity=similarity,
            explainer=explainer,
        )

        # plugin_name is written to GraphState so RouterNode and
        # PluginDispatcherNode can read it without re-parsing the mode.
        result = {"workflow_input": workflow_input}
        if plugin_name is not None:
            result["plugin_name"] = plugin_name

        return result