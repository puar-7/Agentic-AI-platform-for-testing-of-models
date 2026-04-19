"""
backend/nodes/workflow/report_generation_node.py

Generates the workflow execution report. Two independent outputs:

1. human_readable  — LLM-generated analytical text stored in state.report.
                     Rendered by the Streamlit frontend via st.markdown().

2. report_path     — Path to a structured .docx file built by ReportBuilder.
                     Stored in state.report_path. None if generation fails.

Changes from original:
    - _build_context() now appends plugin_result to the LLM context when
      present, including plugin name, status, and any metrics.
    - _build_docx_report() extracts metrics and images from plugin_result
      when black_box_result is absent, so the same ReportBuilder sections
      (metrics table, images section) are populated for plugin runs.
    - The LLM prompt is unchanged — it already asks for four analytical
      sections and does not need to know whether the source was black-box
      or a plugin.
"""

import logging
import os
import re
import uuid
from typing import Any, Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from backend.graph.state import GraphState
from backend.llm.hf_client import get_llm

logger = logging.getLogger(__name__)


class ReportGenerationNode:
    """
    Generates a structured workflow execution report using an LLM,
    then assembles a downloadable .docx via ReportBuilder.
    """

    def __init__(self):
        self.llm = get_llm()

    # ----------------------------------------------------------
    # Context builder
    # ----------------------------------------------------------

    def _build_context(self, state: GraphState) -> str:
        workflow_input = state.workflow_input

        context = f"""
WORKFLOW CONFIGURATION (RAW INPUT):
{state.user_message}

PARSED INPUTS:
{workflow_input.model_dump() if workflow_input else "Not available"}

EXECUTION MODE:
{workflow_input.execution_mode if workflow_input else "Not available"}

ROUTER DECISION:
{state.route if state.route else "Not applicable"}

WHITE-BOX RESULT:
{state.white_box_result if state.white_box_result else "Not executed"}

BLACK-BOX RESULT:
{state.black_box_result if state.black_box_result else "Not executed"}

PLUGIN RESULT:
{state.plugin_result if state.plugin_result else "Not executed"}
        """.strip()

        # ----------------------------------------------------------
        # Append black-box build details when available (unchanged)
        # ----------------------------------------------------------
        if state.black_box_result and state.black_box_result.raw_output:
            raw = state.black_box_result.raw_output

            config_lines = ["\nBLACK-BOX BUILD CONFIGURATION:"]
            for key in ("dataset_name", "model_name", "similarity", "explainer"):
                if key in raw:
                    config_lines.append(f"  {key}: {raw[key]}")
            context += "\n" + "\n".join(config_lines)

            metrics_block = raw.get("metrics", {})
            metric_values = (
                metrics_block.get("metrics", metrics_block)
                if isinstance(metrics_block, dict)
                else {}
            )
            if metric_values:
                metric_lines = ["\nRETRIEVAL METRICS:"]
                for k, v in metric_values.items():
                    metric_lines.append(
                        f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}"
                    )
                context += "\n" + "\n".join(metric_lines)
            else:
                context += "\nRETRIEVAL METRICS: Not available"

            images = raw.get("images", [])
            if images:
                image_lines = [f"\nEXPLAINABILITY IMAGES ({len(images)} generated):"]
                for img in images:
                    image_lines.append(
                        f"  image_id: {img.get('image_id', 'unknown')}"
                    )
                context += "\n" + "\n".join(image_lines)
            else:
                context += "\nEXPLAINABILITY IMAGES: None generated"

        # ----------------------------------------------------------
        # Append plugin result details when available (NEW)
        # ----------------------------------------------------------
        if state.plugin_result and state.plugin_result.raw_output:
            raw = state.plugin_result.raw_output

            plugin_name    = raw.get("plugin_name", state.plugin_name or "plugin")
            display_name   = raw.get("display_name", plugin_name)
            execution_type = raw.get("execution_type", "async")

            config_lines = [f"\nPLUGIN BUILD CONFIGURATION ({display_name}):"]
            for key in ("dataset_name", "model_name", "similarity", "explainer"):
                if key in raw:
                    config_lines.append(f"  {key}: {raw[key]}")
            config_lines.append(f"  execution_type: {execution_type}")
            context += "\n" + "\n".join(config_lines)

            # Plugin metrics — same shape as black-box: flat or nested
            metrics_block = raw.get("metrics", {})
            metric_values = (
                metrics_block.get("metrics", metrics_block)
                if isinstance(metrics_block, dict)
                else {}
            )
            if metric_values:
                metric_lines = [f"\nPLUGIN METRICS ({display_name}):"]
                for k, v in metric_values.items():
                    metric_lines.append(
                        f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}"
                    )
                context += "\n" + "\n".join(metric_lines)
            else:
                context += f"\nPLUGIN METRICS ({display_name}): Not available"

            # Plugin images
            images = raw.get("images", [])
            if images:
                image_lines = [f"\nPLUGIN IMAGES ({len(images)} generated):"]
                for img in images:
                    image_lines.append(
                        f"  image_id: {img.get('image_id', 'unknown')}"
                    )
                context += "\n" + "\n".join(image_lines)
            else:
                context += f"\nPLUGIN IMAGES ({display_name}): None generated"

        return context

    # ----------------------------------------------------------
    # .docx report builder — safe, non-fatal wrapper
    # ----------------------------------------------------------

    def _build_docx_report(
        self,
        state: GraphState,
        analysis_text: str,
    ) -> Optional[str]:
        """
        Assemble and save the .docx report.

        Source priority for metrics and images:
            1. black_box_result.raw_output  (original behaviour)
            2. plugin_result.raw_output     (new — plugin runs)

        Returns the file path on success, None on any failure.
        Never raises.
        """
        from backend.services.report_builder import ReportBuilder

        wi = state.workflow_input

        config: Dict[str, Any] = {
            "dataset_name":       wi.dataset_name       if wi else "—",
            "model_name":         wi.model_name         if wi else "—",
            "similarity":         wi.similarity         if wi else "COSINE",
            "explainer":          wi.explainer          if wi else "LIME",
            "execution_mode":     wi.execution_mode     if wi else "—",
            "target_variable":    wi.target_variable    if wi else None,
            "spurious_attribute": wi.spurious_attribute if wi else None,
        }

        # ----------------------------------------------------------
        # Extract metric_values and images from whichever result exists
        # Priority: black_box_result > plugin_result
        # ----------------------------------------------------------
        metric_values: Dict[str, float] = {}
        images: list = []

        result_source = state.black_box_result or state.plugin_result
        if result_source and result_source.raw_output:
            raw = result_source.raw_output
            mb  = raw.get("metrics", {})
            metric_values = (
                mb.get("metrics", mb) if isinstance(mb, dict) else {}
            )
            images = raw.get("images", [])

        # ----------------------------------------------------------
        # White-box result (plain dict for logging, unchanged)
        # ----------------------------------------------------------
        white_box_dict: Optional[Dict[str, Any]] = None
        if state.white_box_result:
            white_box_dict = {
                "status":     state.white_box_result.status,
                "summary":    state.white_box_result.summary,
                "raw_output": state.white_box_result.raw_output,
            }

        # ----------------------------------------------------------
        # Plugin result — passed to ReportBuilder for a note in the
        # analysis section so the report identifies the plugin used
        # ----------------------------------------------------------
        plugin_result_dict: Optional[Dict[str, Any]] = None
        if state.plugin_result:
            raw = state.plugin_result.raw_output or {}
            plugin_result_dict = {
                "status":       state.plugin_result.status,
                "summary":      state.plugin_result.summary,
                "plugin_name":  raw.get("plugin_name", state.plugin_name or "plugin"),
                "display_name": raw.get("display_name", "Plugin"),
                "raw_output":   raw,
            }

        report_id = str(uuid.uuid4())
        builder   = ReportBuilder()

        path = builder.build(
            config            = config,
            metric_values     = metric_values,
            images            = images,
            analysis_text     = analysis_text,
            report_id         = report_id,
            white_box_result  = white_box_dict,
            plugin_result     = plugin_result_dict,   # NEW param
        )
        return path

    # ----------------------------------------------------------
    # Node entry point
    # ----------------------------------------------------------

    def __call__(self, state: GraphState) -> Dict[str, Any]:

        context = self._build_context(state)

        system_prompt = (
            "You are a technical reporting assistant for an AI explainability "
            "workflow system.\n"
            "Generate content strictly based on the provided pipeline context.\n\n"
            "Do NOT invent results.\n"
            "Do NOT assume missing data.\n"
            "If outputs are placeholders or incomplete, explicitly state this."
        )

        human_prompt = (
            "You are an XAI research analyst. Write ONLY the Analysis section "
            "of a technical evaluation report for a face recognition retrieval system.\n\n"
            "IMPORTANT CONSTRAINTS:\n"
            "- The metric values and configuration are already tabulated in "
            "  earlier sections of the report. Do NOT restate them unless "
            "  making a specific analytical point that requires it.\n"
            "- Be technical and precise. Use research-level language.\n"
            "- Do NOT start your response with any title or preamble. "
            "  Begin directly with the first section heading.\n\n"
            "Write exactly four sections with these exact headings "
            "(use the **heading** format shown):\n\n"
            "**1. Retrieval Quality Assessment**\n"
            "Interpret what the accuracy and MRR values reveal about the "
            "quality of the learned embedding space. What does the similarity "
            "gap tell us about identity separability? Is this performance "
            "level strong, moderate, or weak for this specific dataset and "
            "model architecture combination? Reference known baselines if "
            "applicable.\n\n"
            "**2. Explainability Coherence**\n"
            "For face recognition using this explainability method, which "
            "facial regions should ideally be highlighted to indicate a "
            "reliable explanation? Does the number of images generated "
            "suggest the pipeline completed successfully? What are the "
            "fundamental limitations of this explainability approach when "
            "applied to identity retrieval rather than classification?\n\n"
            "**3. Failure Mode Analysis**\n"
            "Based on these metric values alone, identify the most likely "
            "real-world failure modes for this system. Which specific metric "
            "values are most diagnostic of risk? Consider: near-duplicate "
            "identities, pose variation, partial occlusion, illumination "
            "changes, demographic attribute confounds.\n\n"
            "**4. Recommendations**\n"
            "Propose exactly 3 to 5 specific and actionable next steps to "
            "improve either retrieval performance or explainability quality. "
            "Each recommendation must be specific to the architecture, "
            "dataset, and explainability method used in this run.\n\n"
            f"Pipeline Context:\n{context}"
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]

        response = self.llm.invoke(messages)

        content = re.sub(
            r"<think>.*?</think>", "", response.content, flags=re.DOTALL
        ).strip()

        report_path: Optional[str] = None
        try:
            report_path = self._build_docx_report(state, content)
            logger.info(
                f"[ReportGenerationNode] .docx report saved: {report_path}"
            )
        except Exception as exc:
            logger.error(
                f"[ReportGenerationNode] .docx build failed (non-fatal): "
                f"{type(exc).__name__}: {exc}"
            )

        return {
            "report": {
                "human_readable": content,
            },
            "report_path": report_path,
        }