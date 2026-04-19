"""
backend/nodes/workflow/plugin_dispatcher_node.py

Dispatches workflow execution to a dynamically registered MCP plugin.

This node is structurally identical to BlackBoxNode — both call MCP tools,
both return ExecutionResult, both connect to the report node. The key
difference is that BlackBoxNode has a hardcoded MCP URL and a known tool
contract, whereas this node looks up both from the MongoDB plugin registry
at call time.

Two execution patterns are supported:

    sync  — run_plugin returns the result immediately.
            Use for plugins that complete in seconds (e.g. GradCAM).

    async — run_plugin returns a job_id. The dispatcher polls
            get_plugin_status until completion or timeout.
            Use for long-running pipelines (same pattern as BlackBoxNode).

Both patterns produce an ExecutionResult with method="plugin" that feeds
into ReportGenerationNode without any special-casing.

MCP tool contract for plugin servers
--------------------------------------
All plugin MCP servers MUST expose:

    run_plugin(**payload) -> {"job_id": str, ...}    # async
    run_plugin(**payload) -> {"status": "completed", ...}  # sync

Async plugins MUST also expose:

    get_plugin_status(job_id: str) -> {
        "status": "processing" | "completed" | "failed" | "not_found",
        "metrics": {...},   # when completed
        "error": str,       # when failed
    }

The payload kwargs are determined by the plugin's input_requirements
declaration in the registry. Only fields with requirement=True are sent.
"""

import asyncio
import json
from typing import Dict, Optional

from mcp.client.sse import sse_client
from mcp import ClientSession

from backend.graph.state import GraphState
from backend.schemas.execution_result import ExecutionResult
from backend.db.plugin_store import PluginStore
from backend.schemas.plugin import PluginDefinition


class PluginDispatcherNode:
    """
    LangGraph async node that calls a registered plugin's MCP server.

    plugin_store is injected at construction time and queried fresh on
    every call, so config changes (mcp_url updates, enable/disable) take
    effect without a server restart.
    """

    def __init__(self, plugin_store: Optional[PluginStore]):
        self.plugin_store = plugin_store

    async def __call__(self, state: GraphState) -> Dict:

        # ----------------------------------------------------------
        # Guard: plugin_store must exist (MongoDB connected at startup)
        # ----------------------------------------------------------
        if self.plugin_store is None:
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=(
                        "Plugin registry is unavailable — MongoDB was not connected "
                        "at startup. Restart the backend with MongoDB accessible."
                    ),
                    raw_output={"error": "plugin_store is None"},
                )
            }

        # ----------------------------------------------------------
        # Guard: workflow_input must exist
        # ----------------------------------------------------------
        if not state.workflow_input:
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary="Workflow input missing for plugin execution.",
                    raw_output={"error": "state.workflow_input is None"},
                )
            }

        # ----------------------------------------------------------
        # Guard: plugin_name must be set by RouterNode
        # ----------------------------------------------------------
        plugin_name = state.plugin_name
        if not plugin_name:
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=(
                        "Plugin name not set in state. "
                        "RouterNode may not have written plugin_name."
                    ),
                    raw_output={"error": "state.plugin_name is None"},
                )
            }

        # ----------------------------------------------------------
        # Look up plugin definition
        # ----------------------------------------------------------
        plugin = self.plugin_store.get_by_name(plugin_name)

        if not plugin:
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=(
                        f"Plugin '{plugin_name}' is not registered. "
                        "Register it via POST /plugins and try again."
                    ),
                    raw_output={"error": f"No plugin named '{plugin_name}' in registry"},
                )
            }

        if not plugin.enabled:
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=(
                        f"Plugin '{plugin_name}' is disabled. "
                        "Enable it via PUT /plugins/{plugin_name} {{\"enabled\": true}}."
                    ),
                    raw_output={"error": "Plugin is disabled"},
                )
            }

        # ----------------------------------------------------------
        # Build MCP tool payload from declared input requirements
        # ----------------------------------------------------------
        wi = state.workflow_input
        req = plugin.input_requirements
        payload: Dict = {}

        if req.dataset_name:
            payload["dataset_name"] = wi.dataset_name
        if req.model_name:
            payload["model_name"] = wi.model_name
        if req.similarity:
            payload["similarity"] = wi.similarity
        if req.explainer:
            payload["explainer"] = wi.explainer
        if req.target_variable and wi.target_variable:
            payload["target_variable"] = wi.target_variable
        if req.spurious_attribute and wi.spurious_attribute:
            payload["spurious_attribute"] = wi.spurious_attribute

        print(
            f"[PluginDispatcherNode] Dispatching '{plugin_name}' "
            f"(type={plugin.execution_type}) via {plugin.mcp_url} "
            f"payload_keys={list(payload.keys())}"
        )

        # ----------------------------------------------------------
        # Dispatch
        # ----------------------------------------------------------
        if plugin.execution_type == "sync":
            return await self._dispatch_sync(plugin, payload)
        else:
            return await self._dispatch_async(plugin, payload)

    # ------------------------------------------------------------------
    # Sync dispatch — result returned immediately by run_plugin
    # ------------------------------------------------------------------

    async def _dispatch_sync(
        self, plugin: PluginDefinition, payload: dict
    ) -> Dict:
        """
        Call run_plugin and expect a complete result in the response body.
        For plugins whose work completes in under ~30 seconds.
        """
        try:
            async with sse_client(plugin.mcp_url) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tool_result = await session.call_tool(
                        "run_plugin",
                        arguments=payload,
                    )

        except Exception as exc:
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=(
                        f"Could not connect to plugin '{plugin.name}' MCP server "
                        f"at {plugin.mcp_url}. Is the service running? Error: {exc}"
                    ),
                    raw_output={"error": str(exc), "mcp_url": plugin.mcp_url},
                )
            }

        if tool_result.isError:
            error_text = (
                tool_result.content[0].text
                if tool_result.content
                else "Unknown MCP tool error"
            )
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=f"Plugin '{plugin.name}' run_plugin returned an error: {error_text}",
                    raw_output={"error": error_text},
                )
            }

        try:
            result_data = json.loads(tool_result.content[0].text)
        except Exception as exc:
            raw_text = (
                tool_result.content[0].text if tool_result.content else ""
            )
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=f"Plugin '{plugin.name}' returned non-JSON from run_plugin.",
                    raw_output={"error": str(exc), "raw_response": raw_text[:500]},
                )
            }

        return {
            "plugin_result": ExecutionResult(
                method="plugin",
                status="success",
                summary=self._build_summary(plugin.name, plugin.display_name, result_data),
                raw_output={
                    "plugin_name":    plugin.name,
                    "display_name":   plugin.display_name,
                    "execution_type": "sync",
                    **result_data,
                },
            )
        }

    # ------------------------------------------------------------------
    # Async dispatch — fire, then poll until completed / failed / timeout
    # ------------------------------------------------------------------

    async def _dispatch_async(
        self, plugin: PluginDefinition, payload: dict
    ) -> Dict:
        """
        Call run_plugin to start the pipeline and receive a job_id.
        Then poll get_plugin_status every poll_interval_seconds until
        the job completes, fails, or the poll_timeout_seconds is exceeded.

        Each poll opens a fresh MCP session to avoid SSE connection
        timeouts during long builds. This mirrors BlackBoxNode's strategy.
        """
        # ---- Step 1: Fire ----
        try:
            async with sse_client(plugin.mcp_url) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    build_result = await session.call_tool(
                        "run_plugin",
                        arguments=payload,
                    )

        except Exception as exc:
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=(
                        f"Could not connect to plugin '{plugin.name}' MCP server "
                        f"at {plugin.mcp_url}. Is the service running? Error: {exc}"
                    ),
                    raw_output={"error": str(exc), "mcp_url": plugin.mcp_url},
                )
            }

        if build_result.isError:
            error_text = (
                build_result.content[0].text
                if build_result.content
                else "Unknown MCP tool error"
            )
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=f"Plugin '{plugin.name}' run_plugin returned an error: {error_text}",
                    raw_output={"error": error_text},
                )
            }

        try:
            run_data = json.loads(build_result.content[0].text)
        except Exception as exc:
            raw_text = (
                build_result.content[0].text if build_result.content else ""
            )
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=f"Plugin '{plugin.name}' returned non-JSON from run_plugin.",
                    raw_output={"error": str(exc), "raw_response": raw_text[:500]},
                )
            }

        job_id = run_data.get("job_id")
        if not job_id:
            return {
                "plugin_result": ExecutionResult(
                    method="plugin",
                    status="failure",
                    summary=(
                        f"Plugin '{plugin.name}' did not return a job_id. "
                        "Async plugins must return {\"job_id\": \"...\"}."
                    ),
                    raw_output={"response": run_data},
                )
            }

        print(
            f"[PluginDispatcherNode] Plugin '{plugin.name}' accepted "
            f"job_id={job_id}"
        )

        # ---- Step 2: Poll ----
        elapsed = 0
        poll_interval = plugin.poll_interval_seconds
        poll_timeout = plugin.poll_timeout_seconds
        grace_window = poll_interval * 2  # forgive "not_found" early on

        while elapsed < poll_timeout:
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

            # Fresh session per poll — avoids SSE timeout on long builds
            try:
                async with sse_client(plugin.mcp_url) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        status_result = await session.call_tool(
                            "get_plugin_status",
                            arguments={"job_id": job_id},
                        )

            except Exception as exc:
                print(
                    f"[PluginDispatcherNode] Poll connection failed — "
                    f"plugin={plugin.name} job_id={job_id} "
                    f"elapsed={elapsed}s: {exc}. Retrying..."
                )
                continue

            if status_result.isError:
                print(
                    f"[PluginDispatcherNode] get_plugin_status error — "
                    f"plugin={plugin.name} job_id={job_id} "
                    f"elapsed={elapsed}s. Retrying..."
                )
                continue

            try:
                job_data = json.loads(status_result.content[0].text)
            except Exception:
                continue

            job_status = job_data.get("status")

            print(
                f"[PluginDispatcherNode] Poll — plugin={plugin.name} "
                f"job_id={job_id} status={job_status} elapsed={elapsed}s"
            )

            # Grace period: job file/record may not be written yet
            if job_status == "not_found" and elapsed <= grace_window:
                continue

            # ---- Completed ----
            if job_status == "completed":
                return {
                    "plugin_result": ExecutionResult(
                        method="plugin",
                        status="success",
                        summary=self._build_summary(
                            plugin.name, plugin.display_name, job_data
                        ),
                        raw_output={
                            "plugin_name":    plugin.name,
                            "display_name":   plugin.display_name,
                            "execution_type": "async",
                            "job_id":         job_id,
                            **job_data,
                        },
                    )
                }

            # ---- Failed ----
            if job_status == "failed":
                error_msg = job_data.get("error", "Unknown plugin error.")
                return {
                    "plugin_result": ExecutionResult(
                        method="plugin",
                        status="failure",
                        summary=f"Plugin '{plugin.name}' pipeline failed: {error_msg}",
                        raw_output={
                            "plugin_name": plugin.name,
                            "job_id":      job_id,
                            "error":       error_msg,
                        },
                    )
                }

            # Still processing — continue loop

        # ---- Timeout ----
        return {
            "plugin_result": ExecutionResult(
                method="plugin",
                status="failure",
                summary=(
                    f"Plugin '{plugin.name}' timed out after "
                    f"{poll_timeout // 60} minutes "
                    f"(job_id={job_id}). "
                    "The pipeline may still be running on its service."
                ),
                raw_output={
                    "plugin_name":     plugin.name,
                    "job_id":          job_id,
                    "elapsed_seconds": elapsed,
                },
            )
        }

    # ------------------------------------------------------------------
    # Summary builder
    # ------------------------------------------------------------------

    @staticmethod
    def _build_summary(
        plugin_name: str,
        display_name: str,
        result_data: dict,
    ) -> str:
        """
        Build a human-readable summary string from the plugin result dict.
        Used as ExecutionResult.summary which appears in the workflow report.
        """
        lines = [f"{display_name} completed successfully."]

        if "metrics" in result_data:
            mb = result_data["metrics"]
            metric_values = (
                mb.get("metrics", mb) if isinstance(mb, dict) else {}
            )
            if metric_values:
                lines.append("Metrics:")
                for k, v in metric_values.items():
                    formatted = f"{v:.4f}" if isinstance(v, float) else str(v)
                    lines.append(f"  {k}: {formatted}")

        if "summary" in result_data and isinstance(result_data["summary"], str):
            lines.append(f"\n{result_data['summary']}")

        return "\n".join(lines)