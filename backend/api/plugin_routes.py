"""
backend/api/plugin_routes.py

CRUD endpoints for the dynamic workflow plugin registry.

All writes go through PluginStore which is wired into app.state
at server startup. The validate endpoint makes a real MCP SSE
connection to the plugin's declared URL, so it requires the plugin's
service to actually be running.

Endpoints:
    GET    /plugins                  — list all registered plugins
    POST   /plugins                  — register a new plugin
    GET    /plugins/{name}           — get one plugin by name
    PUT    /plugins/{name}           — partial update
    DELETE /plugins/{name}           — deregister permanently
    POST   /plugins/{name}/validate  — probe MCP server, discover tools
"""

import re

from fastapi import APIRouter, HTTPException, Request
from typing import List

from backend.schemas.plugin import (
    PluginCreate,
    PluginDefinition,
    PluginUpdate,
    PluginValidateResponse,
)

router = APIRouter()

# Built-in execution modes that can never be used as plugin names.
# Enforced here at registration time — not at dispatch time — so the
# error is immediate and descriptive rather than silent.
_RESERVED_MODES = {"white", "black", "both"}

# Plugin name format: lowercase, alphanumeric + underscores, no spaces.
_NAME_PATTERN = re.compile(r"^[a-z0-9_]+$")


def _get_store(request: Request):
    """
    Extract PluginStore from app.state, raising a 503 if unavailable.
    A 503 (not 500) signals a recoverable infrastructure issue — the
    caller can retry once MongoDB reconnects.
    """
    store = getattr(request.app.state, "plugin_store", None)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Plugin store is not available. "
                "MongoDB may not be connected — check server logs."
            ),
        )
    return store


# ------------------------------------------------------------------
# LIST
# ------------------------------------------------------------------

@router.get("/plugins", response_model=List[PluginDefinition])
def list_plugins(request: Request, enabled_only: bool = False):
    """
    Return all registered plugins.

    Query parameter:
        enabled_only=true  — filter to plugins with enabled=True only.
    """
    store = _get_store(request)
    return store.get_all(enabled_only=enabled_only)


# ------------------------------------------------------------------
# CREATE
# ------------------------------------------------------------------

@router.post("/plugins", response_model=PluginDefinition, status_code=201)
def create_plugin(data: PluginCreate, request: Request):
    """
    Register a new plugin.

    The `name` field becomes the value users write for execution_mode
    in workflow configuration. It must be:
        - Lowercase alphanumeric + underscores
        - Not one of the reserved modes: white, black, both
        - Unique within the registry
    """
    store = _get_store(request)

    # Normalise before validation
    data.name = data.name.lower().strip()

    if not _NAME_PATTERN.match(data.name):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid plugin name '{data.name}'. "
                "Name must be lowercase alphanumeric with underscores only. "
                "e.g. 'gradcam_analysis', 'shap_v2', 'occlusion_sensitivity'"
            ),
        )

    if data.name in _RESERVED_MODES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"'{data.name}' is a reserved execution mode (white / black / both) "
                "and cannot be used as a plugin name."
            ),
        )

    try:
        return store.create(data)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


# ------------------------------------------------------------------
# GET ONE
# ------------------------------------------------------------------

@router.get("/plugins/{name}", response_model=PluginDefinition)
def get_plugin(name: str, request: Request):
    """Return one plugin by its slug name."""
    store = _get_store(request)
    plugin = store.get_by_name(name)
    if not plugin:
        raise HTTPException(
            status_code=404,
            detail=f"Plugin '{name}' not found in the registry.",
        )
    return plugin


# ------------------------------------------------------------------
# UPDATE
# ------------------------------------------------------------------

@router.put("/plugins/{name}", response_model=PluginDefinition)
def update_plugin(name: str, data: PluginUpdate, request: Request):
    """
    Partial update — only supplied (non-null) fields are changed.

    You can toggle a plugin on/off with:
        {"enabled": false}

    Or update just the MCP URL after a service migration:
        {"mcp_url": "http://new-host:8003/mcp/sse"}
    """
    store = _get_store(request)
    updated = store.update(name, data)
    if not updated:
        raise HTTPException(
            status_code=404,
            detail=f"Plugin '{name}' not found in the registry.",
        )
    return updated


# ------------------------------------------------------------------
# DELETE
# ------------------------------------------------------------------

@router.delete("/plugins/{name}", status_code=204)
def delete_plugin(name: str, request: Request):
    """
    Permanently remove a plugin from the registry.

    This does NOT stop any running jobs for that plugin — it only
    removes the plugin definition so future workflow runs will reject
    execution_mode values matching this name.
    """
    store = _get_store(request)
    deleted = store.delete(name)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Plugin '{name}' not found in the registry.",
        )


# ------------------------------------------------------------------
# VALIDATE (probe MCP connectivity)
# ------------------------------------------------------------------

@router.post("/plugins/{name}/validate", response_model=PluginValidateResponse)
async def validate_plugin(name: str, request: Request):
    """
    Attempt to connect to the plugin's MCP server and list its tools.

    This is a non-destructive probe — it calls list_tools() only.
    No data is sent, no pipeline is started.

    Use this after registering a plugin to verify:
        1. The MCP server is reachable at the declared mcp_url.
        2. The required tools (run_plugin, get_plugin_status for async
           plugins) are present.

    Returns PluginValidateResponse with reachable=True/False,
    a message, and the list of tools the server exposed.
    """
    store = _get_store(request)
    plugin = store.get_by_name(name)
    if not plugin:
        raise HTTPException(
            status_code=404,
            detail=f"Plugin '{name}' not found in the registry.",
        )

    # Required tool names depend on execution type
    required_tools = {"run_plugin"}
    if plugin.execution_type == "async":
        required_tools.add("get_plugin_status")

    try:
        from mcp.client.sse import sse_client
        from mcp import ClientSession

        async with sse_client(plugin.mcp_url) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_result = await session.list_tools()
                tool_names = [t.name for t in (tools_result.tools or [])]

        missing = sorted(required_tools - set(tool_names))

        if missing:
            return PluginValidateResponse(
                reachable=True,
                message=(
                    f"MCP server is reachable but is missing required tools: "
                    f"{missing}. "
                    "The plugin will fail at runtime unless these tools are added."
                ),
                tools_discovered=tool_names,
                missing_required_tools=missing,
            )

        return PluginValidateResponse(
            reachable=True,
            message=(
                f"Plugin is reachable and exposes all required tools "
                f"({sorted(required_tools)})."
            ),
            tools_discovered=tool_names,
            missing_required_tools=[],
        )

    except Exception as exc:
        return PluginValidateResponse(
            reachable=False,
            message=(
                f"Could not connect to MCP server at {plugin.mcp_url}. "
                f"Error: {type(exc).__name__}: {exc}"
            ),
            tools_discovered=[],
            missing_required_tools=sorted(required_tools),
        )