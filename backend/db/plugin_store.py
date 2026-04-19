"""
backend/db/plugin_store.py

MongoDB-backed registry for dynamic workflow plugins.

Thin data-access layer: no business logic, no HTTP calls, no MCP.
All operations are synchronous — MongoDB operations are fast enough
that async overhead is unnecessary here. The heavy async work lives
in PluginDispatcherNode which calls MCP over SSE.

Injected into:
    - PluginDispatcherNode (looks up plugin definition at dispatch time)
    - WorkflowInputParserNode (fetches enabled plugin names for validation)
    - plugin_routes (CRUD endpoints)
    - server.py app.state (shared across all of the above)
"""

from typing import List, Optional, Set
from datetime import datetime, timezone

from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from backend.schemas.plugin import (
    PluginDefinition,
    PluginCreate,
    PluginUpdate,
    PluginInputRequirements,
)

_COLLECTION = "plugins"


class PluginStore:
    """
    All plugin registry operations against MongoDB.

    Constructor receives a pymongo Database object (not a MongoClient),
    which is what mongodb.db returns after MongoDB.connect() in mongo.py.
    """

    def __init__(self, db: Database):
        self.db = db
        self.col = db[_COLLECTION]
        # Unique index on name — enforced at DB level so two concurrent
        # POSTs for the same name cannot both succeed.
        self.col.create_index("name", unique=True)

    # ------------------------------------------------------------------
    # CREATE
    # ------------------------------------------------------------------

    def create(self, data: PluginCreate) -> PluginDefinition:
        """
        Insert a new plugin into the registry.

        The name is normalised to lowercase before storage so lookups
        are case-insensitive by convention.

        Raises:
            ValueError: if a plugin with this name already exists.
        """
        now = datetime.now(timezone.utc).isoformat()

        # Resolve input_requirements — use defaults if not supplied
        ir = (
            data.input_requirements.dict()
            if data.input_requirements is not None
            else PluginInputRequirements().dict()
        )

        doc = {
            "name":                   data.name.lower().strip(),
            "display_name":           data.display_name,
            "description":            data.description,
            "mcp_url":                data.mcp_url,
            "input_requirements":     ir,
            "execution_type":         data.execution_type,
            "poll_interval_seconds":  data.poll_interval_seconds,
            "poll_timeout_seconds":   data.poll_timeout_seconds,
            "enabled":                True,
            "version":                data.version,
            "created_at":             now,
            "updated_at":             now,
        }

        try:
            self.col.insert_one(doc)
        except DuplicateKeyError:
            raise ValueError(
                f"A plugin named '{data.name}' already exists. "
                "Use PUT /plugins/{name} to update it, or choose a different name."
            )

        doc.pop("_id", None)
        return PluginDefinition(**doc)

    # ------------------------------------------------------------------
    # READ
    # ------------------------------------------------------------------

    def get_all(self, enabled_only: bool = False) -> List[PluginDefinition]:
        """
        Return all registered plugins.

        Args:
            enabled_only: if True, filter to plugins with enabled=True.
        """
        query = {"enabled": True} if enabled_only else {}
        docs = list(self.col.find(query, {"_id": 0}))
        return [PluginDefinition(**d) for d in docs]

    def get_by_name(self, name: str) -> Optional[PluginDefinition]:
        """
        Return one plugin by its slug name, or None if not found.
        Lookup is always lowercase so callers don't need to normalise.
        """
        doc = self.col.find_one({"name": name.lower()}, {"_id": 0})
        return PluginDefinition(**doc) if doc else None

    def get_enabled_names(self) -> Set[str]:
        """
        Return the set of name slugs for all enabled plugins.

        This is the fast path used by WorkflowInputParserNode on every
        request to validate execution_mode against the live plugin registry.
        The projection fetches only the name field — O(n) in plugin count
        but n is expected to be very small (< 50).
        """
        docs = self.col.find({"enabled": True}, {"name": 1, "_id": 0})
        return {d["name"] for d in docs}

    # ------------------------------------------------------------------
    # UPDATE
    # ------------------------------------------------------------------

    def update(self, name: str, data: PluginUpdate) -> Optional[PluginDefinition]:
        """
        Partial update — only supplied (non-None) fields are changed.

        Returns the updated PluginDefinition, or None if the plugin
        was not found.
        """
        fields = {k: v for k, v in data.dict(exclude_none=True).items()}
        if not fields:
            # Nothing to update — return current state
            return self.get_by_name(name)

        # Pydantic nested model needs to be converted to dict for MongoDB
        if "input_requirements" in fields:
            ir = fields["input_requirements"]
            if not isinstance(ir, dict):
                fields["input_requirements"] = ir.dict()

        fields["updated_at"] = datetime.now(timezone.utc).isoformat()

        result = self.col.find_one_and_update(
            {"name": name.lower()},
            {"$set": fields},
            return_document=True,
        )
        if result is None:
            return None

        result.pop("_id", None)
        return PluginDefinition(**result)

    # ------------------------------------------------------------------
    # DELETE
    # ------------------------------------------------------------------

    def delete(self, name: str) -> bool:
        """
        Permanently remove a plugin from the registry.

        Returns True if deleted, False if the name was not found.
        """
        result = self.col.delete_one({"name": name.lower()})
        return result.deleted_count > 0