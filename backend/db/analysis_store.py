from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from pymongo.database import Database

from backend.schemas.analysis import AnalysisModuleDefinition

_COLLECTION = "analysis_modules"


class AnalysisStore:
    """MongoDB-backed registry for analysis module definitions."""

    def __init__(self, db: Database):
        self.db = db
        self.col = db[_COLLECTION]
        self.col.create_index("name", unique=True)

    def create(self, definition: AnalysisModuleDefinition) -> AnalysisModuleDefinition:
        doc = definition.dict()
        now = datetime.now(timezone.utc).isoformat()
        doc["created_at"] = doc.get("created_at") or now
        doc["updated_at"] = now
        self.col.insert_one(doc)
        doc.pop("_id", None)
        return AnalysisModuleDefinition(**doc)

    def upsert(self, definition: AnalysisModuleDefinition) -> AnalysisModuleDefinition:
        now = datetime.now(timezone.utc).isoformat()
        existing = self.col.find_one({"name": definition.name}, {"_id": 0, "created_at": 1})
        doc = definition.dict()
        doc["created_at"] = (existing or {}).get("created_at") or doc.get("created_at") or now
        doc["updated_at"] = now
        self.col.update_one({"name": definition.name}, {"$set": doc}, upsert=True)
        return AnalysisModuleDefinition(**doc)

    def get_all(self, enabled_only: bool = False) -> List[AnalysisModuleDefinition]:
        query = {"enabled": True} if enabled_only else {}
        docs = list(self.col.find(query, {"_id": 0}))
        return [AnalysisModuleDefinition(**doc) for doc in docs]

    def get_by_name(self, name: str) -> Optional[AnalysisModuleDefinition]:
        doc = self.col.find_one({"name": name}, {"_id": 0})
        return AnalysisModuleDefinition(**doc) if doc else None

    def update(self, name: str, definition: AnalysisModuleDefinition) -> Optional[AnalysisModuleDefinition]:
        now = datetime.now(timezone.utc).isoformat()
        doc = definition.dict()
        doc["updated_at"] = now
        existing = self.col.find_one({"name": name}, {"_id": 0, "created_at": 1})
        if not existing:
            return None
        doc["created_at"] = existing.get("created_at") or doc.get("created_at") or now
        self.col.update_one({"name": name}, {"$set": doc})
        return AnalysisModuleDefinition(**doc)

    def delete(self, name: str) -> bool:
        result = self.col.delete_one({"name": name})
        return result.deleted_count > 0
