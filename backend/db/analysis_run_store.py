from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pymongo.database import Database

_COLLECTION = "analysis_runs"


class AnalysisRunStore:
    """MongoDB-backed history for analysis runs."""

    def __init__(self, db: Database):
        self.db = db
        self.col = db[_COLLECTION]
        self.col.create_index("job_id", unique=True)
        self.col.create_index("user_id")

    def save_run(
        self,
        job_id: str,
        user_id: str,
        module_name: str,
        config: Dict[str, Any],
        status: str = "PENDING",
        result: Optional[Dict[str, Any]] = None,
        report_path: Optional[str] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        doc = {
            "job_id": job_id,
            "user_id": user_id,
            "module_name": module_name,
            "config": config,
            "status": status,
            "result": result,
            "report_path": report_path,
            "error": error,
            "created_at": now,
            "updated_at": now,
        }
        self.col.update_one({"job_id": job_id}, {"$set": doc}, upsert=True)
        return doc

    def get_runs_for_user(self, user_id: str) -> List[Dict[str, Any]]:
        return list(
            self.col.find({"user_id": user_id}, {"_id": 0}).sort("created_at", -1)
        )

    def get_run(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self.col.find_one({"job_id": job_id}, {"_id": 0})

    def update_status(
        self,
        job_id: str,
        status: str,
        result: Optional[Dict[str, Any]] = None,
        report_path: Optional[str] = None,
        error: Optional[str] = None,
    ) -> bool:
        fields: Dict[str, Any] = {
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if result is not None:
            fields["result"] = result
        if report_path is not None:
            fields["report_path"] = report_path
        if error is not None:
            fields["error"] = error
        result_obj = self.col.update_one({"job_id": job_id}, {"$set": fields})
        return result_obj.matched_count > 0
