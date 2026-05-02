from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class AnalysisModuleDefinition(BaseModel):
    """Registry record for one analysis module."""

    name: str
    display_name: str
    description: str
    version: str
    enabled: bool = True
    input_schema: Dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class AnalysisRunRequest(BaseModel):
    """API request body used to trigger an analysis run."""

    module_name: str
    config: Dict[str, Any] = Field(default_factory=dict)


class AnalysisRunStatus(BaseModel):
    """Status payload returned while polling analysis jobs."""

    job_id: str
    status: str
    module_name: str
    progress: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class AnalysisReportMeta(BaseModel):
    """Report download metadata."""

    report_id: str
    report_available: bool
    download_url: str
