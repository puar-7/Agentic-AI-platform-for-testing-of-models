from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional, Tuple

from backend.schemas.analysis import AnalysisModuleDefinition


ProgressCallback = Callable[[str, Optional[Dict[str, Any]]], None]


class AnalysisModule(ABC):
    """Base contract for all analysis modules."""

    @abstractmethod
    def get_definition(self) -> AnalysisModuleDefinition:
        """Return the module metadata that is exposed via the registry."""

    @abstractmethod
    def validate_config(self, config: Dict[str, Any]) -> Tuple[bool, str]:
        """Validate a user-provided config dict."""

    @abstractmethod
    def run(
        self,
        workspace_dir: str,
        config: Dict[str, Any],
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Dict[str, Any]:
        """
        Execute the analysis.

        progress_callback is an optional callable(step, meta) supplied by the
        Celery task so modules can emit PROGRESS updates during long runs.
        """

    @abstractmethod
    def get_report_data(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Transform raw results into the report builder input format."""
