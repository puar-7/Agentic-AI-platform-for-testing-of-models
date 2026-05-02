from __future__ import annotations

from typing import Dict, List, Optional, Type

from backend.analysis.base_module import AnalysisModule
from backend.schemas.analysis import AnalysisModuleDefinition


class AnalysisModuleRegistry:
    """In-memory registry of analysis module classes."""

    _modules: Dict[str, Type[AnalysisModule]] = {}

    @classmethod
    def register(cls, module_class: Type[AnalysisModule]) -> None:
        definition = module_class().get_definition()
        cls._modules[definition.name] = module_class

    @classmethod
    def get_module(cls, name: str) -> Optional[AnalysisModule]:
        module_class = cls._modules.get(name)
        return module_class() if module_class else None

    @classmethod
    def list_modules(cls) -> List[AnalysisModuleDefinition]:
        return [cls._modules[name]().get_definition() for name in sorted(cls._modules)]
