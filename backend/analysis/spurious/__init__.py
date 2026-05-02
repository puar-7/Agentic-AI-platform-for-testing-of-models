"""
backend/analysis/spurious/__init__.py

Spurious Correlation Analysis Module package.
"""
from backend.analysis.registry import AnalysisModuleRegistry
from backend.analysis.spurious.module import SpuriousCorrelationModule

# Register the module when the package is imported
AnalysisModuleRegistry.register(SpuriousCorrelationModule)
