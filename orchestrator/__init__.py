"""
vis-obj-dctn-svg Orchestrator
Main entry point for the object detection, SVG generation, 2D→3D pipeline.
"""

from .tools import ToolRegistry, Tool

__all__ = ["VisualOrchestrator", "ToolRegistry", "Tool"]


def __getattr__(name: str):
    if name == "VisualOrchestrator":
        from .main import VisualOrchestrator
        return VisualOrchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")