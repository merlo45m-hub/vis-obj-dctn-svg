"""Algorithms, modules, and engines for local model/tool/reasoning execution.

Placement:
- algorithms/: pure, testable logic (planning, selection/fallback policy).
- modules/: capability contracts (detection, reasoning) with primary/fallback engines.
- registry.py/fallback.py: runtime composition and ordered fallback.
- Existing capability packages (detection/, svg_gen/, to3d/, ...) remain implementations;
  modules reference them through tools or callables.
"""

from .base import ExecutionResult, FallbackPolicy, Engine, Module
from .evaluation import EvaluationCase, EvaluationReport, default_cases, run_evaluation, write_evaluation_report
from .fallback import execute_module
from .modules.detection import DETECTION_MODULE, build_detection_tool_registry
from .modules.reasoning import REASONING_MODULE
from .registry import EngineRegistry


def default_registry() -> EngineRegistry:
    """Registry with the built-in detection and reasoning modules."""
    registry = EngineRegistry()
    registry.register(DETECTION_MODULE)
    registry.register(REASONING_MODULE)
    return registry


__all__ = [
    "ExecutionResult",
    "FallbackPolicy",
    "Engine",
    "Module",
    "EngineRegistry",
    "execute_module",
    "default_registry",
    "EvaluationCase",
    "EvaluationReport",
    "default_cases",
    "run_evaluation",
    "write_evaluation_report",
    "DETECTION_MODULE",
    "REASONING_MODULE",
    "build_detection_tool_registry",
]
