"""Contracts for algorithms, modules, and engines.

Placement:
- engines/algorithms: pure, deterministic logic (planning, selection/fallback policy).
- engines/modules: capability contracts (detection, reasoning) that wrap tool/model engines.
- engines/registry.py + engines/fallback.py: runtime composition, selection, and fallback.

The existing capability packages (detection/, svg_gen/, to3d/, ...) stay as
implementations. The engine layer references them through tools or callables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

FIDELITY_PRIMARY = "primary"
FIDELITY_FALLBACK = "fallback"
ENGINE_KINDS = {"model", "tool", "reasoning", "algorithm", "fallback"}
COSTS = {"low", "medium", "high"}


@dataclass
class Engine:
    """One executable way to satisfy a module.

    Exactly one of `tool` (name in the tool registry) or `invoke` (a callable)
    must be set. `fidelity` marks primary vs fallback; `local` gates cloud-free
    execution; `cost` is used for deterministic selection.
    """

    name: str
    module: str
    kind: str
    priority: int = 0
    cost: str = "low"
    local: bool = True
    fidelity: str = FIDELITY_PRIMARY
    tool: Optional[str] = None
    invoke: Optional[Callable[..., Any]] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    capabilities: List[str] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ENGINE_KINDS:
            raise ValueError(f"Engine {self.name}: unknown kind {self.kind!r}")
        if self.fidelity not in {FIDELITY_PRIMARY, FIDELITY_FALLBACK}:
            raise ValueError(f"Engine {self.name}: unknown fidelity {self.fidelity!r}")
        if self.cost not in COSTS:
            raise ValueError(f"Engine {self.name}: unknown cost {self.cost!r}")
        if (self.tool is None) == (self.invoke is None):
            raise ValueError(f"Engine {self.name} needs exactly one of tool or invoke")


@dataclass
class Module:
    """A capability with a primary engine, optional fallback engines, and contracts."""

    name: str
    description: str
    engines: List[Engine]
    input_schema: Dict[str, Any]
    output_contract: Dict[str, Any]
    required_capabilities: List[str] = field(default_factory=list)
    fake_allowed: bool = False
    adapter: str = "production"
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.engines:
            raise ValueError(f"Module {self.name} needs at least one engine")
        names = [engine.name for engine in self.engines]
        if len(names) != len(set(names)):
            raise ValueError(f"Module {self.name} has duplicate engine names")
        if not any(engine.fidelity == FIDELITY_PRIMARY for engine in self.engines):
            raise ValueError(f"Module {self.name} needs a primary engine")
        for engine in self.engines:
            if engine.module != self.name:
                raise ValueError(
                    f"Engine {engine.name} belongs to {engine.module!r}, not {self.name!r}"
                )


@dataclass
class FallbackPolicy:
    """Fallback policy for one module execution.

    no_cloud: skip non-local engines.
    allow_lower_fidelity: permit fallback engines (otherwise primary only).
    max_attempts: cap ordered attempts.
    preserve_artifacts: keep partial artifacts/execution records on failure.
    """

    max_attempts: int = 3
    allow_lower_fidelity: bool = True
    no_cloud: bool = True
    preserve_artifacts: bool = True

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("FallbackPolicy.max_attempts must be >= 1")


@dataclass
class ExecutionResult:
    """Outcome of one module execution, including every attempt."""

    success: bool
    module: str
    engine: Optional[str] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    data: Any = None
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "module": self.module,
            "engine": self.engine,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "attempts": self.attempts,
            "data": self.data,
            "error": self.error,
            "warnings": self.warnings,
            "elapsed_s": round(self.elapsed_s, 3),
        }
