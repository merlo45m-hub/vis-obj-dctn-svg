"""Registry for modules and their engines."""

from __future__ import annotations

from typing import Dict, List

from .algorithms.policy import order_engines
from .base import FallbackPolicy, Module


class EngineRegistry:
    """Holds modules and validates their engine contracts."""

    def __init__(self) -> None:
        self._modules: Dict[str, Module] = {}

    def register(self, module: Module) -> None:
        """Register a module after basic validation."""
        if not isinstance(module, Module):
            raise TypeError("register expects a Module")
        if module.name in self._modules:
            raise ValueError(f"Module already registered: {module.name}")
        self._modules[module.name] = module

    def get(self, name: str) -> Module | None:
        return self._modules.get(name)

    def modules(self) -> List[str]:
        return list(self._modules)

    def select_engines(
        self,
        module_name: str,
        policy: FallbackPolicy | None = None,
    ) -> List["Engine"]:
        module = self._modules.get(module_name)
        if module is None:
            raise KeyError(f"Unknown module: {module_name}")
        policy = policy or FallbackPolicy()
        return order_engines(
            module.engines,
            allow_lower_fidelity=policy.allow_lower_fidelity,
            max_attempts=policy.max_attempts,
        )
