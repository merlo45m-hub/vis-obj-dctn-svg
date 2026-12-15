"""Reasoning module: deterministic planning engine now; model-backed engine is an extension point."""

from __future__ import annotations

from ..algorithms.planning import plan_from_detections
from ..base import Engine, Module


REASONING_MODULE = Module(
    name="reasoning",
    description="Plan a build from a request and optional detections",
    engines=[
        Engine(
            name="deterministic_plan",
            module="reasoning",
            kind="algorithm",
            priority=0,
            cost="low",
            local=True,
            fidelity="primary",
            invoke=plan_from_detections,
            capabilities=["reasoning", "planning"],
            parameters={"task": "build"},
            notes="Deterministic planner; a model-backed reasoning engine can be added as a second engine.",
        )
    ],
    input_schema={
        "type": "object",
        "properties": {
            "request": {"type": "string"},
            "detections": {"type": "array", "items": {"type": "object"}},
            "task": {"type": "string", "default": "build"},
        },
        "required": ["request"],
    },
    output_contract={"kind": "json", "validate": "plan with steps"},
    required_capabilities=["reasoning"],
    notes="Current engine is deterministic planning; no model-backed reasoning is claimed.",
)
