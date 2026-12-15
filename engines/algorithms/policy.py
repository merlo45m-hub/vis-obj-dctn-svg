"""Pure selection/fallback/validation policy.

No I/O, no model calls: these functions are the testable algorithms layer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..base import Engine, Module

COST_RANK = {"low": 0, "medium": 1, "high": 2}


def order_engines(
    engines: List[Engine],
    allow_lower_fidelity: bool = True,
    max_attempts: int = 3,
) -> List[Engine]:
    """Deterministically order engines by priority, cost, then name."""
    selected = [
        engine
        for engine in engines
        if allow_lower_fidelity or engine.fidelity == "primary"
    ]
    selected.sort(key=lambda engine: (engine.priority, COST_RANK.get(engine.cost, 9), engine.name))
    return selected[:max_attempts]


def fallback_reason(attempts: List[Dict[str, Any]]) -> Optional[str]:
    """Summarize why earlier engines did not produce a valid result."""
    problems = [
        attempt
        for attempt in attempts
        if attempt.get("status") in {"failed", "skipped"}
    ]
    if not problems:
        return None
    parts = []
    for attempt in problems[-3:]:
        reason = attempt.get("error") or attempt.get("skipped_reason") or "failed"
        parts.append(f"{attempt.get('engine')}: {reason}")
    return "; ".join(parts)


def validate_module_params(module: Module, params: Dict[str, Any]) -> List[str]:
    """Check module parameters against the module input schema."""
    schema = module.input_schema or {}
    properties = schema.get("properties", {})
    errors: List[str] = []
    for key in schema.get("required", []):
        if key not in params:
            errors.append(f"Missing required parameter: {key}")
    for key in params:
        if key not in properties:
            errors.append(f"Unknown parameter: {key}")

    type_map = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "object": dict,
        "array": list,
    }
    for key, value in params.items():
        expected = (properties.get(key) or {}).get("type")
        if expected not in type_map:
            continue
        if expected == "integer" and isinstance(value, bool):
            errors.append(f"Parameter {key} must be an integer")
            continue
        if expected == "number" and isinstance(value, bool):
            errors.append(f"Parameter {key} must be a number")
            continue
        if not isinstance(value, type_map[expected]):
            errors.append(f"Parameter {key} must be of type {expected}")
    return errors


def validate_module_output(module: Module, data: Any) -> Optional[str]:
    """Validate engine output against the module output contract."""
    contract = module.output_contract or {}
    kind = contract.get("kind")
    validate = contract.get("validate", "")

    if kind == "json":
        if not isinstance(data, (dict, list)):
            return "JSON output is not an object or array"
        if "detections" in validate:
            if not isinstance(data, dict) or not isinstance(data.get("detections"), list):
                return "detections is not a list"
            if "count" in validate and data.get("count") != len(data.get("detections", [])):
                return "count does not match detections"
        if "entry_id" in validate and (not isinstance(data, dict) or not data.get("entry_id")):
            return "entry_id missing"
        if "plan with steps" in validate:
            plan = data.get("plan") if isinstance(data, dict) else None
            if not isinstance(plan, dict):
                return "plan missing"
            steps = plan.get("steps")
            if not isinstance(steps, list) or not steps:
                return "plan is missing steps"
    elif kind == "svg":
        svg = data.get("svg") if isinstance(data, dict) else data
        if not isinstance(svg, str) or not svg.strip():
            return "SVG output is empty"
    elif kind == "mesh":
        path = data.get("output_path") if isinstance(data, dict) else None
        if not path:
            return "mesh output_path missing"
        path = Path(path)
        if not path.exists() or path.stat().st_size == 0:
            return "mesh artifact missing or empty"
    return None
