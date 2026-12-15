"""Ordered module execution with fallback and explicit attempt records."""

from __future__ import annotations

import inspect
import time
from typing import Any, Dict, List, Optional

from .algorithms.policy import fallback_reason, order_engines, validate_module_output, validate_module_params
from .base import ExecutionResult, FallbackPolicy, Module
from .registry import EngineRegistry


def _normalize_result(result: Any) -> tuple[bool, Any, Optional[str]]:
    if isinstance(result, dict):
        if "success" in result:
            return bool(result["success"]), result.get("data", result), result.get("error")
        return True, result, None
    success = bool(getattr(result, "success", True))
    return success, getattr(result, "data", None), getattr(result, "error")


async def execute_module(
    module_name: str,
    params: Dict[str, Any],
    registry: EngineRegistry,
    tool_registry,
    policy: Optional[FallbackPolicy] = None,
) -> ExecutionResult:
    """Run a module through its ordered engines, stopping at the first valid output.

    The result records every attempt, including skips and failures, so a fallback
    is never silent. If all engines fail, the error includes the reasons and the
    execution is explicitly unsuccessful.
    """
    policy = policy or FallbackPolicy()
    module = registry.get(module_name)
    if module is None:
        return ExecutionResult(
            success=False,
            module=module_name,
            error=f"Unknown module: {module_name}",
        )

    param_errors = validate_module_params(module, params)
    if param_errors:
        return ExecutionResult(
            success=False,
            module=module.name,
            error="Invalid parameters: " + "; ".join(param_errors),
        )

    engines = order_engines(
        module.engines,
        allow_lower_fidelity=policy.allow_lower_fidelity,
        max_attempts=policy.max_attempts,
    )
    primary = next((engine for engine in module.engines if engine.fidelity == "primary"), None)
    attempts: List[Dict[str, Any]] = []
    started = time.perf_counter()

    for index, engine in enumerate(engines):
        attempt: Dict[str, Any] = {
            "index": index,
            "engine": engine.name,
            "kind": engine.kind,
            "fidelity": engine.fidelity,
            "priority": engine.priority,
            "cost": engine.cost,
            "local": engine.local,
            "status": "started",
            "duration_s": 0.0,
        }

        if policy.no_cloud and not engine.local:
            attempt.update(status="skipped", skipped_reason="non-local engine blocked by no_cloud")
            attempts.append(attempt)
            continue

        tool = tool_registry.get(engine.tool) if engine.tool else None
        if engine.tool and tool is None:
            attempt.update(status="failed", error=f"tool not registered: {engine.tool}")
            attempts.append(attempt)
            continue
        if tool is not None and tool.adapter == "fake" and not module.fake_allowed:
            attempt.update(status="skipped", skipped_reason="fake tool in production module")
            attempts.append(attempt)
            continue

        merged = {**engine.parameters, **params}
        attempt_started = time.perf_counter()
        try:
            if engine.tool:
                result = await tool_registry.execute(engine.tool, merged)
            else:
                result = engine.invoke(**merged)
                if inspect.iscoroutine(result):
                    result = await result
            success, data, error = _normalize_result(result)
            if not success:
                attempt.update(status="failed", error=error or "engine returned failure")
                attempt["duration_s"] = round(time.perf_counter() - attempt_started, 3)
                attempts.append(attempt)
                continue
            validation_error = validate_module_output(module, data)
            if validation_error:
                attempt.update(status="failed", error=validation_error)
                attempt["duration_s"] = round(time.perf_counter() - attempt_started, 3)
                attempts.append(attempt)
                continue
            attempt.update(status="succeeded")
            attempt["duration_s"] = round(time.perf_counter() - attempt_started, 3)
            attempts.append(attempt)
            fallback_used = primary is not None and engine.name != primary.name
            return ExecutionResult(
                success=True,
                module=module.name,
                engine=engine.name,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason(attempts) if fallback_used else None,
                attempts=attempts,
                data=data,
                elapsed_s=time.perf_counter() - started,
            )
        except Exception as exc:
            attempt.update(status="failed", error=str(exc))
            attempt["duration_s"] = round(time.perf_counter() - attempt_started, 3)
            attempts.append(attempt)

    return ExecutionResult(
        success=False,
        module=module.name,
        attempts=attempts,
        error=(
            "All engines failed for "
            + module.name
            + ": "
            + (fallback_reason(attempts) or "no attempt produced a valid result")
        ),
        elapsed_s=time.perf_counter() - started,
    )
