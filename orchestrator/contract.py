"""Studio manifest contract and execution.

A manifest is the plan: explicit steps, tool names, validated parameters,
dependencies, and expected artifacts. The registry owns tool schemas and
output contracts. Real manifests reject fake adapters; fake tools are test
doubles only and require test_mode.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .tools import ToolRegistry, ToolResult


class ManifestError(ValueError):
    """Raised when a manifest cannot be planned or executed."""


def build_manifest(
    request: str,
    intent: str,
    steps: List[Dict[str, Any]],
    workspace: str | Path,
    request_id: Optional[str] = None,
    approval: Optional[Dict[str, Any]] = None,
    test_mode: bool = False,
) -> Dict[str, Any]:
    """Build a manifest from explicit steps."""
    return {
        "request_id": request_id or f"req-{uuid.uuid4().hex[:8]}",
        "request": request,
        "intent": intent,
        "workspace": str(workspace),
        "test_mode": bool(test_mode),
        "steps": steps,
        "approval": approval or {"required": False, "reason": "local artifact generation"},
    }


def build_detect_manifest(
    image_path: str | Path,
    workspace: str | Path,
    *,
    request_id: Optional[str] = None,
    confidence: float = 0.25,
    max_detections: int = 10,
) -> Dict[str, Any]:
    """Build the first real slice: detect objects in one image."""
    workspace = Path(workspace)
    steps = [
        {
            "id": "detect",
            "tool": "detect_objects",
            "params": {
                "image_path": str(image_path),
                "confidence": confidence,
                "max_detections": max_detections,
            },
            "depends_on": [],
            "expected_artifact": {
                "kind": "json",
                "path": "detections.json",
                "validate": "detections list and count",
            },
        }
    ]
    return build_manifest(
        request=f"Detect objects in {image_path}",
        intent="detect",
        steps=steps,
        workspace=workspace,
        request_id=request_id,
    )


def build_module_manifest(
    module_name: str,
    params: Dict[str, Any],
    workspace: str | Path,
    output_contract: Dict[str, Any],
    artifact_path: Optional[str] = None,
    request_id: Optional[str] = None,
    request: Optional[str] = None,
    intent: Optional[str] = None,
    approval: Optional[Dict[str, Any]] = None,
    test_mode: bool = False,
) -> Dict[str, Any]:
    """Build a manifest whose single step is an engine/module execution."""
    if artifact_path is None:
        artifact_path = "detections.json" if module_name == "detection" else "plan.json" if module_name == "reasoning" else None
    expected: Dict[str, Any] = {
        "kind": output_contract.get("kind", "json"),
        "validate": output_contract.get("validate", ""),
    }
    if artifact_path:
        expected["path"] = artifact_path
    steps = [
        {
            "id": "run",
            "module": module_name,
            "params": params,
            "depends_on": [],
            "expected_artifact": expected,
        }
    ]
    return build_manifest(
        request=request or f"Run {module_name}",
        intent=intent or module_name,
        steps=steps,
        workspace=workspace,
        request_id=request_id,
        approval=approval,
        test_mode=test_mode,
    )


def build_evaluation_manifest(
    suite: str,
    image: str,
    workspace: str | Path,
    request_id: Optional[str] = None,
    request: Optional[str] = None,
    test_mode: bool = False,
    report_path: str = "evaluation.json",
) -> Dict[str, Any]:
    """Build a manifest with an evaluation-gate step."""
    spec = {"suite": suite, "image": image, "report_path": report_path}
    expected = {
        "kind": "json",
        "path": report_path,
        "validate": "report passed==total",
    }
    steps = [
        {
            "id": "evaluate",
            "evaluate": spec,
            "depends_on": [],
            "expected_artifact": expected,
        }
    ]
    return build_manifest(
        request=request or f"Evaluate {suite}",
        intent="evaluation",
        steps=steps,
        workspace=workspace,
        request_id=request_id,
        test_mode=test_mode,
    )


def _validate_arguments(tool, arguments: Dict[str, Any]) -> List[str]:
    """Check manifest arguments against the tool schema."""
    properties = tool.parameters.get("properties", {})
    errors: List[str] = []
    for key in tool.parameters.get("required", []):
        if key not in arguments:
            errors.append(f"Missing required parameter: {key}")
    for key in arguments:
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
    for key, value in arguments.items():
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


def _validate_module_params(module, arguments: Dict[str, Any]) -> List[str]:
    """Check module parameters against the module input schema."""
    schema = module.input_schema or {}
    properties = schema.get("properties", {})
    errors: List[str] = []
    for key in schema.get("required", []):
        if key not in arguments:
            errors.append(f"Missing required parameter: {key}")
    for key in arguments:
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
    for key, value in arguments.items():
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


def validate_manifest(
    manifest: Dict[str, Any],
    registry: ToolRegistry,
    allow_fake: Optional[bool] = None,
    engine_registry=None,
) -> List[str]:
    """Return every problem in a manifest. Empty list means valid."""
    errors: List[str] = []
    if not manifest.get("steps"):
        errors.append("Manifest has no steps")
    test_mode = bool(manifest.get("test_mode"))
    if allow_fake is None:
        allow_fake = test_mode
    ids: set[str] = set()
    index_by_id: Dict[str, int] = {}
    for index, step in enumerate(manifest.get("steps", [])):
        label = step.get("id") or f"step[{index}]"
        for key in ("id", "depends_on", "expected_artifact"):
            if key not in step:
                errors.append(f"Step {label} missing {key}")
        if "id" in step:
            if step["id"] in ids:
                errors.append(f"Duplicate step id: {step['id']}")
            ids.add(step["id"])
            index_by_id[step["id"]] = index
        has_tool = "tool" in step
        has_module = "module" in step
        has_evaluate = "evaluate" in step
        if sum((has_tool, has_module, has_evaluate)) != 1:
            errors.append(f"Step {label} needs exactly one of tool, module, or evaluate")
            continue
        if ("tool" in step or "module" in step) and "params" not in step:
            errors.append(f"Step {label} missing params")
            continue
        if has_evaluate:
            spec = step["evaluate"]
            if not isinstance(spec, dict):
                errors.append(f"Step {label} evaluate spec must be an object")
                continue
            if not (spec.get("suite") or spec.get("cases")):
                errors.append(f"Step {label} evaluate step needs suite or cases")
                continue
            contract = {"kind": "json", "validate": "report passed==total"}
        elif has_module:
            if engine_registry is None:
                errors.append(f"Step {label} module step requires an engine registry")
                continue
            module = engine_registry.get(step["module"])
            if module is None:
                errors.append(f"Unknown module: {step['module']}")
                continue
            if module.fake_allowed and not allow_fake:
                errors.append(f"Fake module in real manifest: {step['module']}")
            errors.extend(_validate_module_params(module, step.get("params") or {}))
            contract = module.output_contract or {}
        else:
            tool = registry.get(step["tool"])
            if tool is None:
                errors.append(f"Unknown tool: {step['tool']}")
                continue
            if tool.adapter == "fake" and not allow_fake:
                errors.append(f"Fake tool in real manifest: {step['tool']}")
            errors.extend(_validate_arguments(tool, step.get("params") or {}))
            contract = tool.output_contract or {}
        for dep in step.get("depends_on") or []:
            if dep not in ids:
                errors.append(f"Step {label} missing dependency: {dep}")
        expected = step.get("expected_artifact") or {}
        if not expected.get("kind"):
            errors.append(f"Step {label} missing expected_artifact.kind")
        if contract.get("kind") and expected.get("kind") and contract["kind"] != expected["kind"]:
            errors.append(
                f"Step {label} expected kind {expected['kind']} != "
                f"{'tool' if has_tool else 'module'} contract {contract['kind']}"
            )

    # Cycle detection: DFS over depends_on.
    state: Dict[str, int] = {}

    def visit(step_id: str, path: List[str]) -> None:
        if step_id not in index_by_id:
            return
        if state.get(step_id) == 1:
            errors.append("Dependency cycle: " + " -> ".join(path + [step_id]))
            return
        if state.get(step_id) == 2:
            return
        state[step_id] = 1
        step = manifest["steps"][index_by_id[step_id]]
        for dep in step.get("depends_on") or []:
            if dep in index_by_id:
                visit(dep, path + [step_id])
        state[step_id] = 2

    for step_id in ids:
        if state.get(step_id) != 2:
            visit(step_id, [])
    return errors


def _persist_step(step: Dict[str, Any], result: ToolResult, workdir: Path) -> Optional[str]:
    """Persist the artifact the step's output contract requires."""
    name = step.get("tool")
    if name == "detect_objects":
        path = workdir / "detections.json"
        path.write_text(json.dumps(result.data, indent=2), encoding="utf-8")
        return str(path)
    if name == "generate_svg":
        path = workdir / "output.svg"
        path.write_text(result.data.get("svg", ""), encoding="utf-8")
        return str(path)
    if name == "convert_2d_to_3d_code":
        return result.data.get("output_path")
    if name == "store_memory":
        path = workdir / "memory.json"
        path.write_text(
            json.dumps(
                {"entry_id": result.data.get("entry_id"), "metadata": result.data.get("metadata")},
                indent=2,
            ),
            encoding="utf-8",
        )
        return str(path)
    return None


def _persist_module_step(step: Dict[str, Any], result, workdir: Path) -> Optional[str]:
    """Persist a module execution result to the step's expected artifact."""
    module_name = step.get("module")
    if module_name == "detection":
        path = workdir / "detections.json"
        path.write_text(json.dumps(result.data, indent=2), encoding="utf-8")
        return str(path)
    if module_name == "reasoning":
        path = workdir / "plan.json"
        path.write_text(json.dumps(result.data, indent=2), encoding="utf-8")
        return str(path)
    expected = step.get("expected_artifact") or {}
    path = expected.get("path")
    if path and result.data is not None:
        artifact = Path(path)
        if not artifact.is_absolute():
            artifact = workdir / artifact
        artifact.write_text(json.dumps(result.data, indent=2), encoding="utf-8")
        return str(artifact)
    return None


def _verify_artifact(step: Dict[str, Any], workdir: Path) -> tuple[bool, Optional[str]]:
    expected = step.get("expected_artifact") or {}
    path = expected.get("path")
    if not path:
        return True, None
    artifact = Path(path)
    if not artifact.is_absolute():
        artifact = workdir / artifact
    if not artifact.exists():
        return False, f"Expected artifact missing: {artifact}"
    if artifact.stat().st_size == 0:
        return False, f"Expected artifact empty: {artifact}"
    return True, None


async def execute_manifest(
    manifest: Dict[str, Any],
    registry: ToolRegistry,
    workdir: Optional[str | Path] = None,
    engine_registry=None,
    policy=None,
) -> Dict[str, Any]:
    """Validate and execute a manifest. Stops on the first failure, keeps partials."""
    workdir = Path(workdir or manifest.get("workspace") or "output")
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "steps").mkdir(parents=True, exist_ok=True)

    has_module_steps = any("module" in step for step in manifest.get("steps", []))
    has_evaluate_steps = any("evaluate" in step for step in manifest.get("steps", []))
    if has_module_steps or has_evaluate_steps:
        from engines.base import FallbackPolicy

        if has_module_steps:
            from engines.fallback import execute_module

        policy = policy or FallbackPolicy()

    errors = validate_manifest(
        manifest,
        registry,
        allow_fake=manifest.get("test_mode"),
        engine_registry=engine_registry,
    )
    if errors:
        return {
            "success": False,
            "request_id": manifest.get("request_id"),
            "manifest": manifest,
            "steps": [],
            "artifacts": {},
            "errors": errors,
            "warnings": [],
            "workspace": str(workdir),
            "test_mode": bool(manifest.get("test_mode")),
        }

    step_records: List[Dict[str, Any]] = []
    artifacts: Dict[str, Any] = {}
    run_errors: List[str] = []
    for step in manifest["steps"]:
        started = time.perf_counter()
        if "evaluate" in step:
            from engines.evaluation import load_cases, run_evaluation, write_evaluation_report

            spec = step["evaluate"]
            cases = load_cases(spec.get("suite") or spec.get("cases"), default_image=spec.get("image", "test.jpg"))
            report = await run_evaluation(cases, engine_registry, registry, policy)
            report_path = workdir / spec.get("report_path", "evaluation.json")
            write_evaluation_report(report, str(report_path))
            record = {
                "id": step["id"],
                "evaluate": spec,
                "status": "succeeded" if report.failed == 0 else "failed",
                "engine": None,
                "fallback_used": False,
                "fallback_reason": None,
                "attempts": [],
                "duration_s": round(time.perf_counter() - started, 3),
                "data": report.to_dict(),
                "error": None if report.failed == 0 else f"{report.failed} evaluation case(s) failed",
            }
            step_records.append(record)
            (workdir / "steps" / f"{step['id']}.json").write_text(
                json.dumps(record, indent=2), encoding="utf-8"
            )
            if report.failed:
                run_errors.append(f"{step['id']} (evaluation): {record['error']}")
                break
            artifacts[step["id"]] = str(report_path)
            ok, verify_error = _verify_artifact(step, workdir)
            if not ok:
                record["status"] = "failed"
                record["error"] = verify_error
                run_errors.append(f"{step['id']} (evaluation): {verify_error}")
                break
            continue
        if "module" in step:
            module_result = await execute_module(
                step["module"],
                step.get("params") or {},
                engine_registry,
                registry,
                policy,
            )
            record = {
                "id": step["id"],
                "module": step["module"],
                "engine": module_result.engine,
                "fallback_used": module_result.fallback_used,
                "fallback_reason": module_result.fallback_reason,
                "attempts": module_result.attempts,
                "status": "succeeded" if module_result.success else "failed",
                "duration_s": round(module_result.elapsed_s, 3),
                "data": module_result.data,
                "error": None if module_result.success else (module_result.error or "module failed"),
            }
            step_records.append(record)
            (workdir / "steps" / f"{step['id']}.json").write_text(
                json.dumps(record, indent=2), encoding="utf-8"
            )
            if not module_result.success:
                run_errors.append(f"{step['id']} ({step['module']}): {record['error']}")
                break
            artifact = _persist_module_step(step, module_result, workdir)
            if artifact:
                artifacts[step["id"]] = artifact
            ok, verify_error = _verify_artifact(step, workdir)
            if not ok:
                record["status"] = "failed"
                record["error"] = verify_error
                run_errors.append(f"{step['id']} ({step['module']}): {verify_error}")
                break
            continue

        result = await registry.execute(step["tool"], step.get("params") or {})
        record = {
            "id": step["id"],
            "tool": step["tool"],
            "status": "succeeded" if result.success else "failed",
            "duration_s": round(time.perf_counter() - started, 3),
            "data": result.data,
            "error": None if result.success else (result.error or "tool failed"),
        }
        step_records.append(record)
        (workdir / "steps" / f"{step['id']}.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        if not result.success:
            run_errors.append(f"{step['id']} ({step['tool']}): {record['error']}")
            break
        artifact = _persist_step(step, result, workdir)
        if artifact:
            artifacts[step["id"]] = artifact
        ok, verify_error = _verify_artifact(step, workdir)
        if not ok:
            record["status"] = "failed"
            record["error"] = verify_error
            run_errors.append(f"{step['id']} ({step['tool']}): {verify_error}")
            break

    execution = {
        "success": not run_errors and len(step_records) == len(manifest["steps"]),
        "request_id": manifest.get("request_id"),
        "manifest": manifest,
        "steps": step_records,
        "artifacts": artifacts,
        "errors": run_errors,
        "warnings": [],
        "workspace": str(workdir),
        "test_mode": bool(manifest.get("test_mode")),
    }
    (workdir / "execution.json").write_text(json.dumps(execution, indent=2), encoding="utf-8")
    return execution
