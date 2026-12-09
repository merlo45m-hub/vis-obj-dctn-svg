"""Evaluation harness for engine/module candidates.

Applies the tool-evaluation gate before adoption: define the capability and
threshold, run additively, record the chosen engine/fallback, and fail closed
when a semantic case accepts a lower-fidelity fallback.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .base import FallbackPolicy
from .fallback import execute_module
from .registry import EngineRegistry

Check = Callable[[Any, bool], bool]  # (data, fallback_used) -> bool


@dataclass
class EvaluationCase:
    id: str
    module: str
    params: Dict[str, Any]
    check: Check
    capability: str = "semantic"  # semantic | availability
    require_primary: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if self.capability not in {"semantic", "availability"}:
            raise ValueError(f"Case {self.id}: unknown capability {self.capability!r}")


@dataclass
class EvaluationResult:
    case_id: str
    passed: bool
    module: str
    engine: Optional[str]
    fallback_used: bool
    fallback_reason: Optional[str]
    attempts: List[Dict[str, Any]]
    data: Any
    error: Optional[str]
    capability: str
    require_primary: bool
    latency_s: float
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "module": self.module,
            "engine": self.engine,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "attempts": self.attempts,
            "data": self.data,
            "error": self.error,
            "capability": self.capability,
            "require_primary": self.require_primary,
            "latency_s": round(self.latency_s, 3),
            "detail": self.detail,
        }


@dataclass
class EvaluationReport:
    results: List[EvaluationResult] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @property
    def failed(self) -> int:
        return sum(1 for result in self.results if not result.passed)

    @property
    def total(self) -> int:
        return len(self.results)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "failed": self.failed,
            "total": self.total,
            "results": [result.to_dict() for result in self.results],
        }


async def run_evaluation(
    cases: List[EvaluationCase],
    registry: EngineRegistry,
    tool_registry,
    policy: Optional[FallbackPolicy] = None,
) -> EvaluationReport:
    """Run each case through its module, enforcing the capability/primary gate."""
    results: List[EvaluationResult] = []
    for case in cases:
        started = time.perf_counter()
        try:
            execution = await execute_module(case.module, case.params, registry, tool_registry, policy)
            latency = time.perf_counter() - started
            if not execution.success:
                results.append(
                    EvaluationResult(
                        case_id=case.id,
                        passed=False,
                        module=case.module,
                        engine=None,
                        fallback_used=False,
                        fallback_reason=None,
                        attempts=execution.attempts,
                        data=execution.data,
                        error=execution.error,
                        capability=case.capability,
                        require_primary=case.require_primary,
                        latency_s=latency,
                        detail=execution.error or "module execution failed",
                    )
                )
                continue

            detail = ""
            passed = True
            if execution.fallback_used and case.require_primary:
                passed = False
                detail = "fallback used; this case requires the primary engine"
            elif not case.check(execution.data, execution.fallback_used):
                passed = False
                detail = "capability check failed"

            results.append(
                EvaluationResult(
                    case_id=case.id,
                    passed=passed,
                    module=case.module,
                    engine=execution.engine,
                    fallback_used=execution.fallback_used,
                    fallback_reason=execution.fallback_reason,
                    attempts=execution.attempts,
                    data=execution.data,
                    error=None,
                    capability=case.capability,
                    require_primary=case.require_primary,
                    latency_s=latency,
                    detail=detail or ("primary passed" if not execution.fallback_used else "fallback availability passed"),
                )
            )
        except Exception as exc:
            results.append(
                EvaluationResult(
                    case_id=case.id,
                    passed=False,
                    module=case.module,
                    engine=None,
                    fallback_used=False,
                    fallback_reason=None,
                    attempts=[],
                    data=None,
                    error=str(exc),
                    capability=case.capability,
                    require_primary=case.require_primary,
                    latency_s=time.perf_counter() - started,
                    detail=f"evaluation error: {exc}",
                )
            )
    return EvaluationReport(results)


def _detection_semantic(data: Any, fallback_used: bool) -> bool:
    if not isinstance(data, dict):
        return False
    detections = data.get("detections")
    if not isinstance(detections, list):
        return False
    classes = {item.get("class_name") for item in detections if isinstance(item, dict)}
    count = data.get("count")
    return {"person", "sports ball"}.issubset(classes) and isinstance(count, int) and 2 <= count <= 5


def _detection_availability(data: Any, fallback_used: bool) -> bool:
    if not isinstance(data, dict):
        return False
    detections = data.get("detections")
    return isinstance(detections, list) and data.get("count") == len(detections)


def _reasoning_plan(data: Any, fallback_used: bool) -> bool:
    if not isinstance(data, dict):
        return False
    plan = data.get("plan")
    steps = plan.get("steps") if isinstance(plan, dict) else None
    return isinstance(steps, list) and any(step.get("id") == "detect" for step in steps if isinstance(step, dict))


def _case_from_spec(spec: Dict[str, Any], default_image: str) -> EvaluationCase:
    case_type = spec.get("case_type")
    module = spec.get("module", "detection")
    params = spec.get("params")
    if params is None:
        params = {
            "image_path": spec.get("image", default_image),
            "confidence": spec.get("confidence", 0.25),
            "max_detections": spec.get("max_detections", 10),
        }
    if case_type == "detection_semantic":
        check = _detection_semantic
        capability = "semantic"
        require_primary = spec.get("require_primary", True)
    elif case_type == "detection_availability":
        check = _detection_availability
        capability = "availability"
        require_primary = spec.get("require_primary", False)
    elif case_type == "reasoning_plan":
        check = _reasoning_plan
        capability = "semantic"
        require_primary = spec.get("require_primary", True)
    else:
        raise ValueError(f"Case {spec.get('id', '?')}: unknown case_type {case_type!r}")
    return EvaluationCase(
        id=spec["id"],
        module=module,
        params=params,
        check=check,
        capability=capability,
        require_primary=require_primary,
        description=spec.get("description", ""),
    )


def load_cases(source: str | Dict[str, Any] | List[Dict[str, Any]], default_image: str = "test.jpg") -> List[EvaluationCase]:
    """Load declarative cases from a JSON file, dict, or list."""
    if isinstance(source, (str, Path)):
        data = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        data = source
    if isinstance(data, dict):
        items = data.get("cases")
        if items is None:
            raise ValueError("Case file must contain a 'cases' list")
    else:
        items = data
    if not isinstance(items, list):
        raise ValueError("Cases must be a list")
    return [_case_from_spec(item, default_image) for item in items]


_DETECTION_FIXTURE = [
    {"class_name": "person", "confidence": 0.947, "bbox": [67.0, 62.0, 459.0, 333.0]},
    {"class_name": "sports ball", "confidence": 0.922, "bbox": [336.0, 287.0, 388.0, 335.0]},
    {"class_name": "person", "confidence": 0.351, "bbox": [5.0, 209.0, 54.0, 261.0]},
]


def default_cases(image_path: str = "test.jpg") -> List[EvaluationCase]:
    """The evaluation suite: semantic primary + availability + reasoning."""
    params = {
        "image_path": image_path,
        "confidence": 0.25,
        "max_detections": 10,
    }
    return [
        EvaluationCase(
            id="detection_primary_semantic",
            module="detection",
            params=params,
            check=_detection_semantic,
            capability="semantic",
            require_primary=True,
            description="YOLO primary must produce person and sports ball on the sample image",
        ),
        EvaluationCase(
            id="detection_fallback_availability",
            module="detection",
            params=params,
            check=_detection_availability,
            capability="availability",
            require_primary=False,
            description="Any local engine must produce a valid detection list; semantic quality is separate",
        ),
        EvaluationCase(
            id="reasoning_plan_with_detections",
            module="reasoning",
            params={
                "request": "build a 3D player with a score screen",
                "detections": _DETECTION_FIXTURE,
                "task": "build",
            },
            check=_reasoning_plan,
            capability="semantic",
            require_primary=True,
            description="Deterministic planner must include a detect step when detections are supplied",
        ),
    ]


def write_evaluation_report(report: EvaluationReport, path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
