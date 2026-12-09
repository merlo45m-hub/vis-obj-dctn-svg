"""Deterministic planning algorithm for the reasoning module.

This is the current real reasoning engine: it turns a request plus optional
detections into an explicit plan. A model-backed reasoning engine can be added
as another engine; the registry/fallback will try it first or per policy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


async def plan_from_detections(
    request: str,
    detections: Optional[List[Dict[str, Any]]] = None,
    task: str = "build",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Build a deterministic plan from a request and optional detections."""
    detections = detections or []
    artifact_label = "the requested artifact" if task in {"build", "plan"} else f"the {task} artifact"
    steps: List[Dict[str, str]] = [
        {
            "id": "understand",
            "tool": "clarify_or_parse",
            "description": "Parse the request and detections; ask one clarification only if ambiguous.",
        },
        {
            "id": "select",
            "tool": "select_engine",
            "description": "Select the local model/engine with the best capability/cost fit.",
        },
    ]
    if detections:
        steps.insert(
            1,
            {
                "id": "detect",
                "tool": "detect_objects",
                "description": f"Use {len(detections)} existing detection(s) as scene context.",
            },
        )
    steps.extend(
        [
            {
                "id": "build",
                "tool": "build_artifact",
                "description": f"Build {artifact_label} with the selected engine.",
            },
            {
                "id": "check",
                "tool": "check_artifact",
                "description": "Verify the output contract and quality gate.",
            },
            {
                "id": "refine",
                "tool": "refine",
                "description": "Refine on the next user request.",
            },
        ]
    )
    return {
        "success": True,
        "plan": {
            "request": request,
            "task": task,
            "steps": steps,
            "reason": "deterministic planning from the request and detections; model-backed reasoning not wired yet",
        },
        "detections": len(detections),
    }
