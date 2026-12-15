"""Detection module: primary YOLOv10n ONNX engine, contour fallback."""

from __future__ import annotations

from typing import Any, Dict

from ..base import Engine, Module
from orchestrator.tools import Tool, ToolRegistry
from detection import detect_objects
from detection.contours import detect_objects_contours


DETECTION_MODULE = Module(
    name="detection",
    description="Detect objects in an image with a local model, with a generic contour fallback",
    engines=[
        Engine(
            name="yolov10n_onnx",
            module="detection",
            kind="model",
            priority=0,
            cost="medium",
            local=True,
            fidelity="primary",
            tool="detect_objects",
            capabilities=["detection", "coco", "vision"],
            notes="YOLOv10n ONNX; general COCO classes",
        ),
        Engine(
            name="contour_objects",
            module="detection",
            kind="algorithm",
            priority=10,
            cost="low",
            local=True,
            fidelity="fallback",
            tool="detect_objects_contours",
            capabilities=["detection", "geometry", "vision"],
            notes="OpenCV contours; generic boxes, no semantic classes",
        ),
    ],
    input_schema={
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "confidence": {"type": "number", "default": 0.25},
            "max_detections": {"type": "integer", "default": 10},
        },
        "required": ["image_path"],
    },
    output_contract={"kind": "json", "validate": "detections list and count"},
    required_capabilities=["vision"],
    notes="Primary is the real YOLOv10n model; contour fallback is a real but generic lower-fidelity path.",
)


def build_detection_tool_registry() -> ToolRegistry:
    """Tool registry with the primary and fallback detection engines."""
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="detect_objects",
            description="Detect objects in an image using YOLOv10n ONNX",
            function=detect_objects,
            parameters={
                "type": "object",
                "properties": {
                    "image_path": {"type": "string"},
                    "confidence": {"type": "number", "default": 0.25},
                    "max_detections": {"type": "integer", "default": 10},
                },
                "required": ["image_path"],
            },
            output_contract={"kind": "json", "validate": "detections list and count"},
            adapter="production",
            fake_allowed=False,
        )
    )
    registry.register(
        Tool(
            name="detect_objects_contours",
            description="Lower-fidelity generic contour detection with OpenCV",
            function=detect_objects_contours,
            parameters={
                "type": "object",
                "properties": {
                    "image_path": {"type": "string"},
                    "confidence": {"type": "number", "default": 0.3},
                    "max_detections": {"type": "integer", "default": 10},
                },
                "required": ["image_path"],
            },
            output_contract={"kind": "json", "validate": "detections list and count"},
            adapter="production",
            fake_allowed=False,
        )
    )
    return registry
