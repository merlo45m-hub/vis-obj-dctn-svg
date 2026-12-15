import asyncio
import unittest
from pathlib import Path

from engines import EngineRegistry, FallbackPolicy, default_registry, execute_module
from engines.base import Engine, Module
from engines.modules.detection import build_detection_tool_registry
from orchestrator.tools import Tool, ToolRegistry


def fake_module(primary_ok=False, fallback_ok=False, primary_local=True, fake_allowed=True):
    async def primary(**kwargs):
        if primary_ok:
            return {
                "success": True,
                "detections": [{"class_name": "person", "confidence": 0.9, "bbox": [0, 0, 10, 10]}],
                "count": 1,
            }
        return {"success": False, "error": "primary unavailable"}

    async def fallback(**kwargs):
        if fallback_ok:
            return {
                "success": True,
                "detections": [{"class_name": "person", "confidence": 0.7, "bbox": [1, 2, 3, 4]}],
                "count": 1,
            }
        return {"success": False, "error": "fallback unavailable"}

    registry = ToolRegistry()
    registry.register(
        Tool(
            name="fake_primary",
            description="fake primary",
            function=primary,
            parameters={
                "type": "object",
                "properties": {"image_path": {"type": "string"}},
                "required": ["image_path"],
            },
            output_contract={"kind": "json", "validate": "detections list and count"},
            adapter="fake",
            fake_allowed=True,
        )
    )
    registry.register(
        Tool(
            name="fake_fallback",
            description="fake fallback",
            function=fallback,
            parameters={
                "type": "object",
                "properties": {"image_path": {"type": "string"}},
                "required": ["image_path"],
            },
            output_contract={"kind": "json", "validate": "detections list and count"},
            adapter="fake",
            fake_allowed=True,
        )
    )
    module = Module(
        name="fake_detection",
        description="fake test module",
        engines=[
            Engine(
                name="fake_primary",
                module="fake_detection",
                kind="model",
                priority=0,
                cost="medium",
                local=primary_local,
                fidelity="primary",
                tool="fake_primary",
                capabilities=["vision"],
            ),
            Engine(
                name="fake_fallback",
                module="fake_detection",
                kind="algorithm",
                priority=10,
                cost="low",
                local=True,
                fidelity="fallback",
                tool="fake_fallback",
                capabilities=["vision"],
            ),
        ],
        input_schema={
            "type": "object",
            "properties": {"image_path": {"type": "string"}},
            "required": ["image_path"],
        },
        output_contract={"kind": "json", "validate": "detections list and count"},
        fake_allowed=fake_allowed,
    )
    return module, registry


class EngineTests(unittest.TestCase):
    def test_fallback_is_ordered_and_recorded(self):
        module, tool_registry = fake_module(primary_ok=False, fallback_ok=True)
        registry = EngineRegistry()
        registry.register(module)
        result = asyncio.run(
            execute_module("fake_detection", {"image_path": "input.png"}, registry, tool_registry)
        )
        self.assertTrue(result.success)
        self.assertEqual(result.engine, "fake_fallback")
        self.assertTrue(result.fallback_used)
        self.assertIsNotNone(result.fallback_reason)
        self.assertIn("primary unavailable", result.fallback_reason)
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual(result.attempts[0]["status"], "failed")
        self.assertEqual(result.attempts[1]["status"], "succeeded")

    def test_all_engines_fail_is_actionable(self):
        module, tool_registry = fake_module(primary_ok=False, fallback_ok=False)
        registry = EngineRegistry()
        registry.register(module)
        result = asyncio.run(
            execute_module("fake_detection", {"image_path": "input.png"}, registry, tool_registry)
        )
        self.assertFalse(result.success)
        self.assertIsNone(result.engine)
        self.assertEqual(len(result.attempts), 2)
        self.assertIn("All engines failed", result.error)
        self.assertIn("primary unavailable", result.error)
        self.assertIn("fallback unavailable", result.error)

    def test_nonlocal_engine_is_skipped(self):
        module, tool_registry = fake_module(primary_ok=False, fallback_ok=True, primary_local=False)
        registry = EngineRegistry()
        registry.register(module)
        result = asyncio.run(
            execute_module(
                "fake_detection",
                {"image_path": "input.png"},
                registry,
                tool_registry,
                FallbackPolicy(no_cloud=True),
            )
        )
        self.assertTrue(result.success)
        self.assertEqual(result.engine, "fake_fallback")
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.attempts[0]["status"], "skipped")
        self.assertIn("no_cloud", result.attempts[0]["skipped_reason"])

    def test_fake_tool_rejected_in_production_module(self):
        module, tool_registry = fake_module(primary_ok=True, fallback_ok=True, fake_allowed=False)
        registry = EngineRegistry()
        registry.register(module)
        result = asyncio.run(
            execute_module("fake_detection", {"image_path": "input.png"}, registry, tool_registry)
        )
        self.assertFalse(result.success)
        self.assertTrue(
            all(attempt["status"] in {"skipped", "failed"} for attempt in result.attempts)
        )
        self.assertIn("fake tool in production module", result.error)

    def test_invalid_parameters_do_not_run_engines(self):
        module, tool_registry = fake_module(primary_ok=True, fallback_ok=True)
        registry = EngineRegistry()
        registry.register(module)
        result = asyncio.run(
            execute_module("fake_detection", {}, registry, tool_registry)
        )
        self.assertFalse(result.success)
        self.assertEqual(result.attempts, [])
        self.assertIn("Invalid parameters", result.error)
        self.assertIn("Missing required parameter: image_path", result.error)

    def test_real_reasoning_engine_returns_plan(self):
        registry = default_registry()
        result = asyncio.run(
            execute_module(
                "reasoning",
                {"request": "build a 3D player with a score screen"},
                registry,
                ToolRegistry(),
            )
        )
        self.assertTrue(result.success)
        self.assertEqual(result.engine, "deterministic_plan")
        self.assertFalse(result.fallback_used)
        steps = result.data["plan"]["steps"]
        self.assertGreaterEqual(len(steps), 5)
        self.assertEqual(steps[0]["id"], "understand")
        self.assertEqual(steps[-1]["id"], "refine")

    def test_real_reasoning_includes_detections(self):
        registry = default_registry()
        detections = [{"class_name": "person", "confidence": 0.9, "bbox": [0, 0, 10, 10]}]
        result = asyncio.run(
            execute_module(
                "reasoning",
                {"request": "build a scene", "detections": detections},
                registry,
                ToolRegistry(),
            )
        )
        self.assertTrue(result.success)
        ids = [step["id"] for step in result.data["plan"]["steps"]]
        self.assertIn("detect", ids)
        self.assertGreaterEqual(len(ids), 6)

    def test_real_detection_output_is_valid(self):
        image = Path("test.jpg")
        if not image.exists():
            self.skipTest("test.jpg not present")
        registry = default_registry()
        tool_registry = build_detection_tool_registry()
        result = asyncio.run(
            execute_module(
                "detection",
                {"image_path": str(image)},
                registry,
                tool_registry,
            )
        )
        self.assertTrue(result.success)
        self.assertIn(result.engine, {"yolov10n_onnx", "contour_objects"})
        self.assertEqual(result.data["count"], len(result.data["detections"]))


if __name__ == "__main__":
    unittest.main()
