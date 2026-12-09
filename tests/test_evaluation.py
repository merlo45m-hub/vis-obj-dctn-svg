import asyncio
import unittest

from engines import EngineRegistry
from engines.base import Engine, Module
from engines.evaluation import EvaluationCase, run_evaluation
from orchestrator.tools import Tool, ToolRegistry


def fake_module(primary_ok=False, fallback_ok=True):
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
                "detections": [{"class_name": "object", "confidence": 0.5, "bbox": [1, 2, 3, 4]}],
                "count": 1,
            }
        return {"success": False, "error": "fallback unavailable"}

    registry = ToolRegistry()
    for name, function in (("fake_primary", primary), ("fake_fallback", fallback)):
        registry.register(
            Tool(
                name=name,
                description=name,
                function=function,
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
        description="fake evaluation module",
        engines=[
            Engine(
                name="fake_primary",
                module="fake_detection",
                kind="model",
                priority=0,
                cost="medium",
                local=True,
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
        fake_allowed=True,
    )
    return module, registry


def valid(data, fallback_used):
    return isinstance(data, dict) and isinstance(data.get("detections"), list) and data.get("count") == len(data["detections"])


class EvaluationTests(unittest.TestCase):
    def test_semantic_rejects_fallback_and_availability_allows_it(self):
        module, tool_registry = fake_module(primary_ok=False, fallback_ok=True)
        registry = EngineRegistry()
        registry.register(module)
        cases = [
            EvaluationCase(
                id="semantic",
                module="fake_detection",
                params={"image_path": "input.png"},
                check=valid,
                capability="semantic",
                require_primary=True,
            ),
            EvaluationCase(
                id="availability",
                module="fake_detection",
                params={"image_path": "input.png"},
                check=valid,
                capability="availability",
                require_primary=False,
            ),
        ]
        report = asyncio.run(run_evaluation(cases, registry, tool_registry))
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.failed, 1)
        by_id = {result.case_id: result for result in report.results}
        self.assertFalse(by_id["semantic"].passed)
        self.assertIn("fallback used", by_id["semantic"].detail)
        self.assertTrue(by_id["availability"].passed)
        self.assertTrue(by_id["availability"].fallback_used)

    def test_semantic_passes_with_primary(self):
        module, tool_registry = fake_module(primary_ok=True, fallback_ok=True)
        registry = EngineRegistry()
        registry.register(module)
        cases = [
            EvaluationCase(
                id="semantic",
                module="fake_detection",
                params={"image_path": "input.png"},
                check=valid,
                capability="semantic",
                require_primary=True,
            )
        ]
        report = asyncio.run(run_evaluation(cases, registry, tool_registry))
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].engine, "fake_primary")
        self.assertFalse(report.results[0].fallback_used)


if __name__ == "__main__":
    unittest.main()
