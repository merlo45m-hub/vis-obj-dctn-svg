import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from engines import EngineRegistry
from engines.base import Engine, Module
from engines.evaluation import load_cases
from orchestrator.contract import (
    build_evaluation_manifest,
    execute_manifest,
    validate_manifest,
)
from orchestrator.tools import Tool, ToolRegistry


def fake_module(primary_ok=False, fallback_ok=True):
    def detections():
        return [
            {"class_name": "person", "confidence": 0.9, "bbox": [0, 0, 10, 10]},
            {"class_name": "sports ball", "confidence": 0.8, "bbox": [20, 20, 30, 30]},
        ]

    async def primary(**kwargs):
        if primary_ok:
            return {"success": True, "detections": detections(), "count": 2}
        return {"success": False, "error": "primary unavailable"}

    async def fallback(**kwargs):
        if fallback_ok:
            return {"success": True, "detections": [{"class_name": "object", "confidence": 0.5, "bbox": [1, 2, 3, 4]}], "count": 1}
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


class LoadCasesTests(unittest.TestCase):
    def _write(self, directory: str, payload) -> str:
        path = Path(directory) / "suite.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    def test_load_cases_from_json(self):
        with tempfile.TemporaryDirectory() as td:
            suite = self._write(
                td,
                {
                    "cases": [
                        {
                            "id": "semantic",
                            "module": "detection",
                            "case_type": "detection_semantic",
                            "params": {"image_path": "input.png"},
                            "require_primary": True,
                        },
                        {
                            "id": "plan",
                            "module": "reasoning",
                            "case_type": "reasoning_plan",
                            "params": {
                                "request": "build",
                                "detections": [],
                                "task": "build",
                            },
                            "require_primary": True,
                        },
                    ]
                },
            )
            cases = load_cases(suite)
            self.assertEqual([case.id for case in cases], ["semantic", "plan"])
            self.assertEqual(cases[0].capability, "semantic")
            self.assertTrue(cases[0].require_primary)
            self.assertEqual(cases[0].params["image_path"], "input.png")
            self.assertEqual(cases[1].module, "reasoning")
            self.assertEqual(cases[1].params["detections"], [])

    def test_load_cases_unknown_type(self):
        with tempfile.TemporaryDirectory() as td:
            suite = self._write(
                td,
                {
                    "cases": [
                        {
                            "id": "bad",
                            "module": "detection",
                            "case_type": "not_a_case",
                            "params": {"image_path": "input.png"},
                        }
                    ]
                },
            )
            with self.assertRaises(ValueError):
                load_cases(suite)

    def test_load_cases_missing_cases_key(self):
        with tempfile.TemporaryDirectory() as td:
            suite = self._write(td, {"not_cases": []})
            with self.assertRaises(ValueError):
                load_cases(suite)


class EvaluationManifestTests(unittest.TestCase):
    def test_evaluate_manifest_step_success_with_fake_module(self):
        module, tool_registry = fake_module(primary_ok=True, fallback_ok=True)
        engine_registry = EngineRegistry()
        engine_registry.register(module)
        with tempfile.TemporaryDirectory() as td:
            suite = Path(td) / "suite.json"
            suite.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "id": "fake_semantic",
                                "module": "fake_detection",
                                "case_type": "detection_semantic",
                                "params": {"image_path": "input.png"},
                                "require_primary": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            manifest = build_evaluation_manifest(str(suite), "input.png", td, test_mode=True)
            execution = asyncio.run(
                execute_manifest(
                    manifest,
                    tool_registry,
                    td,
                    engine_registry=engine_registry,
                )
            )
            self.assertTrue(execution["success"])
            step = execution["steps"][0]
            self.assertEqual(step["status"], "succeeded")
            self.assertEqual(step["data"]["passed"], 1)
            self.assertEqual(step["data"]["total"], 1)
            self.assertTrue((Path(td) / "evaluation.json").exists())

    def test_evaluate_manifest_step_fails_when_semantic_fallback_used(self):
        module, tool_registry = fake_module(primary_ok=False, fallback_ok=True)
        engine_registry = EngineRegistry()
        engine_registry.register(module)
        with tempfile.TemporaryDirectory() as td:
            suite = Path(td) / "suite.json"
            suite.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "id": "fake_semantic",
                                "module": "fake_detection",
                                "case_type": "detection_semantic",
                                "params": {"image_path": "input.png"},
                                "require_primary": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            manifest = build_evaluation_manifest(str(suite), "input.png", td, test_mode=True)
            execution = asyncio.run(
                execute_manifest(
                    manifest,
                    tool_registry,
                    td,
                    engine_registry=engine_registry,
                )
            )
            self.assertFalse(execution["success"])
            step = execution["steps"][0]
            self.assertEqual(step["status"], "failed")
            self.assertEqual(step["data"]["failed"], 1)
            self.assertTrue((Path(td) / "evaluation.json").exists())
            self.assertTrue(any("evaluation" in error for error in execution["errors"]))

    def test_evaluate_manifest_validation_requires_suite_or_cases(self):
        module, tool_registry = fake_module(primary_ok=True, fallback_ok=True)
        engine_registry = EngineRegistry()
        engine_registry.register(module)
        with tempfile.TemporaryDirectory() as td:
            manifest = build_evaluation_manifest("", "input.png", td, test_mode=True)
            errors = validate_manifest(
                manifest,
                tool_registry,
                engine_registry=engine_registry,
            )
            self.assertTrue(any("needs suite or cases" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
