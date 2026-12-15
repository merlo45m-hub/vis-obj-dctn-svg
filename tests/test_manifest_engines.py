import asyncio
import tempfile
import unittest
from pathlib import Path

from engines import EngineRegistry
from engines.base import Engine, Module
from orchestrator.contract import (
    build_module_manifest,
    execute_manifest,
    validate_manifest,
)
from orchestrator.tools import Tool, ToolRegistry


def fake_module(primary_ok=False, fallback_ok=False, fake_allowed=True):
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
        description="fake manifest test module",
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
        fake_allowed=fake_allowed,
    )
    return module, registry


class ManifestEngineTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.workspace = Path(self.tempdir.name) / "out"

    def test_module_step_fallback_recorded_and_artifact(self):
        module, tool_registry = fake_module(primary_ok=False, fallback_ok=True)
        engine_registry = EngineRegistry()
        engine_registry.register(module)
        manifest = build_module_manifest(
            "fake_detection",
            {"image_path": "input.png"},
            self.workspace,
            module.output_contract,
            "detections.json",
            test_mode=True,
        )
        execution = asyncio.run(
            execute_manifest(manifest, tool_registry, self.workspace, engine_registry=engine_registry)
        )
        self.assertTrue(execution["success"])
        step = execution["steps"][0]
        self.assertEqual(step["module"], "fake_detection")
        self.assertEqual(step["engine"], "fake_fallback")
        self.assertTrue(step["fallback_used"])
        self.assertEqual(len(step["attempts"]), 2)
        self.assertTrue(Path(self.workspace, "detections.json").exists())
        self.assertIn("run", execution["artifacts"])

    def test_module_step_requires_engine_registry(self):
        module, tool_registry = fake_module(primary_ok=True, fallback_ok=True)
        manifest = build_module_manifest(
            "fake_detection",
            {"image_path": "input.png"},
            self.workspace,
            module.output_contract,
            "detections.json",
            test_mode=True,
        )
        errors = validate_manifest(manifest, tool_registry)
        self.assertTrue(any("requires an engine registry" in error for error in errors))
        execution = asyncio.run(execute_manifest(manifest, tool_registry, self.workspace))
        self.assertFalse(execution["success"])
        self.assertEqual(execution["steps"], [])

    def test_module_step_unknown_module(self):
        module, tool_registry = fake_module(primary_ok=True, fallback_ok=True)
        engine_registry = EngineRegistry()
        manifest = build_module_manifest(
            "missing_module",
            {"image_path": "input.png"},
            self.workspace,
            module.output_contract,
            "detections.json",
            test_mode=True,
        )
        errors = validate_manifest(manifest, tool_registry, engine_registry=engine_registry)
        self.assertTrue(any("Unknown module: missing_module" in error for error in errors))
        execution = asyncio.run(
            execute_manifest(manifest, tool_registry, self.workspace, engine_registry=engine_registry)
        )
        self.assertFalse(execution["success"])
        self.assertEqual(execution["steps"], [])

    def test_module_step_fake_module_rejected_in_real_manifest(self):
        module, tool_registry = fake_module(primary_ok=True, fallback_ok=True, fake_allowed=True)
        engine_registry = EngineRegistry()
        engine_registry.register(module)
        manifest = build_module_manifest(
            "fake_detection",
            {"image_path": "input.png"},
            self.workspace,
            module.output_contract,
            "detections.json",
            test_mode=False,
        )
        errors = validate_manifest(manifest, tool_registry, engine_registry=engine_registry)
        self.assertTrue(any("Fake module in real manifest" in error for error in errors))
        execution = asyncio.run(
            execute_manifest(manifest, tool_registry, self.workspace, engine_registry=engine_registry)
        )
        self.assertFalse(execution["success"])
        self.assertEqual(execution["steps"], [])

    def test_module_step_invalid_parameters(self):
        module, tool_registry = fake_module(primary_ok=True, fallback_ok=True)
        engine_registry = EngineRegistry()
        engine_registry.register(module)
        manifest = build_module_manifest(
            "fake_detection",
            {},
            self.workspace,
            module.output_contract,
            "detections.json",
            test_mode=True,
        )
        errors = validate_manifest(manifest, tool_registry, engine_registry=engine_registry)
        self.assertTrue(any("Missing required parameter: image_path" in error for error in errors))
        execution = asyncio.run(
            execute_manifest(manifest, tool_registry, self.workspace, engine_registry=engine_registry)
        )
        self.assertFalse(execution["success"])
        self.assertEqual(execution["steps"], [])

    def test_module_step_artifact_contract_mismatch(self):
        module, tool_registry = fake_module(primary_ok=True, fallback_ok=True)
        engine_registry = EngineRegistry()
        engine_registry.register(module)
        manifest = build_module_manifest(
            "fake_detection",
            {"image_path": "input.png"},
            self.workspace,
            module.output_contract,
            "detections.json",
            test_mode=True,
        )
        manifest["steps"][0]["expected_artifact"]["kind"] = "mesh"
        errors = validate_manifest(manifest, tool_registry, engine_registry=engine_registry)
        self.assertTrue(any("expected kind mesh != module contract json" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
