import asyncio
import tempfile
import unittest
from pathlib import Path

from orchestrator.contract import (
    build_detect_manifest,
    execute_manifest,
    validate_manifest,
)
from orchestrator.tools import Tool, ToolRegistry


async def fake_detect(image_path, confidence=0.25, max_detections=10, **kwargs):
    return {
        "success": True,
        "detections": [{"class_name": "bottle", "confidence": 0.9, "bbox": [1, 2, 3, 4]}],
        "count": 1,
    }


async def fake_fail(**kwargs):
    return {"success": False, "error": "boom"}


def fake_registry(detect=None, fail=None):
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="detect_objects",
            description="fake detect",
            function=detect or fake_detect,
            parameters={
                "type": "object",
                "properties": {
                    "image_path": {"type": "string"},
                    "confidence": {"type": "number"},
                    "max_detections": {"type": "integer"},
                },
                "required": ["image_path"],
            },
            output_contract={"kind": "json", "validate": "detections list and count"},
            adapter="fake",
            fake_allowed=True,
        )
    )
    if fail is not None:
        registry.register(
            Tool(
                name="fail_tool",
                description="fake failure",
                function=fail,
                parameters={"type": "object", "properties": {}, "required": []},
                adapter="fake",
                fake_allowed=True,
            )
        )
    return registry


def manifest_for(registry, workspace, steps=None, test_mode=True):
    from orchestrator.contract import build_manifest

    if steps is None:
        steps = [
            {
                "id": "detect",
                "tool": "detect_objects",
                "params": {"image_path": "input.png", "confidence": 0.25, "max_detections": 10},
                "depends_on": [],
                "expected_artifact": {"kind": "json", "path": "detections.json"},
            }
        ]
    return build_manifest(
        request="test manifest",
        intent="detect",
        steps=steps,
        workspace=workspace,
        test_mode=test_mode,
    )


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def test_valid_fake_manifest_executes(self):
        registry = fake_registry()
        manifest = manifest_for(registry, Path(self.tempdir.name) / "out")
        execution = asyncio.run(execute_manifest(manifest, registry, Path(self.tempdir.name) / "out"))
        self.assertTrue(execution["success"])
        self.assertEqual(len(execution["steps"]), 1)
        artifact = Path(execution["artifacts"]["detect"])
        self.assertTrue(artifact.exists())
        self.assertEqual(artifact.stat().st_size > 0, True)
        self.assertTrue(Path(self.tempdir.name, "out", "execution.json").exists())

    def test_fake_tool_rejected_in_real_manifest(self):
        registry = fake_registry()
        manifest = manifest_for(registry, Path(self.tempdir.name) / "out", test_mode=False)
        errors = validate_manifest(manifest, registry)
        self.assertTrue(any("Fake tool in real manifest" in error for error in errors))
        execution = asyncio.run(execute_manifest(manifest, registry, Path(self.tempdir.name) / "out"))
        self.assertFalse(execution["success"])
        self.assertEqual(execution["steps"], [])
        self.assertTrue(execution["errors"])

    def test_unknown_tool(self):
        registry = fake_registry()
        steps = [
            {
                "id": "bad",
                "tool": "not_registered",
                "params": {},
                "depends_on": [],
                "expected_artifact": {"kind": "json"},
            }
        ]
        manifest = manifest_for(registry, Path(self.tempdir.name) / "out", steps=steps)
        errors = validate_manifest(manifest, registry)
        self.assertTrue(any("Unknown tool: not_registered" in error for error in errors))
        execution = asyncio.run(execute_manifest(manifest, registry, Path(self.tempdir.name) / "out"))
        self.assertFalse(execution["success"])
        self.assertEqual(execution["steps"], [])

    def test_missing_dependency(self):
        registry = fake_registry()
        steps = [
            {
                "id": "detect",
                "tool": "detect_objects",
                "params": {"image_path": "input.png"},
                "depends_on": [],
                "expected_artifact": {"kind": "json"},
            },
            {
                "id": "after",
                "tool": "detect_objects",
                "params": {"image_path": "input.png"},
                "depends_on": ["not_a_step"],
                "expected_artifact": {"kind": "json"},
            },
        ]
        manifest = manifest_for(registry, Path(self.tempdir.name) / "out", steps=steps)
        errors = validate_manifest(manifest, registry)
        self.assertTrue(any("missing dependency: not_a_step" in error for error in errors))
        execution = asyncio.run(execute_manifest(manifest, registry, Path(self.tempdir.name) / "out"))
        self.assertFalse(execution["success"])
        self.assertEqual(execution["steps"], [])

    def test_invalid_parameter(self):
        registry = fake_registry()
        steps = [
            {
                "id": "detect",
                "tool": "detect_objects",
                "params": {"image_path": "input.png", "bogus": 1},
                "depends_on": [],
                "expected_artifact": {"kind": "json"},
            }
        ]
        manifest = manifest_for(registry, Path(self.tempdir.name) / "out", steps=steps)
        errors = validate_manifest(manifest, registry)
        self.assertTrue(any("Unknown parameter: bogus" in error for error in errors))
        execution = asyncio.run(execute_manifest(manifest, registry, Path(self.tempdir.name) / "out"))
        self.assertFalse(execution["success"])
        self.assertEqual(execution["steps"], [])

    def test_cycle(self):
        registry = fake_registry()
        steps = [
            {
                "id": "a",
                "tool": "detect_objects",
                "params": {"image_path": "input.png"},
                "depends_on": ["b"],
                "expected_artifact": {"kind": "json"},
            },
            {
                "id": "b",
                "tool": "detect_objects",
                "params": {"image_path": "input.png"},
                "depends_on": ["a"],
                "expected_artifact": {"kind": "json"},
            },
        ]
        manifest = manifest_for(registry, Path(self.tempdir.name) / "out", steps=steps)
        errors = validate_manifest(manifest, registry)
        self.assertTrue(any("Dependency cycle" in error for error in errors))
        execution = asyncio.run(execute_manifest(manifest, registry, Path(self.tempdir.name) / "out"))
        self.assertFalse(execution["success"])
        self.assertEqual(execution["steps"], [])

    def test_stop_on_failure_keeps_partial(self):
        registry = fake_registry(fail=fake_fail)
        steps = [
            {
                "id": "detect",
                "tool": "detect_objects",
                "params": {"image_path": "input.png"},
                "depends_on": [],
                "expected_artifact": {"kind": "json", "path": "detections.json"},
            },
            {
                "id": "fail",
                "tool": "fail_tool",
                "params": {},
                "depends_on": ["detect"],
                "expected_artifact": {"kind": "json"},
            },
            {
                "id": "third",
                "tool": "detect_objects",
                "params": {"image_path": "input.png"},
                "depends_on": ["fail"],
                "expected_artifact": {"kind": "json"},
            },
        ]
        manifest = manifest_for(registry, Path(self.tempdir.name) / "out", steps=steps)
        execution = asyncio.run(execute_manifest(manifest, registry, Path(self.tempdir.name) / "out"))
        self.assertFalse(execution["success"])
        self.assertEqual(len(execution["steps"]), 2)
        self.assertEqual(execution["steps"][-1]["id"], "fail")
        self.assertTrue(all(step["id"] != "third" for step in execution["steps"]))
        self.assertTrue(Path(self.tempdir.name, "out", "detections.json").exists())
        self.assertTrue(any("boom" in error for error in execution["errors"]))

    def test_build_detect_manifest_shape(self):
        manifest = build_detect_manifest("input.png", Path(self.tempdir.name) / "out")
        self.assertEqual(manifest["intent"], "detect")
        self.assertFalse(manifest["test_mode"])
        self.assertEqual(manifest["steps"][0]["tool"], "detect_objects")
        self.assertEqual(manifest["steps"][0]["expected_artifact"]["path"], "detections.json")
        self.assertEqual(validate_manifest(manifest, ToolRegistry()), ["Unknown tool: detect_objects"])


if __name__ == "__main__":
    unittest.main()
