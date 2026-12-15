import asyncio
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from orchestrator.contract import build_detect_3d_manifest, execute_manifest, validate_manifest
from orchestrator.tools import Tool, ToolRegistry


DETECT_PARAMS = {
    "type": "object",
    "properties": {
        "image_path": {"type": "string"},
        "confidence": {"type": "number"},
        "max_detections": {"type": "integer"},
    },
    "required": ["image_path"],
}

THREE_D_PARAMS = {
    "type": "object",
    "properties": {
        "input_path": {"type": "string"},
        "detections": {"type": "array", "items": {"type": "object"}},
        "output_format": {"type": "string", "enum": ["stl", "glb"]},
        "backend": {"type": "string", "enum": ["auto", "openscad", "trimesh"]},
        "width": {"type": "integer"},
        "height": {"type": "integer"},
        "output_dir": {"type": "string"},
    },
    "required": ["input_path", "detections"],
}


def fake_detect(**kwargs):
    return {
        "success": True,
        "detections": [
            {"class_name": "person", "confidence": 0.9, "bbox": [0, 0, 10, 10]},
            {"class_name": "sports ball", "confidence": 0.8, "bbox": [20, 20, 30, 30]},
        ],
        "count": 2,
    }


def fake_3d(**kwargs):
    output_path = str(Path(kwargs["output_dir"]) / "input_code.glb")
    Path(output_path).write_text("fake glb", encoding="utf-8")
    return {
        "success": True,
        "output_path": output_path,
        "format": kwargs["output_format"],
        "backend": kwargs["backend"],
        "object_count": len(kwargs["detections"]),
        "source": "fake test double",
    }


def fake_3d_failure(**kwargs):
    return {"success": False, "error": "3D failed"}


def registry_with(three_d_function):
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="detect_objects",
            description="fake detection for manifest wiring",
            function=fake_detect,
            parameters=DETECT_PARAMS,
            output_contract={"kind": "json", "validate": "detections list and count"},
            adapter="fake",
            fake_allowed=True,
        )
    )
    registry.register(
        Tool(
            name="convert_2d_to_3d_code",
            description="fake 3D adapter for manifest wiring",
            function=three_d_function,
            parameters=THREE_D_PARAMS,
            output_contract={"kind": "mesh", "validate": "non-empty mesh file"},
            adapter="fake",
            fake_allowed=True,
        )
    )
    return registry


class Detect3DManifestTests(unittest.TestCase):
    def test_detect_to_3d_manifest_passes_detections_to_mesh_step(self):
        with tempfile.TemporaryDirectory() as td:
            image = Path(td) / "input.png"
            Image.new("RGB", (64, 48), (255, 255, 255)).save(image)
            manifest = build_detect_3d_manifest(
                image,
                td,
                output_format="glb",
                backend="trimesh",
                test_mode=True,
            )
            execution = asyncio.run(execute_manifest(manifest, registry_with(fake_3d), td))
            self.assertTrue(execution["success"])
            self.assertEqual(len(execution["steps"]), 2)
            model_step = execution["steps"][1]
            self.assertEqual(model_step["status"], "succeeded")
            self.assertEqual(len(model_step["params"]["detections"]), 2)
            self.assertEqual(model_step["data"]["object_count"], 2)
            self.assertTrue(Path(execution["artifacts"]["model"]).exists())
            self.assertTrue((Path(td) / "detections.json").exists())

    def test_detect_to_3d_reference_requires_declared_dependency(self):
        with tempfile.TemporaryDirectory() as td:
            image = Path(td) / "input.png"
            Image.new("RGB", (64, 48), (255, 255, 255)).save(image)
            manifest = build_detect_3d_manifest(image, td, test_mode=True)
            manifest["steps"][1]["depends_on"] = []
            errors = validate_manifest(manifest, registry_with(fake_3d))
            self.assertTrue(any("does not depend on" in error for error in errors))

    def test_detect_to_3d_stops_and_keeps_detections_when_mesh_generation_fails(self):
        with tempfile.TemporaryDirectory() as td:
            image = Path(td) / "input.png"
            Image.new("RGB", (64, 48), (255, 255, 255)).save(image)
            manifest = build_detect_3d_manifest(image, td, test_mode=True)
            execution = asyncio.run(execute_manifest(manifest, registry_with(fake_3d_failure), td))
            self.assertFalse(execution["success"])
            self.assertEqual(len(execution["steps"]), 2)
            self.assertEqual(execution["steps"][1]["status"], "failed")
            self.assertTrue((Path(td) / "detections.json").exists())
            self.assertFalse((Path(td) / "input_code.glb").exists())
            self.assertTrue(any("3D failed" in error for error in execution["errors"]))


if __name__ == "__main__":
    unittest.main()
