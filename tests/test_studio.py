import asyncio
import tempfile
import unittest
from pathlib import Path

from orchestrator.studio import StudioOrchestrator
from orchestrator.tools import Tool, ToolRegistry


async def default_detect(image_path, confidence=0.3, max_detections=10, **kwargs):
    return {
        "success": True,
        "detections": [
            {"class_name": "bottle", "confidence": 0.9, "bbox": [20, 20, 120, 220]},
            {"class_name": "person", "confidence": 0.8, "bbox": [150, 40, 260, 300]},
        ],
        "count": 2,
    }


async def default_svg(prompt, style="auto", width=512, height=512, **kwargs):
    return {"success": True, "svg": "<svg></svg>"}


async def default_three(input_path, detections, output_format="stl", backend="auto", width=512, height=512, output_dir=None, **kwargs):
    path = Path(output_dir or "output") / "test.stl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("solid test\n", encoding="utf-8")
    return {"success": True, "output_path": str(path), "format": output_format, "backend": "test", "object_count": len(detections)}


async def default_memory(content, metadata=None, **kwargs):
    return {"success": True, "entry_id": "mem_1"}

def make_registry(detect=None, svg=None, three=None, memory=None):
    registry = ToolRegistry()

    def add(name, function, required, properties, output_contract):
        registry.register(Tool(
            name=name,
            description=name,
            function=function,
            parameters={"type": "object", "properties": properties, "required": list(required)},
            output_contract=output_contract,
            adapter="fake",
            fake_allowed=True,
        ))

    add(
        "detect_objects",
        detect or default_detect,
        ["image_path"],
        {"image_path": {"type": "string"}, "confidence": {"type": "number"}, "max_detections": {"type": "integer"}},
        {"kind": "json", "validate": "detections list and count"},
    )
    add(
        "generate_svg",
        svg or default_svg,
        ["prompt"],
        {"prompt": {"type": "string"}, "style": {"type": "string"}, "width": {"type": "integer"}, "height": {"type": "integer"}},
        {"kind": "svg", "validate": "non-empty svg"},
    )
    add(
        "convert_2d_to_3d_code",
        three or default_three,
        ["input_path", "detections"],
        {
            "input_path": {"type": "string"},
            "detections": {"type": "array", "items": {"type": "object"}},
            "output_format": {"type": "string"},
            "backend": {"type": "string"},
            "width": {"type": "integer"},
            "height": {"type": "integer"},
            "output_dir": {"type": "string"},
        },
        {"kind": "mesh", "validate": "non-empty mesh file"},
    )
    add(
        "store_memory",
        memory or default_memory,
        ["content"],
        {"content": {"type": "string"}, "metadata": {"type": "object"}},
        {"kind": "json", "validate": "entry_id"},
    )
    return registry


class StudioOrchestratorTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.input = Path(self.tempdir.name) / "input.png"
        self.input.write_bytes(b"not a real png but the stub only checks existence")

    def test_success_manifest(self):
        orchestrator = StudioOrchestrator(tool_registry=make_registry())
        manifest = asyncio.run(orchestrator.run(
            str(self.input),
            prompt="test",
            enable_3d=True,
            enable_memory=True,
            output_format="stl",
            backend="test",
            output_dir=str(Path(self.tempdir.name) / "out"),
        ))
        self.assertTrue(manifest["success"])
        self.assertEqual(manifest["artifacts"]["detection_count"], 2)
        self.assertTrue(Path(manifest["artifacts"]["svg_path"]).exists())
        self.assertTrue(Path(manifest["artifacts"]["model_3d"]).exists())
        self.assertTrue(Path(manifest["artifacts"]["manifest_path"]).exists())
        self.assertEqual(
            [step["name"] for step in manifest["steps"]],
            ["detect_objects", "generate_svg", "convert_2d_to_3d_code", "store_memory"],
        )

    def test_3d_failure_keeps_svg(self):
        async def fail_three(**kwargs):
            return {"success": False, "error": "no trimesh"}

        orchestrator = StudioOrchestrator(tool_registry=make_registry(three=fail_three))
        manifest = asyncio.run(orchestrator.run(
            str(self.input),
            enable_3d=True,
            enable_memory=False,
            output_dir=str(Path(self.tempdir.name) / "out3"),
        ))
        self.assertFalse(manifest["success"])
        self.assertTrue(any(error.startswith("convert_2d_to_3d_code:") for error in manifest["errors"]))
        self.assertTrue(manifest["artifacts"].get("svg_path"))
        self.assertFalse(manifest["artifacts"].get("model_3d"))
        self.assertTrue(any("3D failed" in warning for warning in manifest["warnings"]))

    def test_memory_failure_is_warning(self):
        async def fail_memory(**kwargs):
            return {"success": False, "error": "memory down"}

        orchestrator = StudioOrchestrator(tool_registry=make_registry(memory=fail_memory))
        manifest = asyncio.run(orchestrator.run(
            str(self.input),
            enable_3d=False,
            enable_memory=True,
            output_dir=str(Path(self.tempdir.name) / "out4"),
        ))
        self.assertTrue(manifest["success"])
        self.assertTrue(any("store_memory" in warning for warning in manifest["warnings"]))
        self.assertFalse(manifest["artifacts"].get("model_3d"))

    def test_openscad_code_and_trimesh_export(self):
        from to3d.code_adapter import convert_2d_to_3d_code, generate_openscad_code

        detections = [
            {"class_name": "bottle", "confidence": 0.9, "bbox": [20, 20, 120, 220]},
            {"class_name": "person", "confidence": 0.8, "bbox": [150, 40, 260, 300]},
        ]
        code = generate_openscad_code(detections, 512, 512)
        self.assertIn("cylinder", code)
        self.assertIn("bottle", code)
        out_dir = Path(self.tempdir.name) / "mesh"
        result = convert_2d_to_3d_code(
            str(self.input),
            detections,
            output_format="stl",
            backend="trimesh",
            width=512,
            height=512,
            output_dir=str(out_dir),
        )
        self.assertTrue(result["success"], result)
        self.assertTrue(Path(result["output_path"]).exists())
        self.assertTrue(Path(result["scad_path"]).exists())
        self.assertEqual(result["backend"], "trimesh_primitives")


if __name__ == "__main__":
    unittest.main()