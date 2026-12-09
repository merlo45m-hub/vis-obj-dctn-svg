"""Studio orchestration: plan, execute, and manifest a local build."""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .tools import Tool, ToolRegistry, ToolResult
from to3d.code_adapter import convert_2d_to_3d_code

logger = logging.getLogger(__name__)


class StudioOrchestrator:
    def __init__(self, config_path: Optional[Path] = None, tool_registry: Optional[ToolRegistry] = None, code_backend: str = "auto"):
        self.config = self._load_config(config_path)
        self.tool_registry = tool_registry or ToolRegistry()
        if tool_registry is None:
            self._setup_tools()
        self.code_backend = code_backend

    def _load_config(self, config_path: Optional[Path]) -> Dict[str, Any]:
        if config_path and Path(config_path).exists():
            with open(config_path, encoding="utf-8") as handle:
                return yaml.safe_load(handle) or {}
        return {}
    def _setup_tools(self) -> None:
        from detection import detect_objects
        from svg_gen import generate_svg
        from memory import store_memory

        def register(name: str, description: str, function, properties: Dict[str, Any], required: List[str], output_contract: Optional[Dict[str, Any]] = None, adapter: str = "production", fake_allowed: bool = False) -> None:
            self.tool_registry.register(Tool(
                name=name,
                description=description,
                function=function,
                parameters={"type": "object", "properties": properties, "required": required},
                output_contract=output_contract,
                adapter=adapter,
                fake_allowed=fake_allowed,
            ))

        register("detect_objects", "Detect objects in an image", detect_objects,
                {"image_path": {"type": "string"}, "confidence": {"type": "number", "default": 0.3}, "max_detections": {"type": "integer", "default": 10}},
                ["image_path"],
                {"kind": "json", "validate": "detections list and count"})
        register("generate_svg", "Generate SVG from a description or detected objects", generate_svg,
                {"prompt": {"type": "string"}, "style": {"type": "string", "enum": ["auto", "metal", "unlimited"], "default": "auto"}, "width": {"type": "integer", "default": 512}, "height": {"type": "integer", "default": 512}},
                ["prompt"],
                {"kind": "svg", "validate": "non-empty svg"})
        register("convert_2d_to_3d_code", "Build a code-based 3D mesh from detections", convert_2d_to_3d_code,
                {"input_path": {"type": "string"}, "detections": {"type": "array", "items": {"type": "object"}}, "output_format": {"type": "string", "enum": ["stl", "glb"], "default": "stl"}, "backend": {"type": "string", "enum": ["auto", "openscad", "trimesh"], "default": "auto"}, "width": {"type": "integer", "default": 512}, "height": {"type": "integer", "default": 512}, "output_dir": {"type": "string"}},
                ["input_path", "detections"],
                {"kind": "mesh", "validate": "non-empty mesh file"})
        register("store_memory", "Store a pipeline summary in local vector memory", store_memory,
                {"content": {"type": "string"}, "metadata": {"type": "object"}},
                ["content"],
                {"kind": "json", "validate": "entry_id"})

    @staticmethod
    def _image_size(image_path: str) -> tuple[int, int]:
        try:
            from PIL import Image
            with Image.open(image_path) as image:
                return int(image.width), int(image.height)
        except Exception:
            return 512, 512
    def _svg_prompt(self, prompt: Optional[str], detections: List[Dict[str, Any]]) -> str:
        parts = []
        if prompt:
            parts.append(f"User request: {prompt}")
        if detections:
            descriptions = [
                f"{det.get('class_name', 'object')} (confidence: {float(det.get('confidence', 0.0)):.2f}, bbox: {det.get('bbox')})"
                for det in detections
            ]
            parts.append("Detected objects: " + ", ".join(descriptions))
            parts.append("Create an SVG illustration showing these objects with accurate positions and proportions.")
        else:
            parts.append("No objects detected. Create an artistic SVG based on the user request.")
        return "\n".join(parts)

    async def _svg_to_png(self, image_path: str, workdir: Path) -> Path:
        source = Path(image_path)
        if source.suffix.lower() != ".svg":
            return source
        output = workdir / f"{source.stem}_input.png"
        try:
            import cairosvg
            cairosvg.svg2png(url=str(source), write_to=str(output), output_width=1024, output_height=1024)
            return output
        except Exception as exc:
            raise RuntimeError(f"SVG to PNG conversion failed: {exc}") from exc
    async def run(self, image_path: str, prompt: Optional[str] = None, enable_3d: bool = True, enable_memory: bool = True, output_format: str = "stl", backend: Optional[str] = None, output_dir: Optional[str] = None) -> Dict[str, Any]:
        task_id = uuid.uuid4().hex[:8]
        workdir = Path(output_dir) if output_dir else Path("output") / task_id
        workdir.mkdir(parents=True, exist_ok=True)
        steps: List[Dict[str, Any]] = []
        artifacts: Dict[str, Any] = {"workspace": str(workdir), "source_image": str(image_path)}
        errors: List[str] = []
        warnings: List[str] = []

        def finish() -> Dict[str, Any]:
            core_failures = any(
                error.startswith(("detect_objects:", "generate_svg:", "convert_2d_to_3d_code:"))
                for error in errors
            )
            manifest = {
                "success": not core_failures,
                "task_id": task_id,
                "steps": steps,
                "artifacts": artifacts,
                "errors": errors,
                "warnings": warnings,
            }
            manifest_path = workdir / "manifest.json"
            try:
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                artifacts["manifest_path"] = str(manifest_path)
            except Exception as exc:
                warnings.append(f"manifest write failed: {exc}")
            return manifest

        async def run_step(name: str, tool: str, arguments: Dict[str, Any]) -> ToolResult:
            started = time.perf_counter()
            result = await self.tool_registry.execute(tool, arguments)
            steps.append({
                "name": name,
                "status": "succeeded" if result.success else "failed",
                "duration_s": round(time.perf_counter() - started, 3),
                "data": result.data,
                "error": None if result.success else (result.error or "tool failed"),
            })
            return result
        try:
            working_image = await self._svg_to_png(image_path, workdir)
            artifacts["working_image"] = str(working_image)
            width, height = self._image_size(str(working_image))
            confidence = float(self.config.get("pipeline", {}).get("default_confidence", 0.3))
            max_detections = int(self.config.get("pipeline", {}).get("max_detections", 10))

            detect_result = await run_step("detect_objects", "detect_objects", {
                "image_path": str(working_image),
                "confidence": confidence,
                "max_detections": max_detections,
            })
            if not detect_result.success:
                errors.append(f"detect_objects: {detect_result.error}")
                return finish()
            detections = detect_result.data.get("detections", [])
            artifacts["detection_count"] = len(detections)

            svg_result = await run_step("generate_svg", "generate_svg", {
                "prompt": self._svg_prompt(prompt, detections),
                "style": "auto",
                "width": 512,
                "height": 512,
            })
            if not svg_result.success:
                errors.append(f"generate_svg: {svg_result.error}")
                return finish()
            svg_content = svg_result.data.get("svg", "")
            svg_path = workdir / f"{task_id}.svg"
            svg_path.write_text(svg_content, encoding="utf-8")
            artifacts["svg_path"] = str(svg_path)
            artifacts["svg_bytes"] = len(svg_content)
            if enable_3d:
                three_result = await run_step("convert_2d_to_3d_code", "convert_2d_to_3d_code", {
                    "input_path": str(working_image),
                    "detections": detections,
                    "output_format": output_format,
                    "backend": backend or self.code_backend,
                    "width": width,
                    "height": height,
                    "output_dir": str(workdir),
                })
                if three_result.success:
                    artifacts["model_3d"] = three_result.data.get("output_path")
                    artifacts["model_3d_format"] = three_result.data.get("format")
                    artifacts["model_3d_backend"] = three_result.data.get("backend")
                    artifacts["model_3d_source"] = three_result.data.get("source")
                    artifacts["model_3d_scad"] = three_result.data.get("scad_path")
                else:
                    errors.append(f"convert_2d_to_3d_code: {three_result.error}")
                    warnings.append("3D failed; the SVG artifact is still available.")

            if enable_memory:
                memory_result = await run_step("store_memory", "store_memory", {
                    "content": (
                        f"Studio task {task_id}: {prompt or 'image build'}. "
                        f"Source: {image_path}. Detections: {len(detections)}. "
                        f"SVG: {artifacts.get('svg_path')}. "
                        f"3D: {artifacts.get('model_3d') or 'not generated'}."
                    ),
                    "metadata": {
                        "task_id": task_id,
                        "source_image": str(image_path),
                        "working_image": str(working_image),
                        "detection_count": len(detections),
                        "svg_path": str(svg_path),
                        "model_3d": artifacts.get("model_3d"),
                    },
                })
                if memory_result.success:
                    artifacts["memory_entry_id"] = memory_result.data.get("entry_id")
                else:
                    warnings.append(f"store_memory: {memory_result.error}")

            return finish()
        except Exception as exc:
            logger.exception("Studio pipeline failed")
            errors.append(f"studio: {exc}")
            return finish()