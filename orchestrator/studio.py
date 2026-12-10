"""Studio orchestration: plan, execute, and manifest a local build."""

from __future__ import annotations

import html
import json
import logging
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .tools import Tool, ToolRegistry, ToolResult
from to3d.code_adapter import convert_2d_to_3d_code

logger = logging.getLogger(__name__)


class StudioOrchestrator:
    def __init__(self, config_path: Optional[Path] = None, tool_registry: Optional[ToolRegistry] = None, code_backend: str = "auto", local_model_url: str = "http://10.9.0.2:8080/v1/chat/completions", planner_provider: Optional[str] = None, cloud_model_url: Optional[str] = None, cloud_model_key: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.tool_registry = tool_registry or ToolRegistry()
        if tool_registry is None:
            self._setup_tools()
        self.code_backend = code_backend
        self.local_model_url = local_model_url
        self.planner_provider = planner_provider
        self.cloud_model_url = cloud_model_url
        self.cloud_model_key = cloud_model_key
        self._active_workdir: Optional[str] = None

    def _load_config(self, config_path: Optional[Path]) -> Dict[str, Any]:
        if config_path and Path(config_path).exists():
            with open(config_path, encoding="utf-8") as handle:
                return yaml.safe_load(handle) or {}
        return {}

    async def _plan_request(self, url: str, key: Optional[str], label: str, prompt: Optional[str], detections: List[Dict[str, Any]], output_format: str) -> Dict[str, Any]:
        system = (
            "You are a strict studio planner. Return only a JSON object with keys "
            "route, svg_prompt, output_format, reason. route is detect_3d or describe. "
            "output_format is stl or glb. Do not use markdown or code fences."
        )
        user = (
            f"User request: {prompt or '(none)'}. "
            f"Detections: {json.dumps(detections)}. "
            "Choose detect_3d when the user asks for a 3D model or build artifact; "
            "otherwise describe. Prefer detect_3d for a build request. "
            f"Default output format: {output_format}."
        )
        payload = {
            "model": "planner",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 1024,
        }
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.load(response)
            content = body["choices"][0]["message"]["content"]
            text = content.strip()
            if text.startswith("```"):
                parts = text.split("```")
                if len(parts) >= 3:
                    text = parts[1]
            start = text.find("{")
            if start < 0:
                raise ValueError("no JSON object in model response")
            plan, _ = json.JSONDecoder().raw_decode(text[start:])
            if plan.get("route") not in ("detect_3d", "describe"):
                raise ValueError(f"unsupported route: {plan.get('route')!r}")
            if plan["route"] == "detect_3d":
                if plan.get("output_format") not in ("stl", "glb"):
                    raise ValueError(f"unsupported output_format: {plan.get('output_format')!r}")
                plan.setdefault("svg_prompt", self._svg_prompt(prompt, detections))
            else:
                plan.setdefault("svg_prompt", prompt or "")
            return {"success": True, "plan": plan, "raw": content}
        except Exception as exc:
            return {"success": False, "error": f"{label}: {exc}"}

    def _setup_tools(self) -> None:
        from detection import detect_objects
        from svg_gen import generate_svg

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

        async def log_project(content: str, metadata: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
            workdir = Path(self._active_workdir) if self._active_workdir else Path("output")
            workdir.mkdir(parents=True, exist_ok=True)
            path = workdir / "project.jsonl"
            entry_id = uuid.uuid4().hex[:8]
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "entry_id": entry_id,
                    "content": content,
                    "metadata": metadata or {},
                    "timestamp": time.time(),
                }, ensure_ascii=False) + "\n")
            return {"success": True, "entry_id": entry_id, "path": str(path)}

        register("log_project", "Append a project log entry to the workspace", log_project,
                {"content": {"type": "string"}, "metadata": {"type": "object"}},
                ["content"],
                {"kind": "json", "validate": "entry_id"})

        async def local_model(prompt: str, detections: List[Dict[str, Any]], output_format: str = "glb", **kwargs) -> Dict[str, Any]:
            return await self._plan_request(self.local_model_url, None, "local_model", prompt, detections, output_format)

        async def cloud_model(prompt: str, detections: List[Dict[str, Any]], output_format: str = "glb", **kwargs) -> Dict[str, Any]:
            if not self.cloud_model_url:
                return {"success": False, "error": "cloud_model: no cloud model URL configured"}
            return await self._plan_request(self.cloud_model_url, self.cloud_model_key, "cloud_model", prompt, detections, output_format)

        register("local_model", "Plan a studio route using the local phone model", local_model,
                {"prompt": {"type": "string"},
                 "detections": {"type": "array", "items": {"type": "object"}},
                 "output_format": {"type": "string", "enum": ["stl", "glb"], "default": "glb"}},
                ["prompt"],
                {"kind": "json", "validate": "plan"})

        register("cloud_model", "Plan a studio route using a configured cloud model", cloud_model,
                {"prompt": {"type": "string"},
                 "detections": {"type": "array", "items": {"type": "object"}},
                 "output_format": {"type": "string", "enum": ["stl", "glb"], "default": "glb"}},
                ["prompt"],
                {"kind": "json", "validate": "plan"})

        register("detect_objects", "Detect objects in an image", detect_objects,
                {"image_path": {"type": "string"}, "confidence": {"type": "number", "default": 0.3}, "max_detections": {"type": "integer", "default": 10}},
                ["image_path"],
                {"kind": "json", "validate": "detections list and count"})
        register("generate_svg", "Generate SVG from a description or detected objects", generate_svg,
                {"prompt": {"type": "string"}, "style": {"type": "string", "enum": ["auto", "metal", "unlimited"], "default": "auto"}, "width": {"type": "integer", "default": 512}, "height": {"type": "integer", "default": 512},
                 "detections": {"type": "array", "items": {"type": "object"}},
                 "source_width": {"type": "number", "default": 512},
                 "source_height": {"type": "number", "default": 512}},
                ["prompt"],
                {"kind": "svg", "validate": "non-empty svg"})
        register("convert_2d_to_3d_code", "Build a code-based 3D mesh from detections", convert_2d_to_3d_code,
                {"input_path": {"type": "string"}, "detections": {"type": "array", "items": {"type": "object"}}, "output_format": {"type": "string", "enum": ["stl", "glb"], "default": "stl"}, "backend": {"type": "string", "enum": ["auto", "openscad", "trimesh"], "default": "auto"}, "width": {"type": "integer", "default": 512}, "height": {"type": "integer", "default": 512}, "output_dir": {"type": "string"}},
                ["input_path", "detections"],
                {"kind": "mesh", "validate": "non-empty mesh file"})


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
    @staticmethod
    def _render_preview(
        task_id: str,
        prompt: Optional[str],
        detections: List[Dict[str, Any]],
        artifacts: Dict[str, Any],
        steps: List[Dict[str, Any]],
        errors: List[str],
        warnings: List[str],
    ) -> str:
        def esc(value: Any) -> str:
            return html.escape(str(value), quote=True)

        svg_name = Path(artifacts["svg_path"]).name
        model_name = Path(artifacts["model_3d"]).name if artifacts.get("model_3d") else ""
        log_name = Path(artifacts["project_log"]).name if artifacts.get("project_log") else ""
        step_rows = "\n".join(
            f"<tr><td>{esc(step.get('name'))}</td><td>{esc(step.get('status'))}</td>"
            f"<td>{float(step.get('duration_s', 0)):.3f}s</td></tr>"
            for step in steps
        )
        artifact_rows = "\n".join(
            f"<li><code>{esc(key)}</code>: {esc(value)}</li>"
            for key, value in artifacts.items()
            if isinstance(value, (str, int, float))
            and key not in ("workspace", "source_image", "working_image")
        )
        notices = ""
        if errors:
            notices += "<h2>Errors</h2><ul>" + "".join(f"<li>{esc(error)}</li>" for error in errors) + "</ul>"
        if warnings:
            notices += "<h2>Warnings</h2><ul>" + "".join(f"<li>{esc(warning)}</li>" for warning in warnings) + "</ul>"
        model_link = f'<p><a href="{esc(model_name)}">Open/download 3D model</a></p>' if model_name else ""
        log_link = f'<p><a href="{esc(log_name)}">Open project log</a></p>' if log_name else ""
        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Studio {esc(task_id)}</title>
<style>
body{{font-family:system-ui,Segoe UI,sans-serif;margin:0;background:#f7f4ee;color:#202426}}
main{{max-width:960px;margin:0 auto;padding:24px}}
h1{{font-size:1.4rem}}h2{{font-size:1.1rem;margin-top:24px}}
img{{max-width:100%;height:auto;border:1px solid #cfc7b8;background:#fff}}
table{{width:100%;border-collapse:collapse;margin:12px 0}}
td,th{{border:1px solid #cfc7b8;padding:6px 8px;text-align:left;vertical-align:top}}
code{{word-break:break-all}}.muted{{color:#5d5952}}a{{color:#1f5f8b}}
</style></head><body><main>
<h1>Studio {esc(task_id)} — {'SUCCESS' if not errors else 'WITH ERRORS'}</h1>
<p class="muted">Prompt: {esc(prompt or '(none)')}</p>
<p>Detections: {len(detections)} · SVG generator: {esc(artifacts.get('svg_generator', 'template'))}{' (template fallback)' if artifacts.get('svg_fallback') else ''} · Model route: {esc(artifacts.get('model_route', 'deterministic'))} · Provider: {esc(artifacts.get('model_provider', 'deterministic'))}{' · Failover: ' + esc(artifacts['failover']['to']) if artifacts.get('failover') else ''}</p>
{notices}
<table><thead><tr><th>Step</th><th>Status</th><th>Time</th></tr></thead><tbody>
{step_rows}
</tbody></table>
<h2>SVG</h2>
<img src="{esc(svg_name)}" alt="Generated SVG">
<h2>Artifacts</h2>
<ul>{artifact_rows}</ul>
{model_link}{log_link}<p><a href="manifest.json">Open manifest</a></p>
</main></body></html>"""

    async def run(self, image_path: str, prompt: Optional[str] = None, enable_3d: bool = True, enable_memory: bool = True, output_format: str = "stl", backend: Optional[str] = None, output_dir: Optional[str] = None, use_local_model: bool = False, provider: Optional[str] = None, session_id: Optional[str] = None, resume: bool = False, fallback_local: bool = True) -> Dict[str, Any]:
        base = Path(output_dir) if output_dir else Path("output")
        if session_id:
            workdir = base / session_id
            if resume and (workdir / "session.json").exists():
                session = json.loads((workdir / "session.json").read_text(encoding="utf-8"))
                task_id = session.get("task_id", session_id)
                steps = session.get("steps", [])
                artifacts = session.get("artifacts", {})
                detections = session.get("detections", [])
                plan = session.get("model_plan")
                svg_prompt = session.get("svg_prompt")
                output_format = session.get("output_format") or output_format
                completed = set(session.get("completed_steps", []))
                session_provider = session.get("provider")
                session_use_local = bool(session.get("use_local_model", False))
                if session.get("status") == "success":
                    return {
                        "success": True,
                        "task_id": task_id,
                        "session_id": session_id,
                        "resumed": True,
                        "steps": steps,
                        "artifacts": artifacts,
                        "errors": session.get("errors", []),
                        "warnings": session.get("warnings", []),
                    }
            else:
                task_id = session_id
                steps = []
                artifacts = {"workspace": str(workdir), "source_image": str(image_path)}
                detections = []
                plan = None
                svg_prompt = None
                completed = set()
                session_provider = None
                session_use_local = False
        else:
            task_id = uuid.uuid4().hex[:8]
            workdir = Path(output_dir) if output_dir else base / task_id
            steps = []
            artifacts = {"workspace": str(workdir), "source_image": str(image_path)}
            detections = []
            plan = None
            svg_prompt = None
            completed = set()
            session_provider = None
            session_use_local = False
        workdir.mkdir(parents=True, exist_ok=True)
        self._active_workdir = str(workdir)
        errors: List[str] = []
        warnings: List[str] = []
        if provider is None and self.planner_provider in ("local", "cloud"):
            provider = self.planner_provider
        if provider in (None, "none"):
            provider = "local" if use_local_model else ("cloud" if session_provider == "cloud" else "none")
        if provider == "local":
            use_local_model = True
        if provider == "cloud":
            use_local_model = False
        effective_provider = provider if provider in ("local", "cloud") else ("local" if use_local_model else "none")
        if resume and session_provider and provider in (None, "none") and not use_local_model:
            effective_provider = session_provider
        session_label = session_id or task_id

        def finish() -> Dict[str, Any]:
            core_failures = any(
                error.startswith(("local_model:", "cloud_model:", "planner:", "detect_objects:", "generate_svg:", "convert_2d_to_3d_code:"))
                for error in errors
            )
            if artifacts.get("svg_path"):
                preview_path = workdir / "preview.html"
                artifacts["preview_path"] = str(preview_path)
                preview_path.write_text(
                    self._render_preview(task_id, prompt, detections, artifacts, steps, errors, warnings),
                    encoding="utf-8",
                )
            manifest = {
                "success": not core_failures,
                "task_id": task_id,
                "session_id": session_label,
                "resumed": resume,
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
            session_path = workdir / "session.json"
            artifacts["session_path"] = str(session_path)
            session = {
                "task_id": task_id,
                "session_id": session_label,
                "prompt": prompt,
                "image_path": str(image_path),
                "provider": effective_provider,
                "use_local_model": use_local_model,
                "detections": detections,
                "model_plan": plan,
                "svg_prompt": svg_prompt,
                "output_format": output_format,
                "completed_steps": [step.get("name") for step in steps if step.get("status") == "succeeded"],
                "steps": steps,
                "artifacts": artifacts,
                "errors": errors,
                "warnings": warnings,
                "status": "success" if not core_failures else "failed",
                "updated_at": time.time(),
            }
            try:
                session_path.write_text(json.dumps(session, indent=2, default=str), encoding="utf-8")
            except Exception as exc:
                warnings.append(f"session write failed: {exc}")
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

            if "detect_objects" not in completed:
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
                completed.add("detect_objects")

            svg_prompt = svg_prompt or self._svg_prompt(prompt, detections)
            plan_step = None
            if effective_provider == "local":
                plan_step = "local_model"
            elif effective_provider == "cloud":
                plan_step = "cloud_model"
            if plan_step and plan_step not in completed:
                if effective_provider == "cloud":
                    cloud_result = await run_step("cloud_model", "cloud_model", {
                        "prompt": prompt or "",
                        "detections": detections,
                        "output_format": output_format,
                    })
                    if cloud_result.success:
                        plan = cloud_result.data.get("plan") or {}
                        artifacts["model_provider"] = "cloud"
                        completed.add("cloud_model")
                    else:
                        if not fallback_local:
                            errors.append(f"cloud_model: {cloud_result.error}")
                            return finish()
                        warnings.append(f"cloud_model failed: {cloud_result.error}; falling back to local_model")
                        local_result = await run_step("local_model", "local_model", {
                            "prompt": prompt or "",
                            "detections": detections,
                            "output_format": output_format,
                        })
                        if not local_result.success:
                            errors.append(f"cloud_model: {cloud_result.error}")
                            errors.append(f"local_model: {local_result.error}")
                            return finish()
                        plan = local_result.data.get("plan") or {}
                        artifacts["model_provider"] = "local"
                        artifacts["failover"] = {"from": "cloud", "to": "local", "reason": cloud_result.error}
                        effective_provider = "local"
                        completed.add("local_model")
                else:
                    local_result = await run_step("local_model", "local_model", {
                        "prompt": prompt or "",
                        "detections": detections,
                        "output_format": output_format,
                    })
                    if not local_result.success:
                        errors.append(f"local_model: {local_result.error}")
                        return finish()
                    plan = local_result.data.get("plan") or {}
                    artifacts["model_provider"] = "local"
                    completed.add("local_model")
                if not plan:
                    errors.append("planner: empty plan")
                    return finish()
                artifacts["model_plan"] = plan
                artifacts["model_route"] = plan.get("route")
                if plan.get("route") != "detect_3d":
                    errors.append(f"planner: route {plan.get('route')!r} is not supported by this slice")
                    return finish()
                svg_prompt = plan.get("svg_prompt") or svg_prompt
                output_format = plan.get("output_format") or output_format
            elif plan_step and plan_step in completed:
                if not plan:
                    errors.append(f"planner: completed {plan_step} has no saved plan")
                    return finish()
                artifacts["model_plan"] = plan
                artifacts["model_route"] = plan.get("route")
                if plan.get("route") != "detect_3d":
                    errors.append(f"planner: route {plan.get('route')!r} is not supported by this slice")
                    return finish()
                svg_prompt = plan.get("svg_prompt") or svg_prompt
                output_format = plan.get("output_format") or output_format

            if "generate_svg" not in completed:
                svg_result = await run_step("generate_svg", "generate_svg", {
                    "prompt": svg_prompt,
                    "style": "auto",
                    "width": 512,
                    "height": 512,
                    "detections": detections,
                    "source_width": width,
                    "source_height": height,
                })
                if not svg_result.success:
                    errors.append(f"generate_svg: {svg_result.error}")
                    return finish()
                svg_content = svg_result.data.get("svg", "")
                svg_path = workdir / f"{task_id}.svg"
                svg_path.write_text(svg_content, encoding="utf-8")
                artifacts["svg_path"] = str(svg_path)
                artifacts["svg_bytes"] = len(svg_content)
                artifacts["svg_generator"] = svg_result.data.get("generator")
                artifacts["svg_fallback"] = bool(svg_result.data.get("fallback"))
                completed.add("generate_svg")
            elif not artifacts.get("svg_path"):
                errors.append("generate_svg: completed step has no saved SVG")
                return finish()
            if enable_3d and "convert_2d_to_3d_code" not in completed:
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
                    completed.add("convert_2d_to_3d_code")
                else:
                    errors.append(f"convert_2d_to_3d_code: {three_result.error}")
                    warnings.append("3D failed; the SVG artifact is still available.")
            elif enable_3d and "convert_2d_to_3d_code" in completed:
                if not artifacts.get("model_3d"):
                    warnings.append("convert_2d_to_3d_code: completed step has no saved 3D artifact")

            if enable_memory and "log_project" not in completed:
                log_result = await run_step("log_project", "log_project", {
                    "content": (
                        f"Studio task {task_id}: {prompt or 'image build'}. "
                        f"Source: {image_path}. Detections: {len(detections)}. "
                        f"SVG: {artifacts.get('svg_path')} ({artifacts.get('svg_generator', 'template')})."
                        f"3D: {artifacts.get('model_3d') or 'not generated'}."
                    ),
                    "metadata": {
                        "task_id": task_id,
                        "source_image": str(image_path),
                        "working_image": str(working_image),
                        "detection_count": len(detections),
                        "svg_path": str(svg_path),
                        "model_3d": artifacts.get("model_3d"),
                        "svg_generator": artifacts.get("svg_generator"),
                        "model_route": artifacts.get("model_route"),
                        "model_plan": artifacts.get("model_plan"),
                    },
                })
                if log_result.success:
                    artifacts["log_entry_id"] = log_result.data.get("entry_id")
                    artifacts["project_log"] = str(workdir / "project.jsonl")
                    completed.add("log_project")
                else:
                    warnings.append(f"log_project: {log_result.error}")

            return finish()
        except Exception as exc:
            logger.exception("Studio pipeline failed")
            errors.append(f"studio: {exc}")
            return finish()