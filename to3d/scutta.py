"""
Code-based 2D-to-3D via Sculta (pure-Rust CSG, ~1.7 MB, no GPU).

Builds a Sculta-Pipe from detections, exports a mesh with strict watertight
checks, and refuses to return a result that is not manifold. This is the
local/phone path: it replaces the TripoSplat stub with a real artifact and
needs no model weights.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ELONGATED_KEYS = (
    "bottle", "cup", "glass", "vase", "person", "human", "pillow",
    "tower", "flag", "umbrella",
)

SUPPORTED_FORMATS = ("glb", "gltf", "obj", "stl", "3mf", "step")


def _base_cmd() -> Optional[List[str]]:
    """Return a command prefix that runs the scutta CLI, or None."""
    env_bin = os.environ.get("SCUTA_BIN")
    if env_bin:
        return [env_bin] if Path(env_bin).exists() else None
    which = shutil.which("scutta")
    if which:
        return [which]
    # npm package is sculta-3d (not scutta-3d)
    return ["npx", "-y", "sculta-3d"]


def scutta_available() -> bool:
    """True when a scutta CLI can be invoked."""
    try:
        cmd = _base_cmd()
        if not cmd:
            return False
        result = subprocess.run(cmd + ["--version"], capture_output=True, text=True, timeout=60)
        return result.returncode == 0
    except Exception:
        return False


def _bbox(det: Dict[str, Any]) -> tuple[float, float, float, float]:
    bbox = det.get("bbox") or [0.0, 0.0, 0.0, 0.0]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return x1, y1, max(x1, x2), max(y1, y2)


def build_pipe(
    detections: List[Dict[str, Any]],
    image_width: int = 512,
    image_height: int = 512,
    base_width: float = 100.0,
    base_height: float = 60.0,
) -> str:
    """Render detections as a Sculta-Pipe scene (boxes, cylinders for tall objects)."""
    if not detections:
        raise ValueError("No detections; the code-based 3D path needs at least one detected region")

    lines: List[str] = []
    for index, det in enumerate(detections):
        label = str(det.get("class_name", "object"))
        x1, y1, x2, y2 = _bbox(det)
        width = max(1.0, (x2 - x1) / max(1, image_width) * base_width)
        height = max(1.0, (y2 - y1) / max(1, image_height) * base_height)
        depth = max(1.0, min(width, height) * 0.45)
        cx = (x1 + x2) / 2.0 / max(1, image_width) * base_width
        cy = (y1 + y2) / 2.0 / max(1, image_height) * base_height
        name = f"o{index}"

        if any(key in label.lower() for key in ELONGATED_KEYS):
            radius = max(0.5, min(width, height) * 0.25)
            shape = f"cyl(r={radius:.2f}, h={height:.2f})"
        else:
            shape = f"box({width:.2f}, {depth:.2f}, {height:.2f})"

        lines.append(f"{name} = {shape} | move({cx:.2f}, {cy:.2f}, 0)")

    return "\n".join(lines) + "\n"


def _problems(part: Dict[str, Any]) -> List[str]:
    issues: List[str] = []
    if not part.get("watertight"):
        issues.append("not watertight")
    if int(part.get("non_manifold_edges") or 0) > 0:
        issues.append(f"{part['non_manifold_edges']} non-manifold edges")
    if int(part.get("non_manifold_verts") or 0) > 0:
        issues.append(f"{part['non_manifold_verts']} non-manifold vertices")
    if float(part.get("volume") or 0.0) <= 0.0:
        issues.append("non-positive volume")
    if int(part.get("degenerate_faces") or 0) > 0:
        issues.append(f"{part['degenerate_faces']} degenerate faces")
    return issues


def export_scene(
    pipe: str,
    output_path: str,
    timeout: int = 120,
) -> Dict[str, Any]:
    """Run scutta on a pipe and export output_path. Returns metrics on success."""
    started = time.time()
    cmd = _base_cmd()
    if not cmd:
        return {"success": False, "error": "scutta not found; set SCUTA_BIN or install scutta-3d"}

    script_path = str(Path(output_path).with_suffix(".sculta"))
    Path(script_path).write_text(pipe, encoding="utf-8")

    try:
        result = subprocess.run(
            cmd + ["eval", "--scene", "--strict", "--json", "--out", str(output_path), script_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"success": False, "error": f"scutta timed out after {timeout}s"}

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "scutta failed").strip()
        return {"success": False, "error": f"scutta exited {result.returncode}: {detail[-800:]}", "script": script_path}

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"success": False, "error": f"scutta returned non-JSON output: {result.stdout[:400]}", "script": script_path}

    if not data.get("ok"):
        return {"success": False, "error": "scutta reported failure", "script": script_path}

    parts = data.get("parts") or {}
    if not parts:
        return {"success": False, "error": "scutta produced no parts", "script": script_path}

    bad = [f"{name}: {_issues}" for name, part in parts.items() if (_issues := _problems(part))]
    if bad:
        return {
            "success": False,
            "error": "scutta geometry failed strict checks: " + "; ".join(bad),
            "script": script_path,
        }

    artifact = Path(output_path)
    if not artifact.exists() or artifact.stat().st_size == 0:
        return {"success": False, "error": "scutta produced no mesh file", "script": script_path}

    result = {
        "success": True,
        "output_path": str(artifact),
        "format": artifact.suffix.lstrip(".").lower(),
        "backend": "scutta",
        "object_count": len(parts),
        "watertight_parts": sum(1 for p in parts.values() if p.get("watertight")),
        "volume": round(sum(float(p.get("volume") or 0.0) for p in parts.values()), 6),
        "script": script_path,
        "elapsed_ms": round((time.time() - started) * 1000, 1),
    }

    # glTF splits vertices by normal, so external watertight checks can read the
    # GLB as open even though the kernel reports a closed manifold. Emit an
    # unwrapped STL sidecar as the printable/checkable solid.
    if artifact.suffix.lower() == ".glb":
        stl_path = artifact.with_suffix(".stl")
        stl = export_scene(pipe, str(stl_path), timeout=timeout)
        if stl.get("success"):
            result["solid_path"] = stl["output_path"]
        else:
            result["warning"] = f"GLB ok but STL sidecar failed: {stl.get('error')}"

    return result


def convert_detections_to_3d(
    detections: List[Dict[str, Any]],
    output_format: str = "glb",
    output_dir: str = "output/3d",
    image_size: tuple[int, int] = (512, 512),
    stem: str = "object",
) -> Dict[str, Any]:
    """Convert detections to a validated mesh with the scutta backend."""
    output_format = output_format.lower().lstrip(".")
    if output_format not in SUPPORTED_FORMATS:
        return {
            "success": False,
            "error": f"unsupported format '{output_format}' for scutta; use one of {', '.join(SUPPORTED_FORMATS)}",
        }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"{stem}_scutta.{output_format}"

    try:
        pipe = build_pipe(detections, image_width=image_size[0], image_height=image_size[1])
    except ValueError as exc:
        return {"success": False, "error": str(exc)}

    return export_scene(pipe, str(output_path))