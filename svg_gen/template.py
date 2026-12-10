"""Deterministic SVG template generator.

This is a real, local fallback for the studio when the optional SVG GGUF
models or llama.cpp are unavailable. It produces a valid SVG from the prompt
and detected boxes; it is not a neural SVG generator. The manifest records
which generator ran so the quality is never overstated.
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

PALETTES = {
    "auto": ["#9db8c9", "#d9b7a0", "#b7c9a8", "#c9b7d9", "#d9d1a0"],
    "metal": ["#a9b0b6", "#c8ccd0", "#8e979e", "#d4d7d9", "#7f888f"],
    "unlimited": ["#c9a7bd", "#a7c9b8", "#c9c2a7", "#a7b8c9", "#d9a7a7"],
}


def _bbox(det: Dict[str, Any]) -> tuple[float, float, float, float]:
    bbox = det.get("bbox") or [0.0, 0.0, 0.0, 0.0]
    x1, y1, x2, y2 = [float(v) for v in list(bbox)[:4]]
    return x1, y1, max(x1, x2), max(y1, y2)


def _mapped(box: tuple[float, float, float, float], source_w: float, source_h: float, width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    sx1 = max(0.0, min(float(width) - 1.0, x1 / max(1.0, source_w) * width))
    sy1 = max(0.0, min(float(height) - 1.0, y1 / max(1.0, source_h) * height))
    sx2 = max(1.0, min(float(width) - 1.0, x2 / max(1.0, source_w) * width))
    sy2 = max(1.0, min(float(height) - 1.0, y2 / max(1.0, source_h) * height))
    return sx1, sy1, max(sx1 + 4.0, sx2), max(sy1 + 4.0, sy2)


def _shape(
    index: int,
    det: Dict[str, Any],
    box: tuple[float, float, float, float],
    color: str,
) -> list[str]:
    x1, y1, x2, y2 = box
    w = max(4.0, x2 - x1)
    h = max(4.0, y2 - y1)
    label = str(det.get("class_name", "object"))
    confidence = float(det.get("confidence", 0.0) or 0.0)
    rx = max(2.0, min(w, h) * 0.18)
    lines = [
        f"  <g id='obj_{index}'>",
        f"    <title>{html.escape(label)} ({confidence:.2f})</title>",
        f'    <rect x="{x1:.1f}" y="{y1:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" fill="{color}" fill-opacity="0.78" stroke="#3f4548" stroke-width="2"/>',
    ]
    if w >= 28 and h >= 18:
        font_size = max(9.0, min(18.0, min(w, h) * 0.16))
        lines.append(
            f'    <text x="{x1 + max(4.0, w * 0.08):.1f}" '
            f'y="{y1 + max(14.0, h * 0.72):.1f}" '
            f'font-family="sans-serif" font-size="{font_size:.1f}" fill="#202426">'
            f"{html.escape(label[:24])}</text>"
        )
    lines.append("  </g>")
    return lines


def generate_template_svg(
    prompt: str,
    detections: Optional[List[Dict[str, Any]]] = None,
    width: int = 512,
    height: int = 512,
    style: str = "auto",
    source_width: float = 512,
    source_height: float = 512,
) -> Dict[str, Any]:
    """Build a deterministic, valid SVG from a prompt and detected boxes."""
    width = max(64, int(width))
    height = max(64, int(height))
    items = [item for item in (detections or []) if isinstance(item, dict)][:12]
    clean_prompt = (prompt or "").strip()
    title = clean_prompt.splitlines()[0][:160] if clean_prompt else "Local studio"
    palette = PALETTES.get(style, PALETTES["auto"])

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f"  <title>{html.escape(title)}</title>",
        "  <desc>Deterministic SVG generated from the prompt and detected objects.</desc>",
        f'  <rect width="{width}" height="{height}" fill="#f7f4ee"/>',
    ]

    for x in range(0, width + 1, 64):
        parts.append(f'  <line x1="{x}" y1="0" x2="{x}" y2="{height}" stroke="#e6dfd2" stroke-width="1"/>')
    for y in range(0, height + 1, 64):
        parts.append(f'  <line x1="0" y1="{y}" x2="{width}" y2="{y}" stroke="#e6dfd2" stroke-width="1"/>')

    if not items:
        cx, cy = width / 2.0, height / 2.0
        radius = max(18.0, min(width, height) * 0.22)
        parts.append(
            f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" fill="#d9e2e6" '
            f'stroke="#8fa3aa" stroke-width="3"/>'
        )
        parts.append(
            f'  <rect x="{width * 0.18:.1f}" y="{height * 0.68:.1f}" '
            f'width="{width * 0.64:.1f}" height="{height * 0.12:.1f}" rx="12" '
            f'fill="#c9d6cf" stroke="#7f948c" stroke-width="2"/>'
        )
        parts.append(
            f'  <text x="24" y="{height - 24}" font-family="sans-serif" font-size="16" '
            f'fill="#3b3a36">No objects detected. {html.escape(title[:120])}</text>'
        )
    else:
        for index, det in enumerate(items):
            box = _mapped(_bbox(det), source_width, source_height, width, height)
            color = palette[index % len(palette)]
            parts.extend(_shape(index, det, box, color))
        parts.append(
            f'  <text x="24" y="{height - 24}" font-family="sans-serif" font-size="16" '
            f'fill="#3b3a36">{html.escape(title[:140])}</text>'
        )

    parts.append("</svg>")
    return {
        "success": True,
        "svg": "\n".join(parts) + "\n",
        "generator": "template",
        "fallback": True,
        "quality": 0.65,
        "object_count": len(items),
    }
