"""Tests for the scutta code-based 3D backend."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from to3d.scutta import (  # noqa: E402
    _problems,
    build_pipe,
    convert_detections_to_3d,
    scutta_available,
)

DETECTIONS = [
    {"class_name": "chair", "confidence": 0.9, "bbox": [10, 20, 200, 120]},
    {"class_name": "bottle", "confidence": 0.8, "bbox": [100, 30, 140, 180]},
]


def test_build_pipe_uses_box_and_cylinder():
    pipe = build_pipe(DETECTIONS, image_width=512, image_height=512)
    assert "box(" in pipe
    assert "cyl(" in pipe
    assert pipe.count("| move(") == 2


def test_build_pipe_requires_detections():
    with pytest.raises(ValueError):
        build_pipe([])


def test_problems_flags_invalid_geometry():
    bad = {
        "watertight": False,
        "non_manifold_edges": 0,
        "non_manifold_verts": 0,
        "volume": 1.0,
        "degenerate_faces": 0,
    }
    assert _problems(bad)


def test_problems_accepts_clean_geometry():
    good = {
        "watertight": True,
        "non_manifold_edges": 0,
        "non_manifold_verts": 0,
        "volume": 1.0,
        "degenerate_faces": 0,
    }
    assert _problems(good) == []


def test_convert_end_to_end(tmp_path):
    if not scutta_available():
        pytest.skip("scutta CLI unavailable")

    result = convert_detections_to_3d(
        DETECTIONS,
        output_format="glb",
        output_dir=str(tmp_path),
        stem="t",
    )
    assert result["success"], result.get("error")
    assert Path(result["output_path"]).exists()
    assert result["watertight_parts"] == result["object_count"]
    assert result["volume"] > 0
    assert result.get("solid_path"), "expected an STL sidecar"
    assert Path(result["solid_path"]).exists()