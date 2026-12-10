import asyncio
import xml.etree.ElementTree as ET

from svg_gen import generator as svg_generator
from svg_gen.template import generate_template_svg

DETECTIONS = [
    {"class_name": "bottle", "confidence": 0.91, "bbox": [20, 20, 120, 220]},
    {"class_name": "person", "confidence": 0.87, "bbox": [200, 100, 300, 400]},
]


def test_template_with_detections():
    result = generate_template_svg(
        "bottle and person",
        DETECTIONS,
        width=512,
        height=512,
        source_width=512,
        source_height=512,
    )
    assert result["success"] is True
    assert result["generator"] == "template"
    assert result["fallback"] is True
    assert result["object_count"] == 2
    assert "bottle" in result["svg"]
    assert "person" in result["svg"]
    ET.fromstring(result["svg"])


def test_template_without_detections():
    result = generate_template_svg("empty prompt", width=256, height=256)
    assert result["success"] is True
    assert result["object_count"] == 0
    assert "No objects detected" in result["svg"]
    ET.fromstring(result["svg"])


def test_generate_svg_falls_back_to_template(monkeypatch):
    monkeypatch.setattr(svg_generator, "LLAMA_CPP_AVAILABLE", False)
    result = asyncio.run(
        svg_generator.generate_svg(
            "bottle",
            style="auto",
            width=256,
            height=256,
            detections=DETECTIONS,
            source_width=512,
            source_height=512,
        )
    )
    assert result["success"] is True
    assert result["generator"] == "template"
    assert result["fallback"] is True
    assert "model_error" in result
    ET.fromstring(result["svg"])
