"""OpenCV contour detection: real model-free lower-fidelity fallback."""

from __future__ import annotations

from typing import Any, Dict, List

import cv2


async def detect_objects_contours(
    image_path: str,
    confidence: float = 0.3,
    max_detections: int = 10,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Find generic object-like contours with OpenCV.

    This is a local, model-free fallback with a clear capability boundary: it
    returns bounding boxes labeled ``object``, not semantic COCO classes. It is
    useful when the primary detector is unavailable, but its boxes can include
    false positives and may miss small/far objects. The execution record must
    show that this engine was used as a fallback.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        return {"success": False, "error": f"Could not read image: {image_path}"}

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_area = float(image.shape[0] * image.shape[1])
    detections: List[Dict[str, Any]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area <= 0:
            continue
        fraction = area / total_area
        if fraction < 0.002 or fraction > 0.85:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 8 or h < 8:
            continue
        aspect = w / max(h, 1)
        if aspect < 0.15 or aspect > 7.0:
            continue
        score = min(0.75, 0.35 + fraction * 20.0)
        if score < confidence:
            continue
        detections.append(
            {
                "class_id": -1,
                "class_name": "object",
                "confidence": score,
                "bbox": [float(x), float(y), float(x + w), float(y + h)],
            }
        )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    detections = detections[:max_detections]
    return {
        "success": True,
        "detections": detections,
        "count": len(detections),
        "image_path": str(image_path),
        "backend": "contour_objects",
        "note": "generic contour boxes; no semantic classes",
    }
