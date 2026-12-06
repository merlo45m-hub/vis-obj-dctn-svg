"""
Object Detection Module
YOLOv10n ONNX implementation for fast, accurate object detection.
"""

from .detector import detect_objects, YOLOv10nDetector

__all__ = ["detect_objects", "YOLOv10nDetector"]