"""Object Detection Module
YOLOv10n ONNX implementation plus an OpenCV contour fallback.
"""

from .detector import detect_objects, YOLOv10nDetector
from .contours import detect_objects_contours

__all__ = ["detect_objects", "detect_objects_contours", "YOLOv10nDetector"]
