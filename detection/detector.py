"""
YOLOv10n Object Detector - ONNX Runtime implementation
Optimized for CPU inference on edge devices.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import cv2

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    ort = None

logger = logging.getLogger(__name__)

# COCO class names
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]


class YOLOv10nDetector:
    """YOLOv10n detector using ONNX Runtime."""

    def __init__(self, model_path: str, input_size: Tuple[int, int] = (640, 640),
                 confidence_threshold: float = 0.25, iou_threshold: float = 0.45,
                 device: str = "cpu", classes: int = 80):
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime not installed. Install with: pip install onnxruntime")

        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.classes = classes

        # Load model
        providers = self._get_providers(device)
        self.session = ort.InferenceSession(model_path, providers=providers)

        # Get input/output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        logger.info(f"Loaded YOLOv10n from {model_path} on {device}")

    def _get_providers(self, device: str) -> List[str]:
        """Get ONNX Runtime providers based on device."""
        if device == "cuda":
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device == "coreml":
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for YOLOv10n input."""
        h, w = image.shape[:2]
        target_h, target_w = self.input_size

        # Letterbox resize
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad to target size
        padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        pad_top = (target_h - new_h) // 2
        pad_left = (target_w - new_w) // 2
        padded[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized

        # Normalize and convert to CHW
        padded = padded.astype(np.float32) / 255.0
        padded = padded.transpose(2, 0, 1)  # HWC -> CHW
        padded = np.expand_dims(padded, 0)  # Add batch dimension

        return padded, scale, pad_left, pad_top

    def postprocess(self, outputs: List[np.ndarray], scale: float,
                    pad_left: int, pad_top: int, orig_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """Postprocess YOLOv10n/YOLO11n outputs."""
        pred = outputs[0]  # [batch, ...]

        # Handle different output formats
        # YOLOv10: [batch, num_boxes, 6] (already decoded)
        # YOLOv8/v11: [batch, 84, num_boxes] (4 bbox + 80 classes, raw)
        if pred.shape[1] == 6 and pred.shape[2] > 6:
            # YOLOv10 format: [batch, num_boxes, 6]
            predictions = pred[0]
        elif pred.shape[1] == 84 or pred.shape[1] == (4 + self.classes):
            # YOLOv8/v11 format: [batch, 4+num_classes, num_boxes]
            # Transpose to [batch, num_boxes, 4+num_classes]
            predictions = pred[0].transpose(1, 0)  # [num_boxes, 84]

            # Decode boxes from cxcywh to xyxy
            boxes = predictions[:, :4]
            x_center, y_center, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
            x1 = x_center - w / 2
            y1 = y_center - h / 2
            x2 = x_center + w / 2
            y2 = y_center + h / 2
            predictions[:, :4] = np.stack([x1, y1, x2, y2], axis=1)

            # Get class scores and IDs
            class_scores = predictions[:, 4:]
            class_ids = np.argmax(class_scores, axis=1)
            scores = class_scores[np.arange(len(class_ids)), class_ids]
            predictions = np.column_stack([predictions[:, :4], scores, class_ids])
        else:
            logger.warning(f"Unexpected output shape: {pred.shape}")
            return []

        # Filter by confidence
        conf_mask = predictions[:, 4] > self.confidence_threshold
        predictions = predictions[conf_mask]

        if len(predictions) == 0:
            return []

        # Extract boxes, scores, classes
        boxes = predictions[:, :4]  # x1, y1, x2, y2
        scores = predictions[:, 4]
        class_ids = predictions[:, 5].astype(int)

        # Rescale boxes to original image
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_left) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_top) / scale

        # Clip to image bounds
        h, w = orig_shape
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)

        # NMS
        indices = self._nms(boxes, scores)

        # Build results
        results = []
        for idx in indices:
            x1, y1, x2, y2 = boxes[idx]
            class_id = class_ids[idx]
            score = float(scores[idx])

            if class_id < len(COCO_CLASSES):
                class_name = COCO_CLASSES[class_id]
            else:
                class_name = f"class_{class_id}"

            results.append({
                "class_id": int(class_id),
                "class_name": class_name,
                "confidence": score,
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
            })

        return results

    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> List[int]:
        """Non-maximum suppression."""
        if len(boxes) == 0:
            return []

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h

            iou = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(iou <= self.iou_threshold)[0]
            order = order[inds + 1]

        return keep

    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Run detection on an image."""
        orig_shape = image.shape[:2]
        input_tensor, scale, pad_left, pad_top = self.preprocess(image)

        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        return self.postprocess(outputs, scale, pad_left, pad_top, orig_shape)

    def detect_from_path(self, image_path: str) -> List[Dict[str, Any]]:
        """Run detection from image file path."""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.detect(image)


# Global detector instance (lazy initialization)
_detector: Optional[YOLOv10nDetector] = None


def _get_detector(config: Optional[Dict] = None) -> YOLOv10nDetector:
    """Get or create global detector instance."""
    global _detector
    if _detector is None:
        if config:
            model_path = config.get("path", "models/yolo11n.onnx")
            input_size = tuple(config.get("input_size", [480, 640]))
            confidence = config.get("confidence_threshold", 0.25)
            iou = config.get("iou_threshold", 0.45)
            device = config.get("device", "cpu")
        else:
            model_path = "models/yolo11n.onnx"
            input_size = (480, 640)
            confidence = 0.25
            iou = 0.45
            device = "cpu"

        _detector = YOLOv10nDetector(model_path, input_size, confidence, iou, device)
    return _detector


async def detect_objects(image_path: str, confidence: float = 0.3,
                        max_detections: int = 10, config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Detect objects in an image.

    Args:
        image_path: Path to input image
        confidence: Confidence threshold (0-1)
        max_detections: Maximum number of detections to return
        config: Optional detector configuration

    Returns:
        Dict with detections list and metadata
    """
    try:
        detector = _get_detector(config)
        # Override thresholds if provided
        original_conf = detector.confidence_threshold
        detector.confidence_threshold = confidence

        detections = detector.detect_from_path(image_path)

        # Restore original threshold
        detector.confidence_threshold = original_conf

        # Limit detections
        detections = detections[:max_detections]

        return {
            "success": True,
            "detections": detections,
            "count": len(detections),
            "image_path": image_path,
        }

    except Exception as e:
        logger.exception("Detection failed")
        return {"success": False, "error": str(e), "detections": []}