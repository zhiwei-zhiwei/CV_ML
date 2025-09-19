"""CV_ML package providing camera-based object detection."""

from .app import DetectionApp, run
from .camera import Camera, CameraConfig, CameraError
from .detector import Detection, YoloDetector
from .draw import draw_detections

__all__ = [
    "DetectionApp",
    "Camera",
    "CameraConfig",
    "CameraError",
    "Detection",
    "YoloDetector",
    "draw_detections",
    "run",
]

__version__ = "0.1.0"
