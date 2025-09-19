"""YOLOv8 detector wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore

try:
    import torch
except ImportError:
    torch = None  # type: ignore


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    box: tuple[float, float, float, float]


class YoloDetector:
    """Wraps an Ultralytics YOLO model with a friendly interface."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        *,
        model=None,
        device: Optional[str] = None,
        score_threshold: float = 0.25,
    ) -> None:
        if model is None:
            if YOLO is None:
                raise ImportError("ultralytics is required when no model is provided.")
            model = YOLO(model_path)
        self._model = model
        self._score_threshold = score_threshold
        self._device = device or self._auto_device()

    @staticmethod
    def _auto_device() -> str:
        if torch is not None:
            try:
                if (
                    getattr(torch.backends, "mps", None)
                    and torch.backends.mps.is_available()
                ):
                    return "mps"
                if torch.cuda.is_available():
                    return "cuda"
            except Exception:
                return "cpu"
        return "cpu"

    @property
    def device(self) -> str:
        return self._device

    def predict(self, frame) -> List[Detection]:
        if frame is None:
            raise ValueError("frame must be provided")
        results = self._model(frame, verbose=False, device=self._device)
        detections: List[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            names = getattr(result, "names", None)
            if names is None:
                names = getattr(self._model, "names", {})
            for xyxy, conf, cls_idx in zip(
                self._iterable(boxes, "xyxy"),
                self._iterable(boxes, "conf"),
                self._iterable(boxes, "cls"),
                strict=False,
            ):
                confidence = float(conf)
                if confidence < self._score_threshold:
                    continue
                class_id = int(cls_idx)
                label = self._resolve_label(names, class_id)
                x1, y1, x2, y2 = (float(v) for v in xyxy)
                detections.append(
                    Detection(
                        class_id=class_id,
                        label=label,
                        confidence=confidence,
                        box=(x1, y1, x2, y2),
                    )
                )
        return detections

    @staticmethod
    def _resolve_label(names, class_id: int) -> str:
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id])
        if isinstance(names, dict) and class_id in names:
            return str(names[class_id])
        return str(class_id)

    @staticmethod
    def _iterable(boxes, attr: str) -> Iterable:
        values = getattr(boxes, attr)
        if hasattr(values, "cpu"):
            values = values.cpu()
        if hasattr(values, "numpy"):
            values = values.numpy()
        if hasattr(values, "tolist"):
            values = values.tolist()
        if values is None:
            return []
        return values
