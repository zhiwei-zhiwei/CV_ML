"""Camera abstraction for CV_ML."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import cv2


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or read."""


default_capture_factory = cv2.VideoCapture


@dataclass(frozen=True)
class CameraConfig:
    """Describes camera configuration parameters."""

    index: int = 0
    width: Optional[int] = None
    height: Optional[int] = None
    target_fps: float = 30.0

    def frame_interval(self) -> float:
        if self.target_fps <= 0:
            return 0.0
        return 1.0 / self.target_fps


class Camera:
    """Thin wrapper around ``cv2.VideoCapture`` with dependency injection."""

    def __init__(
        self,
        config: CameraConfig | None = None,
        *,
        capture_factory: Callable[[int], Any] | None = None,
    ):
        self._config = config or CameraConfig()
        self._capture_factory = capture_factory or default_capture_factory
        self._capture = None

    @property
    def config(self) -> CameraConfig:
        return self._config

    @property
    def is_open(self) -> bool:
        return self._capture is not None

    def open(self) -> None:
        if self._capture is not None:
            return
        capture = self._capture_factory(self._config.index)
        if capture is None or not hasattr(capture, "isOpened"):
            raise CameraError("Capture factory returned an invalid capture object.")

        if not capture.isOpened():
            opened = False
            if hasattr(capture, "open"):
                opened = bool(capture.open(self._config.index))
            if not opened and not capture.isOpened():
                raise CameraError(f"Unable to open camera index {self._config.index}.")

        self._apply_configuration(capture)
        self._capture = capture

    def _apply_configuration(self, capture) -> None:
        width = self._config.width
        height = self._config.height
        if width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        if height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        if self._config.target_fps > 0:
            capture.set(cv2.CAP_PROP_FPS, float(self._config.target_fps))

    def read(self):
        if self._capture is None:
            raise CameraError(
                "Camera has not been opened; call open() or use as context manager."
            )
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise CameraError("Failed to read frame from camera.")
        return frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
        return False

    def frame_interval(self) -> float:
        return self._config.frame_interval()
