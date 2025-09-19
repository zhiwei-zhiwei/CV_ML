"""Application entry point for CV_ML."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional, Tuple

import cv2

from .camera import Camera, CameraError
from .detector import Detection, YoloDetector
from .draw import draw_detections

Frame = Any


class DetectionApp:
    """Coordinates camera capture, detection, and drawing."""

    def __init__(
        self,
        camera: Optional[Camera] = None,
        detector: Optional[YoloDetector] = None,
        *,
        frame_drawer: Callable[[Frame, list[Detection]], Frame] = draw_detections,
        window_name: str = "CV_ML",
        pause_key: int = ord(" "),
        quit_key: int = ord("q"),
        display_fn: Optional[Callable[[str, Frame], None]] = None,
        wait_key_fn: Optional[Callable[[int], int]] = None,
    ) -> None:
        self.camera = camera or Camera()
        self.detector = detector or YoloDetector()
        self.frame_drawer = frame_drawer
        self.window_name = window_name
        self.pause_key = pause_key
        self.quit_key = quit_key
        self.display_fn = display_fn or self._default_display_fn
        self.wait_key_fn = wait_key_fn or self._default_wait_key_fn
        self._frame_interval = self.camera.frame_interval()
        self._window_created = False

    def _default_display_fn(self, window_name: str, frame: Frame) -> None:
        if not self._window_created:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            self._window_created = True
        cv2.imshow(window_name, frame)

    @staticmethod
    def _default_wait_key_fn(delay_ms: int) -> int:
        return int(cv2.waitKey(delay_ms))

    def process_frame(self, frame: Frame) -> Tuple[Frame, list[Detection]]:
        detections = self.detector.predict(frame)
        frame_for_draw = frame.copy() if hasattr(frame, "copy") else frame
        annotated = self.frame_drawer(frame_for_draw, detections)
        return annotated, detections

    def run(self) -> None:
        latest_frame = None
        try:
            with self.camera as cam:
                paused = False
                while True:
                    iteration_start = time.perf_counter()
                    if not paused or latest_frame is None:
                        frame = cam.read()
                        latest_frame, _ = self.process_frame(frame)
                    self.display_fn(self.window_name, latest_frame)
                    key = self.wait_key_fn(1) & 0xFF
                    if key == self.quit_key:
                        break
                    if key == self.pause_key:
                        paused = not paused
                    if not paused and self._frame_interval > 0:
                        elapsed = time.perf_counter() - iteration_start
                        remaining = self._frame_interval - elapsed
                        if remaining > 0:
                            time.sleep(remaining)
        finally:
            cv2.destroyAllWindows()


def run() -> None:
    """Run the detection app with default configuration."""
    try:
        DetectionApp().run()
    except CameraError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    run()
