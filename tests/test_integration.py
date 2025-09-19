import numpy as np

from cv_ml.app import DetectionApp
from cv_ml.detector import Detection


class DummyCamera:
    def frame_interval(self):
        return 1 / 30


class DummyDetector:
    def __init__(self, detections):
        self._detections = detections
        self.seen_frames = []

    def predict(self, frame):
        self.seen_frames.append(frame)
        return self._detections


class DummyDrawer:
    def __init__(self):
        self.calls = []

    def __call__(self, frame, detections):
        self.calls.append({"frame": frame, "detections": detections})
        frame[0, 0] = [255, 0, 0]
        return frame


def test_process_frame_preserves_original_frame():
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    detector = DummyDetector(
        [Detection(class_id=0, label="box", confidence=0.9, box=(0, 0, 1, 1))]
    )
    drawer = DummyDrawer()
    camera = DummyCamera()

    app = DetectionApp(
        camera=camera,
        detector=detector,
        frame_drawer=drawer,
        display_fn=lambda *_: None,
        wait_key_fn=lambda *_: 0,
    )

    annotated, detections = app.process_frame(frame)

    assert np.array_equal(frame, np.zeros((2, 2, 3), dtype=np.uint8))
    assert detector.seen_frames[0] is frame
    assert np.array_equal(annotated[0, 0], np.array([255, 0, 0], dtype=np.uint8))
    assert detections == detector._detections
    assert drawer.calls[0]["detections"] == detections
    assert not np.shares_memory(frame, drawer.calls[0]["frame"])
