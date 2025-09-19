import types

import pytest

from cv_ml.detector import Detection, YoloDetector


class StubBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls


class StubResult:
    def __init__(self, boxes, names=None):
        self.boxes = boxes
        self.names = names


class StubModel:
    def __init__(self, results, names=None):
        self._results = results
        self.names = names or {0: "person", 1: "cat"}
        self.calls = []

    def __call__(self, frame, verbose=False, device=None):
        self.calls.append({"frame": frame, "device": device})
        return self._results


@pytest.fixture
def sample_boxes():
    xyxy = [[0, 0, 10, 10], [10, 10, 20, 20]]
    conf = [0.9, 0.4]
    cls = [0, 1]
    return StubBoxes(xyxy, conf, cls)


def test_detector_returns_detections(sample_boxes):
    result = StubResult(sample_boxes)
    model = StubModel([result])
    detector = YoloDetector(model=model, score_threshold=0.5)

    frame = object()
    detections = detector.predict(frame)

    assert len(detections) == 1
    detection = detections[0]
    assert detection.label == "person"
    assert detection.confidence == pytest.approx(0.9)
    assert detection.box == (0.0, 0.0, 10.0, 10.0)
    assert model.calls[0]["device"] == detector.device


def test_detector_respects_score_threshold(sample_boxes):
    result = StubResult(sample_boxes)
    model = StubModel([result])
    detector = YoloDetector(model=model, score_threshold=0.95)

    detections = detector.predict(object())

    assert detections == []


def test_detector_prefers_mps_device(monkeypatch, sample_boxes):
    result = StubResult(sample_boxes)
    model = StubModel([result])

    torch_stub = types.SimpleNamespace(
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: True)
        ),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setattr("cv_ml.detector.torch", torch_stub)

    detector = YoloDetector(model=model)

    assert detector.device == "mps"


def test_detection_repr_includes_label():
    detection = Detection(
        class_id=1, label="cat", confidence=0.3, box=(1.0, 2.0, 3.0, 4.0)
    )
    assert "cat" in repr(detection)
