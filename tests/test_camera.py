import pytest

try:
    import cv2
except ImportError:
    pytest.skip("cv2 is required for camera tests", allow_module_level=True)

from cv_ml.camera import Camera, CameraConfig, CameraError


class StubCapture:
    def __init__(self, frames, *, opened=True):
        self._frames = list(frames)
        self._opened = opened
        self.set_calls = []

    def isOpened(self):
        return self._opened

    def open(self, index):
        self._opened = True
        return True

    def read(self):
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def set(self, prop, value):
        self.set_calls.append((prop, value))
        return True

    def release(self):
        self._opened = False


class FailingOpenCapture(StubCapture):
    def __init__(self):
        super().__init__(frames=[], opened=False)

    def open(self, index):
        return False


class FailingReadCapture(StubCapture):
    def read(self):
        return False, None


def test_camera_opens_and_reads_frame():
    frame = [[1, 2], [3, 4]]
    stub = StubCapture([frame])

    camera = Camera(
        CameraConfig(index=1, width=640, height=480, target_fps=25),
        capture_factory=lambda index: stub,
    )

    with camera as cam:
        captured = cam.read()

    assert captured == frame
    assert stub.set_calls == [
        (cv2.CAP_PROP_FRAME_WIDTH, 640.0),
        (cv2.CAP_PROP_FRAME_HEIGHT, 480.0),
        (cv2.CAP_PROP_FPS, 25.0),
    ]


def test_camera_raises_when_unavailable():
    camera = Camera(
        CameraConfig(index=0), capture_factory=lambda index: FailingOpenCapture()
    )

    with pytest.raises(CameraError):
        camera.open()


def test_camera_raises_when_read_fails():
    stub = FailingReadCapture(frames=[[1]])
    camera = Camera(CameraConfig(), capture_factory=lambda index: stub)
    camera.open()

    with pytest.raises(CameraError):
        camera.read()

    camera.release()
