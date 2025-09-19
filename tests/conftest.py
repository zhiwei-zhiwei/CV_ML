import sys
import types
from pathlib import Path

try:
    import cv2  # noqa: F401
except ImportError:
    cv2_stub = types.ModuleType("cv2")
    cv2_stub.CAP_PROP_FRAME_WIDTH = 3
    cv2_stub.CAP_PROP_FRAME_HEIGHT = 4
    cv2_stub.CAP_PROP_FPS = 5
    cv2_stub.WINDOW_NORMAL = 0
    cv2_stub.FONT_HERSHEY_SIMPLEX = 0
    cv2_stub.VideoCapture = lambda *_args, **_kwargs: None
    cv2_stub.namedWindow = lambda *_args, **_kwargs: None
    cv2_stub.imshow = lambda *_args, **_kwargs: None
    cv2_stub.waitKey = lambda *_args, **_kwargs: 0
    cv2_stub.destroyAllWindows = lambda *_args, **_kwargs: None
    cv2_stub.getTextSize = lambda text, *_args, **_kwargs: ((len(text) * 6, 12), 2)
    cv2_stub.rectangle = lambda *_args, **_kwargs: None
    cv2_stub.putText = lambda *_args, **_kwargs: None
    sys.modules["cv2"] = cv2_stub

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
