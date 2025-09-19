# CV_ML

Camera-based object detection app for macOS Apple Silicon machines. The app opens the default camera, runs a YOLOv8-n model accelerated by the MPS backend, and displays bounding boxes plus labels and confidence scores. Press the space bar to pause/resume detection and `q` to quit.

## Features
- Apple Silicon–friendly stack (PyTorch MPS + Ultralytics YOLOv8-n)
- Graceful handling of unavailable cameras
- Configurable frame capture wrapper for testability
- FPS cap (30 by default) to keep UI responsive

## Prerequisites
- macOS 12.3 or newer (tested on macOS Sequoia 15.6.1)
- Apple Silicon (M1 Pro or newer recommended)
- Camera access permission for the terminal/IDE used to launch the app

## Setup
```bash
brew install pyenv
pyenv install 3.11.9
pyenv local 3.11.9
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip wheel
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

## Running the App
```bash
source .venv/bin/activate
python -m cv_ml.app
```

## Testing & Tooling
```bash
source .venv/bin/activate
pytest
ruff check
black --check .
```

## Project Structure
```
src/cv_ml/        # Application code (camera, detector, drawing, app loop)
tests/            # Unit and integration tests
models/           # Placeholder for optional custom weights
IMPLEMENTATION_PLAN.md
RULES.md
pyproject.toml
```

## Notes
- The first launch will prompt macOS for camera permission.
- Adjust FPS or resolution via `CameraConfig` in `cv_ml/camera.py`.
- Remove `IMPLEMENTATION_PLAN.md` once all plan stages are complete.

## Dependencies
- `requirements.txt` lists core runtime and tooling packages (OpenCV, Ultralytics, pytest, black, ruff).
- Torch packages (`torch`, `torchvision`, `torchaudio`) must be installed using the Apple Silicon CPU index: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu`.
