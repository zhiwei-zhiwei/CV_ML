# Implementation Plan

## Stage 1 — Project Scaffolding

- Goal: Establish source/tests layout, baseline config files, and planning artifacts.
- Success Criteria: Required directories/files exist; plan aligns with GOAL.md constraints.
- Tests: `python -m compileall src` (verifies structure valid though empty).
- Status: Completed

## Stage 2 — Core Video Pipeline

- Goal: Implement camera capture, YOLOv8 detector wrapper, drawing utilities, and CLI app loop.
- Success Criteria: Modules expose clear APIs; app processes frames, supports pause/resume and quit.
- Tests: `pytest tests/test_camera.py tests/test_detector.py` (to be implemented).
- Status: Completed

## Stage 3 — Testing & Documentation

- Goal: Provide automated tests, tooling configuration, and README setup guide.
- Success Criteria: Tests pass locally; formatting/lint config ready; README setup instructions complete.
- Tests: `pytest`; `ruff check`; `black --check`.
- Status: Completed
