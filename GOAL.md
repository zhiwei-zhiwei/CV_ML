# CV_ML — Project Rules

These rules tailor the CLAUDE.md workflow to **CV_ML**, a macOS (Apple Silicon) camera-based object-detection app.

## Philosophy
- Prefer boring, readable solutions over “clever” ones.
- One responsibility per module/function; defer abstractions until needed.
- Make incremental progress that compiles, runs, and passes tests at every step.

## Process
### Planning & Staging
Maintain `IMPLEMENTATION_PLAN.md` with 3–5 stages; each stage must state **Goal**, **Success Criteria**, **Tests**, **Status**. Keep it updated as work proceeds; delete the file when all stages are complete.

### Implementation Flow
1. **Understand** current code/patterns.
2. **Test**: write/adjust a failing test (red).
3. **Implement** the minimal fix/feature (green).
4. **Refactor** with tests green.
5. **Commit** with a clear message referencing the plan stage.

### When Stuck (after ≤3 attempts)
- Document attempts, errors, and hypotheses.
- Research 2–3 close implementations and note different approaches.
- Re-question scope/abstractions; split the problem if possible.
- Try a different architectural/library angle. Then proceed or escalate.

## Technical Standards
- Composition & dependency injection over inheritance/singletons.
- Explicit data flow and dependencies.
- Tests for every feature; never disable tests.

## Code Quality & Commits
- Every commit: builds, runs, passes all tests; includes tests for new behavior; follows formatter/linter.
- Before pushing: run formatters/linters, self-review, ensure commit message explains **why**.

## Error Handling
- Fail fast with descriptive messages and context; handle errors at the appropriate layer; never silently swallow exceptions.

## Decision Framework (tie-breakers)
1. Testability
2. Readability (6-month rule)
3. Consistency with project patterns
4. Simplicity (smallest thing that works)
5. Reversibility (easy to change)

## Quality Gates (Definition of Done)
- [ ] Tests written and passing (deterministic; behavior-focused; clear names; minimal assertions).
- [ ] Code matches conventions; no linter/formatter warnings.
- [ ] Commit messages are clear and tied to plan stages.
- [ ] Implementation matches plan; no stray TODOs without issue IDs.

## Tooling & Conventions
- Use existing build/test/format/lint tools; don’t add new ones without strong justification.

---

# CV_ML — Architecture & Stack (picked for your Mac)

**Your machine:** MacBook Pro 14" (2021) • Apple M1 Pro • 16 GB • macOS Sequoia 15.6.1.  
Chosen stack runs natively on Apple Silicon (no NVIDIA CUDA required):

- **Python 3.11** (via `pyenv` or Conda).
- **PyTorch (MPS backend)** for on-device inference acceleration on Apple GPU.
- **Ultralytics YOLOv8-n** (lightweight) for real-time object detection + auto-NMS + class labels.
- **OpenCV** for camera I/O and drawing bounding boxes.
- **pytest** for tests; **ruff/black** for lint/format.

> Notes: PyTorch’s MPS works on Apple Silicon with macOS ≥12.3; Sequoia 15.x is fine. OpenCV’s `VideoCapture(0)` will prompt for camera permission on first run.

## Minimal Setup (document in `README.md`)
```bash
brew install pyenv
pyenv install 3.11.9
pyenv local 3.11.9
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip wheel
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python ultralytics pytest black ruff
```

## Project Skeleton
```
CV_ML/
  src/
    cv_ml/
      __init__.py
      app.py
      camera.py
      detector.py
      draw.py
  tests/
    test_camera.py
    test_detector.py
    test_integration.py
  models/
  IMPLEMENTATION_PLAN.md
  RULES.md
  README.md
  pyproject.toml
```

## Core Behavior Requirements
- Open default camera; handle unavailable camera with a clear error.
- Run YOLOv8-n inference on each frame.
- For each detected object, select the **highest-confidence** class prediction; draw a bounding box + label + score.
- Provide a **single-key toggle** to pause/resume detection and **q** to quit.
- Cap FPS intelligently (e.g., 30) to keep UI responsive on M1 Pro.

## Test Plan (examples)
- Unit tests for `detector.py` and `camera.py`.
- Integration tests to ensure pipeline yields deterministic detections.

## “Three-Attempts” Stop Rule (project-specific)
- If real-time FPS < 15 after three optimization attempts, stop and document configuration and next steps.
