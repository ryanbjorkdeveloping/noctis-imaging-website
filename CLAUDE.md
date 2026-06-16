# Astronomical Image AI Detection — Project Context

## Maintenance Rule
**Update this file every time code is added, changed, or removed.** Keep it in sync with the actual state of the codebase so future Claude sessions have accurate context.

---

## Project Goal
Detect astronomical objects (stars, asteroids, etc.) in images using computer vision and AI. The project is part of a PVNet internship and is being built up incrementally — starting with classical OpenCV-based detection and moving toward YOLO-based deep learning inference.

---

## Stack & Dependencies
- **Python 3.11** — `.venv/` virtualenv at project root
- **OpenCV** (`opencv-python` 4.13) — classical image processing / contour detection
- **NumPy** 2.4.6 — array ops
- **PyTorch** 2.12 + **torchvision** 0.27 — deep learning backend
- **Ultralytics** 8.4.67 (`ultralytics`, `ultralytics-thop`) — YOLO model training/inference
- **YOLO model weight:** `yolo11n.pt` (nano variant, at project root; excluded from git via `.gitignore`)

---

## Project Structure
```
astronomical_image_ai_detection/
├── opencv_inference_testing.py   # Classical CV detection on space_img.jpg
├── opencv_testing_different.py   # Galaxy + star detection on Rubin webp image
├── notebook/
│   └── rubin_static_img.ipynb    # Rubin/LSST notebook (RSP-only, not runnable locally)
├── yolo11n.pt                    # YOLO nano model weights (not committed)
├── input_images/                 # Source images (not committed)
│   ├── space_img.jpg
│   ├── asteroid_sample.jpeg
│   └── rubin_img_sample.webp
├── output_images/                # Detection output images (not committed)
│   ├── output_detected.jpg
│   ├── output_detected_space.jpg
│   └── rubin_img_sample_detected.jpg
├── .claude/
│   └── settings.json             # PostToolUse hook: reminds Claude to update CLAUDE.md after .py edits
├── .venv/                        # Python virtualenv (not committed)
├── .gitignore
├── README.md                     # Empty placeholder
└── CLAUDE.md                     # This file
```

---

## Current Scripts

### `opencv_inference_testing.py`
Classical brightness-threshold detection using OpenCV:
1. Reads `input_images/space_img.jpg`
2. Converts to grayscale
3. Binary threshold at brightness > 20
4. Finds external contours, skips area < 5px
5. Draws green bounding boxes, prints detections to stdout
6. Writes result to `output_images/output_detected_space.jpg`

**Status:** Working. Detects bright spots in space images without any model training.

---

### `opencv_testing_different.py`
Two-pass galaxy + star detection on `input_images/rubin_img_sample.webp`:

**Pass 1 — Galaxy detection:**
- Heavy Gaussian blur (51×51) suppresses stars, leaving diffuse galaxy glow
- Threshold at brightness > 30, circularity filter (≥ 0.1) removes streaks/noise
- Area filter (≥ 500px) keeps only large blobs
- Draws blue bounding boxes labeled "Galaxy"

**Pass 2a — Background star detection:**
- Masks out galaxy regions, applies light blur (3×3) + threshold on remainder
- Area filter 2–300px; draws green boxes

**Pass 2b — Stars inside galaxies (local normalization):**
- For each galaxy ROI: subtracts a heavily-blurred version of itself to remove the diffuse glow
- Thresholds residual at > 15 brightness to find stars bright relative to local glow
- Area filter 2–200px; draws yellow boxes
- Outputs to `output_images/rubin_img_sample_detected.jpg`

**Status:** Working. Correctly separates galaxy bodies from individual stars both inside and outside galaxies.

---

## What's Not Built Yet
- YOLO inference script using `yolo11n.pt` (weights are present, no script yet)
- Training pipeline / custom dataset
- Multi-image batch processing
- Any evaluation metrics (mAP, precision/recall)
- CLI interface or config file

---

## Dev Notes
- Activate the venv: `source .venv/bin/activate`
- Run detection: `python opencv_inference_testing.py`
- Model weights (`*.pt`, `*.pth`, `*.onnx`) are gitignored — do not commit them
- Input/output image directories are also gitignored
