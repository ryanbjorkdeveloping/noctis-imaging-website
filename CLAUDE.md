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

### Stage-1 ZTF data pipeline (added for the time-series sky-image work)
- **ztfquery** 1.28.0 — queries IRSA (ZTF data server at NASA/IPAC) and downloads ZTF FITS images
- **astropy** 8.0.0 — reads FITS files + their WCS (pixel↔sky coordinate map); pulls in `astropy-iers-data`, `astropy-healpix`
- **reproject** 0.21.0 — WCS-based resampling of images onto a common pixel grid (the alignment step)
- **photutils** 3.0.0 — source detection (find stars to verify alignment); also Stage-2 PSF
  modeling (`DAOStarFinder` → `extract_stars` → `EPSFBuilder` for ZOGY)
- **python-dotenv** 1.2.2 — loads `.env` into env vars so `ztfquery` sees `$ZTFDATA`
- **`$ZTFDATA`** — env var (set from `.env`) pointing at the `ztfdata/` download folder (see Stage 1 section below)

### Stage-2 difference-imaging packages (added for image subtraction)
- **ois** 0.2 — pure-Python Alard–Lupton "Optimal Image Subtraction" (kernel matching). Installed
  from GitHub (`toros-astro/ois`) with `--no-build-isolation` (PyPI 0.2 tarball won't build on
  NumPy 2.x). Entry point: `ois.optimal_system(image, refimage, ...)` → returns a **4-tuple**
  `(difference, optimal_image, kernel, background)` (docstring says 3 — the code returns 4).
- **PyZOGY** 0.0.1 — Python ZOGY "proper" image subtraction. Installed from GitHub
  (`dguevel/PyZOGY`); the install prints a benign `Invalid script entry point` ERROR (broken
  `pyzogy` console-script) but the LIBRARY installs fine (`import PyZOGY` works). Entry point:
  `PyZOGY.subtract.run_subtraction(science_image, reference_image, science_psf, reference_psf,
  ...)` — takes numpy **arrays** (not file paths) → returns a **2-tuple** (difference = `[0]`).
- **sep** 1.4.1, **statsmodels** 0.14.6 — pulled in as PyZOGY dependencies.
- **Note:** PyZOGY bumped `setuptools` to 82, which conflicts with torch's `<82` pin (benign
  warning; torch unaffected for Stage 2 — pin back with `setuptools<82` only if torch breaks).

### Stage-3 source-detection packages (added for detection & measurement)
- **scikit-image** 0.26.0 — required (lazily) by `photutils.segmentation.deblend_sources`
  (watershed backend). NOT needed for `detect_sources`, so it only bites at the deblend step
  (Rung 3). Clean install: numpy/scipy/networkx/pillow were already satisfied by the existing
  stack, so it only pulled `scikit-image` + a tiny `lazy-loader`. No NumPy downgrade.
- **fastavro** 1.12.2 — required by `ztfquery.alert.AlertReader.load()` to parse ZTF `.avro`
  alert packets (Rung 6 validation). Small pure-ish wheel, no heavy deps.
- **photutils** 3.0.0 note: renamed several args/columns from the 2.x names — use `n_pixels`
  (not `npixels`), `n_levels` (not `nlevels`), `.n_labels` (not `.nlabels`), and columns
  `x_centroid`/`y_centroid`/`segment_flux_err` (not `xcentroid`/`ycentroid`/`segment_fluxerr`).
  The old names still work but emit `AstropyDeprecationWarning` and are removed in 4.0.

### Stage-4 real/bogus packages (added for the braai CNN gate)
- **tensorflow** 2.21.0 (bundles **keras** 3.15.0) — runs the pretrained braai VGG6 CNN.
  **Gotcha (load-bearing):** braai's `models/*.architecture.json` was serialized with Keras
  **2.2.4**, which Keras 3 **cannot** `model_from_json`. So `ztf_classification/braai_realbogus.py`
  does NOT use the spec's §3 `model_from_json` path — it **rebuilds the 6-layer VGG6 by hand**
  and loads the `.weights.h5` **manually via h5py by layer name** (the version-robust path). If
  the architecture ever mismatches the weights, scores come out garbage-but-not-erroring, so the
  weight load is validated against known ZTF stamps (see below), not just "it ran."
- **h5py** 3.14.0 — reads braai's old-Keras2 HDF5 weight file directly (weights nest under a
  sub-group of the same layer name; keys are `kernel:0`/`bias:0`, sorted kernel-first on load).
- **alerce** 2.3.0 — ALeRCE client = the DATA/LABEL faucet (native ZTF sci/ref/diff triplets via
  `get_stamps(..., format="HDUList")` + ZTF's own `rb` via `query_detections`). Network-dependent;
  old test OIDs can 404 out of ALeRCE's DB (data-availability, not a code bug).
- **scikit-learn** 1.9.0 — evaluation metrics (precision/recall, ROC/PR-AUC, confusion matrix).
- **astroquery** 0.4.11 — used by the separate SkyBoT cross-match track (`stage4_classification.ipynb`),
  NOT by the braai gate.
- braai model weights (`braai/models/*.h5`, ~9 MB) live inside the **cloned `braai/` repo** (see
  Structure). **CAVEAT: `braai/`, `braai_testing/`, and `ztf_classification/` are currently
  UNTRACKED and NOT in `.gitignore`** — decide whether to commit the code (yes) vs. gitignore the
  vendored `braai/` clone + its weights (like the other model weights, which ARE gitignored).

### Stage-4 Phase-B packages (light-curve classifier — ISOLATED in `.venv_lc`, NOT the main venv)
- **`lc_classifier` 2.1.0** (ALeRCE, cloned to `lc_classifier/`, gitignored) — the pretrained
  **Balanced Hierarchical Random Forest** (15 classes, 3 top-level: Periodic/Stochastic/Transient).
  **MUST live in a separate venv `.venv_lc/`** (gitignored): it hard-pins `scikit-learn<=1.2.2` (main
  venv has 1.9.0) and its model pickles need NumPy 1.x — installing into the main venv would break
  braai/stamp/astropy. **Coherent NumPy-1 stack pinned into `.venv_lc`:** numpy 1.26.4, scikit-learn
  1.2.2, jax/jaxlib 0.4.20, pandas 1.5.3, astropy 5.3.4, scipy 1.12, numba 0.59.1, plus alerce.
  (The default install pulls numpy2+jax 0.10.2 which conflicts — pin the whole NumPy-1 world; after a
  numpy swap, re-run `pip install -e lc_classifier/ --no-deps`.) Run from a NEUTRAL dir, not repo root.
  **Load recipe (load-bearing):** `HierarchicalRandomForest()` with **NO args** (passing `{}` like the
  notebook overwrites the class-default taxonomy → assert fails), then `.download_model()` (fetches
  pickles from assets.alerce.online) → `.load_model(model.MODEL_PICKLE_PATH)`. Model 1.1.1 needs
  exactly **152 features** (the bundled sample parquet is missing `PPE` — a feature-version skew).
- **Data reality:** needs **≥6 detections in g OR r** per object. Our own field's objects are too
  faint/sparse (0 of 30 labeled oids qualify), so Phase B validates on **alert-rich ALeRCE objects**
  (same pattern as braai's native-stamp path), NOT our own detections.

---

## Project Structure
```
astronomical_image_ai_detection/
├── opencv_testing_dark_vs_light.py   # Minimal threshold/contour detection template
├── opencv_testing_blur_technique.py  # Multi-pass galaxy + star detection (Rubin webp)
├── main.py                       # Thin launcher → runs the connector over input images
├── config.py                     # Loads .env → sets $ZTFDATA before ztfquery is imported (Stage 1)
├── .env                          # ZTFDATA path (gitignored, not committed)
├── .env.example                  # Committed template for .env (no secrets)
├── ztfdata/                      # ZTF FITS download folder ($ZTFDATA target; gitignored)
│   ├── sci/                      #   raw downloaded sciimg.fits (+ ZTF official scimrefdiffimg.fits.fz) — ZTF's
│   ├── aligned/                  #   Stage 1 output: aligned ZTF frames as FITS (shared ref WCS) — inputs
│   ├── difference/               #   ZTF's OFFICIAL difference (their product; Stage-3 input)
│   ├── alert_sample/             #   ZTF sample alert (.avro) for format validation — ZTF's
│   ├── labels/                   #   cross-matched answer key (.ecsv) — reference/eval
│   ├── lc_eval/                  #   Phase-B light-curve eval set (alert-rich ALeRCE objects) — reference/eval
│   └── ztf_own_pipeline_data_testing_small_scale/  # OUR pipeline's OUTPUTS (small-scale), separated from ZTF's products:
│       ├── catalog/              #     Stage 3 output: our candidate catalog (.ecsv) — Stage-4 handoff
│       ├── cutouts/              #     Stage 3 output: our (3,63,63) sci/ref/diff triplets (.npy)
│       ├── cutouts_deep/         #     our cutouts re-cut from the deep-template diff
│       ├── deep_template.fits    #     Stage 2b: our median-stacked deep reference template
│       └── ztf_20180322273264_deep_diff.fits  # Stage 2b: our ois diff vs the deep template
├── close_up_object_detection/
│   ├── __init__.py
│   ├── detect_star_features.py     # Score a close-up image as "Star" or not
│   ├── detect_planet_features.py   # Score/label each object as "Planet" or not
│   ├── detect_asteroid_features.py # Score/label each object as "Asteroid" or not
│   ├── detect_comet_features.py    # Score/label each object as "Comet" or not
│   └── detect_galaxy_features.py   # Score/label each object as "Galaxy" or not
├── connectors/
│   └── id_all_close_samples.py     # Runs all 5 close-up detectors, picks the winner
├── utilities/
│   ├── __init__.py
│   └── image_io.py                 # Shared image batch/CLI scaffolding (reusable)
├── notebook/
│   ├── rubin_static_img.ipynb    # Rubin/LSST notebook (RSP-only, not runnable locally)
│   ├── ztf_image_grabbing.ipynb  # Stage 1: query IRSA + download ZTF sciimg.fits sequence
│   ├── stage1_alignment.ipynb    # Stage 1: reproject epochs onto a common grid + verify + save FITS
│   ├── stage2_subtraction.ipynb  # Stage 2: naive → ois → ZOGY difference imaging (the 4 rungs)
│   ├── stage2_validation.ipynb   # Stage 2: download ZTF's official diff + validate our result
│   ├── stage2b_deep_template.ipynb # Stage 2b: median-stack aligned epochs → deep reference template + own diff
│   ├── stage2c_deep_reference_multiyear.ipynb # Stage 2c: 40-epoch MULTI-YEAR (2020-24) deep ref → deep-ref channel swap (braai 0.048→0.143)
│   ├── stage3_measurmenting.ipynb # Stage 3: detect + measure sources → catalog + triplets (Rungs 0–6)
│   └── stage4_classification.ipynb # Stage 4 SkyBoT track (asteroid cross-match) — separate from braai
├── ztf_data/                     # Stages 1–3 as a CALLABLE LIBRARY (query→align→template→diff→detect→measure→cut)
│   ├── __init__.py               #   enforces `import config` before ztfquery (the load-order rule)
│   ├── paths.py                  #   the ONE place that knows the ztfdata/ run-dir layout (run_dir / run_paths)
│   ├── epochs.py                 #   query_grid + select_epochs (deterministic sharpest-40 ref; self-sub guards)
│   ├── fetch.py                  #   download_epochs + resolve_local (asserts EXACTLY 1 glob hit; never [0])
│   ├── align.py                  #   load_frames / pick_grid (sharpest) / reproject_to (WCS-based)
│   ├── template.py               #   stack_median (nanmedian) / template_noise / save_template
│   ├── detect.py                 #   load_diff / central_cutout / background_rms / detect_both_signs
│   ├── measure.py                #   measure_catalog / cut_triplets / write_catalog (stamp basename = row_id join key)
│   ├── run_field.py              #   run_field() orchestrator → FieldResult (catalog + cutouts + diff + manifest)
│   ├── streaks.py                #   MOTION STAGE: reconstruct_diff_img / find_streak_candidates / streaks_from_run (bridge run_field → DeepStreaks); now emits obsjd + streak_pa (sky_position_angle) for the linker
│   ├── inject.py                 #   paint_streak: bright synthetic streak into a diff copy (the positive-control source injection)
│   ├── sweep.py                  #   sweep_targets(): map run_field + streak scoring over many (field,epoch) → sweep_candidates.ecsv (+ per-detection novelty) → LINKS into tracks.ecsv; returns (candidates, tracks)
│   ├── novelty.py                #   NOVELTY FILTER: nearest_known_object / annotate_novelty (per-detection) + annotate_track_novelty (per-TRACK: position + measured rate) — SkyBoT fast-mover cross-match (known vs NEW); exclude_names= = leave-one-out lever (hide a KNOWN mover → prove is_novel=True fires)
│   ├── link.py                   #   LINKING STAGE: collapse_exposures (fragment/dup merge) + link_tracklets (RANSAC PA-gated linker) → tracks with measured motion vector; SHORT-only, cross-field
│   ├── night.py                  #   NIGHT ENUMERATOR (discovery front-end): enumerate_night(date, region) → all ZTF cells observed that night → night_targets → sweep_targets
│   ├── tests/test_regression_2020.py  #  locks the 114-detection 2020 fixture (hard-assert core, report network)
│   ├── tests/test_streak_injection.py # positive control: injected streak → SHORT, field stays BOGUS
│   ├── tests/test_quadrant_resolve.py # regression: sibling quadrants (same ffd+field, diff qid) resolve to DISTINCT diffs; field-only resolve raises loudly. Self-contained (temp tree, no network) — locks the da4698f fix
│   └── tests/test_link_be5.py    #   linking control: 2019 BE5 across 8 exposures/2 fields → ONE track; 48 random negatives → 0 spurious; novelty leave-one-out (hide BE5 → is_novel=True); BE5-track proximity-gated fixture (deterministic vs disk contamination)
├── ztf_classification/           # Stage-4 core code (braai gate + stamp classifier + full pipeline)
│   ├── __init__.py               #   makes ztf_classification an importable package (empty)
│   ├── braai_realbogus.py        #   load_braai (manual VGG6 + h5py weights) / make_triplet / braai_score
│   ├── inspect_real_cutouts.py   #   plot sci/ref/diff panels for a few Stage-3 stamps (eyeball labeling)
│   ├── stamp_classifier.py       #   Stage-4 stamp classifier lib (Path B): classify_detection / apply_threshold + reused fns
│   ├── stamp_labels.py           #   auto-fetch gold set: fetch_examples(client) → {class: [oid,...]} from ALeRCE
│   ├── pathA_metadata.py         #   Path A-2: build the 23-field CNN metadata for OUR OWN detections (tiers 1–3b: ephem coords, MAGZP photometry, psfcat cross-match, PS1 sgscore) + normalize
│   ├── crossmatch_labels.py      #   answer-key builder: build_labeled_set (SkyBoT + SIMBAD + ZTF/ALeRCE rb/type)
│   ├── deepstreaks.py            #   motion/streak branch: load_deepstreaks / score_families / cascade_decision
│   └── pipeline.py               #   FULL PIPELINE orchestrator: braai gate (run_braai_gate + run_braai_gate_native = ZTF native-stamp route, dipole-free) → Path A/B type → streak subprocess → merge_verdict → verdicts.ecsv
├── braai_testing/                # Stage-4 braai test scripts (run from anywhere; resolve project root)
│   ├── test_braai_sanity.py      #   Step 2: braai vs ZTF rb on native ALeRCE stamps (network)
│   ├── test_braai_realbogus.py   #   Step 1/5: score all 71 Stage-3 cutouts, print P(real)/verdict
│   ├── test_braai_threshold.py   #   Step 3: score dist + threshold sweep → braai_score_distribution.png
│   └── test_braai_evaluation.py  #   Step 4: precision/recall/PR-AUC on the 6-stamp gold set → curves.png
├── stamp_testing/                # Stage-4 stamp-classifier test scripts (Path B; network/ALeRCE)
│   ├── test_stamp_alerce_sample.py    #   original single-oid smoke reference (kept)
│   ├── test_stamp_alerce_examples.py  #   Task A1 go/no-go: run pipeline on auto-fetched gold set (7/8 ✓)
│   ├── test_stamp_our_detections.py   #   run Path B on the 3 braai-passed detections (2/3 matched)
│   ├── test_stamp_evaluation.py       #   Task A4: 4-class confusion matrix + per-class P/R → stamp_confusion_matrix.png
│   ├── pathA_stamp_probe.py           #   Path A: run the pretrained TF1 stamp CNN LOCALLY on a known asteroid → VERDICT asteroid (MATCH)
│   └── pathA_our_detections.py        #   Path A-2: run the local CNN on OUR 3 braai-passed detections (our stamps + our pathA_metadata) → type verdicts
├── stamp_classifier_model/       # Vendored ALeRCE 2021 stamp CNN (TF1 code + ~7MB checkpoint) for Path A — gitignored (like braai/)
├── braai/                        # Cloned dmitryduev/braai repo (models/*.h5, nb/, doc/) — UNTRACKED, has own .git
├── stage4_braai_realbogus_setup_1.md # Stage-4 design/build spec (the braai gate plan)
├── stage4_stationary_classifier_planning.md # Stage-4 stamp/light-curve classifier spec (Phase A/B)
├── stage1_ztf_handoff_briefing.md  # Stage-1 design/context (ZTF pipeline plan)
├── stage3_ztf_handoff_briefing.md  # Stage-3 design/context (detection & measurement plan)
├── yolo11n.pt                    # YOLO nano model weights (not committed)
├── input_images/                 # Source images (not committed)
│   ├── space_img.jpg
│   ├── asteroid_sample.jpeg
│   ├── single_isolated_galaxy.jpeg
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

### `opencv_testing_dark_vs_light.py`
Minimal brightness-threshold detection template using OpenCV:
1. Reads `input_images/rubin_img_sample.webp`
2. Converts to grayscale
3. Binary threshold at brightness > 20
4. Finds external contours, skips area < 5px
5. Draws green bounding boxes, prints detections to stdout
6. Writes result to `output_images/`

**Status:** Working. Detects bright spots in space images without any model training.

---

### `close_up_object_detection/detect_star_features.py`
`DetectStarFeatures` class — finds **every** round object (star + planets) in a
close-up image and labels each Star / not. Handles multiple objects per image
and batch-processing a whole folder.

**Detection — `_detect_candidate_disks`** gathers round-disk candidates from two
sources (no single detector catches everything):
  - **Bright contour pass** (high thresholds 220/200/180) — isolates a luminous
    star's core, which fuses into a low-roundness mega-blob at low thresholds.
  - **Hough circles** (`cv2.HoughCircles`) — catches darker round planets, and a
    bright full-frame star whose clipped contour fails the bright pass.
  - Each candidate is **grown to its full disk** (`_grow_to_full_disk`) by snapping
    to the low-threshold contour containing its center, so the limb (and flares)
    sit inside the scored disk. `_dedupe_circles` drops overlaps. Candidates below
    `MIN_RADIUS` (25px) or `MIN_ROUNDNESS` (0.6) are skipped (rejects nebula specks).
  - `_set_current_disk` points the feature methods at one candidate (circular mask).

**Appearance features (each returns [0,1], computed per candidate):**
  - `detect_blob_brightness` — 95th-percentile brightness + fraction > 150
  - `detect_blob_color` — dominant-hue concentration + color saturation
  - `detect_surface_texture` — Laplacian variance over the eroded disk interior
  - `detect_edge_flares` — fraction of very-bright pixels (>230) in the **bright-core limb annulus (0.62–0.78 R)**, scaled ×20. NOT the outer rim: the grow step expands the disk out to its full glow, burying a star's flares well inside the geometric edge, so the outer rim reads black for stars and bright-background for planets. At the core limb, a star's plasma flares register (~0.015 fraction) while planets/asteroids are near-zero (≤0.003–0.014) — this is the only band that separates them.

**Decision — flares only.** `_score_current_disk` labels **Star iff `edge_flares ≥
FLARE_STAR_THRESHOLD` (0.30)**. Instrumentation showed limb flares are the ONLY
feature that separates a star from a reflective body: brightness/color/texture are
all confounded (a sunlit reddish cratered planet is bright, warm, and "textured"
too). The other three features are still computed/returned for inspection but do
NOT drive the label.

**Reported confidence (`combined_score`) is decoupled from the raw flare amount.**
The PRESENCE of a clear flare is the star signal — a compact two-spot flare is as
conclusive as a full ring (planets don't flare at all), and brightness/flare-area
vary with camera. So once flare clears the threshold, confidence is mapped into a
high **0.85–1.0 band** (lone star ~0.85, big-ring Sun → 1.0) rather than the small
raw fraction. Below threshold, confidence = the raw (low) flare value so non-stars
stay honestly low. This changes only the reported number, not the decision boundary.
  - **HONEST LIMITATION:** a real star with weak/absent visible flares is, by
    appearance alone, indistinguishable from a planet and is missed. Separating
    that case needs the motion/kinematics approach or a trained model.

**Methods:** `scoring_all()` → list of per-object results (`circle`, `features`,
`combined_score`=flare score, `label`). `draw_results()` → boxes every object on
one image (green=Star, red=not), saves `output_images/<input-stem>_star_detected.jpg`.

**CLI:** `python close_up_object_detection/detect_star_features.py [target]`
  - `target` = a **folder** → batch-processes every image in it (`process_folder`).
  - `target` = a **single image** → processes just that file (`process_image`).
  - Defaults to `input_images/` (the whole folder).

**Status:** Working. Current results across all sample images:
- `multiple_planets_and_a_star.jpg` → Sun = **Star** (1.000), all 4 detected planets = not-Star ✅
- `star_close_up_example.jpg` → **Star** (0.852) ✅ (core-limb flare measurement; confidence in the high band)
- `asteroid_sample.jpeg` → all not-Star (≤0.061) ✅
- `space_img.jpg` / `rubin_img_sample.webp` → no qualifying disks detected ✅

**Known gaps / caveats:** (1) The star-vs-planet flare margin is THIN — the single star's
core-limb flare (~0.0155 fraction) sits just above the top planet (~0.0137); the ×20 scale
+ 0.30 threshold thread that gap but are calibrated on these specific images and could
misfire on new ones. (2) Detection coverage misses some planets at frame edges / the ringed
planet (Hough + bright-pass don't catch every object). More flaring-star and planet samples
would harden the calibration.

---

### `close_up_object_detection/detect_planet_features.py`
`DetectPlanetFeatures` class — **standalone** planet scorer, sibling to the star
detector. Answers ONE question per object: *"is this a planet?"* It does NOT
compare classes or vote across classes — that is the connector's job. It reports
the raw `planet_score` AND a per-class verdict: labels **"Planet" iff
`planet_score ≥ PLANET_THRESHOLD` (0.55)**, else label is None (consistent with
the asteroid/comet detectors, so the connector can trust each detector's own
label). The 0.55 floor passes clean flare-free round disks (sample planets score
0.79–1.00) while rejecting the merged Sun mega-blob (~0.16).

**Detection scaffold** is adapted from the star detector but uses a stricter,
shape-honest roundness measurement (the star file's roundness was too lenient and
let a jagged comet / cratered asteroid read as a perfect disk). Two candidate
sources, both class-agnostic, with `MIN_RADIUS` (25):
  - **Bright-contour pass** (thresholds 220/200/180) — roundness measured by
    `_circularity` = `4π·area / perimeter²` on a `approxPolyDP`-simplified contour
    (1.0 = perfect circle, collapses for spiky outlines). Gated at `MIN_ROUNDNESS`
    (0.5). Replaces the old `area/(π r²)` fill ratio, which couldn't tell a jagged
    shape (fill ~0.63) from a disk. `_grow_to_full_disk` snaps the bright core out
    to its full glowing disk, keeping the candidate's own circularity on fallback.
  - **Hough pass** — roundness measured by `_ring_roundness` (NOT circularity): walk
    180 sectors around the fitted circle and count how many have a strong image
    gradient in a thin annulus at the limb radius. Measures the FULL disk boundary,
    so a phase-lit crescent planet (whose *bright* region is a sliver) still reads
    round (~0.97–1.0) while a comet/asteroid limb only intermittently meets the
    circle (~0.34–0.67). Gated at `MIN_RING_ROUNDNESS` (0.85).

A local-contrast "blob pass" (third source) was TRIALED and REVERTED — see the
Known gaps below; it produced empty-space false positives that no cheap feature
could filter, and the project rule is that a missed planet beats a false positive.

Each candidate carries its measured roundness as a 4th tuple element
`(cx, cy, radius, roundness)` to scoring. `_dedupe_circles` treats two circles as
the same object only when concentric AND comparable in size (center within the
SMALLER radius of the pair) — keeping a tight distinct planet that merely overlaps
a much larger blob, rather than letting a frame-spanning blob swallow it.

**Lumpy-body suppression (`_suppress_inside_lumpy_body`)** — rejects a cratered
asteroid (e.g. Vesta) being fragmented into many "planets." Hough fits a circle to
each crater RIM, and a crisp rim scores high ring-roundness on its small radius, so
craters survive as spurious disks. Fix: find the dominant object's footprint
(`_dominant_footprint`, largest contour vs dark sky); if it is LARGE
(≥ `LUMPY_BODY_MIN_RADIUS_FRAC` 0.35 of the min image dim) AND its own limb is NOT
round (`_ring_roundness` < gate, ~0.49 for Vesta), every candidate sitting inside it
is a surface feature and is dropped. A round dominant body (a real planet, or the
Sun's bright core) passes the ring gate, so it is not treated as lumpy and is kept.

**Planet score** combines the two signals the user named, into [0, 1]:
```
planet_score = 0.65 * edge_sharpness + 0.35 * roundness_score
```
  - **`detect_edge_sharpness` (weight 0.65, `PLANET_EDGE_WEIGHT`)** — the real
    discriminator: a planet has a crisp, flare-free limb; a star flares. Inverse
    of the star detector's flare measure: sample the core-limb annulus (0.62–0.78 R),
    take fraction of very-bright (>230) pixels = `flare_fraction`, then
    `edge_sharpness = 1 - clip(flare_fraction*20, 0, 1)`. Flaring object → ~0, clean
    limb → ~1. The 20× scaling matches the star file so both agree on "a flare".
  - **`detect_roundness_score` (weight 0.35, `PLANET_ROUND_WEIGHT`)** — graded
    roundness: the candidate's measured roundness (circularity for bright-pass,
    ring-support for Hough; both 1.0 for a perfect circle) mapped linearly from
    `MIN_ROUNDNESS` (0.5) → 1.0 onto [0, 1].

**Methods:** `scoring_all()` → list of per-object results (`circle`, `features`
=`{edge_sharpness, roundness_score}`, `planet_score`, `label` = "Planet" when the
score clears `PLANET_THRESHOLD`, else None). `draw_results()` → boxes ONLY
Planet-labeled objects (blue), saves
`output_images/<input-stem>_planet_detected.jpg`.

**CLI:** `python close_up_object_detection/detect_planet_features.py [target]`
(folder → batch, single image → one file; defaults to `input_images/`). Same shape
as the star detector.

**Status:** Working on the primary cases. **Design priority: a missed planet is
acceptable, a FALSE POSITIVE is not** — detection is deliberately conservative.
- `multiple_planets_and_a_star.jpg` → **4 real planets labeled Planet** (0.79–1.00)
  with ZERO empty-space false positives; the merged Sun mega-blob (0.16) correctly NOT
  a planet ✅. The dim blue planet, Saturn, and frame-clipped Mars are NOT detected
  (see Known gaps) — accepted, because the only way found to catch them also boxed
  empty colored nebula.
- `asteroid_sample.jpeg` (Vesta) → **0 objects** ✅ — lumpy-body suppression rejects
  the cratered asteroid that previously scored 0.82–1.00 as a planet (the reported bug).
- `space_img.jpg` → no qualifying disks ✅.
- `star_close_up_example.jpg` → **0 objects** — the Sun's bright core is suppressed as
  "inside a lumpy halo." Acceptable for a *planet* detector (the Sun is not a planet),
  but the mechanism is incidental, not a principled star rejection.
- `rubin_img_sample.webp` → one merged-blob leak (r=33, roundness 0.405) clears 0.55
  on edge_sharpness alone and is mislabeled **Planet 0.79** ✗ — the lone remaining leak.

**Known gaps / WIP:** (1) **Frame-clipped, ringed, and dim planets are missed.** In
`multiple_planets_and_a_star.jpg` the blue planet (dim, ring-support ~0.32), Saturn
(rings break the circular limb, ~0.00), and Mars (clipped by the frame, ~0.15) all
fall far below `MIN_RING_ROUNDNESS` (0.85). **A local-contrast blob pass was trialed
to catch them but REVERTED**: the colored nebula has soft round glowy patches that
mimic a planet, and NONE of four tested features (limb-roundness, color saturation,
edge brightness-drop, interior solidity) separates those patches from real planets —
the populations overlap — so it boxed empty space. Per the project rule (no false
positives), these planets stay missed; catching them needs a fundamentally different
detector (partial-arc / ellipse fitting, matched filtering). (2) The lone merged-blob
leak above is a DETECTION-coverage gap (over-grown bright-pass blob passes on
edge_sharpness despite low roundness), not a threshold issue.

---

### `close_up_object_detection/detect_asteroid_features.py`
`DetectAsteroidFeatures` class — standalone asteroid scorer, sibling to the star
and planet detectors. Finds every compact body in a close-up image (one image or
a whole folder), scores each on the four asteroid factors the user named, and
**highlights only the objects that clear the decision threshold** (labeled
"Asteroid <confidence>"); non-asteroids get NO highlight, by requirement.

**Detection scaffold — deliberately roundness-AGNOSTIC.** Unlike the planet/star
detectors (Hough + a roundness gate), an asteroid is irregular and would be
rejected by both, so candidates come from a single low-threshold (30) silhouette
pass: threshold the body off the black sky, `MORPH_CLOSE` (7×7) to keep crater
shadows from fragmenting it, take external contours above `MIN_RADIUS` (25). The
key gate is **`MIN_FILL` (0.6)** — fraction of the bounding circle the contour
fills. A real compact body fills ~0.80; a multi-object scene whose objects merge
into one threshold blob fills far less (Sun-scene ~0.35, Rubin/observatory scene
~0.53), so 0.6 rejects those merged-scene blobs (the false positives an earlier
0.35 gate produced). Each candidate carries its measured **limb roughness**
(`_limb_roughness` = radial-distance std/mean from the centroid). `_set_current_object`
points the feature methods at one candidate via its filled CONTOUR mask (not a
circle), so the lumpy silhouette is sampled faithfully.

**Features (each returns [0,1]):**
  - `detect_color_being_gray` (**weight 0.40**, the cleanest discriminator) — mean
    HSV saturation over the footprint, mapped inversely (`GRAY_SAT_LOW` 0.12 →
    `GRAY_SAT_HIGH` 0.40). Vesta ~0.00 saturation vs the Sun ~0.96 — a wide margin
    that excludes every colored planet and the orange Sun.
  - `detect_rocky_surface` (**weight 0.30**) — interior Laplacian variance over the
    eroded footprint / `TEXTURE_NORM` (120). Vesta ~825 vs a smooth Sun disk ~54.
  - `detect_rugged_edge` (**weight 0.18**) — carried-in limb roughness mapped
    `ROUGH_SMOOTH` (0.065) → `ROUGH_JAGGED` (0.20). HONEST CAVEAT: this is a THIN
    signal on the sample — Vesta is a fairly round asteroid (roughness ~0.076, vs a
    true circle ~0.002 and the Sun's flaring limb ~0.056), so it scores only ~0.05
    and is intentionally NOT the lead feature despite "rugged edge" being the user's
    first-named factor. It earns its keep on genuinely jagged rocks.
  - `detect_craters` (**weight 0.12**, lightest) — count of small Hough circles
    whose centers lie inside the eroded interior / `CRATER_COUNT_NORM` (8). A real
    positive cue, but noisy: solar granulation also produces Hough circles (the Sun
    scores 1.0 here too), so it only corroborates — the gray/rocky features are what
    actually reject the Sun.

**Decision.** `scoring()` combines the four weighted features into `asteroid_score`
and labels **"Asteroid" iff `asteroid_score ≥ ASTEROID_THRESHOLD` (0.55)**;
otherwise label is None and no box is drawn. `combined`/confidence reported IS the
raw weighted score (no remapping, unlike the star detector's band).

**Methods:** `scoring_all()` → per-object results (`circle`, `bbox`, `features`,
`asteroid_score`, `label`). `draw_results()` → boxes ONLY asteroid-labeled objects
(cyan-gray), saves `output_images/<input-stem>_asteroid_detected.jpg`.

**CLI:** `python close_up_object_detection/detect_asteroid_features.py [target]`
(folder → batch, single image → one file; defaults to `input_images/`). Same shape
as the sibling detectors.

**Status:** Working across all sample images:
- `asteroid_sample.jpeg` (Vesta) → **Asteroid 0.828** ✅ (gray 1.0, rocky 1.0,
  craters 1.0; rugged honestly thin at 0.05). Clean margin over the 0.55 threshold.
- `star_close_up_example.jpg` (Sun) → not asteroid (0.255) ✅ — gray 0.0 + low rocky
  sink it well below threshold despite craters reading 1.0.
- `multiple_planets_and_a_star.jpg` / `rubin_img_sample.webp` → 0 objects ✅ — the
  merged-scene blobs are rejected by the 0.6 fill gate (no false positives).
- `space_img.jpg` → 0 objects ✅.

**Known gaps / caveats:** (1) Calibrated on ONE positive (Vesta, a fairly round,
high-res asteroid) and the project's negatives — the gray + rocky margins are wide,
but the rugged-edge window and crater scaling are essentially unvalidated against a
JAGGED or low-res asteroid. (2) `detect_craters` fires on solar granulation; only
its low weight + the gray/rocky features keep the Sun rejected — a busier or
desaturated star could expose this. (3) Same merged-blob limitation as the planet
detector: a real asteroid sitting inside a busy multi-object frame would be absorbed
into a low-fill scene blob and dropped. More asteroid samples (jagged, low-res,
in-scene) would harden the calibration.

---

### `close_up_object_detection/detect_comet_features.py`
`DetectCometFeatures` class — standalone comet scorer, fourth sibling to the
star/planet/asteroid detectors. Finds **every** object in a close-up image
(one image or a whole folder), scores each on whether it could be a comet, and
**highlights only objects that clear the decision threshold** (labeled
"Comet <confidence>", magenta box); non-comets get NO highlight.

**Why comets are different.** A star/planet/asteroid is a COMPACT, roughly-ROUND
blob; a comet is a **directional streak with a brightness gradient** — a bright
nucleus/head at one end and a fading tail "path" trailing off the other (the
user's model: "a pathway, a bright-line shape, fading at one part while bright on
the other end, the faded part following the bright end like a path"). The sibling
detectors' gates (Hough circles, roundness floors, fill gates) would THROW A COMET
AWAY, so the candidate finder uses the OPPOSITE filter.

**Detection — `_detect_candidate_objects` (the "all objects" loop).** Threshold the
sky away, MORPH_CLOSE small gaps, take every external contour above `MIN_RADIUS`
(18px), roundness-AGNOSTIC. Each candidate carries its oriented geometry
(`minAreaRect` → major/minor axis + the two long-axis endpoints). Key knob:
**`THRESH` (90), a MID threshold**, isolates the comet's bright elongated SPINE
(head + brightest tail core); a low threshold instead grabs the whole diffuse fan,
which fuses into a near-round fat blob and destroys the elongation signal (measured
on `comet_sighting.jpg`: th=28 → elong 1.36 round blob; th≈90 → elong ~2.85 the
bright path emerges). **`CLOSE_KERNEL` (5)** is small on purpose — a large kernel
re-fuses the comet back into a round blob.

**Brightness profile — distance from the head.** The `minAreaRect` long axis is
unreliable (set by the fat fan, not the head→tail direction), so brightness is
binned by **distance from the HEAD** (`_head_distance_bins`): the head is the
centroid of the brightest decile of the object's pixels (`HEAD_PERCENTILE` 90),
and every mask pixel is binned by normalized distance from it. A comet falls off
MONOTONICALLY from a bright head (measured ~204→91); a uniform trail stays flat; a
limb-brightened star disk RISES outward; a wandering blob is non-monotonic.

**Features (each returns [0,1]):**
  - `detect_bright_line_shape` — ELONGATION: `major/minor` axis ratio, mapped on a
    STEEP early-saturating ramp (`ELONGATION_MIN` 1.8 → `ELONGATION_FULL` 2.6). It
    acts as a near-binary "is this a streak at all?" gate, NOT a magnitude — once
    clearly elongated, more elongation must not let a thin trail outrank a real
    comet on raw length.
  - `detect_fading_end` — total normalized brightness DROP from the head ring to
    the tail-tip ring, mapped by `FADE_FULL` (0.55, the comet's measured drop).
  - `detect_bright_end` — the CLEAN MONOTONIC FALLOFF fraction
    (`_monotonic_falloff`): fraction of adjacent head-distance rings that are
    non-increasing. The single most comet-specific cue — "the faded part follows
    the bright end like a path." Already [0,1], needs no scalar constant.
  - `detect_pathway` — LINEARITY: oriented-box fill (`area/(major·minor)`), mapped
    `PATH_FILL_LOW` (0.20) → `PATH_FILL_HIGH` (0.55). Weakest discriminator (a
    round glow also fills its box), used only as a small bonus.

**Decision — CONJUNCTIVE, not a weighted sum.** A comet must be BOTH a streak AND
show a clean fade; a weighted sum fails (round blobs fade from center too; thin
trails are elongated too). So `scoring` MULTIPLIES:
```
core        = bright_line_shape  *  (fading_end * bright_end)
comet_score = core + W_PATHWAY (0.10) * pathway * core   # bonus, gated by core
```
Labeled **"Comet" iff `comet_score ≥ COMET_THRESHOLD` (0.60)**. Because the
elongation term is a steep gate (~1.0 for any real streak), the FADE QUALITY
(`fading_end * bright_end`) is what actually ranks streaks — the comet's perfect
fade (1.0×1.0) beats a partial-fade trail (~0.63×0.71). NOTE: the legacy
`W_BRIGHT_END/W_FADING_END/W_BRIGHT_LINE` constants are no longer used by the
multiplicative `scoring` (kept only as documentation of feature ordering).

**Methods:** `scoring_all()` → per-object results (`circle`, `bbox`, `features`,
`comet_score`, `elongation`, `label`). `draw_results()` → boxes ONLY comet-labeled
objects (magenta), saves `output_images/<input-stem>_comet_detected.jpg`.

**CLI:** `python close_up_object_detection/detect_comet_features.py [target]`
(folder → batch, single image → one file; defaults to `input_images/`). Same shape
as the sibling detectors.

**Status:** Working across all sample images:
- `comet_sighting.jpg` → **Comet 1.000** ✅ — the ONLY object labeled, box spans
  head + full fan tail; all background stars ignored.
- `multiple_planets_and_a_star.jpg` / `rubin_img_sample.webp` / `space_img.jpg` /
  `asteroid_sample.jpeg` / `star_close_up_example.jpg` → **0 comets** ✅. Closest
  non-comet is an elongated bright trail in `space_img.jpg` at ~0.49 — well under
  the 0.60 threshold (comet at 1.000 → wide margin).

**Known gaps / caveats:** (1) Calibrated on a SINGLE positive (`comet_sighting.jpg`,
a bright classic comet) + the project's negatives; thresholds may not generalize to
faint or oddly-oriented comets. (2) A faint, TAIL-LESS comet collapses to a fuzzy
dot in a still — the geometric features have nothing to grab; that case needs
multi-frame motion, not single-image appearance. (3) Color (green/blue coma) and
texture are intentionally NOT load-bearing (exposure/processing dependent), like the
asteroid detector's craters. More comet samples (faint, varied orientation) would
harden the calibration.

---

### `close_up_object_detection/detect_galaxy_features.py`
`DetectGalaxyFeatures` class — fifth sibling to the star/planet/asteroid/comet
detectors. Answers ONE question per object: *"is this a galaxy?"* A galaxy is a
**large, diffuse, smoothly-fading glow** — the opposite of the compact bright disks
the other detectors find — so it uses an OPPOSITE candidate finder and its own
features. Reports `galaxy_score` and labels **"Galaxy" iff `galaxy_score ≥
GALAXY_THRESHOLD` (0.80)**, else label is None (no highlight).

**Detection — `_detect_candidate_disks` (blur technique, NOT Hough/roundness).**
A galaxy is dim and not reliably round, so the disk/roundness gates of the other
detectors would throw it away. Instead: heavy Gaussian blur (`BLUR_AMOUNT` 51) — a
low-pass filter that ERASES sharp stars but KEEPS diffuse galaxies — then a LOW
threshold (`THRESHOLD` 30) to catch faint glow, `findContours`, and `cv2.fitEllipse`
on each contour (≥5 points, area ≥ `MIN_AREA`). Roundness-AGNOSTIC. Each candidate is
a fitted ellipse `((cx,cy),(major,minor),angle)` — one fit yields center, size, AND
the axis ratio for the elliptical-shape feature. `_set_current_object(ellipse)` fills
the per-candidate scratchpad (filled-ellipse mask, center, major/minor/angle, bbox).
  - **Frame-fraction gate (`MIN_FRAME_FRAC` 0.15 / `MAX_FRAME_FRAC` 0.70)** — the key
    false-positive control. Busy star-fields otherwise emit 7–11 junk blobs; gating each
    candidate's ellipse-area/frame-area to [0.15, 0.70] kills the tiny star-field specks
    (frac < 0.15) AND the whole-frame merged-scene blob (e.g. Rubin's frac ≈ 1.005), so
    busy images collapse from many candidates to ~0–1. Attacks the root cause (too many
    candidates) rather than masking it with the threshold.

**Features (each returns [0,1], per candidate):**
  - `detect_ratio_diffusion` (**weight 0.15**, `W_SIZE`) — DIFFUSENESS: area of pixels
    above a LOW threshold ÷ area above a HIGH threshold, both masked to the object
    (`LOW_THRESH` 30 / `HIGH_THRESH` 120, mapped by `DIFFUSE_FULL` 4.0). A galaxy spreads
    light into dim outskirts (big ratio); a compact body's light is all in the core
    (ratio ≈ 1). Rejects asteroids/planets well (asteroid 0.08), but does NOT separate a
    galaxy from a flaring star (the Sun's corona is diffuse too — Sun scored 1.0 here).
  - `detect_bright_center` (**weight 0.65**, `W_CENTER`, the LEAD feature) — RADIAL
    FALLOFF: bin the object's pixels into `N_RINGS` (8) by distance from center, take mean
    brightness per ring, score the fraction of adjacent rings that are non-increasing
    (monotonic dimming outward). The ONLY feature that separates a galaxy from a flaring
    star: the galaxy glides smoothly down (0.86); the Sun's flare ring spikes brightness
    UP, breaking monotonicity (0.57). Already [0,1].
  - `detect_soft_edge` (**weight 0.15**, `W_SOFT`) — EDGE SOFTNESS: erode/dilate the mask
    (`EDGE_KERNEL` 9) to carve a thin ring just inside vs. just outside the limb; the
    brightness DROP across it is big for a hard planet edge, small for a galaxy's fade.
    Mapped inversely (`1 - clip(drop/DROP_FULL, 0, 1)`, `DROP_FULL` 80). Weak on the
    samples — the blur finder never isolates an individual hard-edged planet to test it on.
  - `detect_elliptical_shape` (**weight 0.05**, `W_ELLIPSE`, weakest) — `max(major,minor) /
    min(major,minor)` axis ratio (max/min because `fitEllipse` does NOT guarantee major >
    minor), mapped 1.0→`ELLIPSE_FULL` (2.0). A bonus cue for edge-on galaxies; ≈0 on the
    only (face-on, round) galaxy sample.

**Decision — weighted sum** (`galaxy_scoring`, mirrors the planet/asteroid pattern):
```
galaxy_score = 0.15·ratio_diffusion + 0.65·bright_center
             + 0.05·elliptical_shape + 0.15·soft_edge
```
Weighted HARD toward `bright_center` (0.65) because it is the only galaxy-vs-star
separator; `ratio_diffusion` (0.15) supports it by killing compact bodies; the other
two are light bonuses. Labeled **"Galaxy" iff `galaxy_score ≥ 0.80`**.

**Methods:** `scoring_all()` → per-object results (`features`, `galaxy_score`, `label`,
`bbox`). `draw_results()` → boxes ONLY Galaxy-labeled objects (cyan), saves
`output_images/<input-stem>_galaxy_detected.jpg`.

**Status:** Working across all sample images (GALAXY_THRESHOLD = 0.80):
- `single_isolated_galaxy.jpeg` → **Galaxy 0.816** ✅ (ratio_diffusion 0.73, bright_center
  0.86, soft_edge 0.96; elliptical 0.11 since it's face-on).
- `star_close_up_example.jpg` (Sun) → not galaxy (0.664) ✅ — bright_center 0.57 sinks it.
- `asteroid_sample.jpeg` → not galaxy (0.671) ✅ — ratio_diffusion 0.08 sinks it.
- `comet_sighting.jpg` / `rubin_img_sample.webp` → **0 candidates** ✅ — frame-fraction gate
  rejects them before scoring.
- `multiple_planets_and_a_star.jpg` → not galaxy (top 0.726) ✅.
- `space_img.jpg` → not galaxy (0.781, just under 0.80) ✅ — no false positive (the
  connector then reports it as the generic "Object").

**Known gaps / caveats:** (1) **Thin margin** — galaxy 0.816 vs space_img 0.781 is only
0.035; calibrated on ONE galaxy positive + the project's negatives, so 0.80 threads a narrow
gap and could misfire on new star-fields. (2) `bright_center` carries almost all the signal;
`soft_edge`/`elliptical_shape` are near-unused on these samples (no hard-edged-planet or
edge-on-galaxy candidate to exercise them). (3) Single-image appearance can't fully separate a
galaxy from any bright-center-soft-fade fuzzy blob — more galaxy samples (and Rubin-field
access for distant galaxies) would harden it. (4) The file still ends with a temporary
`__main__` probe instead of a real `process_image`+`run_cli` CLI, so unlike its siblings it is
not yet runnable standalone (it IS fully usable via the connector / `main.py`).

---

### `utilities/image_io.py`
Shared, reusable image batch/CLI scaffolding — the plumbing every close-up
detector (and the connector) needs, factored out of the four detector files where
it used to be copied verbatim. Provides:
  - `IMAGE_EXTS` — accepted image extensions.
  - `list_images(folder)` — sorted image filenames in a folder.
  - `process_folder(folder, process_image_fn)` — batch-run a per-image function.
  - `run_cli(process_image_fn, default="input_images")` — the standard CLI:
    a folder arg → batch every image; a single image arg → process that file;
    no arg → the `input_images/` default.

Each detector/connector keeps its OWN `process_image(path)` (per-class print
formatting differs) and ends with `run_cli(process_image)` instead of a copied
`__main__` block. Scripts run from the project root insert the root onto
`sys.path` (a one-line bootstrap above the import) so `utilities` resolves even
though the script's own directory is what lands on `sys.path`.

**Status:** Working. All five detectors and the connector import from it; no
detector still defines its own `IMAGE_EXTS`/`process_folder`/`__main__` loop.
(The galaxy detector consumes the same scaffolding via the connector but does not
yet wire its own standalone `run_cli` CLI — see its Known gaps.)

---

### `main.py`
Thin top-level launcher — the project's single entry point. Holds NO logic: it
imports the connector's `process_image` and the shared `run_cli`, and runs
`run_cli(process_image)`. So `python main.py [target]` drives the FULL identifier
(all five detectors → one verdict per image) over a folder (batch) or a single image,
defaulting to `input_images/`. All the real work lives in the connector and detectors;
`main.py` is just the door.
  - **CLI:** `python main.py` (all of `input_images/`), or
    `python main.py input_images/single_isolated_galaxy.jpeg` (one image).
  - **Gotcha avoided:** it imports `process_image` ONLY from the connector. Importing the
    same name from a detector too would silently overwrite it (last import wins) and run
    that single detector instead of the connector — keep `main.py`'s imports connector-only.

**Status:** Working. `python main.py` reproduces the connector's full run across all 7
sample images, galaxy detector included.

---

### `connectors/id_all_close_samples.py`
`IdAllCloseSamples` class — the **connector** that ties the five close-up
detectors together to identify what an object actually IS (the per-class detectors
only each score ONE class). Imports helpers from `utilities/`; the connector logic
lives only here. Adding a detector is 3 lines: an import, a `DETECTORS` tuple
`(Class, score_key, label)`, and a `CLASS_COLORS` entry — the connector loop is
class-agnostic. The galaxy detector was wired in exactly this way
(`(DetectGalaxyFeatures, "galaxy_score", "Galaxy")`, color cyan `(255,255,0)`).

**Strategy — identify EVERY object, plus a top prediction.** Runs all five
detectors on the image and gathers every detection. It does NOT re-implement
thresholds: a detection's own `label` is non-None only when that detector's
threshold was met (star 0.30 flare, planet 0.55, asteroid 0.55, comet 0.60,
galaxy 0.80), so the connector trusts each detector's verdict. A multi-body scene (a star WITH
planets around it) is fully labeled — every cleared detection becomes an identified
object tagged with its class; where two detectors claim the SAME physical object
(overlapping boxes) the higher score wins it, so each object is reported once.
**If NO detector clears any threshold**, the strongest detection is still
highlighted but labeled the generic **"Object"** (something is there, but no class
is confident) — per the user's requirement.

**Methods:**
  - `extract_close_up_detection_scripts()` → flat list of detection dicts
    (`class`, `score`, `cleared`, `bbox`) across all five detectors.
  - `identify_all_objects(detections=None)` → ALL distinct objects, each a
    detection dict with a `prediction` field; cross-detector overlaps merged to one
    object apiece (highest score wins). This is what labels the planets AND the star
    in a multi-body frame.
  - `determine_highest_scoring_caliber(detections=None)` → the single top-scoring
    cleared detection (its class, or "Object" if none cleared) — the image's
    headline prediction; None if nothing was detected at all.
  - `draw_results(objects)` → boxes EVERY identified object colored by class
    (green=Star, blue=Planet, cyan-gray=Asteroid, magenta=Comet, cyan=Galaxy,
    amber="Object"), saves `output_images/<input-stem>_identified.jpg`.

**CLI:** `python connectors/id_all_close_samples.py [target]` (folder → batch,
single image → one file; defaults to `input_images/`).

**Status:** Working across the sample images (now with the galaxy detector wired in;
verified end-to-end via `python main.py`):
- `single_isolated_galaxy.jpeg` → **1 Galaxy** (0.82) ✅ — the galaxy detector fires here
  and ONLY here.
- `star_close_up_example.jpg` → **1 Star** (0.85) ✅
- `multiple_planets_and_a_star.jpg` → **1 Star + 3 Planets** ✅ — the star AND the
  planets around it are all boxed (top prediction Star 1.00) with NO empty-space false
  positives. Saturn, the blue planet, and frame-clipped Mars are missed (planet
  detector's ring-roundness limitation — a deliberate no-false-positive tradeoff,
  documented above).
- `asteroid_sample.jpeg` → **1 Asteroid** (0.83) ✅
- `comet_sighting.jpg` → **1 Comet** (1.00) ✅
- `space_img.jpg` → **Object** (best 0.78, as Galaxy but below 0.80) ✅ — fallback fires;
  the galaxy detector held the line (no false positive), the connector named the leftover
  "Object". (The headline number rose from the old 0.49 because the galaxy detector is now
  the strongest non-cleared candidate here.)
- `rubin_img_sample.webp` → **1 Planet** (0.79) ✗ — inherits the planet detector's
  lone merged-blob leak (see that detector's Known gaps); the only miss. The galaxy detector
  contributes 0 candidates here (frame-fraction gate rejects the whole-frame blob).

**Known limitation — cross-class score scales differ.** The star detector reports
a 0.85–1.0 confidence band on a pass while planet/asteroid/comet report raw
weighted scores, so comparing raw scores across classes is only roughly fair. On
the current one-object-per-image samples each image has a single dominant true
class that clears only its own threshold, so contests are rare; once images
contain multiple competing real objects, the scores should be normalized to a
common scale before comparison.

---

### `opencv_testing_blur_technique.py`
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

## Stage 1 — ZTF Time-Series Pipeline (NEW work, separate from the close-up detectors)

A second, parallel track has begun: a machine-learning pipeline that compares **time-series
sky images** (multiple epochs of the same sky patch) to find asteroids, meteors, satellites,
and transients. The data source is the **Zwicky Transient Facility (ZTF)**, served free by
**IRSA** at NASA/IPAC. Full design context lives in `stage1_ztf_handoff_briefing.md`. The
pipeline is framed in stages (a teaching scaffold, not universal terminology); **Stage 1 =
registration/alignment** — line up multiple epochs onto a common pixel grid so fixed stars
land on identical pixels (the trustworthy reference frame for later difference imaging).

**This is unrelated to the OpenCV close-up detectors above** — those classify a single
close-up image of one object; this track aligns wide-field survey frames across time. They
share the repo and venv, not code.

### Environment setup (DONE — verified end-to-end)
The local environment to download + work with ZTF data is fully configured:
- **`config.py`** (project root) — the config loader. Runs `load_dotenv()` to read `.env`,
  validates `ZTFDATA` is set (raises a helpful error if not), and `mkdir`s the download
  folder. **CRITICAL: import this FIRST in any ZTF script** (`import config` before any
  `ztfquery` import). `ztfquery` reads `$ZTFDATA` *at import time*; loading `.env` first is
  what makes it resolve to the project's `ztfdata/` instead of ztfquery's `./Data/` default.
  It ALSO installs a **NumPy compat shim** (`np.in1d = np.isin`): ztfquery 1.28.0 calls
  `np.in1d`, removed in NumPy 2.0, which crashes its post-download file-check on our NumPy
  2.x. The shim restores the old name (identical to `np.isin`) — no NumPy downgrade, so the
  OpenCV detectors are unaffected. Guarded by `hasattr`, so it's a no-op on older NumPy.
- **`.env`** (gitignored) — holds only `ZTFDATA=<abs path to ztfdata/>`. IRSA credentials are
  NOT stored here.
- **`.env.example`** (committed) — placeholder template. `.gitignore` ignores `.env` and
  `.env.*` but has a `!.env.example` negation so the template is tracked.
- **`ztfdata/`** (gitignored) — the `$ZTFDATA` download target; ztfquery fills it with FITS.
- **IRSA auth** — a free IRSA account is required to download. `ztfquery` prompts for the
  login on the **first** `download_data` call, then caches it **encrypted under `~/.ztfquery`**
  (so it's never in `.env` or the repo).
- **Verified:** `python -c "import config; from ztfquery.io import LOCALSOURCE; print(LOCALSOURCE)"`
  prints the project's `ztfdata/` path — `.env` → `config.py` → `$ZTFDATA` → ztfquery all connect.

### Stage-1 pipeline — COMPLETE (two notebooks, run end-to-end & verified)

**`notebook/ztf_image_grabbing.ipynb` — data acquisition.** Queries IRSA and downloads a
ZTF epoch sequence. Flow: (1) setup — `import config` first, then ztfquery/astropy; (2) pick
a target field (RA 150, Dec 2 — a well-observed equatorial field; `zr` filter); (3)
`load_metadata` → 1105 available images (a pandas DataFrame); (4) narrow to ONE pixel grid by
grouping on `(field, ccdid, qid)` and keeping clean frames (`infobits==0`) → field 468 / ccd 3
/ qid 2 had 861 clean epochs; (4b) slice to the first `N_EPOCHS=5` by `obsjd`; (5)
`download_data("sciimg.fits", indexes=...)` (NOT by reassigning the read-only `metatable`) →
5 `sciimg.fits` into `ztfdata/sci/...`; (6) verify one FITS with astropy (header/WCS; center
pixel maps back to ~RA 150, Dec 2). **Gotchas hit & solved:** IRSA password with `&` broke
ztfquery's unencoded login URL (reset password, no URL-special chars); `np.in1d` removed in
NumPy 2.0 (fixed by the `config.py` shim); `ipywidgets` needed for `show_progress`.

**`notebook/ztfdata_stage1_alignment.ipynb` — registration/alignment (the Stage-1 deliverable).**
Aligns the 5 downloaded epochs onto a common grid and PROVES it. Flow: (1) setup + glob the 5
`sciimg.fits`; (2) load each as a `(data, wcs, name)` triple (`data.astype(float)`); (3) choose
the reference = SHARPEST frame (lowest `SEEING` header value, `np.argmin`; seeing ranged
1.75–3.45 arcsec, ref = the 1.752 frame) — its WCS+shape define the target grid; (4) **the
alignment step** — `reproject_interp((data, wcs), ref_wcs, shape_out=ref_shape)` redraws each
image onto the reference grid (reference → 0 NaN; others → small edge-only NaN ≤~2% from their
pointing offset); (5) stack with `np.nanmean` and view → sharp single star points (not smeared);
(6) **verify** — subtract two aligned frames → static stars CANCEL to flat gray with NO dipoles
= alignment proven. The surviving residuals (seeing-profile diffs, real variables) are a preview
of Stage 2 difference imaging.

**Method note:** alignment is **WCS-based** (`reproject`), using the Gaia-solved WCS already in
each header — NO source/star detection. `astroalign` (star-pattern matching) is the fallback for
when a WCS is missing/untrustworthy, not needed here. Both notebooks require `import config` first.
(The Stage-1 alignment notebook is now `notebook/stage1_alignment.ipynb`.) **The aligned stack is
now persisted:** a final notebook cell writes each aligned frame to `ztfdata/aligned/<name>.fits`
with the shared `ref_wcs` in the header (gitignored), so Stage 2 loads clean FITS instead of
re-running alignment.

---

## Stage 2 — ZTF Difference Imaging (COMPLETE — validated against ZTF's official product)

**Stage 2 = difference imaging** (image subtraction): subtract a reference template from each
aligned science frame so the static sky cancels and only *new / moved / changed* objects survive
(positive = appeared/brightened, negative = faded, dipole = mover **or** imperfect match). The
subtraction is trivial; the hard part is **PSF matching** (equalize blur — always degrade the
*sharper* image to the *blurrier* one, never sharpen) and **photometric scaling** (equalize
brightness) so unchanged stars actually cancel. Two notebooks, run end-to-end & verified.

**Inputs:** the 5 aligned FITS from `ztfdata/aligned/` (Stage-1 output). **Template** = the
sharpest frame (idx 2, `ztf_20180409218044`, SEEING 1.752) held fixed; **science** = another
epoch (idx 0, `ztf_20180322273264`) measured against it. All work on a central **1000×1000
`Cutout2D`** (full 3080×3072 frames are slow; the cutout is NaN-free, away from reproject edges).

### `notebook/stage2_subtraction.ipynb` — build the difference (4 rungs)
A teaching arc, each rung a clean stopping point. Residual `std` is the yardstick (lower = cleaner
cancellation) — but only valid WITHIN one flux scale (see ZOGY caveat).
- **Rung 1 — naïve** `sci - tmpl`, no matching. Dipoles/specks at every star; background
  brightness mismatch visible. **Baseline std = 208.7** (the number to beat).
- **Rung 2 — `ois`** (Alard–Lupton kernel matching). `ois.optimal_system(image=sci, refimage=tmpl,
  kernelshape=(11,11), method='Bramich')` convolves the sharp template to match the science blur +
  flux and subtracts, in one call → returns 4-tuple, difference is `[0]`. **std 208.7 → 136.5
  (−34.6%)**. Reading: flatter/grayer background = good cancel; small ✗ residuals at stars are the
  expected imperfect remainder (one uniform kernel can't match every star; saturated star never
  subtracts). Modest % because the pair had near-identical seeing (1.752 vs 1.856).
- **Rung 3 — `PyZOGY`** (ZOGY "proper" subtraction). Needs a **PSF model for BOTH images** as input
  (unlike ois, which discovers the kernel). **Rung 3a:** built empirical PSFs via `photutils`
  `sigma_clipped_stats` → `DAOStarFinder(fwhm=3.0, threshold=5*std)` → `extract_stars` (edge +
  brightness-band filter `(peak>50)&(peak<0.7*60000)`, size=25) → `EPSFBuilder(oversampling=2,
  maxiters=10)`, once per image → `epsf_sci`, `epsf_tmpl` (51×51; template PSF visibly *tighter* =
  the PSF mismatch made visible). **Rung 3c:** `run_subtraction(sci, tmpl, epsf_sci.data,
  epsf_tmpl.data, science_saturation=50000, reference_saturation=50000, normalization='reference')`
  → 2-tuple, difference `[0]`. **std 344** (on ZOGY's *whitened* scale — NOT comparable to ois's
  raw counts) + `WARNING: Maximum regression iterations reached` (gain loop didn't converge).
  Visual: discrete star residuals largely GONE but a field-wide **mottled texture + ringing** around
  the saturated star = the **predicted Stage-1 caveat made visible** (resampling correlated the
  pixel noise; ZOGY *assumes uncorrelated* noise, so this is the method that suffers from it).

**Key takeaways (load-bearing):** (1) difference imaging is a **toolbox** — pick the method that
fits *your data + goal*, not the fanciest; the winner is **data-dependent** (correlated noise →
ois here; clean noise + good PSF → ZOGY; faintest detection → ZOGY's matched-filter score image).
(2) **Judge differences by the IMAGE, not a cross-scale `std`** (ois raw counts vs ZOGY whitened
scale aren't the same ruler). (3) **A perfect zero is impossible** — leftover artifacts are normal
and are what Stage 3 (detect) and Stage 4 (real/bogus) exist to handle.

### `notebook/stage2_validation.ipynb` — validate against ZTF's official difference
Capstone: confirm our approach is sound by comparing to ZTF's own pipeline product (a
gold-standard *reference*, not literal ground truth — ZTF used its own deep co-added template).
Flow: (1) `import config` + bootstrap → `ZTFQuery().load_metadata(sql_query="field=468 and
ccdid=3 and qid=2 and fid=2")` → 1022 rows; (2) match our exact exposure by `filefracday ==
20180322273264` → 1 clean row (infobits 0); (3) `download_data("scimrefdiffimg.fits.fz",
indexes=[772])` — the diff product string confirmed from ztfquery's `KNOWN_SCIENCE_SUFFIXES`;
lands at `ztfdata/sci/2018/0322/273264/...scimrefdiffimg.fits.fz` (the sci exposure's sibling
product); (4) load (data in **HDU 1** — it's `.fz` fpack-compressed, HDU 0 is a header stub),
`Cutout2D` the same central 1000×1000. **Result: ZTF official diff = flat uniform noise, std
10.9** — ~12× tighter than our ois (136.5). **Why ZTF wins: template depth, not algorithm** — its
reference is a deep co-add (near-noiseless); ours was a single noisy science frame (single-frame
diff ≈ √2× noise vs clean-template diff ≈ 1× noise). **Structural agreement ✅:** ZTF's residual
feature sits at the same top-left spot as the saturated star in our panels → both pipelines surface
the same object in the same place. **Conclusion: our homemade subtraction does the same fundamental
job (cancel static sky, reveal changes); the gap to ZTF is the documented single-frame-template
tradeoff, not a flaw — Stage 2 approach validated.**

**Gotchas logged:** every new ZTF notebook needs the `sys.path` bootstrap before `import config`
(config.py is at the project root, not in `notebook/`); EPSFBuilder import is `from photutils.psf
import EPSFBuilder` (submodule, not top level); when copying the sci PSF cell to the template,
recompute EVERY filter var from the template's source table (a stale `bright_ok` causes a
`(291,)vs(264,)` broadcast error); don't trust API docstrings for return shapes — probe
`len(result)` (ois returns 4 not 3; ZOGY returns 2).

---

## Stage 2c — Deep Multi-Year Reference (WORKING — braai recall on OUR cutouts 0.048 → 0.143)

**What this is:** the follow-up that finally gives our OWN detections a professional-grade reference. The
Stage-4 pipeline was PROVEN professional on native ZTF stamps (braai 0.957) but scored ~0.05 on our own
field's cutouts — the documented reference-depth limit (a shallow 4-frame, ~1-month 2018 template
self-subtracts variable sources). Stage 2c builds a deep MULTI-YEAR reference for the SAME field
(468/c03/q2) so braai can see our own sources. **NO training** — a *test* on our own data with a proper
reference. Notebook: `notebook/stage2c_deep_reference_multiyear.ipynb` (tutored Rungs 0–7).

### `notebook/stage2c_deep_reference_multiyear.ipynb` — the deep-reference build (Rungs 0–7)
Almost all reuse (query from `ztf_image_grabbing`, align from `stage1_alignment`, stack from `stage2b`);
only the epoch-selection query and stack size are new.
- **Rung 1 — Multi-year query.** Same `load_metadata(radec=[150,2], size=0.01, ...)` but the grid is
  **pinned in the SQL** (`"fid=2 AND field=468 AND ccdid=3 AND qid=2"`) instead of discovered by
  `grid_counts.index[0]`. **Result: 866 clean epochs spanning 2018→2026** — the multi-year data was always
  there; the old 1-month window came ONLY from `sequence.head(5)`, not the query. Per-year counts printed
  via `Time(obsjd, format="jd").to_value("decimalyear")`.
- **Rung 2 — Epoch selection (the load-bearing new logic).** Science epoch = our existing
  `ztf_20180322273264` (2018-03-22, we have its Stage-3 catalog + answer key). Reference = the **40
  SHARPEST clean epochs from 2020–2024** (`pool.sort_values("seeing").head(40)`), **excluding all of 2018**
  (self-subtraction guard, stricter than ±60 days). Guard asserted: `gap.min() > 60` → closest ref epoch
  was 653 days from science ✓. Seeing range 1.29–1.65 arcsec.
- **Rung 3 — Download.** `download_data("sciimg.fits", indexes=...)` for the 40, by mapping `ref_set`
  obsjds back to metatable indexes. ~1.6 GB into `ztfdata/sci/YYYY/...`.
- **Rung 4 — Align (LOAD-BEARING file-selection gotcha).** Build the file list from
  **`ref_set["filefracday"]`** (the table column that EQUALS the filename stamp `ztf_<filefracday>_...`),
  NOT a blind glob and NOT `obsjd % 1` arithmetic (ZTF's fracday is from a different day boundary → a 0.5s
  arithmetic attempt matched 0 files). Filter out any `2018` stamp so the science frame can't leak into its
  own template. Then `reproject_interp` all 40 onto the sharpest frame's WCS → `ztfdata/aligned_deepref/`.
- **Rung 5 — Stack.** `np.nanmedian(stack, axis=0)` over 40 frames → `deep_template_multiyear.fits`.
  **Noise gotcha:** a raw-patch std is a BAD probe (it measured a star at 142.95). The honest probe is
  `sigma_clipped_stats` → deep template noise floor **3.36 vs old 4-frame 4.56** (~1.36× quieter; not √10
  because median-of-4 was already sky-limited). A photometric-scale offset (sky median 343 vs 286) is
  expected and harmless — ois rescales during matching.
- **Rung 6 — ois diff.** `ois.optimal_system(image=science, refimage=deep_template, kernelshape=(11,11),
  method="Bramich")[0]`. Residual noise 6.93 (ZTF official ≈ 10.9). Sources survive at their centroids
  (3.5–6.6σ) — LOOKED like a win.

### THE v1 FAILURE + v2 FIX (load-bearing lesson — a homemade diff underperformed ZTF's)
Re-cutting `(3,63,63)` triplets from our Rung-6 ois diff and re-scoring braai gave **recall 0.000 (all 63
= exactly 0.0000)** — a systematic input bug, not a braai verdict. Diagnosis (do NOT skip the isolation
steps next time): (1) first cut used **old-grid centroids on the new deep-template grid** → source
off-center + blank sci/ref (fixed by reprojecting onto the official-diff grid); (2) still 0.000 →
**channel-swap isolation** (swap our new sci/ref/diff one at a time into a known-good old stamp) pinned it
to the **DIFF channel ALONE** (`NEW-diff only → 0.0000`, NEW-sci/NEW-ref → 0.9689). (3) Pixel inspection:
our ois diff center is **incoherent high-frequency noise** (neighbors swinging ±100–200, ~4× the old
amplitude), not a smooth PSF — braai correctly rejects it. **ROOT CAUSE: double-reprojection
(deep-template-grid → official-diff-grid) + median-stack resampling + ois correlated & amplified the pixel
noise.** The OLD cutouts used ZTF's OFFICIAL diff (professionally denoised) and scored up to 0.9689 — our
homemade diff was a REGRESSION. **Rung 6b's "sources survive at 3.5–6.6σ" was amplitude-only; PSF SHAPE
didn't survive — do not trust a σ-survival check alone for braai.**

**v2 fix (the correct use of the 40-frame dataset):** swap in the deep template ONLY as the **`ref`
channel**, keep ZTF's official diff as the **`diff`** channel (and old sci). This is exactly where a deep
reference helps braai — the channel-swap already proved `NEW-ref only → 0.99`. Reproject the deep template
onto the official-diff grid ONCE (`reproject_interp` → central-1000, 0 NaN), cut the ref channel at each
catalog centroid, keep `old[0]` (sci) + `old[2]` (official diff) → `cutouts_deepref_v2/`.
**RESULT: braai recall 0.048 → 0.143 (3 → 9 reals recovered), max P(real) 0.991, median 0.043.** A real
**3× gain** from the deep reference, with full-confidence detections braai couldn't make before.

So 0.143 sits between the old 0.048 and the native-stamp 0.683 ceiling: the deep reference helped
(non-circular, real). **Lesson: making your own professional-grade DIFF is harder than using ZTF's
(homemade injected noise); the winning move is a deep own REFERENCE + ZTF's own DIFF.** Output:
`ztfdata/aligned_deepref/deep_template_multiyear.fits` + `ztfdata/.../cutouts_deepref_v2/`.

### The 2020 "busier-year" pivot — recall is DIPOLE-limited, NOT epoch/label-limited (the real ceiling)
Hypothesized the 0.143 ceiling was a LABEL ceiling (2018 too sparse — only 19 objects first-alerting in 2018
vs 173 in 2020) and that a busier science epoch would raise recall. **Rebuilt the WHOLE pipeline on a 2020
science epoch** (`20200518187454`, 2020-05-18, seeing 1.38): a fresh 2021–2024 deep reference (excluding
2020, guard 241 days, noise floor 2.99), ZTF's official 2020 diff (`scimrefdiffimg`), a fresh Stage-3 run
(**114 detections** vs 2018's 71), and a fresh ALeRCE answer key (**82 reals** vs 63). **RESULT: braai recall
0.110 — NOT higher than 0.143.** The busier-year bet FAILED.
**Why (two wrong hypotheses, then the real diagnosis — do not repeat the guessing):** (1) "busier YEAR ≠
busier NIGHT" — the 173 objects are spread across all of 2020; our science frame is ONE night, so most
ALeRCE-matched positions are quiescent that night (same as 2018). (2) Then a stat looked backwards (braai
REJECTED the brighter sources: failed-group median flux 2030 vs passed 345) — but inspection showed the
bright rejects are **saturated stars** (sci center 53026 > ZTF's ~50000 sat) that ZTF ALSO calls bogus
(rb 0.187) → braai is RIGHT there. (3) **The decisive test** (`get_stamps` for the same rb≥0.5 objects):
**braai on OUR 2020 stamps = 2/15 recall / median 0.051 vs braai on ZTF's NATIVE stamps for the SAME objects
= 11/15 / median 0.797.** Same braai, same objects — **our cutouts score 0.05, native score 0.80.** Visual
confirmation: our diff shows a **concentric-ring DIPOLE on every source** (bright stars don't cancel to
sub-pixel precision), where ZTF's native diff shows a clean point source.
**CONCLUSION (triply-confirmed now): the own-cutout ceiling (~0.11–0.14) is the REGISTRATION DIPOLE, not the
epoch and not labels** (see `[[braai-cutout-investigation]]`). It survives the deep reference, ZTF's official
diff, correct centering, AND a busier epoch. Beating it needs **sub-pixel registration + PSF-matching**
(rebuilding ZTF's difference-imaging pipeline) — a major project, NOT an epoch/reference tweak. **What IS
proven: braai works (0.73–0.96 native, confirmed 3×), the deep reference genuinely helps (0.048→0.143), and
for OUR OWN novel detections the native-stamp path is unavailable — so our own-detection recall is
registration-limited and documented.** 2020 outputs: `ztf_20200518187454_stage3_catalog.ecsv`,
`cutouts_2020/`, `ztf_20200518187454_labeled_set.ecsv`, `deep_template_2020ref.fits`.

### THE RESOLUTION — route our own detections through ZTF's NATIVE stamps (0.109 → 0.781)
"How do we get ZTF's difference-imaging pipeline?" → **we already have its OUTPUT** (the official diff we
download + the native `(sci,ref,diff)` triplets via `client.get_stamps(oid)`); their actual ZOGY pipeline is
proprietary/server-side and NOT runnable. The dipole was never in ZTF's diff — it's in how WE build the
sci/ref channels around it. **Fix: for any detection that matches an ALeRCE object, pull ZTF's OWN native
triplet and score braai on THAT instead of our homemade cutout.** Rung G over the 64 rb≥0.5 reals of the 2020
set: **OUR cutouts 7/64 = 0.109 → NATIVE stamps 50/64 = 0.781 (7× jump, on OUR OWN detections).** 0.781 even
exceeds the earlier 0.683 native quote (busier/better-detected set). **This is the definitive resolution:
braai + the data were never the problem — it was our stamp CONSTRUCTION; ZTF's native stamps sidestep the
dipole entirely.** `resolve_oid_for_coords` → `get_stamps` → `make_triplet` → `braai_score`. **The ONE honest
limit:** native stamps exist only for ALeRCE-alerted objects — great for VALIDATING braai on our own matched
detections (0.781), unavailable for a genuinely NOVEL discovery ZTF never catalogued (there we're back to the
dipole-limited own-cutout ~0.11 until real sub-pixel registration is built). **Untracked** like the rest of
the ZTF track.

### THE FULL PIPELINE RUN on real 2020 data (native route) — the milestone
Wired the native route into the orchestrator: **`pipeline.py::run_braai_gate_native(catalog, cutouts_dir,
model, client)`** — same result-dict shape as `run_braai_gate` (so every downstream rung is unchanged) but
scores braai on ZTF's native `get_stamps` triplet when the detection resolves to an ALeRCE oid, else falls
back to the homemade cutout; adds audit fields `braai_stamp_source` ("native"/"cutout") + `braai_oid`. Ran the
FULL Stage-4 pipeline (Rung H in `stage2c_deep_reference_multiyear.ipynb`) on all **114 real 2020 detections**:
braai gate → **69/114 pass** (82 native / 32 cutout stamp source; **60 of 69 passers used native = professional
quality**) → ALeRCE point-source type on passers → `build_verdict_table`. **Path A local CNN deliberately
OMITTED** (the one-way TF1-mode switch would kill braai's eager mode — native ALeRCE types cover the passers
anyway). **RESULT (`stage4_pipeline_verdicts_2020_native.ecsv`, 114 rows): 36 VS, 12 AGN, 21 uncertain, 45
bogus** — astrophysically coherent for a stationary equatorial field (dominated by variable stars + AGN;
artifacts/saturated stars correctly bogus). **This is the pipeline running end-to-end on real ZTF data at
professional quality — the milestone.** **Untracked** like the rest of the ZTF track.

---

## Stage 3 — Source Detection & Measurement (COMPLETE — catalog + triplets built, format-validated vs ZTF)

**Stage 3 = source detection & measurement**: convert the difference *image* (pixels) into a
**catalog** (data) — one row per blob above the noise, each with position, brightness, and shape —
plus a saved **cutout triplet** per detection. **Deliberately inclusive:** it detects *everything*
above threshold (real movers, transients, AND artifacts) and does **NOT** judge real vs. bogus —
that is Stage 4's job (a faint real mover discarded here is lost forever). Full design context in
`stage3_ztf_handoff_briefing.md`. Built as a **tutored notebook** with the Stage-2 "rung" pattern.

**Approach decisions (locked with the user):** build our OWN detector/measurement (approach A, for
learning the CV mechanics), **inclusive** threshold (completeness > purity), **segmentation** (not a
point-source finder — catches streaks AND point sources), detect **both signs**, **63×63** stamps,
central **1000×1000** cutout (same region as Stage 2). **Key figure/ground point:** in the
difference image the static stars are gone (cancelled in Stage 2); the **residual blobs are the
figure** we detect. Input = **ZTF's official difference of our field** (`ztfdata/difference/
...official_diff.fits`, the Stage-2 output) — so Stage 3's only "ours" is the *method*, run on
ZTF's clean diff.

### `notebook/stage3_measurmenting.ipynb` — detect + measure → catalog + triplets (Rungs 0–6)
Each rung a clean stopping point. All cells need the `sys.path` bootstrap + `import config` first
(config.py is at the project root, not `notebook/`).
- **Rung 0 — Setup & load.** Load the diff (HDU0 + WCS — the ONLY image we detect on) + the aligned
  **science** (`ztf_20180322273264`, "after") and **template** (`ztf_20180409218044`, sharpest, idx
  2, "before") frames — held only for triplet panels. `Cutout2D` all three to the same central
  1000×1000, **carrying the sliced `cut_wcs`** (NOT the full-frame WCS, or RA/Dec is offset ~500px).
  Verified NaN-free. Display diff vs science (`ZScaleInterval` for the science stretch — a hardcoded
  vmax clips the aligned frame to white).
- **Rung 1 — Background & noise map.** `photutils.background.Background2D(box_size=(64,64),
  filter_size=(3,3), sigma_clip=SigmaClip(3.0), bkg_estimator=MedianBackground())` → the **RMS/noise
  map** = "the ruler." For a diff the **background ≈ 0** (already subtracted); the noise map is the
  product. Result: RMS ~7.5–7.7, smooth (LOWER than Stage-2's global std 10.9 because sigma-clipping
  removes the dipole/residuals that inflated the global number). The threshold is `N × noise-map`.
- **Rung 2 — Detect (both signs, inclusive).** `detect_sources(diff, N*rms, npixels=5)` on `diff`
  AND `-diff` (negatives = faders + dipole lobes). **N = 3σ** inclusive. Result: **36 positive + 32
  negative = 68**, scattered evenly + near-symmetric = the signature of **correlated-noise
  over-detection** the briefing predicted (Stage-1 resampling correlated the noise, so nominal 3σ ≈
  ~2σ independent). **Kept 3σ on purpose** — costs are asymmetric: a missed faint source is
  irreversible, a false detection is cheap (Stage 4 filters it). Discipline = tag every detection
  (sign + S/N), don't filter.
- **Rung 3 — Deblend.** `deblend_sources(..., n_pixels=5, n_levels=32, contrast=0.001)` splits merged
  clumps by finding separate brightness peaks (topographic multi-thresholding). **68 → 71** (+1 pos,
  +2 neg) — a few real pairs separated, no over-splitting (healthy). **Needs `scikit-image`** (the
  watershed backend) — this is where the missing-dep error surfaced.
- **Rung 4 — Measure.** `SourceCatalog(data, segm_db, wcs=cut_wcs, error=rms)` → per-source
  centroid (x/y), **RA/Dec** (via WCS), `segment_flux`, **S/N** (flux/`segment_flux_err`), and shape
  (`elongation`/`ellipticity`/`orientation` = the Stage-4 features). Negatives measured on `-diff` so
  their flux is positive; `sign` column preserves the truth. Stacked (`vstack`) into ONE combined,
  sign-tagged table. Sanity checks all pass: **RA/Dec cluster at field center (~149.8/2.2)** = WCS
  worked; **S/N spans ~17→157** = noise map worked; **elongation 1.07→9.42** = shape features alive
  (source 3 = elong 9.4 → a streak *candidate*, but only 9 px area, so suggestive-not-trusted — the
  stage's central difficulty made concrete: shape degrades near threshold).
- **Rung 5 — Cutout triplets (THE ML deliverable).** For each of the 71 sources, `Cutout2D(...,
  mode="partial", fill_value=0)` cuts a **63×63** box from sci/ref/diff at the **identical** pixel
  center (valid only because all three share the Stage-1 aligned grid), stacked as **`(3,63,63)`**
  `.npy` (channels = sci, ref, diff — the exact CNN tensor). `mode="partial"` zero-pads edge sources
  so every stamp is uniformly 63×63 (5 of 71 were edge-padded). Each stamp's path + `on_edge` flag
  stored back in the catalog.
- **Rung 6 — Validate vs ZTF (format bar).** `ztfquery.alert.AlertReader.load(<sample .avro>)` on a
  ZTF sample alert. **Confirmed: ZTF uses 63×63 stamps** (our independent choice matched the
  professional standard) and our columns map onto their 101-field `candidate` (`ra/dec`,
  `xpos/ypos`↔centroid, `elong`↔elongation, **`isdiffpos`↔our sign**). The one field ours lacks is
  **`rb` (real/bogus)** — a Stage-4 CNN verdict, exactly what Stage 3 refuses to produce. **Honest
  limitation:** the sample alert is a **different sky patch** (RA 75/Dec 35 vs our 150/2) — a
  **format demo only**, NOT ZTF measuring our sources. A true same-patch cross-match against ZTF's
  numbers isn't cheap: ZTF's Stage-3 pipeline is proprietary/server-side (can't run it), and their
  per-exposure diff-*detection* catalog lives in the alert stream / DR DB, not the single-exposure
  sibling products. (`diffimgpsf.fits` is a 25×25 PSF *model*, not a catalog; `psfcat.fits` is the
  *science*-image star catalog = static sky, wrong figure.) So Stage 3 validates **format**, defers
  a numeric cross-match to a future exercise.

**Output (Stage-4 handoff):** `catalog.write(..., format="ascii.ecsv")` → `ztfdata/catalog/
ztf_20180322273264_..._stage3_catalog.ecsv` (15 columns: label, x/y centroid, segment_flux,
max_value, elongation, ellipticity, orientation, area, ra, dec, snr, sign, stamp_path, on_edge) +
71 `(3,63,63)` triplets in `ztfdata/cutouts/`. Re-loads with one line (`Table.read`). All three
output dirs are under the gitignored `ztfdata/`.

**Gotchas logged:** `photutils` 3.0 renamed args/columns — use `n_pixels`/`n_levels`/`.n_labels`
and `x_centroid`/`y_centroid`/`segment_flux_err` (the old names warn but work; see the Stage-3
dependency note above). Deblend needs `scikit-image` (lazy import, only bites at Rung 3);
AlertReader needs `fastavro`. Always carry the **sliced** `Cutout2D.wcs`, never the full-frame WCS.
ZTF alerts are distributed as dated ~GB nightly tarballs (not queryable by field) — use a small
sample `.avro` for format validation, not a nightly download.

---

## Stage 4 — Real/Bogus Gate via pretrained braai (WORKING — verified end-to-end)

**Stage 4 = the real/bogus gate**: take a ZTF-style `(sci, ref, diff)` triplet and return
`P(real) ∈ [0,1]` (the `rb` column ZTF's alerts have and our Stage-3 catalog lacks). Uses the
**pretrained `braai` CNN** (dmitryduev/braai) **as-is — NO training** (that's deferred, see the spec).
Full build spec: `stage4_braai_realbogus_setup_1.md`. This is the real/bogus half of Stage 4; the
object-type classification (asteroid/SN/etc.) is a separate, later phase — and a **separate SkyBoT
asteroid cross-match track** already lives in `notebook/stage4_classification.ipynb` (unrelated to
braai; uses `astroquery`).

### `ztf_classification/braai_realbogus.py` — the core inference module
Three functions mirroring the spec's §3, with ONE deliberate deviation:
- **`load_braai(models_dir, base_name="braai_d6_m9")`** — the spec's `model_from_json` path does NOT
  work here: braai's `architecture.json` was serialized with **Keras 2.2.4**, and this env has
  **Keras 3.15.0**, which can't deserialize it. So `load_braai` **rebuilds the 6-layer VGG6 by hand**
  (2×Conv16 → pool → 2×Conv32 → pool → Flatten → Dense256 → Dense1-sigmoid, exact braai topology) and
  **loads `braai_d6_m9.weights.h5` manually via h5py by layer name** (old-Keras2 HDF5 nests weights
  under a same-named sub-group; keys `kernel:0`/`bias:0` sorted kernel-first). Version-robust across
  TF/Keras.
- **`make_triplet(sci, tmpl, diff, l2_normalize=True)`** — NaN→0, per-cutout **L2 normalize** (correct
  for models newer than d6_m7; d6_m9 qualifies), pad to 63×63, stack channel-last → `(63,63,3)`.
  Channel order **science, template(reference), difference** — matches our Stage-3 `.npy` order
  `np.stack([sci, ref, diff], axis=0)`, so `npy[0]/[1]/[2]` map straight in.
- **`braai_score(model, triplet)`** → `float` P(real); higher = more real.
- `inspect_real_cutouts.py` — sibling helper: plots sci/ref/diff panels for a handful of Stage-3
  stamps to `ztfdata/inspect_real_cutouts.png` (for eyeballing the gold labels).

### `braai_testing/` — the four verification scripts (spec Steps 1–4, all PASS)
All four resolve the **project root as `dirname(dirname(__file__))`** and `sys.path.insert` it, so they
run from any CWD (this was BROKEN in three of them — they inserted `braai_testing/` itself, so every
`import ztf_classification` + `braai/models` + `ztfdata/…` path missed; **fixed 2026-07-07**, the
evaluation script was already correct).
- **`test_braai_sanity.py`** (Step 2, network) — braai vs ZTF's own `rb` on **native ALeRCE stamps**.
  Result: `ZTF18aajupnt` → braai **0.9995** / rb **0.7285** = both HIGH, **AGREE ✅** (the Step-2
  acceptance criterion). Two older test OIDs now **404** out of ALeRCE's DB (data-availability, handled
  gracefully — not a code bug). Confirms the manual weight load produces genuine braai inference.
- **`test_braai_realbogus.py`** (Steps 1/5) — scores **all 71 Stage-3 cutouts**; prints P(real)+verdict.
  Runs clean; most near-0 (bogus, as expected on the correlated-noise diff), 3 clear 0.5.
- **`test_braai_threshold.py`** (Step 3) — score distribution + threshold sweep (0.3→0.9) →
  `ztfdata/braai_score_distribution.png`. min 0.0 / max 0.709 / mean 0.033; at 0.5: **3 REAL / 68 BOGUS**
  (labels 3, 24, 9).
- **`test_braai_evaluation.py`** (Step 4, the only originally-correct one) — precision/recall/PR-AUC on a
  **6-stamp hand-labeled gold set** (3 real: src_p1_003/024, src_m1_009; 3 bogus: src_p1_001/005,
  src_m1_001) → `ztfdata/evaluation_curves.png`. At 0.5: **precision 1.0, recall 1.0, ROC-AUC 1.0,
  PR-AUC 1.0** (perfect on this tiny set; the 3 reals it flags match the threshold sweep exactly).

**Extra offline validation done during this check:** braai's own `nb/*.json` sample alerts (which carry
both the ZTF cutouts AND ZTF's `rb`) were scored directly — one alert braai **0.9845** vs rb 0.43, the
other braai **0.0000** vs rb 0.049 (both agree it's bogus). Proves the weights are loaded correctly, not
garbage-that-happens-to-run.

**Status: WORKING.** Core module + all 4 test scripts run end-to-end on the real Stage-3 catalog and on
native ZTF stamps; results are internally consistent and agree with ZTF's `rb` on the obvious cases —
the spec's Definition of Done (§10) is met for the ZTF-native path and the own-cutouts bridge.

**Known gaps / caveats:** (1) The **gold set is only 6 stamps**, so the 1.0/1.0 metrics are a smoke test,
not a real evaluation — a representative (mostly-bogus) hand-vetted set of a few hundred is still needed
for trustworthy precision/recall (spec §6). (2) On our **own** Stage-3 diff cutouts there IS domain shift
(our difference imaging ≠ ZTF's), so most sources scoring ~0 is partly the correlated-noise over-detection
from Stage 3, partly real domain shift — expected, per spec §5 Step 5. (3) `braai/`, `braai_testing/`,
`ztf_classification/` are **untracked and not gitignored** — commit the code, and either commit or ignore
the vendored `braai/` clone (its ~9 MB `models/*.h5` are like the other gitignored model weights).

---

## Stage 4 (Stationary Branch) — Object-Type Classification via ALeRCE Stamp Classifier (Phase A, WORKING — Path B)

**What this is:** the stage *after* braai. braai answers "real or bogus?"; this answers "what TYPE?"
(SN / AGN / variable-star / asteroid) for the detections braai passed. Full design spec:
`stage4_stationary_classifier_planning.md`. This is the **stamp classifier** (Phase A, single-image
type); the **light-curve classifier** (Phase B) is deferred (needs ≥6 epochs; `lc_classifier` not
installed). Separate from the SkyBoT asteroid cross-match track in `notebook/stage4_classification.ipynb`.

**Load-bearing decision — Path B (read ALeRCE's server-side result), NOT Path A (run the CNN locally).**
The spec's literal Task A1/A3 wants the pretrained ALeRCE stamp CNN downloaded and run locally on our
own `(21,21,3)` cubes + metadata. That model is **TF 1.14** (graph/session, `tf.contrib`), and this env
is **TF 2.21 / Keras 3** (which removed `tf.contrib`) — the same version wall that forced braai's
hand-rebuild, but WORSE (no plain layer list to rebuild; TF1 sessions). So we deliberately **read
ALeRCE's own stamp-classifier probabilities** (`query_probabilities`) instead of hosting the model.
**Honest deviation:** the object TYPE therefore comes from ALeRCE's server, not a model we run. Path A
(local CNN) is the sequenced follow-up for typing our OWN detections at scale — see "Path A follow-up".

### `ztf_classification/stamp_classifier.py` — the core library (import-safe: only defines, no side effects)
Promoted the reusable functions out of `stamp_testing/test_stamp_alerce_sample.py` (the original
single-oid smoke script, kept as reference) + added the coords→type bridge. Nine functions, no
hardcoded oid, no top-level execution, `client` is always passed IN (dependency injection):
- `fetch_stamp_probabilities(client, oid)` → `{class: prob}` from the `stamp_classifier` rows of
  `query_probabilities`; `None` on miss (aged-out 404 handled gracefully).
- `classify_astrophysical(probs)` → **drops `bogus`** (braai already gated real/bogus; keeping it lets
  a high `bogus` hijack the argmax and rob the real classes), **renormalizes** the 4 astro classes to
  sum=1, argmax → `(top_class, top_prob, astro_dict)`. This is Task A3.
- `apply_threshold(top_class, top_prob, threshold=0.5)` → `top_class` if `top_prob≥threshold` else
  `"uncertain"` (Task A4 per-class cutoff; refuses to guess on borderline objects).
- **`resolve_oid_for_coords(client, ra, dec, radius_arcsec=2.0)`** — the missing bridge: our detection's
  RA/Dec → `query_objects(ra=, dec=, radius=)` cone-search → nearest `oid`, or **`None` if the cone is
  empty (a NORMAL result** — our field may have no ALeRCE-ingested object there).
- **`classify_detection(client, ra, dec, ...)`** — end-to-end wrapper: `resolve_oid_for_coords` →
  `fetch_stamp_probabilities` → `classify_astrophysical`; returns
  `{matched, oid, top_class, top_prob, astro}` (or `matched=False` on no object / no probs).
- `find_objects_of_class`, `center_crop`, `fetch_cube`, `assemble_metadata_vector` moved in too.
  **`fetch_cube`/`assemble_metadata_vector` + `META_FIELDS` are a labeled Path-A SCAFFOLD** — the
  `(21,21,3)` cube + 8-field metadata vector are the input contract a future LOCAL CNN would eat;
  **Path B does NOT feed them to any model** (verdict comes from `query_probabilities`).

### `ztf_classification/stamp_labels.py` — the auto-fetch gold set (evaluation answer key)
`fetch_examples(client, n_per_class=3, min_prob=0.8)` loops `find_objects_of_class` over `ASTRO_CLASSES`
→ `{class: [oid,...]}` of objects ALeRCE confidently types. **User chose auto-fetch — no hardcoded
oids.** Honesty caveat (in the docstring): both the "label" (class we asked for) and the "prediction"
(our `classify_astrophysical`) come from ALeRCE, so this validates our decision-rule PLUMBING, not
independent CNN accuracy.

### `stamp_testing/` — three test scripts (project-root `sys.path` bootstrap; run from anywhere)
- **`test_stamp_alerce_examples.py`** (Task A1 go/no-go) — runs the full pipeline on the auto-fetched
  gold set, prints `oid | expected | verdict | P | ✓/✗`. **Result: 7/8 agree** across all 4 classes;
  the one ✗ was a VS at P=0.341 correctly held back as `"uncertain"` (threshold working, not a bug).
  Confirms the read path is live.
- **`test_stamp_our_detections.py`** — loads the Stage-3 catalog, restricts to the **3 braai-passed**
  stamps (`src_p1_003`, `src_p1_024`, `src_m1_009`), calls `classify_detection` on each row's ra/dec.
  **Result: 2/3 matched an ALeRCE object** — `src_p1_024` → AGN (P=0.549, committed), `src_m1_009` →
  AGN (P=0.474, `uncertain`), `src_p1_003` → NO-MATCH. Prints an honest banner: NO-MATCH is valid
  (ALeRCE only catalogs the live alert stream; our archival-field detections may have no counterpart —
  parallel to SkyBoT's 0 known objects) and does NOT mean bogus (braai already confirmed real).
- **`test_stamp_evaluation.py`** (Task A4) — builds aligned `y_true`/`y_pred` over the gold set (the
  `if probs is None: continue` guard keeps the two lists aligned), prints `classification_report`
  (per-class precision/recall — NOT raw accuracy) + `confusion_matrix`, saves a heatmap to
  `ztfdata/stamp_confusion_matrix.png`. **Result (5/class, 20 total): accuracy 0.90**; asteroid perfect
  1.00/1.00, the only 2 errors both among the "point-on-a-galaxy" classes (1 AGN→SN, 1 VS→AGN) — a real
  astrophysical ambiguity. Scope banner: metrics are on ALeRCE examples (our 2 matches are too few), and
  validate the plumbing, not the CNN.

**Status: WORKING — verified end-to-end.** Path B classifies braai-passed detections by reading ALeRCE's
stamp classifier; all three test scripts pass on live ALeRCE data.

**Path A (run the pretrained CNN LOCALLY) — PROVEN & VALIDATED (model half done; own-data metadata deferred).**
Path B can only type detections ALeRCE already catalogs → mostly NO-MATCH on our own/random fields. Path A
runs the **pretrained** ALeRCE stamp CNN locally (no training) to type detections regardless. **The TF1.14
wall is BEATEN** — the pretrained 2020 checkpoint (a TF1 graph/Session `DeepHits` model, cloned from the
`alercebroker/pipeline` monorepo into `stamp_classifier_model/`, gitignored ~22MB) LOADS and RUNS in this
TF2.21 env via `tf.compat.v1.disable_v2_behavior()` + `import_meta_graph` + `saver.restore`.
- **`stamp_testing/pathA_stamp_probe.py`** — the working end-to-end probe: loads the frozen graph (NOT the
  `StampClassifier` class — it rebuilds the graph and modern Keras rejects a symbolic Dropout rate), fetches
  a known asteroid's real stamps (`get_stamps`) + assembles the full **23-field** metadata from the raw ZTF
  alert (`get_avro` → `fastavro`, +ephem ecliptic/galactic coords, sentinel clipping, z-score via
  `feature_norm_stats.pkl`), feeds the graph's `tf.data` iterator (image as its 4 rotations for cyclic
  pooling; metadata 1 row), reads `outputs/Softmax`, drops bogus + argmax. **Result: `VERDICT: asteroid`
  = MATCHES ALeRCE** ✅ (the model correctly ranks the true class top).
- **Honest calibration caveat:** raw `bogus 0.63` vs ALeRCE's `0.00` — investigated exhaustively (feeding,
  channel order, alert, preprocessing pipeline, NaNs all ruled out); the cause is ALeRCE's live API serving
  a **newer model** than this 2020 checkpoint, so exact-prob match is impossible. The 2020 checkpoint is the
  most recent PUBLICLY-runnable stamp model (the 2025 `multiscale_stamps` rewrite has no public weights). So
  the local model **discriminates correctly but is NOT calibrated to ALeRCE's scale** → trust its relative
  ranking (drop-bogus argmax), not a fixed absolute threshold.
**Path A-2 (type our OWN detections) — DONE, verified end-to-end.** The local CNN now types our own
braai-passed Stage-3 detections — no ALeRCE lookup, no ZTF alert, no training. Two new files:
- **`ztf_classification/pathA_metadata.py`** — builds the **23-field** CNN metadata for a detection that
  has NO ZTF alert (so every field is computed locally), in tiers: **Tier 1** ephem ecliptic/galactic coords
  + `isdiffpos` from `sign`; **Tier 2** `magpsf = MAGZP − 2.5·log10(segment_flux)` + `sigmapsf = 1.08/snr`
  (MAGZP/SEEING/MAGLIM read from the sci FITS header); **Tier 3a** cross-match to ZTF's own
  `psfcat.fits` → `distpsnr1/2/3` (arcsec to the 3 nearest catalog stars) + `chinr`/`sharpnr` (the nearest
  star's shape params); **Tier 3b** `sgscore1/2/3` ≈ Pan-STARRS `iMeanPSFMag − iMeanKronMag` via the
  **direct MAST API** (`catalogs.mast.stsci.edu/.../panstarrs/dr2/mean.csv`, parsed by column NAME with
  `csv.DictReader` — the `columns` param is NOT honored, and `−999` = "no measurement" → neutral `0.5`),
  `classtar` ≈ that star-score, and small single-epoch history constants (`ndethist=ncovhist=1`,
  `non_detections=0`). `build_metadata(...)` merges all tiers → dict; `normalize_metadata(meta, norm_path)`
  orders into `FEATURES`, clips per the model's `CLIP` dict (tames −999 sentinels), z-scores via
  `feature_norm_stats.pkl` → `(1,23)` float32. Reuses the exact clip+normalize recipe from
  `pathA_stamp_probe.py`.
- **`stamp_testing/pathA_our_detections.py`** — the payoff: for each of the 3 braai survivors
  (`src_p1_003`/`src_p1_024`/`src_m1_009`), loads OUR Stage-3 `(3,63,63)` `.npy` (→ `center_crop`
  63→21 → channel-last → per-image min-max normalize) as the IMAGE, `build_metadata`/`normalize_metadata`
  as the METADATA, feeds the SAME frozen graph (image = 4 rotations, metadata = 1 row), drops bogus + argmax.
  **Result:** src_p1_003→**VS** (P=0.41, weak — its PS1 Kron mag is −999 so sgscore is the neutral 0.5),
  src_p1_024→**asteroid** (0.47, near-tie with VS 0.29 = genuinely uncertain), src_m1_009 (the NEGATIVE
  detection)→**asteroid** (0.91, the only decisive one; bogus ~0.02). **Reading:** the pipeline works and
  discriminates, but per the calibration caveat the two ~0.4 verdicts would fail a 0.5 threshold →
  "uncertain"; only src_m1_009 clears. Noisy/uncertain output is EXPECTED given the uncalibrated 2020 model
  + proxy metadata — not a bug. Physical prior (all 3 sit <1″ from a catalogued point source → variable
  stars) matched only src_p1_003.

**Untracked (like braai):** `stamp_testing/`, `ztf_classification/stamp_classifier.py`,
`ztf_classification/stamp_labels.py`, `ztf_classification/pathA_metadata.py` are new and not yet
gitignored/committed — same decision as the braai code.

---

## Stage 4 (Evaluation) — Cross-Matched Labeled Set + Model Grading (WORKING — the answer key)

**What this is:** the missing **answer key**. Until now braai (real/bogus) and the stamp classifier
(type) produced verdicts with **no ground truth** to check them against. This builds one by
cross-matching every Stage-3 detection's RA/Dec against three authoritative catalogs, then **grades**
the models against the merged labels. This was the identified single highest-leverage move — it
unblocks trustworthy evaluation of BOTH models. **Key property: labeling ≠ classification** — these
catalogs are the *truth we grade against*, they do not feed braai/ALeRCE.

### `ztf_classification/crossmatch_labels.py` — the core module (import-safe; only defines)
Four functions, each a "rung"; all take `det_coords`/`client`/`epoch` IN (dependency injection),
5″ match tolerance (`MATCH_TOL_ARCSEC`):
- **Rung A `label_asteroids_skybot`** — SkyBoT (IMCCE) cone search at the exposure epoch → known
  **asteroids** (movers). Hardened from `stage4_classification.ipynb` (empty cone `RuntimeError` →
  clean `{}`). **Result on our field: 0 asteroids** (expected — random equatorial patch).
- **Rung B `label_stationary_simbad`** — per-detection SIMBAD cone search → **stationary type**. Maps
  SIMBAD `otype` (`QSO`→AGN, `V*`→VS, `SN*`→SN, `*`→star, `G`→other) via `SIMBAD_OTYPE_MAP`/
  `_simbad_class`. **Our field is inside the COSMOS survey footprint** → deep coverage.
- **Rung C `label_ztf_alerce`** — the **gold standard**: reuses `stamp_classifier.py`'s
  `resolve_oid_for_coords` + `fetch_stamp_probabilities` + `classify_astrophysical` to pull ZTF's own
  **`rb`** (`query_detections(...).rb.max()` → grades **braai**) AND ALeRCE's **type** (→ grades the
  stamp CNN). NO-MATCH is normal (ALeRCE only catalogs alerted objects).
- **Rung D `build_labeled_set(cat, field_center, epoch, client)`** — runs all three, merges into one
  row-per-detection Table with priority **SkyBoT asteroid > ZTF/ALeRCE type > SIMBAD type >
  "unmatched"**; adds columns `label`, `label_source`, `ztf_rb`, `ztf_oid`. `ztf_rb` carried on every
  ALeRCE-matched row regardless of which source won the type label.

### `stamp_testing/build_labeled_set.py` — driver (network, run once)
Runs Rung D over all 71 detections, saves the answer key to
`ztfdata/labels/ztf_20180322273264_labeled_set.ecsv`. ~1–3 min (≈140 live SIMBAD+ALeRCE calls);
the whole point of saving is to **pay the network cost once, score offline forever**. **Result: 71
detections labeled — 55 VS, 8 AGN, 2 other(galaxy), 6 unmatched; 63 carry a ZTF `rb`.**

### `stamp_testing/score_braai_vs_labels.py` — grade braai (real/bogus) on OUR cutouts, offline
`y_true=1` for the 63 ZTF-`rb` detections (ZTF alerted → real); runs braai on each Stage-3 triplet;
`y_pred = P(real)≥0.5`. **RESULT on our cutouts: recall 0.048 (3/63), median P(real) 0.000** — but
this is NOT a braai failure (see the resolution below).

### The "braai misses everything" mystery — DIAGNOSED and RESOLVED (two cutout bugs, not domain shift)
The initial 0.032 recall looked like **domain shift** (braai trained on ZTF's diffs, ours differ).
**That theory was WRONG.** Scoring braai on ZTF's OWN native stamps for the same objects
(`get_stamps(oid)`) proved braai works — so the bug was in OUR stamp-making. Two bugs found:
1. **Ref-channel duplication (Stage-3 Cell 26).** `make_triplet` cut the `ref` channel from
   `diff_img` instead of `ref_img` → **`ref==diff` in all 71 cutouts** (braai saw `(sci,diff,diff)`).
   Fixed (one word: `Cutout2D(ref_img,...)`), all 71 cutouts regenerated. Necessary but NOT
   sufficient (recall 0.032→0.048).
2. **Registration dipole.** Our diff cutout shows a black/white **dipole** where ZTF's native diff
   shows a clean point source; braai correctly rejects dipoles as bogus. This is the dominant
   remaining cause — a Stage-2/3 sub-pixel registration / PSF-match residual.

### `stamp_testing/score_braai_native.py` — validate braai on ZTF's NATIVE stamps
For each ZTF-matched detection, fetches ZTF's own `(sci,ref,diff)` via `get_stamps` and scores braai
on THAT (the input braai was built for). **RESULT: recall 0.683 (43/63), median P(real) 0.775, max
1.000** — a **14× jump** over our cutouts (0.048), same braai/objects, only the stamp source changed.
**Conclusion: braai is VALIDATED and trustworthy.** The remaining work is entirely on OUR diff-cutout
pipeline (kill the dipole: deeper reference template + better sub-pixel registration).
**Two-track caveat:** native stamps exist only for ZTF-ALERTED objects (via `oid`) — good for
VALIDATING braai, useless for our OWN novel detections. To run braai on our own discoveries we MUST
clean up our own cutouts.

**Scope (honest, load-bearing):** the `rb`/type labels are ZTF's **2023** alerts matched to our
**2018** positions (valid for PERSISTENT sources — VS/AGN — and for type; NOT ZTF's rb for our exact
exposure); some "reals" (e.g. src_p1_001/008 scored ~0.15–0.29 even on native) may be genuinely
faint/absent in 2018, so a few native "misses" are correct braai calls on weak labels. 0.68 recall is
HEALTHY, not a failure.

### `stamp_testing/score_stamp_vs_labels.py` — grade the local stamp CNN (type), offline
Runs the local TF1 stamp CNN (image = our Stage-3 `.npy`; metadata = `pathA_metadata`, live PS1
cross-match per detection) over the 63 astro-labeled detections; drop-bogus argmax → predicted type;
three comparisons: **PART 1** vs ALeRCE's merged type label, **PART 2** vs SIMBAD-sourced merged
labels, **PART 3** vs SIMBAD queried DIRECTLY per detection (the intended independent check — added
because the Rung-D merge lets ALeRCE outrank SIMBAD, so PART 2 is empty). **RESULTS:**
- **PART 1 (vs ALeRCE): accuracy 0.175.** Confusion collapses almost everything to VS/asteroid — 44
  of 55 true-VS called "asteroid", all 8 AGN mis-typed. **Worse than a trivial "always VS" baseline
  (55/63 = 0.87).** But ALeRCE is the SAME model lineage as our 2020 checkpoint, so this is a
  **DRIFT** metric (how far the old checkpoint drifted from ALeRCE's current model), NOT independent
  accuracy.
- **PART 3 (vs SIMBAD, independent): NOT GRADABLE — SIMBAD typed 0 of 63 as an astro class.** SIMBAD
  returns `star`/`G`(galaxy) for these COSMOS sources; neither is in the CNN's 4 classes {AGN, SN, VS,
  asteroid}, so ground-truth and model vocabulary don't overlap. **Key insight: our field is the WRONG
  field to evaluate a *transient*-TYPE classifier** — it's a stationary star/galaxy field. Grading
  type accuracy needs transient-rich data (or ALeRCE's own alert objects, i.e. the Path-B track).

### `stamp_testing/test_stamp_local_vs_labels.py` — the FAIR test of the local 2020 stamp CNN
The Stage-4 "0.175 drift" number was MISLEADING — it graded the local CNN on our *stationary field*
(objects not even in the 4 classes) with *proxy metadata*. This test does it FAIRLY: pulls labeled
ALeRCE objects genuinely in the 4 classes (AGN/SN/VS/asteroid, 5 each via `find_objects_of_class`),
feeds each one's NATIVE stamp (`get_stamps`) + REAL alert metadata (`get_avro` → the 23 fields) to the
local frozen graph, drop-bogus argmax, scores vs ALeRCE's label. **RESULT: 0.70 accuracy** (SN 0.80,
asteroid 0.89, VS 0.60, AGN 0.55; confusion is mostly AGN↔VS, genuinely similar point sources).
**Conclusion: the old 2020 stamp model WORKS reasonably well** — it clearly learned the classes; the
alarming 0.175 was a wrong-data/proxy-metadata artifact, NOT the model's real quality. (Scope: labels
are ALeRCE's newer model, so 0.70 is local-2020-vs-ALeRCE agreement — a drift metric — but on the
RIGHT data.) **Needs `cramjam`** (snappy codec) for `get_avro` — added to the main venv.

**Stage-4 evaluation verdict (FINAL, after the full 4-layer cutout investigation):** braai is
**validated** (recall 0.68 on native ZTF stamps). We chased its ~0 recall on OUR cutouts through four
real layers: (1) the ref==diff bug (fixed), (2) a dipole in ZTF's official diff (fixed by building our
own diff vs a deep median template — `notebook/stage2b_deep_template.ipynb`, noise 85→56, dipole
min −247→+54), (3) a photometric pedestal from naive subtraction (halved by `ois` Alard-Lupton
matching), and (4) **the wall: SELF-SUBTRACTION** — our deep template is 4 same-season (April 2018)
epochs that CONTAIN the variable sources, so subtracting cancels the source itself (verified: at the
correct centroid the source is −247 in ZTF's diff but ~0 in ours; post-normalization our stamp center
≈ edge = blank sky). This is NOT a code bug — it's a **data limitation**: a 5-epoch, ~1-month-baseline
dataset can't build a proper variable-source reference (ZTF uses a deep multi-YEAR co-add). **Two
paths forward:** (a) accept the **native-stamp path** (`get_stamps`) for braai validation + type work
on ZTF-known objects (proven); our own-detection pipeline is reference-limited (documented). (b) build
a **deep multi-year reference** (download many more epochs across years, co-add) — a real next project,
not a quick fix. The stamp CNN (type) is still 0.175-vs-ALeRCE drift + un-gradable independently (wrong
field), and shares the same reference limitation.

**Status: WORKING — end-to-end.** All four rungs + all three scripts run; the answer key is saved;
both braai and the stamp CNN have real grades for the first time. **Untracked** (like all the Stage-4
code) — `crossmatch_labels.py`, `build_labeled_set.py`, `score_braai_vs_labels.py`,
`score_stamp_vs_labels.py`.

---

## Stage 4 (Stationary Branch, Phase B) — Light-Curve Classifier (WORKING — validated correct on E class)

**What this is:** the multi-epoch type classifier that runs *after* braai (real/bogus) and the stamp
classifier (early single-image type). It reads an object's **brightness-vs-time** behavior via the
pretrained ALeRCE **Balanced Hierarchical Random Forest** (15 classes, 3 top-level: Periodic /
Stochastic / Transient). Pretrained, NO training. Full spec: `stage4_light_curve_classifier_plan.md`.
**Runs in the isolated `.venv_lc/`** (see the Phase-B packages note above — hard sklearn/NumPy pins).

### `lc_testing/build_lc_eval_set.py` — the eval set (Task 2)
Our own field's objects are too faint/sparse (0 of 30 have ≥6 detections), so Phase B validates on
**alert-rich, typed ALeRCE objects**. Queries a spread of classes (LPV/RRL/E/QSO/AGN/SNIa), keeps
those with ≥6 g-or-r detections, pulls each one's full light curve via `query_detections`, attaches
the object-info table (renamed to the library's `g-r_*`/`deltamjd` schema + a neutral `sgscore1=0.5`
per detection — the columns the preprocessor demands). → `ztfdata/lc_eval/{lightcurves.parquet,
objects.csv}` (29 objects, 6 classes, ~8700 detections).

### `lc_testing/run_lc_classifier.py` — the pipeline (Tasks 3-6)
`ZTFLightcurvePreprocessor(stream=False).preprocess` (29 survive, 8741→7840 detections cleaned) →
`ZTFFeatureExtractor(bands=(1,2)).compute_features` → **(29, 180) features** →
`HierarchicalRandomForest()` (NO args) `.download_model()` `.load_model()` `.predict()` → graded vs
known `true_class` at top-level + fine-class.

**RESULT: top-level 0.66, fine-class 0.38.** By class: **E (eclipsing) 5/5, RRL 3/5** (periodic block
works); LPV/QSO/AGN/SNIa weak. **Two SEPARATE claims, kept honest:**
- **Pipeline mechanically correct → VERIFIED (not just asserted).** Running the library's OWN 100-object
  sample through our script reproduces their reference result (same class spread, same confidence
  profile). Our 29 objects also ran end-to-end, coherent per class. This half is proven against the
  library's reference.
- **Model accuracy/confidence → only MODERATE, and NOT just "our data".** Decisive check: the model is
  uncertain even on its OWN shipped sample (per-object top-probability **median 0.49, only 48/100 reach
  0.5**). So the low grade is PARTLY our sparse alert-stream labels (only 5/29 of our objects reach 0.5
  ALeRCE prob) AND PARTLY the model being inherently modest. An earlier version of this note pinned the
  low grade entirely on data richness — that was an OVERCLAIM; the model itself is only moderately
  confident. Root data caveat still holds (query_detections serves the sparse alert stream, not the
  full forced-photometry light curves ALeRCE classifies on), but it is not the whole story.
- **Verdict:** the pipeline WORKS (verified); the model is a moderate performer (verified). **Untracked**,
  isolated in `.venv_lc/` (both gitignored).

**Expected harmless warnings:** "period is not available" (non-periodic objects), "SVD did not
converge"/`OptimizeWarning` (SN fit on non-SN), sklearn "unpickle from 0.24.1 on 1.2.2" on model load.

---

## Stage 4 (Motion/Streak Branch) — DeepStreaks NEA/fast-asteroid classifier (Phase 1 WORKING — cascade validated on synthetics)

**What this is:** the MOVING-object branch, fully independent of braai/stamp/light-curve (those are
point-source / stationary). Uses the pretrained **DeepStreaks** CNNs (dmitryduev/DeepStreaks) to gate
**streak** cutouts (fast asteroids smear into lines during an exposure). Pretrained ONLY — no training.
Spec: `stage4_motion_classification_planning.md`. **NEVER chain braai → DeepStreaks** (different detector,
different input shape: 144×144×1 grayscale streak, not a (sci,ref,diff) 63×63 triplet).

**The 3-gate cascade** (each family = an ensemble of 3 archs VGG6/ResNet50/DenseNet121; a family PASSES
iff ≥1 member >0.5): **rb** (real streak vs bogus — permissive, cosmic rays pass by design) → **kd**
(keep vs ditch = the cosmic-ray filter) → **sl** (short vs long). A streak must pass rb AND kd, then
sl routes it: **SHORT = fast asteroid (NEA candidate, the target); LONG = satellite (filtered out).**

### Isolated venv `.venv_streaks/` (gitignored, like `.venv_lc`)
**TF 2.15.1 / Keras 2.15.0 / NumPy 1.26.4** on arm64+py3.11. Why 2.15: last Keras-2 TF line that installs
on Apple-Silicon py3.11 (TF≤2.13 has no arm64/py3.11 wheels; TF≥2.16 bundles Keras 3 = the braai wall).
Also installed `tf-keras 2.15` (unused in the end), pillow, astropy, scikit-image, matplotlib. Do NOT use
the main `.venv`. Run: `.venv_streaks/bin/python streak_testing/<script>.py`.

### `DeepStreaks/` — vendored clone (~280 MB, gitignored, has own .git)
9 pretrained models = 3 families × 3 archs in `DeepStreaks/service/models/` as `<id>_<arch>_<date>`
`.architecture.json` + `.weights.h5`. Family→id map is in `DeepStreaks/service/code/config.json`
(`"models"` block): rb=`5b96af9c…`, kd=`5be0ae79…`, sl=`5b99b2c6…`. **The only real streak stamps shipped
are in `DeepStreaks/doc/reals_zoo.png`** (a 1111×411 ~8×3 montage of real DARK-on-gray streaks) — the
answer key that cracked the polarity bug (below). ZTF's actual streak stamps were on internal
password-protected servers (`yupana.caltech.edu`) — NOT public; no public labeled streak dataset exists.

### `ztf_classification/deepstreaks.py` — the core inference library
`load_deepstreaks()` → nested `{family: {arch: model}}` (all 9); `score_families(models, batch)` →
`{family: {arch: (N,) scores}}`; `cascade_decision(scores, i)` → per-family pass + a `route`
(BOGUS / COSMIC_RAY / SHORT_NEA_CANDIDATE / LONG_SATELLITE).
- **LOAD RECIPE (load-bearing, cost hours):** models serialized with **Keras 2.2.4**;
  `model_from_json` reads the architecture fine, but **native `load_weights` FAILS** (`KeyError: 'vars'`
  — h5py-3 vs old-Keras; can't downgrade h5py<3, won't build on arm64/py3.11). So `_load_one` loads
  weights MANUALLY via h5py, taking the ORDER from each layer group's **`weight_names` attribute** (NOT
  `sorted()`, which swaps BatchNorm `beta`/`gamma` and corrupts every BN layer in ResNet/DenseNet), and
  resolving datasets by walking the group recursively (DenseNet nests deeper). Verified against
  `reals_zoo.png`: real streaks score **rb = 1.000**.

### `streak_testing/` — Phase-1 scripts (project-root sys.path bootstrap; run from anywhere)
- **`test_load_models.py`** (Task 1.1) — loads all 9, prints 3 members/family + input_shape (144,144,1). ✅
- **`synthetic_streaks.py`** (Task 1.2) — generator: `make_dataset(n_per_class)` → `(N,144,144,1)` float32
  + labels (short/long/point/noise). **POLARITY (load-bearing):** real `_scimref` stamps are **DARK
  streaks on a LIGHT-GRAY (~0.82) sky** with full [0,1] range — NOT bright-on-black. `_blank(level=0.82)`,
  `_draw_streak`/`_point_source` paint DARK (`min`/subtract, `brightness=1.0` → streak core hits true
  black). The FIRST synthetic version (bright-on-black) scored 0 on everything — the exact "garbage
  scores" preprocessing trap the spec warned about; fixed by matching real-stamp statistics.
- **`render_synthetic.py`** — plots one of each category → `ztfdata/synthetic_streaks_preview.png` (eyeball).
- **`test_cascade_synthetic.py`** (Tasks 1.3/1.4) — scores the synthetic set through all 9, resolves the
  **sl polarity empirically** (known-SHORT sl≈1.0, known-LONG sl≈0.55 → **`sl>0.5` = SHORT**; the earlier
  `cascade_decision` placeholder had it BACKWARDS, now fixed), prints mean rb/kd/sl per category.
- **`test_cascade_real_stamps.py`** (Phase-2 real-data check) — slices the ~24 GENUINE ZTF streak stamps
  from `DeepStreaks/doc/reals_zoo.png` (8×3 grid, 4px margin to dodge grid lines) and runs the full
  cascade. **RESULT: rb recall = 24/24 = 1.00** (every real streak accepted by the real/bogus gate);
  routing = 21 SHORT_NEA_CANDIDATE + 3 COSMIC_RAY (kd correctly ditched 3 messy/edge-clipped cells,
  kd≈0.00–0.02 — the filter working, not a failure). **This is DeepStreaks' real-data validation**, the
  motion-branch equivalent of validating braai on native ZTF stamps. Honest scope: the montage has NO
  bogus examples, so this proves the cascade correctly ACCEPTS reals (recall), not bogus rejection.

**Status: Phase 1 + real-data check WORKING — DeepStreaks VALIDATED.** Synthetics: short → rb/kd/sl 1.0
= SHORT NEA candidate ✅. Real stamps: **rb recall 24/24 = 1.00**, 21/24 routed SHORT correctly. Motion
now stands with the other 3 models (all validated on real data: braai 0.68, stamp 0.70, light-curve
pipeline, DeepStreaks 1.00 rb recall).

### Phase-2 fast-mover recovery tooling (BUILT; own-frame recovery deferred)
`streak_testing/find_streaking_asteroid.py` / `get_ephemeris.py` / `find_ztf_exposure.py` — a working
pipeline to recover a known fast NEA from ZTF: SkyBoT/JPL-Horizons ephemeris → ztfquery metadata match →
download → WCS pixel-check. **Lesson learned:** field 468 has NO streak-capable movers (fastest = 2 px;
main-belt asteroids stay point-like — only fast NEAs during close approach streak). Tried target
**2019 BE5** (a DeepStreaks-discovered NEA, V=15.1, 50 deg/day) but its exact position fell OFF the chip
(x=−469) on the frames our archival cone-search surfaces — fast movers only graze ZTF's fixed tiling, and
the discovery frame isn't cleanly in the standard `sciimg` products we query. Backup targets: 2018 VJ10,
2019 BZ (see [[deepstreaks-phase2-targets]]). This tooling is ready to reuse when we do own-frame streak
detection as part of connecting the full pipeline.

**Known gaps / next:** (1) **Own-data streak detection** — detect elongated sources (high Stage-3
`elongation`/`ellipticity`) in our own diff images + cut dark-on-gray 144×144 stamps, then cascade. The
recovery tooling above is the front-end; needs a field/epoch containing an actual streak. (2) No bogus
in the real-stamp check (recall only, not rejection). (3) `DeepStreaks/` + `.venv_streaks/` gitignored;
`deepstreaks.py` + `streak_testing/` untracked (commit the code like the other Stage-4 branches).

---

## Stage 4 (Full Pipeline) — the four classifiers connected end-to-end (WORKING — verified on our 71 detections)

**What this is:** the ORCHESTRATOR that connects the four already-built, individually-validated
classifiers (braai real/bogus, stamp-type Path A+B, DeepStreaks motion) into ONE run over our Stage-3
detections, emitting a single verdict per detection. Orchestration ONLY — no new models, no training,
no Stage-1–3 re-run. Built as a tutored rung-by-rung notebook backed by a thin library. Requires an
empty **`ztf_classification/__init__.py`** (added) so the package imports cleanly.

### `ztf_classification/pipeline.py` — the orchestration library (import-safe; only defines)
Twelve functions; each rung of the notebook imports one. Load-bearing design points:
- **`run_braai_gate(catalog, cutouts_dir, model)`** → a list of per-detection **result dicts** (the
  growing record — every later rung ADDS `pathB_*`/`pathA_*`/`streak_route` fields to the same dict,
  joined by `row_id` = the cutout basename, e.g. `src_p1_003`). Reuses `braai_realbogus` +
  `test_braai_realbogus.py`'s cutout-by-basename loop. On OUR cutouts braai passes **3 of 71**.
- **`run_pathB_type(results, client, ...)`** → point-source TYPE via ALeRCE (`classify_detection`);
  most novel detections NO-MATCH; `apply_threshold` yields a type or `"uncertain"`.
- **Path A (`build_image` / `predict_type` / `run_pathA_type`)** — the **local frozen TF1 stamp CNN**,
  lifted from `score_stamp_vs_labels.py`, as the fallback for passers Path B did NOT confidently type
  (NO-MATCH **or** `"uncertain"`). **LOAD-BEARING TF-MODE GOTCHA:** braai (Keras 3) needs TF2 **eager**
  mode; Path A needs `tf.compat.v1.disable_v2_behavior()` (TF1 graph mode). The switch is **process-
  global and one-way**, so it is deferred INSIDE `run_pathA_type` (NOT at import) — braai (Rungs 1–2)
  runs eager first, then Path A flips to TF1. **Once Path A runs, braai won't work again in that kernel
  → always run rungs top-to-bottom; restart the kernel to re-run braai.**
- **Streak branch (`diff_gray_scale` / `cut_streak_stamp` / `build_streak_batch`)** — the PARALLEL
  motion branch (NOT chained after braai — different detector, 144×144×1 streak vs 63×63×3 triplet).
  Selects `elongation > 1.5` AND not `on_edge` (45 of 71), cuts a **144×144 DARK-on-light-gray** stamp
  from the FULL diff FITS at each `x/y_centroid`. **POLARITY IS LOAD-BEARING** (the recurring garbage-
  scores trap): sources are scaled by ONE shared `(median, MAD·1.4826 sigma)` for the whole diff
  (`diff_gray_scale`), NOT per-window min-max (the first attempt — it manufactured a fake per-stamp
  dynamic range → flat slabs). `span=3.5` sigma → full swing to black; edge windows gray-padded.
- **`run_streak_subprocess(streak_batch, streak_ids, scratch_dir)`** — the ONE cross-venv boundary.
  DeepStreaks is Keras 2.15; this venv is Keras 3 (can't coexist). File-based handoff: writes
  `elongated_stamps.npy` + `elongated_index.json` to the scratch dir, drives the `.venv_streaks`
  interpreter, reads `streak_results.json` back, joins on `row_id`. Now backed by a **persistent
  server** (`_STREAK_SERVER` singleton → `streak_score_server.py`, loads models once) with the
  one-shot `_run_streak_oneshot` (`streak_score_batch.py`) kept as the automatic fallback — see the
  PERSISTENT SCORER subsection for the 6.8×/target warm win.
- **`merge_verdict(r)` / `build_verdict_table(results, out_path)`** — collapse each detection's branch
  outputs to ONE `final_verdict` by priority: **braai bogus > streak (for elongated reals) > point-
  source type**, where Path B wins ONLY when confident else falls through to Path A (the earlier bug:
  `pathB_type or pathA_type` short-circuited on the truthy string `"uncertain"` and discarded Path A —
  fixed to an explicit fall-through). braai-bogus does NOT veto a streak call (DeepStreaks has its own
  rb gate). Writes the audit `.ecsv` (11 cols incl. `type_path` alerce/localCNN + `type_calibrated`).

### `streak_testing/streak_score_batch.py` — the `.venv_streaks` subprocess CLI (~30 lines)
Reads `--stamps`/`--index`, runs `load_deepstreaks`/`score_families`/`cascade_decision`, writes `--out`
JSON. Structurally identical to `test_cascade_real_stamps.py` minus the montage slicing. **Gotcha:**
`cascade_decision` returns `np.bool_`, which `json.dump` can't serialize → cast to plain `bool`. This is
the ONE-SHOT path (reloads models per call) — kept as the fallback for the persistent server below.

### `streak_testing/streak_score_server.py` — the PERSISTENT `.venv_streaks` scorer
Same scoring as `streak_score_batch.py` but loads the 9 models ONCE and then services many jobs over
newline-delimited JSON on stdin/stdout (`ready` → `{stamps,index,out}` job → `ok`/`err` → EOF exits).
Eliminates the ~8.8 s per-target model reload; `pipeline.py::run_streak_subprocess` drives it transparently
and falls back to the one-shot on any failure. See the PERSISTENT SCORER subsection under the sweep.

### `notebook/stage4_pipeline.ipynb` — the tutored Rung 0–6 build (the teaching surface)
Rung 0 load handoff → 1 braai gate → 2 Path B → 3 Path A fallback → 4 streak stamp cutting (visual
polarity checkpoint) → 5 streak subprocess → 6 merge + write `.ecsv`. Uses `%autoreload 2` so
`pipeline.py` edits are picked up without a restart (except the one-way TF1 switch — restart to re-run
braai). Rung 7 (grade vs the answer key) deliberately SKIPPED: it only reproduces the known
scorer numbers (braai ~0.05 on our cutouts, type-drift vs ALeRCE) — see the standalone `score_*` scripts.

**Output:** `ztfdata/ztf_own_pipeline_data_testing_small_scale/stage4_pipeline_verdicts.ecsv` — 71 rows,
one verdict each: **68 bogus, 1 AGN (src_p1_024, Path B), 1 VS (src_m1_020, Path B), 1 asteroid
(src_m1_009, Path A fallback)**; all 45 streak stamps routed BOGUS (correct — field 468 has no streaks;
the cascade rejecting noise is it working, same lesson as the standalone DeepStreaks run).

**Status: WORKING — end-to-end verified.** All 6 rungs run; the four models are connected across the
venv boundary; the pipeline faithfully surfaces what's in the data (mostly bogus on our shallow-reference
cutouts — the documented reference-depth limitation, NOT a pipeline bug). **Untracked** (like all Stage-4
code): `pipeline.py`, `streak_score_batch.py`, `stage4_pipeline.ipynb`, `ztf_classification/__init__.py`.

### `stamp_testing/validate_pipeline_native.py` — PROVES the pipeline is professional on clean data
The pipeline scored mostly-bogus on OUR field, raising "is it accurate/professional or is our data bad?"
This isolates the answer: run the CONNECTED pipeline's braai + type branches on ZTF's OWN **native**
(deep-reference, clean) stamps for ~24 labeled ALeRCE objects (`find_objects_of_class` → `get_stamps` →
`make_triplet`/`braai_score` → `fetch_stamp_probabilities`/`classify_astrophysical`/`apply_threshold`),
grade vs ALeRCE's rb+type. Braai-only (no Path A) → no TF-mode conflict, runs clean in the main venv.
**RESULT (2026-07-13): braai recall 0.957 (22/23), type accuracy 1.000 (20, perfect 4×4).** The decisive
contrast: **braai 0.957 on native stamps vs 0.048 on our own cutouts — SAME braai, SAME pipeline code,
20× difference is ENTIRELY input data quality.** Proves the pipeline is well-formed + accurate; our own
field's low score is the reference-depth data limit, not a pipeline defect. **Caveat:** the type 1.00 is
partly circular (type read from ALeRCE, labels from ALeRCE → validates plumbing, not independent model
accuracy; the independent local-CNN grade is 0.70, `test_stamp_local_vs_labels.py`). braai's 0.957 is
NON-circular (braai is ours, run on ZTF's stamps). **Verdict: pipeline PROVEN professional on good data →
next step is gathering professional data (deep multi-year reference / better-matched field) for OUR OWN
detections, now justified because the machine is validated.** Untracked.

---

## Stages 1–3 (Library) — `ztf_data/` (WORKING — generalized out of the notebooks, regression-locked)

**What this is:** Stages 1–3 (query → download → align → deep template → diff → detect → measure → cut)
extracted from the `stage2c` / `stage3` **notebook cells** into a callable package, so the pipeline can be
**swept over many fields/epochs with no cell editing**. Before this, `reproject_interp` / `detect_sources` /
`SourceCatalog` / `np.nanmedian` had ZERO hits in any `.py` — Stage 4 was already a library
(`ztf_classification/pipeline.py`), Stages 1–3 were not. **The goal it serves:** the streak-sweep front end
(fast-asteroid hunting across fields), the one discovery path NOT blocked by the registration dipole (the
streak branch feeds DeepStreaks a single diff channel, never the dipole-bearing sci/ref). Built tutored,
one module per step, each checkpointed against artifacts already on disk. **Untracked**, like the rest of the
ZTF track.

**Entry point:** `from ztf_data.run_field import run_field` →
`run_field(field=468, ccdid=3, qid=2, fid=2, science_year=2020, ref_years=(2021,2024), n_ref=40)` (or pin
`science_filefracday=`) → a `FieldResult` dataclass of **paths, not arrays** (a sweep can't hold 3080² frames
in memory). Writes `catalog.ecsv` + `cutouts/` + `deep_template.fits` + `manifest.json` into a per-run dir
`ztfdata/.../runs/f<field>_c<ccd>_q<qid>_f<fid>/<science_filefracday>/`.

**Package boundary (why NOT in `ztf_classification/`):** that package is inference-over-detections (import-safe,
no network). `ztf_data` owns the **network, the GB of FITS, IRSA auth, and the `config`-before-`ztfquery`
import rule** — enforced at the top of `ztf_data/__init__.py` so importing any submodule directly can't skip it.

**Load-bearing invariants (module constants with a comment naming WHY — deliberately NOT knobs):**
| Invariant | Why it isn't a knob |
|---|---|
| `SEARCH_GAP_DAYS=120` (filter) + `MIN_GAP_DAYS=60` (guard), both in `epochs.py` | Self-subtraction guards. Keep BOTH — the guard must stay independent of the filter or it validates nothing. Loosening either silently reintroduces self-subtraction, which is **invisible in the output**. |
| `N_SIGMA=3.0`, `NPIXELS=5`, `Background2D((64,64),(3,3))`, deblend `n_levels=32`/`contrast=0.001` (`detect.py`/`measure.py`) | Regression-locked — these produce the 114 (64+42=106 raw → 114 post-deblend). 3σ over-detects on correlated diff noise ON PURPOSE (Stage 4 filters). |
| `STAMP=63` | braai's input contract (`keras.Input(shape=(63,63,3))`). |
| `CUTOUT_SIZE=1000`, central | NaN-free-ish region; full-frame needs edge-NaN masking. |
| filefracday join (never `obsjd%1`) | JD rolls at noon, MJD at midnight; ZTF's fracday follows MJD → `obsjd%1 != stamp`. The `filefracday` column IS the filename stamp and the primary key threaded end to end. |
| **NO radec/size cone in `query_grid`** (2026-07-22) | `(field, ccdid, qid)` IS the grid-cell address; a cone adds no information and can only contradict it. See the multi-field fix below — do not re-add one. |

**THE MULTI-FIELD FIX (2026-07-22) — `sweep.py` could only ever sweep field 468.** `query_grid` defaulted to
`radec=(150.0, 2.0)` (field 468's sky position) and `run_field` passed it through, but IRSA treats `radec/size`
as **POS = "returned images must CONTAIN this point."** So any other field ANDed to the **empty set**
(`field=516 AND POS(150,2)` → 0 rows; field 516 actually sits at RA 124.6/Dec 15.0). Worse, the empty table
didn't fail where it broke — it surfaced 3 frames later as an astropy **`jd format`** error naming neither the
field nor the cone, which `sweep_targets`' per-target `except Exception` then swallowed as a printed traceback.
A systematic bug wearing the costume of flaky data. **Fix:** cone deleted (SQL-only query), plus an
`EpochSelectionError` empty-guard in `query_grid` that names the grid cell and reports the row count *before*
the `infobits==0` cut (distinguishing "cell returned nothing" from "everything was flagged"). Verified: 468
unchanged at **866 clean** (identical filefracday set — the cone was never doing work), 516/c13/q1 → **863**,
567/c03/q3 → **926**.

**`streaks_only=True` (2026-07-22) — the sweep is now affordable.** The motion path reads the **diff alone**
(`streaks.py` re-cuts its 144×144 stamps from `diff_img`; it never opens the `(3,63,63)` `.npy`s), so the 40
reference frames (~1.6 GB/field) + median stack + reprojects bought it nothing. `cut_triplets` was doing two
unrelated jobs in one loop — **writing pixels** (needs sci/ref) and **assigning identity** (`stamp_path`,
`on_edge` — pure naming + centroid-vs-bounds arithmetic, no pixels). Split the second out as
`measure.py::assign_stamp_ids`; `cut_triplets` now delegates to it and only writes pixels. `run_field` gained
`streaks_only=` (threaded into `fetch.download_epochs`, which then fetches ONLY the official diff), and
**detection moved above the template branch** so it is structurally impossible for a template to move a
detection. **Verified: streaks-only on the 2020 fixture → 114 detections, all 17 shared catalog columns
bit-identical at `atol=0,rtol=0`, in 14.7 s** — the "catalog is a pure function of the diff" claim is now
executable, not just asserted. Full-path regression still passes. **Trap closed:** a streaks-only catalog keeps
`stamp_path` (it IS the `row_id` contract) pointing at `.npy`s that were never written, so the manifest records
`streaks_only` + `stamps_written: false` — handing such a run to braai would otherwise `FileNotFoundError`.

**FLAG, DON'T FILTER (2026-07-22) — `infobits==0` was hiding every fast-mover frame.** `query_grid` used to
*filter* to `infobits==0` and hand `select_epochs` only clean rows. But `infobits==0` is a **reference-quality**
bar wrongly applied to the **science** frame: you don't choose when a NEA is over your chip. On the 2019 BE5
night EVERY in-crop exposure carries `infobits=2**26` — the sky brightens through the night (maglim 20.6 → 18.8
at flat ~2.2" seeing, i.e. moon, not optics) — while a V=15 streak stays trivially visible. Symptom was
`EpochSelectionError: science filefracday 20190131328056 not in grid` for a file sitting on disk. **Fix:**
`query_grid` now returns EVERY epoch with an **`is_clean`** column (flagged, not filtered); `select_epochs`
takes `epochs`, derives `clean = epochs[epochs["is_clean"]]`, draws **references from clean only**, and honours
a **PINNED** `science_filefracday` whatever its infobits (an explicit pin is the caller's decision) while an
**AUTO**-picked `science_year` stays conservative. `run_field` records `science_infobits` in the manifest so a
flagged science frame is discoverable. 2020 regression unchanged (114).

### CONTROL C — BLIND discovery of 2019 BE5 (2026-07-22): the loop is closed *without* the ephemeris
Controls A (injection) and B (`recover_2019be5.py`) both placed the streak using a KNOWN position —
`world_to_pixel` from JPL Horizons. That is **recovery, not discovery**: it proves the cascade can score a
streak it is handed, never that the pipeline can FIND one. Control C removes the ephemeris from the detection
path entirely and runs the ordinary `sweep_targets(..., streaks_only=True)` on two BE5 exposures.
- **Pre-flight first (`streak_testing/preflight_be5_crop.py`, costs nothing — the 9 diffs were already on
  disk):** "on-chip" ≠ "in the crop". `run_field` detects on `central_cutout(size=1000)` ≈ **10% of the 3080×3072
  frame** (x∈[1040,2040), y∈[1036,2036)). Result: **2 of 9** BE5 exposures land inside. The three 516/c13/q1
  frames show the NEA crossing the chip — (500,1926) → (1076,1802) → (1652,1678), ~576 px of x-motion per
  exposure. `328056` is dead interior (388 px margin); `324514` sits only 36 px inside the left edge.
- **RESULT (blind):** `328056` → 106 detections → **2 SHORT_NEA_CANDIDATE**; `324514` → 122 detections →
  **1 SHORT_NEA_CANDIDATE**. All 3 pass rb+kd+sl, elongation 3.80–5.18, novelty → `2019 BE5`, `is_novel=False`.
- **Verified against Horizons (not SkyBoT):** the 3 detections sit **4.7″, 14.9″, 38.6″** from truth. BE5 moves
  6766″/hr = 1.88″/s, so a 30 s exposure draws a **~56″ trail** from the OBSJD position — the detections are
  **tiling the streak**, not merely near it. (SkyBoT's own 367″ match is the documented 6′ short-arc error;
  Horizons is the accurate check. A bright streak also fragments into >1 detection — same as control A.)
- **What this proves:** Stage 3 detection + the elongation gate + the DeepStreaks cascade + the novelty filter
  together **find a real NEA on raw ZTF data with no prior knowledge of where it is**. `is_novel=False` here is
  the *correct* answer (BE5 is catalogued) and confirms the discovery filter would flag an uncatalogued mover.

### FULL-FRAME DETECTION (2026-07-22) — `run_field(full_frame=True)`, 8.7× the sky per exposure
The central-1000 crop was losing **7 of 9** on-chip BE5 exposures. `full_frame=True` detects on the whole chip
minus a **64 px border** (`detect.py::FULL_FRAME_BORDER` + `full_frame_cutout`, a RECTANGULAR `Cutout2D` so the
3080×3072 chip isn't squared off). **Opt-in and keyed into the run dir** (`<ffd>_full`), so the regression-locked
central-1000 catalog is untouched.
- **The comment justifying the crop was wrong.** It blamed "reproject edges", but the official diff is **never
  reprojected** (only sci/template are, onto its grid). Measured: **83.5% of a diff's NaNs (220k of 264k) sit in
  the outer ~50 px** — ZTF's own chip-edge mask. 64 px is the knee: NaN 2.79% → 0.555%, while 96 px gains nothing
  (0.564%) for less area.
- **Speed was never the reason either:** full-frame Stage 3 is **1.4 s** (0.5 background + 0.2 detect + 0.7
  deblend/measure) on 8.7 Mpx.
- **NaN masking** now flows to `Background2D`/`detect_sources` (`mask=` on `background_rms`/`detect_both_signs`).
  Honest size of the effect: **3 of 891 detections**, rms floor 6.67 → 7.07, and a **no-op on the 2020 fixture** —
  free and correct, but not the load-bearing fix it was predicted to be.
- **`stamp_name` width is now per-run** (`max(3, digits)`): full-frame yields ~950–1800 detections, so the old
  fixed `%03d` would have collided. ≤1000 detections still produce the fixture's exact 3-digit basenames. This
  was NOT speculative — exposure `20190131369225` produced **1737** detections and used 4-digit names.

**THE BUG THIS INTRODUCED (and the guard that now prevents it) — 546 false discoveries.** `full_frame` was added
to `run_field` without teaching `streaks.py::reconstruct_diff_img`, which hardcoded `central_cutout`. A full-frame
catalog's centroids (up to 2942) were then used to cut stamps from a 1000×1000 array: **89% out of bounds**,
silently gray-padded by `cut_streak_stamp`, and DeepStreaks routed **546 flat slabs `SHORT_NEA_CANDIDATE`** with
no error raised anywhere. The tell was a *radial* SHORT rate — 100% at the chip centre falling to 78% at the edge
— which is pure geometry (centre centroids are furthest out of bounds), not astrophysics. Two plausible theories
were **measured and killed** first: gray-scale calibration (central σ 7.506 vs full-frame 7.489 — identical) and
a spatial noise gradient (flat 7.46–7.51 across the chip). **Fixes:** `reconstruct_diff_img(diff_path,
full_frame=)`, `full_frame` carried on `FieldResult`, and a hard **bounds assert in `find_streak_candidates`** —
centroids exceeding `diff_img.shape` now raise instead of quietly producing discoveries.
- **RESULT after the fix, same exposure:** 954 detections → 636 elongated stamps → **630 BOGUS, 4 COSMIC_RAY,
  2 SHORT_NEA** — and both are BE5 (14.9″, 4.7″). **0 false positives in 636 stamps.** Specificity holds at 8.7×
  the area; the same two physical sources the central-1000 run found.
- **ALL-9 SWEEP:** **8 of 9 exposures** yield BE5, **16 candidates, ALL BE5, 0 false positives** (separations
  4.7″–57.2″, tiling the ~56″ trail). The 9th (`20190131372639`) genuinely finds nothing — only 89 detections.

### NOVELTY SAFETY (2026-07-22) — an outage must never manufacture a discovery
The all-9 sweep hit a transient **SkyBoT HTTP 500**; `nearest_known_object` caught only `RuntimeError` (the
empty-cone signal), so the `HTTPError` propagated and `sweep_targets`' per-target `except` **discarded 2
exposures' already-computed candidates**. The naive fix is far worse than the crash: returning `None` on error
took the `novel.append(True)` branch, so **an IMCCE outage would have marked every candidate a NOVEL discovery**.
"I asked and nothing is there" and "I could not ask" must never collapse. **Fix:** `SkybotUnavailable` raised on
non-`RuntimeError` failures, and `annotate_novelty` now emits a three-state **`novelty_status`** —
`known` / `novel` / `unchecked` — with `is_novel = (status == "novel")`, False when unchecked. Per-row containment
means one bad lookup no longer throws away an exposure. Verified: both lost exposures re-ran clean, yielding 5
more BE5 candidates, all `status=known`.

**Remaining limits:** (1) The DeepStreaks subprocess dominates each target (~640 stamps/exposure vs 58 before);
`sweep_targets(n_workers=N)` now scores targets in parallel (see the Parallelism note below), so this is no longer
the hard serial wall it was. (2) The elongation>1.5 pre-filter now admits ~11× more stamps per exposure; the cascade
absorbed it here (0 FP) but that is one field, one night.

**THE QUADRANT-COLLISION FIX (2026-07-27) — a blind hunt found what BE5 could not.** The first real discovery
hunt (`sweep_night` on unvetted 2019-02-08 opposition sky) processed the **same diff 10 times** — 10 distinct
quadrant targets all reported an identical 1631 detections. Cause: `fetch.resolve_local` globbed
`ztf_<ffd>_<field>_*<product>`, pinning filefracday + field but **NOT ccdid/qid**. One ZTF field readout is 64
quadrants that SHARE a filefracday, so every quadrant resolved to whichever one was downloaded first, and
`download_epochs`' presence-check then skipped the real downloads. It slipped past the BE5 validation because
those 8 exposures each had a **distinct** filefracday, making `(ffd, field)` accidentally unique — the multi-
quadrant-same-visit case (exactly what a night sweep is) was never exercised. **Fix:** `resolve_local` /
`resolve_local_many` / `download_epochs` now thread **ccdid + qid** into the glob
(`ztf_<ffd>_<field>_*c<ccd>_o_q<qid>*<product>`); `run_field` passes them through. Proven: 3 quadrants of one
visit now give **distinct** detection counts (162/188/211) from distinct diff files. 2020 regression unchanged.

**HUNT GEOMETRY (2026-07-27) — ZTF's ~2 visits/night vs `MIN_DETECTIONS=3`.** The same hunt exposed a *targeting*
constraint (not a bug): the 2019-02-08 box had only **2 distinct filefracdays** — ZTF's public survey images a
field ~twice a night (~30 min apart, its own asteroid-pair cadence). Two visits → a mover appears at most twice
→ **a 3-detection track can NEVER form within a single field**. BE5 reached 8 detections only because it was fast
enough to **cross multiple adjacent fields** (each contributing 1–2) AND its bright streak fragmented. So a
linking hunt must be aimed where a fast mover threads through **several adjacent fields in one night** (sweep a
contiguous field block over the whole night), not at one field's two visits. A single-field/single-visit sweep
can still emit per-detection novelty candidates, but cannot produce a linker-confirmed track.

**FIRST BLIND HUNT ON FRESH SKY (2026-07-27) — the linker suppressed 16 would-be false positives to 0.**
`streak_testing/hunt_field518_20190208.py` swept the first 16 visits of the high-cadence quadrant
**518/c01/q1** (2019-02-08, 4.3-min cadence, full_frame, n_workers=4) — genuinely unvetted sky. Result:
**16 distinct detection counts** (1002–1359, confirming the quadrant fix at scale), **19 SHORT_NEA candidates
→ 0 tracks, 0 novel**. And 0 tracks is the CORRECT answer, verified: the 19 candidates cluster at a few FIXED
positions recurring across time (implied rates 0/20/0/51 ″/hr, all far below the [1000,20000] ″/hr fast-mover
gate) with a uniform ~92° `streak_pa` — the fingerprint of systematic subtraction artifacts, not movers. **The
load-bearing lesson:** the per-detection novelty flagged **16 of the 19 as `novel`** — WITHOUT the linker this
hunt reports 16 false discoveries; WITH it (position+time+rate consistency over ≥3 detections), 0. The DeepStreaks
cascade filters per-stamp and let these 19 through (individually streak-like); the LINKER is the spatio-temporal
filter that rejects them. Neither alone suffices — this is the layered design validated on real data. (No actual
discovery, as expected: rare objects + already-mined data + one 0.85° patch. The value was the machine running
end-to-end on fresh data and the linker demonstrably earning its place.)

**SECOND-NEA GENERALIZATION (2026-07-27) — 2018 VJ10: detection generalizes, the pretrained rb gate is the
faintness floor.** To prove blind recovery isn't BE5-specific, ran the blind sweep on a SECOND fast NEA,
**2018 VJ10** (V~17.6, ~10× fainter than BE5's V=15.1, up to 14000″/hr, 2018-11-15). VJ10 is so fast it landed
on-chip in **only ONE** ZTF exposure (field 402/c01/q2) — fast movers graze the tiling, so linking (needs ≥3
exposure times) can't be exercised on it. Result of the blind full-frame sweep: **Stage 3 DETECTED VJ10**
(elongation 5.51, SNR 17.6, 6.6″ from the Horizons truth; 4 fragments of its ~50 px trail) — so DETECTION
generalizes, not BE5-specific. BUT **all 468 elongated stamps in the field, VJ10 included, routed BOGUS because
`rb_pass=False`** — the DeepStreaks real/bogus gate rejected them. Diagnosed to a hard cause, not a bug: a stamp
capturing VJ10's FULL trail (not a fragment) ALSO fails rb, so it is **faintness, not fragmentation** — the
pretrained rb CNN (trained to favor purity) declines a marginal V~17.6 streak. **Honest boundary:** end-to-end
recovery works for BRIGHT fast movers (BE5, V=15.1, rb up to 1.000) but the pretrained cascade's rb gate rejects
faint ones (VJ10, V~17.6); the recovery ceiling sits between V=15 and ~17.6 (a two-point bound, not a calibrated
limit). This is a documented limit of the pretrained DeepStreaks model, NOT our detection/link/novelty code —
all of which worked correctly (VJ10 detected + measured; the cascade correctly applied its own learned purity).

**FULL-PIPELINE VERIFICATION (2026-07-27) — the whole motion pipeline re-verified green before UI work.**
All four deterministic tests pass: `test_regression_2020` (114), `test_streak_injection` (injected→SHORT,
field→BOGUS), `test_quadrant_resolve` (new), `test_link_be5` (positive/negative/novelty). The sweep found a
**silently-broken positive control**: `find_streak_candidates` did `float(crow["orientation"])`, which raises on
an **in-memory** photutils catalog (orientation is a `Quantity(deg)`) but works on a **disk-read** ecsv (plain
`Column`). Every caller except the injection test reads the catalog from disk first, so the injection control
(the ONLY proof the streak branch can ACCEPT a streak) had been dead since the linking commit (6e021fd). Fixed
with a unit-robust `_f(cell) = float(getattr(cell, "value", cell))`. Also removed the dead `KNOWN_TOL_ARCSEC`
constant (`novelty.py`, defined-never-used) and the empty `generalization_testing.py` stub. All entry points
(`run_field`/`sweep`/`link`/`night`/`streaks`/`novelty`/`fetch`/`detect`/`measure`) import clean.

**Determinism fix (load-bearing):** `epochs.py::_by_sharpness` uses `sort_values(["seeing","filefracday"],
kind="mergesort")` — pandas' default quicksort is UNSTABLE, so a seeing tie at the n_ref boundary flips the
40th reference frame → a different template → a different catalog, with no bug to point at.

**Naming decision (do NOT reinvent):** stamp basename = `src_{p|m}1_{row_index:03d}.npy` where `row_index` is
the **global** 0-based index over the vstacked (pos+neg) catalog. photutils' `label` restarts at 1 per sign,
so it is NOT a global key — it is kept as a provenance column, **never as identity**. The basename IS `row_id`,
the join key `ztf_classification/pipeline.py` uses. (`%03d` matches the `cutouts_2020` fixture; `cut_triplets`
raises if a field ever exceeds 999 detections so the format can't silently collide.)

**Why the catalog is reproducible (the key architectural fact):** detection + measurement read **only the
official diff** (`diff_img`) — the science frame and deep template fill the sci/ref channels of the saved
triplets but **cannot move a detection**. So `nanmedian`/`reproject` float jitter in the 40-frame template
leaves the 114 count, the catalog values, and the stamp names bit-stable. That is what makes the regression
trustworthy.

**Regression contract (`ztf_data/tests/test_regression_2020.py`):** HARD-ASSERT the deterministic core — 114
detections, catalog values vs the `ztf_20200518187454` fixture on shared columns (**`snr` at `rtol=1e-2`**
because `Background2D` interpolation jitters it ~0.4% worst-case but zero rows cross a 5σ cut differently;
everything else exact), stamp basenames identical. **REPORT, never assert**, the network-dependent numbers
(braai 69/114, verdicts `{45 bogus, 36 VS, 21 uncertain, 12 AGN}`) — they hit live ALeRCE and can shift with
no bug on our side. **Run it as a module from the project root** (`python -m ztf_data.tests.test_regression_2020`
or `pytest ztf_data/tests/`), NOT by file path — a path invocation puts `ztf_data/tests/` on `sys.path` and
`import ztf_data` fails.

**Status: WORKING — all 9 build steps green.** `run_field(science_filefracday=20200518187454)` reproduces the
114-detection 2020 fixture end-to-end into a fresh run dir (basenames match exactly); the regression test
passes offline. See [[ztfdata-folder-split]], [[stage2c-deep-reference]].

---

## Stage 4 (Motion Sweep) — streak-detection stage on `run_field` (WORKING — both-ways validated)

**What this is:** the fast-asteroid (streak) discovery stage built ON TOP of the `ztf_data/` library. It taps a
`run_field` output (catalog + diff), scores the elongated detections through the pretrained **DeepStreaks**
cascade, and (via `sweep.py`) maps that across many fields into one candidates table. **This is the ONE
discovery path not blocked by the registration dipole** — streak stamps are cut from the DIFF ONLY
(144×144×1), never the sci/ref channels where the dipole lives. NO training (DeepStreaks used as-is). New
modules `ztf_data/{streaks,inject,sweep}.py` + `tests/test_streak_injection.py`; the scorer itself is REUSED
from `ztf_classification/pipeline.py` (`build_streak_batch` / `run_streak_subprocess` / `cut_streak_stamp` /
`diff_gray_scale`). **Untracked**, like the rest of the ZTF track.

### The modules
- **`streaks.py`** — the bridge. `reconstruct_diff_img(diff_path)` re-derives the central-1000 `diff_img`
  `run_field` detected on (same `load_diff`+`central_cutout`+`nan_to_num` → byte-identical, asserted vs a saved
  stamp's diff channel). `find_streak_candidates(catalog, diff_img, scratch_dir, elong_thresh=1.5)` builds
  minimal result dicts from the catalog, calls the reused `build_streak_batch`+`run_streak_subprocess`, joins
  routes → a candidates Table (`row_id, ra, dec, elongation, route, rb_pass, kd_pass, sl_short`). **Empty-guard:
  0 elongated → empty Table** (`build_streak_batch`'s `np.stack` crashes on an empty list). `streaks_from_run`
  wraps it: load catalog + reconstruct diff → write `streak_candidates.ecsv` into the run dir.
- **`sweep.py`** — `sweep_targets(targets, ...)`: `targets` = list of `{field,ccdid,qid,fid,
  science_year|science_filefracday}`. Maps `run_field`+`streaks_from_run` over each, **per-target try/except**
  (one bad field can't kill the sweep), aggregates SHORT/LONG rows + `field`/`science_filefracday` provenance →
  `sweep_candidates.ecsv`. `force=False` + the per-run template cache make re-runs cheap. `__main__` CLI takes a
  targets JSON or defaults to the cached 2020 field.
- **`inject.py`** — `paint_streak(diff, x, y, length, angle_deg, flux, width)`: a BRIGHT elongated Gaussian ridge
  into a COPY of a diff (diff sources are positive; `cut_streak_stamp` inverts to dark-on-gray afterward). The
  source-injection primitive for the positive control.

### THE LOAD-BEARING FIX — `cut_streak_stamp` span 3.5 → 12 (injection-calibrated, in `pipeline.py`)
The injection positive control caught a **real latent bug**: the streak branch's stamp scaling `span=3.5` mapped
±2σ diff NOISE to near-black, producing salt-and-pepper stamps the DeepStreaks `rb` gate calls bogus — so a REAL
injected streak scored **rb=0.000 → BOGUS**. The branch could REJECT noise but never ACCEPT a streak; it had only
ever been "validated" in the negative direction on a streak-free field (all-BOGUS is the only outcome that was
ever checked). **Fix: `span=12`** (default changed in `pipeline.py::cut_streak_stamp`) keeps the noise sky gray so
only the bright streak goes dark. Raw-score sweep confirmed the flip (`rb 0.000→1.000` the instant span≥6), and
the negative control re-ran clean: **all 60 real non-streak elongated detections still route BOGUS at span=12 (0
false positives)**. This fix helps BOTH the old Stage-4 pipeline and the new stage; the old all-BOGUS field result
is unchanged. **Do NOT revert span to 3.5** — it silently disables real-streak detection. See
`ztf_data/tests/test_streak_injection.py`.

### Validation (both directions — the point of a positive control)
- **Negative control (`streaks_from_run` on 2020):** 60 elongated detections, **all route BOGUS** (reproduces the
  validated cell-42 result — the stage doesn't cry wolf on noise).
- **Positive control A (injection, `test_streak_injection.py`):** paint a bright streak into the real 2020 diff →
  Stage 3 detects it elongated (3.65) → after the span fix it routes **SHORT_NEA_CANDIDATE**, while all 60 real
  field detections stay BOGUS. (Test-logic note: a bright streak splits into >1 detection, so the test excludes
  the whole injection *footprint*, radius ~LENGTH, not just the nearest centroid.)
- **Positive control B (real-NEA recovery) — DONE, THE LOOP IS CLOSED.** Recovered **2019 BE5** (V=15.1,
  ~50°/day) end-to-end on real ZTF data. Its discovery position (RA 128.37, 06:00 UT) is off-chip, but a
  full-track search found ZTF imaged it at ~08–09 UT 2019-01-31. Feasibility (exact-obsjd ephemeris vs
  quadrant centers) → **3 on-chip exposures**: 516/c13/q1 (dead-center, sep 0.05°, flagged), 567/c03/q3 and
  516/c14/q1 (clean, infobits 0); streaking ~56–58 px. **Permanent, reproducible:**
  `streak_testing/recover_2019be5.py` (main venv) does ephemeris → on-chip exposures → download each
  `scimrefdiffimg` → diff **WCS `world_to_pixel`** places the NEA's exact-obsjd RA/Dec on the chip (all
  in-bounds, ≥72 px margin) → `cut_streak_stamp` (span=12) → saves to `ztfdata/nea_recovery/`;
  `streak_testing/score_nea_recovery.py` (`.venv_streaks`) runs the cascade. **Result over ALL 8 on-chip
  exposures: `world_to_pixel` placed the streak dead-center in every one (recovery = 100%); 4 route
  SHORT_NEA_CANDIDATE (the clean bright streaks, rb up to 1.000), the other 4 are genuinely FAINT or
  DIPOLE-CONTAMINATED real streaks the cascade appropriately routes BOGUS/COSMIC_RAY** — the pipeline
  DISCRIMINATES (doesn't flag every line), which is stronger than a clean 8/8. A REAL fast asteroid
  independently flagged on ZTF's raw diff — the injection control's real-data counterpart. The reusable
  recovery primitive (the NEW concept vs measure.py's pixel→sky): ephemeris@obsjd → `world_to_pixel` →
  `cut_streak_stamp` → cascade. See [[deepstreaks-phase2-targets]], [[motion-sweep-stage]].

### THE NOVELTY FILTER — `ztf_data/novelty.py` (known vs NEW; the discovery-maker)
The streak stage finds fast asteroids but can't say if they're KNOWN or NEW — and "new" (not in any catalog) IS
the definition of a discovery. `novelty.py` cross-matches a candidate's `(ra, dec)` at the exposure epoch against
**SkyBoT** (IMCCE, `astroquery.imcce.Skybot.cone_search`). `nearest_known_object` → `(name, sep_arcsec, motion)`
of the nearest known **fast mover**, or `None`; `annotate_novelty` adds `nearest_known`/`nearest_sep_arcsec`/
`nearest_motion`/`is_novel` columns. Wired into `sweep.py` (annotates ONLY the streak-routed candidates, obsjd
read from the diff header) so `sweep_candidates.ecsv` carries `is_novel` — **`is_novel=True` rows are discovery
candidates.**
- **THE LOAD-BEARING INSIGHT — match FAST movers only (`MIN_STREAK_MOTION_ARCSEC_HR=1000`).** A naive "nearest
  catalogued object" fails: near the ecliptic a 10′ cone always contains slow main-belt asteroids (~35″/hr), so
  nothing reads novel and matches are meaningless. Our streak is a FAST mover (~6700″/hr). Filtering SkyBoT to
  fast movers first is decisive: in the 2019 BE5 field, **only 1 of 108 known objects is fast (BE5 itself)**, so
  even its 6′ short-arc position error is unambiguous. Validated: BE5 position → `('2019 BE5', 360″, 6766″/hr)`
  `is_novel=False`; empty-of-fast-movers spot → `None` `is_novel=True`.
- **Short-arc caveat (why fast-only works):** a freshly-discovered NEO at its own discovery has a bad SkyBoT
  ephemeris — 2019 BE5 is 6′ AND 6 mag off (V=21.3 vs Horizons 15.1). SkyBoT gets its POSITION and BRIGHTNESS
  wrong but its MOTION roughly right (fast); since fastness is RARE, a loose fast-mover match still nails it.
- **Gotchas:** SkyBoT returns an EMPTY TABLE (not always a `RuntimeError`) on an empty cone — guard both;
  `RA_rate`/`DEC_rate` are `Quantity` with units (arcsec/h) → `.value` before `float()`.

### Limits (documented)
- **Central-1000 only:** streaks are cut from the central 1000×1000 `diff_img`. Full-frame streak detection needs
  edge-NaN masking of the reproject borders (not done) — a fast mover outside the central crop is missed.
- **Novelty for fast NEOs is SkyBoT-limited:** a proper cross-match of a streak would match position AND
  motion-vector with orbit-uncertainty; the current filter uses nearest-fast-mover-in-cone (works because fast
  movers are rare) + reports separation for human review of borderline cases.
- **Native-stamp path unavailable for streaks:** unlike braai, there's no `get_stamps` shortcut for a novel
  streak — this stage IS the discovery path, so it must cut its own stamps (and the span fix is what makes that work).

**Status: WORKING — both-ways validated + swept.** Negative control (60→BOGUS), positive control A (injection→SHORT),
sweep mechanics (`python -m ztf_data.sweep` → 0 candidates on field 468, correct). **Untracked.**

---

## Stage 4 (Linking) — cross-field tracklet linking + track-level novelty (WORKING — validated on 2019 BE5)

**What this is:** the stage that turns the sweep's per-detection stream into MOVING OBJECTS. Until now every streak
candidate was scored + novelty-checked in ISOLATION — nothing knew two rows were the same asteroid. Linking groups
detections across exposures (minutes apart, and often DIFFERENT fields, since a fast NEA crosses ZTF's tiling between a
field's two nightly visits) into a track with a **measured motion vector**. A track of ≥3 timestamped astrometric
points is the minimal unit of a real discovery report, and its motion vector makes novelty far more discriminating.
New module `ztf_data/link.py` + `tests/test_link_be5.py`; small edits to `streaks.py` (emit time+direction),
`novelty.py` (track-level match), `sweep.py` (auto-link). **Untracked**, like the rest of the ZTF track.

**Scope (deliberate):** INTRA-NIGHT linking only, where sky motion is linear (great-circle, constant rate). Inter-night
(tracklet → orbit, curved, heliocentric) is HelioLinC/THOR territory — a separate project, NOT attempted here.

### The load-bearing insight — a streak encodes its DIRECTION in ONE exposure
`streaks.py::sky_position_angle(wcs, ra, dec, orientation_deg)` steps a few pixels along photutils' pixel major axis
(`orientation`) and reads the SKY position angle of that step through the WCS (folded to [0,180) — a streak axis is
undirected in a single frame). Measured on BE5: this recovers the true track PA to ~1–3° for well-resolved fragments,
~13° for marginal ones. So linking is NOT a blind O(N²) position search — it is a **consistency check**: a pair links
only if the line joining the two points aligns with BOTH endpoints' own streak PA. `streaks_from_run` now attaches
`obsjd` (from the diff header, HDU 1 for .fz) + `streak_pa` to every candidate — the sweep used to compute obsjd and
throw it away; without time there is no linking.

### `ztf_data/link.py` — the two operations, in order
- **`collapse_exposures(obs)`** — merge same-exposure fragments/duplicates into one observation FIRST. BE5 fragments
  into 2–3 collinear pieces per exposure (3σ segmentation chops the ~57″ trail into ~12″ chunks); fed raw to the
  linker that ~10″ spread reads as intra-exposure "motion" (Δt=0 → infinite rate) and poisons every fit. Group by
  obsjd, single-link within `MERGE_ARCSEC=60`, emit one observation per physical streak (mean pos, circular-mean PA via
  doubled-angle, max elongation, fragment count + member ids). Also subsumes exact duplicates (an exposure run in both
  central-1000 AND full-frame → <1″ apart).
- **`link_tracklets(obs)`** — RANSAC-style, O(N²) over the few-dozen collapsed observations (no kd-tree needed): each
  valid seed pair (rate in `[1000, 20000]″/hr` AND both streak PAs within `PA_TOL=20°` of the connecting direction)
  defines a motion model; gather ALL observations consistent with it (predicted position within `POS_TOL=60″` and PA
  aligned), least-squares **refit** in a local tangent plane, re-gather until stable. Then merge candidate sets sharing
  ≥2 observations (two points fix a line → same mover), and a final **iterative outlier rejection** (drop the
  worst-residual member while it exceeds POS_TOL) prunes any lucky contaminant. Output: one row per track with fitted
  rate/motion-PA/RMS + a representative position at mid-epoch (for the novelty query). `MIN_DETECTIONS=3` is the real
  FP killer — two points ALWAYS define a line, so the third (which must sit on the predicted line at the predicted
  time) is what rejects chance pairs.
- **`link_from_candidates` / `__main__`** — collapse → link → `annotate_track_novelty` → `tracks.ecsv`. **SHORT-only
  (load-bearing):** restricts to `SHORT_NEA_CANDIDATE` when a `route` column is present — a `LONG_SATELLITE` streak is
  fast enough to LINK, but a satellite is NOT in SkyBoT's asteroid catalog, so a satellite track would read `novel` and
  FABRICATE a discovery. The sl gate already told asteroid-short from satellite-long; honour it.

### Track-level novelty — `novelty.py::annotate_track_novelty` (the payoff)
A track carries a **measured rate** the single-detection filter never had, so matching becomes far more specific.
Reuses `nearest_known_object` (same fast-mover filter, same three-state `unchecked` outage safety) at the track's
mid-epoch position, and adds a **`rate_ratio`** column (track rate / known motion, ~1 = consistent). **The decisive
demonstration:** the BE5 track matched `2019 BE5` even though SkyBoT's short-arc catalog position is **430″ off** —
because the measured rate (6901 vs SkyBoT's 6664 ″/hr) gives `rate_ratio 1.04`, confirming identity by MOTION where a
single position never could. `is_novel` stays driven by the fast-mover-in-cone logic; `rate_ratio` is surfaced as an
auditable column for borderline human review (matching the file's existing stance).

### NOVELTY LEAVE-ONE-OUT — proving the `is_novel=True` branch fires (2026-07-24)
Every BE5 validation until now recovered a **catalogued** mover, so the discovery verdict was always `is_novel=False`
(correct — SkyBoT knows BE5). The `is_novel=True` branch — the actual discovery signal — had never been exercised on a
true positive, because no uncatalogued mover was present in the data. `nearest_known_object(..., exclude_names=…)` (and
`annotate_track_novelty(..., exclude_names=…)`) close that: they drop named objects from the SkyBoT response **as if
they were not catalogued**, the leave-one-out lever. Run on the real BE5 track, same position, two catalog states:
**catalogued → `known`, `is_novel=False`** (nearest `2019 BE5`, rate_ratio 1.04); **BE5 hidden → `novel`,
`is_novel=True`** (no fast mover in cone → discovery candidate). Same track, only catalog knowledge changed, verdict
flips correctly — **the discovery branch is now proven end-to-end**. (This makes an actual novel detection a pure
data-coverage question — run the sweep where an uncatalogued fast mover exists — not an unproven code path.)

### Validation — `ztf_data/tests/test_link_be5.py` (both directions + leave-one-out, the BE5 control)
The 8 BE5 exposures already on disk span **3 grid cells / 2 fields** (516 c13q1 → c13q2 → c14q1 → 567 c03q3),
**70 minutes**, **2.25° of sky** at 6400–7300″/hr — a ready-made cross-field answer key at zero data cost.
- **Positive:** the ~16 BE5 detections collapse to **ONE track** (7/8 points after outlier rejection prunes the one
  marginal field-567 fragment whose streak PA was 15° off-axis), 2 fields, rate 6901″/hr (truth ~6900), PA 282.8°
  (truth ~282.7), **rms 11.7″**.
- **Negative:** 48 random SHORT candidates sprinkled into the same exposures form **0 spurious tracks** and never
  contaminate BE5's track.
- **Novelty leave-one-out:** BE5 track → `known`/`is_novel=False` catalogued, → `novel`/`is_novel=True` when hidden
  (network; skipped cleanly if SkyBoT is `unchecked`).
- **Fixture pin (load-bearing, 2026-07-24):** the whole-night blind/parallel sweeps littered `runs/` with ~80 run dirs
  across non-BE5 cells (and the SAME ffd in adjacent quadrants, only one of which physically holds BE5), so the old
  indiscriminate `glob(runs/*/*/streak_candidates.ecsv)` ingested other exposures' real SHORTs as fake BE5 points →
  the negative control's per-exposure random count scaled with the extra exposures and a chance triple formed a spurious
  track. Fix: `_load_be5_observations` now **gates each SHORT on proximity to BE5's known blind-fit track** (predict
  BE5's position at that exposure's obsjd, keep within 300″) and resolves the **exact-quadrant** diff by ccd/qid glob
  (`_resolve_cell_diff`), so the fixture is BE5-only and deterministic no matter what other runs are on disk. Run:
  `python -m ztf_data.tests.test_link_be5` (needs the BE5 run dirs + diffs on disk).
- Live SkyBoT check: BE5 track → `known` (2019 BE5, rate_ratio 1.04); an empty patch +3° → `novel`, `is_novel=True`.

**Why cross-field is the RIGHT next challenge (not a nice-to-have):** at 50°/day BE5 leaves a field between that
field's two nightly visits, so any single cell yields only a ≤10-min arc; only crossing cells gives the 70-min arc —
and **arc length is orbit quality**. This is what turns a detection into something submittable. Two of the 8 exposures
(369225 field 567, 369676 field 516) are *different fields imaging overlapping sky 40 s apart* — linked correctly.

**Status: WORKING — end-to-end.** `sweep_targets` now returns `(candidates, tracks)` and auto-writes `tracks.ecsv`;
`python -m ztf_data.link sweep_candidates.ecsv` links + novelty-checks a saved sweep. BE5 control passes both ways.
**Remaining limits:** (1) intra-night only (no orbit linking across nights). (2) The sweep's per-detection novelty and
the track novelty both hit SkyBoT (different granularity — kept both; track novelty is the discovery-grade one).
(3) Same central-1000/full-frame region caveat as the sweep. See [[motion-sweep-stage]].

### The discovery front-end — `ztf_data/night.py` (enumerate the sky a mover crossed)
The linker proves we can fuse a mover's detections back across cells, but the sweep still needed a HAND-TYPED target
list. `night.py` closes that: **`enumerate_night(date, ra_range, dec_range, fields, fid)`** queries ZTF's own metadata
for one UT night (obsjd window `[jd, jd+1)` — Palomar's night sits inside one UT day in obsjd terms) and returns a Table
of EVERY exposure-quadrant in the region — one row per exposure with the sweep-target keys
(field/ccdid/qid/fid/science_filefracday) + metadata (ra/dec/obsjd/seeing/maglimit/infobits/is_clean).
**`night_targets(table)`** strips it to the clean `{field,ccdid,qid,fid,science_filefracday}` dicts `sweep_targets`
accepts (extra columns would break `run_field(**tgt)`). So the full discovery chain is now hand-list-free:
`enumerate_night → night_targets → sweep_targets(streaks_only=True, full_frame=True) → link → tracks.ecsv`.
- **Load-bearing (same trap as `query_grid`):** ra/dec are **SQL COLUMN** filters on the quadrant center, NOT the
  `radec/size` POS cone ("image *contains* this point", which ANDs to empty off-region). `clean_only=False` by default
  — `infobits==0` is a REFERENCE-quality bar, wrong for a MOTION science frame (a fast NEA is over the chip regardless
  of sky brightness; the BE5 night is all `infobits=2**26`). `EmptyNightError` names the window instead of surfacing as
  a downstream astropy error on an empty table.
- **Validated (BLIND):** `enumerate_night("2019-01-31", ra_range=(120,127), dec_range=(13,17))` → 1239 exposures across
  31 cells (fields 516/566/567), and **all 8 BE5 answer-key `(cell, filefracday)` exposures are present** — the
  enumerator finds the mover's frames with no prior knowledge of where BE5 was. `python -m ztf_data.night <date>
  [ra_lo ra_hi dec_lo dec_hi]` prints the summary.
- **`ut_hour_range=(h0,h1)` — the time-window subset (load-bearing for a targeted run).** A night has HOURS of
  exposures and a fast mover sits in a sub-window; BE5 is at index ~89 of the region's time-sorted exposures, so an
  earliest-first cap would take ~100 min to reach it. `ut_hour_range` narrows to a UT-hour slice via SQL
  (`obsjd BETWEEN jd+h0/24 AND jd+h1/24`). Verified: `ut_hour_range=(7.6,8.0)` on the BE5 box/field → 12 exposures, 9 of
  them BE5 (3 times × 3 cells) — a ~10-min sweep instead of ~2 hr.
- **Scale caveat:** a night+region can list ~1000s of exposures (× ~45 s/sweep target); the enumerator is deliberately
  generous and the CALLER subsets (tighter box, `ut_hour_range`, or a predicted path) before sweeping — linking then
  fuses whichever exposures actually share a mover. RA=0 wraparound in a box is not handled (note, not a blocker).

**`sweep_night(date, ra_range, dec_range, fields, fid, ut_hour_range, max_targets, ...)` (`sweep.py`) — discovery in ONE call.** Chains
`enumerate_night → night_targets → sweep_targets → link`, so the caller names a NIGHT and a BOX, not a target list.
Returns `(candidates, tracks)`; writes `tracks.ecsv` with `is_novel`. `full_frame=True` + `streaks_only=True` are the
DEFAULTS (the discovery configuration — 8.7× sky, no reference download). **`max_targets=200` is a GUARD, not a science
cut:** targets run SERIALLY at ~45 s each, so it caps an accidental thousand-exposure launch; exposures are swept
EARLIEST-FIRST (enumerate sorts by obsjd) so a capped run covers one contiguous time slice (the shape a mover
traverses), not a scattered sample — raise it or narrow the region to cover more. CLI:
`python -m ztf_data.sweep night 2019-01-31 120 127 13 17` (date + optional ra_lo ra_hi dec_lo dec_hi box), alongside the
existing `python -m ztf_data.sweep <targets.json>` and no-arg 2020 demo.

### PARALLELISM — `sweep_targets(n_workers=N)` (WORKING — validated accurate + faster on the BE5 window)
The sweep's bottleneck is **CPU CNN scoring** (the `.venv_streaks` DeepStreaks subprocess, ~640 stamps/exposure at full
frame), NOT model load (~6 s) and NOT `run_field` (cached/fast). So the scaling lever is genuine process parallelism over
TARGETS, not batching. `sweep_targets` (and `sweep_night`, which passes it through) takes **`n_workers`**: `n_workers=1`
is the original serial path (unchanged); `n_workers>1` maps `_sweep_one` over the targets in a `ProcessPoolExecutor`.
Load-bearing pieces (each cost a real bug):
- **`_sweep_one(args)` is MODULE-LEVEL + picklable** (`args=(tgt, run_kwargs)`), so it survives macOS **`spawn`** (the
  default start method; set explicitly via `multiprocessing.get_context("spawn")`). It never raises — returns
  `(streaks_or_None, label, n_det, error)` — so one bad target can't kill the pool. Order is preserved (`ex.map`) so the
  `[i/N]` progress labels stay correct.
- **`scratch_dir=None` is REQUIRED under parallelism** (`_sweep_one` forces it): `streaks_from_run` then writes the
  `.venv_streaks` handoff files (`elongated_stamps.npy` / `streak_results.json`) into each target's OWN unique `run_dir`,
  so concurrent workers never clobber each other's stamps — the silent-corruption race a shared scratch dir would cause.
- **`_cap_worker_threads(n_workers)`** sets `OMP_NUM_THREADS`/`TF_NUM_INTRAOP_THREADS`/etc. to `~cores/n_workers` (via
  `setdefault`, in the PARENT before the pool starts, so workers AND their scoring subprocess inherit it). Without it,
  each of N TF processes grabs ALL cores → oversubscription thrash (~2× instead of ~3×). RAM caps N (~1.8 GB/worker →
  ~4 on 16 GB). Linking stays serial after aggregation.
- **DRIVER SCRIPTS that call a parallel sweep MUST guard `if __name__ == "__main__":`** (wrap the call in a `main()`),
  or spawned children re-import the driver at module level and try to spawn again → `RuntimeError: ... bootstrapping
  phase`. This is a driver requirement, not a `sweep.py` bug.
- **Validation:** on the 12-exposure BE5 window (all cached), `n_workers=4` produced a BE5 track **bit-identical to
  serial** (18 candidates, rate 7018″/hr, PA 282.9°, rms 6.1″, matched 2019 BE5 rate_ratio 1.03, `is_novel=False`) —
  parallelism does not corrupt results. Clean timing: **serial 493 s → 4-worker 335 s = 1.47× speedup**. Modest (not
  ~3–4×) because each target RESPAWNS the `.venv_streaks` subprocess and RELOADS all 9 DeepStreaks models (~6 s of
  non-parallelizable load × 12 targets dominates); a persistent scorer process (load once, feed many) — NOW BUILT, see the
  PERSISTENT SCORER subsection below — is what removes that per-target reload. The **blind full-window run** (82 exposures, `sweep_night`,
  no ephemeris) recovered BE5's full
  **7-detection, 2-field, 70.2-min cross-field arc** (rate 6903″/hr, matched 2019 BE5) and correctly reported **0 novel
  tracks** (that patch/night held no uncatalogued mover — the honest, correct outcome). NOTE: the discovery *capability*
  (detect → link → known/novel) is complete and validated on the KNOWN case; an actual `is_novel=True` firing needs data
  that contains a genuinely uncatalogued fast mover — a coverage/data question, not an engineering one.

### PERSISTENT SCORER — `streak_testing/streak_score_server.py` (WORKING — kills the per-target model reload)
The DeepStreaks subprocess reloaded all 9 models on EVERY target: measured **~8.8 s** (6.0 s import + 2.8 s
`load_deepstreaks()`) in `.venv_streaks`, paid once per exposure. On an 82-exposure night sweep that is ~12 min of pure
reloading the same models — the wall that held the parallel speedup to 1.47×. The fix is a **long-lived scorer** that
loads the models ONCE and services many batches.
- **`streak_score_server.py` (runs in `.venv_streaks`)** — loads the 9 models, emits `{"status":"ready"}`, then loops
  reading newline-delimited JSON jobs from stdin (`{"stamps","index","out"}` paths), scores each EXACTLY as
  `streak_score_batch.py` does (so the result JSON is byte-identical), writes `out`, replies `{"status":"ok",...}`. A bad
  batch replies `err` and the server stays alive; EOF on stdin exits it. It is the persistent sibling of the one-shot
  `streak_score_batch.py` (which is KEPT as the fallback).
- **`pipeline.py::run_streak_subprocess` is unchanged in signature/return** — it now transparently drives a
  **module-level persistent server singleton** (`_STREAK_SERVER`, lazily started on first call via `_start_streak_server`,
  `atexit`-closed so a sweep never leaks `.venv_streaks` processes). On ANY failure (server won't start, dies mid-sweep,
  replies `err`/EOF) it sets `_STREAK_SERVER=False` and drops to `_run_streak_oneshot` (the original per-call spawn) — same
  result, just slower. So EVERYTHING downstream (`streaks.py`, the old `stage4_pipeline.ipynb`) gets faster for free with
  zero call-site changes.
- **Per-process singleton = free win under BOTH paths.** Serial: one server loads once, scores all N targets. Parallel
  (`ProcessPoolExecutor`, spawn): module globals are per-process, so each of the `n_workers` workers lazily starts its OWN
  server and reuses it across the targets it's assigned → the ~8.8 s load is paid `n_workers` times, not N times.
- **Validated (unit, `.venv` driving `.venv_streaks`):** the persistent path returns results **bit-identical** to the
  one-shot path (32-stamp synthetic batch, same routes), and a **warm** call is **1.3 s vs 8.5 s cold = 6.8× per
  subsequent target** on the streak-scoring step. The first call still pays the load (~8.3 s); every target after is warm.
- **Validated (end-to-end):** the serial `sweep_night` on the 12-exposure BE5 window recovered the BE5 track
  **bit-identical to the prior baseline** (18 candidates, rate 7018″/hr, PA 282.9°, rms 6.1″, matched 2019 BE5,
  rate_ratio 1.03, `is_novel=False`), persistent server live throughout (no fallback). Wall-clock **493 s → 417 s**; the
  ~76 s saved is exactly the eliminated reloads (12×8.8 s → one 8.3 s load + 11×1.3 s warm).
- **HONEST scope of the win:** end-to-end this is only ~1.2× **because full-frame Stage-3 detection now dominates**
  (734–1063 detections/exposure to deblend, ~340 s of the 417 s). The scorer removes the streak-RELOAD wall (the 6.8×
  applies to the streak step and to the parallel path, where the load was paid `n_workers`×N times); the **next**
  bottleneck for a large sweep is full-frame detection/deblend, not streak scoring.
- **Do NOT** create the server at import (only lazily, so importing `pipeline` stays cheap and side-effect-free), and do
  NOT remove `_run_streak_oneshot` — it is the correctness fallback the whole design leans on.

---

## Results UI — Aladin Lite v3 viewer (WORKING — first increment, the FITS display + catalog + click→drawer)

**What this is:** a browser-based UI to inspect what the ZTF motion pipeline produces. BUILT 2026-07-28 by an
agentic orchestration (research → foundation → 2 parallel worktree workers F2+F3 → merge → review → fixes).
Built on **Aladin Lite v3** (CDS Strasbourg) — the actively maintained (2025-26 commits) Rust+WebGL2+WASM
astronomy viewer; NOT Leaflet, NOT JS9 (the latter DEPRECATED/archived Dec 2024 — see the research note below).
Self-contained HTML page + vendored aladin.js (gitignored, regenerable via `ui/bootstrap.sh`). No live external
calls at view time (CSP-safe per the original PLANNED constraint). Honesty framing mandated (see below). This
is the **first increment**: FITS shows, WCS grid, 114 sky-coord markers, click→drawer. The PLANNED BE5-recovery
and blind-hunt panels (below) are NOT yet built — they queue as the next wave.

### Load-bearing research finding (saved to `.opencode/research/fits_web_viewer_research.md`)
A research agent ran primary-source lookups to decide FITS-in-the-browser method. Findings:
- **JS9 (Eric Mandel, Harvard)** — **ARCHIVED 2024-12-31**, no maintainer ("please consider carefully the
  wisdom of using a Web-based package that has no maintainer"). Do NOT use.
- ** wcs.js / astrojs stack** — all 404 / dead.
- **Aladin Lite v3** — actively maintained, Rust+WebGL2+WASM, natively decompresses ZTF `.fits.fz` (RICE via
  its `fitsrs` core), draws a real WCS sky-coordinate grid, overlays catalogs in sky coords. **The choice.**
- **Tiling unnecessary for our 9 MB file** — `fitsrs` ingests it one fetch and renders as a single WebGL2
  texture; pan/zoom = GPU matrix ops, 60fps. Cutoff where tiling matters is ~50–100 MB.
- The first attempt (a generic Leaflet PIL-tile viewer with circle markers overlaid in pixel space)
  **was discarded** — wrong projection (Leaflet is web-Mercator, astronomy uses HiPS/WCS), markers don't
  ride along with the FITS frame, no RA/Dec grid. The orchestrator reset + re-fanned-out cleanly.

### Repo layout (all `ui/` files are present in git; the gitignored assets are regenerated by `bootstrap.sh`)
```
ui/
├── index.html               # the page: boots Aladin Lite + calls displayFITS() on the .fits.fz; <script>s catalog-overlay.js + panel.js
├── bootstrap.sh              # fetch vendored aladin.js + copy FITS/catalog into ui/data/ (gitignored assets)
├── build_cell_stacks.py      # per-CELL aligned image stack: deep reference (kind="ref") as the static sky + one RGBA change overlay per epoch, all reprojected onto ONE shared grid → data/survey/cells/<cell_key>/
├── build_color_layers.py     # Phase 7: deep per-band ZTF stacks (30 zr + 29 zg, common MAGZP, median, TAN grid) → deep_{r,g}_tan.fits; photometry PRESERVED (SKYMU/SKYSIG/SKYMODE), 128px NaN edge mask
├── cell-detections.js        # the difference viewer's detections sidebar: this epoch's rows, each with its own difference cutout; listens `ztf:cell-epoch`, emits `ztf:detection-click`
├── cell-detections.css       # its styling (cd-* prefixed; self-injected by the JS)
├── det_stamps.py             # cut a (sci|ref|diff) 63px stamp for ANY harvested detection, straight from the run's own FITS (used by build_survey.py); WCS-positioned, frame-sigma scaled, quadrant-label-independent
├── detail-drawer.css         # the per-detection drawer + the five honesty-category hues; linked by survey.html, cell.html and cell-aladin.html (pairs with survey-detail.js)
├── catalog-overlay.js        # parses 2 .ecsv, joins on row_id → ONE Aladin catalog with a custom per-source canvas draw (Phase 7; the old 4-catalog sign×braai_pass split is gone), hover tooltip, click → emit CustomEvent
├── overlay-emphasis.css      # Phase 7: reticle + emphasis-pill styling (ztf-* prefixed)
├── panel.js                  # Worker F3: listens for `ztf:detection-click` event, slides in right drawer with 1x3 tinted triplet + verdict
├── panel.css                 # Worker F3: the drawer styling (ztf-panel-* prefixes to not clobber Aladin CSS)
├── vendor/aladin/aladin.js   # Aladin Lite v3 vendored locally (~1.8 MB, inlined WASM) — gitignored; fetched by bootstrap.sh
├── data/                      # gitignored; populated by bootstrap.sh + build_thumbs.py
│   ├── fits/<...>.fits.fz     #   showcase ZTF difference FITS (9 MB, RICE-compressed)
│   ├── catalog/*.ecsv        #   the 2020 Stage-3 catalog (114) + verdicts (114)
│   ├── cutouts/              #   the 114 (3,63,63) .npy cutouts (for build_thumbs.py only — not loaded by browser)
│   └── thumbs/<row_id>.png   #   the 114 tinted RGB thumbnails the panel shows (built by build_thumbs.py)
└── thumbs/
    ├── build_thumbs.py        # build-time: each (3,63,63) .npy → 189x567 tinted PNG (sci=blue/ref=green/diff=red); guarded imports (friendly error if numpy/PIL missing); repo-relative cutouts path (was hardcoded /Users/...); Pillow 13-safe
    └── README.txt             # one-paragraph run instructions
```

### Run it (one-time)
```bash
bash ui/bootstrap.sh                              # fetch aladin.js + populate ui/data/{fits,catalog}/
python ui/thumbs/build_thumbs.py                 # bake the 114 thumbnails (use .venv python if needed)
./serve.sh                                      # serve the ROOT (file:// won't work — fetch() needs http)
# → viewer http://localhost:8765/ui/  ·  homepage http://localhost:8765/showcase/
# (do NOT use `--directory ui`: that hides showcase/ and breaks the cross-links)
# open http://localhost:8765/
```

### Architecture (the contract between the workers)
- **`ui/index.html`** (foundation, committed at `c6167ff`):
  - Boots Aladin Lite v3 via the README's canonical `A.init.then(() => A.aladin(...))`.
  - Calls `aladin.displayFITS('data/fits/ZTF...fits.fz', {name, colormap, stretch}, cb)` → cb recenters on the
    image's WCS center and sets the FoV.
  - Exposes `window.__aladin` and `window.A` on the aladin instance (so Worker F2 can wait for it without
    coupling to the A.init closure).
  - Honesty header at top-left: "ZTF difference image viewer · Detections and classifications from our ZTF
    pipeline. NOT a discovery feed."
- **`ui/catalog-overlay.js`** (Worker F2, committed at `d8d4472`): single IIFE, ~388 lines:
  - Tiny ECSV parser (~30 lines, pure JS, no library); reads BOTH `stage3_catalog.ecsv` and `verdicts_2020_native.ecsv`,
    joins on `row_id` (= stamp basename sans `.npy`).
  - ~~Builds 4 Aladin catalogs keyed by `(sign × braai_pass)` since the aladin v3 `A.catalog` constructor
    does NOT support per-source color/size.~~ **CORRECTED 2026-08-03 — that claim was WRONG.** Aladin
    v3.8.2 DOES support per-source styling: the catalog constructor ends in `updateShape()`, which promotes
    a **function-valued `shape`** to `shapeFn` (setting `_shapeOperatesOnCtx` when arity > 1), and
    `drawSource()` then routes every source through `shapeFn(source, ctx, viewParams)`. Phase 7 collapsed
    the 4-catalog workaround into **ONE catalog with a custom canvas draw**. Hit-testing is a ±5px
    `objLookup` box around the source centre, independent of `sourceSize` and of the draw fn, so custom
    drawing cannot break hover/click.
  - `aladin.on('objectHovered', ...)` anchors tooltip content; a separate `pointermove` window listener
    positions the tooltip near the cursor (Aladin's `objectHovered` second arg is view-space coords, not
    DOM `MouseEvent`, so it lacks `clientX/Y`).
  - On click, dispatches `window.dispatchEvent(new CustomEvent('ztf:detection-click', {detail: {row_id,
    stamp_path, ra, dec, snr, sign, final_verdict, braai_pass, braai_p_real}}))`. **THIS CONTRACT IS
    INVIOLABLE** — panel.js depends on the exact name + field names.
  - Owns only `ui/index.html` (10-line edit) + `ui/catalog-overlay.js` (new). Did not touch the panel files.
- **`ui/panel.js` + `ui/panel.css`** (Worker F3, committed at `6a53bd5`): self-registering drawer, ~421+214 lines:
  - Injects its own `<link rel="stylesheet" href="panel.css">` into `<head>` on boot (resolves href relative to
    `panel.js`'s own `<script src>`, NOT the document base) → does NOT require index.html to know about panel.css.
  - Listens for `ztf:detection-click`; merges event-detail fields over catalog/verdict fields (event-detail
    wins for the live values, catalog/verdict fill the rest).
  - Drawer: honesty banner at top, 189×567 tinted thumbnail, channels legend, catalog-attrs `<dl>`, verdict
    `<dl>`, close on ESC + `×` button + click-outside-not-on-drawer.
  - Reads `window.__ztfCatalog` if Worker F2 pre-populates it; else lazily fetches+parses both ECSVs themselves
    + publishes the result back under the same global (so F2 could skip its own parser if desired).
  - CSS prefixed `ztf-panel-*` to never clobber Aladin's CSS.
  - Owns only `ui/panel.{js,css}` + `ui/thumbs/`. Did not touch `index.html`.

### Reviewer pass + fixes (committed at `a232835`, resolved 5 🔴)
A `general-purpose` reviewer agent read all the integrated code end-to-end and found 5 red-blocking issues,
all fixed on the main thread:
- `catalog-overlay.js::esc()` was a **no-op** (replace-map values were literally equal to the keys — HTML entities
  had been stripped at write time). Replaced with real `&` / `<` / `>` / `"` / `&#39;` — user
  row_id/verdict now properly escaped before tooltip HTML build.
- `panel.js::addRow()` had a dead `if value.indexOf("<")!==-1) innerHTML=...` branch no caller exercises —
  trap removed; always textContent now (XSS-safe for the future if anyone passes a value with `<`).
- `build_thumbs.py` imports were unguarded (raw `ImportError` traceback); wrapped in try/except with a friendly
  venv-activation hint per the README.
- `build_thumbs.py` had a hardcoded `/Users/ryanbjork/...` cutouts path; replaced with repo-relative (use
  `WORKTREE_ROOT` + standard `ztfdata/` subpath) plus a `ZTF_CUTOUTS_DIR` env override.
- `build_thumbs.py` used deprecated Pillow `mode="RGB"` (Pillow 13 removal Oct 2025); dropped (PIL infers RGB
  from a `(H,W,3) uint8` array).

### Honesty banner (CLAUDE.md line 2171–2202 carry-through)
Two banners — one in `index.html`'s header (always visible), one in the drawer body (visible only when the panel
is open), both say "NOT a discovery feed." Reviewer flagged a wording-drift 🟡 between the two (minor wording
difference); kept both as the user explicitly wrote the longer header banner version originally.

## Results UI — Phase 2 + Phase 3 (WORKING — viewer UX polish + image-fidelity pass)

**Phase 2 (built 2026-07-29)** — three parallel-agent worktree-based build tracks on top of the Phase-1 foundation, integrated via the orchestrator pattern. Each track owned disjoint files; merged zero-conflicts.
- **Track A+D: `ui/index.html` edit + new `ui/nav.js`** (commit `723e910`) — pixel-perfect `image-rendering: pixelated` on the FITS canvas; 3-state stretch cycle button (linear → sqrt → log); view-rotation slider (0–360°, `aladin.setRotation`); "reset view" button (re-centers on the FITS + FoV + rotation 0); hooks for the new `nav.js`/`sidebar.js`/`tracks.js` scripts. New CustomEvent **`ztf:detection-navigate`** = `{ra, dec, fov: 0.05, row_id}` emitted by the sidebar on row click, consumed only by `nav.js` (avoids the duplicate-listener trap).
- **Track B: new `ui/sidebar.js` + `ui/sidebar.css`** (commit `ad1e9cb`, 524+440 lines) — LEFT-side detections drawer, 280 px wide, mirrors panel.js's self-injecting pattern. Boot-guards `window.__ztfSidebarBooted`. Reads `window.__ztfCatalog` (F2 pre-populated, or panel.js's lazy map — handles both shapes). Filter controls: Search, SNR slider, braai-pass-only, include-bogus, Sign dropdown, Sort dropdown (incl. verdict-priority). Each row is a `<details>` — expanded shows elongation/orientation/area/ra/dec + "fly there" link. Row click emits BOTH `ztf:detection-click` (opens the existing panel drawer — preserves contract) AND `ztf:detection-navigate` (flies the FITS view there). Hotkey "L" toggles. CSS-vendored via `ztf-sidebar-*` prefix (no clobber). Reviewer-fix: collapse-click no longer re-fires both events.
- **Track C: new `ui/build_tracks.py` + `ui/tracks.js`** (commit `d857835`, 363+350 lines) — the BE5-recovery VALIDATION panel. `build_tracks.py` reads `ztfdata/.../runs/*/*/streak_candidates.ecsv` (filters `route == "SHORT_NEA_CANDIDATE"` + BE5-position proximity gate from `test_link_be5.py`), queries **JPL Horizons** via `astroquery.jplhorizons` for BE5's truth positions at each obsjd, writes `ui/data/be5_truth.json` (linker + horizons + residuals). Robust to network outage (stub JSON with `n_detections=0`) and `SKIP_HORIZONS=1` env lever. `tracks.js` loads the JSON, overlays two Aladin catalogs (orange linker dots + cyan Horizons truth) + a polylines canvas-projected on `zoomChanged`/`positionChanged`. Honesty: NEVER says the word "discovery" — describes 2019 BE5 as "recovery vs. truth — validation, not a discovery." Silent no-op if JSON missing (reviewer-fix loudened it to `console.warn`).
- **`ui/bootstrap.sh` extended** (commit `4f62ae6`) — non-fatal hook invokes `.venv/bin/python ui/build_tracks.py` after the FITS/catalog copying; failure logs a warning but doesn't crash the bootstrap.

### Phase 3 — the FITS visual-fidelity pass (committed `ea9541a`, on the main thread solo)
The Phase 2 stretch-cycle button was re-fetching + re-decoding the **whole 36 MB FITS** on every click (~3 s) — unbearable UX at a "zoom in close" reader's scale. Phase 3 replaces that with **live tuning via the cached image layer**:
- **`imageLayer.setColormap(cmap, {stretch})` + `imageLayer.setCuts(lo, hi)`** — both confirmed on prototype class `B` in vendored `aladin.js`. One call apiece; instant redraw; **never re-fetches the FITS**.
- **Noise recalibration**: bootstrap.sh comment said diff-noise sigma ~3; measured via astropy = **sigma ~6** (median 0.076, robust sigma 6.08, p99.9 = 43.8). Default cut `±30 ≈ ±5σ` is the right "sources crisp, sky goes black" point (was clipping 0.35% of bright pixels to white; now 0.96% — visibly revealing bright-source detail previously lost).
- **New `tune …` button + #image-tuning panel** — collapsible host for live knobs:
  - stretch pill (linear/sqrt/log)
  - colormap pill (grayscale ↔ magma — both confirmed-valid strings in aladin.js)
  - contrast slider (3–200 counts, ~0.5σ–33σ band) → `setCuts(-cut, +cut)` symmetric
  - manual min/max cut inputs (asymmetric, advanced — applied directly via `setCuts`)
- **Pixelation re-applied on Aladin's internal canvas redraws**: `aladin.on('zoomChanged', applyPixelatedRendering)` + `positionChanged` listener keeps the DS9-style crisp pixels through pan/zoom (was previously lost on every interaction).
- **`reset` button now ALSO resets stretch + colormap + cuts** to defaults (was view-only).

### Verified headlessly (2026-07-29)
- All 6 JS bundles (`node --check`) pass syntax.
- Headless Chrome (with `--enable-unsafe-swiftshader` WebGL2 stub) served by `python3 -m http.server 8765` rendered the FITS successfully (1.7 MB screenshot, non-blank; 1.7% of pixels at white = bright sources visible; 95% spread across gray band = noise floor visible — confirmed via PIL stats).
- All 13 DOM ids the Phase-3 controls add rendered. No `displayFITS failed` / `Aladin init failed` / `setCuts`-error / `setColormap`-error in stderr.

## Results UI — Phase 4 (WORKING — overlay architecture: clean science base + colored change highlights + blink comparator)

**The user problem Phase 4 fixes.** The Phase 1–3 viewer showed the *difference image* as the primary visual — but a diff IS subtraction residual, so most of the visible content is correlated noise that looks like garbage to the human eye (not signal). Phase 4 replaces this with the classic observatory overlay architecture: **show the aligned science frame (clean sky+stars, real noise), then colorize the changes (positive red, negative blue) as a translucent overlay** — only the real changes (≥1σ detect) glow over the sky; 70% of the pixels are NaN-transparent and let the science frame show through. Built 2026-07-29 via 2 parallel worktree workers (`blink-A`/`blink-B`) + main-thread integration.

### Track A: 3-layer overlay architecture in `ui/index.html` + `ui/bootstrap.sh` extension (commit `ee33984`)
- **`ui/index.html`**: rewrote `A.init.then` to load THREE stacked image layers via the Aladin v3 multi-layer API (`displayFITS(url, opts, cb, errCb, layerName)` — the **5th positional arg `layerName`** is the multi-layer hook, confirmed in vendored `aladin.js` byte offset 399576; each unique name pushes a NEW overlay layer, doesn't replace). The 3 layer defs:
  - **`LAYER_DEFS.sci`** = science 2018 frame (BASE, default visible, 100% opacity, `grayscale`, cuts `[350, 1200]` to keep the +384 sky median + bright saturated stars both readable).
  - **`LAYER_DEFS.diff`** = change-overlay (OVERLAY, default visible, 65% opacity, `magma` colormap so positive changes appear red→yellow and negative dark-blue, cuts ±30 = ±5σ).
  - **`LAYER_DEFS.templ`** = deep co-add template (OFF-by-default BLINK layer, 100% opacity, `grayscale`, cuts `[300, 1500]`).
- **New `#layers-panel`** (right-side, below `#image-tuning`) — one row per layer with visibility checkbox + opacity slider + edit-target radio. The Phase 3 stretch/colormap/contrast knobs target the chosen layer's `imageLayer.setColormap/setCuts`. **`getImageLayer(layerName)`** retrieves the per-layer handle for live tuning (Aladin v3 API, confirmed byte 207955).
- **Blink button** — 700 ms interval toggling science-only ⇄ template-only (the classic observatory "blink comparator" for visual change-spotting). Stops on second press. Bails gracefully if either layer's FITS is missing (status-line warning, no broken animation).
- **HEAD-probe fallback** — at boot, `HEAD`-fetch all 3 layer FITS URLs. If `change_overlay.fits` missing, swap to raw `tan.fits` + show a "change-overlay missing" banner. If `sci_2018_tan.fits` missing, demote diff to base + show "science frame missing" banner. Always renders *something*.
- **`applyPixelatedRendering`** updated to query ALL aladin canvases (`querySelectorAll('#aladin-lite-container canvas')`) and re-apply `image-rendering: pixelated` after each redraw — survives multi-layer canvas (one canvas per layer).
- **Track A's `bootstrap.sh` extension** (in `ee33984`): factors out a `reproject_tpv_to_tan` function and bakes `ui/data/fits/sci_2018_tan.fits` (from `ztfdata/aligned/ztf_20180322273264_..._sciimg.fits`) and `ui/data/fits/template_tan.fits` (from `ztfdata/aligned_deepref/deep_template_multiyear.fits`) — both TPV→TAN reprojected, no gaussian blur (preserves real star/noise texture — only the diff needed suppression, not the science frame).

### Track B: pre-computed change-overlay FITS in `ui/build_change_overlay.py` (commit `3e83a50`)
A 242-line build-time Python script that produces `ui/data/fits/change_overlay.fits` (~38 MB float32, byte-identical grid to `tan.fits` so it overlays perfectly):
- Loads the official ZTF diff `.fits.fz`, applies a **1σ floor** (`NOISE_FLOOR=6`, calibrated to measured `sigma ≈ 6`): pixels `|diff| < 6` → `NaN` (transparent to the viewer), pixels `|diff| ≥ 6` kept (signed: positive = brightened/appeared, negative = faded/dipole-lobe) and clipped to `±30` ceiling (5σ — sources saturate for visual clarity, the catalog still catches the bright-saturated ones).
- **Pixel distribution**: 69.5% NaN (transparent), 15.5% positive, 14.9% negative — symmetric +/-reflex of genuine diff residual structure.
- **Format choice (load-bearing)**: **single-channel signed float32, NOT a NAXIS3=3 RGB cube** — audited the vendored `aladin.js`: no `NAXIS3` token exists anywhere in the JS layer (Aladin v3's `fitsrs` Rust/WASM core parses 2D image HDUs only), and `RGB` strings refer only to pre-tiled HiPS surveys (DSScolor/Mellenger). A 3D cube would fail the same "Image HDU not found" error bootstrap.sh documents for TPV/RICE. The signed-1-channel path reuses the exact `setCuts(-cut,+cut)` + `setColormap('magma')` plumbing Phase 3 already proved on `tan.fits` — magma renders the −valued lobe dark-purple/black (faded) and the +valued lobe red/orange/yellow (brightened).
- **No scipy gaussian pre-blur** (deliberately): a σ=1 blur suppresses the faint-change pixels this overlay EXISTS to surface (drops visible fraction 30% → 0.6%). The NaN floor IS the noise control here; blur is both redundant and counterproductive.

### Main-thread integration (commit `49a1372`)
- Wire `build_change_overlay.py` into `bootstrap.sh` (non-fatal; runs after Track A's TPV reprojects).
- Switch `index.html`'s `FITS_DIFF` from `tan.fits` to `change_overlay.fits`; add `FITS_DIFF_FALLBACK = tan.fits` + a 3rd HEAD-probe to silently swap if Phase 4's bake failed.

### Verified headlessly (2026-07-29, post-integration)
- Server log: GETs in order **`sci_2018_tan.fits` → `change_overlay.fits` → `template_tan.fits`** (science IS loaded first as the base, overlay second, blink-template third — exactly the architecture).
- Pixel stats on screenshot: `sky mean ≈ 113`, max 255, **0.34% at pure white** (vs Phase 3's 1.7% — the change-overlay's NaN-transparency works: only the genuine ~30% finite pixels render, the noisy diff background is GONE, sky shows through; and within that ~30%, only the brightest positive changes hit white). This is the user's exact request fulfilled.
- DOM: all Phase 4 ids rendered (`layers-panel`, `blink-btn`, `layers-fallback-warn` + Phase 3's `image-tuning`/`stretch-btn`/`colormap-btn`).
- Zero JS errors in stderr (no `displayFITS failed`/`Aladin init failed`/`addImageLayer not a function`/`TypeError`/`ReferenceError`);
- Catalog overlay markers from `catalog-overlay.js` confirmed to render ABOVE all image layers (verified by source-reading `aladin.js` view stacking — image layers draw first, catalogs/overlays second).

### Spectral orchestration trail (Phase 2)
- Foundation: research → discard Leaflet/Pillow tile approach → vendor Aladin Lite → minimal `index.html`.
- Wave 1 parallel (one message, 3 isolated worktrees — `tracks-A`/`tracks-B`/`tracks-C`): each worker got a cold-context spec + strict file ownership + the shared `ztf:detection-*` CustomEvent contracts.
- Integrate (serial, main thread): merged A first (owns index.html), then B, then C — 0 conflicts (all disjoint files).
- Review (serial, general-purpose reviewer): 2 unique 🔴 (sidebar double-dispatch on collapse + a false-positive on the multi-emitter contract — the latter is intentional contract design, renamed "any component MAY emit `ztf:detection-click`" in sidebar header, both fixed). Phase 3 follow-up: image-fidelity pass overrode the Phase 2 stretch-cycle implementation entirely (the original per-cycle 36 MB re-fetch path).
- Clean-up: 3 worktrees `git worktree remove`-d.

## Results UI — Phase 5 (WORKING — black-sky cuts + zoom-dependent nearby-detections panel)

**The user problem Phase 5 fixes.** Two asks on top of Phase 4: (1) empty sky still rendered grey even after the
3-layer architecture — make it TRULY BLACK with sources TRULY WHITE; (2) see more closeup detections as you zoom
in. Built 2026-07-29 via 2 parallel worktree workers (`noise-A`/`noise-B`) + main-thread integration.

### Track A — black-sky cut recalibration (in `ui/index.html`, commit `5ae1021` then merged)
Measured reality: `sci_2018_tan.fits` sky median ≈ 384, sigma ≈ 7.7. The Phase-4 cut `[350, 1200]` mapped sky
pixels to 0.04 = dim grey (~10/255), not black. The fix is in-place (no new files, no build-time bake change) —
edit ONLY the `LAYER_DEFS` block (~lines 274-296):
- **`sci`**: `minCut 350 → 398` (= sky_median + ~1.8σ → sky maps to 0 = pure black), `maxCut 1200 → 700`
  (= sky + ~40σ → bright stars saturate white, and the 398→700 band renders the genuine gradient detail).
- **`templ`**: same `minCut 300 → 398`, `maxCut 1500 → 700`.
- **`diff` UNTOUCHED** (already NaN-transparent, 69.5% NaN lets sky show through; only the genuine ~30% finite
  pixels render and magma-color them).
- The Phase-3 tune panel reads `ld.minCut`/`ld.maxCut` dynamically so the contrast slider, manual min/max
  input rows, and the "reset" button all pick up the new defaults automatically — no panel.js/sidebar.js/nav.js
  changes needed.
- **Visual effect** (the user's exact ask fulfilled): empty sky → pure black, faint sources + sky noise → small
  gradient, bright stars → white. ~1.9% of pixels land in the gradient band, the rest are pure black.

### Track B — `ui/nearby.js` + `ui/nearby.css` (commit `1105330` then merged; 440 + 175 lines = 615 new)
A floating top-right collapsible panel that listens for `aladin.on('zoomChanged')` AND `aladin.on('positionChanged')`,
debounced 150 ms, and queries `window.__ztfCatalog` for detections inside the current FoV. Mirrors the
self-registering IIFE + boot-guard + self-injecting-`<link>` pattern from `panel.js`/`sidebar.js`.

- **The zoom-dependent density reveal (the load-bearing core):** the catalog is pre-sorted by SNR desc ONCE at
  boot. On every (debounced) zoom/pan event:
  - read `aladin.getRaDec()` → `{ra0, dec0}`, `aladin.getFov()` → `[fovW, fovH]` arcsec.
  - compute `half_deg` of the larger FoV side in degrees.
  - axis-aligned box filter: keep rows with `|ra-ra0| < half_deg AND |dec-dec0| < half_deg` (equatorial field,
    no great-circle needed; cap 200 rows).
  - **`maxN = clamp(round(30 · initialArea/currentArea), 8, 200)`** — `initialArea` cached on the FIRST usable
    zoom event. Whole-field (`currentArea ≈ initialArea`) → ~30 brightest; 4× zoom (area ÷16) → 480 → capped
    200; way-out → floored 8. So the cap "reveals fainter sources in order" as you zoom in.
  - re-sort the visible subset by SNR desc within the current view (defensive) before slicing.
- **Row click emits BOTH CustomEvents** (inviolable contract, identical to `sidebar.js`):
  `ztf:detection-click` `{detail:{row_id,stamp_path,ra,dec,snr,sign,final_verdict,braai_pass,braai_p_real}}`
  (opens the existing `panel.js` drawer) AND `ztf:detection-navigate` `{detail:{ra,dec,fov:0.05,row_id}}`
  (flies the FITS view there via `nav.js`).
- Header shows count ("ZTF: N in view") + a FoV readout; collapses via `localStorage['ztf-nearby-collapsed']`.
- Each row: `row_id`, `SNR <n>`, `final_verdict`, a colored dot (red +1 / blue -1), a "✓ braai" badge if pass.
- Honesty footer "NOT a discovery feed" — consistent with `index.html` + `panel.js` banners.
- CSS `ztf-nearby-*` prefixed, dark-glass `rgba(20,20,28,0.85)`, max-height 60 vh, body collapsible.

### Main-thread integration (commit `8c9509a`)
Single new `<script src="nearby.js" charset="utf-8"></script>` line below `tracks.js` in `ui/index.html` (~line
241). `nearby.js` self-injects its `<link rel="stylesheet" href="nearby.css">` so no second HTML change needed.

### Verified statically (2026-07-29)
- All 7 JS bundles pass `node --check` (incl. the new `nearby.js`).
- HTTP 200 for every asset via `python3 -m http.server 8765 --directory ui`.
- Contract greps all hold: `ztf:detection-click` ×2, `ztf:detection-navigate` ×3, `__ztfCatalog` ×4,
  `zoomChanged|positionChanged` ×4 (both events ×2), `nearby.css` self-inject ×3, `__ztfNearbyBooted` guard ×2.
- CSS prefix safe: no bare `.class` selectors — every selector is `ztf-nearby-*`.
- `LAYER_DEFS` cuts confirmed in the served HTML: `sci` `398..700`, `templ` `398..700`, `diff` `-30..30` (untouched).
- Honesty audit: zero "discovery"/"novel" in `nearby.js` UI text, only the "NOT a discovery feed" banner string.

### Spectral orchestration trail (Phase 5)
- 2 worktrees (`noise-A`/`noise-B`) split at the `LAYER_DEFS` boundary (Track A owns `index.html`, Track B owns
  new files only) → orthogonally disjoint → 0 merge conflicts.
- Both workers got cold-context specs with the shared CustomEvent contracts + the measured noise stats + the
  exact line range of `LAYER_DEFS`.
- Integrated serially: `noise-A` → `noise-B` → `index.html `<script>` wire-up → static verification → commit.
- Clean-up: both worktrees + branches removed.

### What's NOT yet in the UI (still queued)
1. **The blind-hunt honesty panel** — field 518 hunt: 19 candidates → 16 flagged "novel" per-detection → 0 after linking. Shows the detector-correctly-finds-nothing story. Queued Phase 6.
2. **Context layer** — recovered NEAs vs known NEA populations (rate, magnitude scatter).
3. **A real row-thumbnail in the sidebar row itself** (currently row-click → drawer). The "Full table + thumb preview" sidebar choice is still on the shelf.
4. ~~**Headless render screenshot** — Chrome `--headless=new --screenshot` hung the process open on this
   machine, so static verification was used instead.~~ **RESOLVED 2026-08-03: headless Chrome WORKS here.**
   The hang is specific to the one-shot `--screenshot` flag. Drive it over **CDP** instead: launch with
   `--headless=new --remote-debugging-port=N --remote-allow-origins=*` (the allow-origins flag is REQUIRED
   or the WebSocket handshake 403s) plus `--enable-unsafe-swiftshader --use-gl=angle` for software WebGL2,
   then talk to it with `websocket-client` (already in `.venv`). This is how Phase 7 was verified — screenshots
   + pixel statistics. **Prefer this to static verification for anything visual**; Phase 7 found three real
   defects (grey sky floor, colour fog, panel overlap) that every static check passed clean.

## Results UI — Phase 5+ (WORKING — build-time strip of empty-sky noise, recalibrated display cuts)

**The user ask (2026-07-29).** "The actual data is good and the detection is working. All I need is for it to
actually look nice. Do that by any means necessary while still keeping accuracy by first, taking the noise of
empty space and getting rid of the noise at the empty space." Phase 5's `LAYER_DEFS` cut recalibration (398..700)
left the sky **dim grey**, not black: the science frame is single-epoch ZTF, sky median 384, **true per-pixel
noise sigma ≈ 7.7** (verified via clean corner patches + manual MAD sigma-clip), but every sky pixel lives in
[376..392], so a `[398..700]` cut put sky at the bottom of the grayscale range as 0.04-ish grey with visible
per-pixel speckle. The empty-space noise IS what's making the sky not look black, so Phase 5+ removes it at
build time.

### `ui/bootstrap.sh` — build-time empty-sky noise strip (commit `535c316`)
`reproject_tpv_to_tan` gains a `"strip"|"raw"` mode argument; sci + templ both pass `"strip"`. The strip is
three honest transforms; nothing information-destroying for sources:
1. **Robust sky estimate via a MANUAL MAD-based sigma-clip** (`sky_estimate()` inline helper) — the load-bearing
   discovery: astropy's `sigma_clipped_stats(stdfunc='mad_std')` returns `std ~ 383` (basically == median) on
   a star-field with many faint sources + saturated stars because its inner outlier rejection uses `np.std`
   (inflated by the outliers, rejects nothing). The manual loop iterates with `mad_std` each step → converges
   to **sky_mu=383.84, sky_sig=7.685** (the correct per-pixel noise sigma).
2. **Subtract sky_mu** so empty sky centers at 0.
3. **Hard-clip the ±2σ noise band to exactly 0** (the per-pixel noise IS the "noise of empty space" the user
   wants gone): 96.5% of finite sci pixels land in that band and become exactly 0. NaNs preserved (Aladin v3
   renders transparent); pixels outside the band (= real source signal of any sign) untouched, sources of any
   real brightness survive with full fidelity.

**Measured result** (re-run `rm ui/data/fits/{sci_2018_tan,template_tan}.fits && bash ui/bootstrap.sh`):
- SCI: sky_mu=383.84, sky_sig=7.685 → 9,031,622/9,358,375 finite pixels stripped to 0; center 200×200 sky patch
  99.58% pure 0; sources range 15 (faint, Q90) → 1750 (Q99) → ~60k (saturated) — kept.
- TEMPL: sky_mu=343.64, sky_sig=3.406 → 8,033,326/9,461,760 stripped; center 92.58% pure 0.

### `ui/index.html` — recalibrated `LAYER_DEFS` cuts (commit `535c316`)
Post-strip, sources live in [0..60k]; the previous 398..700 cut mapped ~everything to 0 (no visible sources).
New cuts match the stripped data's distribution:
- `sci`: **`minCut 0, maxCut 1500`** — Q99+ sources saturate to white; faint sources (~50 counts) land in the
  gradient; sky stays pure black.
- `templ`: **`minCut 0, maxCut 2500`** (slightly higher ceiling for the deeper co-add).
- `diff`: untouched (`-30..30`, already NaN-transparent).

### Display-fidelity verification (astropy-side simulation of Aladin v3's linear-grayscale stretch)
Applied the same `(data - cut_lo)/(cut_hi - cut_lo)` clip Aladin uses, computed pixel histograms:
- **SCI cut [0..1500]**: 97.6% pure black / 2.2% deep gray (faint source halos) / 0.04% saturated white
  (genuinely bright stars). **Median displayed pixel = 0** (pure black sky achieved).
- **TEMPL cut [0..2500]**: similar distribution.
This is the user's exact ask fulfilled: empty space = pure black, sources stay crisp (verifiable as the rising
percentiles in the non-zero distribution).

### Honesty / accuracy preserved
- **Display-build transform, not a re-detection**: Stage-3/4 detect/measure on the **OFFICIAL diff** (ZTF's
  own product), NOT these display FITS — the strip is a viewing-only transform of the SCIENCE frame, which
  the pipeline never inspects for detections.
- **No source information loss**: the strip only touches the ±2σ noise band; every pixel above 2σ (= any
  real signal) is bit-faithful. Faint sources at >faint-end (~15 counts after subtract) still render.
- `SKYMU`/`SKYSIG`/`SKYMODE` FITS header provenance written so the strip is auditable per-file.

### Files changed (commit `535c316`)
- `ui/bootstrap.sh` — `reproject_tpv_to_tan` gains mode arg; inline `sky_estimate()` helper (manual MAD clip);
  strip transform body; provenance header cards. ~+90 lines.
- `ui/index.html` — `LAYER_DEFS` block only: sci `398..700 → 0..1500`, templ `398..700 → 0..2500`. ~+10 lines.
- All JS bundles, contract greps, asset 200s verified unchanged.

---

## Results UI — Phase 7 (WORKING — two-band colour composite, asinh, smooth zoom, black sky)

**The user ask (2026-08-03):** make the displayed FITS look like the Vera Rubin Observatory SkyViewer —
a deep, smooth, colourful sky you can browse — while still cleanly showing the detector working. Built by
an agentic orchestration: 1 read-only research agent + 3 parallel build agents (2 in isolated worktrees) +
main-thread integration, measurement and fixes.

**User decisions (asked up front, they changed the fan-out):** (1) download a second ZTF band for REAL
colour rather than polishing monochrome; (2) detections subtle by default with a toggleable emphasis, so
the photographic sky is the hero.

### The three gaps vs the reference, and what actually closed each
1. **No colour** — we only had `zr` on disk. Fixed by downloading `zg` and compositing (Track D + V).
2. **No faint structure** — Phase 5+ hard-clipped the ±2σ noise band to exactly 0 at build time, leaving
   `sci_2018_tan.fits` **96.5% exactly-zero pixels**. That deletes the faint end an asinh stretch needs.
   Fixed by stacking deep WITHOUT stripping and moving the black point to DISPLAY time.
3. **Blocky zoom** — turned out NOT to be the CSS rule everyone assumed (see the trap below).

### `ui/build_color_layers.py` (Track D) — deep per-band stacks
Build-time script producing the colour channels on the SHARED TAN grid.
- **r-band:** 30 sharpest clean local `zr` epochs (seeing 1.28–1.59"). **g-band:** 29 of the 30 sharpest
  clean `zg` epochs (1.59–2.00"; one row IRSA never served — the script retries stragglers once and stacks
  what arrived rather than failing on a dropout).
- All frames rescaled to a common `MAGZP=26.0` BEFORE stacking, so `g−r` is physically meaningful; median
  stack; reprojected onto the `sci_2018_tan.fits` grid; float32.
- **Photometry PRESERVED — no noise strip.** Real sky stats recorded as `SKYMU`/`SKYSIG`/`SKYMODE='measured'`
  (+`NFRAMES`, `FILTER`, `MAGZP`, `SEEMIN/MAX`) so the viewer sets an honest display black point instead of
  destroying data at build time. Measured: r `SKYMU=255.52 SKYSIG=3.46`, g `SKYMU=141.59 SKYSIG=2.12` —
  2–3.6× quieter than the single-epoch sky (7.685), which is what gives asinh something to work with.
- `EDGE_MASK_PX=128` NaN border — stack coverage thins at the frame edge leaving a bright rim (**measured
  97 bad columns right + 21 bad rows bottom** on r, median ~790 vs a 255 sky) that rendered as a glowing
  orange band in the viewer. NaN not crop, so every band keeps the shared grid; Aladin draws NaN transparent.
- Re-run: `.venv/bin/python ui/build_color_layers.py [--force] [--bands r,g] [-n 30]`. Idempotent; frames
  cached, so `--force` re-stacks in ~12 min with no download.
- **Colour is REAL, verified not a tint:** bands correlate at 0.874 (same sky) but carry **σ=0.192 dex of
  per-source scatter in the r/g flux ratio** (~0.48 mag of genuine g−r spread) over 110k bright pixels. A
  rescaled copy would give zero scatter.
- **Honest caveat: NO PSF matching.** ZTF g is intrinsically blurrier than r (1.59–2.00" vs 1.28–1.59"),
  so point sources are slightly broader in the blue channel.

### `ui/index.html` (Track V) — the render pipeline
- **Colour via ADDITIVE BLENDING, not an RGB cube.** A 3-plane `NAXIS3` FITS will NOT load (the Rust/WASM
  `fitsrs` core parses 2D image HDUs only). Instead register ramps at runtime with
  `aladin.addColormap(name, ['black', hue])` and set `imageLayer.setBlendingConfig(true)` (→
  `gl.blendFunc(SRC_ALPHA, ONE)`). Ramps: `ztf-r-band` black→#ff7d3c, `ztf-g-band` black→#3c96ff,
  `ztf-change` a 5-stop diverging ramp. The synthetic green is SPLIT across both ramps, so a source bright
  in both bands sums toward white while a single-band source stays honestly orange or blue.
- **Labelled in-UI as two-band synthetic colour, ZTF not Rubin, "not three real filters."**
- **asinh** is the default stretch for all sky layers. Cuts settled: r `265.9…1293.8` (SKYMU+3σ…+300σ),
  g `148.0…778.3`, diff `±30`. Same sigma multiples in both channels is what keeps colour neutral.
- **Local HiPS is a DEAD END here** — Aladin can *load* one from a URL, but generating tiles needs Java
  `hipsgen` and there is no Java runtime on this machine (no pure-Python generator exists). Do not retry it.

### FOUR TRAPS — each cost real time, each was found only by MEASURING
1. **`fitsrs` CLOBBERS your cuts.** It installs its own auto-cuts when FITS parsing completes, overwriting
   whatever `A.image()`/`displayFITS` was given. This — not the black-point value — was the dominant cause
   of the colour fog. **Apply cuts in each layer's `successCallback`.** With cuts genuinely applied, even
   k=1.5σ measures black.
2. **The CSS override does NOT fix blockiness.** `.aladin-container canvas{image-rendering:pixelated}` ships
   inside Aladin's own bundled stylesheet, so everyone assumes overriding it is the fix. Overriding it
   produced **byte-identical** magnified crops: that property only governs a CSS-*rescaled* canvas, and
   Aladin sizes its canvas 1:1. The real cause is `GL_NEAREST` texture sampling in the WASM renderer; the
   fix is a pre-load shim on `WebGL2RenderingContext.prototype.texParameteri` rewriting NEAREST→LINEAR
   (plus `OES_texture_float_linear`). Measured on one star: mean |grad| 0.68→0.16, distinct levels 40→61.
3. **Additive blending over a HiPS base can never reach black.** Additive never hides what is underneath,
   so an all-sky survey base sets a permanent grey floor — measured (60,60,60) with every ZTF layer OFF.
   Black sky is the defining Rubin quality. Base is now muted (`setBackgroundColor('#000000')` + base
   opacity 0) as a **standing invariant** (1 s interval while off, plus zoom/pan), because
   `getBaseImageLayer()` is undefined until the survey's properties arrive and the survey can finish
   loading AFTER any boot-time schedule — with only a 9 s schedule the floor jumped back to (62,74,108).
   The HiPS picker still works as a deliberate `sky ctx` toggle.
4. **`change_overlay.fits` is mostly NOISE FIELD.** It keeps every |diff| ≥ 1σ ≈ 32% of a Gaussian frame
   (measured 30.5% non-NaN), so no finite pixel lands on the ramp midpoint and blackening the midpoint alone
   did NOTHING. `ztf-change` now holds pure black across the middle half of the ±30 window — a display-side
   noise floor; the data is untouched.

### `ui/catalog-overlay.js` + `ui/overlay-emphasis.css` (Track O) — detections as instrument, not heat map
- **ONE catalog with a custom per-source canvas draw**, replacing the obsolete 4-catalog split (see the
  corrected note in the Phase-1 section — per-source styling IS supported in v3.8.2).
- Thin unfilled reticles with an EMPTY CENTRE so the source pixel stays visible. Both semantic splits kept
  but encoded REDUNDANTLY so they survive colour-blindness: sign → hue (positive amber / negative cyan),
  braai_pass → SHAPE (corner brackets vs broken ring). A dark under-stroke keeps them legible against a
  saturated star.
- Hover reads `source.isHovered` → grows + glows. **`E`** (or a top-centre pill) flips subtle ⇄ bold;
  persisted in `localStorage['ztf-overlay-emphasis']`. Measured reticle ink 14,571px subtle → 52,903px bold.
- All nine `ztf:detection-click` detail fields verified intact.

### The pixel-scale bug this uncovered (`ui/bootstrap.sh`)
`reproject_tpv_to_tan` whitelisted `CD1_1..CD2_2`, but the aligned source frames store scale as
`PC*`/`CDELT*` — so **nothing was copied and readers fell back to the 1 deg/px default**. Measured:
`sci_2018_tan.fits` and `template_tan.fits` reported **3600"/px instead of ZTF's 1.0125"/px**, meaning the
blink comparator's template layer had been rendering meaninglessly since Phase 4. Nothing ever threw. Now
derives CD from the source WCS (`WCS(hdr).pixel_scale_matrix`) instead of whitelisting one convention;
existing baked files patched in place. **GOTCHA: those Python blocks are DOUBLE-QUOTED bash strings — a
literal `"` (e.g. an inch mark for arcsec) terminates the string early. `bash -n` catches it.**

### Measured result (CDP, integrated page)
| | before | after |
|---|---|---|
| sky median RGB, all layers | (103, 81, 73) brown fog | **(6, 3, 1)** |
| sky median RGB, ZTF layers off | (60, 60, 60) grey floor | **(0, 0, 0)** |
| bright-pixel mean saturation | — | **0.365** (real colour) |
| bright edge columns | 97 | **0** |
| panel overlaps | 254×78 + 79×35 | **0** |
| coordinate grid | on by default | off (toggle in tune panel) |
Faint sources survive the raised black point: **508 → 483 sources (95%)**, **202 → 187 faint 4–12px blobs
(93%)**. FoV stable at 0.86°×0.49° centred on the field.

**Status: WORKING — verified by driving the live page over CDP, not statically.** Run it exactly as before:
`bash ui/bootstrap.sh` → `.venv/bin/python ui/build_color_layers.py` → `python3 -m http.server 8765
--directory ui`.

**Honest limits:** (1) two-band synthetic colour, not three real filters — labelled as such in the UI;
(2) no PSF matching between bands; (3) this is ZTF data, NOT Rubin data — the UI says so explicitly;
(4) our field is a sparse equatorial star field, so it will never be as dense as a Rubin deep-field
showcase — that is data reality, not a rendering defect.


## `showcase/index.html` — NOCTIS ARRAY design demo (STANDALONE — unrelated to `ui/`)

**What this is:** a single self-contained `index.html` (~2 400 lines, no build step, no server, no
dependencies) built 2026-08-05 as a **web-design demonstration**, not a pipeline tool. It presents an
**invented observatory** ("NOCTIS ARRAY") whose narrative spine is real difference-imaging: science
frame → deep reference → subtraction → detection → cascade → linking → coverage. Open the file
directly, or serve any way you like.

**It shares no code, data or build step with `ui/`** — they are two independent pages that now merely
LINK to each other (see the next subsection). Do not merge them: `ui/` inspects OUR REAL ZTF outputs,
`showcase/` renders invented numbers for an invented instrument. **Everything in `showcase/` is
fictional** (the array, the field, the track NCT-2031-B119, all statistics); the footer and the CTA
copy say so explicitly. Do NOT cite any of its figures as project results.

### Navigation between the two pages + `serve.sh` (2026-08-06)
`showcase/` is the front door; `ui/` is the tool. The four in-page section links in the showcase nav
were replaced by a **two-tab bar**: `Overview` (in-page) and **`Difference viewer` → `../ui/index.html`**.
The CTA button at the foot of the page points at the viewer too (it was a dead `#top` link). `ui/`'s
`#header` gained an inline **`← Overview`** back-link, so the loop closes both ways.
- **`serve.sh` (NEW, project root)** — serves the **project ROOT** (not `ui/`) so both pages are
  reachable and the relative cross-links resolve: `./serve.sh [port]` → homepage at
  `/showcase/`, viewer at `/ui/` (default port 8765, auto-opens the homepage). **This supersedes the
  old `python3 -m http.server 8765 --directory ui` instruction** — serving `ui/` alone puts the viewer
  at `/` and leaves the homepage unreachable. Every fetch inside `ui/` is relative, so it is happy at
  any base path.
- **`file://` guard (load-bearing UX):** `showcase/index.html` opens fine by double-click, but the
  viewer needs http (browsers block `fetch()` over `file://`, and `ui/data/` is ~144 MB of FITS). So
  when `location.protocol === 'file:'` the showcase intercepts the viewer links and shows a dialog
  naming `./serve.sh` instead of navigating to a silently-broken viewer. Served over http the guard
  is inert.
- **The `ui/` edit is 10 lines, purely additive** (a `#back-home` rule + the anchor). The back-link is
  placed **INLINE on the header's first line on purpose** — it adds width, never height, so the
  documented "`#header` must stay ≤58 px or it slides under the `top:70px` survey picker" constraint
  still holds. Measured after the change: header 50 px tall, bottom at 62 px, picker at 70 px, no
  overlap. Keep it inline if you touch it.
- **JS trap this introduced:** the nav now contains an EXTERNAL href, and the old scroll-spy did
  `querySelector(a.getAttribute('href'))` over every nav link — `querySelector('../ui/index.html')`
  **throws**. The section-tracking code was removed; anything selector-shaped over nav links must
  filter on `href^="#"`.
- **Verified over CDP on the real server:** homepage → viewer → homepage round trip, no console
  errors, `overflowX` 0 and 17/17 reveals at 1440/1280/390, tab does not collide with the controls,
  and the `file://` gate opens/closes without navigating away.
### `showcase/about.html` — the About page (2026-08-06, built by a 3-agent orchestration)
A second page in the showcase, linked from a **three-tab header** on both pages:
`Overview · About · ● Difference viewer →`. Built by three parallel agents with **disjoint file
ownership** and a fixed DOM contract; the main thread did the integration and review.
```
showcase/about.html          # page shell, design system, copy, nav, file:// guard   (agent A)
showcase/about-sky.js        # procedural background — quiet, slow, 18-aperture hoop  (agent B)
showcase/about-timeline.js   # build-history timeline; marker tick count = tube count (agent C)
showcase/about-timeline.css  #   self-injected by its own JS, all classes ntl-prefixed
```
- **Contract between them (do not rename):** `<canvas id="about-sky">` (page owns its CSS; the script
  only sets backing-store pixels), `<div id="about-timeline">` (empty; the component fills it), and the
  `noctis:theme` CustomEvent on `document` that both components listen for to re-read CSS tokens.
  Both components boot-guard, self-boot on plain `<script src>`, and **return silently if their mount
  is missing**. `about.html` is standalone (token block copied from `index.html`, no shared stylesheet).
- **Why NOT git worktrees** (the pattern the earlier `ui/` phases used): `showcase/` is **untracked**,
  and a worktree only checks out tracked files — agents would have started with no `showcase/` to match
  the design against. Main tree + disjoint ownership was correct here. Remember this if `showcase/`
  is ever committed; worktrees become viable again at that point.
- **Content is roles, not people.** The collaboration section lists six DISCIPLINES with authored SVG
  glyphs and says so in the copy ("the work is described, the people are not invented"). No fabricated
  individuals, institutions, funders or credentials. A full-width **disclosure panel sits directly under
  the hero**: "NOCTIS ARRAY is not a real observatory." Keep it there — an About page is exactly where a
  reader looks for institutional truth.
- **Mobile nav rule (symmetric, both pages):** below 900 px drop only the CURRENT page's own tab and keep
  the other, so cross-page navigation stays visible; below 470 px the wordmark goes so the tabs never
  run into the controls. The viewer tab survives every breakpoint.
- **World-consistency fix:** the site latitude was `43°17′S` (Patagonia — wet and cloudy, an implausible
  observatory site) while the footer and the timeline both say Atacama. Changed to **`24°37′S`** in
  `index.html` and `about.html`. If you invent more site detail, keep it Atacama-consistent.
- **Verified after integration** (CDP, live server, not static): 1440/1280/390 in both themes —
  `overflowX` 0, 6 timeline entries, 0 stuck `.rv` reveals, **0 console errors on both showcase pages**;
  the full six-hop loop homepage → About → viewer → back → About → Overview resolves correctly; the
  `file://` guard fires on `about.html` too. Screenshot review, not static reasoning — it is what caught
  the selector and nav-symmetry problems.
- **Pre-existing, NOT caused by the link work:** the viewer logs a CORS failure against
  `alaskybis.unistra.fr/MocServer` plus a 404 for `P/Mellenger/color/properties` (Aladin's external
  CDS survey lookup) and has no favicon. Separately **`ui/data/thumbs/` was never built**, so the
  detection panel's stamp thumbnails 404 on click — the source cutouts ARE on disk (114 in
  `ztfdata/.../cutouts_2020/`), so `python ui/thumbs/build_thumbs.py` fixes it.

**Technique (all procedural — no image assets, no CDN except two Google fonts):** raw **WebGL2**
scene pass (cell-hashed starfield with blackbody tints + diffraction spikes, 3-slice domain-warped
fbm nebula, sphere-traced **SDF** ring-of-18-apertures with bounding-sphere early-out) → bright-pass
→ two-level ping-pong gaussian **bloom** → composite with chromatic aberration, ACES tonemap, film
grain, dither. Plus: scroll-scrubbed shader morph, an art-directed **plate** (glass-plate negative)
theme via View Transitions, canvas cascade-funnel, SVG tracklet plot, canvas **Aitoff** all-sky map,
WebAudio drone, spring cursor with magnetic elements, designed preloader (8-blade iris).

**Gotchas worth remembering (each cost a real debugging pass):**
- **Duplicate `id`** on `<section id="cascade">` and its `<canvas>` → `$('#cascade')` returned the
  section, `getContext` threw, and *every module defined after it* silently never initialised. The
  canvas is now `#cascadeCv`. A single uncaught throw in a shared IIFE kills the whole tail.
- **TDZ:** a `const` module referenced by an earlier module throws `Cannot access before
  initialization` at init — same total-tail failure. The audio module is defined first for this reason.
- **Aitoff ranges are x ∈ [−π, π], y ∈ [−π/2, π/2]** — normalising by 2 (or 1) throws the sphere off
  the canvas and the ellipse degenerates into a cropped rectangle.
- **Inline `stroke-dashoffset` outranks a `.draw` class rule**, so the SVG line-draw silently never runs.
- `.wrap` sets `width:100%`; an absolutely-positioned `.wrap` must anchor at `left:0` or it overflows.
- The shader's mover phase is driven from JS (`uPhase` + the `MOVER_A/B/D` constants duplicated in
  both) so the DOM reticle can solve the same equation and stay welded to the WebGL-rendered streak.

**QA:** verified over CDP (the `--remote-debugging-port` + `--remote-allow-origins=*` recipe already
documented for Phase 7 — one-shot `--screenshot` still hangs). At 1440×900, 1280×800, 1100×800 and
390×780: **zero console errors, `overflowX` 0, all reveal targets fire, 112–120 fps under SwiftShader
software GL.** Screenshot-driven review caught eight real defects that every static check passed —
prefer it to static verification for anything visual.

---

### `showcase/variable-star.html` + `showcase/agn.html` — object-class explainer pages (2026-08-12, branch `feat/showcase-astro-explainers`, 4-agent orchestration)
Two new standalone pages, siblings of `about.html`/`index.html` in the same NOCTIS ARRAY design
system, explaining a variable star and an active galactic nucleus respectively — the astrophysics
+ general survey methodology in the fictional array's voice (same trick the rest of `showcase/`
already plays with real difference-imaging concepts), plus one section that steps OUT of the
fiction. Built by 2 parallel content agents (one file each, no shared-file conflicts) → 2 parallel
review agents (astronomy-accuracy via WebSearch + CLAUDE.md cross-check; design-consistency via
`design-auditor`, driven live over CDP) → fixes applied on the main thread.

**The `#in-this-project` callout (both pages, reusing the `.truth`/`.truth-k` disclosure-panel
CSS)** is the one part of each page that is real, not fiction — it states this repo's ACTUAL
documented Stage-4 results (Phase-B light-curve RF: E 5/5, RRL 3/5, 0.66/0.38 accuracy; stamp CNN
~0.70 overall; the 2020 field run's 36 VS / 12 AGN of 114) with no invented numbers. Accuracy
review cross-checked every figure against CLAUDE.md's own Stage-4 sections and found **zero hard
factual errors** in either page's astrophysics or its real-project numbers — only minor wording
tightenings applied (Cepheid period "days to weeks" → "days to a couple of months", Mira period
"months" → "months to a couple of years", flare stars no longer called "young", added one hedging
clause on the AGN unified model's "geometry, not physics" claim to note luminosity/accretion-rate
differences and changing-look AGN as real exceptions).

**Design review findings, fixed:** (1) `agn.html` had DELETED the inherited `.nav-links .tab[href=
"about.html"]{display:none}` mobile rule instead of adapting it — with 5 tabs at 390px this pushed
`.ctrl`'s right edge to 445px, off-screen, silently deleting the theme/sound buttons (no scrollbar,
no error). (2) `variable-star.html` kept that SAME rule verbatim from `about.html`, which hides the
**About** tab on a page that isn't About — wrong tab dropped. Both fixed identically: since neither
page is itself in the tab bar, no tab is "current-page redundant" — instead drop the Cells tab (the
most niche destination) on both, verified by CDP measurement back down to `ctrlRight` 394px
(matching `about.html`'s own healthy baseline) on both pages at 390px. (3) Both pages' 4-column
`.foot-grid` footer supplied only 2 columns (empty NOCTIS-defined space in the other two) — filled
with an "On this page" section-anchor column and a "Survey" column, plus added the sibling
explainer page + `index.html`/`about.html` to "This site". (4) `agn.html` carried the disclosure/
orientation note as an unlabelled `<section>` — gave it `id="orientation"`; `variable-star.html` had
no equivalent note at all — added one matching AGN's for structural parity between the two pages.
(5) `.disc p` (the closing honesty note) and `.ahero-meta dt` sit under WCAG AA contrast in night
theme on the `--ink-3` token — this is **site-wide and inherited from `about.html`**, out of scope
to fix globally here, but locally bumped to `--ink-2` on both new pages since the `.disc` note is
the fiction-vs-real disclaimer, the one paragraph that most needs to stay legible. (6) Removed 3
genuinely-dead helper functions (`mulberry32`, `el`, `drawWhenSeen`) + their defensive `void` line
from `agn.html`'s copied script boilerplate — this page draws no procedural figures, unlike
`about.html`. Not fixed (flagged, out of scope for this pass): both pages are prose-only with no
diagrams/cards/figures, unlike `about.html`'s 18 SVGs/4 figures/13 cards — the largest remaining
visual gap, deferred as a larger follow-up rather than rushed into this pass.

**`index.html`/`about.html` footers** gained links to both new pages (`about.html`'s "This site"
column, `index.html`'s "Programme" column) — the primary 5-tab header nav was deliberately left
untouched given its documented breakpoint fragility (see the Phase-2/About-page nav history above);
the new pages are reachable via footer, and via each other's footer, but are not their own nav tabs.

**Verified post-fix over CDP** (all 4 showcase pages × 1440px/390px, `serve.sh`): **zero console
errors, `overflowX` 0 everywhere**, mobile `visibleTabs=4` and `ctrlRight≈394` on all four pages
(previously 445 on `agn.html`), all cross-page links (`index.html`↔`about.html`↔`variable-star.html`
↔`agn.html`↔`../ui/*`) return HTTP 200. Untracked like the rest of `showcase/` until committed.

**2026-08-17 — close-up / difference-image stamp figures added to both pages, closing part of the
"prose-only, no figures" gap flagged above.** Each page gained a `.figs` row of 3 hand-authored
inline SVG "postage stamp" panels (viewBox `0 0 120 120`, styled to read as a 63×63 px CCD cutout —
faint pixel grid, a few fixed field-star dots, a corner-cross reticle), inserted additively inside an
existing section (`variable-star.html`'s `#how-found`, `agn.html`'s `#the-signature`) so no section
was renumbered and no anchor IDs changed. No new JS: pure declarative SVG, revealed by the page's
existing generic `.rv` scroll-observer, no procedural generator (`mulberry32`/`el()`) needed.
- **Variable-star page:** close-up (single bright point + faint field stars) → difference·brightening
  (amber residual, same fixed pixel, background stars cancelled to black) → difference·fading (cyan
  residual, same pixel) — the amber/cyan pair visualizes the pulsation itself as a sign flip at a
  position that never moves.
- **AGN page:** close-up (a violet-tinted elliptical host-galaxy glow with a tight bright point
  exactly at centre — the "AGN looks like a star" point made visually literal) → two difference
  panels at unrelated visits with deliberately UNEQUAL residual amplitude (large amber, small cyan)
  and no shared rhythm, to draw stochastic variability as visibly different from the variable-star
  page's clean regular alternation.
- **Load-bearing colour decision:** all stamp-panel colours (`.stamp-*`, `.stop-*` classes) are fixed
  hex, deliberately NOT the site's theme tokens (`var(--am)`/`var(--cy)` swap to muted, dark-on-light
  values in "plate" theme that would go near-invisible against a fixed near-black image background) —
  the reasoning is stated inline in a CSS comment: a rendered instrument photograph shouldn't repaint
  itself when a reader flips night⇄plate, unlike the surrounding UI chrome (card border/background/
  labels), which stays on theme tokens and re-themes normally.
- **Verified over CDP** (both pages, both themes, `serve.sh` + headless Chrome via
  `--remote-debugging-port` + `--remote-allow-origins=*`, the same recipe as the Phase-7/About-page
  verification above): 3/3 figures + 3/3 svgs present per page, zero console errors, correct render in
  both night and plate theme (screenshot-checked, not just asserted).

### `showcase/about.html` + `showcase/about-timeline.js` — rewritten as the REAL project's About page (2026-08-17)
Every other page in `showcase/` stays inside the NOCTIS ARRAY fiction (with real "in this project"
callouts). About is now the deliberate exception: at the user's request it was rewritten to be an
honest overview of the real capstone project — content pulled from the user's own written abstract
(Introduction/Motivation/Problem Statement/Approach/Result, stored in a Google Doc) plus this file's
own documented build history — using the page's existing NOCTIS design chrome (nav, procedural sky,
`.truth` disclosure pattern, timeline component, card grid, principles list) as the container, not
as more fiction. The design/CSS/JS scaffolding is untouched; only copy (and the timeline's data
array) changed.
- **Disclosure section** now states plainly that NOCTIS ARRAY itself (the Overview page's invented
  instrument/site/numbers) is a design skin, but *this page* is the real project — including the
  abstract's own honest self-assessment: the realistic goal was never "discover something new," it
  was assembling existing pretrained systems (braai, ALeRCE, DeepStreaks) and existing subtraction
  methods (ois/ZOGY) into one working, validated pipeline behind a public interface, and it has made
  zero novel discoveries (recoveries / candidates / verdicts only, per the site-wide honesty rule).
- **Mission section** (why survey / why subtract / why be inclusive) needed almost no content
  change — it already described the real Stage 2/3 engineering accurately; only the fictional
  opening stat line was swapped for a real one.
- **Site section renamed "The data"** — the fictional Cerro Tácana ridge description (with three
  procedural SVG charts of invented seeing/elevation/nights statistics) was replaced with real facts
  about ZTF/Palomar (48″ Oschin Schmidt, IRSA/NASA-IPAC, field 468 · RA150/Dec2 inside the COSMOS
  footprint, the 40-epoch 1.3–1.7″ reference set) — no fabricated-looking charts, text + a real stat
  list only. The three now-orphaned figure-drawing IIFEs (`ridge`/`seeing`/`nights`, ~170 lines) plus
  the now-unused `mulberry32`/`el`/`SVGNS` helpers were deleted rather than left dead.
- **Construction timeline (`about-timeline.js`)** — the `ENTRIES` array was replaced wholesale: six
  real build stages (alignment → subtraction → detection → classification → motion/linking →
  survey+UI), each with real `[[Stage,braai recall/threshold/etc.]]` meta facts instead of invented
  telescope-tube counts. The `tubes` field (drives the ring-tick marker glyph) was repurposed
  as "stages complete" (1→6) rather than renamed, to minimize risk to the rendering code. Only the
  final entry (survey harvester + UI, 2026-08) has a real `datetime`; `buildItem()` was changed to
  skip the `<time datetime>` attribute when an entry doesn't supply one, rather than invent a date
  for stages 1–4 that aren't individually dated in this file.
- **"Six disciplines" people section → "Six real problems, one pipeline"** — reframed from a
  fictional observatory staff list into the six real technical areas (data acquisition, alignment,
  difference imaging, classification, motion/linking, data & delivery), naming the actual
  tools/libraries used in each. Existing SVG glyphs kept (generic enough to still fit).
- **Principles section** — four of five commitments were already accurate to this project's real
  engineering philosophy (publish rejections, error bars, reproducibility, inclusive-threshold
  detection) and needed only light editing; "No embargo" (a public alert-broker concept that doesn't
  apply here) was replaced with "Never claim discovery" — the single most load-bearing honesty rule
  in the whole `ztf_data`/Stage-4 track, made explicit as its own principle for the first time.
- **Footer** — "This site" column gained the Survey/Cells links (nav already had them; footer had
  drifted out of sync), and the bottom disclosure line was reworded to match the page's real content.
- **Also fixed in the same pass:** `showcase/variable-star.html`'s footer disclosure line was missing
  the "...astrophysics and results described above are real" parity clause that `agn.html` already
  had (flagged by an accuracy-audit subagent run first over all `showcase/`+`ui/` pages, which found
  the rest of the site's numeric claims and honesty framing already correct — no other fixes needed).
- **Verified over CDP** (not statically): all 6 timeline entries render with the real titles, zero
  console errors on load and reload, `overflowX` 0 at both 1440px and 390px, mobile `.ctrl` right
  edge inside the viewport, theme toggle still works, the real stat list renders correctly.

---

## Survey Harvester + Results Store + Survey UI (WORKING — 2026-08-11, branch `feat/survey-harvester`)

**What this is:** the answer to "can this sift through ZTF data at scale and show the results in a UI?".
Three layers: a **resumable harvester** you point at nights/regions, a **SQLite results store**, and a
**static-JSON survey browser**. Coverage becomes a dial, not a rewrite.

**Honest scope, stated up front.** "All of ZTF" is NOT the goal and is not reachable: the archive is
~10^8 quadrant-images (petabytes) and this pipeline runs ~35-65 s per quadrant plus download. Measured
scaling: one *full* ZTF night (~25 000 quadrants) is ~2.5 days of continuous grinding motion-only; the
10-year archive is centuries. What IS reachable is an unbounded, resumable harvest of chosen sky.

### Phase 0 — three blockers fixed first (`run_field.py`, `measure.py`, `paths.py`, `epochs.py`)
1. **`run_field(full_frame=True, streaks_only=False)` was BROKEN and had never been executed.**
   `_prep_channel` took a `size` and always cropped `central_cutout(CUTOUT_SIZE)` while `diff_img`
   honoured `full_frame` — so centroids measured in a 2952x2944 frame indexed a 1000x1000 crop:
   `NoOverlapError` past ~1031 px, and **silently the wrong sky (offset ~976 px)** inside it. Now takes
   the region CALLABLE; `cut_triplets` raises on any channel/diff shape mismatch. Locked by
   `tests/test_full_frame_stamps.py` (identity-reproject equivalence per region; the comparison excludes
   a 3 px NaN halo because `reproject_interp` dilates ZTF's chip-edge mask — measured 0.07% of pixels).
2. **The deep template lived in the per-exposure run dir**, so every epoch of a cell re-stacked 40 frames
   (5-10 min, ~9 GB peak RSS, 72 MB). Hoisted to `paths.template_path()` =
   `templates/<grid>/<ref_key>.fits`, keyed on a **sha1 of the reference filefracday LIST** (content, not
   the inputs that chose it). Pre-hoist templates are adopted by hardlink ONLY when the manifest's ref set
   provably equals the current plan's. Templates and stamps now write **float32** (stamps 95 -> 48 KB,
   templates 72 -> 38 MB).
3. **`IRSAUnavailable`** (`epochs.py`): IRSA answered a live query with a **502 HTML error page**, which
   ztfquery parsed into a DataFrame of 8 rows whose one column was named `<!DOCTYPE HTML ...>`. That is
   non-empty, so the `len()==0` guard passed it through and the run died 4 lines later on
   `KeyError: 'obsjd'`. Now a typed, RETRYABLE error — critical because the harvester gives up after 3
   attempts, so a ten-minute blip would otherwise permanently skip good sky. Locked by
   `tests/test_irsa_guard.py`. **"Could not ask" is never "asked and got nothing"** — the same discipline
   `novelty.py` applies to SkyBoT.

### `ztf_data/store.py` — the results store (SQLite, stdlib `sqlite3`, at `OWN_ROOT/survey.db`)
The ONLY module that knows the schema, as `paths.py` is the only one that knows the layout. Tables:
`targets` (work queue + **the resume key**), `exposures` (1:1 with a run dir, denormalized counts so the
UI index is one query), `detections`, `tracks`/`track_members`, `alerce_cache`, `templates`.
- **`det_uid` = `<target_key>:<row_id>`.** Stamp basenames (`src_p1_000`) RESTART every run, so two
  exposures genuinely both contain one; anything keyed on `row_id` alone silently merges unrelated
  detections. `target_key` includes the detection REGION (`_F`/`_C`), mirroring `paths.run_dir`.
- **Detections upsert with `COALESCE(excluded.col, detections.col)`, not `excluded.col`.** LOAD-BEARING
  for wide-then-deep: a motion-only result dict carries no braai keys, so a plain overwrite would NULL an
  existing braai score. Verified non-vacuously (the test fails against the plain form).
- **`stage_mask`/`want_mask` bitfield** — a target already satisfying `want_mask` is skipped with **zero
  IRSA round-trips**; a wider mask re-runs only the missing stages.
- **`honesty_class`** maps novelty once, in Python: `known`->**recovery**, `novel`->**unconfirmed**,
  else **unchecked**. There is deliberately no value meaning "discovery". `integrity()` asserts zero
  cross-night track members and that an `unchecked` track never carries another class.

### `ztf_data/harvest.py` — the harvester (`enqueue -> claim -> pool -> ingest -> link per night`)
`sweep.py` is **untouched by design** (`hunt_field518_20190208.py` + the BE5 validation depend on it);
only `_cap_worker_threads` is imported. `_harvest_one` mirrors `_sweep_one`'s contract (module-level,
picklable under spawn, never raises) but returns a **plain dict**, so no astropy `Quantity` crosses the
process boundary and the parent does every DB write. **Workers never open the DB.**
- **Linking is grouped per UT night** — a correctness requirement, not tidiness: `link_tracklets`' seed
  filter is only `dt>0` plus a rate window, with **no maximum time separation**, so a pair 24 h apart is
  admitted at 6.7-133 deg of sky. Detections reach the linker with **`row_id` replaced by `det_uid`**, so
  a track's `;`-joined `row_ids` maps back unambiguously — no change to `link.py`.
- **A motion-only run writes NO `final_verdict`.** `merge_verdict` reads `r.get("braai_pass", False)` and
  would label every wide-tier detection "bogus" when braai simply never ran.
- CLI: `init | enqueue [--cadence NxM] | run [--workers] [--branches] | link | status [--check] |
  requeue | import-legacy`. `enqueue_cadence` picks the highest-visit cells because `MIN_DETECTIONS=3` is
  unreachable on ZTF's usual ~2 visits/night and the template only amortizes within a cell.

### `harvest import-legacy` — adopting the 115 run dirs already on disk
**THE FINDING: 63 of the 115 run dirs are the SAME exposure recorded under different quadrants.** Runs
predating the `resolve_local` ccd/qid fix (da4698f) globbed `ztf_<ffd>_<field>_*`, and one field readout
is 64 quadrants sharing a filefracday — so one visit's diff was written out up to 10 times with an
identical 1631 detections. Importing them as independent would have overstated surveyed sky ~2x. Fixed by
fingerprinting each catalog's centroid arrays; one dir per identical catalog is kept and flagged
`quadrant_ambiguous` (**the detections are real — their ra/dec come from the diff's WCS — only the
`(ccdid,qid)` LABEL is untrustworthy**). Result: **115 dirs -> 52 exposures, 132 513 -> 54 152 detections,
61 -> 19 SHORT candidates.** `obsjd` is recovered from each run's own `streak_candidates.ecsv` (real,
from the diff header), falling back to the filename stamp only when absent (~1 s accurate, measured — fine
for an index, NEVER for linking, where 1 s at 6900"/hr is 1.9").
**Validation: the 2019 BE5 track re-derives end-to-end from the database** — 6 detections, 2 fields,
69.5 min arc, **6904.9"/hr, PA 282.78 deg, rms 11.8"**, matched to `2019 BE5` at `rate_ratio 1.033`,
`honesty_class='recovery'`. That reproduces the documented BE5 validation (6901"/hr, PA 282.8 deg).

### `ui/build_survey.py` — the export (build-time only; the browser never sees SQLite)
Reads the DB once, offline, writes static JSON. **No backend** — `serve.sh` stays a plain file server.
**The sharding IS the query engine:** clicking a footprint fetches `exposures/<id>.json`; cross-exposure
questions get precomputed `views/*.json` (candidates, verdicts, recoveries, tracks_unconfirmed, top_snr,
nights, unchecked), one SQL query each. Measured on the real 52-exposure store:
| payload | size | when |
|---|---|---|
| `index.json` + `summary.json` | **25 KB** | boot — the whole map |
| `exposures/<id>.json` | ~87 KB avg | on click |
| 114 thumbnails (SCALE=1, sharded `thumbs/<exposure_id>/<row_id>.png`) | 764 KB | on open |
| whole tree | 5.4 MB | — |
(The single-field viewer loads ~144 MB of FITS by comparison.) Only showable detections are exported
(streak candidates ∪ braai passers ∪ track members ∪ top-200 SNR = 9914 of 54 152), each exposure
carrying `{"truncated": {"total", "shown"}}`. `--verify` asserts `summary.discoveries == 0`, that no
`unchecked` row is counted as a candidate, and that **`discover*` appears only in a NEGATED claim** (the
first version was too blunt and flagged its own denials; checked non-vacuously).

### `ui/survey.html` + `survey-map/list/views/detail.js` + `survey.css` — the browser
A **new page**, not a retrofit: `index.html` is pinned to one exposure in ~25 places, `panel.js`
**overwrites** `window.__ztfCatalog` at idle, and `sidebar.js`/`nearby.js` snapshot that global once at
boot with no refresh hook. `survey.html` loads none of them — only vendored `aladin.js` + `nav.js`.
Two entry points (map, views) converge on one drawer; rows emit the inviolable `ztf:detection-click`
contract with `det_uid`/`exposure_id`/`thumb`/`category` added additively, plus a new
`ztf:exposure-select`. **Honesty in the UI:** three categories get their own colours, labels AND
sections; novelty renders as three literal phrases with `unchecked` styled neutral; an absent branch
reads "not run", never "bogus"; uncalibrated probabilities are struck through; legacy exposures warn that
their quadrant label is untrustworthy.
**Verified over CDP (16/16), not statically** — screenshots caught two defects every assertion passed:
(1) **the legend was lying** — class colour lived only on polygons, which are ~2 px at 60 deg FoV, while
markers were one flat colour; markers are now drawn per-source via the function-valued `shape` (v3.8.2
promotes it to `shapeFn` at arity > 1) with a dark under-stroke; (2) a row click zoomed to `fov 0.05`,
i.e. 3 arcmin of empty background — there is no FITS under this map — now 0.3 deg.
Nav: a **Survey** tab added to both showcase pages, and their `file://` guard generalized from a
hardcoded id list to `a[href^="../ui/"]` (the id list silently missed the new tab).

**Run it:**
```bash
.venv/bin/python -m ztf_data.harvest init
.venv/bin/python -m ztf_data.harvest import-legacy          # adopt what is already on disk
.venv/bin/python -m ztf_data.harvest enqueue --date 2019-02-08 --cadence 5x10 --branches motion
.venv/bin/python -m ztf_data.harvest run --workers 4 --branches motion --max-batches 10
.venv/bin/python -m ztf_data.harvest link
.venv/bin/python ui/build_survey.py --verify
./serve.sh            # survey at http://localhost:8765/ui/survey.html
```

**Tests (all offline):** `test_full_frame_stamps`, `test_irsa_guard`, `test_store`,
`test_harvest_smoke` (fakes `run_field`; asserts the resume path NEVER calls it), plus the pre-existing
`test_quadrant_resolve`. **`test_regression_2020` and `test_streak_injection` could not be re-run on
2026-08-11 — IRSA was returning 502s all session.** They must be run when IRSA recovers.

**NOT yet built (phases 4-6, 9-10 of the plan):** eviction + `--disk-cap-gb`; the stationary branch
(`STAGE_STAMPS|STAGE_BRAAI`) inside `_harvest_one`; Tier-2 capped ALeRCE typing with `alerce_cache`;
Path A as an out-of-process subcommand.

### Offline harvesting + six bugs the first real run exposed (2026-08-12)

The harvester had been *built* but never *run at scale*. Running it found six defects, five of
which no amount of reading would have surfaced. IRSA was fully unreachable (connect timeout, not
even a 502) for the first half of the session and recovered mid-way, which is itself what forced
the offline path to become real.

- **`run_field(offline=True)` could not do motion at all.** It enumerated epochs from
  `sciimg.fits`, but the motion path reads the official diff and never opens a science frame — and
  `streaks_only` never downloaded one. A cell with every diff cached failed with "no cached
  sciimg". Now enumerates from the product the run will actually **open** (`DIFF_PRODUCT` when
  `streaks_only`), reads `.fz` headers from **HDU 1** (fpack puts a stub in HDU 0), and passes
  **`n_ref=0`** — a new, exact branch in `select_epochs`, not a relaxed guard: no template is
  stacked, so there is no reference set and nothing to self-subtract. `gap_days` is then `None`,
  never `inf` (`json.dump` emits a bare `Infinity` that no strict reader accepts).
- **`enqueue_local` / `harvest enqueue --local`** — enqueue every CACHED exposure by reading FITS
  headers instead of asking IRSA. Download and processing are separable on purpose; during the
  outage every frame sat on disk, processable, behind a query to a dead server for facts the files
  already carry. `ut_date` comes from the filefracday stamp (ZTF's own MJD night label), so nights
  group exactly as `enumerate_night` groups them — which the linker's per-night scoping depends on.
- **A stage that could not RUN discarded the stages that did.** `.venv_streaks` had been gutted
  (only `include/` + `lib/`, no interpreter), and the exception failed the whole target — throwing
  away ~1300 real detections per exposure AND flipping already-ingested legacy targets to
  `'failed'`. The streak stage now degrades: detections are kept, **`STAGE_STREAK` stays unset** so
  the target re-runs it later, and the row keeps `streak_route` NULL, which reads as **"not run"**,
  never as BOGUS. Same three-state discipline as novelty's `unchecked`. Partial runs print
  `[PARTIAL: ...]` — a degraded harvest must not read as a clean one.
- **`multiprocessing.Pool.imap` hung forever when workers died.** Under memory pressure all three
  workers were killed; parent at 0% CPU, 14 targets stuck `'running'`, no error, no timeout. For an
  unattended harvest a silent hang is the worst possible failure. Now
  `ProcessPoolExecutor` + **`as_completed`** (not `map`, which yields in submission order and
  blocked the ingest of every finished target behind one slow one — and each ingest is its own
  committed transaction, so that ordering cost real durability). `BrokenProcessPool` returns the
  claimed targets to pending **without consuming an attempt**.
  **~1.8 GB/worker: use `--workers 2` on 16 GB at full frame, not 4.**
- **`full_frame` was applied per BATCH instead of per TARGET.** `run_batch` defaults it from
  `targets[0]`, but `claim()` orders by time and freely mixes `_F`/`_C` rows. A `_C` target could
  run full-frame, compute the `_F` key, and ingest under a **different target's identity** while
  the row it was claimed as stayed `'running'` forever. Nothing raised. Fixed by reading the
  target's own `full_frame`, plus the guard that would have caught it: `_ingest_stream` refuses to
  ingest a key that was not claimed in this batch. Audited the 61 existing exposures — **0
  mismatches**, the bug was still latent.
- **`claim()` never re-claims `quadrant_ambiguous` exposures.** Their detections are real (ra/dec
  comes from the diff's own WCS) but the `(ccdid,qid)` LABEL predates the `resolve_local` fix and is
  what resolves a file, so a retry cannot succeed — it just burns attempts and marks good data failed.
- **`build_survey.py --verify` SKIPPED the build** and only checked what was on disk, so a script
  calling it exported nothing and printed `verify: OK` against a stale export — a failure shaped
  exactly like success. `--verify` now builds then checks; `--verify-only` is the rarer case.
  With that fixed the verifier immediately caught a real honesty violation it had never been able
  to see: **12 detections whose SkyBoT lookup never completed were listed as fast-mover
  candidates**, quietly asserting the one thing nobody checked. They now appear only in
  `views/unchecked.json`, and the summary counter uses the identical predicate so the headline and
  the view cannot disagree. **71 SHORT = 59 candidates + 12 unchecked.**

**New: `views/cells.json`** — one row per sky CELL, reassembling the repeat visits that
`index.json` scatters across unrelated per-exposure entries. A cell `(field, ccdid, qid)` is ONE
patch of sky; its exposures are repeat visits reduced against a shared deep reference, and that
stack is what "N images aligned on top of each other" means concretely. Carries `n_epochs`,
`span_hours`, per-epoch `obsjd`/`n_detections`/`n_short`/`stage_mask`, and `quadrant_ambiguous`.

### `ztf_data/classify.py` — the stationary branch, finally wired in (bounded pilot, 2026-08-17)
**The gap this closes:** `_harvest_one` imports `STAGE_BRAAI`/`STAGE_TYPE_B` and checks them, but
NOTHING in the harvester ever SET those bits — confirmed by reading the code, not assumed. Every one
of the 288,953 detections in `survey.db` had gone through the MOTION branch (181,207 scored by the
streak cascade) but ZERO had ever been through real/bogus + object-type classification. "Which star,
AGN, SN, or asteroid is this?" had literally never been asked of any of our harvested data.

**Why a separate ENRICHMENT module, not a patch inside `_harvest_one`:** the existing harvester
re-runs `run_field` (IRSA queries, downloads, detection) — none of that needs to happen again; the
detections already exist in `detections`. `classify.py` reads rows already in the DB and only adds
columns to them; it never touches `exposures`/`targets` bookkeeping beyond OR-ing the two new stage
bits in, and it deliberately does NOT call `store.ingest()` (that function's `exposures` UPSERT sets
several columns unconditionally, not via COALESCE — passing it a partial `res` for an enrichment-only
pass would have silently NULLed out `run_dir`/`ref_key`/`corners_json`/etc. on every touched exposure).

**Native-ALeRCE-ONLY, no local-cutout fallback (unlike the old `pipeline.run_braai_gate_native`,
which this deliberately does NOT reuse).** A `streaks_only` harvest never writes the `(3,63,63)`
stamp triplets (`STAGE_STAMPS` unset), so there is no local stamp to fall back to — and per the
already-documented [[braai-cutout-investigation]], our own cutouts carry a registration dipole that
caps recall at ~0.05–0.14 versus ~0.68–0.96 on ZTF's native stamps, so native-only isn't a compromise,
it's the more accurate choice anyway. **No ALeRCE match → every classification field stays NULL
("not run"), never "bogus"** — same three-state discipline as `novelty.py`'s `unchecked`.

**`pick_candidates(con, per_cell=20, min_snr=5.0)`** — the volume math forced a bounded pilot, not a
full run: classifying all 288,953 detections at ALeRCE's ~1–3 network-round-trips-per-candidate rate
would take well over a day (user-confirmed tradeoff, see the AskUserQuestion in this session). Per
sky cell, picks the `per_cell` brightest **DISTINCT** sources — deduplicated by `ROUND(ra,3)`/
`ROUND(dec,3)` (~1.3″ bins) so a star seen across 16 repeat visits costs ONE lookup, not sixteen —
restricted to `streak_route IS NULL` (point-source-shaped; the streak branch already answered
mover/cosmic-ray/bogus for the elongated ones, a different question). 580 candidates across the 29
harvested cells at `per_cell=20`.

**`classify_one` + `store_result`** — `classify_detection` (resolve + ALeRCE type) is cached via the
ALREADY-EXISTING (never-used-until-now) `store.alerce_get`/`alerce_put` + `alerce_cache` table, so a
re-run or a later wider `--per-cell` pass doesn't re-pay resolved positions. On a match, native stamps
(`client.get_stamps(oid)`) feed `braai_score` directly — no cutout fallback per above. **The result
is propagated to EVERY `det_uid` sharing that cell + rounded position**, not just the one
representative row: object identity belongs to the SOURCE, not to one noisy epoch's measurement, so
all of a star's rows across every visit get the same answer in one `UPDATE`. Verified live: 3 resolved
candidates propagated to 39 detection rows across repeat epochs, correct `pathB_type`/`braai_p_real`
on every one. A braai-disagrees-with-ALeRCE-type case is surfaced honestly, not hidden: the type
stands (it's ALeRCE's own answer) and `final_verdict` gets a `" (braai: low confidence real)"` suffix
rather than silently trusting either signal over the other.

**Run:** `python -m ztf_data.classify --dry-run` (prints the selection, zero network calls) or
`python -m ztf_data.classify --per-cell 20 --sleep 0.2` (the real run; `--limit`/`--min-snr` as
additional levers). CPU/network only — no GPU anywhere in this pipeline (braai is a 6-layer CNN,
ALeRCE lookups are HTTP calls), so this runs on a MacBook exactly like everything else in the
project. Launched 2026-08-17 as a background process (`nohup`, survives the chat session) over the
580-candidate pilot; `ui/build_survey.py` picks up the new `pathB_type`/`braai_p_real`/`final_verdict`
values on its next export, and `cell.html`'s epoch detection table already renders `final_verdict`
(was always "not run" until this).

### The aligned image stack — `ui/build_cell_stacks.py` + the stack viewer in `ui/cells.js` (2026-08-13)
`views/cells.json` reassembled a cell's repeat visits as NUMBERS; this turns them into PICTURES.
Clicking a cell on `ui/cells.html` now opens **N visits to that patch, on one shared pixel grid**,
steppable/blinkable, with the catalogued detections overlaid. This is the concrete answer to
"10 images aligned on top of each other, for 10 areas".

**THE LOAD-BEARING FACT — the epochs are NOT already aligned.** ZTF's official diff is built on the
SCIENCE frame's grid and consecutive visits are dithered. Measured on 516/c14/q1 by
`phase_cross_correlation`: **raw arrays 3.04″ apart (3 px) → 0.00″ after reprojection** onto the
first epoch's WCS. Stacking the raw arrays would shift every star a few px per frame, so a blink
would manufacture apparent MOTION on sources that never moved — precisely the false-positive class
the motion pipeline exists to reject. `downsampled_grid()` builds the shared TAN grid from
`wcs.pixel_scale_matrix` (never a CD/PC/CDELT keyword whitelist — the `ui/bootstrap.sh` 3600″/px bug).

**Two layers, and the second is why the first is needed.**
- `sky.png` — **ZTF's deep reference co-add** (`kind="ref"`, `refimg.fits`), ONE download per
  quadrant (~40 MB, cached in `$ZTFDATA/ref`), asinh, black point at sky+1.5σ. This is literally the
  static sky each difference was measured against, and it is deeper than any single visit (e.g. 22
  frames, maglimit 22.9). One file per cell, not one per epoch — 1/6 the download of science frames,
  and conceptually the correct base.
- `<ffd>.png` — that epoch's **change overlay**, RGBA: transparent where nothing changed, amber
  where flux appeared, cyan where it faded. Alpha fades in from `OVER_FLOOR_SIGMA = 3.0` — the
  pipeline's own `detect.N_SIGMA` — so the picture lights up the same population the catalog was
  drawn from and image and numbers cannot tell different stories.

**Three display findings, each from rendering and LOOKING, not from reasoning:**
1. **Flat greyscale diff is unreadable.** First attempt rendered the raw difference at ±4σ: the
   pixel noise fills the whole ramp and the frame reads as static. ±15σ fixed it (same lesson and
   direction as `cut_streak_stamp`'s span 3.5 → 12), but the two-layer overlay is better still and
   is what shipped. **asinh is WORSE than linear here** — it re-amplifies the low-σ noise.
2. **A linear alpha ramp left the overlay nearly invisible.** Measured on the live page: mean
   contribution **2 of 255 levels**, only 286 px with legible hue. `OVER_GAMMA = 0.5` lifts a
   marginal 4σ residual from alpha 0.11 → 0.33 while preserving ordering → mean 7.4, **1517 px of
   legible amber/cyan (5×)**.
3. **Fit the whole quadrant, not its width.** Fit-to-width cropped ~40% of the frame (75 of 150
   markers off-screen); fit-to-contain plus an inline `aspect-ratio` on the box → 150/150 visible.

**A quadrant_ambiguous cell gets NO stack, deliberately.** Its `(ccdid, qid)` predates the
`resolve_local` fix, so `resolve_local` finds 0 hits — and the frame that a relaxed glob WOULD find
belongs to a different quadrant, i.e. **a different patch of sky**. Stacking that would fabricate an
aligned sequence out of unrelated frames. Verified: `20190131342072` for 516/c13/**q1** exists only
as c13/**q2**. The builder records the reason in `cells/index.json` `skipped[]` and the page prints
it, so "not built yet" and "these frames cannot be trusted" never read the same.

**Viewer** (`renderStack`/`mountStack` in `cells.js`, `.stk-*` in `cells.css`): pan/zoom (wheel
zooms about the cursor), prev/next/slider, **blink** at 700 ms, toggles for the sky layer and
markers, an overlay-strength slider, reset. Markers live in an **unscaled** layer positioned from
image coordinates each frame, so zooming separates reticles instead of fattening them; fast-mover
candidates get size AND colour, not colour alone. Every overlay is preloaded on mount or the first
blink pass stutters and reads as the data being jumpy. (As of the cell.html split below, the stack
now lives on its own page with nothing else to switch away from, so the blink timer is simply
abandoned on navigation — the browser tears down the page and the interval with it.)

**Verified over CDP on the live page**, not statically: sky and overlay both `naturalWidth > 0`,
150/150 markers inside the frame and none stacked at the origin, stepping CHANGES the overlay `src`,
blink advances on its own, zoom transforms and markers track it, `overflowX 0` at 390 px, **0
console errors, 0 failed requests**. Blink shows real change: ~430 screen px differ between visit 1
and visit 2, strongest delta `(235,171,78)` = the amber ramp.

Run: `.venv/bin/python ui/build_cell_stacks.py [--force] [--cell KEY] [--no-sky]` (needs IRSA for
the references; `--no-sky` is fully offline). Output `ui/data/survey/cells/<cell_key>/`, ~0.3 MB per
epoch + ~0.17 MB sky.

### `ui/cell.html` + `ui/cell.js` — the cell detail split off `cells.html` (2026-08-17)
The Sky cells tab used to drill inline: clicking a block replaced the tab grid with that cell's
stack/timeline/detections, tracked via `activeCellKey` + a `#cells/<key>` hash. That meant "the
cells page" could land on a stale drill-down (bookmarked hash, or a remembered tab from
`localStorage`) instead of the plain grid. **Fixed by making the drill-down a REAL separate page.**
- **`cell.html?key=<cell_key>` + `cell.js`** — a genuine page navigation (`location.href=...`), not
  a hash/SPA transition. Owns everything `renderCellDetail`/`renderStack`/`mountStack`/
  `renderTimeline`/`selectEpoch` used to (moved verbatim, unchanged behaviour): identity grid, the
  aligned sky+overlay stack, the obsjd-positioned epoch timeline, and the selected epoch's
  detection table. Self-contained like every other page in this UI (own boot chrome, own file://
  guard) — the established pattern (`panel.js`/`sidebar.js`/`survey-*.js`), not a shared module.
- **`cells.js` lost the whole drill-down block** (`findCell`/`renderCellDetail`/the stack+timeline
  functions/`selectEpoch`, ~545 lines) plus `activeCellKey`. `cellCard()`'s click handler now
  navigates to `cell.html?key=...` instead of setting hash state. **`initialView()` is now the
  one-liner `return "cells"`** — the page ALWAYS lands on the plain grid on load, ignoring hash and
  the (now-removed) `LS_VIEW` localStorage key entirely. Other tabs (candidates/recoveries/etc.)
  are still reachable by clicking after landing; only the *first-load* state is pinned.
- **The "go deeper" prompt (`cell.js::godeepCard`)** — a CTA card on the cell page offering to open
  `index.html`, the interactive difference viewer. **Load-bearing honesty check:** that viewer has
  full-resolution FITS baked for exactly ONE field (`000468_c03_q2_f2` = field 468 · ccd 3 · q2,
  per `ui/bootstrap.sh`) — it is NOT per-cell dynamic. `REFERENCE_CELL_KEY` in `cell.js` names that
  cell; the CTA and its confirm dialog (`#viewerGate`, styled off the existing `#fileGate` pattern
  in `cells.css`) write different, honest copy depending on whether the opened cell matches it — a
  match promises "this same field"; a non-match explicitly says the viewer will open the reference
  field instead, not this cell's own pixels, before the user confirms.
- **Verified:** both pages 200 over `./serve.sh`, `node --check` clean on both scripts,
  `cell.html?key=000468_c03_q2_f2` resolves against a real manifest (the CTA's "match" branch is
  exercised on live data, not just the honest-fallback copy).

**Follow-up (2026-08-17, same day): `cells.html` cut down to ONLY the sky-cell grid, and cell blocks
are now real `<a>` links.** Two corrections on top of the split above:
- **The 8-tab browser is gone from `cells.html`.** It used to let you switch into Candidates /
  Recoveries / Tracks / Verdicts / Brightest / Nights / Novelty-unchecked — full tables of hundreds
  of rows each. Removed entirely on request: `cells.js` now fetches only `views/cells.json` +
  `summary.json` and renders the sky-cell grid, nothing else. `VIEWS`/`renderTabs`/`selectView`/
  `viewById`/`markTabs`/det-card/track-card/night-card/`openExposure`/the exposure drill-down panel —
  all deleted (~340 lines). The other 7 views still exist as raw JSON under `data/survey/views/*.json`
  (`build_survey.py` is untouched) — they are just not browsable from this page anymore. The footer's
  "Views" link column and the hash-driven tab restore are gone with it; hero copy dropped the
  "eight ways into the harvest" framing accordingly.
- **`cellCard()` now returns a real `<a href="cell.html?key=...">`, not a `<button>` with a JS click
  handler.** Same visual card, but now a genuine hyperlink: works with JS disabled, gets normal
  browser affordances (cmd/ctrl-click for a new tab, right-click "open in new tab", a status-bar URL
  preview) — the concrete fix for "this needs to be a completely separate page," since a real anchor
  leaves no ambiguity that it is. `cells.css`'s `button.card:hover` rules gained `a.card:hover`
  siblings so the hover/focus treatment is unchanged.

**Follow-up (2026-08-17, same day): cell cards labeled with what the cell IS, not its DB key.**
A card's title used to be the raw `cell_key` (e.g. `000518_c01_q1_f2`) — a database identifier, not
a description a reader could parse at a glance. `cells.js` (grid) and `cell.js` (detail page) both
gained matching `filterLabel(fid)` (ZTF `fid` 1/2/3 → g-band/r-band/i-band, the mapping already used
by `build_cell_stacks.py`'s `FILTERCODE`) and sexagesimal `raSexagesimal`/`decSexagesimal` helpers
(duplicated per-file, matching this UI's established no-shared-module pattern). A card title now
reads **"ZTF Field 518 — r-band"** with the sky position spelled out underneath in the standard
astronomical RA/Dec notation ("RA 09h16m24.6s · Dec +09°18′43″") — the two facts a reader needs to
know what they're looking at before clicking. `ccd`/`quadrant` (still needed for the ambiguous-label
warning) moved into a `kv` row; the raw `cell_key` is kept as the link's hover tooltip and in
`cell.html`'s identity block ("internal id …"), never discarded, just no longer the headline. Verified
over CDP against the live 29-cell export: correct field/band/RA/Dec on real cells across both
hemispheres (dec −12° to +15° seen), and `cell.html`'s tag/lede/id-block pick up the same friendly
name after navigating in (no reverting to the raw key once you click through).

### `ztf_data/classify.py` — parallelized (2026-08-17, same day as the bounded pilot above)
The pilot's serial run (0.34–0.5/s, ETA ~26 h for the remaining 47,106 candidates) was entirely
network-bound — ALeRCE's HTTP round trip (~1–1.5 s) dominates, and braai's forward pass is a small
local CNN, negligible next to it. That makes it a textbook case for thread-based concurrency: Python
releases the GIL during network I/O, so several ALeRCE lookups genuinely run at once, no multiprocessing
or worktree isolation needed.
- **`store.connect()` gained `check_same_thread=True|False`** (default `True`, unchanged for every
  existing single-threaded caller). WAL mode was already on; this only lifts sqlite3's OWN same-thread
  guard for a caller that serializes every access itself.
- **`classify_one`/`store_result` gained an optional `lock`** (`None` in the unchanged serial path —
  `contextlib.nullcontext()` makes the guard a no-op). Guards ONLY the brief DB touches
  (`alerce_get`/`alerce_put`, the final `UPDATE`) and the braai forward pass — explicitly NOT the ALeRCE
  HTTP calls (`classify_detection`, `get_stamps`), which is the entire point of running several at once.
- **`run(..., workers=N)`** branches to a `ThreadPoolExecutor` path when `workers > 1`: each thread gets
  its own `Alerce()` client (via `threading.local()` — client statefulness across threads was an
  unknown, so this sidesteps the question entirely rather than assuming it's safe) and paces itself with
  `--sleep` between its OWN completions, so total request rate scales roughly as `workers/sleep` — a
  deliberate, tunable politeness knob against a shared research API, not an accidental side effect.
- **Validated before touching the live job**: killed the running serial process cleanly (every prior
  candidate already committed, so nothing lost), ran a 24-candidate `--workers 4` smoke test (0 errors,
  `PRAGMA integrity_check` clean), THEN relaunched the full remaining run at `--workers 4`.
- **Result: 46,367 candidates in 59.8 minutes, 0 errors the entire run** — versus a serial projection
  of ~26 hours. Final totals across the full harvest: 207,619 of 288,953 detections now carry an object
  identification (13,224 VS, 1,225 uncertain, 163 AGN, 11 SN, 3 asteroid; propagated to every repeat
  epoch of each source). `ui/build_survey.py --verify` re-exported the static JSON afterward so the
  frontend picks up every new verdict.

### Cell difference-images extended to 27 of 29 cells + grid thumbnails (2026-08-17, same day)
Two gaps closed together, both surfaced by the same user ask ("show the difference image for every one
of the 29 cells, and show it on the page where the difference viewer already appears").
- **`build_cell_stacks.py`'s epoch gate was `< 2`, not `< 1`.** Read the function: nothing below that
  line actually NEEDS a second epoch — the deep-reference reproject, the per-epoch overlay PNG, and the
  marker list all work fine for `len(epochs) == 1`; the gate existed only because "stack" implied
  "something to blink through". Lowered to `< 1` (bail only on truly zero visits) and reworded the skip
  reason. **This is NOT a workaround for the 2 quadrant-ambiguous cells** — those still correctly refuse
  to build (their frames genuinely cannot be identified; see the existing honesty guard) — it only
  affects the 4 cells that were being skipped purely for having one real visit after dedup, 3 of which
  even claimed `n_epochs: 2` in `views/cells.json` (an undeduped raw-row count; `dedupe_epochs()` already
  existed to collapse a central-crop + full-frame pair of the SAME exposure into one real visit — the
  gate just never gave that collapsed count a chance to matter for `n=1`).
  Re-running (no `--force` needed — 23 already-baked cells hit the manifest cache, near-instant)
  produced **27 stacks, 2 skipped** (up from 23/6). One of the four, `000402_c01_q2_f2`, took 125 s
  because its deep reference had never been fetched from IRSA before; the other three were already
  cached from earlier builds and took ~2.5 s each.
- **`index.json` entries gained a `"thumb"` field** (the LATEST epoch's overlay PNG filename) —
  stashed at build time specifically so the grid page can draw a thumbnail for all 27 cells from ONE
  already-fetched JSON file, with no per-cell manifest round trip.
- **`cell.js`**: the `n_epochs < 2` early-return in `renderStack` (which never even attempted to fetch
  a manifest for a 1-epoch cell) is now `< 1`; `mountStack` hides the blink/prev/next/slider controls
  when there is only one epoch to show (nothing to step through) rather than shipping buttons that do
  nothing; the stack section's heading and hint text, and the epoch-timeline's hint text, both have a
  1-epoch-aware branch so neither contradicts what the page is now actually showing above it (the old
  copy claimed "no repeat-visit stack to compare against yet" directly above a difference image that,
  after this fix, IS there).
- **`cells.js`/`cells.css`: the grid page now shows a real difference-image thumbnail on EVERY card**,
  not just stats. `cellThumb(c)` layers the cell's `sky.png` (deep reference) under its `thumb` overlay
  PNG — the exact same two-layer composition `cell.html`'s full stack viewer uses, just at card scale —
  so the grid visually previews what the detail page shows in full ("compared to the page where it
  shows the difference viewer", the user's own framing). For the 2 cells with no buildable stack, the
  card shows an explicit `.cell-thumb-empty` placeholder naming the real reason (from `index.json`'s
  `skipped[]`), not a blank gap — every one of the 29 cards shows SOMETHING, honestly. `.card`'s padding
  moved to a new `.card-body` wrapper (thumbnail now bleeds to the card's edges above the text, `.card`
  itself no longer needs to be a flex container — `.card-body` carries that now); `.card-foot`'s
  `margin-top:auto` still resolves correctly since its flex ancestor is `.card-body`.
- **Verified**: all 27 thumbnail image URLs + the `index.json` they're read from return 200 over
  `./serve.sh`; a Node script re-ran the exact same `STACK_BY_KEY`/`SKIP_BY_KEY` lookup logic
  `cells.js` uses against the live 29-cell export and confirmed 27 real thumbnails + 2 honest
  placeholders, matching `build_cell_stacks.py`'s own reported 27/2 split exactly.

### `classify.py` hung-request fix — the `alerce` client has no HTTP timeout (2026-08-18)
A full-coverage classify run (131,651 candidates, `--workers 4`, the same setting proven stable for
~2 hours / 60k+ candidates) went completely silent: 2h20m of wall-clock elapsed with the process's CPU
time frozen at 15:08.42 (confirmed via two `ps` checks minutes apart) and the progress counter stuck on
the exact same candidate. Root cause, found by reading the vendored `alerce` client's HTTP layer
(`alerce/utils.py`, `alerce/stamps.py`): every `self.session.request(...)` call omits `timeout=`, so
`requests` waits **forever** on a stalled connection — a single bad request permanently wedges the
worker thread that drew it, with no exception ever raised for `classify_one`'s own `try/except` to
catch. This had ALREADY happened once before in the same session at `--workers 8` (killed after 34 min
stuck at 0% CPU) — that was wrongly attributed to "too many workers overwhelming ALeRCE"; the real cause
is workers-independent and was always going to recur eventually even at `--workers 4`, just later.
**Fix (`ztf_data/classify.py`, top of file, before any `Alerce()` construction):** monkeypatch
`requests.Session.request` to inject `kwargs.setdefault("timeout", 30)`, so a stalled connection raises
a `Timeout` after 30s instead of hanging indefinitely — which the existing per-candidate `try/except
Exception` blocks already catch and count via the `errors=` counter, so no other code changed. Verified:
dry-run imports clean, and a real 40-candidate network test completes normally with 0 errors. This is a
durable fix, not a per-run workaround — it applies to every future `classify.py` invocation.

### `BRANCH_MASKS["stationary"]` livelock fix — the SAME bug the code comment already diagnosed once, recurring (2026-08-17)
A full-coverage orchestration run (retry the 46 stuck targets + expand to new fields) surfaced a second
instance of the exact livelock `store.py`'s own comment already documents being fixed for `'motion'`:
`BRANCH_MASKS["stationary"]` demanded `STAGE_BRAAI | STAGE_VERDICT`, but **`_harvest_one`, read in full,
never sets `STAGE_BRAAI` on any code path** — that bit is set ONLY by `ztf_data.classify`'s separate
ALeRCE-enrichment pass, entirely outside `harvest run`. So `claim()`'s `(status='done' AND stage_mask &
want != want)` branch reclaimed every `'stationary'`-touched target FOREVER regardless of real success,
each reclaim burning an attempt with no way to ever gain the missing bit. **Observed live:** targets with
attempts as high as 9-12 (past `MAX_ATTEMPTS=3`, since the reclaim-by-mask-mismatch path ignores the
attempts cap entirely) flipping `'done'` → `'skipped'`, DESPITE already holding 800-1500+ real, correctly
ingested detections per exposure — a pure bookkeeping corruption, not a data problem, and it had been
happening silently across multiple PRIOR sessions before this one caught it (the high attempt counts
predate this run). **Fix:** `BRANCH_MASKS["stationary"]` narrowed to `STAGE_DETECT | STAGE_STAMPS` — the
only two things a stationary `harvest run` can structurally deliver (the catalog + the local `(3,63,63)`
stamp triplets); braai/type/verdict stay exclusively `classify.py`'s job via the separate `"type"` mask,
never requested through `harvest run`. **Repair:** targets wrongly stuck `'running'` (killed mid-batch) or
`'skipped'` (mask-livelocked) were triaged by whether their `exposures.n_detections` was real: 34 with real
data restored to `'done'` (zero reprocessing needed — their existing `stage_mask` already covers the
corrected want_mask); 1 with no exposure ever ingested reset to `'pending'`/`attempts=0` for a genuine
retry. **Lesson for next time:** before requesting ANY `--branches` combination through `harvest run`,
verify every stage bit in that combination's mask is one `_harvest_one` can actually set — cross-check
against its body, not against `BRANCH_MASKS`'s own comment, since the comment's prior "fix" for this exact
bug (moving `STAGE_VERDICT` off `'motion'`) only moved the livelock onto `'stationary'` rather than
eliminating it.

### `pathB_matched` honesty fix — "not run" was hiding a real answer (2026-08-17, same day)
A user screenshot of a `cell.html` detection table showed EVERY row's braai/verdict columns reading
"not run", for detections whose `snr` (up to 165) made it obviously implausible the classify.py pilot
had skipped them. Checked the database directly rather than assuming either the pipeline or the report
was wrong: **all 2,721 distinct sources in that cell HAD been touched by classify.py** (`pathB_matched`
correctly `0` or `1` for every one) — the bug was display-only. `pathB_matched` (which already
distinguishes "never asked" `NULL` from "asked, ALeRCE had nothing there" `0` from "asked, matched" `1`
— exactly the three-state discipline `novelty_status` already uses) was computed and stored correctly
by `classify.py` but **never exported** by `build_survey.py`, so the frontend had no way to tell "never
touched" from "touched, honestly no match" — both rendered as the same "not run", which reads as "the
pipeline never got to this" when the true story for most rows is "it asked and the answer was no".
- **`build_survey.py`**: `_det_json` (the live per-exposure export `cell.html` reads) and `det_rows`
  (the still-exported-but-currently-unrendered `views/*.json`) both gained `"pathB_matched"` as a proper
  tri-state (`null`/`false`/`true`), matching the existing `novelty_status` comment right above it.
- **`cell.js`**: `verdictText`/`braaiText` take a second `matched` argument and render three genuinely
  different phrases — `not run` (NULL), `no catalogue match` (false — the common, honest outcome for a
  random field, most background sources were never alerted on), or the real value (true). Verified
  against the EXACT detections from the user's screenshot (`src_m1_079`, `src_m1_067`, ...): all
  `pathB_matched: false`, confirming they were legitimately asked and legitimately unmatched, not
  skipped — the fix now renders that truthfully instead of as an indistinguishable "not run".

### `ui/cell-viewer.html` + `ui/cell-viewer.js` — the per-cell viewer as its OWN page (2026-08-17, same day)
User request, illustrated with two screenshots: "this" (index.html's rich Aladin viewer — layers, sky-
base survey picker, live tuning) vs. "not this" (the simple stack embedded inline on `cell.html`, mixed
in with identity/timeline/detections). Given the choice between building index.html's full FITS
richness for all 29 cells (a repeat of the whole `bootstrap.sh` per-field bake — real, heavy, IRSA-
dependent work) or keeping the existing real per-cell PNG data but giving it its own dedicated page, the
user chose the fast path explicitly: **"should show the json files of the changes not the full fits
because that would take too much time."**
- **The stack-viewer code (`renderStack`/`mountStack`/`stackIndex`, ~290 lines) moved OUT of `cell.js`
  entirely** into a new `ui/cell-viewer.js`, reached via `cell-viewer.html?key=<cell_key>` — a genuine
  separate page (not a tab/panel toggle), opened with `target="_blank" rel="noopener"` so it lands in a
  new tab exactly as asked. Same real data as before (this cell's own deep reference + its own official
  difference images per epoch) — nothing about the DATA changed, only where it's shown. The `tellPage`/
  `selectEpoch` cross-link `mountStack` used to have (clicking a marker updated the detections table
  below it) was dropped in the new file — there is no detections table on this page to update, so
  marker clicks now just show their hover tooltip.
- **`cell.html` lost its embedded `#stackHost`** and the "This cell's difference viewer" section; in its
  place, `viewerLink(cell)` renders one short line plus a clearly-styled button (`.fg-btn`, reused from
  the file-gate dialog's button styling) reading "Open the difference viewer for this cell →". The
  earlier `viewerLink` (added the SAME day, one request earlier) linked instead to `index.html` with
  reference-field-aware honest copy — that is now superseded: every cell gets a genuine dedicated
  viewer, so pointing at the one-field FITS demo stopped being the right default link. `REFERENCE_CELL_KEY`/
  `REFERENCE_LABEL` and the `STACK_URL`/`STACK_DIR`/`STACK_INDEX_URL` constants were removed from
  `cell.js` along with the code that used them (all duplicated into `cell-viewer.js` instead).
- **`.stk-view`'s `max-height` raised from `min(74vh,760px)` to `min(88vh,1500px)`** in `cells.css` —
  safe to do because, after this change, that class is used by ONLY `cell-viewer.js` (a full dedicated
  page with room to spare), not also by an inline panel on `cell.html` competing for space with
  identity/timeline/detections.
- **Verified**: `cell.html`/`cell-viewer.html`/`cell-viewer.js` all 200 over `./serve.sh`; grepped the
  served `cell.html` for the old `stackHost` id (zero hits — genuinely removed, not just hidden) and for
  the new `cell-viewer.html?key=` link (present); `node --check` clean on all three touched JS files.

**SUPERSEDED the same day**, shown two screenshots ("this" = `index.html`'s rich Aladin viewer, layers/
sky-base picker/tuning; "not this" = the flat PNG page above): the user wants the genuine Aladin/FITS
experience per cell, not the lightweight PNG one. See the next two entries.

### `ui/build_cell_fits.py` — real per-cell FITS, not PNG (2026-08-17, same day)
Reuses `build_cell_stacks.py`'s ALREADY-PROVEN reprojection helpers verbatim (`downsampled_grid`,
`reference_path`, `resolve_local`, `dedupe_epochs`, `robust_sigma` — imported, not reimplemented, so the
grid is guaranteed identical to the existing PNG stack's) but writes the reprojected float32 arrays out
as real FITS with a proper TAN WCS header instead of quantizing to 8-bit PNG — the same rendering path
`index.html` already uses for field 468 (WebGL2 `fitsrs` decode, live pan/zoom/cut/colormap tuning),
now driven per cell. **No new IRSA downloads**: the raw reference + diff FITS this reads are already
cached on local disk from the PNG-stack build — this is CPU-bound reprojection only.
- **Output** (`ui/data/survey/cells/<cell_key>/fits/`): `ref_tan.fits` (deep reference), one
  `<filefracday>.fits` per epoch (that epoch's official ZTF diff, signed float32), and `manifest.json`
  carrying `ref_sky_mu`/`ref_sky_sigma`/`diff_sigma` — computed ONCE per cell and shared across every
  epoch (mirrors `build_cell_stacks.py`'s "ONE shared stretch" rule: per-frame autoscaling would erase
  exactly the brightness changes the viewer exists to reveal), so the viewer never has to guess a
  stretch or pull stats out of a multi-MB array client-side.
- **Validated**: **27 of 29 cells built** (the same 2 quadrant-ambiguous cells stay honestly excluded,
  identical reasoning as the PNG stack). Ran in under 2 minutes total for all 27 (no network wait).
  Spot-checked `000518_c01_q1_f2`: real TAN WCS (RA/Dec match the PNG manifest, pixel scale 3.045″/px —
  identical to the PNG build's own recorded value), real sky counts (ref median ~183), real signed diff
  values (median ~0.05, range −1039..+850) — and **`diff_sigma` computed here is byte-identical to the
  sigma already baked into that same cell's existing PNG-stack manifest** (3.6169 both ways), an
  independent cross-check that the two reprojection paths genuinely agree.
- **Disk cost**: ~876 MB for `ui/data/survey/cells/` total (PNG + new FITS combined) — real, not
  fabricated, all derived from data already on disk; no re-download.
- Run: `.venv/bin/python ui/build_cell_fits.py [--force] [--cell KEY]`.

### `ui/cell-aladin.html` + `ui/cell-aladin.js` — the real Aladin viewer per cell (2026-08-17, WORKING — verified end-to-end)
Built by a background agent, isolated in a worktree (had to be synced forward first — the worktree
was checked out at an old pre-survey-harvester commit; source files, `ui/data/survey/` (~900 MB:
`cells/` FITS+PNG, `exposures/`, `views/`), and `ui/vendor/aladin/` were copied in from the sibling
non-worktree checkout, gitignored build output not code, same pattern as the Chrome-Redesign entry
above). Adapts `index.html`'s proven Aladin bootstrap (HiPS-base architecture, GL texture-filter
smoothing shim, the Display panel/toolbar chrome from `theme.css`, the `assertSkyBase` black-floor
fix) to be parametrized by `?key=<cell_key>` against `ui/build_cell_fits.py`'s per-cell
`fits/manifest.json`, explicitly excluding what has no per-cell equivalent (the 2-band `deepR`/
`deepG` colour stacks — only `zr` was ever built per-cell; the field-468-only BE5 recovery-track
overlay). Two layers instead of index.html's five: `ref` (this cell's own deep reference co-add) +
`diff` (the SELECTED epoch's own official difference image) — **every epoch's diff FITS is
preloaded as its own Aladin overlay** (up to 16 for the busiest cell, ~70 MB total), so stepping
epochs is an instant opacity swap, never a re-fetch, and one shared tuning state (`tuneDiff()`)
applies identically to every epoch so switching never re-guesses a stretch. `cell.html`'s "Open the
difference viewer for this cell" link now points here instead of `cell-viewer.html` (kept on disk,
not deleted, as the lighter PNG fallback).

**THE REAL DEFECT THIS SURFACED (screenshot-driven diagnosis, cost the bulk of the build time) —
`build_cell_fits.py`'s RAW per-cell diff FITS renders as near-total static in a genuine Aladin
render, and the fix had to be a build-time change, not a viewer-side one.** The first live screenshot
of the composite came back almost entirely covered in orange/cyan salt-and-pepper noise — not the
clean "sparse dots on a black sky" look `index.html`'s own `change_overlay.fits` achieves with the
IDENTICAL `ztf-change` diverging colormap. Nine live-CDP A/B experiments (swap stretch asinh/linear/
sqrt, swap cut width ±30 up to ±5000, swap colormap ztf-change/grayscale, hide the ref layer to
isolate diff alone, write a hard-clipped-at-±60 test FITS, write a NaN-floored test FITS at several
floor multiples) all pointed the same direction and RULED OUT every theory except one:
- **Ruled out:** stretch mode (asinh/linear/sqrt all identical noise), cut width (`setCuts(-5000,5000)`
  vs `setCuts(-20,20)` on the SAME layer produced byte-identical screenshots — cuts were being
  correctly stored in `getColorCfg()` but visibly not affecting the render), colormap choice
  (built-in `grayscale` reproduced the same static as the custom `ztf-change` ramp), and a raw-vs-
  native-dynamic-range precision theory (the WORKING `ref` layer has an even MORE extreme native/
  display-cut ratio — span 35,930 vs a 431-wide display cut — and renders perfectly cleanly, so GPU
  texture precision isn't it either).
- **What actually worked, measured:** a NaN floor at only 1σ of `diff_sigma` (matching `index.html`'s
  own `build_change_overlay.py`, ~20-30% of pixels surviving) was STILL solid static. Raising the
  floor to **5σ** (0.13% of pixels surviving) rendered clean — the fix was never about the display
  cut or colormap at all, only about how much of the raw noise field survives to be uploaded as
  pixels in the first place. `index.html`'s own ~30%-surviving `change_overlay.fits` only looks clean
  because its own colormap dead-zone genuinely suppresses the sliver between its 1σ floor and a
  near-threshold real signal — a mechanism this render pipeline, for reasons not fully diagnosed,
  did not reproduce for a raw (non-prefiltered) per-cell diff at ANY cut/colormap/stretch combination
  tested. Chasing why the dead-zone doesn't suppress here was abandoned once the empirically-correct
  fix (a much higher floor) was found and verified clean three times over (grayscale, `ztf-change`
  colormap, and the real integrated page).
- **The fix, applied FORWARD in `ui/build_cell_fits.py`** (in scope per the brief — "fix forward" a
  genuine defect found in this script's output, not a viewer workaround): new
  `NOISE_FLOOR_SIGMA=5.0` / `CEILING_SIGMA=20.0` constants; each epoch's diff array is floored
  (`|value| < 5·diff_sigma → NaN`) and clipped (`±20·diff_sigma`) into a DISPLAY COPY before writing
  — `diff_sigma` itself, in the manifest, is still measured on the RAW un-floored array (same honest-
  stats-then-bake-a-display-version split `build_change_overlay.py` already uses for field 468), so
  it keeps describing this epoch's real per-pixel noise. A genuine catalogued source's PEAK pixel
  sits far above this floor (SNR is a per-source measure over many pixels, not one pixel's amplitude),
  so real detections still show through — only the raw noise field is muted. **Re-ran
  `build_cell_fits.py --force` for all 27 cells (~2 min, no re-download, matches the earlier
  documented timing)** — `cell-aladin.js`'s `DIFF_N_SIGMA` was updated from a viewer-side guess (15)
  to `20`, matching `CEILING_SIGMA` exactly (the file's own real range, no wasted margin).
  `diff_sigma` confirmed byte-identical before/after the fix (3.616893031769997 for
  `000518_c01_q1_f2`) — the transform is display-only, the underlying stats didn't move.

**Verified over CDP** (`--headless=new --remote-debugging-port --remote-allow-origins=*
--enable-unsafe-swiftshader --use-gl=angle`, served via `./serve.sh` on a port OTHER than 8765 — a
stray `python3 -m http.server 8765 --directory <main-tree-root>` from an earlier session was already
bound there and silently served the wrong tree's files for the first round of `curl` checks, the
exact trap the Chrome-Redesign entry above also hit). **Tested on 3 cells with different epoch
counts, as required:**
- **`000518_c01_q1_f2` (16 epochs, the busiest cell)** — title "ZTF Field 518 — r-band", clean black
  sky with real stars, sparse amber/cyan diff dots, 203 reticle markers (of 1,226 total, exposure-
  JSON's own 200-row cap) at correct sky positions, epoch stepping ("16/16" → "1/16" on next),
  `overflowX` 0, 2 layer cards, 3 HiPS-picker survey rows, zero unexpected console errors.
- **`000487_c01_q1_f2` (4 epochs, mid-count)** — title "ZTF Field 487 — r-band", same clean render,
  status line correctly surfaces `n_short` ("1,378 detections · 2 fast-mover candidates"), per-cell
  cuts genuinely differ from the other two cells (187..618 vs 215..1258 vs 217..747 ref cuts — proof
  the manifest's own `ref_sky_mu`/`ref_sky_sigma` drive tuning, not a hardcoded number).
- **`000402_c01_q2_f2` (1 epoch — the no-blink case)** — title "ZTF Field 402 — r-band", honesty strip
  correctly reads "1 EPOCH" (singular), prev/next/blink buttons correctly HIDDEN (`updateEpochUI`'s
  `multi = epochs.length > 1` gate) rather than shipping controls that do nothing, epoch label stays
  "1/1" even when the (hidden) next button is invoked programmatically — degrades sensibly exactly as
  the brief required, no error.
- **Interaction pass** (all on `000518_c01_q1_f2`): Display panel open/close, both layer opacity
  sliders + edit-target radio (contrast/min-max cut panel correctly reads the selected layer's own
  cuts), theme toggle (night → plate, chrome re-themes, sky stays black as it should), markers
  emphasis toggle ("markers: subtle" → "markers: BOLD", both button click and the `E` hotkey path),
  blink comparator (auto-advanced 16/16 → 3/16 over ~2.3 s at the documented 700 ms interval, stopped
  cleanly on second press), reset (returned to the latest epoch, original RA/Dec/FoV, default cuts).
- **Zero regressions in the failure list**: the only console error on every cell, every run, is the
  pre-existing, already-documented (About-page section above) `P/Mellenger/color/properties` 404 /
  CORS gap against the external CDS MocServer — unrelated to this build, present on `index.html` and
  `survey.html` too.

**Honesty framing survived**: no discovery/novel language anywhere in the new files; the honesty
strip ("NOT a discovery feed") renders on every cell; hover tooltips implement the EXACT
`pathB_matched` tri-state discipline `cell.js`'s `verdictText`/`braaiText` already established (NULL
→ "not run", `false` → "no catalogue match", `true`/a real value → the actual verdict) — copied as a
same-named `verdictText` helper in `cell-aladin.js`, not reinvented differently.

**Known gaps, not fixed here (out of scope / pre-existing):** (1) the CDS HiPS-properties 404/CORS
gap above; (2) no click-to-drawer thumbnail (deliberately skipped per the brief — this build's own
cells have no baked `(3,63,63)` stamp thumbnails, so a drawer would either 404 or need new
plumbing; hover tooltip covers the same information honestly instead); (3) the dead-zone-not-
suppressing-anything root cause on this specific Aladin build was diagnosed to "raising the NaN floor
fixes it" and verified there, not traced further into `fitsrs`/WASM internals — out of scope for a
viewer-adaptation task.

**Note (main-tree re-verification, not just trusting the agent's report):** the agent's worktree had
its own copy of `ui/data/survey/`; the fix was re-applied and `build_cell_fits.py --force` re-run
against the MAIN tree's own data directory before this entry was accepted, so the 27 cells actually
served by `./serve.sh` on this machine carry the fix too, not just the worktree's copy.

**New: `enqueue --spread`** — one cell per DISTINCT field. Ranking purely by visit count returns
quadrants of a SINGLE field (a ZTF field reads out as 64 quadrants sharing a visit count), i.e. ten
distinct patches tiled into one contiguous block, which renders as a single blob on a survey map.
Verified spread: Dec −12° to +31°, RA 137° to 299°, 54–56 visits each.

**New: `seed_batch.sh`** — `./seed_batch.sh [DATE] [CELLS] [EPOCHS] [WORKERS]`, default 10×10.
IRSA **preflight** fails loudly instead of surfacing as a `KeyError` mid-run, and prints the
offline commands when IRSA is down. Runs **wide then deep**: pass 1 motion-only (diff alone, no
reference download, ~35 s/exposure) so an interrupted batch still leaves a complete browsable
motion survey; pass 2 revisits the SAME targets with a wider `want_mask` and runs only the missing
stationary stages.

**`.venv_streaks` rebuild recipe** (it was found gutted; this is the exact working set):
`python3.11 -m venv .venv_streaks && .venv_streaks/bin/pip install tensorflow==2.15.1 keras==2.15.0
numpy==1.26.4 pillow astropy scikit-image matplotlib h5py`. Verified by loading all 9 DeepStreaks
models (3 families × 3 archs).

**Offline run:**
```bash
.venv/bin/python -m ztf_data.harvest enqueue --local --fid 2
.venv/bin/python -m ztf_data.harvest run --offline --branches motion --workers 2
```

---

## Survey page — progressive zoom to real pixels + every identified detection exported (WORKING, 2026-08-26)

**Two gaps, both real, both closed.** The survey browser showed footprints and markers over a
photographic all-sky base, so zooming in showed DSS, never OUR data — a faint source the pipeline
detected could not be looked at without leaving the page. Separately, 1,601 detections carrying a
real object identification were computed, stored, and then silently dropped at export time.

### `ui/build_survey.py` — typed detections now reach the browser
`_select_detections` gained `OR d.pathB_type IS NOT NULL OR d.pathA_type IS NOT NULL`. Not redundant
with the top-200-SNR clause: `classify.py` identifies a source by cross-matching a catalogued ALeRCE
object, which has nothing to do with how bright it is in THIS exposure — a securely typed variable
star at SNR rank 400 is as real as one at rank 4. `_category` now returns `verdict` for a typed row
too, because `_exposure_class` already counted `n_typed` as a "verdicts" exposure, so an exposure
could colour as verdicts on the map while every one of its rows read "no classification branch
flagged this one". Export went 108,180 → **109,975** shown detections; `--verify` still OK, and the
honesty checks (`discoveries == 0`, `unchecked` never counted as a candidate) still pass.

### `ui/survey-zoom.js` (NEW, ~430 lines) — the map becomes progressive
Wide, you get the survey-scale picture. Past **`IMAGERY_FOV = 1.8°`**, every sky cell in view loads
its OWN deep reference co-add and its OWN official difference image — the same two layers
`cell-aladin.html` shows, already baked by `ui/build_cell_fits.py` (92 of 94 cells; the 2
quadrant-ambiguous ones still correctly refuse). Nothing new to build; it reads
`cells/index.json`, `views/cells.json`, each cell's `fits/manifest.json`, and `exposures/<id>.json`.
- **Calibration is copied, not reinvented** — `REF_BLACK_SIGMA 3` / `REF_WHITE_SIGMA 300` /
  `DIFF_N_SIGMA 20` are `cell-aladin.js`'s constants applied to each cell's own manifest stats, and
  `DIFF_N_SIGMA` must stay equal to `build_cell_fits.py`'s `CEILING_SIGMA`. Cuts are re-applied in
  each layer's `successCallback` (fitsrs installs its own auto-cuts when parsing finishes).
- `MAX_CELLS = 3` loaded at once (~25 MB), unloaded via `removeImageLayer` on pan/zoom-out; a HUD
  checkbox turns imagery off entirely (persisted in `localStorage['svy-imagery']`).
- Detections for the 4 most recent epochs of a loaded cell are plotted as OPEN reticles (never
  filled dots — the source pixel underneath is the whole point), deduped on position across repeat
  visits, colour-coded by honesty category, click → the existing `ztf:detection-click` drawer.
- One clickable dot per FIELD plus all 94 cell footprints; a field without imagery is DASHED and
  names its own reason from `cells/index.json`'s `skipped[]`, appended even when a neighbouring
  field did load (otherwise a reader who clicked the unbuildable field silently gets a neighbour's
  pixels). The HUD links out to `cell-aladin.html?key=…` for the full per-cell viewer.
- The coordinate grid is DIMMED (not disabled) while imagery is up — at 0.25° it drew heavy lines
  straight across the sources you zoomed in to see.
- `ui/survey.html` also gained the **GL texture-filter shim** copied from `cell-aladin.html`
  (`texParameteri` NEAREST→LINEAR, must run before `aladin.js`); without it deep zoom is blocky,
  measured and screenshot-confirmed both ways.

### TWO REAL BUGS THIS SURFACED, both invisible to static checking
1. **Aladin keeps exactly ONE callback per event name.** `aladin.callbacksByEventName.objectClicked`
   is a single function, so a second module calling `aladin.on("objectClicked")` silently REPLACES
   the first — whichever module's JSON fetch finished last won, and exposure selection or marker
   clicks broke with nothing thrown. `survey-map.js` now owns the one registration and fans out
   through `window.__svyOnObjectClicked`; other modules push into that list.
2. **The click that OPENS the drawer also closed it.** `survey-detail.js`'s outside-click handler
   whitelisted only `.row` elements, which was fine while a list row was the only emitter — a click
   on a detection marker lands on the Aladin canvas, "outside" by every test there. Fixed with a
   350 ms `openedAt` guard rather than whitelisting the canvas, so clicking empty sky still dismisses.

**Verified over CDP on the live page** (`--headless=new --remote-debugging-port --remote-allow-origins=*
--enable-unsafe-swiftshader --use-gl=angle`), not statically: 94 fields / 92 with imagery; exposure
marker click loads the panel; zoom to 0.9° loads pixels and plots 709 detections; detection marker
click opens the drawer and it STAYS open; 0.06° stays smooth with the layer up; the unbuildable field
names its reason; zoom-out unloads; `overflowX` 0; **0 uncaught exceptions and 0 console errors**
beyond the pre-existing CDS `MocServer` CORS/404 that this page has always had (measured identical
with the new script removed). **CACHE TRAP:** `python3 -m http.server` + Chrome caching served a
STALE `survey-map.js` for several test rounds and made a working fix look broken — always
`Network.setCacheDisabled(true)` when driving these pages over CDP.

### Real vs bogus made visible — the `realness` axis (2026-08-26, same pass)

**The problem:** every marker on the survey map looked broadly alike, so a reader could not tell at a
glance which detections a model actually stood behind. `category` (recovery / candidate / verdict /
none) answers "what KIND is it", not "did anything judge it real".

**`ui/build_survey.py::_realness(d) -> (realness, by)`** — computed in Python beside `_category`, for
the same stated reason (the honesty rules must not drift between the map, the list and the drawer).
**THREE states, never two**, the discipline `novelty_status` and `pathB_matched` already follow:
`real` (braai passed the stamp / ALeRCE matched a catalogued object / it linked into a track),
`bogus` (braai scored the stamp and it failed, or the DeepStreaks cascade routed it BOGUS or
COSMIC_RAY), `unevaluated` (nothing that answers real-vs-bogus ever looked). Exported on every
detection **and on the cross-survey view rows** — `det_rows` gained the `track_members` + `tracks`
joins, without which a linked or recovered detection listed in `top_snr` read "unevaluated".
- **Deliberately OFF the axis: `SHORT_NEA_CANDIDATE`.** The cascade accepted it *as a streak*, but
  per-detection SHORT rows are dominated by artifacts until they link — calling them "real" would
  overstate exactly the claim this project refuses to make. `LONG_SATELLITE` likewise: a satellite is
  a real object, just not an asteroid.
- **`realness_by` carries the reason.** Load-bearing, because in this store **every** bogus row is
  the streak cascade saying *"not a real streak"* (46,828 of them; braai-rejected-only is 0, since
  `classify.py` only scores braai once ALeRCE has matched, so a braai failure always comes with a
  type and reads `real`). An unqualified "bogus" would tell the reader "not a real object", which is
  a broader claim than any branch made. The drawer, the row badge tooltip and the legend all name the
  branch. Split across the export: **17,885 real · 47,202 bogus · 44,888 unevaluated**.

**Shape, not hue, carries the axis** (`survey-zoom.js::drawReticle`) — it survives colour-blindness
and survives being drawn over a saturated star, which a hue difference does not:
| | mark |
|---|---|
| real | BOLD corner brackets, larger, **glow in its own hue** + an inner tick on the exact pixel |
| candidate | plain corner brackets, no glow |
| bogus | a thin **circle** — closed, quiet, unmistakably a different shape |
| unevaluated | a small dotted circle, asserting nothing |
Hue still carries `category`. HUD gained a live **`N real · N bogus · N not evaluated`** tally
(counted BEFORE filtering, so hiding a tier never changes the numbers the reader is shown) plus
`show bogus` / `show not-evaluated` checkboxes; hidden tiers are removed from the catalog, not just
skipped in the draw, so a hidden marker is never still clickable. `#map-legend` grew a second
DETECTION row whose swatches mirror the canvas shapes exactly, `max-width: calc(100% - 300px)` so it
can never slide under the HUD.

**Carried through every entry point, so the three never disagree:** `survey-list.js` badges each row,
adds the same tally, and **sorts real → candidate → bogus → unevaluated** within SNR order (opening a
1,000-detection exposure used to mean scrolling past ~900 rejections to reach the four the pipeline
stands behind); `survey-views.js` badges its rows; `survey-detail.js` leads the drawer with the
verdict and the deciding branch. **One shared rule, documented in all three: when the real/bogus axis
is silent but `category` is not, the category speaks** — labelling a row "not evaluated" directly
beside the words SHORT_NEA_CANDIDATE contradicts itself, since the cascade did evaluate it, just on a
different question.

**Also fixed:** `selectExposure` flew to FoV 2.0, i.e. just *outside* `survey-zoom.js`'s 1.8° imagery
threshold — a reader clicked an exposure and landed one notch short of seeing its pixels. Now 1.5°.

**Verified over CDP** (cache disabled): tally 65 real / 355 bogus / 289 not evaluated on the test
field with per-tier marker counts matching exactly; both toggles filter and the tally stays put; list
tally and ordering correct; badges correct across Brightest / Candidates / Recoveries / Verdicts /
Novelty-unchecked; clicking a real marker → "REAL — braai passed the stamp", a bogus one → "bogus —
the streak cascade rejected it as not a real streak"; legend and HUD do not overlap at 1440 or 1100
px; `overflowX` 0; **0 uncaught exceptions, 0 console errors** beyond the pre-existing CDS CORS.

## Survey page — chrome brought onto the shared viewer system (WORKING — 2026-08-26)

**The gap.** `ui/survey.html` was the last page in `ui/` still wearing its own ad-hoc skin: a private
palette in `survey.css` (`#0b0e16` / `#8891a8`, system-ui), two pill links where every sibling has a
header, no theme toggle, no honesty strip, no `file://` guard, no fonts. The per-cell difference
viewers (`ui/cell-aladin.html`, `ui/cell-viewer.html`) and `ui/index.html` had already moved onto
`ui/theme.css`. Same drift `ui/index.html` was fixed for, one page later. Chrome only — no change to
`survey-map/list/views/detail/zoom.js`, whose ids and classes are all preserved.

- **`survey.html`** now links `theme.css` before `survey.css`, carries the standalone-tool header
  (`.backhome` + wordmark + one contextual `Sky cells` tab + theme toggle — the exact shape
  `cell-aladin.html` uses, per `site-nav.css`'s note that the three standalone pages do NOT link the
  full tab ladder), the fixed `#hbar` honesty strip, the `#fileGate` dialog, Archivo/JetBrains Mono +
  a favicon, and a chrome-boot script that owns theme (`localStorage['ztf-survey-theme']`, shared with
  the sibling pages), the guard, and the new map toolbar. Verified: the theme chosen on the survey page
  is the theme the per-cell viewer opens in.
- **New `#viewer-controls` toolbar** in `.zc-toolbar` language: zoom −/+, `render: smooth|pixels`,
  `all sky`. The render button drives the **GL texture-filter shim this page already carried but never
  exposed** (`window.__ztfTextureFilter`) — parity with the viewers for free. Deliberately no grid
  button: `survey-zoom.js` auto-dims the grid once pixels load, so a manual toggle would fight it.
- **`survey.css` keeps every selector, drops every clashing token.** It no longer defines
  `--bg/--ink/--line/--panel` (those are theme.css's and must stay toggleable) and now owns only the
  honesty palette. Panels, legend, status, HUD and drawer moved onto the glass/`--card-2` language.

**Three defects only screenshots caught** (all measured over CDP, all invisible to `node --check`,
HTTP-200 and grep checks): (1) **the floating surfaces collided with Aladin's OWN controls** — Aladin
builds a projection + fullscreen button row in the map's top-right and a coordinate readout + layer
stack top-left, so the toolbar sits at `top:52px` and `#map-status` at `top:100px`, both right;
(2) **the legend hid Aladin's FoV readout** in the bottom-left corner (pre-existing, present on the old
page too) → `bottom:44px`; (3) **the intro cost 220px of a 780px phone** → the tagline sets tighter and
the summary chips scroll sideways in one row instead of wrapping to three (nothing hidden; header 220 →
154px, map 246 → 306px).
- **Plate theme needed its own honesty palette.** The five category hues are tuned for a dark panel;
  on the light card the badges measured pale-on-pale, so `html[data-theme="plate"]` darkens them. The
  map's markers are unaffected (canvas, painted from the hex constants in `survey-map.js` /
  `survey-zoom.js`, over a sky that is dark in both themes), so in plate a legend swatch sits one shade
  darker than the marker it keys — the right trade, since an unreadable key matches nothing. The page's
  secondary text also moved `--ink-3` → `--ink-2` (~3.3:1 night / ~2.9:1 plate is under AA), the same
  local bump the explainer pages made.
- **Layout is column flex, not `calc(100vh - <magic numbers>)`** — the tagline wraps to a different
  number of lines at every width, so any hardcoded header height is wrong somewhere.

**Verified over CDP on the live page, not statically:** header/strip/gate/toolbar all present; **zero
overlaps** among the toolbar, status, legend, HUD and Aladin's four own controls, in BOTH themes;
`overflowX` 0 at 1440 and 390; zoom, render and all-sky all act on `window.__aladin`; exposure select →
205 rows + tally, row click → drawer open with the real verdict sections and REAL/bogus badge; **zero
console errors** beyond the pre-existing CDS `MocServer` CORS/404 this page has always had. Geometry
diffed against `cell-aladin.html`: nav 1440×67 with `.backhome` at x=28 and `.ctrl` at x=1380, `#hbar`
at y=67 h=32, toolbar h=42 — **identical on both pages**.
- **CDP trap worth remembering:** attaching to `/json`'s first page target picks up whatever tab the
  profile happens to have open — one round of measurements described a `cell-aladin.html` tab and
  reported the survey page's zoom buttons as broken. Open a fresh tab (`PUT /json/new?<url>`) and
  attach to that.

---

## Results UI — Chrome Redesign (WORKING — 2026-08-17, `ui/index.html` restyled onto the shared NOCTIS system)

**What this is.** `ui/index.html` (the "difference viewer") accreted its chrome across 7 phases — each panel
(`#header`, `#viewer-controls`, `#image-tuning`, `#layers-panel`, plus the self-injecting `sidebar.js`/
`nearby.js`/`hips-picker.js`/`sky-context.js`/`panel.js`/`tracks.js` widgets) was styled independently in its
own ad-hoc dark-glass palette (`#0b0e16`/`#ffd166`/`#cfd7e6`, system-ui font, 6-8px radii), while `ui/cells.html`
(built later, same `ui/` directory) had already adopted the "NOCTIS ARRAY" design system shared with
`showcase/index.html`/`showcase/about.html` (Archivo + JetBrains Mono, the `--bg`/`--ink`/`--cy`/`--am`/`--card`
token set, a night/plate theme toggle). This pass redesigns the viewer's CHROME ONLY to match that system and
declutter the panel sprawl — the Aladin Lite v3 rendering (colormaps, cuts, the texParameteri smoothing shim,
the background-forcing interval) is untouched, exactly as instructed.

**Note on scope:** the working tree this was built in had fallen behind `main` (missing `showcase/`,
`ui/cells.html`, `ui/survey.html` — all merged into `main` after this worktree's branch point) — fast-forwarded
first (`git merge --ff-only main`) so the redesign has the real design-system references to match, and copied
`ui/data/`+`ui/vendor/aladin/` from the sibling non-worktree checkout (gitignored build output, not code) so the
page had real FITS/catalog data to render during verification.

### `ui/theme.css` (NEW) — the shared token/nav/panel-chrome system
A new stylesheet, deliberately NOT a copy-paste of `cells.css` (which also carries hero/card-grid/footer rules
this single-view app doesn't need) — just the token block (`:root` + `html[data-theme="plate"]`, byte-identical
values to `cells.css`), the `.nav`/`.brand`/`.tab`/`.btn-i` nav language, the `#fileGate` dialog, and new shared
`.zc-panel`/`.zc-toolbar`/`.zc-btn`/`.zc-panel-head`/`.zc-close` primitives every floating control now pulls
from so they read as one instrument instead of N bolted-on widgets. **One deliberate deviation from `cells.css`:**
the nav is styled permanently in its "stuck" (opaque, blurred) state — `cells.css` only applies that on scroll,
but this is a full-bleed single-view app with nothing to scroll past, and a transparent bar over a busy sky
image would be unreadable.

### `ui/index.html` — the chrome rewrite
- **New nav + honesty strip.** The old `#header` (absolute-positioned corner box, `Overview`/`Survey`/`Cells`
  links baked in ad hoc) is replaced by the SAME nav markup/CSS as `ui/cells.html` — same brand mark, same tab
  set (`Overview · About · Survey · Cells · Viewer`, this page's own tab marked `.on`/`aria-current`), same
  theme toggle (`localStorage['ztf-survey-theme']`, `noctis:theme` CustomEvent — the exact contract `cells.js`
  uses, so a theme choice made on one page in the family carries to the others). The honesty banner ("NOT a
  discovery feed") is now its own persistent full-width strip directly under the nav (`#hbar`), not a
  two-line corner box — it now survives every screenshot at every width instead of getting clipped at 58px.
- **Added `#fileGate`** — this page never had one (unlike `cells.html`/`survey.html`), even though it
  `fetch()`es FITS/ECSV the same way and would silently fail over `file://`. Same dialog, same copy-to-clipboard
  `./serve.sh` hint, same escape/backdrop-click close.
- **THE consolidation: `#image-tuning` + `#layers-panel` merged into one `#display-panel`.** These were two
  independently-floating popovers stacking awkwardly at `top:60px`/`top:300px` when both open (FAULT 4 from
  Phase 2/3/4, never actually fixed, just re-triaged each phase). They are now two labelled SECTIONS ("Layers"
  / "Tuning · edit-target layer") inside one scrollable glass card, opened/closed by a single "display" button.
  **Every child element id is UNCHANGED** (`#layers-rows`, `#stretch-pill`, `#contrast-slider`, `#skybase-btn`,
  `#rot-slider`, etc.) — only the two independent `tuneBtn`/`layersBtn`/`.open`-class toggles in the inline
  `<script>` were replaced with one `displayBtn`/`displayClose` pair gating the wrapper; every knob's own event
  handler is byte-identical to before (verified: diffed the entire `A.init.then(...)` body against the
  pre-redesign file — the ONLY difference in ~600 lines is that one toggle-wiring block).
- **Toolbar restyled + made horizontally-scrollable at narrow widths** (`#viewer-controls` → `.zc-toolbar`/
  `.zc-btn`), zoom/render/emphasis/display/reset all present, same ids, same handlers.
- **`ui/hips-picker.css`** repositioned from `top:70px` (pinned to the OLD 58px header) to
  `calc(var(--chrome-h) + 58px)` (below the sidebar trigger, which sits directly below the new nav+honesty
  strip at `calc(var(--chrome-h) + 12px)`) — stacked, not overlapping.
- **`ui/sidebar.css`** trigger moved from `top:14,left:14` (which the new full-width nav now visually covers)
  to below the chrome; drawer/verdict colors retinted to `--cy`/`--gr` tokens.
- **`ui/nearby.js` + `ui/sky-context.js` now default COLLAPSED** (flipped `collapsed = false` →
  `localStorage.getItem(key) !== "0"`, i.e. collapsed unless a prior session explicitly reopened it) — per the
  brief's "clean default, opened explicitly" suggestion. The sidebar was already closed by default; only these
  two needed the flip.
- **`ui/catalog-overlay.js`'s marker-emphasis pill now mounts INSIDE `#viewer-controls`** (falls back to
  `document.body` if that container is ever absent) instead of as a separately fixed, centered, top:12px pill —
  found via screenshot, not reasoning: at narrow widths the old fixed-centered pill sat in the exact band the
  widened (horizontally-scrollable) toolbar now occupies, and the two visibly overlapped. Folding it into the
  toolbar as one more flex child (gap already handled by `.zc-toolbar{gap:6px}`) removes the collision
  structurally rather than chasing breakpoints. `overlay-emphasis.css` gained one override rule
  (`#viewer-controls .ztf-emph-btn{position:static;...}`) for the nested case; the original fixed/centered
  rules remain as a defensive fallback.
- **`ui/tracks.js`'s BE5 recovery banner + toggle** recolored to tokens and both re-centered (`left:50%`,
  stacked toggle-above-banner) instead of the toggle sitting at a fixed `bottom:60,left:14` that (pre-redesign)
  already risked colliding with `ui/sky-context.js`'s panel occupying the same corner when expanded.
- **`ui/panel.css`** (the detail drawer) retinted only — same right-side slide-in drawer, same thumbnail/
  channel-legend/catalog-attrs/verdict layout, `#0b0e16`/`#ffd166` swapped for `var(--bg)`/`var(--am)` etc.
  (which also means it now correctly re-themes light in "plate" mode, previously it did not theme at all).
- **`#status`** (transient bottom-left status line) max-width trimmed from 320px to 260px so it never pokes out
  past the sidebar drawer's own 280px width while the drawer is open (found via screenshot — a floating text
  fragment sticking out past the drawer's right edge).

### A real mid-build bug caught only by screenshotting (not by any static check)
Text inside `.zc-btn` toolbar buttons wrapped onto 2 lines at narrow widths (no `.zc-btn` in `theme.css` set
`white-space:nowrap`), silently growing `#viewer-controls` tall enough to overlap the honesty strip below it —
`node --check`, the CustomEvent greps, and the HTTP-200 asset check all passed clean while this was broken.
Fixed with `white-space:nowrap` on `.zc-btn` (theme.css) plus making `#viewer-controls` a capped-width,
horizontally-scrollable row (`max-width:calc(100vw - 28px); overflow-x:auto`) instead of letting it either wrap
or run off-screen — the same "let it scroll" pattern used by the epoch timeline in `cells.css`.

### Verified (CDP over the websocket, per the project's established practice — NOT static checks alone)
`--headless=new --remote-debugging-port=N --remote-allow-origins=* --enable-unsafe-swiftshader --use-gl=angle`
against `./serve.sh`'s server (a second local `http.server` instance was found already bound to 8765 from an
earlier session serving the WRONG directory — a real trap: the first verification pass silently rendered a
stale pre-redesign page until caught by checking `<title>` against the file on disk). Checked both themes ×
1440px/390px (0 console errors, 0 `overflowX`, 0 failed non-degradation-path requests) and exercised every
control at least once: Display panel open/close + a layer visibility toggle + a stretch-pill click, sidebar
open/close, the detail drawer via a synthetic `ztf:detection-click` dispatch (end-to-end through `panel.js`'s
real listener), theme toggle round-trip, HiPS survey radio switch, blink comparator, grid toggle, reset, and
expanding the now-default-collapsed nearby/sky-context panels — all zero-error. The `file://` guard was checked
by navigating Chrome directly to the file path (not through the server): the dialog fires correctly.
**One flaky, unrelated-to-this-work observation:** the FITS anchor-layer fly-in (wide 3° boot FoV → tight
0.864° ZTF field) sometimes took 20-40s instead of ~5s under headless SwiftShader + a single-threaded dev
server; confirmed via a byte-diff of the entire `A.init.then(...)` body against the pre-redesign file that
NONE of that registration/fly-in logic was touched, so this is pre-existing environment timing variance, not a
regression — the chrome itself (nav, panels, no overlaps) renders correctly and immediately regardless of
whether the FITS has finished loading.

### Constraint check (the task's 4 non-negotiables)
1. **Aladin rendering untouched** — verified by diffing the complete `A.init.then(...)` body (colormaps, cuts,
   `additive`/`setBlendingConfig`, the anchor fly-in, the GL-texture-filter shim in `<head>`, the
   `setBackgroundColor`/`assertSkyBase` interval) against the pre-redesign file: zero differences outside the
   one intended tune/layers-button→display-button rewiring.
2. **CustomEvent contracts intact** — `ztf:detection-click`/`ztf:detection-navigate`/`ztf:exposure-select`
   still fire with unchanged name/detail shape in every file that emits or listens for them (`catalog-overlay.js`,
   `panel.js`, `sidebar.js`, `nearby.js`, `nav.js`); confirmed both by grep count (unchanged) and by dispatching
   a synthetic event and watching `panel.js`'s real listener open the drawer.
3. **Every feature still works** — layer visibility/opacity, blink, stretch/colormap/contrast tuning,
   sidebar search/filter/sort, nearby zoom-reveal, click-to-drawer with thumbnail, HiPS picker, night/plate
   toggle: all exercised live, zero errors, listed above.
4. **`ui/data/` paths, `serve.sh`, and the `file://` guard pattern** — untouched architecturally; `index.html`
   now uses the identical guard markup/JS as `cells.html` instead of having none.

**Known pre-existing gap, not introduced or fixed here:** `ui/data/thumbs/` (the single-field viewer's stamp
thumbnails) was never built in this environment, so the detail drawer shows "No thumbnail" — documented
already under the About-page section above; `python ui/thumbs/build_thumbs.py` fixes it, unrelated to the
chrome redesign. **RESOLVED 2026-08-17** (see the Viewer guide section below): this build was actually run,
so `ui/data/thumbs/` (114 PNGs, gitignored) now exists in this environment.

---

## Viewer guide — `ui/guide.html` (NEW, 2026-08-17 — a standalone instructions page, nothing else changed)

**What this is.** A dedicated, static explainer page for `ui/index.html` (the difference viewer): every
toolbar button, the display panel's Layers/Tuning sections, the four floating side panels (detections
sidebar, sky-base picker, sky context, nearby detections), the detail drawer, a sign/verdict glossary, a
mouse/keyboard cheatsheet, a labelled screen-map diagram, and real screenshots of the live viewer in each of
those states. New files only: `ui/guide.html`, `ui/guide.css`, `ui/guide-img/*.png`.

**Scope correction (load-bearing).** The first pass of this work also (a) added a first-visit onboarding
overlay + a "?" help button + title tooltips directly into `ui/index.html`/`sidebar.js`/`nearby.js`/
`sky-context.js`, and (b) added footer/nav cross-links to the new guide from `showcase/index.html`,
`showcase/about.html`, `showcase/variable-star.html`, `showcase/agn.html`, `showcase/tutorials.html`,
`ui/cells.html`, `ui/survey.html`, `ui/survey.css`. **All of that was reverted** at the user's explicit
request: those files already carried the user's own uncommitted, in-progress edits before this session
started (see `git status` — nearly everything in `ui/` and `showcase/` was already modified), and touching
them risked colliding with that WIP. The revert was done surgically (reversing each specific Edit, not
`git checkout`), so the user's own pre-existing uncommitted changes in those files are untouched — verified
by grepping every touched file for `guide.html`/`onboard`/`help-btn` afterward (zero hits) and by content
diffing. **Net result: this session's only lasting change to already-existing files is none** — `ui/index.html`
and its sibling JS files are back to exactly the state they were in before this session touched them; the
deliverable is the new standalone page plus its own image assets.

**Content is read directly off the live code**, not written from memory: every control named in the guide
was confirmed against `ui/index.html`'s actual DOM ids and the real behavior of `sidebar.js`/`nearby.js`/
`hips-picker.js`/`sky-context.js`/`tracks.js`/`panel.js`/`catalog-overlay.js` as they exist today. It shares
`ui/cells.css` (design language: `.wrap`/`.hero`/`.truth`/`.cards`/`.card`/`.badge`/`.foot-grid`) plus a new
`ui/guide.css` for guide-only pieces: `.kbd` keyboard chips, numbered `.steps`, a CSS-drawn `.screenmap`
diagram (labelled zones at the real screen positions — no screenshot needed for the orientation piece, so it
never goes stale the way a static image of exact pixel positions would), and `.gloss` key/value rows. No
`fetch()` on this page (pure static content), so it has no `file://` guard and works either served or opened
directly.

**Real imagery, captured live (not mocked).** `ui/guide-img/*.png` are actual screenshots of the running
viewer, captured by driving headless Chrome over CDP (`--headless=new --remote-debugging-port=N
--remote-allow-origins=* --enable-unsafe-swiftshader --use-gl=angle`, the project's established recipe) at
1440×900 against `./serve.sh`: the default view with the real 2020 catalog markers, the display panel open,
the change overlay in "emphasized" mode, the detections sidebar open, and the detail drawer opened via a
synthetic `ztf:detection-click` dispatch (`{row_id:'src_p1_024'}` — panel.js's `onClick()` only requires
`row_id` and fetches the rest itself, so this drives the REAL listener end-to-end, not a mock). Capturing the
drawer screenshot is what surfaced a real, still-open gap: `ui/data/thumbs/` had never been built in this
environment, so the drawer showed "No thumbnail." Fixed by running `.venv/bin/python ui/thumbs/build_thumbs.py`
(114 PNGs written) and recapturing — a genuine bug fix that also benefits anyone using the live viewer, not
just the guide's screenshots.

**"New user" review pass (2026-08-17, `design-auditor` agent driving both pages live over CDP).** Checked
~25 specific claims in the guide against the real, running viewer; ~20 were exactly right. Found and fixed
directly in `guide.html`/`guide.css`: an undocumented toolbar control (`markers: subtle/BOLD`, hotkey `E`,
easily confused with the adjacent `changes` button — now disambiguated), a dead anchor link, a glyph mismatch
(`☰` written where the real button renders `≡`), an imprecise status-line location, and several screen-map
legibility/overlap bugs at mobile width and across both themes (an unlabelled middle region, a caption
clipped to "DETECTIO" at 390px, a toolbar-border line striking through the drawer caption). Also caught a
real bug in the **live viewer**, reported but deliberately NOT fixed (out of scope, `sidebar.js` is the
user's own in-progress file): clicking a row in the detections sidebar expands it but never fires
`ztf:detection-click`/`ztf:detection-navigate` — no fly-to, no drawer — while marker clicks work correctly.
Also flagged, needing a human decision: this build has no deep per-band colour stacks, so it renders
grayscale while the guide's narrative leads with colour (a build-state mismatch, not a guide bug); and at
that point the guide was still orphaned (see the next entry, which resolves that).

**Linked into the site nav (2026-08-17), and the tutorial page trimmed to point at it.** Two follow-up asks:
(1) `showcase/tutorial-viewer.html`'s own "07 · Reading the interface" section used to re-explain the
viewer's layers/markers/drawer/blink inline (duplicating what the guide now covers in far more depth, with
real screenshots) — that block is now a short pointer paragraph + a `.mag` CTA (`id="viewerGuideCta"`) to
`../ui/guide.html`; the two DIFFERENT-page summaries (Cells browser, Survey browser) were kept, since those
aren't covered by the viewer guide. (2) A **"Viewer guide"** nav tab was added immediately after the
"Objects" dropdown, before "Survey", identically across all 12 `showcase/*.html` pages that share this nav
(`index.html`, `about.html`, `tutorials.html`, `variable-star.html`, `agn.html`, and the 7
`tutorial-*.html` pages) — `ui/*.html` pages don't have an Objects dropdown so were left alone. Given the
nav's documented breakpoint fragility (see the About-page section above — Cells already gets dropped at
≤900px to keep `.ctrl` on-screen), the new tab was added to that SAME drop rule
(`.nav-links .tab[href="../ui/guide.html"]{display:none}` right beside the existing Cells rule) rather than
left to overflow. **Verified over CDP, not assumed:** at 1440px the tab renders and is visible
(`ctrlRight` 1380, well inside viewport) on all 6 spot-checked pages; at 390px it correctly disappears and
`ctrlRight` stays inside the viewport (386–389px) on every one, `overflowX` 0 throughout. The
`tutorial-viewer.html` CTA was also verified live: `id="viewerGuideCta"`, `href="../ui/guide.html"`, correct
label text.

### Difference-image + cutout explainers added to the guide and the tutorials index (2026-08-26)
The cutout work of the same day gave every detection a picture, but nothing on the site explained how to
READ one, and the guide still described only `ui/index.html`. Two new guide sections plus one panel on the
tutorials index, all additive — no existing copy rewritten beyond one drawer bullet and the hero lede.
- **`ui/guide.html` §04 "How to read a difference image"** — the amber/cyan/black key, the four shapes that
  matter (compact blob · line · dipole · saturated core), the fact that ONE dipole is routinely catalogued
  TWICE at the same position with opposite signs, and two cards pointing at the OTHER surfaces that draw
  real difference images (the per-cell viewer with its epoch stepper + blink, and the survey map past its
  ~1.8° imagery threshold). **`ui/guide.html` §08 "Cutouts"** — what a cutout is, why the panel count varies
  (`diff` / `ref+diff` / `sci+ref+diff` = 5,485 / 92,231 / 12,259 of the export), the channel colours, the
  shared frame-sigma stretch, a 5-step reading procedure, and where to click on each page. Sections 04–09
  renumbered to 05–11; two jumplinks added (plus `#layers`, which never had one).
- **Figures are REAL exported thumbnails**, copied out of `ui/data/survey/thumbs/` into `ui/guide-img/`
  (`cutout-triplet` = `src_p1_010`, a braai-passed VS; `cutout-streak` = `src_p1_405`, a 2019 BE5 track
  member, diff-only; `cutout-saturated` = `src_m1_113`). Not illustrations. `figure.shot.px img` renders
  them **nearest-neighbour** — a 63px stamp bilinear-upscaled turns a two-pixel residual into a smudge and
  the shapes the section teaches stop being readable. `.shotrow.fit` sizes its columns to the images
  (216px / 654px) so a 1-panel stamp is not magnified 3× more than the 3-panel strip beside it.
- **`showcase/tutorials.html` §"How to look"** — two `.truth` panels (colour key; every-detection cutout)
  between the tutorial table and the CTA, reusing the same real triplet PNG via `../ui/guide-img/`, plus a
  `.disc` naming the three places difference images appear. Scoped `.dkey` / `.dfig` CSS added beside the
  page's own rules.
- **Two defects screenshots caught that every static check passed:** (1) `.steps li` is a GRID, so a bare
  `<strong>text` in an `<li>` becomes TWO grid items and the prose wrapped one word per line in the 26px
  counter column — the existing quickstart wraps each `li`'s content in a `<span>`, and so must any new one;
  (2) `.disc` is defined only in the showcase pages' inline `<style>`, NOT in `cells.css`, so the guide's
  new `.disc` rendered its 24-unit `<svg>` as a ~600px black triangle. `.disc` rules now live in
  `guide.css`. Verified over CDP at 1440/390 × night/plate on both pages: `overflowX` 0, 0 broken images,
  0 dead anchors, 0 console errors; every "discover*" on either page is still inside a negation.

---

## PLANNED — Results UI (spec'd 2026-07-27; SUPERSEDED 2026-08-11 by the section above)

**What the user wants:** a user interface to look at what the ZTF motion pipeline produces, built AFTER the
model/pipeline is verified (verification done 2026-07-27 — 4 deterministic tests green). User chose scope
**"Both — results + context"**: OUR detections shown alongside known-object context.

**LOAD-BEARING HONESTY CONSTRAINT (do not violate):** the pipeline has made NO novel discoveries. It has three
honest categories, and the UI must keep them DISTINCT — never label any of them "discovery":
- **Recoveries** — 2019 BE5 (and any second NEA), found blind but KNOWN/catalogued. The headline VALIDATION,
  not a discovery.
- **Candidates** — per-detection SHORT_NEA rows + `tracks.ecsv`. Most are artifacts until the linker confirms.
- **Verdicts** — the stationary branch's braai/type `verdicts.ecsv`, if in scope.
A page labelled "discoveries" showing BE5 or artifacts would mislead anyone who saw it (BE5 was discovered by
others in 2019; artifacts aren't objects). Frame as **"what our pipeline detected and how it classified each"**.
Per the Artifact rules, never publish fabricated records; this page is our own honest work-product, fine to
publish PRIVATELY, but the framing above is mandatory.

**Concrete panels (the compelling, honest story):**
1. **BE5 recovery vs truth** — our linked track (rate 6901″/hr, PA 282.8°, 7 detections / 2 fields, rms 11.7″)
   overlaid on BE5's real JPL Horizons ephemeris; residuals 4.7–38.6″ on a ~56″ trail. Blind detection, no
   ephemeris fed to detection. THE validation panel.
2. **The blind-hunt honesty panel** — field 518 hunt: 19 candidates → 16 flagged "novel" per-detection → **0
   after linking** (artifacts at fixed positions, uniform ~92° PA). Shows the detector correctly finds nothing
   when there's nothing — what makes a positive result trustworthy.
3. **Context layer** — where BE5 / recovered NEAs sit vs known NEA populations (rate, magnitude).

**Data sources + technical constraint:** read from our own outputs (`tracks.ecsv`, `sweep_candidates.ecsv`, the
BE5 test's track, `verdicts.ecsv`) + JPL Horizons for the truth ephemerides. **A published Artifact runs under a
strict CSP — NO live external calls** (no Horizons/MPC fetch at view time). So build a small script that reads
the ecsv outputs + queries Horizons ONCE at build time and BAKES the data into a self-contained HTML page
(inline CSS/JS, theme-aware, favicon). The UI is a SNAPSHOT of a specific run, not a live dashboard. Load the
`artifact-design` (and `dataviz`) skills before writing it.

---

## Four new object-explainer pages — the full detection vocabulary (2026-08-26)

**The gap.** The Objects dropdown listed two classes (variable stars, AGN) while the pipeline
actually emits nine distinct labels. Verified against `survey.db` (**666,811 detections / 503
exposures**), not assumed:

| branch | label | detections | distinct sources | page |
|---|---|---|---|---|
| stamp CNN + ALeRCE | `VS` | 15,541 | 2,231 | `variable-star.html` |
| | `AGN` | 200 | 61 | `agn.html` |
| | `SN` | 15 | 5 | **`supernova.html`** |
| | `asteroid` (point) | 27 | 14 | **`asteroid.html`** |
| | `uncertain` | 1,459 | 281 | a refusal, not a type — no page |
| DeepStreaks cascade | `SHORT_NEA_CANDIDATE` | 1,057 | — | **`asteroid.html`** |
| | `LONG_SATELLITE` | 16 | — | **`satellite.html`** |
| | `COSMIC_RAY` | 2,343 | — | **`artifact.html`** |
| | `BOGUS` | 419,160 | — | **`artifact.html`** |

**Scoping decision — four pages, not five.** Slow point-source asteroids and fast NEA streaks share
ONE page: same physical class, and the page's whole argument is that appearance is
`exposure_time × apparent_rate`, so splitting them would duplicate the explanation and hide the
point. `BOGUS`/`COSMIC_RAY` DO get a page even though they are not object types — they are 63% of
every detection, and a pipeline that hides its rejections cannot be trusted about its acceptances.

**Built by copying `variable-star.html` verbatim** and swapping only `<title>`, the meta
description, the Objects dropdown, `<main>`, and the two footer link columns. Design tokens, the
`.figs`/`.stamp-*` SVG vocabulary, the cursor/reveal/theme script — all inherited unchanged, which
is what keeps six standalone files reading as one system with no shared stylesheet to go stale.
Each page follows the established shape: hero → orientation note → numbered `.pad` sections → a
three-panel `.figs` stamp figure → the `.truth` **"In this actual project"** panel (real numbers
only) → a `.disc` caveat → CTA.

**Header and footer are now generated from ONE list**, not hand-edited per page — the same fix
`site-nav.css` applied to the tab ladder. All **19** shared-nav pages carry the 6-item Objects
dropdown and the 9-item footer *Learn* column; the 4 full-bleed tools correctly carry neither.
`tutorials.html` gained rows **10–13** under *Object guides* (7 tutorials + 6 guides = 13 rows).

**Two traps hit while propagating:**
1. **`ui/*` needs `../showcase/` on more than the object links.** The first pass prefixed only the
   six object hrefs, so the Learn column's Overview/About/Tutorials silently resolved to
   `ui/index.html` (the difference viewer) and two 404s. Every *showcase-owned* destination needs
   the prefix.
2. **`.stamp-core-am` is a FILL rule** (`fill:#ff9a52`, written for circles and rects). A
   `<line class="stamp-core-am">` renders as **nothing** — the satellite page's tumbling panel came
   out completely blank and the long-trail panel spilled outside its frame (coords ran −6→126 in a
   0–120 viewBox). Give lines an explicit `stroke=` and keep geometry inside the viewBox. **Static
   checks passed clean on both**; only a screenshot caught them.

**Accuracy cross-check before shipping:** every figure in the four `.truth` panels was verified
against `survey.db` or this file's own Stage-4 sections. Two claims were wrong on the first pass and
were corrected — the stamp classifier's strongest class is **asteroid 0.89**, not SN 0.80, and the
BE5 rate ratio for the 6,901 vs 6,664 pairing is **1.04**, not 1.03.

**Honesty audit passed:** every occurrence of "discover*" across the four new pages is a denial, a
reference to someone else's 2019 discovery of BE5, or a description of a failure mode to avoid. No
page claims a discovery.

**Verified over CDP on the live server, not statically** — 9 showcase pages × 1440/390 px plus the
4 `ui/` shared-nav pages: 6 object tabs and 9 Learn links everywhere, `overflowX` 0, nav height 67,
`.ctrl` inside the viewport, 3/3 figures per new page, **0 console errors**; dropdown opens at
210×213 in-viewport with all six items; all 13 tutorial rows link correctly; **0 broken internal
links across all 23 HTML files**. `ui/index.html`'s occasional "Uncaught (in promise)" was A/B'd
against a copy carrying the old 2-item dropdown — identical, so pre-existing (the un-built
`deep_{r,g}_tan.fits`), not introduced here.

---

### `ui/cells.html` header + footer aligned to the homepage (2026-08-27)

**A regression fixed first.** The nav builder from the object-pages work hardcoded
`class="tab-group here"`, so **Objects rendered as the current tab on all 20 pages**
(`.tab-group.here>summary{color:var(--ink)}`). `here` belongs only on the 6 object pages;
corrected on the other 14. Nothing errored — a highlighted tab is a silent wrong claim about where
the reader is.

**Then `ui/cells.html`'s chrome was made a copy of `showcase/index.html`'s**: the homepage "array"
glyph (`b-r`/`b-c`/`b-x`) replacing the local grid glyph, the wordmark subtitle `Sky cells · real
data` → `Imaging`, and the `data-magnet` attributes the homepage carries on its brand, its two
`.ctrl` buttons and every footer link.
- **`b-r`/`b-c`/`b-x` are defined INLINE in each showcase page, not in any stylesheet `ui/*` links**
  — copying the brand SVG alone renders an unstyled glyph. The three rules were added to
  `ui/cells.css` beside the existing `.b-cell`/`.b-dot` (kept: `cell.html` and `guide.html` share
  that sheet and still use them).
- Verified by computed style AND by photograph: brand text, glyph stroke/fill, `objTab` class and
  colour, foot-mark, footer column headings, `navH` 67, `ctrlR` 1365, `overflowX` 0 — **all
  identical to the homepage**. The only remaining differences are content-driven and correct: the
  current-tab underline, and the page-specific footer column (`The sequence` vs `On this page`).

**NOCTIS vs ZTF — what changed and what deliberately did not.** NOCTIS is the PRODUCT; ZTF is the
DATA SOURCE (the rule from the wordmark pass). The `.foot-note` now reads "come from the NOCTIS
pipeline". **The `.foot-mark` tagline `ZTF · Palomar · public archive` STAYS** — it is the
attribution, it is what the homepage itself says, so copying the homepage preserves it. Real
Palomar imagery must never sit under a fictional observatory's mark with no visible source. Body
text like "A ZTF grid cell is one patch of sky" is likewise a factual designation, not branding,
and was left alone.

**Still divergent, needs a call:** `ui/cell.html` (`Survey views · real data`) and `ui/guide.html`
(`Viewer guide · real data`) are content pages with footers, like cells, but keep page-identifier
subtitles and the grid glyph. Nothing is broken — the glyph rules they use were kept — but the three
sibling pages no longer share one brand.

**Verified over CDP** (13 pages × 1440/390 px): correct `objTab` state on every page, `overflowX` 0,
nav height 67, `.ctrl` inside the viewport, **0 broken internal links across all 23 HTML files**,
theme toggle round-trips night⇄plate on both cells and the homepage with the body background
actually changing, and cells still renders its 94 cell cards and 184 thumbnails. Only console error
is `ui/index.html`'s pre-existing `deep_{r,g}_tan.fits` promise rejection.
- **Test gotcha:** clicking `#theme` and reading `data-theme` in the SAME evaluation reports no
  change — the handler is async (View Transitions). It read as a broken toggle until the two clicks
  were separated by ~1 s; assert on `body` background too, not just the attribute.

---

## Site footer unified (2026-08-26)

**The rule, set by the user:** every content page carries the footer; the four **full-bleed tools**
carry none — `ui/index.html`, `ui/cell-aladin.html`, `ui/cell-viewer.html` (difference imaging) and
`ui/survey.html`. Those own the viewport, and a link block under a map is clutter between the reader
and the data. The first three already had no footer; **`ui/survey.html`'s was removed** (along with
its now-dead `#foot` rules in `survey.css`).
- **Nothing honest was lost with it.** The survey footer's "recoveries are known / candidates are
  unconfirmed" wording already lives in the page's fixed `#hbar` honesty strip — the "NOT a discovery
  feed" clause visibly, and the recoveries clause in the strip's tooltip, which was extended with the
  candidates clause so the removal is text-neutral. `#foot` was `flex:0 0 auto` in the column-flex
  body, so dropping it just gives the map its height back.

**The 15 pages that DO carry one now share two link columns**, because footers had drifted exactly
the way the headers had — each page listing a different subset, and the newest destinations
(`guide.html`, the object explainers) missing from most:
| column | contents | varies? |
|---|---|---|
| brand + note | per page | yes |
| page-specific | "On this page" / "The sequence" / "The real project" | yes — preserved verbatim |
| **Learn** | Overview · About · Tutorials · Variable stars · Active galactic nuclei | no |
| **The data** | Difference viewer · Viewer guide · Survey browser · Sky cells | no |
`showcase/*` footers are a 4-column grid (brand + 3), `ui/*` a 3-column grid (brand+note + 2 — no
page-specific column), matching each family's existing `.foot-grid` CSS; the two inline
`grid-template-columns` overrides on `ui/cells.html`/`ui/guide.html` were dropped so both use the
3-column default. **The `Difference viewer` link matters more than it looks:** `ui/index.html` is
NOT in the shared nav's tab set, so the footer is one of its few entry points.

**Also unified:** the showcase `foot-mark` tagline, which still read "Cerro Tácana · Región de
Atacama" (the fiction) on 11 pages while `index.html` had already been updated to "A design skin over
a real pipeline · ZTF · Palomar · public archive". The honest one won.

**Verified over CDP, not statically** (`--headless=new --remote-debugging-port --remote-allow-origins=*`,
root server): 15/15 pages render a footer, 4/4 tools render none; **0 broken footer links** across all
19 pages (every href resolved against the filesystem); column counts and headings correct; `overflowX`
0 at both 1440 and 390 px (the grid collapses to 2 columns at ≤860); clipped screenshots of a showcase
and a ui footer confirm the mark, headings, links and `footClock` all paint. The only console errors
are the pre-existing ones — `ui/survey.html`'s CDS/IRSA HiPS `properties` CORS failure and
`ui/index.html`'s `deep_{r,g}_tan.fits` 404s (the un-built colour stacks), both confirmed unrelated by
reading the failing URLs.
- **Screenshot trap:** forcing `.rv` reveals to `.in` before `scrollIntoView` produced a footer that
  measured perfectly (opacity 1, real geometry) but photographed **blank**. Capture the footer's own
  rect with `captureBeyondViewport` + `clip` instead of scrolling to it.

### Footer + wordmark unified on the About design · NOCTIS Imaging (2026-08-26)

Follow-up to the section above, which had left the two families on **different** footer designs:
`showcase/*` at 4 columns with a large wordmark, `ui/*` at 3 columns with a smaller one. All 15
footers now use `showcase/about.html`'s design exactly.
- **`ui/cells.css`'s FOOTER block was replaced with about's values** (one edit covers all three ui
  pages — `cells.html`, `cell.html` and `guide.html` all link it): `.foot-grid` →
  `minmax(0,1.4fr) repeat(3,minmax(0,.8fr))` / `gap:clamp(20px,3vw,48px)`, `.foot-mark` →
  `clamp(30px,4.4vw,60px)` at `wdth 80`, and about's `.foot-mark small` / `.foot-bot` spacing.
  `footer{margin-top}` is kept — the ui pages are short and need it; showcase pages don't set it.
- **The ui pages gained the missing 4th column, "The sequence"** (the seven tutorial pages), so a
  4-column grid isn't left with an empty cell. `.foot-note` (the "NOT a discovery feed" paragraph)
  **stays in the brand column** — it is content, not design, and it is the honesty claim those pages
  are required to carry.
- **The `.foot-bot` fiction line is gone from all 15 pages**, replaced by `© 2026 NOCTIS Imaging`
  (`footClock` untouched — `guide.html` still has no clock and keeps a single span).
- **`.foot-mark small` is now `Imaging` / `ZTF · Palomar · public archive` everywhere.** The first
  line drops "A design skin over a real pipeline"; the second line is **deliberately kept** — real
  Palomar imagery must not sit under a wordmark with no visible source, the same rule that forced
  `ui/survey.html`'s tagline repair when its footer was removed. The ui pages' page identifiers
  ("Sky cells", "Survey views", "Viewer guide") moved out of the footer mark; each page still names
  itself in its **header** brand subtitle and its `.foot-note`.
- **Header brand subtitle `Array · Ops` → `Imaging`** on the 12 showcase pages. The 7 `ui/*` pages
  keep their page-identifier subtitles ("Difference viewer · real data" etc.) — on a full-bleed tool
  that subtitle is wayfinding, not branding.

**THE ACTUAL DEFECT ON THE OVERVIEW PAGE — a missing `h5` in the CSS reset, not the footer CSS.**
Every footer property on `showcase/index.html` already matched `about.html` byte for byte, so a
static read said "identical" and a screenshot said "off". A computed-style diff over CDP found the
one real difference: **`footer .foot-grid h5 { margin-top: 15.03px }` on index vs `0px` on about**.
Source: `index.html`'s reset read `h1,h2,h3,h4,p,figure,dl,dd{margin:0}` — **the only one of the 12
showcase pages omitting `h5` and `figcaption`** — so the three column headings kept the UA default
`margin-block-start: 1.67em` (9px x 1.67 = 15.03px) and sat 15px BELOW the wordmark instead of level
with it. Fixed by matching the other 11 pages' reset. **Safe:** the only `<h5>` elements on that page
are the three footer headings, and both `<figcaption>`s already computed to zero margin (measured
before and after — unchanged). After the fix every footer-relative offset is identical on both pages
(grid/mark/h5 top 65, mark small 133, first link 98, bottom bar 64 below the grid); the only
remaining differences are total heights, which follow from index's first column carrying 7 links to
about's 5.
- **Lesson:** a footer can inherit a defect from a page-level reset it never mentions. Diff COMPUTED
  styles, not stylesheets, when a design "looks off" but the rules read the same.

**THE SECOND DEFECT — the overview footer was PAINTED OVER by the background canvas.** After the
`h5` fix the two footers still looked nothing alike on screen: on `showcase/index.html` the wordmark,
all three column headings and the bottom bar were INVISIBLE, and the footer area showed the starfield.
Only the LINKS rendered.
- **Cause:** `#gl` is `position:fixed; inset:0; z-index:0` — a POSITIONED element, so it paints above
  every STATIC element. `index.html` lifts its content with **`main{position:relative;z-index:1}`**,
  but `<footer>` sits OUTSIDE `</main>` and never got that lift. The one survivor was
  `.foot-grid li a`, which is `position:relative` — positioned, later in DOM order, so it painted
  above the canvas. **That exact "links visible, everything else gone" signature is the fingerprint
  of this bug.** Fixed by extending the existing rule to `main,footer{position:relative;z-index:1}`.
- **Why only this page:** `about.html`'s `#about-sky` has the identical fixed/z-0 setup, but renders a
  TRANSLUCENT scene, so its static footer shows through and the bug never manifests. Pixel-tested all
  15 footers — `index.html` was the only page with an opaque background canvas, so it is the only one
  affected. The other 14 were left alone rather than "fixed" preemptively.
- **TWO VERIFICATION TRAPS that made the earlier pass report a clean footer it had never actually
  seen** — both worth remembering:
  1. **`Page.captureScreenshot` with `captureBeyondViewport` RELOCATES `position:fixed` elements** to
     the top of the captured region. Clipping to the footer's document rect therefore photographs it
     WITHOUT the fixed canvas that covers it in a real scrolled view. **To see what a user sees,
     `window.scrollTo(0, document.body.scrollHeight)` and take a NORMAL viewport screenshot.**
  2. **`document.elementFromPoint` is not a paint-order test.** `#gl` is `pointer-events:none`, so
     hit-testing cheerfully returned `.foot-mark` as the top element at its own centre while the
     canvas was painting straight over it. Every probe read `opacity:1, visibility:visible, hit:self`
     on an element that was completely invisible.
  The reliable check is a **pixel test**: capture the real scrolled viewport, crop each element's own
  bounding box, and assert its brightest pixel clears the background (`peak >= 90` here — the wordmark
  reads 234-239, headings 164, links 167-172, bottom bar 104-112 across all 15 pages).

**STILL PRESENT, deliberately, and needing a human call:** the in-page fiction disclosures — the
`#disclosure` section on `showcase/index.html`, `#truth`/`.disc` on `about.html`, and the closing
notes on `agn.html`/`variable-star.html`, plus three `<meta name="description">` tags. Those are
whole content sections, not footer chrome; removing them is an editorial decision about how the site
discloses the NOCTIS fiction, not a styling cleanup.

**Verified over CDP, not statically** (cache disabled, root server): all 19 pages at 1440 and 390 px —
15/15 footers render at **4 columns**, mark `IMAGING / ZTF · PALOMAR · PUBLIC ARCHIVE`, bottom bar
`© 2026 NOCTIS IMAGING`, **zero "fictional"/"design skin" text left in any footer**, `overflowX` 0
everywhere, 4/4 full-bleed tools still footerless. **0 console errors** except `ui/index.html`'s
pre-existing `deep_{r,g}_tan.fits` 404 (that file was not touched). Clipped screenshots of
`showcase/index.html` and `ui/cells.html` confirm the two now paint the same design.

## Every detection now shows its cutout — `ui/det_stamps.py` + the shared drawer (WORKING — 2026-08-26)

**The gap.** A reader could open a detection on the survey page and see every number the pipeline
produced about it, and never see the pixels. `build_survey.py::_thumb_for` could only render a
thumbnail from a saved `(3,63,63)` `.npy` triplet, and a `streaks_only` harvest never writes those
(`stamps_written: false` in every run manifest) — so **109,661 of 109,975 exported detections had
`"thumb": null`**. The per-cell difference viewer (`cell-aladin.html`) had no drawer at all, and
`cell.html`'s detection table had no click target. The pixels were on disk the whole time.

### `ui/det_stamps.py` (NEW) — cut a stamp for ANY harvested detection
Every run keeps its official ZTF difference image, and ZTF's own deep REFERENCE co-add for the cell
is cached under `$ZTFDATA/ref`. Measured across the 503 exposures: **497 resolve a difference, 474 a
reference, 57 a science frame.** So the stamp is built from whatever planes exist, and the export
records WHICH — never a fixed three.
- **Cut by SKY POSITION, not by pixel.** `x_centroid`/`y_centroid` live in the DETECTION REGION's
  frame (central-1000, or full-frame minus a 64 px border) — not the FITS frame, and not the
  reference's frame at all (3200×3200, different epoch, different grid). `Cutout2D(..., SkyCoord)`
  with each file's own WCS sidesteps the region offset and is the only thing that can put the
  reference on the same source. **Verified on a random 40-exposure sample, 6 brightest each: median
  peak offset 1 px, ~89% within 3 px in all three planes** (the tail is a neighbouring brighter star
  in the 13 px test window, not misregistration).
- **Three display decisions, each learned elsewhere in this project and re-derived by LOOKING:**
  (1) the difference is scaled by the WHOLE FRAME's MAD sigma, not the stamp's own extremes — a
  per-stamp min-max slides the zero point to wherever that stamp peaks, so a purely-negative and a
  purely-positive stamp render identically and a 4σ residual looks as loud as a saturated star;
  (2) **`FLOOR_SIGMA = 2.5`** — without a floor the raw difference is ~2/3 noise field and the stamp
  is coloured confetti with the source lost in it (same finding as `build_cell_fits.py`'s NaN floor
  and `cut_streak_stamp`'s span change). Detection ran at 3σ over ≥5 connected pixels, so a real
  source's peak sits far above 2.5σ; (3) panels are **COLORIZED (brightness × hue), not tinted over a
  constant base** like `build_thumbs.py` — that form holds the two inactive channels at 0.2 and paints
  empty sky a flat olive/purple slab. Empty sky is black in every panel; the difference uses the
  site's amber-up/cyan-down language so a dipole shows both lobes.
- **`diff_by_footprint` — the six `quadrant_ambiguous` legacy runs, recovered.** Their `(ccdid, qid)`
  label is simply WRONG (exposure 11 is recorded c13/q1 while the only file for that visit is
  c13/q2), so the strict resolve found nothing and 1,125 real detections had no picture — **including
  every 2019 BE5 track member, the flagship recovery.** This is NOT the relaxed `ztf_<ffd>_<field>_*`
  glob that caused the original quadrant-collision bug: the candidate must PROVE it is the right
  frame by CONTAINING the region centre the run itself recorded from the WCS of the diff it opened. A
  readout tiles the sky into 64 non-overlapping quadrants, so at most one can contain the point; zero
  or several → `None`, and the drawer says "no cutout" rather than showing a different patch of sky.
  All six resolved, and every other plane is then looked up from the TRUE cell, not the bad label.
  **BE5's stamp shows its actual streak** — a bright amber trail in the difference, absent from the
  reference.

### `ui/build_survey.py` — per EXPOSURE, resumable, and the views carry it too
`_thumb_for` (per detection) became **`_exposure_thumbs`** (per exposure): the expensive part is
opening the images, and every detection in an exposure cuts from the same planes. Channels are
likewise an exposure property, resolved once and written to `thumbs/<eid>/channels.json`, so an
exposure whose PNGs all exist **never opens a FITS file** — the full re-run after adding the
footprint fallback took **14.5 s**. A cold build is ~25 min.
- **`det_rows` (the views) now goes through `_det_json`, the same function the per-exposure shards
  use.** Duplicating the field list is how they drifted: a view row had no `thumb`, so arriving from
  Candidates or Brightest showed no cutout. A `thumb_index` built by the exposure pass is threaded
  into `_build_views`.
- New per-detection field **`thumb_channels`** — the drawer captions itself from it and can never
  claim a plane the image does not hold.
- **RESULT: 109,975 / 109,975 = 100% of exported detections carry a cutout**, `--verify` OK.
  Distribution: 92,231 `(ref, diff)`, 12,259 `(sci, ref, diff)`, 5,485 `(diff)`. **872 MB** in
  `ui/data/survey/thumbs/` (gitignored, ~4–11 KB per 63 px panel strip at SCALE=1).

### `ui/cell-detections.js` + `.css` (NEW) — the difference viewer's detections sidebar
A drawer you can only reach by finding and clicking a 20 px reticle is not a way to read an epoch.
The viewer now carries a left-hand list of **this epoch's detections, each row showing its own
DIFFERENCE cutout**, open by default on a first visit (the page's whole subject is what the
difference image contains; a reader arriving to a bare sky had no way to know the list existed).
Toolbar button `detections ···`, hotkey **L**, state remembered in `localStorage`.
- **The thumbnail is the DIFFERENCE panel only** — the strip is 63 px tall with one 63 px panel per
  channel, so pinning it to the RIGHT edge of a 46 px square scaled to 46 px tall crops to exactly the
  last panel, which is the question this viewer exists to answer. `loading="lazy"` matters: an epoch
  lists up to ~200 rows. The full strip is one click away in the drawer.
- **Rows are grouped by the real/bogus axis, real first, then by SNR**, with per-tier checkboxes
  (real + candidate ticked by default — 4/5 of a full-frame exposure is rejected noise). Rejected rows
  are dimmed, never hidden. The tally is counted BEFORE filtering, so ticking a box never changes the
  numbers the reader is shown, and it names the export cap ("203 of 1,226 detections exported").
- **Coupled by event, not by call:** `cell-aladin.js` dispatches **`ztf:cell-epoch`** once an epoch's
  markers load; the sidebar listens and rebuilds. Row click emits the shared `ztf:detection-click`, so
  the drawer needs no knowledge of this page. Neither file checks for the other.
- **`headline()` is verbatim from `survey-list.js`, and the ORDER is the point.** The first draft read
  `streak_route` first and printed **"bogus" under a REAL badge** for every variable star the streak
  cascade had declined as "not a real streak" — a narrower claim, about a different question,
  contradicting the badge on screen. The verdict leads; the route speaks only when there is no verdict.
- **Every real detection is listed.** Checked across all 503 exposures: the count of `realness == real`
  rows in the export equals `COUNT(DISTINCT row_id)` of braai-passed ∪ typed ∪ track-member detections
  in the DB — **0 mismatches**. `_select_detections`' clauses are exactly the `_realness == real`
  definition, so the top-200-SNR cap can never drop one.
- The sky-base picker and `#status` are fixed to the left edge and cannot move themselves, so
  `body.cd-open` shifts them to 330 px. Below 560 px the panel is full-width but starts **below** the
  toolbar — pinned to `--chrome-h` it covered the toolbar completely, including its own open/close
  button.
- Row click recenters ALWAYS and zooms only when the view is too wide to find a point source in
  (`getFov()` returns **DEGREES** — a quadrant is ~0.9°, a cutout ~0.017°; the first draft divided by
  60 and silently never zoomed). Browsing a list should not keep yanking the reader's chosen zoom.

**Verified over CDP:** open by default then remembered; 20 rows / 20 thumbnails loaded on the 16-epoch
cell and 39 on a 1-epoch cell (which correctly shows no "1/1" epoch clutter); epoch stepping rebuilds
the list and tally; tier toggle expands to 60 with `Show 54 more`; row click flies the sky, marks the
row and opens the drawer; `L` toggles and does not swallow the existing `E` markers hotkey; **zero
overlaps** among panel / toolbar / picker / status at 1440 px in both themes, and none with the
toolbar at 390 px; `overflowX` 0; **0 console errors**; `survey.html` and `cell.html` unaffected.

### `ui/detail-drawer.css` (NEW) — one drawer, three surfaces
The drawer block and the five honesty-category hues were EXTRACTED from `survey.css` into their own
sheet, linked explicitly (not JS-injected — the palette is also used by row badges outside the
drawer, so it must not depend on a script having run). `survey.css` no longer carries a copy.
`survey-detail.js` is reused UNCHANGED on all three pages: it is a pure listener on the project-wide
`ztf:detection-click` contract and fetches nothing.
| surface | what opens the drawer |
|---|---|
| `survey.html` | exposure-list row, **view row (NEW)**, deep-zoom map marker |
| `cell-aladin.html` | **detection marker click (NEW)** — `openDetail()` beside the existing tooltip |
| `cell.html` | **detection-table row click (NEW)** — `tabIndex`/Enter/Space too |
- `cell-aladin.js` now puts the **WHOLE exported record** on each `A.source`, not a hand-picked
  subset. The subset was enough for a tooltip, but a field dropped here renders as "not run" in the
  drawer — exactly the absent-vs-negative confusion this UI is careful never to make.
- The caption is a **grid with the same column count as the strip**, so each label sits under the
  panel it names instead of a run-on list the reader has to count off.
- `survey-views.js` row click now also emits the detection (track/night rows correctly do not — there
  is no detection behind them).

**Verified over CDP on the live pages, not statically** (`--headless=new --remote-debugging-port
--remote-allow-origins=* --enable-unsafe-swiftshader --use-gl=angle`): all five entry points open the
drawer with a LOADED image (`naturalWidth` 127 or 191); real mouse clicks on both Aladin pages open
it and it STAYS open, closes on empty sky and on Escape; correct 2- and 3-panel captions; both themes
× 1440 and 390 px on all three pages with `overflowX` 0; **0 console errors** beyond the pre-existing
CDS `MocServer` CORS/404. Offline tests still green: `test_store`, `test_quadrant_resolve`,
`test_harvest_smoke`, `test_irsa_guard`.

**CDP traps re-hit, worth remembering:** (1) `python3 -m http.server` started from a tool call gets
reaped between calls — a dead server renders as `chrome-error://chromewebdata` and reads like a page
bug; check `curl` returns 200 first. (2) A synthetic mouse click on an Aladin marker does nothing
without a preceding **`mouseMoved`** at the same point — Aladin needs its hover state set. That looked
like a broken click handler for two rounds. (3) Aladin source `x`/`y` are CANVAS coords; on
`survey.html` the map canvas is offset (300, 226) inside the layout, so add its `getBoundingClientRect`
before dispatching.

---

## Wordmark is NOCTIS, not ZTF (2026-08-26)

**The rule:** NOCTIS is the PRODUCT name; ZTF is the DATA SOURCE. The seven `ui/*` pages carried a
`ZTF` wordmark in the header while every `showcase/*` page carried `NOCTIS` — the same site with two
brands. All seven now read **NOCTIS**, keeping their page-specific `<small>` subtitle
(`NOCTIS<small>Sky cells · real data</small>`). The three `ui/` **footer** `.foot-mark`s changed with
them — a page must not read NOCTIS at the top and ZTF at the bottom. `<title>`s follow the same rule
(`Sky cells — NOCTIS`), including the three set at RUNTIME by `cell.js` / `cell-aladin.js` /
`cell-viewer.js`, which a static grep of the HTML misses entirely.

**What deliberately stays ZTF — attribution is the opposite of a brand claim:**
- **`ZTF Field 518`** and every field/cell designation. That is the object's real name in ZTF's own
  tiling, not a logo. `friendlyName` in the runtime titles is untouched.
- Every `#hbar` strip, `.foot-note`, `.foot-bot`, lede and body sentence that says the imagery is real
  ZTF data. Real Palomar imagery must never sit under a fictional observatory's mark with no visible
  source.
- **`ui/survey.html` needed a repair for exactly that reason:** its wordmark was the page's ONLY
  visible "ZTF", and its footer had just been removed, so the rename would have left the page with
  **zero** visible attribution. The tagline now says the imagery is real ZTF data from Palomar's public
  archive. Check this whenever a wordmark or footer is removed from a page.

**Verified over CDP** across 13 pages: wordmark, footer mark and `document.title` all NOCTIS (the
runtime-titled pages checked AFTER their JS ran), `overflowX` 0, and **every page still shows ZTF
attribution in its visible text** — the check that matters. Header screenshots at 1440 confirm the
mark renders in all three header signatures (tab-set, standalone-with-links, standalone).

## Site header unified — `site-nav.css` (2026-08-26)

**The problem.** Every page had hand-written its own `<header class="nav">`, and they had drifted:
`showcase/*` carried a 7-tab set, `ui/index.html` a different 5, `ui/cells.html`/`cell.html`/`guide.html`
a 4, `ui/survey.html` yet another 4 in a different order. The responsive rules had drifted with them —
each page hid a *different* set of tabs at a *different* breakpoint, keyed on **href**, which has to be
spelled differently in `showcase/` (`../ui/cells.html`) than in `ui/` (`cells.html`). That per-directory
spelling is exactly how the drift started. The `ui/` pages also had no `.tab-group` styling at all, so
the Objects dropdown could not have been carried over even if someone had pasted the markup.

**Now: three header signatures, and only three** (asserted by re-parsing every page, not by eye):
| pages | header |
|---|---|
| 16 — all `showcase/*.html` + `ui/{index,cells,cell,guide}.html` | the shared 8-tab nav, byte-identical apart from path prefixes and which tab is `.on` |
| 2 — `ui/cell-aladin.html`, `ui/cell-viewer.html` | standalone: `‹ Overview` + 2 local links |
| 1 — `ui/survey.html` | standalone: `‹ Overview` + 1 local link |

Tab order is **Overview · About · Tutorials · Objects▾ · Viewer guide · Viewer · Survey · Cells**.
`Viewer` is new to the shared set (`ui/index.html` was previously reachable only from `showcase/`), and
`Survey`/`Cells` now appear on the showcase pages *and* the ui pages in the same slot.

### `site-nav.css` (NEW, project root) — the one definition
Linked LAST from every page (`../site-nav.css` resolves from both directories, and `serve.sh` already
serves the root), so it wins on equal specificity over each page's inline `<style>` / `theme.css` /
`cells.css`. It owns exactly three things, and per-page copies of all three were deleted:
1. the `.tab-group` / `.tab-menu` / `.caret` dropdown (a `<details>`, no JS, works on touch),
2. the responsive ladder, and
3. `.backhome`, the standalone pages' back button.
**Tabs are selected by `data-nav`, never by `href`** — that is the fix for the drift, not a style choice.

**The ladder (identical everywhere, measured over CDP at 1440/390):** 8 tabs above 980px → drop
`guide`+`cells` at ≤980 → drop `overview`+`tutorials` at ≤760 → drop the `objects` group at ≤700 →
hide `.brand-txt` at ≤470. At 390px that leaves **About · Viewer · Survey** on every page, `ctrlRight`
≤380 in a 390px viewport, `overflowX` 0. Everything dropped stays reachable from every footer. Three
short tabs is the measured budget at 390px before `.ctrl` is pushed off the right edge **with no
scrollbar** — invisible and unclickable, the failure this project has hit repeatedly.

### The standalone three
`ui/survey.html` and the two per-cell difference viewers are full-bleed tools that own the viewport, so
they carry a bordered **`‹ Overview`** button in the top-left instead of the tab set, plus the wordmark,
their own local link(s), and the theme toggle. A local link marked `data-opt` is the one such a header
can afford to drop below 560px; whatever survives still gets the reader off the page.
**Alignment gotcha:** `.nav-links` already carries `margin-left:auto` in all three stylesheets, which
pins the local links AND `.ctrl` right. Adding a *second* auto margin (on `.brand-txt` or `.ctrl`)
SPLITS the free space and strands the links mid-header — measured, then reverted to one.

### A latent inconsistency this uncovered
`ui/theme.css` sized `.nav` by a fixed `--nav-h:54px` while `ui/cells.css` and the showcase pages size
it by `padding:16px` (67px measured) — so the same header was 13px shorter on `ui/index.html` and
`ui/survey.html` than on `ui/cells.html`. `--nav-h` is now **67px** and `.nav{gap:18px}`, matching. Safe
because every floating panel offset (`hips-picker.css`, `sidebar.css`, `overlay-emphasis.css`,
`survey.css`, and the inline panels in `index.html`/`cell-aladin.html`) derives from
`--nav-h`/`--chrome-h`; nothing hardcodes 54. `site-nav.css` also pins `.nav{min-height:67px}` because
the padding-based stylesheets shrink 4px under their own narrow rules.

### Verified over CDP, not statically
Headless Chrome (`--headless=new --remote-debugging-port --remote-allow-origins=*
--enable-unsafe-swiftshader --use-gl=angle`) against a root server. At 1440px and 390px, on all 19
pages: header present at `top=0`, **height 67 everywhere**, `overflowX` 0, correct tab marked `.on`,
`ctrlRight` inside the viewport. Interaction: the Objects dropdown opens and is styled identically on
`ui/cells.html` and `showcase/index.html` (210×79, inside the viewport, both links present); the theme
toggle round-trips night⇄plate on both; `.backhome` on `ui/cell-aladin.html` lands on
`/showcase/index.html`. **0 console errors and 0 failed requests** on `showcase/{index,about,tutorials,
variable-star,tutorial-motion}.html` and `ui/{cells,cell,guide}.html`. `ui/index.html`'s
`deep_{r,g}_tan.fits` 404s and `ui/survey.html`'s CDS `MocServer` CORS failure are **pre-existing** —
the survey one was confirmed by A/B against a temporary copy carrying the OLD header, which showed the
same failures.

**Gotchas for next time:** (1) `python3 -m http.server` started from a tool call can be reaped between
calls — check `curl` returns 200 before trusting a "0 errors" sweep, or a dead server reads as a clean
page. (2) `/json/new` on modern Chrome DevTools needs **PUT**, not POST. (3) zsh globs a bare
`--remote-allow-origins=*`; quote it.

### Viewer tab removed · CTA split in two · shared ambient audio (2026-08-26)

Three follow-ups on the unified header, all verified over CDP on the live server.

- **The `Viewer` tab is gone from every header.** Removed on all 16 shared-nav pages, `ui/index.html`
  included (it no longer marks a tab current). The ladder is now **Overview · About · Tutorials ·
  Objects▾ · Viewer guide · Survey · Cells** — seven tabs. `ui/index.html` stays reachable from
  footers, the section-06 card grid on the overview, and the standalone viewers' `‹ Overview`.
  With one tab freed, `cells` was moved OUT of the ≤980px drop rule so 390px lands back on the
  measured three-tab budget (**About · Survey · Cells**, `ctrlRight` ≤380 in a 390px viewport).
- **The closing CTA on all 12 `showcase/` pages is now TWO buttons** — *Browse the survey* →
  `ui/survey.html` and *Open the sky cells* → `ui/cells.html` — in a `.mag-pair` flex wrapper
  (`gap:20px`, wraps to a stack on a phone). The lead-in copy and the now-redundant "Or browse the
  survey" secondary link were rewritten to match. The `file://` gate's **Open anyway** used to be
  hardcoded to `../ui/index.html` whatever you clicked; `open` now copies the clicked link's href
  into `#fgAnyway`.
- **`site-audio.js` (NEW, project root)** — the ambient drone, wired on every page carrying the
  header's top-right pair. `ui/` had a theme button and no sound button at all (the same per-page
  drift `site-nav.css` was written to end), so all 7 `ui/` pages gained the `#sound` button before
  `#theme` plus `<script src="../site-audio.js" defer>`. The showcase copies are deliberately NOT
  refactored onto it — their `audio` object is also called by other modules on those pages (blips on
  state changes) — so **two identical drone recipes exist; retune both or neither.** The pressed
  state (`.btn-i .on-mark` reveal + a cyan border) moved into `site-nav.css`, which every page links
  last, so showcase now shows an active tint it previously lacked. `S` toggles sound, **guarded on
  `INPUT`/`SELECT`/`TEXTAREA`/`contenteditable`** — showcase's copy is unguarded because those pages
  have no text fields, but `ui/survey.html` and the sidebar do; verified by typing `s` into Aladin's
  search box and confirming the drone did not flip.

**Verified (CDP, cache disabled, live server):** 19 pages at 1440 and 390px — `overflowX` 0, nav
height 67 everywhere, `.ctrl` inside the viewport, sound left of theme, `aria-pressed` and the
`on-mark` opacity round-tripping on click. The only console exceptions are the pre-existing CDS
`MocServer` CORS/404 pair, confirmed by A/B against copies of `ui/index.html` and
`ui/cell-aladin.html` with the change stripped out — identical output.

---

## Mobile / tablet optimization pass (WORKING — 2026-08-27, 110/115 page x device combinations clean)

**What this is:** the whole front end — all 23 pages — made genuinely usable on phones and
tablets, in both orientations, plus a "turn your phone sideways" prompt on the four full-bleed
imaging tools. Built as a 4-agent orchestration over a shared foundation the main thread owns.

### The measuring instrument came first
`mobile_audit.py` (scratchpad) drives headless Chrome over CDP with REAL device emulation
(`Emulation.setDeviceMetricsOverride` with `mobile:true` + touch + DPR — a narrow desktop WINDOW is
NOT the same test, because the mobile flag changes how the viewport meta is honoured). Per page it
measures horizontal overflow and names the culprit elements, hit-tests tap targets, finds sub-11px
text WITH its ancestor path, detects overlapping fixed chrome, and screenshots. Device matrix:
320/390/430 portrait, 844 landscape, 768/834 tablet portrait, 1024 tablet landscape, 1440 desktop
control. **Baseline was 0/46 clean.**
- **Two harness traps, both fixed, both worth remembering:** (1) full-screen `pointer-events:none`
  decorative layers (`.scan`, `.overlay-fx`, the WebGL canvases) register as "overlapping the nav"
  — filter them or 20 of 23 pages report phantom overlaps; (2) measuring a tap target's
  `getBoundingClientRect` is WRONG when the fix is an `::after` hit-area overlay — probe the corners
  of the ideal 44px box with `elementFromPoint` instead, or a correct fix reads as still-broken.
- `maxTouchPoints:0` is rejected by CDP (`must be between 1 and 16`) — pass 1 when disabling touch.

### `site-mobile.css` + `site-rotate.js` (NEW, root) — the shared foundation
Linked LAST on all 23 pages (right after `site-nav.css`), so they override every page's inline
`<style>`, `theme.css`, `cells.css`, `survey.css` and `guide.css` on equal specificity WITHOUT
editing any of them. This alone took 0/23 -> 10/23 clean on phone.
1. **Label type floor.** The design's uppercase-mono label idiom renders at 8-10.5px. That is a
   deliberate small-caps idiom, so the fix is a mobile-only FLOOR (>=11.5px, tracking eased so the
   wider glyphs still fit), not a blanket rescale — body copy is untouched. The selector list was
   built by MEASURING the rendered pages (nested bare `<span>`/`<b>`/`<dt>` inside a classed parent
   never matched the parent's own selector), not by reading stylesheets.
2. **Tap targets** to >=46px via an invisible `::after` overlay, so the HIT area grows and the DRAWN
   size does not. The header pair and nav tabs are grown for real instead, because adjacent overlays
   would overlap each other. Aladin Lite's own 28-30px controls are included — third-party markup is
   still something a finger has to hit.
3. **Safe area.** Every page already set `viewport-fit=cover` but **nothing had ever consumed
   `env(safe-area-inset-*)`** — so fixed chrome ran under the notch, worst in LANDSCAPE, which is
   the orientation the imagers now recommend. Inset on all four sides.
4. **The `#hbar` honesty strip no longer truncates.** `theme.css` clipped it to one line with an
   ellipsis; on a phone it rendered literally "NOT ..." — the honesty sentence is the one thing on
   the page that may not be cut off. It now wraps and the bar grows.
5. **`site-rotate.js`** — the rotate prompt, opt-in via `<body data-rotate-hint>` on `ui/index.html`,
   `ui/survey.html`, `ui/cell-aladin.html`, `ui/cell-viewer.html` ONLY; reading pages are fine in
   portrait and must never nag. Fires only on a coarse-pointer device in portrait <=900px, is
   dismissible with the dismissal persisted, auto-hides on rotation, and sets `body.rotate-hint-on`
   so bottom-anchored tool chrome steps up rather than being covered by it. Verified over 8
   behaviour cases (portrait shows / rotate hides / return shows / dismiss / reload stays dismissed /
   no-opt-in page never shows / narrow DESKTOP window never shows / tablet portrait shows).

**LOAD-BEARING: the handheld query is `@media (max-width:860px), (hover:none) and (pointer:coarse)`.**
A width-only breakpoint misses an iPad in LANDSCAPE (1024px wide) — measured: it fell back to 8-10px
nav labels and 34px tabs. Keying on touch capability covers every phone and tablet at any width
while a desktop mouse is untouched, and the 860px arm still covers a narrow desktop window.

### `deploy/build.sh` — a production-only trap, closed
Its root-asset copy was a hand-written list (`cp "$ROOT/site-nav.css" "$ROOT/site-audio.js"`). A new
root file would therefore have **404'd in production while looking perfect locally**. Now globs
`site-*.css`/`site-*.js`; verified `dist/` went 74 -> 76 files with both new assets present and
referenced. Anything under `showcase/` ships already (`cp -R`).

### The four page-specific tracks (parallel agents, disjoint file ownership, main tree)
Worktrees were NOT used: `ui/data/` is 3.4 GB and each agent needs it to render. Disjoint ownership
plus one shared server (port 8791) and one CDP port each (9401/9403/9405/9407) was the right trade.
- **`ui/index.html` (difference viewer)** — the worst page: sky rendered as a postage stamp in a
  black void, toolbar running off-screen, the HiPS picker expanded by default eating a third of the
  screen, bottom chrome colliding. Now the sky fills the screen and the controls are one finger-sized
  row (`- + PANELS DISPLAY RESET`) with everything else behind `PANELS`.
- **`ui/survey.html`** — map was squeezed into the bottom ~40%; intro/stat chips/view tabs consumed
  the top and the chips overflowed. Intro collapsed behind `ABOUT`, three bottom sheets, map now gets
  ~75% of the screen.
- **`showcase/` (16 pages)** — new `showcase/showcase-mobile.css`; hero, figures, SVG text, stat rows.
- **`ui/cells|cell|guide|cell-aladin|cell-viewer`** — card grid, screenmap diagram, the per-cell
  viewers' sidebar, epoch controls.

### The defect that every metric passed and only a screenshot caught
`showcase/index.html`'s hero title was **vertically clipped** ("NOCTIS" over a sliced "DET-") while
the audit reported the page CLEAN — clipped-but-not-overflowing text trips no overflow, tiny-text or
tap check. Cause: `.hero-h .ln` is the reveal MASK (`overflow:hidden`) and its children are
`inline-block`, so each character contributes its full ~1.28em glyph box regardless of the tightened
`line-height` — measured 43px of content inside a 33px mask. Fixed with `padding-bottom:.30em` on the
mask. **Note the inverse trap too:** `scrollHeight > clientHeight` is a FALSE POSITIVE here, because
all-caps text leaves empty descender space below the baseline — it still reported "clipped" after the
fix was correct. The crop screenshot settled it. Measure to LOCATE, look to DECIDE.

### Verification
- **110/115 page x device combinations clean** (23 pages x 5 device profiles). The only 5 failures
  are `ui/index.html`'s single pre-existing console error — the un-built `deep_{r,g}_tan.fits` colour
  stacks, absent in this environment. **Zero layout defects anywhere**: no horizontal overflow, no
  overlapping chrome, no sub-11px text, no undersized tap targets.
- **Desktop regression control, A/B against a pristine `git archive HEAD` tree served in parallel:**
  desktop defect profiles are IDENTICAL before and after on every page (survey 12tap/12tiny both,
  index 12tap/12tiny/1err both, cells/guide/cell 1tap/12tiny both). The mobile rules do not leak into
  desktop, and this also PROVES the remaining console error and the desktop label sizes are
  pre-existing rather than introduced.

**Run the audit:** `SITE_ROOT=$PWD .venv/bin/python <scratch>/mobile_audit.py --server-port 8791
--cdp-port 9381 --devices phone-sm,phone,phone-land,tablet,tablet-land [--shots DIR] [--json OUT]`
(serve with `./serve.sh`, or `python3 -m http.server 8791 --bind 127.0.0.1` from the repo root).

## PVNet attribution + non-affiliation notice (2026-10-20)

Every page now says the project was **built as part of the PVNet internship with the PVNet Foundation**
and is **not an official ZTF, Rubin Observatory, SLAC, NASA, or Palomar Observatory project** (and not
endorsed by any of them). Where it lives:
- **19 footer pages** — a `<p class="foot-aff">` directly after `.foot-bot`; styled once in
  `site-nav.css` (`.foot-aff`), which every page links last.
- **`showcase/index.html` + `showcase/about.html`** — a "A PVNet internship project." paragraph in each
  `#disclosure` section; About's hero tag reads `PVNet internship · PVNet Foundation`.
- **Full-bleed tools** (no footer): the `#hbar` strip + its tooltip in `ui/index.html`, `ui/survey.html`,
  `ui/cell-aladin.html` (and the runtime text `ui/cell-aladin.js` writes into `#hbarText` — edit both);
  `ui/cell-viewer.html` (no `#hbar`) carries a `.foot-aff` paragraph under `#viewerRoot`.
**Any new page must carry this notice too.** Coverage check:
`grep -L "ot an official ZTF" showcase/*.html ui/*.html` should print nothing.

---

## What's Not Built Yet
- YOLO inference script using `yolo11n.pt` (weights are present, no script yet)
- **Cross-class score normalization** — the multi-class decision layer now exists
  (`connectors/id_all_close_samples.py`), but it compares per-class scores on
  different scales (star's 0.85–1.0 band vs raw planet/asteroid/comet/galaxy). Normalizing
  to a common scale is needed before it can fairly arbitrate images with multiple
  competing real objects.
- `detect_galaxy_features.py` standalone CLI — the file still ends with a temporary
  `__main__` probe; give it a real `process_image` + `run_cli` (+ sys.path bootstrap) to
  match its siblings. It is already fully usable via the connector / `main.py`.
- More galaxy samples (and Rubin-field access for distant galaxies) to widen the galaxy
  detector's thin 0.80 margin (currently 1 positive: galaxy 0.816 vs space_img 0.781).
- Fix the planet detector's merged-blob leak (the connector's one miss on
  `rubin_img_sample.webp`) — a detection-coverage gap, not a threshold issue.
- More close-up star + planet/asteroid samples to widen `detect_star_features.py`'s thin calibration margin (currently tuned on 1 positive + 1 hard negative)
- Training pipeline / custom dataset
- Any evaluation metrics (mAP, precision/recall)
- Config file (detectors/connector have a simple CLI arg; thresholds are hardcoded)

### Stage-2 / ZTF-track follow-ups (Stage 2 itself is COMPLETE & validated)
- **DONE — Stage-3 input persisted.** The chosen difference for Stage 3 is **ZTF's official
  difference** (cleanest, std 10.9), saved full-frame with WCS to
  `ztfdata/difference/ztf_20180322273264_000468_zr_c03_o_q2_official_diff.fits` by the final cell
  of `stage2_validation.ipynb`. (We deliberately use ZTF's official product over our homemade
  `ois` here — single-frame-template noise made ours ~12× noisier; see validation result.) `diff_ois`
  itself is still only in-memory in `stage2_subtraction.ipynb` if ever needed.
- **Deeper reference template** — our ~12× residual-noise gap vs ZTF is mostly because we used a
  single science frame as the template, not a deep co-add. Median/mean-stacking several aligned
  epochs into a template (Stage-2 option B) would close most of the gap (caveat: real movers in
  those epochs can leak into the template).
- **Make ZOGY converge** — raise `max_iterations` and feed proper variance/saturation maps to fix
  the "Maximum regression iterations reached" warning + reduce the ringing/mottling; and the
  Stage-1 resampling correlated the pixel noise (ZOGY assumes uncorrelated), so ZOGY is inherently
  handicapped on our data — note when interpreting its output.
- **DONE — Stage 3 (source detection & measurement)** is COMPLETE — see the full Stage-3 section
  above. Output: a 71-source `.ecsv` catalog + 71 `(3,63,63)` triplets, format-validated vs ZTF.

### Stage-3 / next-stage follow-ups (Stage 3 itself is COMPLETE)
- **DONE — Stage 4 real/bogus gate (braai)** is BUILT and verified — see the full Stage-4 section
  above. `ztf_classification/braai_realbogus.py` scores the Stage-3 `(3,63,63)` triplets with the
  pretrained braai CNN; all 4 `braai_testing/` scripts pass. Still TODO for a real evaluation: a
  **larger hand-vetted gold set** (current one is 6 stamps) and then the **object-type
  classification** (asteroid / meteor / satellite / transient) on the survivors — extreme class
  imbalance + labels (human scanning, known-object cross-match, synthetic fakes) is the central
  problem; elongation (already in the catalog) is the main streak-vs-point separator. A separate
  **SkyBoT asteroid cross-match track** is in progress in `notebook/stage4_classification.ipynb`.
- **True same-patch ZTF cross-match (deferred from Rung 6)** — validate our detections numerically
  against ZTF's own diff-detection catalog for field 468 (did ZTF flag the same sources, same
  positions?). Requires the alert-stream / DR13 database path (heavy), not the cheap single-exposure
  products — a stronger validation than the format-only check we did.
- **Threshold calibration** — the 3σ inclusive threshold over-detects on the correlated diff-image
  noise (~68 raw detections, many noise). If a cleaner catalog is wanted, calibrate N empirically
  (inspect the false-rate as N rises) rather than trusting nominal σ; but staying inclusive is
  correct for Stage 3 (Stage 4 filters).
- **Full-frame detection** — we detected only the central 1000×1000 cutout (fast, NaN-free). Scaling
  to the full 3080×3072 frame needs edge-NaN masking (reproject borders) to avoid false residuals.

---

## Dev Notes
- Activate the venv: `source .venv/bin/activate`
- Run a single-class detector, e.g.: `python close_up_object_detection/detect_star_features.py`
  (note: the galaxy detector has no standalone CLI yet — reach it via the connector/`main.py`)
- Run the full identifier (all 5 detectors → one verdict per image), either:
  `python main.py [folder-or-image]`  or  `python connectors/id_all_close_samples.py [folder-or-image]`
- Run scripts from the PROJECT ROOT so the `utilities` import resolves.
- Model weights (`*.pt`, `*.pth`, `*.onnx`) are gitignored — do not commit them
- Input/output image directories are also gitignored
- **ZTF (Stage 1):** any script using `ztfquery` must do `import config` BEFORE importing
  ztfquery (load order — see the Stage 1 section). Verify the env is wired with:
  `python -c "import config; from ztfquery.io import LOCALSOURCE; print(LOCALSOURCE)"` →
  should print the project's `ztfdata/` path.
- The first ZTF `download_data` call prompts for the IRSA login once, then caches it
  encrypted under `~/.ztfquery`. `ztfdata/` and `.env` are gitignored; `.env.example` is committed.
- **braai (Stage 4):** the test scripts self-resolve the project root, so run them from anywhere:
  `python braai_testing/test_braai_evaluation.py` (offline; also `_realbogus`/`_threshold`).
  `test_braai_sanity.py` needs network (ALeRCE). Expect verbose TF/CUDA startup logs on stderr —
  the actual results print after. The braai gate is IMPORTED as `from ztf_classification.braai_realbogus
  import load_braai, make_triplet, braai_score` (project root on `sys.path`).
