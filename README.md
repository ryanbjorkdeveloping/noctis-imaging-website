<p align="center">
  <img alt="NOCTIS Imaging" src="https://shieldcn.dev/header/graph.svg?title=NOCTIS+Imaging&amp;mode=dark" />
</p>

<p align="center">
  <a href="https://noctisimaging.com"><img alt="Website Link" src="https://shieldcn.dev/badge/Website%20Link.svg" /></a>
  <a href="https://noctisimaging.com/ui/survey.html"><img alt="Survey Browser" src="https://shieldcn.dev/badge/Survey%20Browser.svg?color=525252" /></a>
  <a href="https://noctisimaging.com/ui/cells.html"><img alt="Sky Cells" src="https://shieldcn.dev/badge/Sky%20Cells.svg?color=525252" /></a>
</p>

# Overview:
Ever wanted to know what was out in space? Trillions of objects just out there, waiting to be discovered. Classified. Booked. Ready for exploration. With NOCTIS, 666,811 detections from public ZTF telescope data are sorted and classified by putting existing pretrained ML models into one pipeline. While no new discoveries were found, it blindly recovered a known asteroid, 2019 BE5, proving the pipeline works. Then, [noctisimaging.com](https://noctisimaging.com) showcases all of my findings.

A Python pipeline and static website that takes public time-series sky images from the
**Zwicky Transient Facility (ZTF)**, finds what changed between visits to the same patch
of sky, and sorts those changes into variable stars, active galaxies, fast-moving
asteroids, satellites, and (mostly) artifacts. A browser UI then lets you look at every
result alongside the pixels it came from.

This is a student research project. It puts together existing public data, existing
subtraction methods, and pretrained models built by other people, and connects them into
one pipeline that works end to end and has been checked against known results. **It has
not discovered anything new.** Its results are recoveries of catalogued objects,
unconfirmed candidates, and classifications. The sections below try to say exactly what
works, what doesn't, and what isn't built yet.

### About:
Built by Ryan Bjork, a high school student, through the PVNet Advanced Technology Research & Education Internship Program (summer 2026 – present). Mentor: Ted Vegvari, PVNet, who gave feedback and guidance throughout.

Not an official ZTF, Rubin Observatory, SLAC, NASA, or Palomar Observatory project.

- **Data:** all imagery is public ZTF survey data from the Palomar 48-inch Samuel Oschin
  telescope, served by **IRSA** (NASA/IPAC Infrared Science Archive, Caltech/IPAC).
- **Models:** the classifiers are **pretrained models published by other teams**, used
  as-is with no retraining: **braai** (real/bogus), the **ALeRCE** stamp and light-curve
  classifiers (object type), and **DeepStreaks** (streaks / fast movers).
- **"NOCTIS Imaging"** is the name of this project and its website. It is not an
  observatory; the telescope and data are ZTF's.

### Start here (for reviewers):
- Notebooks showing my testing: `notebook/stage2_subtraction.ipynb`, `notebook/stage4_pipeline.ipynb`
- `notebook/stage1_alignment.ipynb`, "Cell 3" and "Cell 4": picks the sharpest frame as the reference, then uses each image's WCS to reproject every frame onto its pixel grid.
- `notebook/stage2_subtraction.ipynb`, "Cell 6: RUNG 2": runs `ois` to match the template's blur to the science image, then compares the leftover noise with plain subtraction.
- `notebook/stage2_validation.ipynb`, "Cell 5": crops ZTF's official difference image to the same 1000×1000 patch and measures its noise, to compare with my `ois` result.
- Blind asteroid recovery result: see "Numbers" below.

# What the pipeline does:

The work is organized in stages. Each stage reads the output of the one before it.

| Stage | What it does |
| --- | --- |
| 1. Query + align | Query IRSA for every epoch of a ZTF grid cell, download frames, and reproject them onto a common pixel grid using each frame's WCS. Code: `ztf_data/epochs.py`, `fetch.py`, `align.py` |
| 2. Difference imaging | Median-stack many sharp epochs into a deep reference template, then subtract it from a science frame so static stars cancel and only changes remain. I tried naive subtraction, `ois` (Alard–Lupton), and `PyZOGY`. For classification I use ZTF's own official difference image. Code: `ztf_data/template.py`, `notebook/stage2*.ipynb` |
| 3. Detect + measure | Background/noise map, segmentation of both positive and negative residuals at 3σ (deliberately inclusive), deblending, then a catalog: position, RA/Dec, flux, S/N, elongation. Each detection gets a 63×63 (science, reference, difference) cutout. Code: `ztf_data/detect.py`, `measure.py` |
| 4. Real/bogus + type | **braai** scores each cutout P(real). Detections that match an ALeRCE object are typed (variable star / AGN / supernova / asteroid). An older ALeRCE stamp CNN also runs locally. Code: `ztf_classification/` |
| 5. Motion | Elongated detections are cut as 144×144 streak stamps and scored by the **DeepStreaks** cascade. Candidates are then linked across exposures (and adjacent fields) within one night into tracks with a measured rate and direction, and checked against the **SkyBoT** known-asteroid service. Code: `ztf_data/streaks.py`, `link.py`, `novelty.py` |
| 6. Survey + UI | A resumable harvester runs the pipeline over many nights and cells into a SQLite store, which is exported as static JSON for the website. Code: `ztf_data/harvest.py`, `store.py`, `ui/` |

Each result falls into one of three categories, and the code and UI keep them apart on
purpose:

- **Recovery:** a known, catalogued object the pipeline found without being told where it was.
- **Candidate:** something that passed a filter but hasn't been confirmed. Usually an artifact.
- **Verdict:** a classification of a stationary source, such as a variable star or AGN.

None of the three is labelled "discovery".

# What's used:

Everything the project uses. All machine-learning models are pretrained; none were trained
or retrained here.

### ML models:

| What's Used | What it does |
| --- | --- |
| braai (`braai_d6_m9`, VGG6 CNN) | Real/bogus score for each detection |
| ALeRCE stamp classifier (CNN; API + local 2020 checkpoint) | Object type from image cutouts |
| DeepStreaks (9 CNNs: VGG6, ResNet50, DenseNet121 × 3 gates; upstream weights) | Classifying fast-mover streaks |
| ALeRCE `lc_classifier` 2.1.0 (hierarchical random forest) | Object type from light curves (evaluated separately from the main pipeline) |

### ML libraries:

| What's Used | What it does |
| --- | --- |
| TensorFlow 2.21.0 / Keras 3.15.0 | Running braai and the local stamp CNN |
| TensorFlow 2.15.1 / Keras 2.15.0 (`.venv_streaks`) | Running DeepStreaks |
| h5py 3.14.0 | Loading the pretrained CNN weights |
| scikit-learn 1.9.0 | Evaluation metrics (1.2.2 in `.venv_lc` for the random forest) |

### Astronomy:

| What's Used | What it does |
| --- | --- |
| ztfquery 1.28.0 | Querying and downloading ZTF images |
| Astropy 8.0.0 | FITS files, sky coordinates, tables, statistics |
| reproject 0.21.0 | Aligning images onto a common grid |
| photutils 3.0.0 | Background maps, source detection, measurement, PSF models |
| ois 0.2 | Alard–Lupton image subtraction |
| PyZOGY 0.0.1 | ZOGY image subtraction (compared with `ois`) |
| astroquery 0.4.11 | SkyBoT, SIMBAD, and JPL Horizons lookups |
| alerce 2.3.0 | ALeRCE API client |
| ephem 4.2.1 | Coordinates for the stamp CNN's metadata |

### Python libraries:

| What's Used | What it does |
| --- | --- |
| NumPy 2.4.6 | Array math |
| SciPy 1.17.1 | Image filtering |
| pandas 3.0.4 | Query results and light-curve tables |
| scikit-image 0.26.0 | Watershed backend for deblending |
| OpenCV 4.13.0 | The separate close-up image detectors |
| Pillow 12.2.0 | Writing cutouts and image layers |
| Matplotlib 3.11.0 | Plots |
| fastavro 1.12.2 / cramjam 2.11.0 | Reading ZTF alert packets |
| requests 2.34.2 | HTTP calls (Pan-STARRS lookup, timeouts) |
| python-dotenv 1.2.2 | Loading `.env` |

### Data services:

| What's Used | What it does |
| --- | --- |
| ZTF via IRSA | Science, reference, and difference images |
| ALeRCE | Alerts, native cutouts, classifications |
| SkyBoT (IMCCE) | Known asteroids |
| JPL Horizons | Reference asteroid positions |
| SIMBAD (CDS) | Known stars and galaxies |
| Pan-STARRS DR2 via MAST | Star/galaxy scores |

### Storage:

| What's Used | What it does |
| --- | --- |
| SQLite (Python built-in) | Survey results store |

### Website:

| What's Used | What it does |
| --- | --- |
| HTML, CSS, JavaScript (no framework) | All pages |
| Aladin Lite v3 | Interactive sky viewer |
| WebGL2, Canvas, SVG, Web Audio (browser built-in) | Visuals and sound |
| Google Fonts | Archivo and JetBrains Mono |

### Hosting:

| What's Used | What it does |
| --- | --- |
| Cloudflare Workers (Wrangler) | Serving the site |
| Cloudflare R2 | Serving the image data |
| rclone | Uploading data to R2 |

### Setup and development:

| What's Used | What it does |
| --- | --- |
| Python 3.11, `venv`, `pip` | Runtime and isolated environments |
| JupyterLab 4.6.0, ipykernel 7.3.0, ipywidgets 8.1.8 | Notebooks and download progress bars |
| Bash, curl | Setup, build, and serve scripts |
| Git, GitHub | Version control |
| Claude Code | AI coding assistant (see AI assistance below) |

# AI assistance:
- **Me:** I did most of the thinking and planning for this project. I chose the models and data sources, set up the Jupyter notebooks (`notebook/`) and tested the core pipeline stages (alignment through classification) in them myself until they worked, diagnosed the subtraction problem, and checked the results.
- **Claude Code:** once my notebooks worked, I had Claude scale them into a full pipeline. Claude also wrote much of the code that isn't in the notebooks (asteroid linking, known-object checks, and the survey harvester) and designed and built the website. It wrote the website's text too, including the descriptions, tutorials, and object explainer pages; I read through those pages and checked that the information looked accurate. It also helped with debugging and planning as a thinking partner, helped manage version control, and wrote this README, which I reviewed.
- **GitHub Copilot:** helped with some README edits, which I reviewed.

# Sample results:

<p align="left">
  <a href="https://noctisimaging.com/ui/index.html"><img alt="Difference Viewer" src="https://shieldcn.dev/badge/Difference%20Viewer.svg" /></a>
  <a href="https://noctisimaging.com/ui/guide.html"><img alt="Viewer Guide" src="https://shieldcn.dev/badge/Viewer%20Guide.svg?color=636363" /></a>
</p>

All numbers come from the project's own runs. Each one comes with a short note on what it
does and doesn't show.

### The difference viewer:

![The difference viewer: a ZTF field with detection markers](ui/guide-img/01-default.png)

*`ui/index.html`: a real ZTF field (468) with the pipeline's catalogued detections overlaid.*

### Reading a cutout:

![A science / reference / difference cutout of a variable star](ui/guide-img/cutout-triplet.png)

*One detection's 63-pixel cutout: science frame, deep reference, and difference. Amber
means the source got brighter, cyan means it got fainter. This one is a variable star
that braai passed.*

![A difference-only cutout of the asteroid 2019 BE5 streaking](ui/guide-img/cutout-streak.png)

*The near-Earth asteroid 2019 BE5 as a streak in a ZTF difference image. It was found
without any ephemeris. It is a known object, so this is a recovery, not a discovery.*

### Numbers:

**Real/bogus (braai).** On ZTF's own native cutouts for labelled objects, braai recall was
**0.957** (22 of 23). On cutouts I made myself for my own field, recall was only
**~0.05–0.14**. I traced the gap to a sub-pixel registration *dipole* in how I build the
science and reference channels. The model and the data were fine. When a detection matches
an ALeRCE object, I score braai on ZTF's native cutout instead, which raised recall on my
own 2020 detections from **0.109 → 0.781**.

**Full pipeline on one real field (2020).** 114 detections → braai gate → classification.
Final verdicts: 36 variable stars, 12 AGN, 21 uncertain, 45 bogus. That fits a stationary
equatorial field.

**Blind asteroid recovery (2019 BE5).** With no ephemeris used anywhere in detection, the
pipeline detected BE5 in 8 exposures across 2 ZTF fields and linked them into a single
track (7 of the 8 points kept after outlier rejection). Measured rate **≈6,901″/hr** and position angle **282.8°**, both matching JPL
Horizons, with **~11.7″ rms**. The track matched the catalogued 2019 BE5. This is a
validation of the detector.

**A blind hunt that correctly found nothing (field 518, 2019-02-08).** 16 exposures →
19 streak candidates → **0 linked tracks**. Per-detection novelty alone would have reported
16 "novel" objects. The linker rejected all of them as fixed-position subtraction
artifacts. That's the main reason the linking stage exists.

**A faint limit (2018 VJ10, V≈17.6).** My detection stage found it, but DeepStreaks'
pretrained real/bogus gate rejected it. End-to-end recovery works for bright fast movers
(BE5, V≈15.1) but not for this fainter one. Two data points, not a calibrated limit.

**Type classifiers.** The local 2020 ALeRCE stamp CNN agreed with ALeRCE labels on
**~0.70** of a fair test set. The ALeRCE light-curve forest scored 0.66 at the top level
(5/5 on eclipsing binaries) on a 29-object test set. Both are pretrained models. These
numbers measure agreement with ALeRCE on my inputs, not new science.

**Survey store.** **666,811 detections across 503 exposures** harvested so far. About
110,000 are exported to the website, each with its own cutout.

# Current status vs. planned:

### Working now:

- Stages 1–6 above run end to end on real ZTF data, with offline regression tests.
- Blind recovery of a known fast asteroid across fields, plus track-level novelty checks.
- A resumable harvester and a static website: difference viewer, survey map, per-cell
  aligned image stacks and Aladin viewers, explainer and tutorial pages.

### Known limitations:

- **No novel discoveries.** Nothing found here has been confirmed as new.
- **Registration dipole.** braai performs poorly on cutouts I build myself. Fixing it
  would need real sub-pixel registration and PSF matching, which is a major project. Native
  ZTF cutouts are only available for objects ZTF already alerted on.
- **Linking is within a single night only.** No multi-night orbit linking.
- **Faint movers** are rejected by the pretrained DeepStreaks gate (see VJ10).
- **Colour in the viewer** is two-band (ZTF g and r) synthetic colour, not three real
  filters, and the bands are not PSF-matched. This is ZTF data, not Rubin data.
- **Scale.** At roughly 35–65 s per quadrant, one full ZTF night would take days. The
  whole archive is out of reach. The harvester covers chosen patches of sky.
- Several validations use small labelled sets, and some type "accuracies" partly compare
  ALeRCE with ALeRCE (agreement, not independent ground truth).

### Planned / not yet built:

- **More images and data on the platform:** more nights and exposures per patch of sky.
- **Images from different fields:** cover more parts of the sky than the fields processed so far.
- **Expanding beyond ZTF:** bring in imaging from other surveys.
- Disk eviction and a disk cap for the harvester.
- Running the stationary branch (local stamps + braai) inside the harvester itself.
  Typing currently runs as a separate ALeRCE enrichment pass.
- Capped Tier-2 ALeRCE typing, and the local stamp CNN as a separate subcommand.
- Normalizing scores across classes for the older single-image OpenCV detectors.
- Larger hand-vetted evaluation sets.

### Not offered:

There are **no public accounts or user uploads**. The website is a demo and gallery of
results the pipeline has already produced. Uploads would first need a real plan for
storage, security, moderation, privacy, and cost.

# Repository layout:

| Where | What it does |
| --- | --- |
| `ztf_data/` | Stages 1–3 + motion, linking, novelty, harvester, SQLite store, tests |
| `ztf_classification/` | braai gate, ALeRCE / stamp classifiers, DeepStreaks wrapper, pipeline orchestrator |
| `streak_testing/` | DeepStreaks scoring server + recovery / hunt scripts |
| `braai_testing/`, `stamp_testing/`, `lc_testing/` | Evaluation scripts for each classifier |
| `notebook/` | Step-by-step notebooks for each stage |
| `ui/` | The results UI (difference viewer, survey map, cell viewers) + build scripts |
| `showcase/` | The website's overview, about, tutorial, and object-explainer pages |
| `deploy/` | Static-site build for hosting |
| `close_up_object_detection/`, `connectors/`, `utilities/`, `main.py` | An earlier, separate OpenCV track that classifies single close-up images |
| `config.py` | Loads `.env` so ztfquery finds the data folder (import it first) |
| `setup_windows.bat`, `setup_mac_linux.sh` | One-command setup for each system |
| `run_pipeline.py` | Process new images, view the results, or test the setup |
| `serve.sh` | Local web server for the site |

The notebooks keep their original outputs, so they show the testing as it was run. For the
models, `notebook/stage4_pipeline.ipynb` and `notebook/stage2c_deep_reference_multiyear.ipynb`
cover braai, the ALeRCE types, and DeepStreaks inside the full pipeline. The accuracy checks
for each model are scripts in `braai_testing/`, `stamp_testing/`, `streak_testing/`, and
`lc_testing/`.

# Setup:

<p align="left">
  <a href="https://irsa.ipac.caltech.edu/"><img alt="IRSA Account" src="https://shieldcn.dev/badge/IRSA%20Account.svg" /></a>
</p>

There is a setup script for **Windows, macOS, and Linux**. You need [Python 3.11](https://www.python.org/downloads/),
[Git](https://git-scm.com/downloads), and a few GB of free disk space. 16 GB of memory is
recommended. A GPU is optional.

> [!WARNING]
> **I have only run the full pipeline on real sky images on a Mac.** Setup and the basic tests
> also pass on Windows and Linux, in [automatic checks on GitHub](https://github.com/ryanbjorkdeveloping/noctis-imaging-website/actions/workflows/setup.yml).
> I expect a full run to work there too, but I'm not sure, especially on Windows. If you try it, please
> [open an issue](https://github.com/ryanbjorkdeveloping/noctis-imaging-website/issues) and tell me
> what happened, even if it worked.

### Windows:

```bat
git clone https://github.com/ryanbjorkdeveloping/noctis-imaging-website.git
cd noctis-imaging-website
.\setup_windows.bat
.venv\Scripts\python run_pipeline.py test
```

### macOS and Linux:

```bash
git clone https://github.com/ryanbjorkdeveloping/noctis-imaging-website.git
cd noctis-imaging-website
./setup_mac_linux.sh
.venv/bin/python run_pipeline.py test
```

Both scripts create two Python environments (DeepStreaks needs older libraries than the rest
of the project), download the pretrained models, and write a `.env` file saying where images
are stored. They are safe to re-run.

### CPU or GPU:

The pipeline picks for you each time it runs. If TensorFlow finds a GPU, the pipeline first
scores a set of test images on both the GPU and the CPU, and uses the GPU only if the answers
match. Otherwise it uses the CPU. The first lines of output say which one was picked.

| Computer | What scores the streak images |
| --- | --- |
| Linux with an NVIDIA GPU | GPU, if it passes the check |
| Windows with an NVIDIA GPU | CPU. For the GPU, install [WSL2](https://learn.microsoft.com/windows/wsl/install) and follow the Linux steps inside it ([TensorFlow has no GPU support on native Windows after 2.10](https://www.tensorflow.org/install/pip)) |
| Mac | CPU. Apple's GPU plugin was 3.6× faster in my test but gave wrong scores, so setup does not install it |
| Anything else | CPU |

To choose yourself, add `--device cpu` or `--device gpu` to `run_pipeline.py run`. The GPU only
speeds up streak scoring; finding sources in each image always runs on the CPU. NVIDIA support
has not been tested on real hardware yet, so please open an issue if you try it.

### Optional extras:

These are only needed for the subtraction notebooks and the light-curve evaluation. The
light-curve steps have only been run on macOS.

```bash
# image subtraction, inside .venv
pip install setuptools wheel
pip install --no-build-isolation git+https://github.com/toros-astro/ois
pip install git+https://github.com/dguevel/PyZOGY

# ALeRCE light-curve classifier (clone it to lc_classifier/ first)
python3.11 -m venv .venv_lc
.venv_lc/bin/pip install numpy==1.26.4 scikit-learn==1.2.2 jax==0.4.20 jaxlib==0.4.20 \
            pandas==1.5.3 astropy==5.3.4 scipy==1.12 numba==0.59.1 alerce
.venv_lc/bin/pip install -e lc_classifier/ --no-deps
```

PyZOGY may print an `Invalid script entry point` error. The library still installs.

**Difference viewer.** The survey and sky-cell pages need nothing extra. The difference viewer
(`ui/index.html`) shows one fixed field and has its own build: `bash ui/bootstrap.sh` downloads Aladin Lite and prepares the viewer's data
(it needs pipeline outputs already on disk). Deploying also needs `rclone` and a
Cloudflare account.

**Data access.** Setup stores images in `ztfdata/`; edit `ZTFDATA` in `.env` to move them.
Downloading needs a free [IRSA account](https://irsa.ipac.caltech.edu/). `ztfquery` asks
for your login the first time and caches it.

**Not in the repo (gitignored):** downloaded FITS (`ztfdata/`), the website's data
(`ui/data/`), and model weights or vendored model repos (`braai/`, `DeepStreaks/`,
`stamp_classifier_model/`, `lc_classifier/`). Clone the upstream model repos to use them.

# Running it:

### Add new images:

Use `.venv\Scripts\python` instead of `.venv/bin/python` on Windows.

```bash
# download a night, find what changed, and rebuild the survey pages
.venv/bin/python run_pipeline.py run --date 2019-02-08 --cells 3 --epochs 5

# or process ZTF difference images already in the data folder, with no downloads
.venv/bin/python run_pipeline.py run --offline

# look at the results: http://localhost:8765/ui/survey.html
.venv/bin/python run_pipeline.py serve
```

`--cells` is how many patches of sky and `--epochs` is how many images of each. Expect about a
minute per image plus download time. You can stop and re-run it: finished images are skipped.
Results stay on your computer; they do not appear on noctisimaging.com.

### Individual steps:

```bash
# the website (serves the project root; needs http, not file://)
./serve.sh                       # → http://localhost:8765/showcase/  and  /ui/

# a survey harvest
python -m ztf_data.harvest init
python -m ztf_data.harvest enqueue --date 2019-02-08 --cadence 5x10 --branches motion
python -m ztf_data.harvest run --workers 2 --branches motion
python -m ztf_data.harvest link
python ui/build_survey.py --verify     # export to static JSON for the UI

# tests (run as modules from the project root)
python -m ztf_data.tests.test_regression_2020
python -m ztf_data.tests.test_store
python -m ztf_data.tests.test_harvest_smoke
```

Some tests need data that is already on disk or network access to IRSA, SkyBoT, or ALeRCE.
Those report what they could not check instead of failing silently.

# Contributing:

<p align="left">
  <a href="https://github.com/ryanbjorkdeveloping/noctis-imaging-website/issues"><img alt="Open an Issue" src="https://shieldcn.dev/badge/Open%20an%20Issue.svg" /></a>
  <a href="LICENSE"><img alt="MIT License" src="https://shieldcn.dev/badge/MIT%20License.svg?color=636363" /></a>
</p>

Contributions are welcome, especially from people who work in astronomical imaging,
time-domain astronomy, or machine learning for astronomy. You can open an issue to report a
bug, point out a mistaken claim, or suggest a better method. You can also fix something
yourself with a pull request.

### What I'd love help with:

- **Finding and fixing issues.** I'm interested in contributors who can find problems with
  what's in this repository now and help fix them. The [known limitations](#known-limitations)
  are a good place to start, and so is trying a full run on Windows or Linux.
- **Expanding beyond ZTF.** Right now everything here comes from ZTF. I hope contributors can
  help me bring in images from other telescopes and surveys, so the project can cover fields of
  the sky that ZTF doesn't capture.

### Set up your own copy:

1. Fork this repository on GitHub, then clone your fork:

   ```bash
   git clone https://github.com/<your-username>/noctis-imaging-website.git
   cd noctis-imaging-website
   ```

2. Follow [Setup](#setup) to create `.venv` and install the packages. You only need
   `.venv_streaks`, `.venv_lc`, and the model repos if you are changing the classifiers.
3. Setup writes a `.env` file for you. If you installed things by hand instead, copy
   `.env.example` to `.env` and set `ZTFDATA` to a folder on your computer. An empty folder is
   fine for the tests below.
4. Check that it works. These tests need no downloaded data, model weights, or IRSA account:

   ```bash
   python -m ztf_data.tests.test_store
   python -m ztf_data.tests.test_harvest_smoke
   python -m ztf_data.tests.test_irsa_guard
   python -m ztf_data.tests.test_quadrant_resolve
   ```

### Make a change:

1. Create a separate branch. Please do not work on `main`:

   ```bash
   git checkout -b fix/short-description
   ```

2. Keep each branch to one fix or feature, and run the tests above again.
3. Push the branch to your fork and open a pull request into `main`. Say what you changed,
   why, and how you tested it. Include a screenshot for website changes.
4. I review every pull request before it is merged into `main`, and I may ask for changes.

Please open an issue before changing constants such as the self-subtraction guards or the
streak-stamp scaling, since the results depend on them. Do not commit `.env`, downloaded
ZTF data, or model weights.

**License:** MIT. See [LICENSE](LICENSE). It covers this project's own code; the ZTF data and
the pretrained models keep their own terms.

# Acknowledgements:

- **PVNet** Advanced Technology Research & Education Internship Program, and my mentor **Ted Vegvari**, for guidance and feedback.
- **Zwicky Transient Facility.** Based on observations obtained with the Samuel Oschin
  48-inch Telescope at Palomar Observatory as part of the Zwicky Transient Facility
  project. ZTF is supported by the U.S. National Science Foundation and a collaboration
  including Caltech, IPAC, and partner institutions. Data products come from the ZTF
  Science Data System at IPAC, Caltech.
- **IRSA** (NASA/IPAC Infrared Science Archive) for serving the ZTF data.
- **braai**: D. A. Duev et al., real/bogus classifier for ZTF.
- **ALeRCE** broker: stamp classifier, light-curve classifier, and API.
- **DeepStreaks**: D. A. Duev et al., streak classifier for fast-moving objects in ZTF.
- **SkyBoT** (IMCCE) and **JPL Horizons** for known-object positions.
- **Aladin Lite** (CDS, Strasbourg) for the in-browser sky viewer.
- **astropy**, **photutils**, **reproject**, **ztfquery**, **ois** (Alard–Lupton optimal
  image subtraction), and **PyZOGY** (ZOGY image subtraction).

This project was done through a PVNet internship. It only uses the other tools and data
above, and is not affiliated with or endorsed by any of the other organizations listed.
