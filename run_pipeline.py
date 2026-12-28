"""Run the pipeline on new sky images and rebuild the website data. macOS, Linux, Windows.

    python run_pipeline.py run --date 2019-02-08 --cells 3 --epochs 5
    python run_pipeline.py run --offline       # only frames already in the ZTFDATA folder
    python run_pipeline.py serve               # then browse the results locally
    python run_pipeline.py test                # check this computer is set up correctly

Scoring uses a GPU when TensorFlow finds one that matches the CPU's answers, otherwise the
CPU. Add --device cpu or --device gpu to choose.

`run` picks the most-visited sky cells of that night, downloads ZTF's difference image
for each visit, detects and scores moving objects, links them into tracks, and exports
everything for the survey and sky-cell pages. Safe to stop and re-run: finished images
are skipped.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


STREAK_PY = ROOT / ".venv_streaks" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def step(*args, python=sys.executable):
    print("\n>>", " ".join(args), flush=True)
    # UTF-8 mode: Windows otherwise defaults to a legacy code page, and the pipeline's
    # own output (arrows, arcsecond marks) would crash it.
    env = {**os.environ, "PYTHONUTF8": "1"}
    subprocess.run([str(python), *args], cwd=ROOT, env=env, check=True)


def check_scorer():
    """Fail here, not per image: the harvester keeps going without streak scores."""
    if not STREAK_PY.exists():
        sys.exit("The streak-model environment is missing. Run the setup script first.")
    if os.environ.get("NOCTIS_DEVICE", "auto").strip().lower() not in ("", "auto", "cpu"):
        step("-c", "from ztf_classification.deepstreaks import load_deepstreaks as f; f()",
             python=STREAK_PY)


def run(a):
    check_scorer()
    harvest = ("-m", "ztf_data.harvest")
    offline = ["--offline"] if a.offline else []
    step(*harvest, "init")
    if a.offline:
        step(*harvest, "enqueue", "--local")
    else:
        step(*harvest, "enqueue", "--date", a.date,
             "--cadence", f"{a.cells}x{a.epochs}", "--spread")
    step(*harvest, "run", "--workers", str(a.workers), "--batch", "20",
         "--max-batches", "40", *offline)
    step(*harvest, "link")
    step("ui/build_survey.py", "--verify")
    step("ui/build_cell_stacks.py", *offline)
    step("ui/build_cell_fits.py", *offline)
    print("\nDone. View it with:  python run_pipeline.py serve")


def serve(a):
    print(f"Survey: http://localhost:{a.port}/ui/survey.html\n"
          f"Cells:  http://localhost:{a.port}/ui/cells.html\nCtrl-C to stop.", flush=True)
    try:
        step("-m", "http.server", str(a.port), "--bind", "127.0.0.1")
    except KeyboardInterrupt:
        pass


def test(a):
    # the tests that need no telescope data
    for name in ("test_store", "test_harvest_smoke", "test_irsa_guard",
                 "test_quadrant_resolve", "test_streak_scorer"):
        step("-m", f"ztf_data.tests.{name}")
    print("\nThis computer is ready.")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process images and rebuild the website data")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--date", help="UT night to download, YYYY-MM-DD")
    src.add_argument("--offline", action="store_true", help="use frames already on disk")
    r.add_argument("--cells", type=int, default=3, help="patches of sky (default 3)")
    r.add_argument("--epochs", type=int, default=5, help="images per patch (default 5)")
    r.add_argument("--workers", type=int, default=1, help="use 2 only with 16 GB RAM or more")
    s = sub.add_parser("serve", help="open the site locally")
    s.add_argument("--port", type=int, default=8765)
    t = sub.add_parser("test", help="check the installation")
    for q in (r, t):
        q.add_argument("--device", choices=("auto", "cpu", "gpu"),
                       help="where the streak models run (default auto)")
    a = p.parse_args()
    if getattr(a, "device", None):
        os.environ["NOCTIS_DEVICE"] = a.device
    try:
        {"run": run, "serve": serve, "test": test}[a.cmd](a)
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nStopped: {' '.join(e.cmd[1:])} failed (see above). "
                 "Re-running continues where it left off.")


if __name__ == "__main__":
    main()
