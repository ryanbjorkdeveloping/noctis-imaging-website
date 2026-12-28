"""Shared installer behind setup_mac_linux.sh and setup_windows.bat.

Creates the two Python environments, fetches the pretrained models, and writes .env.
Safe to re-run. Options:
    --cpu       skip NVIDIA GPU packages even if a card is found
    --minimal   skip the braai model download (the motion pipeline does not need it)
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
# full clones carry years of history we don't need, hence --depth 1 below
MODELS = {"DeepStreaks": "https://github.com/dmitryduev/DeepStreaks.git",
          "braai": "https://github.com/dmitryduev/braai.git"}


def sh(*cmd):
    print(">>", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def venv(name, *packages):
    folder = ROOT / name
    py = folder / ("Scripts/python.exe" if WINDOWS else "bin/python")
    if not py.exists():
        sh(sys.executable, "-m", "venv", folder)
    sh(py, "-m", "pip", "install", "--quiet", "--upgrade", "pip")
    sh(py, "-m", "pip", "install", *packages)


def has_nvidia():
    if not shutil.which("nvidia-smi"):
        return False
    return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--minimal", action="store_true")
    a = p.parse_args()

    if sys.version_info[:2] != (3, 11):
        sys.exit(f"Python 3.11 is required (this is {platform.python_version()}): the "
                 "pretrained models need library versions that only support it.")
    if not shutil.which("git"):
        sys.exit("git is required: https://git-scm.com/downloads")

    streak_extra = []
    if a.cpu or not has_nvidia():
        gpu_note = "CPU"
    elif WINDOWS:
        gpu_note = ("CPU. An NVIDIA card was found, but TensorFlow cannot use it on native "
                    "Windows. To use it, install WSL2 and run setup_mac_linux.sh there.")
    else:
        gpu_note = "NVIDIA GPU if it passes the accuracy check, otherwise CPU"
        streak_extra = ["tensorflow[and-cuda]==2.15.1"]

    venv(".venv", "-r", "requirements/main.txt")
    venv(".venv_streaks", "-r", "requirements/streaks.txt", *streak_extra)

    for name, url in MODELS.items():
        if name == "braai" and a.minimal:
            continue
        if not (ROOT / name).exists():
            sh("git", "clone", "--depth", "1", url, name)

    env = ROOT / ".env"
    if not env.exists():
        folder = (ROOT / "ztfdata").as_posix().replace("'", "\\'")     # C:/Users/O'Brien
        env.write_text(f"ZTFDATA='{folder}/'\n", encoding="utf-8")
        print(f"wrote {env.name}: images will be stored in {ROOT / 'ztfdata'}")

    run = r".venv\Scripts\python" if WINDOWS else ".venv/bin/python"
    print(f"\nSetup finished. Scoring device: {gpu_note}\n\nNext:\n"
          f"  {run} run_pipeline.py run --date 2019-02-08 --cells 3 --epochs 5\n"
          f"  {run} run_pipeline.py serve")


if __name__ == "__main__":
    main()
