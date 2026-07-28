#!/usr/bin/env python3
"""Pre-render tinted 189x567 PNG thumbnails for every ZTF Stage-3 detection cutout.

Reads each (3, 63, 63) .npy triplet and writes one horizontally-stacked,
3x-upscaled PNG to ui/data/thumbs/<row_id>.png. Channel 0 (sci) is tinted
blue, channel 1 (ref) green, channel 2 (diff) red — the other two channels
are held at a small constant (0.2) so the tint is visible but not pure.

This is a BUILD-TIME script run by the user, not by the browser. The browser
loads the static PNGs.

Run from the worktree root:
    python ui/thumbs/build_thumbs.py
or with the main-tree venv if Pillow/numpy aren't on the system python:
    /path/to/.venv/bin/python ui/thumbs/build_thumbs.py

See ui/thumbs/README.txt for details.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError as e:
    sys.stderr.write(
        "\nERROR: build_thumbs.py needs numpy and Pillow.\n"
        "  ImportError: {}\n"
        "  Activate a venv that has them (e.g. the project's main .venv)\n"
        "  or:  pip install numpy Pillow\n\n".format(e)
    )
    raise SystemExit(1)

# --- Paths -----------------------------------------------------------------
# WORKTREE_ROOT is the repo (or worktree) root that contains the `ui/` dir.
# MAIN_TREE_CUTOUTS points at the real cutouts dir in the MAIN working tree
# (worktrees are sparse — they don't share the gitignored ~GB of ZTF data).
# We derive it from the project root's known layout, NOT a hardcoded absolute
# path, so this runs on any checkout.
WORKTREE_ROOT = Path(__file__).resolve().parents[2]                # <repo>/ui/thumbs/..  -> <repo>
MAIN_TREE_CUTOUTS = (
    WORKTREE_ROOT
    / "ztfdata" / "ztf_own_pipeline_data_testing_small_scale" / "cutouts_2020"
)
# Allow an env override for relocating the main-tree cutouts dir (e.g. CI).
MAIN_TREE_CUTOUTS = Path(os.environ.get("ZTF_CUTOUTS_DIR", MAIN_TREE_CUTOUTS))

LOCAL_CUTOUTS = WORKTREE_ROOT / "ui" / "data" / "cutouts"
if LOCAL_CUTOUTS.is_dir() and any(LOCAL_CUTOUTS.glob("*.npy")):
    CUTOUTS_DIR = LOCAL_CUTOUTS
else:
    CUTOUTS_DIR = MAIN_TREE_CUTOUTS

OUT_DIR = WORKTREE_ROOT / "ui" / "data" / "thumbs"

# Tint constants
TINT_BASE = 0.2          # value of the two non-active channels per panel
SCALE = 3                # pixel upscale factor (63 -> 189, 189 -> 567)


def normalize_channel(chan: np.ndarray) -> np.ndarray:
    """Min-max normalize a 2D float channel to [0, 1]. NaN -> 0. Robust to
    constant-zero channels (returns zeros, no div-by-zero)."""
    c = np.nan_to_num(chan, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(c.min()), float(c.max())
    if hi - lo < 1e-12:
        return np.zeros_like(c, dtype=np.float32)
    return ((c - lo) / (hi - lo)).astype(np.float32)


def tint_panel(chan_norm: np.ndarray, active: int) -> np.ndarray:
    """Map a normalized (63,63) channel into a (63,63,3) RGB panel.

    active=0 -> blue, active=1 -> green, active=2 -> red. The two non-active
    channels are held at TINT_BASE so the tint reads clearly without becoming
    a pure color slab.
    """
    r = np.where(active == 2, chan_norm, TINT_BASE)
    g = np.where(active == 1, chan_norm, TINT_BASE)
    b = np.where(active == 0, chan_norm, TINT_BASE)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def build_one(npys: np.ndarray) -> Image.Image:
    """(3,63,63) array -> 189x567 RGB PIL Image (NEAREST upscale)."""
    panels = [tint_panel(normalize_channel(npys[i]), i) for i in range(3)]
    strip = np.concatenate(panels, axis=1)            # (63, 189, 3)
    arr = np.clip(strip * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    return img.resize((arr.shape[1] * SCALE, arr.shape[0] * SCALE), Image.NEAREST)


def main() -> int:
    if not CUTOUTS_DIR.is_dir():
        print(f"ERROR: cutouts dir not found: {CUTOUTS_DIR}", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    npys = sorted(CUTOUTS_DIR.glob("*.npy"))
    if not npys:
        print(f"ERROR: no .npy cutouts in {CUTOUTS_DIR}", file=sys.stderr)
        return 1

    n = 0
    for p in npys:
        row_id = p.stem
        try:
            arr = np.load(p)
        except Exception as e:
            print(f"  skip {row_id}: {e}", file=sys.stderr)
            continue
        if arr.shape != (3, 63, 63):
            print(f"  skip {row_id}: unexpected shape {arr.shape}", file=sys.stderr)
            continue
        img = build_one(arr)
        img.save(OUT_DIR / f"{row_id}.png")
        n += 1

    print(f"Wrote {n} thumbnails to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
