build_thumbs.py — pre-renders tinted PNG thumbnails for the detection drawer panel.

WHAT IT DOES
  Reads every (3, 63, 63) .npy cutout triplet in ui/data/cutouts/ (or the
  main working tree's cutouts_2020/ dir if the worktree is sparse) and writes
  one 189x567 RGB PNG per detection into ui/data/thumbs/<row_id>.png. Channel
  0 (science) is tinted blue, channel 1 (reference) green, channel 2 (difference)
  red; the two non-active channels per panel are held at 0.2 so the tint is
  clear. Images are upscaled 3x with NEAREST to keep the pixel feel.

WHEN TO RUN
  Once, whenever the cutouts change — NOT at page load. The browser loads the
  static PNGs the script produces.

HOW TO RUN (from the worktree root):
    python ui/thumbs/build_thumbs.py
  If Pillow/numpy aren't on the system python, use the main project venv:
    /Users/ryanbjork/Documents/CodingApplications/PVNet_Internship/astronomical_image_ai_detection/.venv/bin/python ui/thumbs/build_thumbs.py

OUTPUT
  ui/data/thumbs/<row_id>.png  (e.g. src_p1_000.png), one per detection.
  Prints "Wrote N thumbnails to <dir>" on success.

NOT COMMITTED
  The .npy cutouts and the generated .png thumbnails are both gitignored
  build outputs; only this script and its README are tracked.
