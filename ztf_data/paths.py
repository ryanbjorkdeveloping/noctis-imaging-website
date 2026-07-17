""" The one place that knows the ztfdata/ layout. Pure - no I/O beyond mkdir. """

from pathlib import Path

from ztfquery.io import LOCALSOURCE

# our own pipeline's outputs, kept separate from ZTF's own products in ztfdata/
OWN_ROOT = Path(LOCALSOURCE) / "ztf_own_pipeline_data_testing_small_scale"

# one directory per (grid, science epoch) - a sweep can't collide.
def run_dir(field, ccdid, qid, fid, science_filefracday):
    grid = f"f{field:06d}_c{ccdid:02d}_q{qid}_f{fid}"
    return OWN_ROOT / "runs" / grid / str(science_filefracday)

#the artifacts a run produces. Values are paths, not open files.
def run_paths (rdir, create=False):
    paths = {
        "catalog": rdir / "catalog.ecsv",
        "cutouts": rdir / "cutouts",
        "template": rdir / "deep_template.fits",
        "diff": rdir / "diff.fits",
        "manifest": rdir / "manifest.json",
    }
    if create:
        rdir.mkdir(parents=True, exist_ok=True)
        paths["cutouts"].mkdir(exist_ok=True)
    return paths
