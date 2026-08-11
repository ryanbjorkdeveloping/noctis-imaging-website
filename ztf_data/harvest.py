"""Resumable ZTF survey harvester: enqueue sky, run the pipeline, ingest results.

    enqueue -> claim batch -> pool.map(_harvest_one) -> parent ingests -> link per night

MUST be run as a guarded __main__. n_workers>1 uses spawn, spawned children re-import
this module at top level, and an unguarded pool call recursively spawns
("RuntimeError: ... bootstrapping phase"). Same rule as
streak_testing/hunt_field518_20190208.py.

Relationship to sweep.py: none, deliberately. sweep_targets/_sweep_one stay exactly as
they are - hunt_field518_20190208.py and the BE5 validation depend on them, and they
write the two global ECSVs. This is a parallel path with a database behind it, not a
replacement. The only thing borrowed is _cap_worker_threads, imported rather than copied.

Concurrency: workers touch ONLY their own run dir and the shared $ZTFDATA/sci tree
(collision-safe since resolve_local pins ccdid+qid). They return plain JSON-able dicts.
The PARENT owns the only DB connection - see the rule in store.py.
"""

import argparse
import datetime
import json
import multiprocessing
import os
import time
import traceback

import config  # noqa: F401  LOAD-BEARING: before anything reaches ztfquery

import numpy as np
from astropy.table import Table, vstack

from ztf_data import store
from ztf_data.epochs import IRSAUnavailable
from ztf_data.link import link_from_candidates
from ztf_data.night import enumerate_night, night_targets, TARGET_KEYS
from ztf_data.novelty import annotate_novelty, annotate_track_novelty
from ztf_data.run_field import run_field
from ztf_data.store import (
    STAGE_DETECT, STAGE_STAMPS, STAGE_STREAK, STAGE_NOVELTY, STAGE_BRAAI,
    STAGE_TYPE_B, STAGE_VERDICT, BRANCH_MASKS,
)
from ztf_data.streaks import streaks_from_run, _row_id
from ztf_data.sweep import _cap_worker_threads, STREAK_ROUTES

from ztf_classification.pipeline import merge_verdict

DEFAULT_WANT = BRANCH_MASKS["motion"]
LOCKFILE = store.OWN_ROOT / "harvest.lock"

# catalog columns copied straight into the detections table
_CAT_NUMERIC = ["ra", "dec", "x_centroid", "y_centroid", "snr", "segment_flux",
                "elongation", "orientation"]


# ---------------------------------------------------------------- worker side


def _target_kwargs(t):
    """The 5 keys run_field accepts. Extra enumerator columns would be a TypeError."""
    return {k: int(t[k]) for k in TARGET_KEYS}


def _rows_from_catalog(fr):
    """catalog.ecsv -> one plain dict per detection, keyed by the stamp basename.

    row_id (the stamp basename) IS the join key the whole Stage-4 pipeline uses, and
    stays the per-exposure key here; store.det_uid makes it globally unique on ingest.
    """
    cat = Table.read(fr.catalog_path)
    rows = []
    for r in cat:
        d = {"row_id": _row_id(str(r["stamp_path"]))}
        for c in _CAT_NUMERIC:
            d[c] = float(r[c]) if c in cat.colnames else None
        d["sign"] = int(r["sign"]) if "sign" in cat.colnames else None
        d["on_edge"] = bool(r["on_edge"]) if "on_edge" in cat.colnames else None
        # relative, so a run dir can move (or be synced to another machine) intact
        d["stamp_rel"] = os.path.relpath(str(r["stamp_path"]), fr.run_dir) \
            if "stamp_path" in cat.colnames else None
        rows.append(d)
    return rows


def _merge_by_row_id(rows, table, columns):
    """Copy `columns` from an astropy table onto the matching row dicts."""
    if table is None or len(table) == 0:
        return
    by_id = {str(r["row_id"]): r for r in table}
    for d in rows:
        src = by_id.get(d["row_id"])
        if src is None:
            continue
        for c in columns:
            if c in table.colnames:
                v = src[c]
                d[c] = bool(v) if isinstance(v, (bool, np.bool_)) else (
                    None if v is None else (float(v) if isinstance(v, (float, np.floating))
                                            else (int(v) if isinstance(v, (int, np.integer))
                                                  else str(v))))


def _harvest_one(args):
    """(target, want_mask, run_kwargs) -> plain-dict summary. NEVER raises.

    Mirrors sweep._sweep_one's contract so one bad target cannot kill the pool.
    scratch_dir stays None (load-bearing): streaks_from_run then writes its
    .venv_streaks handoff into the target's OWN run dir, so concurrent workers under
    spawn cannot clobber each other's stamps.
    """
    tgt, want, run_kwargs = args
    t0 = time.time()
    tkey = store.target_key(tgt["field"], tgt["ccdid"], tgt["qid"], tgt["fid"],
                            tgt["science_filefracday"],
                            bool(run_kwargs.get("full_frame", False)))
    out = {"target_key": tkey, "error": None, "retryable": False,
           "stage_mask": 0, "detections": [], "seconds": 0.0}
    done = 0
    try:
        fr = run_field(**_target_kwargs(tgt), **run_kwargs)
        done |= STAGE_DETECT
        if not run_kwargs.get("streaks_only"):
            done |= STAGE_STAMPS
        rows = _rows_from_catalog(fr)
        out.update(run_dir=fr.run_dir, obsjd=fr.obsjd, corners=fr.corners,
                   ra_center=fr.ra_center, dec_center=fr.dec_center,
                   ref_key=fr.ref_key, science_infobits=fr.science_infobits,
                   full_frame=fr.full_frame, n_detections=fr.n_detections,
                   region_shape=list(_region_shape(fr)))

        streaks = None
        if want & STAGE_STREAK:
            streaks = streaks_from_run(fr, scratch_dir=None)
            _merge_by_row_id(rows, streaks, ["route", "rb_pass", "kd_pass",
                                             "sl_short", "streak_pa"])
            for d in rows:                     # `route` is the catalog's name for it
                d["streak_route"] = d.pop("route", None)
            done |= STAGE_STREAK

        if (want & STAGE_NOVELTY) and streaks is not None and len(streaks):
            # only the streak-routed rows are worth a SkyBoT call - a point source is
            # not a fast mover, and the cone query is the expensive part.
            sel = streaks[np.isin(np.asarray(streaks["route"]), list(STREAK_ROUTES))]
            if len(sel):
                annotate_novelty(sel, float(fr.obsjd))
                _merge_by_row_id(rows, sel, ["nearest_known", "nearest_sep_arcsec",
                                             "nearest_motion", "novelty_status"])
            done |= STAGE_NOVELTY

        # A verdict is only honest once the branch that produces it has RUN.
        # merge_verdict reads r.get("braai_pass", False) and so returns "bogus" for a
        # motion-only row - which would label every detection in the wide tier bogus
        # when braai simply never executed. Same trap as novelty's 'unchecked'.
        if want & STAGE_VERDICT and (done & STAGE_BRAAI):
            for d in rows:
                d["final_verdict"] = merge_verdict(d)
            done |= STAGE_VERDICT

        out["detections"] = rows
    except IRSAUnavailable as e:
        out["error"] = f"{type(e).__name__}: {e}"
        out["retryable"] = True                # an outage must not burn an attempt
    except Exception:
        out["error"] = traceback.format_exc()
    out["stage_mask"] = done
    out["seconds"] = round(time.time() - t0, 2)
    return out


def _region_shape(fr):
    try:
        with open(os.path.join(fr.run_dir, "manifest.json")) as f:
            return json.load(f).get("region_shape") or (None, None)
    except (OSError, ValueError):
        return (None, None)


# ---------------------------------------------------------------- parent side


def enqueue_night(con, date, ra_range=None, dec_range=None, fields=None, fid=2,
                  ut_hour_range=None, full_frame=True, want_mask=DEFAULT_WANT,
                  max_targets=None):
    """enumerate_night -> INSERT OR IGNORE into targets. Returns rows newly added.

    Carries ra/dec/obsjd/seeing/maglimit/infobits/ut_date straight off the enumerator
    table: free provenance, and the exposure footprint needs it. Idempotent.
    """
    table = enumerate_night(date, ra_range=ra_range, dec_range=dec_range, fields=fields,
                            fid=fid, ut_hour_range=ut_hour_range)
    if max_targets and len(table) > max_targets:
        print(f"  capping {len(table)} -> {max_targets} exposures (earliest first)")
        table = table[:max_targets]
    rows = []
    for t, r in zip(night_targets(table), table):
        t = dict(t)
        t["ut_date"] = date
        t["full_frame"] = int(full_frame)
        for c in ("obsjd", "ra", "dec", "seeing", "maglimit", "infobits"):
            if c in table.colnames:
                t[c] = float(r[c]) if c != "infobits" else int(r[c])
        rows.append(t)
    return store.enqueue(con, rows, want_mask, full_frame=full_frame)


def enqueue_cadence(con, date, n_cells=5, n_epochs=10, **kw):
    """Enqueue the n_cells with the MOST visits that night, n_epochs each.

    This shape is not an optimization, it is what makes the run possible:
      - link.MIN_DETECTIONS=3 is unreachable on ZTF's usual ~2 visits/night per field,
        so only a high-cadence cell can ever produce a track;
      - the deep template amortizes over a cell, so 10 epochs of one cell costs ONE
        5-10 min stack while 10 distinct cells cost ten (and 10x the 1.5 GB download).
    """
    table = enumerate_night(date, **{k: v for k, v in kw.items()
                                     if k in ("ra_range", "dec_range", "fields", "fid",
                                              "ut_hour_range")})
    cells = {}
    for r in table:
        cells.setdefault((int(r["field"]), int(r["ccdid"]), int(r["qid"]),
                          int(r["fid"])), []).append(r)
    ranked = sorted(cells.items(), key=lambda kv: -len(kv[1]))[:n_cells]
    print(f"  {len(cells)} cells this night; taking {len(ranked)} by visit count: "
          + ", ".join(f"{k[0]}/c{k[1]:02d}/q{k[2]} ({len(v)})" for k, v in ranked))

    full_frame = kw.get("full_frame", True)
    want = kw.get("want_mask", DEFAULT_WANT)
    rows = []
    for (field, ccdid, qid, fid), visits in ranked:
        visits = sorted(visits, key=lambda r: float(r["obsjd"]))[:n_epochs]
        for r in visits:
            t = {"field": field, "ccdid": ccdid, "qid": qid, "fid": fid,
                 "science_filefracday": int(r["science_filefracday"]),
                 "ut_date": date, "full_frame": int(full_frame)}
            for c in ("obsjd", "ra", "dec", "seeing", "maglimit", "infobits"):
                if c in table.colnames:
                    t[c] = float(r[c]) if c != "infobits" else int(r[c])
            rows.append(t)
    return store.enqueue(con, rows, want, full_frame=full_frame)


def run_batch(con, n_workers=1, batch=32, want_mask=DEFAULT_WANT, **run_kwargs):
    """Claim -> run -> ingest. Safe to kill at any point. Returns counts."""
    code = store.git_sha()
    targets = store.claim(con, want_mask, limit=batch, code_version=code)
    if not targets:
        return {"claimed": 0, "done": 0, "failed": 0, "retryable": 0}

    run_kwargs = dict(run_kwargs)
    run_kwargs.setdefault("streaks_only", not (want_mask & STAGE_STAMPS))
    run_kwargs.setdefault("full_frame", bool(targets[0]["full_frame"]))
    args = [(t, want_mask, run_kwargs) for t in targets]

    counts = {"claimed": len(targets), "done": 0, "failed": 0, "retryable": 0}
    if n_workers > 1:
        _cap_worker_threads(n_workers)         # in the PARENT, before the pool starts
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            results = pool.imap(_harvest_one, args)
            _ingest_stream(con, results, targets, counts, code)
    else:
        _ingest_stream(con, (_harvest_one(a) for a in args), targets, counts, code)
    return counts


def _ingest_stream(con, results, targets, counts, code):
    for i, res in enumerate(results, 1):
        label = res["target_key"]
        if res["error"]:
            store.record_failure(con, label, res["error"], retryable=res["retryable"])
            counts["retryable" if res["retryable"] else "failed"] += 1
            first = res["error"].strip().splitlines()[-1][:120]
            kind = "RETRY" if res["retryable"] else "FAILED"
            print(f"  [{i}/{len(targets)}] {label}: {kind} - {first}")
            continue
        store.ingest(con, res, code_version=code)
        counts["done"] += 1
        print(f"  [{i}/{len(targets)}] {label}: {res.get('n_detections', 0)} detections"
              f" in {res['seconds']}s")


def link_pending_nights(con, dates=None, min_detections=3):
    """Link each UT night INDEPENDENTLY, then novelty-check the tracks.

    PER-NIGHT IS A CORRECTNESS REQUIREMENT, not tidiness. link_tracklets' seed-pair
    filter is only `dt_hr > 0` plus a rate window - there is NO maximum time
    separation - so a pair 24 h apart is admitted at 6.7-133 deg of sky. Feeding it a
    multi-night candidate set fabricates tracks. link.py says "Scope: INTRA-NIGHT" and
    means it; the grouping has to happen here.

    Detections are handed to the linker with row_id REPLACED BY det_uid, so the
    ;-joined `row_ids` a track carries maps back unambiguously. row_id alone restarts
    per exposure and would fuse unrelated detections across the night.
    """
    if dates is None:
        dates = [r[0] for r in con.execute(
            "SELECT DISTINCT ut_date FROM exposures WHERE ut_date IS NOT NULL"
            " ORDER BY ut_date").fetchall()]
    link_run = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    total = 0
    for date in dates:
        rows = con.execute(
            "SELECT d.det_uid, d.ra, d.dec, d.elongation, d.streak_pa, d.streak_route,"
            "       e.obsjd, e.field, e.exposure_id, d.row_id"
            "  FROM detections d JOIN exposures e USING(exposure_id)"
            " WHERE e.ut_date = ? AND d.streak_route = 'SHORT_NEA_CANDIDATE'"
            "   AND d.streak_pa IS NOT NULL", (date,)).fetchall()
        if len(rows) < min_detections:
            continue
        cand = Table({
            "row_id": [r["det_uid"] for r in rows],          # det_uid, see docstring
            "ra": [r["ra"] for r in rows], "dec": [r["dec"] for r in rows],
            "obsjd": [r["obsjd"] for r in rows],
            "streak_pa": [r["streak_pa"] for r in rows],
            "elongation": [r["elongation"] or 0.0 for r in rows],
            "field": [r["field"] for r in rows],
            "route": ["SHORT_NEA_CANDIDATE"] * len(rows),
        })
        tracks = link_from_candidates(cand, min_detections=min_detections)
        if not len(tracks):
            continue
        annotate_track_novelty(tracks)
        by_uid = {r["det_uid"]: r for r in rows}
        for i, t in enumerate(tracks):
            uid = f"{date}:{link_run}:{i}"
            members = []
            for chunk in str(t["row_ids"]).split(";"):
                for duid in chunk.split(";"):
                    src = by_uid.get(duid.strip())
                    if src:
                        members.append({"exposure_id": src["exposure_id"],
                                        "row_id": src["row_id"], "det_uid": duid.strip(),
                                        "obsjd": src["obsjd"], "ra": src["ra"],
                                        "dec": src["dec"], "resid_arcsec": None})
            store.upsert_track(con, {
                "track_uid": uid, "n_det": int(t["n_det"]),
                "n_fields": int(t["n_fields"]), "arc_min": float(t["arc_min"]),
                "rate_arcsec_hr": float(t["rate_arcsec_hr"]),
                "motion_pa_deg": float(t["motion_pa_deg"]),
                "rms_arcsec": float(t["rms_arcsec"]),
                "obsjd_mid": float(t["obsjd_mid"]), "ra": float(t["ra"]),
                "dec": float(t["dec"]),
                "novelty_status": str(t["novelty_status"]),
                "nearest_known": str(t["nearest_known"]),
                "nearest_sep_arcsec": float(t["nearest_sep_arcsec"]),
                "nearest_motion": float(t["nearest_motion"]),
                "rate_ratio": float(t["rate_ratio"]),
            }, members, ut_date=date, link_run=link_run)
            total += 1
        print(f"  {date}: {len(tracks)} track(s) from {len(rows)} SHORT candidates")
    return total


def acquire_lock():
    """One harvester at a time: reset_running() would otherwise steal a live claim."""
    LOCKFILE.parent.mkdir(parents=True, exist_ok=True)
    if LOCKFILE.exists():
        try:
            pid = int(LOCKFILE.read_text().strip())
            os.kill(pid, 0)
            raise RuntimeError(f"another harvester is running (pid {pid}); "
                               f"remove {LOCKFILE} if that is stale")
        except (ValueError, ProcessLookupError, PermissionError):
            pass                                # stale lock, take it
    LOCKFILE.write_text(str(os.getpid()))
    return LOCKFILE


def release_lock():
    try:
        LOCKFILE.unlink()
    except FileNotFoundError:
        pass


def mask_from_branches(names):
    mask = 0
    for n in names:
        if n not in BRANCH_MASKS:
            raise SystemExit(f"unknown branch '{n}'; pick from {list(BRANCH_MASKS)}")
        mask |= BRANCH_MASKS[n]
    return mask or DEFAULT_WANT


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m ztf_data.harvest")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init")

    e = sub.add_parser("enqueue")
    e.add_argument("--date", required=True)
    e.add_argument("--fields", type=int, nargs="*")
    e.add_argument("--fid", type=int, default=2)
    e.add_argument("--ra", type=float, nargs=2)
    e.add_argument("--dec", type=float, nargs=2)
    e.add_argument("--hours", type=float, nargs=2)
    e.add_argument("--cadence", help="NxM = N cells x M epochs (the linkable shape)")
    e.add_argument("--max-targets", type=int)
    e.add_argument("--branches", default="motion")
    e.add_argument("--central", action="store_true", help="central-1000 instead of full")

    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--max-batches", type=int, default=1)
    r.add_argument("--branches", default="motion")

    ln = sub.add_parser("link")
    ln.add_argument("--date")

    s = sub.add_parser("status")
    s.add_argument("--check", action="store_true")

    rq = sub.add_parser("requeue")
    rq.add_argument("--failed", action="store_true")

    a = p.parse_args(argv)
    con = store.init(store.connect())

    if a.cmd == "init":
        print(f"survey.db ready at {store.DB_PATH}")
        return

    if a.cmd == "status":
        print("queue:", store.status_counts(con))
        if a.check:
            for k, v in store.integrity(con).items():
                flag = "" if (v == 0 or v == "ok") else "  <-- PROBLEM"
                print(f"  {k}: {v}{flag}")
        return

    if a.cmd == "requeue":
        with con:
            n = con.execute("UPDATE targets SET status='pending', attempts=0"
                            " WHERE status IN ('failed','skipped')").rowcount
        print(f"requeued {n} target(s)")
        return

    if a.cmd == "enqueue":
        want = mask_from_branches(a.branches.split(","))
        kw = dict(fields=a.fields, fid=a.fid, ra_range=tuple(a.ra) if a.ra else None,
                  dec_range=tuple(a.dec) if a.dec else None,
                  ut_hour_range=tuple(a.hours) if a.hours else None,
                  full_frame=not a.central, want_mask=want)
        if a.cadence:
            n_cells, n_epochs = (int(x) for x in a.cadence.lower().split("x"))
            n = enqueue_cadence(con, a.date, n_cells=n_cells, n_epochs=n_epochs, **kw)
        else:
            n = enqueue_night(con, a.date, max_targets=a.max_targets, **kw)
        print(f"enqueued {n} new target(s); queue: {store.status_counts(con)}")
        return

    if a.cmd == "link":
        lock = acquire_lock()
        try:
            n = link_pending_nights(con, dates=[a.date] if a.date else None)
            print(f"{n} track(s) linked")
        finally:
            release_lock()
        return

    if a.cmd == "run":
        want = mask_from_branches(a.branches.split(","))
        acquire_lock()
        try:
            n = store.reset_running(con)
            if n:
                print(f"recovered {n} target(s) stuck in 'running' from a previous kill")
            for b in range(a.max_batches):
                print(f"batch {b + 1}/{a.max_batches}:")
                c = run_batch(con, n_workers=a.workers, batch=a.batch, want_mask=want)
                print(f"  -> {c}")
                if c["claimed"] == 0:
                    print("  nothing left to claim")
                    break
            print("queue:", store.status_counts(con))
        finally:
            release_lock()
        return


if __name__ == "__main__":
    main()
