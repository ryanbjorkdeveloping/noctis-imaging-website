/* survey-zoom.js — real pixels on the all-sky survey map.
 *
 * THE GAP THIS CLOSES. survey-map.js draws footprints and centre markers over a
 * photographic all-sky HiPS base. That is honest and cheap, but it means zooming in
 * shows you DSS, not OUR data: there was no way to look at a faint object the
 * pipeline actually detected without leaving the page. This module makes the map
 * progressive — stay wide and you get the survey-scale picture, zoom past a
 * threshold and every sky cell in view loads its OWN deep reference co-add and its
 * OWN official difference image, exactly the two layers cell-aladin.html shows, on
 * the same shared TAN grid ui/build_cell_fits.py baked them onto.
 *
 * WHAT IT READS (all already on disk, nothing new to build):
 *   data/survey/cells/index.json                    which cells have baked imagery
 *   data/survey/views/cells.json                    every cell + corners + epochs
 *   data/survey/cells/<key>/fits/manifest.json      per-cell cuts + epoch FITS list
 *   data/survey/exposures/<id>.json                 that epoch's detections
 *
 * WHAT IT OWNS: the cell-footprint overlay, the per-cell image layers, the zoomed
 * detection markers, and the #svy-cell-hud element. It does not touch survey-map.js's
 * exposure overlays or catalog.
 *
 * CONTRACTS IT USES (read-only): window.__aladin / window.A (survey-map.js sets
 * these inside A.init.then, so we poll), window.__svyEmitDetection (survey-list.js)
 * and window.__svySelectExposure (survey-map.js).
 *
 * CALIBRATION IS COPIED, NOT REINVENTED. The cut formulas below are cell-aladin.js's,
 * applied to each cell's own manifest stats. In particular DIFF_N_SIGMA must stay
 * equal to ui/build_cell_fits.py's CEILING_SIGMA — the diff FITS is already
 * NaN-floored and clipped at build time, and a cut wider than the file's own range
 * just wastes contrast.
 */
(function () {
  "use strict";
  if (window.__svyZoomBooted) return;
  window.__svyZoomBooted = true;

  var BASE = (window.__ztfDataBase || "") + "data/survey/";
  var CELLS_INDEX = BASE + "cells/index.json";
  var CELLS_VIEW = BASE + "views/cells.json";

  /* Below this field of view we load pixels. A ZTF quadrant is ~0.83 deg across, so
     1.8 deg frames one cell with its neighbours still visible — the point at which
     footprint outlines stop being informative and you want the actual image. */
  var IMAGERY_FOV = 1.8;
  /* Each cell costs one ~4.2 MB reference plus one ~4.2 MB difference. Three at once
     is the most that can be usefully on screen at this zoom. */
  var MAX_CELLS = 3;
  /* Detections are fetched per exposure; a cell can have 16 epochs. Four most recent
     is enough to see what is there without 16 round trips on every pan. */
  var MAX_EPOCH_FETCH = 4;
  var DEBOUNCE_MS = 260;

  /* cell-aladin.js's constants, verbatim. */
  var REF_BLACK_SIGMA = 3.0, REF_WHITE_SIGMA = 300, DIFF_N_SIGMA = 20;
  var ZTF_CHANGE = ["#5a96ff", "#000000", "#000000", "#000000", "#ff783c"];

  var aladin = null, A = null;
  var cells = [];                 // merged view+stack rows, only ones with imagery
  var byKey = {};
  var loaded = {};                // cell_key -> {ref, diff, manifest}
  var manifestCache = {};
  var exposureCache = {};
  var markerCat = null;
  var enabled = true;
  var footprintsOn = true;
  var lastFov = null;
  var timer = null;
  var pendingNote = "";
  var lastTally = { real: 0, bogus: 0, unevaluated: 0 };
  var showBogus = true, showUneval = true;
  try {
    showBogus = localStorage.getItem("svy-show-bogus") !== "0";
    showUneval = localStorage.getItem("svy-show-uneval") !== "0";
  } catch (_) {}

  try { enabled = localStorage.getItem("svy-imagery") !== "0"; } catch (_) {}

  function esc(s) {
    return String(s === null || s === undefined ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function fetchJSON(u) {
    return fetch(u).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status + " " + u);
      return r.json();
    });
  }
  var FILTER_NAME = { 1: "g-band", 2: "r-band", 3: "i-band" };
  function fieldLabel(c) {
    return "Field " + c.field + " · " + (FILTER_NAME[Number(c.fid)] || ("filter " + c.fid));
  }

  /* Great-circle separation in degrees. A flat |dRA| is wrong at high declination and
     these cells run from dec -12 to +31, so the cos(dec) term is doing real work. */
  function sep(ra1, dec1, ra2, dec2) {
    var d2r = Math.PI / 180;
    var a = dec1 * d2r, b = dec2 * d2r, dl = (ra1 - ra2) * d2r;
    var v = Math.sin(a) * Math.sin(b) + Math.cos(a) * Math.cos(b) * Math.cos(dl);
    return Math.acos(Math.max(-1, Math.min(1, v))) / d2r;
  }

  function fov() {
    try {
      var f = aladin.getFov();
      return Math.max(f[0], f[1]);
    } catch (_) { return null; }
  }
  function centre() {
    try {
      var c = aladin.getRaDec();
      return { ra: c[0], dec: c[1] };
    } catch (_) { return null; }
  }

  /* ─────────────────────────────────────────────────────── the HUD ───── */
  var hud = null;
  function buildHud() {
    hud = document.createElement("div");
    hud.id = "svy-cell-hud";
    hud.innerHTML =
      '<div class="hud-line" id="svy-hud-state"></div>' +
      '<div id="svy-hud-cells"></div>' +
      '<div class="hud-ctl">' +
      '<label><input type="checkbox" id="svy-hud-bogus"> show bogus (circled)</label>' +
      '<label><input type="checkbox" id="svy-hud-uneval"> show not-evaluated</label>' +
      '<label><input type="checkbox" id="svy-hud-img"> load imagery when zoomed in</label>' +
      '<label><input type="checkbox" id="svy-hud-fp" checked> field outlines</label>' +
      "</div>";
    /* #map-panel is `display:contents` at desktop widths, so mounting in there
       leaves the HUD in its own bottom-right corner of the map exactly as
       before. At compact widths that wrapper becomes ONE scrollable panel
       holding the HUD and the map key together, behind the toolbar's `info`
       button — a phone-sized map cannot carry two permanent corner surfaces.
       Falls back to #map-wrap if the wrapper is ever removed. */
    var wrap = document.getElementById("map-panel") ||
               document.getElementById("map-wrap") || document.body;
    wrap.appendChild(hud);
    var imgBox = hud.querySelector("#svy-hud-img");
    imgBox.checked = enabled;
    imgBox.addEventListener("change", function () {
      enabled = imgBox.checked;
      try { localStorage.setItem("svy-imagery", enabled ? "1" : "0"); } catch (_) {}
      if (!enabled) unloadAll();
      schedule(0);
    });
    var bogusBox = hud.querySelector("#svy-hud-bogus");
    bogusBox.checked = showBogus;
    bogusBox.addEventListener("change", function () {
      showBogus = bogusBox.checked;
      try { localStorage.setItem("svy-show-bogus", showBogus ? "1" : "0"); } catch (_) {}
      refreshMarkers();
    });
    var unevalBox = hud.querySelector("#svy-hud-uneval");
    unevalBox.checked = showUneval;
    unevalBox.addEventListener("change", function () {
      showUneval = unevalBox.checked;
      try { localStorage.setItem("svy-show-uneval", showUneval ? "1" : "0"); } catch (_) {}
      refreshMarkers();
    });
    var fpBox = hud.querySelector("#svy-hud-fp");
    fpBox.addEventListener("change", function () {
      footprintsOn = fpBox.checked;
      applyFootprintVisibility();
    });
  }

  function hudState(msg) {
    var el = document.getElementById("svy-hud-state");
    if (el) el.innerHTML = msg;
  }

  function hudCells() {
    var host = document.getElementById("svy-hud-cells");
    if (!host) return;
    var keys = Object.keys(loaded);
    if (!keys.length) { host.innerHTML = ""; return; }
    host.innerHTML = keys.map(function (k) {
      var c = byKey[k], st = loaded[k];
      var ep = st.manifest ? (st.manifest.epochs || []).length : (c.n_epochs || 0);
      return '<div class="hud-cell">' +
        '<b>' + esc(fieldLabel(c)) + "</b>" +
        '<span class="hud-sub">c' + esc(c.ccdid) + "q" + esc(c.qid) + " · " +
        ep + " epoch" + (ep === 1 ? "" : "s") +
        (st.ready ? "" : " · loading…") + "</span>" +
        '<a class="hud-open" href="cell-aladin.html?key=' + encodeURIComponent(k) +
        '" target="_blank" rel="noopener">open this field’s viewer &rarr;</a>' +
        "</div>";
    }).join("");
  }

  /* ────────────────────────────────────── cell footprints (all fields) ── */
  var fpOverlay = null, fpCat = null;
  function drawFootprints(all) {
    if (!A.graphicOverlay) return;
    fpOverlay = A.graphicOverlay({ color: "#7ae2ff", lineWidth: 1, name: "Sky cells" });
    aladin.addOverlay(fpOverlay);
    all.forEach(function (c) {
      if (!c.corners || c.corners.length !== 4) return;
      try { fpOverlay.add(A.polygon(c.corners)); } catch (_) {}
    });
    /* One clickable dot per FIELD, distinct from survey-map.js's per-EXPOSURE
       markers: a cell is the unit the imagery is baked per, and at wide zoom a
       cell's 10-16 exposure markers all sit on top of each other anyway. */
    fpCat = A.catalog({
      name: "Sky cells", sourceSize: 14, color: "#7ae2ff",
      shape: function (source, ctx) {
        var x = source.x, y = source.y;
        if (x === undefined || y === undefined) return;
        var has = source.data && source.data.hasImagery;
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, 6, 0, 2 * Math.PI);
        ctx.lineWidth = 3; ctx.strokeStyle = "rgba(5,7,12,0.85)"; ctx.stroke();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = has ? "#7ae2ff" : "#55617e";
        ctx.setLineDash(has ? [] : [2, 2]);
        ctx.stroke();
        ctx.restore();
      }
    });
    aladin.addCatalog(fpCat);
    var srcs = all.filter(function (c) { return c.ra !== null && c.dec !== null; })
      .map(function (c) {
        return A.source(c.ra, c.dec, {
          cell_key: c.cell_key, hasImagery: !!c.hasImagery,
          field: c.field, epochs: c.n_epochs
        });
      });
    if (srcs.length) fpCat.addSources(srcs);
  }
  function applyFootprintVisibility() {
    [fpOverlay, fpCat].forEach(function (o) {
      if (!o) return;
      try { footprintsOn ? o.show() : o.hide(); } catch (_) {}
    });
  }

  /* ───────────────────────────────────────────── per-cell image layers ── */
  function manifest(key) {
    if (manifestCache[key]) return manifestCache[key];
    manifestCache[key] = fetchJSON(BASE + "cells/" + key + "/fits/manifest.json");
    return manifestCache[key];
  }

  function loadCell(key) {
    if (loaded[key]) return;
    var c = byKey[key];
    if (!c) return;
    loaded[key] = { ready: false, layers: [] };
    hudCells();
    manifest(key).then(function (man) {
      if (!loaded[key]) return;                  // panned away while fetching
      loaded[key].manifest = man;
      var eps = (man.epochs || []).slice().sort(function (a, b) {
        return (a.obsjd || 0) - (b.obsjd || 0);
      });
      var latest = eps.length ? eps[eps.length - 1] : null;
      loaded[key].epochs = eps;

      var refName = "svy-ref-" + key;
      var refLo = man.ref_sky_mu + REF_BLACK_SIGMA * man.ref_sky_sigma;
      var refHi = man.ref_sky_mu + REF_WHITE_SIGMA * man.ref_sky_sigma;
      var refLayer = A.image(BASE + "cells/" + key + "/fits/" + man.ref, {
        name: fieldLabel(c) + " — deep reference",
        colormap: "grayscale", stretch: "asinh", minCut: refLo, maxCut: refHi,
        successCallback: function () {
          /* fitsrs installs its OWN auto-cuts when parsing finishes, clobbering
             whatever was passed in. Re-applying here is the documented fix. */
          var il = layer(refName);
          if (il) { try { il.setCuts(refLo, refHi); il.setOpacity(1); } catch (_) {} }
          markReady(key);
        },
        errorCallback: function (m) { console.warn("survey-zoom: ref failed for " + key, m); markReady(key); }
      });
      try { aladin.setOverlayImageLayer(refLayer, refName); loaded[key].layers.push(refName); } catch (_) {}

      if (latest) {
        var diffName = "svy-diff-" + key;
        var cut = DIFF_N_SIGMA * (man.diff_sigma || 4);
        var diffLayer = A.image(BASE + "cells/" + key + "/fits/" + latest.fits, {
          name: fieldLabel(c) + " — difference (" + (latest.ut_date || "") + ")",
          colormap: "ztf-change", stretch: "linear", minCut: -cut, maxCut: cut,
          successCallback: function () {
            var il = layer(diffName);
            if (il) { try { il.setCuts(-cut, cut); il.setOpacity(0.85); } catch (_) {} }
          },
          errorCallback: function (m) { console.warn("survey-zoom: diff failed for " + key, m); }
        });
        try { aladin.setOverlayImageLayer(diffLayer, diffName); loaded[key].layers.push(diffName); } catch (_) {}
      }
      loadMarkers(key, eps);
    }).catch(function (err) {
      console.warn("survey-zoom: no manifest for " + key, err);
      delete loaded[key];
      hudCells();
    });
  }

  /* The coordinate grid is the right default on an all-sky map and the wrong one
     over pixels — at 0.25 deg it draws heavy lines straight across the sources you
     zoomed in to look at. Dim it while imagery is up, restore it on the way out.
     Dimmed, not disabled: it still carries orientation. */
  var gridDimmed = null;
  function setGrid(dim) {
    if (gridDimmed === dim) return;
    gridDimmed = dim;
    try {
      aladin.setCooGrid(dim
        ? { enabled: true, showLabels: false, thickness: 1, opacity: 0.22 }
        : { enabled: true, showLabels: true, thickness: 1, opacity: 0.8 });
    } catch (_) {}
  }

  function layer(name) {
    try { return aladin.getOverlayImageLayer(name); } catch (_) { return null; }
  }
  function markReady(key) {
    if (loaded[key]) { loaded[key].ready = true; hudCells(); }
  }

  function unloadCell(key) {
    var st = loaded[key];
    if (!st) return;
    (st.layers || []).forEach(function (n) {
      try { aladin.removeImageLayer(n); } catch (_) {}
    });
    delete loaded[key];
    hudCells();
    refreshMarkers();
  }
  function unloadAll() {
    Object.keys(loaded).forEach(unloadCell);
  }

  /* ──────────────────────────────────────── detections over the pixels ── */
  function exposure(id) {
    if (exposureCache[id]) return exposureCache[id];
    exposureCache[id] = fetchJSON(BASE + "exposures/" + id + ".json");
    return exposureCache[id];
  }

  function loadMarkers(key, eps) {
    var pick = eps.slice(-MAX_EPOCH_FETCH);
    Promise.all(pick.map(function (e) {
      return exposure(e.exposure_id).catch(function () { return null; });
    })).then(function (list) {
      if (!loaded[key]) return;
      loaded[key].exposures = list.filter(Boolean);
      refreshMarkers();
    });
  }

  /* Repeat visits measure the same star again and again; plotting all of them stacks
     4 reticles on one pixel. Dedupe on position, keep the highest-SNR row, and record
     how many visits saw it so the tooltip can say so. */
  function refreshMarkers() {
    if (!markerCat) return;
    try { markerCat.removeAll(); } catch (_) {}
    var seen = {}, order = [];
    Object.keys(loaded).forEach(function (k) {
      (loaded[k].exposures || []).forEach(function (ex) {
        (ex.detections || []).forEach(function (d) {
          if (d.ra === null || d.dec === null) return;
          var id = d.ra.toFixed(4) + "," + d.dec.toFixed(4);
          var prev = seen[id];
          if (!prev) {
            seen[id] = { d: d, ex: ex, visits: 1 };
            order.push(id);
          } else {
            prev.visits++;
            if ((d.snr || 0) > (prev.d.snr || 0)) { prev.d = d; prev.ex = ex; }
          }
        });
      });
    });
    /* Counted BEFORE the filter, so hiding a tier never changes the tally the reader
       is being shown - the numbers describe the sky, the checkboxes describe the view. */
    var tally = { real: 0, bogus: 0, unevaluated: 0 };
    order.forEach(function (id) {
      var k = seen[id].d.realness;
      if (tally[k] !== undefined) tally[k]++;
    });
    lastTally = tally;

    var srcs = order.filter(function (id) {
      var k = seen[id].d.realness;
      if (k === "bogus") return showBogus;
      if (k === "unevaluated") return showUneval || seen[id].d.category !== "none";
      return true;                                   // real is never hidden
    }).map(function (id) {
      var r = seen[id];
      return A.source(r.d.ra, r.d.dec, {
        row_id: r.d.row_id, det_uid: r.d.det_uid, cat: r.d.category,
        realness: r.d.realness, realness_by: r.d.realness_by,
        sign: r.d.sign, snr: r.d.snr, visits: r.visits,
        verdict: r.d.final_verdict, type: r.d.type,
        pathB_matched: r.d.pathB_matched, braai_pass: r.d.braai_pass,
        __det: r.d, __ex: r.ex
      });
    });
    if (srcs.length) markerCat.addSources(srcs);
    if (Object.keys(loaded).length) {
      var n = Object.keys(loaded).length;
      hudState('<b>' + lastTally.real.toLocaleString() + " real</b> · " +
        lastTally.bogus.toLocaleString() + " bogus · " +
        lastTally.unevaluated.toLocaleString() + " not evaluated" +
        '<span class="hud-dim"> — over ' + n + " field" + (n === 1 ? "" : "s") +
        " of real pixels</span>" + pendingNote);
    }
  }

  var CAT_COLOR = {
    recovery: "#d9c25a", candidate: "#e0a458",
    verdict: "#4fb3bf", none: "#8891a8"
  };
  var BOGUS_COLOR = "#6b7488";        // dimmer than --processed: a rejection recedes
  var UNEVAL_COLOR = "#4a5064";

  /* ONE marker, TWO facts, and they must stay separable at a glance:
       WHAT it is   -> hue, from the honesty category (recovery / candidate / verdict)
       WHETHER a model called it real -> SHAPE.
     Shape carries the real/bogus axis because it survives colour-blindness and it
     survives being drawn over a saturated star, which a hue difference does not.

       real         BOLD corner brackets + a glow. Loud on purpose.
       candidate    plain corner brackets, no glow — accepted as a streak, unconfirmed.
       bogus        a thin CIRCLE. Closed, quiet, unmistakably a different shape.
       unevaluated  a small dotted circle: nothing looked at it, so it asserts nothing.

     The word "bogus" is the pipeline's own (braai's gate, DeepStreaks' rb), and in
     THIS store every bogus row is the streak cascade saying "not a real streak" —
     which is not the same claim as "not a real object". realness_by carries the
     specific reason into the tooltip and the drawer so the circle is never read as
     a broader verdict than the branch actually made. */
  function drawReticle(source, ctx) {
    var x = source.x, y = source.y;
    if (x === undefined || y === undefined) return;
    var d = source.data || {};
    var real = d.realness === "real";
    var bogus = d.realness === "bogus";
    var col = bogus ? BOGUS_COLOR
      : (d.realness === "unevaluated" && d.cat === "none") ? UNEVAL_COLOR
        : (CAT_COLOR[d.cat] || CAT_COLOR.none);

    ctx.save();
    if (bogus) {
      circle(ctx, x, y, 6.5, "rgba(5,7,12,0.8)", 2.6);
      circle(ctx, x, y, 6.5, col, 1);
      ctx.restore();
      return;
    }
    if (d.realness === "unevaluated" && d.cat === "none") {
      ctx.setLineDash([1.6, 2.4]);
      circle(ctx, x, y, 4, "rgba(5,7,12,0.7)", 2.2);
      circle(ctx, x, y, 4, col, 1);
      ctx.restore();
      return;
    }

    /* An open reticle, never a filled dot: the source pixel underneath is the whole
       reason for loading the FITS, and a marker that hides it defeats the feature. */
    var r = real ? (d.cat === "recovery" ? 12 : 11) : 9;
    ctx.lineWidth = 3.4;
    ctx.strokeStyle = "rgba(5,7,12,0.85)";
    bracket(ctx, x, y, r);
    if (real) {
      // the emphasis: a halo in the marker's own hue, so a real detection reads as
      // lit rather than merely thicker
      ctx.shadowColor = col;
      ctx.shadowBlur = 8;
    }
    ctx.lineWidth = real ? 2.2 : 1.4;
    ctx.strokeStyle = col;
    bracket(ctx, x, y, r);
    if (real) {
      ctx.shadowBlur = 0;
      // an inner tick set marks the exact pixel without covering it
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(x - 3.5, y); ctx.lineTo(x - 1.5, y);
      ctx.moveTo(x + 1.5, y); ctx.lineTo(x + 3.5, y);
      ctx.stroke();
    }
    if (d.cat === "recovery") {           // the one category worth an outer tick
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(x - r - 4, y); ctx.lineTo(x - r - 1, y);
      ctx.moveTo(x + r + 1, y); ctx.lineTo(x + r + 4, y);
      ctx.stroke();
    }
    ctx.restore();
  }
  function circle(ctx, x, y, r, stroke, w) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.lineWidth = w;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }
  function bracket(ctx, x, y, r) {
    var a = Math.round(r * 0.55);
    ctx.beginPath();
    ctx.moveTo(x - r, y - r + a); ctx.lineTo(x - r, y - r); ctx.lineTo(x - r + a, y - r);
    ctx.moveTo(x + r - a, y - r); ctx.lineTo(x + r, y - r); ctx.lineTo(x + r, y - r + a);
    ctx.moveTo(x + r, y + r - a); ctx.lineTo(x + r, y + r); ctx.lineTo(x + r - a, y + r);
    ctx.moveTo(x - r + a, y + r); ctx.lineTo(x - r, y + r); ctx.lineTo(x - r, y + r - a);
    ctx.stroke();
  }

  /* ─────────────────────────────────────────────────── the zoom driver ── */
  function schedule(ms) {
    if (timer) window.clearTimeout(timer);
    timer = window.setTimeout(refresh, ms === undefined ? DEBOUNCE_MS : ms);
  }

  function refresh() {
    var f = fov(), c = centre();
    if (f === null || !c) return;
    lastFov = f;

    if (!enabled) {
      setGrid(false);
      hudState("Imagery off — footprints and markers only.");
      return;
    }
    if (f > IMAGERY_FOV) {
      setGrid(false);
      if (Object.keys(loaded).length) unloadAll();
      hudState("Zoom in past " + IMAGERY_FOV + "&deg; to load this field’s real " +
        "pixels. <span class=\"hud-dim\">" + cells.length + " fields have imagery.</span>");
      return;
    }

    /* A cell centre can sit outside the viewport while the cell still covers it, so
       the radius is half the view plus half a quadrant. */
    var reach = f * 0.5 + 0.5;
    var near = cells.filter(function (x) {
      return sep(c.ra, c.dec, x.ra, x.dec) <= reach;
    }).sort(function (a, b) {
      return sep(c.ra, c.dec, a.ra, a.dec) - sep(c.ra, c.dec, b.ra, b.dec);
    }).slice(0, MAX_CELLS);

    var want = {};
    near.forEach(function (x) { want[x.cell_key] = true; });
    Object.keys(loaded).forEach(function (k) { if (!want[k]) unloadCell(k); });
    near.forEach(function (x) { loadCell(x.cell_key); });
    setGrid(near.length > 0);

    /* Distinguish "empty sky" from "a field whose frames we deliberately refuse to
       stack" — they look identical on screen and only one is worth chasing. The note
       is appended even when a neighbouring field DID load, or a reader who clicked
       the unbuildable field would silently get its neighbour's pixels instead. */
    var over = Object.keys(byKey).map(function (k) { return byKey[k]; })
      .filter(function (x) { return !x.hasImagery && sep(c.ra, c.dec, x.ra, x.dec) <= reach; })[0];
    var note = over
      ? '<div class="hud-warn"><b>' + esc(fieldLabel(over)) + "</b> has no imagery: " +
        esc(over.skipReason ||
          "its frames could not be identified, so stacking them would mix sky") + "</div>"
      : "";

    if (!near.length) {
      hudState(note || "No imagery at this position. " +
        "<span class=\"hud-dim\">Pan to a field outline.</span>");
    } else if (note) {
      pendingNote = note;
    } else {
      pendingNote = "";
    }
  }

  /* ────────────────────────────────────────────────────────── boot ────── */
  function boot() {
    A = window.A;
    aladin = window.__aladin;

    try { aladin.addColormap("ztf-change", ZTF_CHANGE); } catch (e) {
      console.warn("survey-zoom: addColormap failed; difference layers fall back to magma", e);
      ZTF_CHANGE = null;
    }

    buildHud();

    markerCat = A.catalog({
      name: "ZTF detections (zoomed)", sourceSize: 18,
      color: CAT_COLOR.none, shape: drawReticle
    });
    if (!markerCat._shapeOperatesOnCtx) {
      /* Same fallback cell-aladin.js uses if a future Aladin build drops the
         function-valued shape promotion: plain circles beat no markers. */
      try { markerCat.updateShape({ shape: "circle", sourceSize: 12 }); } catch (_) {}
    }
    aladin.addCatalog(markerCat);

    /* NOT aladin.on("objectClicked") — that is a single-slot callback and would
       replace survey-map.js's exposure handler (or be replaced by it, depending on
       which module finished loading its JSON first). survey-map.js owns the one
       registration and fans out through this list. */
    window.__svyOnObjectClicked = window.__svyOnObjectClicked || [];
    window.__svyOnObjectClicked.push(function (s) {
      if (!s || !s.data) return;
      if (s.data.cell_key) {                      // a field dot: fly into it
        flyTo(s.data.cell_key);
        return;
      }
      if (s.data.__det && window.__svyEmitDetection) {
        window.__svyEmitDetection(s.data.__det, s.data.__ex);
      }
    });

    Promise.all([
      fetchJSON(CELLS_VIEW),
      fetchJSON(CELLS_INDEX).catch(function () { return { stacks: [], skipped: [] }; })
    ]).then(function (res) {
      var rows = res[0].rows || [];
      var stacks = {};
      (res[1].stacks || []).forEach(function (s) { stacks[s.cell_key] = s; });

      var all = rows.map(function (r) {
        var s = stacks[r.cell_key];
        return {
          cell_key: r.cell_key, field: r.field, ccdid: r.ccdid, qid: r.qid, fid: r.fid,
          ra: r.ra, dec: r.dec, corners: r.corners,
          n_epochs: (r.epochs || []).length,
          hasImagery: !!s
        };
      });
      all.forEach(function (c) { byKey[c.cell_key] = c; });
      cells = all.filter(function (c) { return c.hasImagery; });

      drawFootprints(all);
      window.__svyCells = all;

      (res[1].skipped || []).forEach(function (sk) {
        var c = byKey[sk.cell_key];
        if (c) c.skipReason = sk.reason || sk.note || "cannot be built";
      });
      var skipped = (res[1].skipped || []).length;
      hudState("Zoom in past " + IMAGERY_FOV + "&deg; to load a field’s real pixels. " +
        "<span class=\"hud-dim\">" + cells.length + " of " + all.length +
        " fields have imagery" + (skipped ? " · " + skipped + " cannot be built" : "") +
        ".</span>");

      try {
        aladin.on("zoomChanged", function () { schedule(); });
        aladin.on("positionChanged", function () { schedule(); });
      } catch (_) {}
      schedule(600);
    }).catch(function (err) {
      hudState('<span class="hud-dim">Could not load the cell index: ' + esc(err) + "</span>");
    });
  }

  function flyTo(key) {
    var c = byKey[key];
    if (!c) return;
    try { aladin.gotoRaDec(c.ra, c.dec); } catch (_) {}
    try { aladin.setFoV(1.1); } catch (_) {}
    schedule(120);
  }
  window.__svyFlyToCell = flyTo;

  /* survey-map.js assigns window.__aladin inside A.init.then, so it can still be null
     when this file parses. Same poll pattern as hips-picker.js. */
  (function wait() {
    if (window.A && window.__aladin) { boot(); return; }
    window.setTimeout(wait, 80);
  })();
})();
