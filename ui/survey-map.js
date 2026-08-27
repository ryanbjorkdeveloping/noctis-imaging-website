/* survey-map.js — the all-sky map of every processed exposure.
 *
 * Owns: the Aladin instance, the footprint overlays, the summary chips, and the
 * `ztf:exposure-select` event. Loads only data/survey/index.json (~25 KB for the
 * whole survey) at boot; per-exposure detections are fetched on click by
 * survey-list.js. There is no FITS on this page.
 *
 * EVENTS OUT
 *   ztf:exposure-select  {exposure_id, exposure}   <- survey-list.js listens
 * EVENTS IN
 *   ztf:detection-navigate {ra, dec, fov, row_id}  <- nav.js also listens; we only
 *                                                     use it to keep the map in sync
 */
(function () {
  "use strict";
  if (window.__svyMapBooted) return;
  window.__svyMapBooted = true;

  var INDEX_URL = (window.__ztfDataBase || "") + "data/survey/index.json";
  var SUMMARY_URL = (window.__ztfDataBase || "") + "data/survey/summary.json";

  // one overlay per honesty class -> per-class colour, and a legend that matches
  var CLASS_COLOR = {
    recovery: "#d9c25a",
    candidates: "#e0a458",
    verdicts: "#4fb3bf",
    processed: "#55617e"
  };

  var aladin = null;
  var index = null;
  var byId = {};

  function status(msg) {
    var el = document.getElementById("map-status");
    if (el) el.textContent = msg;
  }

  function esc(s) {
    return String(s === null || s === undefined ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function chips(summary) {
    var host = document.getElementById("summary-chips");
    if (!host || !summary) return;
    var c = summary.candidates || {};
    var v = summary.verdicts || {};
    var u = summary.novelty_unchecked || {};
    var items = [
      ["", summary.n_exposures + " exposures", summary.n_nights + " nights"],
      ["", summary.n_detections_total.toLocaleString() + " detections",
        "showing " + summary.n_detections_shown.toLocaleString()],
      ["recovery", (summary.recoveries || {}).count + " recoveries",
        "known objects, found blind"],
      ["candidate", c.per_detection + " candidate detections",
        c.tracks_unconfirmed + " unconfirmed tracks"],
      ["verdict", v.braai_pass + " real point sources", v.typed + " typed"]
    ];
    // an outage is its own chip, never folded into candidates
    if (u.detections || u.tracks) {
      items.push(["unchecked", u.detections + " novelty unchecked",
        "SkyBoT unreachable — unknown, not novel"]);
    }
    host.innerHTML = items.map(function (it) {
      return '<span class="chip"' + (it[0] ? ' data-cls="' + it[0] + '"' : "") +
        ' title="' + esc(it[2]) + '"><b>' + esc(it[1]) + "</b></span>";
    }).join("");
  }

  function selectExposure(id) {
    var e = byId[id];
    if (!e) return;
    fetch((window.__ztfDataBase || "") + "data/survey/exposures/" + encodeURIComponent(id) + ".json")
      .then(function (r) { return r.json(); })
      .then(function (ex) {
        window.dispatchEvent(new CustomEvent("ztf:exposure-select", {
          detail: { exposure_id: id, exposure: ex, summary: e }
        }));
        if (aladin && e.ra !== null && e.dec !== null) {
          aladin.gotoRaDec(e.ra, e.dec);
          // 1.5 deg, not 2.0: survey-zoom.js loads a field's own reference and
          // difference images below 1.8 deg, and a quadrant is ~0.83 deg across. At
          // 2.0 the reader selected an exposure and landed just OUTSIDE the zoom that
          // would have shown them its pixels.
          if (aladin.setFoV) aladin.setFoV(1.5);
        }
      })
      .catch(function (err) { status("could not load exposure " + id + ": " + err); });
  }
  window.__svySelectExposure = selectExposure;

  function draw() {
    var A = window.A;
    var overlays = {};
    Object.keys(CLASS_COLOR).forEach(function (k) {
      if (!A.graphicOverlay) return;
      overlays[k] = A.graphicOverlay({ color: CLASS_COLOR[k], lineWidth: 2, name: k });
      aladin.addOverlay(overlays[k]);
    });

    var drewPoly = 0;
    index.exposures.forEach(function (e) {
      var o = overlays[e["class"]] || overlays.processed;
      if (o && A.polygon && e.corners && e.corners.length === 4) {
        try {
          o.add(A.polygon(e.corners));
          drewPoly++;
        } catch (err) { /* keep going: a bad footprint must not kill the map */ }
      }
    });

    // A ZTF quadrant is ~0.8 deg across; at an all-sky field of view a polygon is
    // sub-pixel. The centre markers are what make the survey visible at all, and
    // they carry the click target.
    //
    // They are drawn per-source so the marker carries the SAME class colour as the
    // legend. Without this the markers are one flat colour and the legend is a lie at
    // exactly the zoom where the polygons are too small to see. Aladin v3.8.2 promotes
    // a function-valued `shape` to shapeFn and, when its arity > 1, calls it with
    // (source, ctx, viewParams) - hit-testing stays a fixed box around the centre, so
    // a custom draw cannot break clicking.
    var cat = A.catalog({
      name: "Exposures", sourceSize: 12, color: "#9fb0d8",
      shape: function (source, ctx) {
        var cls = (source && source.data && source.data.cls) || "processed";
        var col = CLASS_COLOR[cls] || CLASS_COLOR.processed;
        var x = source.x, y = source.y;
        if (x === undefined || y === undefined) return;
        var r = cls === "processed" ? 3.5 : 5;
        ctx.save();
        // dark under-stroke so a marker stays legible over a bright DSS star
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(5,7,12,0.85)";
        ctx.strokeRect(x - r, y - r, 2 * r, 2 * r);
        ctx.lineWidth = cls === "processed" ? 1 : 1.8;
        ctx.strokeStyle = col;
        ctx.strokeRect(x - r, y - r, 2 * r, 2 * r);
        if (cls === "recovery") {           // the one category worth an extra tick
          ctx.beginPath();
          ctx.moveTo(x - r - 3, y); ctx.lineTo(x - r - 1, y);
          ctx.moveTo(x + r + 1, y); ctx.lineTo(x + r + 3, y);
          ctx.stroke();
        }
        ctx.restore();
      }
    });
    aladin.addCatalog(cat);
    var srcs = index.exposures.filter(function (e) {
      return e.ra !== null && e.dec !== null;
    }).map(function (e) {
      return A.source(e.ra, e.dec, {
        id: e.id, cls: e["class"], key: e.key,
        detections: e.n_det, short: e.n_short, date: e.ut_date
      });
    });
    if (srcs.length) cat.addSources(srcs);

    // Aladin keeps exactly ONE callback per event name (view.aladin
    // .callbacksByEventName.objectClicked is a single function, not a list), so a
    // second module calling aladin.on("objectClicked") silently REPLACES this
    // handler and exposure selection stops working with nothing thrown. Any other
    // module that wants clicks pushes into this list instead of calling aladin.on.
    window.__svyOnObjectClicked = window.__svyOnObjectClicked || [];
    aladin.on("objectClicked", function (s, e) {
      window.__svyOnObjectClicked.forEach(function (fn) {
        try { fn(s, e); } catch (err) { console.warn("objectClicked listener failed", err); }
      });
      if (s && s.data && s.data.id !== undefined) selectExposure(s.data.id);
    });
    aladin.on("footprintClicked", function (fp) {
      if (fp && fp.id !== undefined) selectExposure(fp.id);
    });

    status(index.n_exposures + " exposures · " + drewPoly + " footprints");
    window.__svyIndex = index;
  }

  function boot() {
    var A = window.A;
    aladin = A.aladin("#survey-map", {
      survey: "P/DSS2/color", projection: "AIT", cooFrame: "ICRS",
      target: "0 +0", fov: 200, showCooGrid: true,
      showSimbadPointerControl: false, showShareControl: false
    });
    window.__aladin = aladin;                 // nav.js contract
    if (aladin.setBackgroundColor) aladin.setBackgroundColor("#05070c");

    Promise.all([
      fetch(INDEX_URL).then(function (r) { return r.json(); }),
      fetch(SUMMARY_URL).then(function (r) { return r.json(); }).catch(function () { return null; })
    ]).then(function (res) {
      index = res[0];
      index.exposures.forEach(function (e) { byId[e.id] = e; });
      chips(res[1]);
      draw();
      // land on the sky that actually has data rather than (0,0)
      var withPos = index.exposures.filter(function (e) { return e.ra !== null; });
      if (withPos.length) {
        var ra = withPos.reduce(function (a, e) { return a + e.ra; }, 0) / withPos.length;
        var dec = withPos.reduce(function (a, e) { return a + e.dec; }, 0) / withPos.length;
        aladin.gotoRaDec(ra, dec);
        if (aladin.setFoV) aladin.setFoV(60);
      }
    }).catch(function (err) {
      status("could not load the survey index: " + err +
        " — run ui/build_survey.py first");
    });
  }

  if (window.A && window.A.init) {
    window.A.init.then(boot);
  } else {
    status("Aladin failed to load (ui/vendor/aladin/aladin.js)");
  }
})();
