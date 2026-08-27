/* survey-list.js — the selected exposure's detections.
 *
 * Listens for ztf:exposure-select and renders that exposure's already-fetched
 * detection array. No fetching, no parsing: the shard the map loaded IS the data.
 *
 * A row click emits the project's INVIOLABLE contract, unchanged:
 *   ztf:detection-click  {row_id, stamp_path, ra, dec, snr, sign, final_verdict,
 *                         braai_pass, braai_p_real}
 * plus additive det_uid / exposure_id / thumb / category / detection fields, which
 * additive-only keeps compatible with any other listener.
 */
(function () {
  "use strict";
  if (window.__svyListBooted) return;
  window.__svyListBooted = true;

  var CAT_LABEL = {
    recovery: "recovery", candidate: "candidate", verdict: "verdict", none: "—"
  };

  function esc(s) {
    return String(s === null || s === undefined ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function num(v, nd) {
    return (v === null || v === undefined) ? "—" : Number(v).toFixed(nd || 2);
  }

  // The one place a detection's headline is written. Kept deliberately literal:
  // a motion-only exposure has no verdict, and that must read as "not run", never
  // as "bogus".
  function headline(d) {
    if (d.final_verdict) return d.final_verdict;
    if (d.streak_route === "SHORT_NEA_CANDIDATE") return "fast-mover candidate";
    if (d.streak_route === "LONG_SATELLITE") return "satellite streak";
    if (d.streak_route === "COSMIC_RAY") return "cosmic ray";
    if (d.streak_route === "BOGUS") return "streak branch: bogus";
    if (d.braai_p_real !== null && d.braai_p_real !== undefined) {
      return d.braai_pass ? "real point source" : "bogus (point source)";
    }
    return "no classification branch run";
  }

  function emit(d, ex) {
    window.dispatchEvent(new CustomEvent("ztf:detection-click", {
      detail: {
        row_id: d.row_id, stamp_path: d.thumb || "", ra: d.ra, dec: d.dec,
        snr: d.snr, sign: d.sign, final_verdict: d.final_verdict,
        braai_pass: d.braai_pass, braai_p_real: d.braai_p_real,
        det_uid: d.det_uid, exposure_id: ex ? ex.id : null,
        thumb: d.thumb, category: d.category, detection: d, exposure: ex
      }
    }));
  }
  window.__svyEmitDetection = emit;

  // The same real/bogus axis the map draws, worded the same way. `realness_by` is
  // shown verbatim so "bogus" is never left unqualified — in this store almost every
  // bogus row is the streak cascade saying "not a real streak", which is a narrower
  // claim than "not a real object".
  var REAL_LABEL = { real: "REAL", bogus: "bogus", unevaluated: "not evaluated" };

  /* The badge reads BOTH Python-computed fields. A SHORT streak candidate sits off the
     real/bogus axis on purpose (see _realness) - but labelling it "not evaluated"
     contradicts the row right beside it saying SHORT_NEA_CANDIDATE, because the
     cascade did evaluate it, it just evaluated a different question. So when the axis
     is silent and the category is not, the category speaks. */
  function badge(d) {
    var rn = d.realness || "unevaluated";
    if (rn === "unevaluated" && (d.category === "candidate" || d.category === "recovery")) {
      return { cls: d.category, text: d.category,
        why: d.category === "recovery"
          ? "linked into a track that matches a catalogued object"
          : "the streak cascade accepted it as a streak — unconfirmed until it links" };
    }
    return { cls: rn, text: REAL_LABEL[rn] || rn,
      why: d.realness_by || "no branch produced a real/bogus judgement" };
  }

  function rowHtml(d) {
    var bits = [];
    if (d.snr !== null) bits.push("S/N " + num(d.snr, 1));
    if (d.elongation !== null) bits.push("elong " + num(d.elongation, 2));
    if (d.novelty_status) bits.push(d.novelty_status === "unchecked"
      ? "novelty not checked" : "novelty: " + d.novelty_status);
    if (d.nearest_known) bits.push("near " + esc(d.nearest_known));
    var b = badge(d);
    return '<div class="row" data-cat="' + esc(d.category) + '" data-real="' +
      esc(d.realness || "unevaluated") + '" data-uid="' + esc(d.det_uid) + '">' +
      '<div class="row-top"><span class="row-id">' + esc(d.row_id) + "</span>" +
      '<span class="realness" data-real="' + esc(b.cls) + '" title="' + esc(b.why) +
      '">' + esc(b.text) + "</span></div>" +
      '<div class="row-sub">' + esc(headline(d)) + "</div>" +
      '<div class="row-sub"><span class="cat" data-cat="' + esc(d.category) + '">' +
      esc(CAT_LABEL[d.category] || d.category) + "</span> " +
      esc(bits.join(" · ")) + "</div></div>";
  }

  /* Real first, then candidates, then bogus, then unevaluated - within a tier still by
     SNR (the export already orders by SNR desc). A reader opening an exposure with
     1000 detections should not have to scroll past 900 rejections to find the four
     the pipeline actually stands behind. */
  var TIER = { real: 0, bogus: 2, unevaluated: 3 };
  function tier(d) {
    if (d.realness === "real") return 0;
    if (d.category === "candidate" || d.category === "recovery") return 1;
    return TIER[d.realness] === undefined ? 3 : TIER[d.realness];
  }

  function render(ev) {
    var ex = ev.detail.exposure;
    var meta = document.getElementById("exposure-meta");
    var list = document.getElementById("exposure-list");
    var hint = document.getElementById("exposure-hint");
    if (!meta || !list) return;
    if (hint) hint.style.display = "none";

    var t = ex.truncated || { total: 0, shown: 0 };
    var m = ['<b>' + esc(ex.key) + "</b>",
      esc(ex.ut_date || "") + " · " + t.total.toLocaleString() + " detections",
      "branches run: " + esc((ex.stages || []).join(", ") || "none")];
    // a legacy pre-fix run: real detections, untrustworthy quadrant label
    if (ex.quadrant_ambiguous) {
      m.push('<span class="warn">This exposure comes from a run made before the ' +
        'quadrant-resolution fix. Its detections are real, but which CCD quadrant ' +
        'the frame belonged to cannot be trusted.</span>');
    }
    if (ex.footprint_source === "catalog_bbox") {
      m.push('<span class="warn">Footprint is the extent of its detections, not the ' +
        'surveyed region — the source image has been evicted.</span>');
    }
    meta.innerHTML = m.join("<br>");

    var dets = ex.detections || [];
    if (!dets.length) {
      list.innerHTML = '<div class="empty">No showable detections in this exposure.</div>';
      return;
    }
    var ordered = dets.slice().sort(function (a, b) {
      var t = tier(a) - tier(b);
      return t !== 0 ? t : (b.snr || 0) - (a.snr || 0);
    });
    var counts = { real: 0, bogus: 0, unevaluated: 0 };
    dets.forEach(function (d) {
      if (counts[d.realness] !== undefined) counts[d.realness]++;
    });
    var html = '<div class="tally"><b>' + counts.real + " real</b> · " +
      counts.bogus + " bogus · " + counts.unevaluated + " not evaluated</div>" +
      ordered.map(rowHtml).join("");
    if (t.shown < t.total) {
      html += '<div class="truncnote">Showing ' + t.shown.toLocaleString() + " of " +
        t.total.toLocaleString() + " detections — the rest scored below every " +
        "branch's threshold.</div>";
    }
    list.innerHTML = html;

    var byUid = {};
    dets.forEach(function (d) { byUid[d.det_uid] = d; });
    list.querySelectorAll(".row").forEach(function (el) {
      el.addEventListener("click", function () {
        var d = byUid[el.getAttribute("data-uid")];
        if (!d) return;
        emit(d, ex);
        if (d.ra !== null && d.dec !== null) {
          // 0.3 deg, not the viewer's 0.05: there is no FITS under this map, so
          // zooming to 3 arcmin lands on an empty patch of survey background with no
          // context. A third of a degree keeps the exposure's neighbourhood visible.
          window.dispatchEvent(new CustomEvent("ztf:detection-navigate", {
            detail: { ra: d.ra, dec: d.dec, fov: 0.3, row_id: d.row_id }
          }));
        }
      });
    });
  }

  window.addEventListener("ztf:exposure-select", render);
})();
