/* ztf-cells: per-sky-cell repeat-visit browser.
 *
 * A ZTF grid cell (field, ccdid, qid) is ONE patch of sky. Its exposures are
 * repeat visits to that same patch, all reduced against that cell's shared deep
 * reference. That stack of epochs IS "N images aligned on top of each other",
 * and every detection is a difference BETWEEN those epochs.
 * ui/data/survey/index.json is keyed per-exposure and scatters a cell's visits
 * across unrelated entries; views/cells.json reassembles them. This module's
 * whole job is to render that reassembly.
 *
 * Self-sufficient like ui/panel.js: injects its own stylesheet (cells.css)
 * resolved relative to this script's own <script src>, and builds every bit
 * of content into the two containers cells.html already provides
 * (#ztf-cells-list, #ztf-cells-detail). No framework, no build step.
 *
 * Honesty rules enforced here (see CLAUDE.md / the task brief):
 *   - "discovery"/"discoveries"/"novel" appear ONLY inside a negated claim.
 *   - novelty_status has three states, rendered as three distinct phrases;
 *     'unchecked' means the lookup never completed and is NEVER styled or
 *     counted as a candidate.
 *   - a null/absent branch result reads "not run", never "bogus"/"failed".
 *   - quadrant_ambiguous cells carry an inline warning that their (ccdid,qid)
 *     LABEL predates a fix and is untrustworthy, while the detections
 *     themselves are real (ra/dec comes from the image WCS).
 *   - long spans (years) are formatted in days/years, not raw hours.
 */
(function () {
  "use strict";
  if (window.__ztfCellsBooted) return;
  window.__ztfCellsBooted = true;

  var CELLS_URL = "data/survey/views/cells.json";
  var SUMMARY_URL = "data/survey/summary.json";
  var EXPOSURE_URL = function (id) { return "data/survey/exposures/" + id + ".json"; };

  // ------------------------------------------------------------- DOM helpers
  function $(id) { return document.getElementById(id); }
  function el(tag, cls, html) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }
  function esc(s) {
    return String(s === null || s === undefined ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function num(v, nd) {
    if (v === null || v === undefined || v === "") return "—";
    var f = Number(v);
    if (!isFinite(f)) return String(v);
    return f.toFixed(nd == null ? 2 : nd);
  }

  // ------------------------------------------------------------- formatting
  // Julian Date -> JS Date (UTC).
  function jdToDate(jd) {
    return new Date((jd - 2440587.5) * 86400000);
  }
  function fmtTimeOfDay(jd) {
    var d = jdToDate(jd);
    var hh = String(d.getUTCHours()).padStart(2, "0");
    var mm = String(d.getUTCMinutes()).padStart(2, "0");
    return hh + ":" + mm + " UTC";
  }
  // Long spans (this dataset includes one cell 2.16 YEARS apart) must read as
  // days/years, never as a five-digit hour count that looks like a bug.
  function fmtSpan(hours) {
    if (hours == null || !isFinite(hours)) return "—";
    if (hours < 1 / 60) return (hours * 3600).toFixed(0) + " s";
    if (hours < 1) return (hours * 60).toFixed(1) + " min";
    if (hours < 48) return hours.toFixed(2) + " h";
    var days = hours / 24;
    if (days < 400) return days.toFixed(1) + " days";
    return (days / 365.25).toFixed(2) + " years";
  }

  var ROUTE_TEXT = {
    SHORT_NEA_CANDIDATE: "fast-mover candidate",
    LONG_SATELLITE: "satellite streak",
    COSMIC_RAY: "cosmic ray",
    BOGUS: "bogus (streak branch)"
  };
  function routeText(route) {
    if (!route) return '<span class="ztf-cells-notrun">not elongated — streak branch did not run</span>';
    return esc(ROUTE_TEXT[route] || route);
  }

  // Novelty: exactly three states, plus "the branch never ran at all" (null),
  // which is a FOURTH, distinct condition from "unchecked" (branch ran, but
  // the lookup itself failed). Both read as neutral / not-a-candidate.
  function noveltyText(status) {
    if (status === "known") {
      return '<span class="ztf-cells-novelty-known">known object (recovery)</span>';
    }
    if (status === "novel") {
      return '<span class="ztf-cells-novelty-novel">no catalogue match (unconfirmed)</span>';
    }
    if (status === "unchecked") {
      return '<span class="ztf-cells-novelty-unchecked">novelty not checked (SkyBoT unreachable)</span>';
    }
    return '<span class="ztf-cells-novelty-none">not run</span>';
  }

  function verdictText(fv) {
    if (!fv) return '<span class="ztf-cells-notrun">not run</span>';
    return esc(fv);
  }

  function categoryBadge(cat) {
    if (!cat || cat === "none") return "";
    var label = cat === "recovery" ? "recovery" : cat === "candidate" ? "candidate" : cat === "verdict" ? "verdict" : cat;
    return '<span class="ztf-cells-badge" data-cls="' + esc(cat) + '">' + esc(label) + "</span>";
  }

  // --------------------------------------------------------------- state
  var CELLS = [];       // rows from views/cells.json, in the order given
  var selectedCellKey = null;
  var selectedExposureId = null;
  var exposureCache = {};   // id -> parsed exposure JSON (avoid refetching)

  // --------------------------------------------------------------- header
  function renderHeader(summary) {
    var tagline = $("ztf-cells-tagline");
    var stmt = (summary && summary.statement) ||
      "This pipeline has made no novel discoveries.";
    tagline.innerHTML =
      "Every ZTF grid cell (field / ccdid / qid) we've processed, with its " +
      "repeat visits reassembled into one stack so you can see the epochs a " +
      "detection was measured across. " + esc(stmt) +
      " <strong>NOT a discovery feed.</strong>";

    if (!summary) return;
    var chips = $("ztf-cells-chips");
    chips.innerHTML = "";
    function chip(cls, label, value) {
      var c = el("span", "ztf-cells-chip", null);
      c.setAttribute("data-cls", cls);
      c.innerHTML = esc(label) + ": <b>" + esc(value) + "</b>";
      chips.appendChild(c);
    }
    chip("", "exposures", summary.n_exposures);
    chip("", "nights", summary.n_nights);
    if (summary.recoveries) chip("recovery", "recoveries", summary.recoveries.count);
    if (summary.candidates) chip("candidate", "candidates (unconfirmed)", summary.candidates.per_detection);
    if (summary.novelty_unchecked) chip("unchecked", "novelty unchecked", summary.novelty_unchecked.detections);
  }

  // --------------------------------------------------------------- cell list
  function renderList() {
    var host = $("ztf-cells-list");
    host.innerHTML = "";
    CELLS.forEach(function (cell) {
      var row = el("button", "ztf-cells-row", null);
      row.type = "button";
      row.setAttribute("data-cell-key", cell.cell_key);
      var warn = cell.quadrant_ambiguous
        ? '<span class="ztf-cells-warn-dot" title="(ccdid,qid) label is untrustworthy">⚠</span>'
        : "";
      row.innerHTML =
        '<div class="ztf-cells-row-key">' + esc(cell.cell_key) + warn + "</div>" +
        '<div class="ztf-cells-row-meta">' +
        "<span><b>" + esc(cell.n_epochs) + "</b> epochs</span>" +
        "<span><b>" + esc(cell.n_detections) + "</b> det</span>" +
        (cell.n_short ? '<span class="ztf-cells-short"><b>' + esc(cell.n_short) + "</b> fast-mover cand.</span>" : "") +
        "<span>" + fmtSpan(cell.span_hours) + " span</span>" +
        "</div>";
      row.addEventListener("click", function () { selectCell(cell.cell_key); });
      host.appendChild(row);
    });
  }

  function markSelectedRow() {
    var rows = document.querySelectorAll(".ztf-cells-row");
    for (var i = 0; i < rows.length; i++) {
      rows[i].classList.toggle(
        "ztf-cells-row-selected",
        rows[i].getAttribute("data-cell-key") === selectedCellKey
      );
    }
  }

  // --------------------------------------------------------------- timeline
  // Lane-assignment (swimlane) layout: position each epoch card by its
  // fractional obsjd across the cell's span (uneven cadence stays visible,
  // unlike an evenly-spaced flex row), and stack collisions into extra lanes
  // instead of overlapping. Works whether the epochs are ~4 min apart or
  // 2.16 YEARS apart.
  // CARD_H must be >= the tallest rendered .ztf-cells-epoch card (measured
  // ~72px for a 3-line card at 11px/1.35 line-height); a shorter constant
  // lets adjacent lanes visually overlap even though the layout math is fine.
  var CARD_W = 128, CARD_H = 80, LANE_GAP = 8, MIN_GAP_PX = 6;

  function layoutEpochs(epochs, trackWidth) {
    var times = epochs.map(function (e) { return e.obsjd; });
    var tmin = Math.min.apply(null, times);
    var tmax = Math.max.apply(null, times);
    var span = tmax - tmin;
    var usable = Math.max(trackWidth - CARD_W, 1);

    var placed = epochs.map(function (e) {
      var frac = span > 0 ? (e.obsjd - tmin) / span : 0.5;
      return { epoch: e, frac: frac, left: frac * usable };
    });
    placed.sort(function (a, b) { return a.left - b.left; });

    var laneRightEdge = [];   // last-placed right edge per lane
    placed.forEach(function (p) {
      var lane = 0;
      while (laneRightEdge[lane] !== undefined && laneRightEdge[lane] > p.left - MIN_GAP_PX) {
        lane++;
      }
      laneRightEdge[lane] = p.left + CARD_W;
      p.lane = lane;
    });

    var nLanes = laneRightEdge.length || 1;
    return { placed: placed, span: span, tmin: tmin, tmax: tmax, nLanes: nLanes };
  }

  function renderTimeline(cell) {
    var wrap = $("ztf-cells-timeline-wrap");
    wrap.innerHTML = "";
    var track = el("div", null, null);
    track.id = "ztf-cells-timeline-track";
    wrap.appendChild(track);

    var trackWidth = Math.max(wrap.clientWidth - 20, cell.epochs.length * (CARD_W + 20));
    var layout = layoutEpochs(cell.epochs, trackWidth);
    var trackHeight = layout.nLanes * (CARD_H + LANE_GAP) + 4;
    track.style.width = trackWidth + "px";
    track.style.height = trackHeight + "px";

    if (layout.span > 0) {
      track.appendChild(el("div", "ztf-cells-timeline-baseline", null));
    }

    layout.placed.forEach(function (p) {
      var e = p.epoch;
      var card = el("div", "ztf-cells-epoch", null);
      card.setAttribute("data-exposure-id", e.exposure_id);
      card.style.left = p.left + "px";
      card.style.top = (p.lane * (CARD_H + LANE_GAP)) + "px";
      card.innerHTML =
        '<div class="ztf-cells-etime">' + esc(e.ut_date) + " · " + esc(fmtTimeOfDay(e.obsjd)) + "</div>" +
        '<div class="ztf-cells-effd">ffd ' + esc(e.science_filefracday) + "</div>" +
        '<div class="ztf-cells-ecounts"><b>' + esc(e.n_detections) + "</b> det" +
        (e.n_short ? ' · <span class="ztf-cells-short">' + esc(e.n_short) + " short</span>" : "") +
        "</div>";
      card.addEventListener("click", function () { selectEpoch(e.exposure_id); });
      track.appendChild(card);
    });

    markSelectedEpoch();
  }

  function markSelectedEpoch() {
    var cards = document.querySelectorAll(".ztf-cells-epoch");
    for (var i = 0; i < cards.length; i++) {
      var id = Number(cards[i].getAttribute("data-exposure-id"));
      cards[i].classList.toggle("ztf-cells-epoch-selected", id === selectedExposureId);
    }
  }

  // --------------------------------------------------------------- detail (identity + timeline + detections)
  function findCell(key) {
    for (var i = 0; i < CELLS.length; i++) if (CELLS[i].cell_key === key) return CELLS[i];
    return null;
  }

  function selectCell(key) {
    var cell = findCell(key);
    if (!cell) return;
    selectedCellKey = key;
    selectedExposureId = null;
    markSelectedRow();
    renderCellDetail(cell);
  }
  window.__ztfCellsSelect = selectCell; // exposed for automated verification / deep links

  function renderCellDetail(cell) {
    var host = $("ztf-cells-detail");
    host.innerHTML = "";

    var wrap = el("div", "ztf-cells-identity", null);
    wrap.innerHTML =
      "<h2>" + esc(cell.cell_key) + "</h2>" +
      '<div class="ztf-cells-sub">field ' + esc(cell.field) + " · ccdid " + esc(cell.ccdid) +
      " · qid " + esc(cell.qid) + " · fid " + esc(cell.fid) + "</div>";
    host.appendChild(wrap);

    if (cell.quadrant_ambiguous) {
      var warn = el("div", "ztf-cells-ambiguous-warn", null);
      warn.innerHTML =
        "⚠ This cell's (ccdid, qid) <strong>label</strong> predates a resolver " +
        "fix and is untrustworthy — some visits recorded here may actually " +
        "belong to a sibling quadrant of the same exposure. The " +
        "<strong>detections themselves are real</strong>: their RA/Dec come from " +
        "the difference image's own WCS, not from the quadrant label.";
      host.appendChild(warn);
    }

    var idgrid = el("div", "ztf-cells-idgrid", null);
    function idfield(k, v) {
      var d = el("div", null, null);
      d.innerHTML = '<span class="ztf-cells-k">' + esc(k) + '</span><span class="ztf-cells-v">' + esc(v) + "</span>";
      idgrid.appendChild(d);
    }
    idfield("ra, dec", num(cell.ra, 5) + ", " + num(cell.dec, 5));
    idfield("epochs", cell.n_epochs);
    idfield("span", fmtSpan(cell.span_hours));
    idfield("ut dates", (cell.ut_dates || []).join(", "));
    idfield("total detections", cell.n_detections);
    idfield("fast-mover candidates", cell.n_short);
    idfield("reference key", cell.ref_key ? cell.ref_key : "— (no shared reference; motion-only)");
    idfield("reference frames", cell.n_reference != null ? cell.n_reference : "—");
    host.appendChild(idgrid);

    host.appendChild(el("div", "ztf-cells-section-title", "Epoch timeline — the aligned image stack"));
    var timelineSpan = el("div", "ztf-cells-timeline-span", null);
    timelineSpan.innerHTML =
      cell.n_epochs > 1
        ? "Each card is one visit to this patch of sky, positioned by its " +
          "observation time (not evenly spaced) so real cadence is visible. " +
          "First visit to last: <b>" + esc(fmtTimeOfDay(Math.min.apply(null, cell.epochs.map(function (e) { return e.obsjd; })))) +
          "</b> → <b>" + fmtSpan(cell.span_hours) + "</b> later. Click a card to see that " +
          "exposure's detections."
        : "This cell has only one exposure on file — no repeat-visit stack to " +
          "compare it against yet.";
    host.appendChild(timelineSpan);

    var timelineWrap = el("div", null, null);
    timelineWrap.id = "ztf-cells-timeline-wrap";
    host.appendChild(timelineWrap);

    host.appendChild(el("div", "ztf-cells-section-title", "Detections in the selected epoch"));
    var status = el("div", null, null);
    status.id = "ztf-cells-detections-status";
    status.textContent = "Click an epoch above to list its detections.";
    host.appendChild(status);
    var detWrap = el("div", null, null);
    detWrap.id = "ztf-cells-detections-wrap";
    host.appendChild(detWrap);

    renderTimeline(cell);
  }

  // --------------------------------------------------------------- epoch selection -> detections
  function selectEpoch(exposureId) {
    exposureId = Number(exposureId);
    selectedExposureId = exposureId;
    markSelectedEpoch();

    var status = $("ztf-cells-detections-status");
    var detWrap = $("ztf-cells-detections-wrap");
    if (!status || !detWrap) return;
    detWrap.innerHTML = "";
    status.textContent = "Loading exposure " + exposureId + "…";

    fetchExposure(exposureId).then(function (ex) {
      if (selectedExposureId !== exposureId) return; // superseded by a later click
      renderDetections(ex, status, detWrap);
    }).catch(function (err) {
      if (selectedExposureId !== exposureId) return;
      status.textContent = "Could not load exposure " + exposureId + ": " +
        (err && err.message ? err.message : err);
    });
  }

  function fetchExposure(id) {
    if (exposureCache[id]) return Promise.resolve(exposureCache[id]);
    return fetch(EXPOSURE_URL(id)).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(function (json) {
      exposureCache[id] = json;
      return json;
    });
  }

  function renderDetections(ex, status, detWrap) {
    var t = ex.truncated || { total: ex.detections.length, shown: ex.detections.length };
    // Respect the truncated field literally: never imply we're showing everything.
    status.textContent = t.shown < t.total
      ? "Showing " + t.shown + " of " + t.total + " detections in this exposure (sorted as provided)."
      : t.total + " detection" + (t.total === 1 ? "" : "s") + " in this exposure.";

    var table = el("table", "ztf-cells-dettable", null);
    var thead = el("thead", null,
      "<tr><th>row_id</th><th>snr</th><th>sign</th><th>streak branch</th><th>novelty</th><th>final verdict</th></tr>");
    table.appendChild(thead);
    var tbody = el("tbody", null, null);
    (ex.detections || []).forEach(function (d) {
      var tr = el("tr", null, null);
      tr.innerHTML =
        '<td class="ztf-cells-mono">' + esc(d.row_id) + " " + categoryBadge(d.category) + "</td>" +
        "<td>" + num(d.snr, 1) + "</td>" +
        "<td>" + (d.sign === 1 ? "+1" : d.sign === -1 ? "−1" : "—") + "</td>" +
        "<td>" + routeText(d.streak_route) + "</td>" +
        "<td>" + noveltyText(d.novelty_status) + "</td>" +
        "<td>" + verdictText(d.final_verdict) + "</td>";
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);

    detWrap.innerHTML = "";
    detWrap.appendChild(table);
  }

  // --------------------------------------------------------------- boot
  function injectCss() {
    var link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = "cells.css"; // fallback if we can't find our own <script> tag
    var scripts = document.getElementsByTagName("script");
    for (var i = scripts.length - 1; i >= 0; i--) {
      var s = scripts[i];
      if (s.src && /cells\.js(\?|$)/.test(s.src)) {
        link.href = s.src.replace(/cells\.js(\?.*)?$/, "cells.css");
        break;
      }
    }
    document.head.appendChild(link);
  }

  function boot() {
    injectCss();

    Promise.all([
      fetch(CELLS_URL).then(function (r) { return r.json(); }),
      fetch(SUMMARY_URL).then(function (r) { return r.json(); }).catch(function () { return null; })
    ]).then(function (results) {
      var cellsDoc = results[0];
      var summary = results[1];
      CELLS = cellsDoc.rows || [];
      renderHeader(summary);
      renderList();
    }).catch(function (err) {
      $("ztf-cells-list").textContent =
        "Could not load sky cells: " + (err && err.message ? err.message : err);
      $("ztf-cells-tagline").textContent =
        "Could not load the survey export (data/survey/views/cells.json).";
    });

    // Re-lay the timeline if the window resizes while a cell is open — the
    // lane assignment depends on the container's pixel width.
    var resizeTimer = null;
    window.addEventListener("resize", function () {
      if (!selectedCellKey) return;
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        var cell = findCell(selectedCellKey);
        if (cell) renderTimeline(cell);
      }, 150);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
