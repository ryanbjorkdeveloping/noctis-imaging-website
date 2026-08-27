/* ═══════════════════════════════════════════════════════════════════════════
 * ONE CELL — ui/cell.html
 * ---------------------------------------------------------------------------
 * The cell-detail rendering that used to live inline inside cells.js's
 * "Sky cells" tab, moved to its own page so that page can always show just
 * the grid of cell blocks (see cells.js). This file is self-contained, in
 * the same pattern as every other page in this UI (panel.js, sidebar.js,
 * survey-*.js): its own boot chrome, its own fetches, no shared module.
 *
 * Reads ?key=<cell_key> from the URL, finds that row in
 * data/survey/views/cells.json, and renders identity + THIS CELL'S OWN
 * aligned image stack (its real deep reference + its real per-epoch
 * difference images, not a link to the one hardcoded demo field in
 * index.html) + the epoch timeline + the selected epoch's detections.
 * ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  "use strict";
  if (window.__ztfCellBooted) return;
  window.__ztfCellBooted = true;

  var BASE = (window.__ztfDataBase || "") + "data/survey/";
  var VIEW_URL = BASE + "views/cells.json";
  var EXPOSURE_URL = function (id) { return BASE + "exposures/" + id + ".json"; };
  var LS_THEME = "ztf-survey-theme";

  /* ─────────────────────────────────────────────────────── DOM helpers ── */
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
  function intf(v) {
    if (v === null || v === undefined || v === "") return "—";
    var f = Number(v);
    return isFinite(f) ? f.toLocaleString("en-US") : String(v);
  }

  /* ── human-readable cell naming — mirrors cells.js so a cell reads the
     same way on the grid and after you click into it (no reverting to the
     raw "000518_c01_q1_f2" internal key once you land here). ─────────── */
  var FILTER_NAME = { 1: "g-band", 2: "r-band", 3: "i-band" };
  function filterLabel(fid) {
    var n = Number(fid);
    return FILTER_NAME[n] || ("filter " + fid);
  }
  function pad2(n) { return (n < 10 ? "0" : "") + n; }
  function raSexagesimal(deg) {
    if (deg === null || deg === undefined || !isFinite(deg)) return "—";
    var norm = ((deg % 360) + 360) % 360;
    var totalSec = (norm / 15) * 3600;
    var hh = Math.floor(totalSec / 3600);
    var mm = Math.floor((totalSec % 3600) / 60);
    var ss = totalSec % 60;
    return pad2(hh) + "h" + pad2(mm) + "m" + ss.toFixed(1) + "s";
  }
  function decSexagesimal(deg) {
    if (deg === null || deg === undefined || !isFinite(deg)) return "—";
    var sign = deg < 0 ? "−" : "+";
    var ad = Math.abs(deg);
    var dd = Math.floor(ad);
    var mm = Math.floor((ad - dd) * 60);
    var ss = ((ad - dd) * 60 - mm) * 60;
    return sign + pad2(dd) + "°" + pad2(mm) + "′" + ss.toFixed(0) + "″";
  }
  function skyPositionLabel(c) {
    if (c.ra === null || c.ra === undefined || c.dec === null || c.dec === undefined) {
      return "sky position unknown";
    }
    return "RA " + raSexagesimal(c.ra) + "  ·  Dec " + decSexagesimal(c.dec);
  }

  /* ─────────────────────────────────────────────────────── formatting ── */
  function jdToDate(jd) { return new Date((jd - 2440587.5) * 86400000); }
  function fmtTimeOfDay(jd) {
    var d = jdToDate(jd);
    return String(d.getUTCHours()).padStart(2, "0") + ":" +
           String(d.getUTCMinutes()).padStart(2, "0") + " UTC";
  }
  function fmtSpan(hours) {
    if (hours === null || hours === undefined || !isFinite(hours)) return "—";
    if (hours <= 0) return "single visit";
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
    BOGUS: "rejected by the streak cascade"
  };
  function routeText(route) {
    if (!route) return '<span class="notrun">not run</span>';
    return esc(ROUTE_TEXT[route] || route);
  }
  function noveltyText(status) {
    if (status === "known")     return '<span class="n-known">known object (recovery)</span>';
    if (status === "novel")     return '<span class="n-novel">no catalogue match (unconfirmed)</span>';
    if (status === "unchecked") return '<span class="n-unchecked">novelty not checked (SkyBoT unreachable)</span>';
    return '<span class="notrun">not run</span>';
  }
  /* Same three-state discipline as noveltyText: pathB_matched is NULL when the
     stationary branch never looked at this row at all (streak-routed, or outside
     classify.py's scope) — genuinely different from FALSE, which means it asked
     ALeRCE and there was honestly no catalogued object there (the common outcome
     for a random field — most background sources were never alerted on). Collapsing
     both into "not run" reads as "the pipeline never touched this", which is false
     for the FALSE case: it was asked and answered "nothing here". */
  function verdictText(fv, matched) {
    if (fv) return esc(fv);
    if (matched === false) return '<span class="n-novel">no catalogue match</span>';
    return '<span class="notrun">not run</span>';
  }
  function braaiText(p, matched) {
    if (p !== null && p !== undefined) return num(p, 3);
    if (matched === true) return '<span class="n-unchecked">matched, not scored</span>';
    if (matched === false) return '<span class="n-novel">no catalogue match</span>';
    return '<span class="notrun">not run</span>';
  }
  function badge(cls, label) {
    return '<span class="badge" data-cls="' + esc(cls) + '">' + esc(label) + "</span>";
  }
  function categoryBadge(cat, novelty) {
    if (novelty === "unchecked") return badge("unchecked", "unchecked");
    if (!cat || cat === "none") return "";
    return badge(cat, cat);
  }

  var AMBIGUOUS_HTML =
    '<span class="m">&#9888;</span><span>This cell’s <b>(ccdid, qid) label</b> predates a ' +
    'resolver fix and is untrustworthy &mdash; some visits recorded here may belong to a sibling ' +
    'quadrant of the same exposure. The <b>detections themselves are real</b>: their RA/Dec come ' +
    'from the difference image’s own WCS, not from the quadrant label.</span>';

  /* ──────────────────────────────────────────────────────────── state ── */
  var CELL = null;
  var exposureCache = {};
  var pendingExposure = null;

  /* ═══════════════════════════════════════════════════════ page chrome ══
     Identical contract to cells.js's bootChrome — same theme, same file
     gate, same reveal fallback. Duplicated on purpose: every page in this
     UI is self-contained (see panel.js / sidebar.js / survey-*.js). */
  function bootChrome() {
    var root = document.documentElement, btn = $("theme");
    try {
      var saved = localStorage.getItem(LS_THEME);
      if (saved === "night" || saved === "plate") root.dataset.theme = saved;
    } catch (e) { /* private mode */ }

    function applyTheme(next) {
      root.dataset.theme = next;
      try { localStorage.setItem(LS_THEME, next); } catch (e) {}
      document.dispatchEvent(new CustomEvent("noctis:theme"));
    }
    if (btn) {
      btn.addEventListener("click", function () {
        var next = root.dataset.theme === "night" ? "plate" : "night";
        var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion:reduce)").matches;
        if (document.startViewTransition && !reduce) {
          var r = btn.getBoundingClientRect();
          var cx = r.left + r.width / 2, cy = r.top + r.height / 2;
          var rad = Math.sqrt(Math.pow(Math.max(cx, innerWidth - cx), 2) +
                              Math.pow(Math.max(cy, innerHeight - cy), 2));
          var vt = document.startViewTransition(function () { applyTheme(next); });
          vt.ready.then(function () {
            root.animate(
              { clipPath: ["circle(0px at " + cx + "px " + cy + "px)",
                           "circle(" + rad + "px at " + cx + "px " + cy + "px)"] },
              { duration: 700, easing: "cubic-bezier(.76,0,.24,1)",
                pseudoElement: "::view-transition-new(root)" }
            );
          })["catch"](function () {});
        } else {
          applyTheme(next);
        }
      });
    }

    var nav = $("nav");
    function onScroll() { if (nav) nav.classList.toggle("stuck", window.scrollY > 60); }
    addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    var clock = $("footClock");
    function tick() {
      if (!clock) return;
      var d = new Date().toISOString();
      clock.textContent = d.slice(0, 10) + "  ·  " + d.slice(11, 19) + " UTC";
    }
    tick(); setInterval(tick, 1000);

    // file:// guard — this page cannot fetch its own data over file://
    var gate = $("fileGate");
    if (gate && location.protocol === "file:") {
      gate.hidden = false;
      var close = function () { gate.hidden = true; };
      var cb = $("fgClose"); if (cb) cb.addEventListener("click", close);
      gate.addEventListener("click", function (e) { if (e.target === gate) close(); });
      addEventListener("keydown", function (e) { if (e.key === "Escape" && !gate.hidden) close(); });
      var copy = $("fgCopy");
      if (copy) {
        copy.addEventListener("click", function () {
          var self = this;
          var done = function (t) { self.textContent = t; setTimeout(function () { self.textContent = "copy"; }, 1600); };
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText($("fgCmd").textContent)
              .then(function () { done("copied"); })["catch"](function () { done("select it"); });
          } else { done("select it"); }
        });
      }
    }

    bootReveal();
  }

  function bootReveal() {
    var rv = document.querySelectorAll(".rv");
    function revealAll() { for (var i = 0; i < rv.length; i++) rv[i].classList.add("in"); }
    if (!("IntersectionObserver" in window)) { revealAll(); return; }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting) { en.target.classList.add("in"); io.unobserve(en.target); }
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.05 });
    for (var j = 0; j < rv.length; j++) io.observe(rv[j]);
    setTimeout(revealAll, 1400);
  }

  /* ═══════════════════════════════════════════════════════════ fetch ── */
  function fetchJSON(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    });
  }
  function fetchExposure(id) {
    if (exposureCache[id]) return Promise.resolve(exposureCache[id]);
    return fetchJSON(EXPOSURE_URL(id)).then(function (j) { exposureCache[id] = j; return j; });
  }

  /* ═══════════════════════════════════════════════════════ the page ── */
  function keyFromURL() {
    var q = new URLSearchParams(location.search);
    var k = q.get("key");
    if (k) return k;
    // tolerate an old-style #cells/<key> link, in case one is bookmarked
    var h = (location.hash || "").replace(/^#/, "");
    var parts = h.split("/");
    if (parts[0] === "cells" && parts[1]) return decodeURIComponent(parts[1]);
    return null;
  }

  function notFound(key) {
    var tag = $("cellTag"), lede = $("cellLede"), idb = $("cellIdBlock"), meta = $("cellMeta");
    if (tag) tag.textContent = "Sky cell · not found";
    if (idb) idb.innerHTML = "";
    if (meta) meta.innerHTML = "";
    if (lede) lede.innerHTML =
      (key ? "No cell called <b class=\"mono\" style=\"font-size:.85em\">" + esc(key) + "</b>."
           : "No cell was specified.") +
      " This page opens with <code>?key=&lt;cell_key&gt;</code>, set automatically when you " +
      "click a cell block on the sky cells page.";

    var root = $("cellRoot");
    if (!root) return;
    root.innerHTML = "";
    root.appendChild(el("div", "empty",
      "<h3>" + (key ? "No cell called “" + esc(key) + "”" : "No cell specified") + "</h3>" +
      "<p><a class=\"back\" href=\"cells.html\" style=\"display:inline-flex\">" +
      "&larr;&nbsp;&nbsp;back to all sky cells</a></p>"));
  }

  /* The stack viewer used to be embedded right here, mixed in with
     identity/timeline/detections, then moved to its own PNG-based page
     (cell-viewer.html). Superseded again: ui/build_cell_fits.py now bakes
     this cell's own reference + per-epoch diffs as REAL FITS (not PNG), so
     this now opens the genuine Aladin Lite v3 / WebGL2 viewer
     (cell-aladin.html) — the same rich layers/tuning/sky-base-picker
     experience index.html has, parametrized per cell, in a new tab. Same
     real data underneath (this cell's own deep reference sky + its own
     official difference images), just a real FITS renderer instead of a
     flat PNG this time. cell-viewer.html is kept on disk (not deleted) as
     the lighter fallback if a cell's FITS haven't been built yet. */
  function viewerLink(cell) {
    var wrap = el("div", "rv", null);
    wrap.appendChild(el("p", "hint",
      "This cell's own deep reference and its own official difference image per epoch, " +
      "rendered as real FITS on a real WCS grid (layers, live tuning, sky-base picker) — " +
      "opens on its own page, not mixed in with the rest of this overview."));
    var a = el("a", "fg-btn", "Open the difference viewer for this cell &rarr;");
    a.href = "cell-aladin.html?key=" + encodeURIComponent(cell.cell_key);
    a.target = "_blank";
    a.rel = "noopener";
    a.style.cssText = "margin-top:10px;display:inline-flex";
    wrap.appendChild(a);
    return wrap;
  }

  /* Every cell gets its OWN rendered page here — this is the one function
     every cell block on cells.html funnels through, keyed only by the
     ?key= in the URL, so cell A and cell B never share a rendered state. */
  function render(cell) {
    CELL = cell;
    var friendlyName = "ZTF Field " + cell.field + " — " + filterLabel(cell.fid);
    document.title = friendlyName + " — Sky cell — NOCTIS";

    var tag = $("cellTag");
    if (tag) tag.textContent = friendlyName;

    var lede = $("cellLede");
    if (lede) lede.innerHTML =
      "<b>" + esc(friendlyName) + "</b> — one patch " +
      "of sky, " + esc(cell.n_epochs) + " repeat visit" + (cell.n_epochs === 1 ? "" : "s") +
      (cell.n_epochs > 1 ? " over " + esc(fmtSpan(cell.span_hours)) : "") +
      ". Every detection below is a difference <strong>between</strong> those visits.";

    var idb = $("cellIdBlock");
    if (idb) {
      idb.innerHTML =
        '<div class="card-sub">' + esc(skyPositionLabel(cell)) +
        " &middot; ccd " + esc(cell.ccdid) + ", q" + esc(cell.qid) +
        " &middot; ut " + esc((cell.ut_dates || []).join(", ")) +
        " &middot; internal id <span class=\"mono\" style=\"font-size:.85em\">" +
        esc(cell.cell_key) + "</span></div>";
    }

    var meta = $("cellMeta");
    if (meta) {
      meta.innerHTML = "";
      function row(k, v) {
        meta.appendChild(el("div", null, "<dt>" + esc(k) + "</dt><dd>" + esc(v) + "</dd>"));
      }
      row("epochs", intf(cell.n_epochs));
      row("span", fmtSpan(cell.span_hours));
      row("detections", intf(cell.n_detections));
      row("fast-mover cand.", cell.n_short ? intf(cell.n_short) : "0");
    }

    var root = $("cellRoot");
    root.innerHTML = "";

    if (cell.quadrant_ambiguous) {
      root.appendChild(el("div", "warnline rv", AMBIGUOUS_HTML));
    }

    var grid = el("div", "idgrid rv", null);
    grid.setAttribute("data-d", "1");
    function idf(k, v) {
      grid.appendChild(el("div", null,
        '<span class="k">' + esc(k) + '</span><span class="v">' + v + "</span>"));
    }
    idf("ra, dec", num(cell.ra, 5) + ", " + num(cell.dec, 5));
    idf("epochs", intf(cell.n_epochs));
    idf("span", esc(fmtSpan(cell.span_hours)));
    idf("ut dates", esc((cell.ut_dates || []).join(", ")));
    idf("detections", intf(cell.n_detections));
    idf("fast-mover candidates", intf(cell.n_short));
    idf("reference key", cell.ref_key ? esc(cell.ref_key)
        : '<span class="notrun">none — motion-only run</span>');
    idf("reference frames", cell.n_reference != null ? intf(cell.n_reference)
        : '<span class="notrun">not recorded</span>');
    root.appendChild(grid);

    root.appendChild(el("div", "stitle rv", "Difference viewer"));
    root.appendChild(viewerLink(cell));

    root.appendChild(el("div", "stitle rv", "Epoch timeline"));
    root.appendChild(el("div", "hint rv",
      cell.n_epochs > 1
        ? "Each card is one visit to this patch, placed by its observation time — " +
          "not evenly spaced — so the real cadence is visible. First visit " +
          "<b>" + esc(fmtTimeOfDay(Math.min.apply(null, cell.epochs.map(function (e) { return e.obsjd; })))) +
          "</b>, then <b>" + esc(fmtSpan(cell.span_hours)) + "</b> to the last. Click a card for that " +
          "exposure's detections."
        : "One exposure on file for this cell — its difference image is shown above; " +
          "there's just nothing to compare it against yet."));

    var tlWrap = el("div", "tl-wrap rv", null);
    tlWrap.id = "tlWrap";
    root.appendChild(tlWrap);
    var tlNote = el("div", "tl-scrollnote", null);
    tlNote.id = "tlNote";
    root.appendChild(tlNote);

    root.appendChild(el("div", "stitle rv", "Detections in the selected epoch"));
    var status = el("div", "hint", "Select an epoch above to list its detections.");
    status.id = "epStatus";
    root.appendChild(status);
    var dw = el("div", null, null);
    dw.id = "epDetections";
    root.appendChild(dw);

    renderTimeline(cell);
    bootReveal();
  }

  /* ── the timeline (unchanged from cells.js) ────────────────────────── */
  var LANE_GAP = 8, MIN_GAP_PX = 8, BASE_OFFSET = 22, MAX_LANES = 6;

  function assignLanes(placed, cardW, trackWidth) {
    var usable = Math.max(trackWidth - cardW, 1);
    placed.forEach(function (p) { p.left = p.frac * usable; });
    placed.sort(function (a, b) { return a.left - b.left; });
    var laneRight = [];
    placed.forEach(function (p) {
      var lane = 0;
      while (laneRight[lane] !== undefined && laneRight[lane] > p.left - MIN_GAP_PX) lane++;
      laneRight[lane] = p.left + cardW;
      p.lane = lane;
    });
    return laneRight.length || 1;
  }

  function renderTimeline(cell) {
    var wrap = $("tlWrap");
    if (!wrap) return;
    wrap.innerHTML = "";
    var epochs = (cell.epochs || []).slice();
    if (!epochs.length) return;

    var track = el("div", "tl-track", null);
    wrap.appendChild(track);

    var times = epochs.map(function (e) { return e.obsjd; });
    var tmin = Math.min.apply(null, times), tmax = Math.max.apply(null, times);
    var span = tmax - tmin;

    var placed = epochs.map(function (e) {
      var card = el("button", "ep", null);
      card.type = "button";
      card.setAttribute("data-exposure-id", e.exposure_id);
      card.setAttribute("aria-pressed", "false");
      card.innerHTML =
        '<span class="ep-t">' + esc(fmtTimeOfDay(e.obsjd)) + "</span>" +
        '<span class="ep-f">' + esc(e.ut_date) + " · ffd " + esc(e.science_filefracday) + "</span>" +
        '<span class="ep-c"><b>' + intf(e.n_detections) + "</b> det" +
          (e.n_short ? ' · <span class="short">' + intf(e.n_short) + " short</span>" : "") + "</span>";
      card.addEventListener("click", function () { selectEpoch(e.exposure_id); });
      card.style.visibility = "hidden";
      card.style.left = "0px";
      card.style.top = BASE_OFFSET + "px";
      track.appendChild(card);
      return { epoch: e, node: card };
    });

    var cardW = 0, cardH = 0;
    placed.forEach(function (p) {
      cardW = Math.max(cardW, p.node.offsetWidth);
      cardH = Math.max(cardH, p.node.offsetHeight);
    });
    if (!cardW) cardW = 150;
    if (!cardH) cardH = 72;

    placed.forEach(function (p) {
      p.frac = span > 0 ? (p.epoch.obsjd - tmin) / span : 0.5;
    });

    var avail = Math.max((wrap.clientWidth || 900) - 20, cardW + 20);
    var trackWidth = avail;
    var nLanes = assignLanes(placed, cardW, trackWidth);
    var guard = 0;
    while (nLanes > MAX_LANES && trackWidth < 8000 && guard++ < 12) {
      trackWidth = Math.round(trackWidth * 1.5);
      nLanes = assignLanes(placed, cardW, trackWidth);
    }

    track.style.width = trackWidth + "px";
    track.style.height = (BASE_OFFSET + nLanes * (cardH + LANE_GAP)) + "px";

    if (span > 0) track.appendChild(el("div", "tl-base", null));

    placed.forEach(function (p) {
      p.node.style.left = Math.round(p.left) + "px";
      p.node.style.top = (BASE_OFFSET + p.lane * (cardH + LANE_GAP)) + "px";
      p.node.style.visibility = "visible";
      if (span > 0) {
        var tick = el("div", "tl-tick", null);
        tick.style.left = Math.round(p.left + cardW / 2) + "px";
        track.appendChild(tick);
      }
    });

    var note = $("tlNote");
    if (note) {
      note.textContent = trackWidth > avail + 2
        ? "↔ scroll sideways — " + epochs.length + " visits in " + fmtSpan(cell.span_hours) +
          " are too tightly spaced to show side by side"
        : "";
    }
    markEpoch();
  }

  function markEpoch() {
    var cards = document.querySelectorAll(".ep");
    for (var i = 0; i < cards.length; i++) {
      cards[i].setAttribute("aria-pressed",
        String(Number(cards[i].getAttribute("data-exposure-id")) === pendingExposure));
    }
  }

  function selectEpoch(exposureId) {
    exposureId = Number(exposureId);
    pendingExposure = exposureId;
    markEpoch();
    var status = $("epStatus"), host = $("epDetections");
    if (!status || !host) return;
    host.innerHTML = "";
    status.textContent = "Loading exposure " + exposureId + "…";
    fetchExposure(exposureId).then(function (ex) {
      if (pendingExposure !== exposureId) return;
      status.innerHTML = exposureBlurb(ex);
      host.innerHTML = "";
      host.appendChild(detectionTable(ex, null));
    })["catch"](function (err) {
      if (pendingExposure !== exposureId) return;
      status.textContent = "Could not load exposure " + exposureId + ": " +
        (err && err.message ? err.message : err);
    });
  }

  function exposureBlurb(ex) {
    var t = ex.truncated || {};
    var c = ex.counts || {};
    var stages = (ex.stages || []).join(", ") || "—";
    var count = (t.shown !== undefined && t.shown < t.total)
      ? "Showing <b>" + intf(t.shown) + "</b> of <b>" + intf(t.total) + "</b> detections"
      : "<b>" + intf(t.total !== undefined ? t.total : (ex.detections || []).length) + "</b> detections";
    return count + " · " + esc(ex.key || "") + " · " + esc(ex.ut_date || "") +
      " " + esc(ex.obsjd ? fmtTimeOfDay(ex.obsjd) : "") +
      " · branches run: <b>" + esc(stages) + "</b>" +
      (c.short ? " · <b>" + intf(c.short) + "</b> fast-mover candidate" + (c.short === 1 ? "" : "s") : "");
  }

  function detectionTable(ex, highlightUid) {
    var scroll = el("div", "tbl-scroll", null);
    var table = el("table", "dettable", null);
    table.appendChild(el("thead", null,
      "<tr><th>detection</th><th>snr</th><th>sign</th><th>elong.</th>" +
      "<th>streak branch</th><th>novelty</th><th>braai p(real)</th><th>verdict</th></tr>"));
    var tb = el("tbody", null, null);
    var frag = document.createDocumentFragment();
    (ex.detections || []).forEach(function (d) {
      var tr = el("tr", null, null);
      if (highlightUid && d.det_uid === highlightUid) tr.className = "mark";
      tr.innerHTML =
        '<td class="id">' + esc(d.row_id) + " " + categoryBadge(d.category, d.novelty_status) + "</td>" +
        '<td class="n">' + num(d.snr, 1) + "</td>" +
        '<td class="n">' + (d.sign === 1 ? "+1" : d.sign === -1 ? "−1" : "—") + "</td>" +
        '<td class="n">' + num(d.elongation, 2) + "</td>" +
        "<td>" + routeText(d.streak_route) + "</td>" +
        "<td>" + noveltyText(d.novelty_status) + "</td>" +
        '<td class="n">' + braaiText(d.braai_p_real, d.pathB_matched) + "</td>" +
        "<td>" + verdictText(d.final_verdict, d.pathB_matched) + "</td>";
      /* Click a row to open the shared detection drawer (survey-detail.js), which
         shows this detection's science / reference / difference cutout beside every
         branch's verdict. The table can say what the pipeline concluded; only the
         stamp shows the pixels it concluded it from. Same `ztf:detection-click`
         contract the survey page and the per-cell difference viewer use. */
      tr.tabIndex = 0;
      tr.setAttribute("role", "button");
      tr.title = "Show this detection's cutout";
      var open = function () {
        window.dispatchEvent(new CustomEvent("ztf:detection-click", {
          detail: {
            row_id: d.row_id, ra: d.ra, dec: d.dec, snr: d.snr, sign: d.sign,
            final_verdict: d.final_verdict, braai_pass: d.braai_pass,
            braai_p_real: d.braai_p_real, thumb: d.thumb,
            thumb_channels: d.thumb_channels, category: d.category,
            detection: d,
            exposure: { id: ex.id, key: ex.key, ut_date: ex.ut_date },
          },
        }));
      };
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); }
      });
      frag.appendChild(tr);
    });
    tb.appendChild(frag);
    table.appendChild(tb);
    scroll.appendChild(table);
    return scroll;
  }

  /* ══════════════════════════════════════════════════════════════ boot ══ */
  function boot() {
    bootChrome();
    var key = keyFromURL();
    if (!key) { notFound(null); return; }

    fetchJSON(VIEW_URL).then(function (doc) {
      var rows = doc.rows || [];
      var cell = null;
      for (var i = 0; i < rows.length; i++) if (rows[i].cell_key === key) { cell = rows[i]; break; }
      if (!cell) { notFound(key); return; }
      render(cell);
    })["catch"](function () { notFound(key); });

    var t = null;
    addEventListener("resize", function () {
      if (!CELL) return;
      clearTimeout(t);
      t = setTimeout(function () { renderTimeline(CELL); }, 150);
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
