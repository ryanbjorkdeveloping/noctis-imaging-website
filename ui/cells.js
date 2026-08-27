/* ═══════════════════════════════════════════════════════════════════════════
 * SKY CELLS — ui/cells.html
 * ---------------------------------------------------------------------------
 * This page is ONLY the grid of ZTF sky-cell blocks — every visit, its
 * exposures, reduced against a shared deep reference. Nothing is hardcoded:
 * counts and notes come from data/survey/views/cells.json + summary.json at
 * runtime, because a harvest is running and the numbers grow.
 *
 * There used to be a tabbed browser here over EIGHT exported views (cells,
 * candidates, recoveries, tracks, verdicts, brightest, nights, unchecked-
 * novelty) — a table you could switch into to see hundreds of individual
 * candidate/track/verdict rows. Removed on request: this page shows sky
 * cells and nothing else, so "the cells page" never has anything to browse
 * away from on first glance. The other views still exist as raw JSON under
 * data/survey/views/*.json (ui/build_survey.py still exports them) — they
 * are just not presented here anymore.
 *
 * Each cell block is a REAL anchor (<a href="cell.html?key=...">), not a JS
 * button — a genuine page navigation with normal browser affordances
 * (new-tab, status-bar preview, works with JS disabled), landing on
 * cell.html: its own separate page for that cell's stack/timeline/
 * detections (see cell.js).
 *
 * Honesty rules enforced here (task brief + CLAUDE.md):
 *   - "discover*" appears ONLY inside a negated claim. Never as a row label.
 *   - quadrant_ambiguous cells carry an inline warning: the (ccdid,qid) LABEL
 *     is untrustworthy, the detections are real (ra/dec comes from the WCS).
 *   - truncated.shown < truncated.total is always stated, never implied away.
 *   - long spans format as days/years, never a five-digit hour count.
 * ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  "use strict";
  if (window.__ztfCellsBooted) return;
  window.__ztfCellsBooted = true;

  var BASE = (window.__ztfDataBase || "") + "data/survey/";
  var VIEW_URL = BASE + "views/cells.json";
  var SUMMARY_URL = BASE + "summary.json";
  var STACK_INDEX_URL = BASE + "cells/index.json";
  var STACK_DIR = function (k) { return BASE + "cells/" + k + "/"; };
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

  /* ── human-readable cell naming ───────────────────────────────────────
     A card used to be titled with the raw internal key (e.g.
     "000518_c01_q1_f2") — a database identifier, not a description. The
     title now reads "ZTF Field <n> — <band>" (what a ZTF observer would
     call this patch) with the sky position spelled out underneath in the
     standard sexagesimal RA/Dec astronomers use to name a field. The raw
     key is still the link target and a hover tooltip, never discarded. */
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

  /* One cell in this dataset spans 2.16 YEARS. A raw hour count there reads
     as a bug, so anything past two days is expressed in days or years. */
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

  function badge(cls, label) {
    return '<span class="badge" data-cls="' + esc(cls) + '">' + esc(label) + "</span>";
  }
  function kvRow(k, v, hi) {
    return '<div><span class="k">' + esc(k) + '</span><span class="v' +
           (hi ? " hi" : "") + '">' + v + "</span></div>";
  }

  /* ──────────────────────────────────────────────────────────── state ── */
  var SUMMARY = null;
  var DOC = null;
  var STACK_BY_KEY = {};   // cell_key -> stack index entry (has a real thumbnail)
  var SKIP_BY_KEY = {};    // cell_key -> honest reason no difference image exists

  /* ═══════════════════════════════════════════════════════ page chrome ══ */
  function bootChrome() {
    // theme — same contract as the showcase pages, so any sibling component
    // listening for 'noctis:theme' re-reads its colours off the root.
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

    // nav shade on scroll
    var nav = $("nav");
    function onScroll() { if (nav) nav.classList.toggle("stuck", window.scrollY > 60); }
    addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    // footer clock
    var clock = $("footClock");
    function tick() {
      if (!clock) return;
      var d = new Date().toISOString();
      clock.textContent = d.slice(0, 10) + "  ·  " + d.slice(11, 19) + " UTC";
    }
    tick(); setInterval(tick, 1000);

    // reveal — with a belt-and-braces fallback so nothing can stay stuck at
    // opacity 0 if IntersectionObserver misbehaves.
    var rv = document.querySelectorAll(".rv");
    function revealAll() { for (var i = 0; i < rv.length; i++) rv[i].classList.add("in"); }
    if (!("IntersectionObserver" in window)) { revealAll(); }
    else {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (en) {
          if (en.isIntersecting) { en.target.classList.add("in"); io.unobserve(en.target); }
        });
      }, { rootMargin: "0px 0px -8% 0px", threshold: 0.05 });
      for (var j = 0; j < rv.length; j++) io.observe(rv[j]);
      setTimeout(revealAll, 1400);
    }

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
  }

  /* ═══════════════════════════════════════════════════════════ header ══ */
  function renderSummary() {
    var stmt = (SUMMARY && SUMMARY.statement) ||
      "This pipeline has made no novel discoveries.";
    var head = $("truthHead"), body = $("truthStatement");
    if (body) body.textContent = stmt;
    if (head && SUMMARY && SUMMARY.discoveries === 0) {
      head.textContent = "No discoveries are shown on this page.";
    }

    var lede = $("lede");
    if (lede && SUMMARY) {
      lede.innerHTML =
        "<b class=\"mono\" style=\"font-size:.85em\">" + intf(SUMMARY.n_exposures) +
        "</b> exposures over <b class=\"mono\" style=\"font-size:.85em\">" +
        intf(SUMMARY.n_nights) + "</b> nights, " + intf(SUMMARY.n_detections_total) +
        " detections measured. A ZTF grid cell is one patch of sky; its exposures are repeat " +
        "visits, all reduced against a shared deep reference, and every detection is a " +
        "difference <strong>between</strong> those visits. Open a cell for its stack, timeline " +
        "and detections.";
    }

    var stamp = $("builtStamp");
    if (stamp && SUMMARY && SUMMARY.built) {
      stamp.innerHTML = "Export built<br>" + esc(String(SUMMARY.built).replace("T", " ")) + " UTC";
    }

    var meta = $("heroMeta");
    if (!meta || !SUMMARY) return;
    meta.innerHTML = "";
    function row(k, v) {
      var d = el("div", null,
        '<dt>' + esc(k) + '</dt><dd>' + esc(v) + '</dd>');
      meta.appendChild(d);
    }
    row("exposures", intf(SUMMARY.n_exposures));
    row("nights", intf(SUMMARY.n_nights));
    row("detections", intf(SUMMARY.n_detections_total));
    row("shown in export", intf(SUMMARY.n_detections_shown));
    if (SUMMARY.recoveries) row("recoveries", intf(SUMMARY.recoveries.count));
    if (SUMMARY.candidates) row("candidates (unconfirmed)", intf(SUMMARY.candidates.per_detection));
    if (SUMMARY.novelty_unchecked) row("novelty unchecked", intf(SUMMARY.novelty_unchecked.detections));
    // Deliberately NO "discoveries: 0" row here. The count is zero and stays
    // zero, but that word must never appear as a row label — only inside the
    // negated claim in the disclosure panel and the footer.
  }

  /* ═══════════════════════════════════════════════════════ the grid ══ */
  function renderGrid() {
    var noteHost = $("viewNote"), countHost = $("viewCount"), body = $("viewBody");
    if (!body) return;

    noteHost.innerHTML = "";
    countHost.innerHTML = "";
    body.innerHTML = "";

    if (!DOC) {
      body.appendChild(el("div", "empty",
        "<h3>This view could not be loaded</h3><p>" +
        esc(VIEW_URL) + " did not return JSON. Serve the project with " +
        "<code>./serve.sh</code> and reload.</p>"));
      return;
    }

    if (DOC.note) noteHost.appendChild(el("div", "vnote", esc(DOC.note)));

    var rows = DOC.rows || [];
    var t = DOC.truncated || { total: rows.length, shown: rows.length };
    var line = "";
    if (t.shown < t.total) {
      line = '<span class="warn">Showing <b>' + intf(t.shown) + "</b> of <b>" +
             intf(t.total) + "</b> cells</span> — the export caps this view.";
    } else {
      line = "Showing <b>" + intf(rows.length) + "</b> sky cell" + (rows.length === 1 ? "" : "s") +
             " — the complete view.";
    }
    countHost.innerHTML = line;

    if (!rows.length) {
      body.appendChild(el("div", "empty",
        "<h3>No sky cells in the export.</h3><p>Nothing has been harvested yet.</p>"));
      return;
    }

    var grid = el("div", "cards", null);
    var frag = document.createDocumentFragment();
    rows.forEach(function (r) { frag.appendChild(cellCard(r)); });
    grid.appendChild(frag);
    body.appendChild(grid);
  }

  /* ── the difference-image thumbnail — every card gets ONE, either a real
     preview (sky + latest overlay, same layering the full viewer uses) or an
     honest "not available" placeholder naming the reason. Never silently
     blank: this is the grid's answer to "show it for every one of the 29". ── */
  function cellThumb(c) {
    var box = el("div", "cell-thumb", null);
    var stack = STACK_BY_KEY[c.cell_key];
    if (stack) {
      box.style.aspectRatio = stack.width + " / " + stack.height;
      var dir = STACK_DIR(c.cell_key);
      if (stack.has_sky) {
        var sky = el("img", "cell-thumb-l", null);
        sky.loading = "lazy";
        sky.alt = "";
        sky.src = dir + "sky.png";
        box.appendChild(sky);
      }
      var ov = el("img", "cell-thumb-l cell-thumb-ov", null);
      ov.loading = "lazy";
      ov.alt = "Difference image for " + c.cell_key;
      ov.src = dir + stack.thumb;
      box.appendChild(ov);
      if (stack.n_epochs === 1) {
        box.appendChild(el("span", "cell-thumb-tag", "1 visit"));
      }
    } else {
      var reason = SKIP_BY_KEY[c.cell_key] || "not built yet";
      box.className += " cell-thumb-empty";
      box.innerHTML =
        '<span class="m">&#9888;</span><span>No difference image &mdash; ' + esc(reason) + "</span>";
    }
    return box;
  }

  /* ── card: one sky cell — a real link, a real navigation ─────────────── */
  function cellCard(c) {
    var a = el("a", "card", null);
    a.href = "cell.html?key=" + encodeURIComponent(c.cell_key);
    a.setAttribute("data-cell-key", c.cell_key);
    a.title = "internal id: " + c.cell_key;
    a.appendChild(cellThumb(c));
    var body = el("div", "card-body", null);
    body.innerHTML =
      '<div class="card-h"><span class="card-t">ZTF Field ' + esc(c.field) +
        " &mdash; " + esc(filterLabel(c.fid)) + "</span>" +
        (c.quadrant_ambiguous ? badge("candidate", "label unsure") : "") + "</div>" +
      '<div class="card-sub">' + esc(skyPositionLabel(c)) + "</div>" +
      '<div class="kv">' +
        kvRow("epochs", intf(c.n_epochs), true) +
        kvRow("detections", intf(c.n_detections)) +
        kvRow("fast-mover cand.", c.n_short ? intf(c.n_short) : "0") +
        kvRow("span", fmtSpan(c.span_hours)) +
        kvRow("ccd, quadrant", "ccd " + esc(c.ccdid) + ", q" + esc(c.qid)) +
      "</div>" +
      '<div class="card-foot"><span>' + esc((c.ut_dates || []).join(" · ")) +
        "</span><span>open cell &rarr;</span></div>";
    a.appendChild(body);
    return a;
  }

  /* ══════════════════════════════════════════════════════════════ boot ══ */
  function boot() {
    bootChrome();

    Promise.all([
      fetch(SUMMARY_URL).then(function (r) { return r.json(); })["catch"](function () { return null; }),
      fetch(VIEW_URL).then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })["catch"](function () { return null; }),
      // the stack index carries a thumbnail per built cell — fetched once here so the
      // whole grid draws its thumbnails without 29 separate manifest requests.
      fetch(STACK_INDEX_URL).then(function (r) { return r.json(); })["catch"](function () { return null; })
    ]).then(function (res) {
      SUMMARY = res[0];
      DOC = res[1];
      var stackIdx = res[2];
      (stackIdx && stackIdx.stacks || []).forEach(function (s) { STACK_BY_KEY[s.cell_key] = s; });
      (stackIdx && stackIdx.skipped || []).forEach(function (s) { SKIP_BY_KEY[s.cell_key] = s.reason; });
      renderSummary();
      renderGrid();
    })["catch"](function (err) {
      var bodyEl = $("viewBody");
      if (bodyEl) bodyEl.appendChild(el("div", "empty",
        "<h3>Could not load the survey export</h3><p>" +
        esc(err && err.message ? err.message : String(err)) +
        ". Serve the project root with <code>./serve.sh</code> and reload.</p>"));
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
