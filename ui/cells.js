/* ═══════════════════════════════════════════════════════════════════════════
 * SURVEY VIEWS — ui/cells.html
 * ---------------------------------------------------------------------------
 * One page over every static view ui/build_survey.py exports, presented as a
 * GRID OF TABS. Nothing is hardcoded: counts, notes and truncation all come
 * from the JSON at runtime, because a harvest is running and the numbers grow.
 *
 * Views (each is views/<id>.json, shape {schema, note, truncated, rows}):
 *   cells · candidates · recoveries · tracks_unconfirmed · verdicts ·
 *   top_snr · nights · unchecked
 *
 * The Sky cells view is the one that drills: a ZTF grid cell (field, ccdid,
 * qid) is ONE patch of sky, its exposures are repeat visits to that patch, and
 * every detection is a difference BETWEEN those visits. index.json is keyed
 * per-exposure and scatters a cell's visits; views/cells.json reassembles them.
 * The epoch timeline positions each visit by its obsjd — never evenly spaced —
 * so real cadence (4 minutes, or 2.16 years) stays visible, with lanes
 * assigned from MEASURED card heights so nothing overlaps.
 *
 * Honesty rules enforced here (task brief + CLAUDE.md):
 *   - "discover*" appears ONLY inside a negated claim. Never as a row label.
 *   - novelty_status has exactly three states, rendered as three distinct
 *     phrases; 'unchecked' is neutral grey, lives in its own view, and is
 *     never counted or styled as a candidate.
 *   - an absent branch result reads "not run" — never "bogus"/"failed".
 *   - quadrant_ambiguous cells carry an inline warning: the (ccdid,qid) LABEL
 *     is untrustworthy, the detections are real (ra/dec comes from the WCS).
 *   - truncated.shown < truncated.total is always stated, never implied away.
 *   - long spans format as days/years, never a five-digit hour count.
 * ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  "use strict";
  if (window.__ztfCellsBooted) return;
  window.__ztfCellsBooted = true;

  var BASE = "data/survey/";
  var VIEW_URL = function (id) { return BASE + "views/" + id + ".json"; };
  var EXPOSURE_URL = function (id) { return BASE + "exposures/" + id + ".json"; };
  var STACK_URL = function (k) { return BASE + "cells/" + k + "/manifest.json"; };
  var STACK_DIR = function (k) { return BASE + "cells/" + k + "/"; };
  var STACK_INDEX_URL = BASE + "cells/index.json";
  var SUMMARY_URL = BASE + "summary.json";
  var LS_VIEW = "ztf-survey-view";
  var LS_THEME = "ztf-survey-theme";

  /* ── the tab set. `kind` picks the card renderer. ─────────────────────── */
  var VIEWS = [
    { id: "cells",              label: "Sky cells",         kind: "cell"   },
    { id: "candidates",         label: "Candidates",        kind: "det"    },
    { id: "recoveries",         label: "Recoveries",        kind: "track"  },
    { id: "tracks_unconfirmed", label: "Tracks",            kind: "track"  },
    { id: "verdicts",           label: "Verdicts",          kind: "det"    },
    { id: "top_snr",            label: "Brightest",         kind: "det"    },
    { id: "nights",             label: "Nights",            kind: "night"  },
    { id: "unchecked",          label: "Novelty unchecked", kind: "det"    }
  ];

  /* What an empty view MEANS. An empty grid with no explanation reads as a
     bug; it is usually a branch that has not been run on this harvest. */
  var EMPTY_COPY = {
    cells:              ["No sky cells in the export.", "Nothing has been harvested yet."],
    candidates:         ["No unconfirmed fast-mover candidates.", "The streak branch flagged nothing in this harvest."],
    recoveries:         ["No catalogued objects recovered yet.", "A recovery needs several detections to link into one track that matches a known object."],
    tracks_unconfirmed: ["No unmatched tracks.", "Every linked track in this harvest matched a catalogued object. Linking needs at least three detections of one mover, which ZTF's usual two visits a night cannot give inside a single field."],
    verdicts:           ["No stationary classifications.", "The braai real/bogus gate and the type classifier have not been run on this harvest — it is motion-only. That is “not run”, not a negative result."],
    top_snr:            ["No detections in the export.", "Nothing has been harvested yet."],
    nights:             ["No nights in the export.", "Nothing has been harvested yet."],
    unchecked:          ["Novelty was checked everywhere.", "No detection is waiting on a catalogue lookup that never completed."]
  };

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

  /* ─────────────────────────────────────────────────────── formatting ── */
  function jdToDate(jd) { return new Date((jd - 2440587.5) * 86400000); }
  function fmtTimeOfDay(jd) {
    var d = jdToDate(jd);
    return String(d.getUTCHours()).padStart(2, "0") + ":" +
           String(d.getUTCMinutes()).padStart(2, "0") + " UTC";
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
  function fmtArcMin(m) {
    if (m === null || m === undefined || !isFinite(m)) return "—";
    return m < 90 ? m.toFixed(1) + " min" : (m / 60).toFixed(2) + " h";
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

  /* Three states, three phrases, three colours — plus a FOURTH condition
     (null) meaning the branch never ran at all, which is distinct from
     'unchecked' (it ran, the lookup failed). Neither is a candidate. */
  function noveltyText(status) {
    if (status === "known")     return '<span class="n-known">known object (recovery)</span>';
    if (status === "novel")     return '<span class="n-novel">no catalogue match (unconfirmed)</span>';
    if (status === "unchecked") return '<span class="n-unchecked">novelty not checked (SkyBoT unreachable)</span>';
    return '<span class="notrun">not run</span>';
  }
  function verdictText(fv) {
    return fv ? esc(fv) : '<span class="notrun">not run</span>';
  }
  function braaiText(p) {
    if (p === null || p === undefined) return '<span class="notrun">not run</span>';
    return num(p, 3);
  }
  function badge(cls, label) {
    return '<span class="badge" data-cls="' + esc(cls) + '">' + esc(label) + "</span>";
  }
  /* A detection's own category, as the export classified it. */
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
  var SUMMARY = null;
  var DATA = {};              // view id -> parsed view doc
  var activeView = null;
  var activeCellKey = null;
  var exposureCache = {};
  var pendingExposure = null; // guards against a slow fetch landing after a newer click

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
        "Eight ways into the same harvest: <b class=\"mono\" style=\"font-size:.85em\">" +
        intf(SUMMARY.n_exposures) + "</b> exposures over <b class=\"mono\" style=\"font-size:.85em\">" +
        intf(SUMMARY.n_nights) + "</b> nights, " + intf(SUMMARY.n_detections_total) +
        " detections measured. A ZTF grid cell is one patch of sky; its exposures are repeat " +
        "visits, all reduced against a shared deep reference, and every detection is a " +
        "difference <strong>between</strong> those visits.";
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

  /* ════════════════════════════════════════════════════════ the tabs ══ */
  function viewTotal(v) {
    var doc = DATA[v.id];
    if (!doc) return null;
    if (doc.truncated && doc.truncated.total !== undefined) return doc.truncated.total;
    return (doc.rows || []).length;
  }

  function renderTabs() {
    var host = $("tabgrid");
    if (!host) return;
    host.innerHTML = "";
    VIEWS.forEach(function (v) {
      var total = viewTotal(v);
      var b = el("button", "vtab", null);
      b.type = "button";
      b.id = "vtab-" + v.id;
      b.setAttribute("role", "tab");
      b.setAttribute("aria-selected", String(v.id === activeView));
      b.setAttribute("data-view", v.id);
      b.innerHTML =
        '<span class="vtab-n' + (total === 0 ? " is-zero" : "") + '">' +
          (total === null ? "—" : intf(total)) + "</span>" +
        '<span class="vtab-l">' + esc(v.label) + "</span>";
      b.addEventListener("click", function () { selectView(v.id, true); });
      host.appendChild(b);
    });

    var foot = $("footViews");
    if (foot) {
      foot.innerHTML = "";
      VIEWS.forEach(function (v) {
        var li = el("li", null, '<a href="#' + esc(v.id) + '">' + esc(v.label) + "</a>");
        li.querySelector("a").addEventListener("click", function () { selectView(v.id, true); });
        foot.appendChild(li);
      });
    }
  }

  function markTabs() {
    var tabs = document.querySelectorAll(".vtab");
    for (var i = 0; i < tabs.length; i++) {
      tabs[i].setAttribute("aria-selected",
        String(tabs[i].getAttribute("data-view") === activeView));
    }
  }

  function selectView(id, pushHash) {
    var v = viewById(id);
    if (!v) return;
    activeView = id;
    if (id !== "cells") activeCellKey = null;
    markTabs();
    try { localStorage.setItem(LS_VIEW, id); } catch (e) {}
    if (pushHash) location.hash = "#" + id + (activeCellKey ? "/" + activeCellKey : "");
    renderView();
  }
  function viewById(id) {
    for (var i = 0; i < VIEWS.length; i++) if (VIEWS[i].id === id) return VIEWS[i];
    return null;
  }
  // exposed for automated verification / deep links
  window.__ztfSurvey = {
    selectView: selectView,
    selectCell: function (k) { activeCellKey = k; selectView("cells", true); },
    views: VIEWS,
    data: function () { return DATA; }
  };

  /* ═══════════════════════════════════════════════════ the view body ══ */
  function renderView() {
    stopStack();   // any running blink belongs to the view being replaced
    var v = viewById(activeView);
    var noteHost = $("viewNote"), countHost = $("viewCount"), body = $("viewBody");
    if (!v || !body) return;
    var doc = DATA[v.id];

    noteHost.innerHTML = "";
    countHost.innerHTML = "";
    body.innerHTML = "";

    if (!doc) {
      body.appendChild(el("div", "empty",
        "<h3>This view could not be loaded</h3><p>" +
        esc(VIEW_URL(v.id)) + " did not return JSON. Serve the project with " +
        "<code>./serve.sh</code> and reload.</p>"));
      return;
    }

    if (doc.note) noteHost.appendChild(el("div", "vnote", esc(doc.note)));

    var rows = doc.rows || [];
    var t = doc.truncated || { total: rows.length, shown: rows.length };
    var line = "";
    if (t.shown < t.total) {
      line = '<span class="warn">Showing <b>' + intf(t.shown) + "</b> of <b>" +
             intf(t.total) + "</b> rows</span> — the export caps this view.";
    } else {
      line = "Showing <b>" + intf(rows.length) + "</b> row" + (rows.length === 1 ? "" : "s") +
             " — the complete view.";
    }
    countHost.innerHTML = line;

    if (!rows.length) {
      var copy = EMPTY_COPY[v.id] || ["Nothing here yet.", ""];
      body.appendChild(el("div", "empty",
        "<h3>" + esc(copy[0]) + "</h3><p>" + copy[1] + "</p>"));
      return;
    }

    if (v.kind === "cell" && activeCellKey) { renderCellDetail(body, activeCellKey); return; }

    // a track carries far more numbers than a detection — give it a wider column
    var grid = el("div", v.kind === "track" ? "cards wide" : "cards", null);
    var frag = document.createDocumentFragment();
    rows.forEach(function (r) {
      var card =
        v.kind === "cell"  ? cellCard(r)  :
        v.kind === "track" ? trackCard(r) :
        v.kind === "night" ? nightCard(r) :
                             detCard(r);
      frag.appendChild(card);
    });
    grid.appendChild(frag);
    body.appendChild(grid);
    body.appendChild(exposurePanelHost());
  }

  /* ── card: one sky cell ────────────────────────────────────────────── */
  function cellCard(c) {
    var b = el("button", "card", null);
    b.type = "button";
    b.setAttribute("data-cell-key", c.cell_key);
    b.innerHTML =
      '<div class="card-h"><span class="card-t">' + esc(c.cell_key) + "</span>" +
        (c.quadrant_ambiguous ? badge("candidate", "label unsure") : "") + "</div>" +
      '<div class="card-sub">field ' + esc(c.field) + " · ccd " + esc(c.ccdid) +
        " · q" + esc(c.qid) + " · fid " + esc(c.fid) + "</div>" +
      '<div class="kv">' +
        kvRow("epochs", intf(c.n_epochs), true) +
        kvRow("detections", intf(c.n_detections)) +
        kvRow("fast-mover cand.", c.n_short ? intf(c.n_short) : "0") +
        kvRow("span", fmtSpan(c.span_hours)) +
        kvRow("ra, dec", num(c.ra, 3) + ", " + num(c.dec, 3)) +
      "</div>" +
      '<div class="card-foot"><span>' + esc((c.ut_dates || []).join(" · ")) +
        "</span><span>open stack &rarr;</span></div>";
    b.addEventListener("click", function () {
      activeCellKey = c.cell_key;
      location.hash = "#cells/" + c.cell_key;
      renderView();
      var body = $("viewBody");
      if (body) body.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    return b;
  }
  function kvRow(k, v, hi) {
    return '<div><span class="k">' + esc(k) + '</span><span class="v' +
           (hi ? " hi" : "") + '">' + v + "</span></div>";
  }
  function kvRawRow(k, html) {
    return '<div><span class="k">' + esc(k) + '</span><span class="v">' + html + "</span></div>";
  }

  /* ── card: one detection ───────────────────────────────────────────── */
  function detCard(d) {
    var clickable = d.exposure_id !== null && d.exposure_id !== undefined;
    var b = el(clickable ? "button" : "div", "card", null);
    if (clickable) b.type = "button";
    b.innerHTML =
      '<div class="card-h"><span class="card-t">' + esc(d.row_id || d.det_uid) + "</span>" +
        categoryBadge(d.category, d.novelty_status) + "</div>" +
      '<div class="kv">' +
        kvRow("snr", num(d.snr, 1), true) +
        kvRow("ra, dec", num(d.ra, 4) + ", " + num(d.dec, 4)) +
        kvRawRow("streak branch", routeText(d.streak_route)) +
        kvRawRow("novelty", noveltyText(d.novelty_status)) +
        (d.nearest_known ? kvRow("nearest known", esc(d.nearest_known)) : "") +
        kvRawRow("braai p(real)", braaiText(d.braai_p_real)) +
        kvRawRow("verdict", verdictText(d.final_verdict)) +
      "</div>" +
      '<div class="card-foot"><span>' + esc(d.ut_date || "—") + "</span>" +
        (clickable ? "<span>exposure " + esc(d.exposure_id) + " &rarr;</span>" : "") + "</div>";
    if (clickable) {
      b.addEventListener("click", function () { openExposure(d.exposure_id, d.det_uid); });
    }
    return b;
  }

  /* ── card: one linked track ────────────────────────────────────────── */
  function trackCard(t) {
    var d = el("div", "card", null);
    var title = t.nearest_known
      ? esc(t.nearest_known)
      : '<span class="n-novel">no catalogue match</span>';
    var cls = t.honesty_class === "recovery" ? "recovery"
            : t.honesty_class === "unchecked" ? "unchecked" : "candidate";
    var clsLabel = t.honesty_class === "recovery" ? "recovery"
                 : t.honesty_class === "unchecked" ? "unchecked"
                 : "unconfirmed";
    d.innerHTML =
      '<div class="card-h"><span class="card-t big">' + title + "</span>" +
        badge(cls, clsLabel) + "</div>" +
      '<div class="card-sub">' + esc(t.ut_date || "") + " · " + esc(t.n_det) +
        " detections across " + esc(t.n_fields) + " field" + (t.n_fields === 1 ? "" : "s") + "</div>" +
      '<div class="kv">' +
        kvRow("rate", num(t.rate_arcsec_hr, 1) + " ″/hr", true) +
        kvRow("motion PA", num(t.motion_pa_deg, 2) + "°") +
        kvRow("arc", fmtArcMin(t.arc_min)) +
        kvRow("fit rms", num(t.rms_arcsec, 2) + " ″") +
        kvRawRow("novelty", noveltyText(t.novelty_status)) +
        (t.nearest_sep_arcsec != null ? kvRow("catalogue sep.", num(t.nearest_sep_arcsec, 1) + " ″") : "") +
        (t.rate_ratio != null ? kvRow("rate ratio", num(t.rate_ratio, 3)) : "") +
      "</div>";

    if (t.honesty_class === "recovery") {
      d.appendChild(el("div", "warnline",
        '<span class="m">&#9679;</span><span>Found blind, then matched to a catalogued object. ' +
        'This is a <b>validation of the detector</b>, not a discovery — the object was already known.</span>'));
    }

    var members = t.members || [];
    if (members.length) {
      var wrap = el("div", null, null);
      wrap.appendChild(el("div", "card-sub", "Member detections — open one"));
      var list = el("div", null, null);
      list.style.cssText = "display:flex;flex-wrap:wrap;gap:5px;margin-top:7px";
      members.forEach(function (m) {
        var mb = el("button", "back", esc("exp " + m.exposure_id + " · " + fmtTimeOfDay(m.obsjd)));
        mb.type = "button";
        mb.style.cssText = "padding:5px 8px;font-size:8.5px;letter-spacing:.14em";
        mb.addEventListener("click", function () { openExposure(m.exposure_id, m.det_uid); });
        list.appendChild(mb);
      });
      wrap.appendChild(list);
      d.appendChild(wrap);
    }
    return d;
  }

  /* ── card: one night ───────────────────────────────────────────────── */
  function nightCard(n) {
    var d = el("div", "card", null);
    d.innerHTML =
      '<div class="card-h"><span class="card-t big">' + esc(n.ut_date) + "</span>" +
        badge("cell", "night") + "</div>" +
      '<div class="kv">' +
        kvRow("exposures", intf(n.n_exposures), true) +
        kvRow("detections", intf(n.n_detections)) +
        kvRow("fast-mover cand.", intf(n.n_short)) +
        kvRawRow("braai passers", n.n_braai_pass ? intf(n.n_braai_pass)
                 : '<span class="notrun">not run</span>') +
        kvRow("linked tracks", intf(n.n_tracks)) +
      "</div>";
    return d;
  }

  /* ═════════════════════════════════════════════════ cell drill-down ══ */
  function findCell(key) {
    var rows = (DATA.cells && DATA.cells.rows) || [];
    for (var i = 0; i < rows.length; i++) if (rows[i].cell_key === key) return rows[i];
    return null;
  }

  function renderCellDetail(host, key) {
    var cell = findCell(key);
    if (!cell) { activeCellKey = null; renderView(); return; }

    var back = el("button", "back", "&larr;&nbsp;&nbsp;all sky cells");
    back.type = "button";
    back.addEventListener("click", function () {
      activeCellKey = null;
      location.hash = "#cells";
      renderView();
    });

    var det = el("div", "detail", null);
    det.appendChild(back);

    var idb = el("div", "detail-id", null);
    idb.innerHTML =
      "<h3>" + esc(cell.cell_key) + "</h3>" +
      '<div class="card-sub">field ' + esc(cell.field) + " · ccdid " + esc(cell.ccdid) +
      " · qid " + esc(cell.qid) + " · fid " + esc(cell.fid) + " — one patch of sky, " +
      esc(cell.n_epochs) + " repeat visit" + (cell.n_epochs === 1 ? "" : "s") + "</div>";
    det.appendChild(idb);

    if (cell.quadrant_ambiguous) {
      det.appendChild(el("div", "warnline", AMBIGUOUS_HTML));
    }

    var grid = el("div", "idgrid", null);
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
    det.appendChild(grid);

    /* The stack itself — the reason a cell is worth opening. Placed above the
       timeline: the timeline says WHEN the visits happened, this shows WHAT
       changed between them. */
    det.appendChild(el("div", "stitle", "The aligned stack — blink through the visits"));
    var stackHost = el("div", null, null);
    stackHost.id = "stackHost";
    det.appendChild(stackHost);

    det.appendChild(el("div", "stitle", "Epoch timeline"));
    det.appendChild(el("div", "hint",
      cell.n_epochs > 1
        ? "Each card is one visit to this patch, placed by its observation time — " +
          "not evenly spaced — so the real cadence is visible. First visit " +
          "<b>" + esc(fmtTimeOfDay(Math.min.apply(null, cell.epochs.map(function (e) { return e.obsjd; })))) +
          "</b>, then <b>" + esc(fmtSpan(cell.span_hours)) + "</b> to the last. Click a card for that " +
          "exposure's detections."
        : "One exposure on file for this cell — no repeat-visit stack to compare against yet."));

    var tlWrap = el("div", "tl-wrap", null);
    tlWrap.id = "tlWrap";
    det.appendChild(tlWrap);
    var tlNote = el("div", "tl-scrollnote", null);
    tlNote.id = "tlNote";
    det.appendChild(tlNote);

    det.appendChild(el("div", "stitle", "Detections in the selected epoch"));
    var status = el("div", "hint", "Select an epoch above to list its detections.");
    status.id = "epStatus";
    det.appendChild(status);
    var dw = el("div", null, null);
    dw.id = "epDetections";
    det.appendChild(dw);

    host.appendChild(det);
    renderTimeline(cell);
    renderStack(cell);
  }

  /* ═══════════════════════════════════════════ the aligned image stack ══
     N visits to one patch of sky, every one resampled onto the SAME pixel
     grid at build time (ZTF dithers between visits, so the raw frames are not
     aligned and blinking them would show fake motion).

     Two layers: ZTF's deep reference co-add as the static sky, and this
     epoch's difference as a change overlay - transparent where nothing
     changed, amber where something brightened, cyan where something faded.
     Step or blink through the epochs and the changes are what move. */
  var stack = null;      // the live viewer state, or null when none is mounted

  function renderStack(cell) {
    var host = $("stackHost");
    if (!host) return;
    host.innerHTML = "";
    stack = null;

    if ((cell.n_epochs || 0) < 2) {
      host.appendChild(el("div", "hint",
        "One visit on file for this cell, so there is nothing to blink it against. " +
        "A stack needs at least two epochs of the same patch."));
      return;
    }

    var status = el("div", "hint", "Loading the image stack…");
    host.appendChild(status);

    fetchJSON(STACK_URL(cell.cell_key)).then(function (man) {
      host.innerHTML = "";
      mountStack(host, cell, man);
    })["catch"](function () {
      /* Why there is no stack matters. "Not built yet" and "these frames
         cannot be trusted to be the same patch of sky" are very different
         statements, and the builder already recorded which one applies. */
      return stackIndex().then(function (idx) {
        var why = null;
        (((idx || {}).skipped) || []).forEach(function (s) {
          if (s.cell_key === cell.cell_key) why = s.reason;
        });
        host.innerHTML = "";
        host.appendChild(el("div", "hint", why
          ? "No image stack for this cell — " + esc(why) + "."
          : "No baked image stack for this cell yet. The pictures are a separate " +
            "build step from the catalog: <code>.venv/bin/python ui/build_cell_stacks.py</code>. " +
            "The epoch timeline and detections below are unaffected."));
      });
    })["catch"](function () { /* index missing too - the note above already stands */ });
  }

  var stackIdx = null;
  function stackIndex() {
    if (stackIdx) return stackIdx;
    stackIdx = fetchJSON(STACK_INDEX_URL)["catch"](function () { return null; });
    return stackIdx;
  }

  function mountStack(host, cell, man) {
    var W = man.grid.width, H = man.grid.height;
    var dir = STACK_DIR(cell.cell_key);
    var epochs = man.epochs || [];

    var view = el("div", "stk-view", null);
    /* Size the box to the DATA's aspect so the quadrant fills it. A fixed-height
       box leaves ~300px of dead black either side of a square ZTF quadrant. */
    view.style.aspectRatio = W + " / " + H;
    var pan = el("div", "stk-pan", null);
    var sky = null;
    if (man.sky) {
      sky = el("img", "stk-img stk-sky", null);
      sky.src = dir + man.sky;
      sky.alt = "Deep reference co-add for " + cell.cell_key;
      pan.appendChild(sky);
    }
    var ov = el("img", "stk-img stk-ov", null);
    ov.alt = "Change overlay";
    pan.appendChild(ov);
    view.appendChild(pan);
    var marks = el("div", "stk-marks", null);
    view.appendChild(marks);
    var tip = el("div", "stk-tip", null);
    view.appendChild(tip);
    host.appendChild(view);

    /* preload every overlay before blinking, or the first pass through the
       epochs stutters as each PNG arrives and reads as the data being jumpy */
    epochs.forEach(function (e) { var i = new Image(); i.src = dir + e.image; });

    var S = {
      i: 0, scale: 1, tx: 0, ty: 0, playing: false, timer: null,
      showSky: !!man.sky, showMarks: true, opacity: 1
    };
    stack = S;

    /* ── layout: pan/zoom in view coordinates ─────────────────────────── */
    /* Fit the WHOLE quadrant, not just its width: this is a survey cell, and
       the first question is what the patch looks like as a patch. Fitting to
       width crops ~40% of the frame off the bottom at this aspect. */
    function fit() {
      var vw = view.clientWidth || W, vh = view.clientHeight || H;
      S.scale = Math.min(vw / W, vh / H);
      S.tx = 0;
      S.ty = 0;
      layout();
    }
    function clamp() {
      var vw = view.clientWidth, vh = view.clientHeight;
      var iw = W * S.scale, ih = H * S.scale;
      S.tx = iw <= vw ? (vw - iw) / 2 : Math.min(0, Math.max(vw - iw, S.tx));
      S.ty = ih <= vh ? (vh - ih) / 2 : Math.min(0, Math.max(vh - ih, S.ty));
    }
    function layout() {
      clamp();
      pan.style.width = W + "px";
      pan.style.height = H + "px";
      pan.style.transform = "translate(" + S.tx + "px," + S.ty + "px) scale(" + S.scale + ")";
      placeMarks();
    }

    /* Markers live in an UNSCALED layer and are positioned from the image
       coordinates every frame, so a zoomed-in view gets more separation
       between reticles rather than fatter reticles. */
    function placeMarks() {
      var kids = marks.children;
      for (var i = 0; i < kids.length; i++) {
        var m = kids[i];
        var x = Number(m.getAttribute("data-x")), y = Number(m.getAttribute("data-y"));
        m.style.left = (S.tx + x * S.scale) + "px";
        m.style.top = (S.ty + y * S.scale) + "px";
      }
    }

    function showMarks(ep) {
      marks.innerHTML = "";
      if (!S.showMarks) return;
      (ep.markers || []).forEach(function (k) {
        var cls = "stk-m" + (k.route === "SHORT_NEA_CANDIDATE" ? " short" : "") +
                  (k.sign < 0 ? " neg" : "");
        var m = el("button", cls, null);
        m.type = "button";
        m.setAttribute("data-x", k.x);
        m.setAttribute("data-y", k.y);
        m.setAttribute("aria-label", k.row_id);
        m.addEventListener("mouseenter", function () { showTip(k, m); });
        m.addEventListener("mouseleave", hideTip);
        m.addEventListener("focus", function () { showTip(k, m); });
        m.addEventListener("blur", hideTip);
        m.addEventListener("click", function (e) {
          e.stopPropagation();
          selectEpoch(ep.exposure_id);
        });
        marks.appendChild(m);
      });
      placeMarks();
    }

    function showTip(k, node) {
      var bits = [
        "<b>" + esc(k.row_id) + "</b>",
        "S/N " + esc(num(k.snr, 1)),
        k.sign < 0 ? "faded" : "brightened"
      ];
      if (k.elongation != null) bits.push("elong " + esc(num(k.elongation, 2)));
      if (k.route) bits.push(esc(ROUTE_TEXT[k.route] || k.route));
      if (k.verdict) bits.push(esc(k.verdict));
      tip.innerHTML = bits.join(" · ");
      tip.style.left = node.style.left;
      tip.style.top = node.style.top;
      tip.classList.add("on");
    }
    function hideTip() { tip.classList.remove("on"); }

    /* ── epoch selection ──────────────────────────────────────────────── */
    function setEpoch(i, tellPage) {
      S.i = (i + epochs.length) % epochs.length;
      var ep = epochs[S.i];
      ov.src = dir + ep.image;
      showMarks(ep);
      label.innerHTML =
        "<b>" + esc(fmtTimeOfDay(ep.obsjd)) + "</b> · " + esc(ep.ut_date) +
        " · visit " + (S.i + 1) + " of " + epochs.length +
        ' <span class="stk-sub">' + intf(ep.n_detections) + " detections" +
        (ep.n_short ? " · " + intf(ep.n_short) + " fast-mover" : "") + "</span>";
      slider.value = String(S.i);
      if (tellPage) selectEpoch(ep.exposure_id);
    }

    function play(on) {
      S.playing = on;
      playBtn.textContent = on ? "❚❚  pause" : "▶  blink";
      playBtn.setAttribute("aria-pressed", String(on));
      if (S.timer) { clearInterval(S.timer); S.timer = null; }
      if (on) S.timer = setInterval(function () { setEpoch(S.i + 1, false); }, 700);
    }

    /* ── controls ─────────────────────────────────────────────────────── */
    var bar = el("div", "stk-bar", null);
    var label = el("div", "stk-label", null);

    var prev = el("button", "stk-b", "◀");
    prev.type = "button"; prev.title = "previous visit";
    prev.addEventListener("click", function () { play(false); setEpoch(S.i - 1, false); });

    var playBtn = el("button", "stk-b stk-play", "▶  blink");
    playBtn.type = "button";
    playBtn.addEventListener("click", function () { play(!S.playing); });

    var next = el("button", "stk-b", "▶");
    next.type = "button"; next.title = "next visit";
    next.addEventListener("click", function () { play(false); setEpoch(S.i + 1, false); });

    var slider = el("input", "stk-range", null);
    slider.type = "range"; slider.min = "0"; slider.max = String(epochs.length - 1);
    slider.step = "1"; slider.value = "0";
    slider.setAttribute("aria-label", "visit");
    slider.addEventListener("input", function () { play(false); setEpoch(Number(slider.value), false); });

    bar.appendChild(prev); bar.appendChild(playBtn); bar.appendChild(next);
    bar.appendChild(slider); bar.appendChild(label);
    host.appendChild(bar);

    /* second row: what is drawn, and how strongly */
    var bar2 = el("div", "stk-bar stk-bar2", null);
    function toggle(txt, on, fn) {
      var b = el("button", "stk-t", esc(txt));
      b.type = "button";
      b.setAttribute("aria-pressed", String(on));
      b.addEventListener("click", function () {
        on = !on;
        b.setAttribute("aria-pressed", String(on));
        fn(on);
      });
      bar2.appendChild(b);
      return b;
    }
    if (man.sky) {
      toggle("deep sky", true, function (on) { sky.style.display = on ? "" : "none"; });
    }
    toggle("markers", true, function (on) { S.showMarks = on; showMarks(epochs[S.i]); });

    var op = el("input", "stk-range stk-op", null);
    op.type = "range"; op.min = "0"; op.max = "100"; op.value = "100";
    op.setAttribute("aria-label", "change overlay strength");
    op.addEventListener("input", function () { ov.style.opacity = String(Number(op.value) / 100); });
    bar2.appendChild(el("span", "stk-oplab", "changes"));
    bar2.appendChild(op);

    var rst = el("button", "stk-t", "reset view");
    rst.type = "button";
    rst.addEventListener("click", fit);
    bar2.appendChild(rst);
    host.appendChild(bar2);

    /* ── legend + provenance. The picture must carry its own caveats. ─── */
    var lg = el("div", "stk-legend", null);
    var sd = man.sky_display, dd = man.display;
    lg.innerHTML =
      '<span class="stk-key"><i class="sw pos"></i>brightened / appeared</span>' +
      '<span class="stk-key"><i class="sw neg"></i>faded</span>' +
      '<span class="stk-key"><i class="sw base"></i>deep sky (unchanged)</span>' +
      '<span class="stk-key"><i class="sw mk"></i>catalogued detection</span>';
    host.appendChild(lg);

    var prov = el("div", "stk-prov", null);
    prov.innerHTML =
      "Every visit is resampled onto one shared pixel grid — ZTF dithers " +
      "between visits by a few pixels, and without that step a blink shows " +
      "motion that is not there. " +
      (sd ? "The sky underneath is <b>" + esc(sd.product) + "</b>" +
            (sd.n_frames ? " (" + intf(sd.n_frames) + " frames" +
              (sd.maglimit ? ", limiting mag " + esc(num(sd.maglimit, 1)) : "") + ")" : "") +
            " — the static sky each difference was measured against, not one of the visits. "
          : "No deep reference is baked for this cell, so only the changes are drawn. ") +
      "Colour marks where <b>" + esc(dd.product) + "</b> departs from zero, fading in at the " +
      "pipeline's own " + esc(dd.floor_sigma) + "σ detection threshold so the picture lights up the " +
      "same population the catalog was drawn from. One shared stretch across all " +
      "visits — per-frame autoscaling would erase the brightness changes this exists to show. " +
      "Display only: detection and measurement ran on the full-resolution difference.";
    host.appendChild(prov);

    /* ── pan / zoom ───────────────────────────────────────────────────── */
    view.addEventListener("wheel", function (e) {
      e.preventDefault();
      var r = view.getBoundingClientRect();
      var cx = e.clientX - r.left, cy = e.clientY - r.top;
      var min = (view.clientWidth || W) / W;
      var s2 = Math.min(8, Math.max(min, S.scale * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
      // keep the sky under the cursor fixed while zooming
      S.tx = cx - (cx - S.tx) * (s2 / S.scale);
      S.ty = cy - (cy - S.ty) * (s2 / S.scale);
      S.scale = s2;
      layout();
    }, { passive: false });

    var drag = null;
    view.addEventListener("pointerdown", function (e) {
      if (e.target.classList.contains("stk-m")) return;
      drag = { x: e.clientX, y: e.clientY, tx: S.tx, ty: S.ty };
      view.setPointerCapture(e.pointerId);
      view.classList.add("grabbing");
    });
    view.addEventListener("pointermove", function (e) {
      if (!drag) return;
      S.tx = drag.tx + (e.clientX - drag.x);
      S.ty = drag.ty + (e.clientY - drag.y);
      layout();
    });
    function endDrag() { drag = null; view.classList.remove("grabbing"); }
    view.addEventListener("pointerup", endDrag);
    view.addEventListener("pointercancel", endDrag);

    window.addEventListener("resize", fit);

    setEpoch(0, false);
    fit();
  }

  /* Stop a running blink when the page moves on, or the timer keeps firing
     against detached nodes for the rest of the session. */
  function stopStack() {
    if (stack && stack.timer) { clearInterval(stack.timer); stack.timer = null; }
    stack = null;
  }

  /* ── the timeline: positioned by obsjd, lanes from MEASURED heights ──
     A previous version assumed a 58px card against a ~72px rendered one and
     overlapped by ~6px. So: place every card, read its real box, THEN assign
     lanes. Nothing here is a guess. */
  var LANE_GAP = 8, MIN_GAP_PX = 8, BASE_OFFSET = 22, MAX_LANES = 6;

  /* Assign lanes for a given track width. Two cards may share a lane only if
     they do not overlap in x — so a tight cadence stacks downward instead of
     colliding, and the x position always stays true to obsjd. */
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

    // pass 1 — build the cards so they can be measured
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

    // pass 2 — measure, then lay out with the numbers the browser reports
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

    /* Fit inside the container first — a track wider than its wrapper hides
       epochs behind a horizontal scrollbar nobody sees. Only widen (and then
       say so) if stacking would need an absurd number of lanes. */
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

  /* ═══════════════════════════════ exposure drill-down (other views) ══ */
  function exposurePanelHost() {
    var p = el("div", null, null);
    p.id = "expPanel";
    return p;
  }

  function openExposure(exposureId, highlightUid) {
    exposureId = Number(exposureId);
    pendingExposure = exposureId;
    var host = $("expPanel");
    if (!host) return;
    host.innerHTML = "";
    var det = el("div", "detail", null);
    det.appendChild(el("div", "stitle", "Exposure " + exposureId + " — every detection in the export"));
    var status = el("div", "hint", "Loading exposure " + exposureId + "…");
    det.appendChild(status);
    var body = el("div", null, null);
    det.appendChild(body);
    host.appendChild(det);
    host.scrollIntoView({ behavior: "smooth", block: "nearest" });

    fetchExposure(exposureId).then(function (ex) {
      if (pendingExposure !== exposureId) return;
      status.innerHTML = exposureBlurb(ex);
      if (ex.quadrant_ambiguous) {
        var w = el("div", "warnline", AMBIGUOUS_HTML);
        det.insertBefore(w, body);
      }
      body.innerHTML = "";
      body.appendChild(detectionTable(ex, highlightUid));
      var mark = body.querySelector("tr.mark");
      if (mark) mark.scrollIntoView({ behavior: "smooth", block: "center" });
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
        '<td class="n">' + braaiText(d.braai_p_real) + "</td>" +
        "<td>" + verdictText(d.final_verdict) + "</td>";
      frag.appendChild(tr);
    });
    tb.appendChild(frag);
    table.appendChild(tb);
    scroll.appendChild(table);
    return scroll;
  }

  function fetchJSON(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    });
  }

  function fetchExposure(id) {
    if (exposureCache[id]) return Promise.resolve(exposureCache[id]);
    return fetch(EXPOSURE_URL(id)).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(function (j) { exposureCache[id] = j; return j; });
  }

  /* ══════════════════════════════════════════════════════════════ boot ══ */
  function initialView() {
    var h = (location.hash || "").replace(/^#/, "");
    if (h) {
      var parts = h.split("/");
      if (viewById(parts[0])) {
        if (parts[0] === "cells" && parts[1]) activeCellKey = decodeURIComponent(parts[1]);
        return parts[0];
      }
    }
    try {
      var saved = localStorage.getItem(LS_VIEW);
      if (saved && viewById(saved)) return saved;
    } catch (e) {}
    return "cells";
  }

  function boot() {
    bootChrome();

    var jobs = [fetch(SUMMARY_URL).then(function (r) { return r.json(); })["catch"](function () { return null; })];
    VIEWS.forEach(function (v) {
      jobs.push(fetch(VIEW_URL(v.id)).then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })["catch"](function () { return null; }));
    });

    Promise.all(jobs).then(function (res) {
      SUMMARY = res[0];
      VIEWS.forEach(function (v, i) { if (res[i + 1]) DATA[v.id] = res[i + 1]; });
      renderSummary();
      activeView = initialView();
      renderTabs();
      renderView();
    })["catch"](function (err) {
      var body = $("viewBody");
      if (body) body.appendChild(el("div", "empty",
        "<h3>Could not load the survey export</h3><p>" +
        esc(err && err.message ? err.message : String(err)) +
        ". Serve the project root with <code>./serve.sh</code> and reload.</p>"));
    });

    addEventListener("hashchange", function () {
      var h = (location.hash || "").replace(/^#/, "");
      var parts = h.split("/");
      if (!viewById(parts[0])) return;
      var nextCell = parts[0] === "cells" && parts[1] ? decodeURIComponent(parts[1]) : null;
      if (parts[0] === activeView && nextCell === activeCellKey) return;
      activeCellKey = nextCell;
      selectView(parts[0], false);
    });

    // the lane assignment depends on the container's pixel width
    var t = null;
    addEventListener("resize", function () {
      if (activeView !== "cells" || !activeCellKey) return;
      clearTimeout(t);
      t = setTimeout(function () {
        var c = findCell(activeCellKey);
        if (c) renderTimeline(c);
      }, 150);
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
