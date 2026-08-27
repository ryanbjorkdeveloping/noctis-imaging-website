/* ztf-sky-context: named deep-sky objects near the current view.
 *
 * Self-sufficient IIFE (mirrors panel.js / nearby.js): injects its own
 *   <link rel="stylesheet" href="sky-context.css"> into <head>, polls for
 *   window.__aladin AND for fetch('data/sky_context.json') to resolve, then
 *   listens to the aladin `zoomChanged` / `positionChanged` events (debounced
 *   150 ms) and re-renders the baked list of named objects inside the current
 *   view's axis-aligned bbox.
 *
 * The data is BAKED at build time by ui/build_sky_context.py (a SIMBAD cone
 *   search query) — no live external calls at view time, per the project's
 *   strict CSP. If the bake failed the JSON carries n_objects=0 and this
 *   panel shows its empty-state.
 *
 * Contract:
 *   - window.__aladin: the Aladin v3 instance. We use getRaDec(), getFov(),
 *     on('zoomChanged'/'positionChanged'), gotoRaDec(), setFoV().
 *   - on row click we EMIT (informational; no other worker listens yet):
 *       window.dispatchEvent(new CustomEvent('ztf:absolute-click',
 *         { detail: { ra, dec, name, otype, mag } }))
 *     The event name 'ztf:absolute-click' is lowercase exactly — keep it.
 *
 * Honesty / framing: KNOWN named objects from SIMBAD. NEVER say "discovery"
 *   or "novel" here — these are catalogued deep-sky objects, the "you are
 *   here" anchors of real astronomy, not our pipeline's detections.
 */

(function () {
  "use strict";

  // --- Guard against double-registration -----------------------------------
  if (window.__ztfSkyContextBooted) return;
  window.__ztfSkyContextBooted = true;

  var POLL_MS = 100;
  var POLL_TIMEOUT_MS = 6000;        // bail quietly if aladin + JSON missing
  var DEBOUNCE_MS = 150;
  var FOCUS_FOV = 0.3;              // deg — tighten zoom on row click
  var MAX_ROWS = 12;                // top-N nearest named objects per view
  var JSON_URL = (window.__ztfDataBase || "") + "data/sky_context.json";

  // --- DOM helpers ---------------------------------------------------------
  function el(tag, cls, html) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }
  function txt(s) { return document.createTextNode(s == null ? "" : String(s)); }

  function toNum(v) {
    if (v == null || v === "") return NaN;
    var n = Number(v);
    return Number.isFinite(n) ? n : NaN;
  }
  function fmtNum(v, digits) {
    var n = toNum(v);
    if (!Number.isFinite(n)) return "\u2014";
    return n.toFixed(digits);
  }

  // --- State ----------------------------------------------------------------
  var panel, header, countSpan, chevron, body, rowsContainer, emptyMsg, honesty;
  var objects = null;               // the baked JSON's `objects` array
  var failed = false;               // network_failed flag in JSON
  var collapsed = false;
  var debounceTimer = null;

  // --- Build DOM ------------------------------------------------------------
  function buildPanel() {
    panel = el("div", "ztf-sky-panel");

    header = el("div", "ztf-sky-header");
    header.setAttribute("role", "button");
    header.setAttribute("tabindex", "0");
    header.setAttribute("aria-label", "Toggle sky context panel");
    var left = el("div", "ztf-sky-header-left");
    countSpan = el("span", "ztf-sky-count", "sky context: loading\u2026");
    left.appendChild(countSpan);
    header.appendChild(left);
    chevron = el("span", "ztf-sky-chevron", "\u25bc");   // down = expanded
    header.appendChild(chevron);

    body = el("div", "ztf-sky-body");
    rowsContainer = el("div", "ztf-sky-rows");
    emptyMsg = el("div", "ztf-sky-empty",
      "No named deep-sky objects in this view's cone.");
    emptyMsg.style.display = "none";
    body.appendChild(rowsContainer);
    body.appendChild(emptyMsg);
    honesty = el("div", "ztf-sky-honesty",
      "Baked at build time; not a live catalog. Stays under the strict CSP.");
    body.appendChild(honesty);

    panel.appendChild(header);
    panel.appendChild(body);
    document.body.appendChild(panel);

    header.addEventListener("click", toggleCollapse);
    header.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " " || e.keyCode === 13 || e.keyCode === 32) {
        e.preventDefault();
        toggleCollapse();
      }
    });

    // Default COLLAPSED, same rationale as ui/nearby.js — a clean first paint;
    // an explicit "0" (the user reopened it before) un-collapses.
    try {
      applyCollapsed(localStorage.getItem("ztf-sky-collapsed") !== "0");
    } catch (_) {
      applyCollapsed(true);
    }
  }

  function applyCollapsed(c) {
    collapsed = c;
    if (c) {
      body.classList.add("ztf-sky-body--hidden");
      chevron.textContent = "\u25b6";   // right = collapsed
    } else {
      body.classList.remove("ztf-sky-body--hidden");
      chevron.textContent = "\u25bc";
    }
  }
  function toggleCollapse() {
    applyCollapsed(!collapsed);
    try { localStorage.setItem("ztf-sky-collapsed", collapsed ? "1" : "0"); } catch (_) {}
  }

  // --- FoV helpers (mirrors nearby.js) -------------------------------------
  function currentHalfSideDeg() {
    var fov = window.__aladin.getFov();
    var w, h;
    if (Array.isArray(fov)) { w = toNum(fov[0]); h = toNum(fov[1]); }
    else { w = toNum(fov); h = w; }
    if (!Number.isFinite(w)) w = NaN;
    if (!Number.isFinite(h)) h = w;
    var maxDeg = Math.max(w, h);
    if (!Number.isFinite(maxDeg) || maxDeg <= 0) return NaN;
    return maxDeg / 2;
  }

  // --- Render ---------------------------------------------------------------
  function renderRow(o, distDeg) {
    // o = { name, ra, dec, otype, mag } (baked), distDeg measured & passed in.
    var self = el("div", "ztf-sky-row");
    self.setAttribute("role", "button");
    self.setAttribute("tabindex", "0");

    var nameEl = el("span", "ztf-sky-name");
    nameEl.appendChild(txt(o.name));
    self.appendChild(nameEl);

    var otypeEl = el("span", "ztf-sky-otype", o.otype || "\u2014");
    self.appendChild(otypeEl);

    var magEl = el("span", "ztf-sky-mag");
    magEl.appendChild(txt("m" + fmtNum(o.mag, 1)));
    self.appendChild(magEl);

    var distEl = el("span", "ztf-sky-row-dist");
    distEl.appendChild(txt(distDeg.toFixed(2) + "\u00b0"));
    self.appendChild(distEl);

    function activate() {
      // Fly aladin to the object + tighten the zoom (informational click).
      try {
        window.__aladin.gotoRaDec(o.ra, o.dec);
        window.__aladin.setFoV(FOCUS_FOV);
      } catch (_) {}
      window.dispatchEvent(new CustomEvent("ztf:absolute-click", {
        detail: { ra: o.ra, dec: o.dec, name: o.name, otype: o.otype, mag: o.mag }
      }));
    }
    self.addEventListener("click", activate);
    self.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " " || e.keyCode === 13 || e.keyCode === 32) {
        e.preventDefault();
        activate();
      }
    });

    return self;
  }

  function update() {
    if (!objects || !window.__aladin) return;
    var al = window.__aladin;
    var radec = al.getRaDec();
    var ra0 = toNum(Array.isArray(radec) ? radec[0] : radec);
    var dec0 = toNum(Array.isArray(radec) ? radec[1] : NaN);
    var halfDeg = currentHalfSideDeg();
    if (!Number.isFinite(ra0) || !Number.isFinite(dec0) || !Number.isFinite(halfDeg)) {
      return;   // aladin not ready; skip silently
    }

    // Axis-aligned bbox selection (equatorial field; no great-circle needed
    // for the ~1.2° context cone + the small zoom-dependent view box).
    var inView = [];
    for (var i = 0; i < objects.length; i++) {
      var o = objects[i];
      if (Math.abs(o.ra - ra0) < halfDeg && Math.abs(o.dec - dec0) < halfDeg) {
        var d = Math.sqrt((o.ra - ra0) * (o.ra - ra0) + (o.dec - dec0) * (o.dec - dec0));
        inView.push({ obj: o, dist: d });
      }
    }
    // Sort by distance from view center (closest first), cap to MAX_ROWS.
    inView.sort(function (a, b) { return a.dist - b.dist; });
    var shown = inView.slice(0, MAX_ROWS);

    // --- header ---
    countSpan.textContent = "context objects: " + inView.length +
      (inView.length > shown.length ? " (" + shown.length + " shown)" : "");

    // --- body ---
    rowsContainer.innerHTML = "";
    if (shown.length === 0) {
      emptyMsg.style.display = "";
      rowsContainer.style.display = "none";
      return;
    }
    emptyMsg.style.display = "none";
    rowsContainer.style.display = "";
    var frag = document.createDocumentFragment();
    for (var j = 0; j < shown.length; j++) {
      frag.appendChild(renderRow(shown[j].obj, shown[j].dist));
    }
    rowsContainer.appendChild(frag);
  }

  function scheduleUpdate() {
    if (debounceTimer !== null) return;
    debounceTimer = setTimeout(function () {
      debounceTimer = null;
      update();
    }, DEBOUNCE_MS);
  }

  // --- Boot -----------------------------------------------------------------
  function injectCSS() {
    var link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = "sky-context.css";
    // Resolve href relative to THIS script's URL (mirror panel.js pattern).
    var scripts = document.getElementsByTagName("script");
    for (var i = scripts.length - 1; i >= 0; i--) {
      var s = scripts[i];
      if (s.src && /sky-context\.js(\?|$)/.test(s.src)) {
        link.href = s.src.replace(/sky-context\.js(\?.*)?$/, "sky-context.css");
        break;
      }
    }
    document.head.appendChild(link);
  }

  function fetchJSON() {
    return fetch(JSON_URL).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    });
  }

  function boot() {
    injectCSS();
    buildPanel();

    var waited = 0;
    var jsonReady = false;
    var jsonErr = false;

    fetchJSON().then(function (j) {
      objects = (j && j.objects) ? j.objects : [];
      failed = !!(j && j.network_failed);
      jsonReady = true;
      maybeFinish();
    }).catch(function () {
      // Fetch failed (file missing? CSP block?). Empty panel is the safe state.
      objects = [];
      failed = true;
      jsonErr = true;
      maybeFinish();
    });

    function maybeFinish() {
      // We finish only once JSON has resolved (success OR failure) AND aladin
      // is ready. Otherwise we keep polling aladin.
      if (jsonReady || jsonErr) {
        if (window.__aladin && (objects !== null)) {
          attachAladin();
          update();
        }
      }
    }

    function poll() {
      if (window.__aladin && (objects !== null)) {
        attachAladin();
        update();
        return;
      }
      waited += POLL_MS;
      if (waited >= POLL_TIMEOUT_MS) {
        if (failed) {
          countSpan.textContent = "sky context: offline (stub)";
        } else if (objects !== null && objects.length === 0) {
          countSpan.textContent = "sky context: empty";
        } else {
          countSpan.textContent = "sky context: unavailable";
        }
        return;
      }
      setTimeout(poll, POLL_MS);
    }
    setTimeout(poll, POLL_MS);
  }

  function attachAladin() {
    var al = window.__aladin;
    // Subscribe to BOTH (some aladin builds only fire one on init). The
    // debounce coalesces dual firing; defensively also re-check on each.
    try { al.on("zoomChanged", scheduleUpdate); } catch (_) {}
    try { al.on("positionChanged", scheduleUpdate); } catch (_) {}
    // First paint after a short tick (events may have already fired pre-attach).
    setTimeout(update, 250);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
