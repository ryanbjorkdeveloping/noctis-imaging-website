/* ztf-nearby: zoom-dependent density-reveal panel.
 *
 * Self-sufficient IIFE (mirrors panel.js / sidebar.js): injects its own
 *   <link rel="stylesheet" href="nearby.css"> into <head>, polls for
 *   window.__aladin and window.__ztfCatalog to exist, then listens to the
 *   aladin `zoomChanged` / `positionChanged` events (debounced 150 ms) and
 *   re-renders the list of catalog detections inside the current FoV.
 *
 * Density reveal (the core behaviour): the catalog is pre-sorted by SNR
 *   descending ONCE at boot. As the view shrinks (zoom-in), we let more
 *   rows show so fainter sources surface in order; as it grows (zoom-out),
 *   we cap back toward the brightest ~30. The cap maxN scales by the RATIO
 *   of the boot-time view AREA to the current view AREA:
 *
 *       maxN = clamp( round( 30 * (initialArea / currentArea) ), 8, 200 )
 *
 *   So:
 *     - whole-field (currentArea == initialArea) -> ~30 brightest
 *     - 4x zoom in (area 1/16) -> 30 * 16 = 480 -> capped to 200, see all
 *     - way out (area > initial) -> ratio < 1 -> floored to 8
 *
 * Contract (read-only for us):
 *   - window.__ztfCatalog: array of detection dicts (per spec). We also
 *     tolerate the {catalog, verdicts} shape panel.js publishes, normalizing
 *     to the same flat array sidebar.js builds.
 *   - window.__aladin: the Aladin v3 instance. We use getRaDec(), getFov(),
 *     on('zoomChanged'/'positionChanged').
 *   - On row click we EMIT (do not consume):
 *       ztf:detection-click   detail = {row_id, stamp_path, ra, dec, snr,
 *                                        sign, final_verdict, braai_pass,
 *                                        braai_p_real}
 *       ztf:detection-navigate detail = {ra, dec, fov: 0.05, row_id}
 *
 * Honesty: this panel surfaces detections produced by OUR pipeline. The
 *   footer line reads "NOT a discovery feed." (consistent with index.html +
 *   panel.js banners). The words "discovery" / "novel" never appear here.
 */

(function () {
  "use strict";

  // --- Guard against double-registration -----------------------------------
  if (window.__ztfNearbyBooted) return;
  window.__ztfNearbyBooted = true;

  var POLL_MS = 100;
  var POLL_TIMEOUT_MS = 5000;       // bail quietly if aladin/catalog missing
  var DEBOUNCE_MS = 150;
  var FOV_NAV = 0.05;               // deg, sent with ztf:detection-navigate
  var HONESTY_TEXT = "NOT a discovery feed.";

  // Density-reveal knobs.
  var MAX_AT_FIT_FOV = 30;          // rows shown when whole-field
  var MIN_SHOWN = 8;
  var HARD_CAP = 200;               // never render more than this many rows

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
  function toBool(v) {
    if (v === true || v === "True" || v === "true" || v === 1 || v === "1") return true;
    if (v === false || v === "False" || v === "false" || v === 0 || v === "0") return false;
    return null;
  }
  function fmtNum(v, digits) {
    var n = toNum(v);
    if (!Number.isFinite(n)) return "\u2014";
    return n.toFixed(digits);
  }

  // --- Catalog snapshot ----------------------------------------------------
  // Read-only: we never clone-mutate the global; we build a flat array view
  // once at boot and sort by SNR desc. 114 rows is tiny.
  function normalizeRow(raw) {
    if (!raw) return null;
    var rid = raw.row_id || raw.rowId;
    if (!rid && raw.stamp_path) {
      rid = String(raw.stamp_path).split("/").pop().replace(/\.npy$/i, "");
    }
    var sign = raw.sign != null ? raw.sign : raw.sign_str;
    // sign may already be a number (+1/-1) or a string "+"/"-".
    var signNum = NaN;
    if (typeof sign === "number") signNum = sign;
    else if (sign === "+" || sign === "pos" || sign === "positive") signNum = 1;
    else if (sign === "-" || sign === "neg" || sign === "negative") signNum = -1;
    else { var s = toNum(sign); if (Number.isFinite(s)) signNum = s; }

    var row = {
      row_id: rid ? String(rid) : "",
      stamp_path: raw.stamp_path != null ? String(raw.stamp_path) : "",
      ra: toNum(raw.ra),
      dec: toNum(raw.dec),
      snr: toNum(raw.snr != null ? raw.snr : raw.SNR),
      elongation: toNum(raw.elongation != null ? raw.elongation : raw.elong),
      orientation: toNum(raw.orientation),
      area: raw.area != null ? raw.area : raw.area_px,
      sign: Number.isFinite(signNum) ? signNum : NaN,
      final_verdict: raw.final_verdict != null ? String(raw.final_verdict) : "",
      braai_pass: toBool(raw.braai_pass),
      braai_p_real: toNum(raw.braai_p_real)
    };
    // need a valid position + a row_id to be useful
    if (!row.row_id) return null;
    if (!Number.isFinite(row.ra) || !Number.isFinite(row.dec)) return null;
    return row;
  }

  function snapshotCatalog() {
    var c = window.__ztfCatalog;
    if (!c) return null;
    var out = [];
    if (Array.isArray(c)) {
      for (var i = 0; i < c.length; i++) {
        var r = normalizeRow(c[i]);
        if (r) out.push(r);
      }
    } else if (c && c.catalog && typeof c.catalog === "object") {
      // panel.js publishes {catalog: {rid: row}, verdicts: {rid: row}}.
      // Merge catalog + verdicts per row_id, like sidebar.js does.
      var keys = Object.keys(c.catalog);
      for (var k = 0; k < keys.length; k++) {
        var rid = keys[k];
        var catRow = c.catalog[rid] || {};
        var verRow = (c.verdicts && c.verdicts[rid]) || {};
        var joined = {};
        for (var f in catRow) joined[f] = catRow[f];
        for (var fv in verRow) joined[fv] = verRow[fv];
        joined.row_id = rid;
        var nr = normalizeRow(joined);
        if (nr) out.push(nr);
      }
    }
    if (out.length === 0) return null;
    // Sort by SNR desc ONCE so zoom-in reveals fainter sources in order.
    out.sort(function (a, b) {
      var sa = Number.isFinite(a.snr) ? a.snr : -Infinity;
      var sb = Number.isFinite(b.snr) ? b.snr : -Infinity;
      return sb - sa;
    });
    return out;
  }

  // --- State ----------------------------------------------------------------
  var panel, header, body, countSpan, fovSpan, chevron, honesty, emptyMsg;
  var rowsContainer;
  var catalog = null;              // sorted-by-SNR-desc snapshot
  var initialAreaDeg2 = null;     // cached on first zoom event (deg^2)
  var collapsed = false;
  var debounceTimer = null;

  // --- Build DOM ------------------------------------------------------------
  function buildPanel() {
    panel = el("div", "ztf-nearby-panel");

    header = el("div", "ztf-nearby-header");
    header.setAttribute("role", "button");
    header.setAttribute("tabindex", "0");
    header.setAttribute("aria-label", "Toggle nearby detections panel");

    var left = el("div", "ztf-nearby-header-left");
    countSpan = el("span", "ztf-nearby-count", "ZTF: \u2014 in view");
    fovSpan = el("span", "ztf-nearby-fov", "");
    left.appendChild(countSpan);
    left.appendChild(fovSpan);
    header.appendChild(left);

    chevron = el("span", "ztf-nearby-chevron", "\u25bc");   // down-pointing = expanded
    header.appendChild(chevron);

    body = el("div", "ztf-nearby-body");
    rowsContainer = el("div", "ztf-nearby-rows");
    emptyMsg = el("div", "ztf-nearby-empty", "no sources in current view.");
    emptyMsg.style.display = "none";
    body.appendChild(rowsContainer);
    body.appendChild(emptyMsg);

    honesty = el("div", "ztf-nearby-honesty", HONESTY_TEXT);
    body.appendChild(honesty);

    panel.appendChild(header);
    panel.appendChild(body);
    document.body.appendChild(panel);

    // collapse toggle (header click + keyboard)
    header.addEventListener("click", toggleCollapse);
    header.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " " || e.keyCode === 13 || e.keyCode === 32) {
        e.preventDefault();
        toggleCollapse();
      }
    });

    // Default COLLAPSED — the sky is the hero on first paint, not a wall of
    // panels; a user who explicitly reopened it last time (localStorage "0")
    // gets it open again. Only an explicit "0" un-collapses.
    try {
      applyCollapsed(localStorage.getItem("ztf-nearby-collapsed") !== "0");
    } catch (_) {
      applyCollapsed(true);
    }
  }

  function applyCollapsed(c) {
    collapsed = c;
    if (c) {
      body.classList.add("ztf-nearby-body--hidden");
      chevron.textContent = "\u25b6";   // right-pointing = collapsed
    } else {
      body.classList.remove("ztf-nearby-body--hidden");
      chevron.textContent = "\u25bc";
    }
  }
  function toggleCollapse() {
    applyCollapsed(!collapsed);
    try { localStorage.setItem("ztf-nearby-collapsed", collapsed ? "1" : "0"); } catch (_) {}
  }

  // --- FoV helpers ----------------------------------------------------------
  // aladin.getFov() -> [widthDeg, heightDeg] (degrees on sky). Some builds
  // return a single value; we handle both. Half-side in degrees.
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
  function currentAreaDeg2() {
    var fov = window.__aladin.getFov();
    var w, h;
    if (Array.isArray(fov)) { w = toNum(fov[0]); h = toNum(fov[1]); }
    else { w = toNum(fov); h = w; }
    if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return NaN;
    return w * h;
  }

  // --- Render ---------------------------------------------------------------
  function fmtFovLabel(deg) {
    if (!Number.isFinite(deg)) return "";
    if (deg >= 1.0) return deg.toFixed(2) + "\u00b0";
    if (deg >= 1 / 60) return (deg * 60).toFixed(1) + "'";
    return (deg * 3600).toFixed(0) + '"';
  }

  function renderRow(row) {
    var div = el("div", "ztf-nearby-row");
    div.setAttribute("data-row-id", row.row_id);

    var signPos = Number.isFinite(row.sign) && row.sign > 0;
    var dot = el("span", "ztf-nearby-dot " + (signPos ? "ztf-nearby-dot--pos" : "ztf-nearby-dot--neg"));
    div.appendChild(dot);

    var mid = el("div", "ztf-nearby-row-main");
    var rid = el("div", "ztf-nearby-row-id");
    rid.appendChild(txt(row.row_id));
    mid.appendChild(rid);
    var meta = el("div", "ztf-nearby-row-meta");
    meta.appendChild(txt("SNR " + fmtNum(row.snr, 1)));
    var verdict = row.final_verdict && row.final_verdict !== "" ? row.final_verdict : "\u2014";
    meta.appendChild(txt(" \u00b7 " + verdict));
    mid.appendChild(meta);
    div.appendChild(mid);

    if (row.braai_pass === true) {
      var badge = el("span", "ztf-nearby-badge", "\u2713 braai");
      div.appendChild(badge);
    }

    div.addEventListener("click", function () {
      window.dispatchEvent(new CustomEvent("ztf:detection-click", {
        detail: {
          row_id: row.row_id,
          stamp_path: row.stamp_path,
          ra: row.ra,
          dec: row.dec,
          snr: row.snr,
          sign: Number.isFinite(row.sign) ? row.sign : null,
          final_verdict: row.final_verdict,
          braai_pass: row.braai_pass === true,
          braai_p_real: row.braai_p_real
        }
      }));
      window.dispatchEvent(new CustomEvent("ztf:detection-navigate", {
        detail: { ra: row.ra, dec: row.dec, fov: FOV_NAV, row_id: row.row_id }
      }));
    });

    return div;
  }

  function update() {
    if (!catalog || !window.__aladin) return;
    var al = window.__aladin;
    var radec = al.getRaDec();
    var ra0 = toNum(Array.isArray(radec) ? radec[0] : radec);
    var dec0 = toNum(Array.isArray(radec) ? radec[1] : NaN);
    var halfDeg = currentHalfSideDeg();
    var areaDeg2 = currentAreaDeg2();
    if (!Number.isFinite(ra0) || !Number.isFinite(dec0) || !Number.isFinite(halfDeg)) {
      return;   // aladin not ready; skip silently
    }

    // cache initial area on first usable event
    if (initialAreaDeg2 === null && Number.isFinite(areaDeg2) && areaDeg2 > 0) {
      initialAreaDeg2 = areaDeg2;
    }

    // Density-reveal cap. whole-field -> 30; deep zoom -> up to HARD_CAP.
    var maxN = HARD_CAP;
    if (initialAreaDeg2 !== null && Number.isFinite(areaDeg2) && areaDeg2 > 0) {
      var ratio = initialAreaDeg2 / areaDeg2;
      maxN = Math.round(MAX_AT_FIT_FOV * ratio);
      if (maxN < MIN_SHOWN) maxN = MIN_SHOWN;
      if (maxN > HARD_CAP) maxN = HARD_CAP;
    }

    // Axis-aligned fov box selection (equatorial field; fine for our use).
    var inView = [];
    for (var i = 0; i < catalog.length; i++) {
      var r = catalog[i];
      if (Math.abs(r.ra - ra0) < halfDeg && Math.abs(r.dec - dec0) < halfDeg) {
        inView.push(r);
        if (inView.length >= HARD_CAP * 2) break; // safety; we slice below
      }
    }
    // The catalog is already SNR-desc globally, but inside a small view the
    // local SNR ordering is the same since we pre-sorted. Re-sort defensively
    // (cheap on the inView subset) in case the global sort was stable-tied.
    inView.sort(function (a, b) {
      var sa = Number.isFinite(a.snr) ? a.snr : -Infinity;
      var sb = Number.isFinite(b.snr) ? b.snr : -Infinity;
      return sb - sa;
    });
    var shown = inView.slice(0, maxN);

    // --- header ---
    countSpan.textContent = "ZTF: " + inView.length + " in view" +
      (inView.length > shown.length ? " (" + shown.length + " shown)" : "");
    var fovArr = al.getFov();
    var fovDeg = Array.isArray(fovArr) ? toNum(fovArr[0]) : toNum(fovArr);
    fovSpan.textContent = Number.isFinite(fovDeg) ? ("FoV " + fmtFovLabel(fovDeg)) : "";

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
      frag.appendChild(renderRow(shown[j]));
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
    link.href = "nearby.css";
    // Resolve href relative to THIS script's URL (not document base),
    // exact pattern from panel.js's injection block.
    var scripts = document.getElementsByTagName("script");
    for (var i = scripts.length - 1; i >= 0; i--) {
      var s = scripts[i];
      if (s.src && /nearby\.js(\?|$)/.test(s.src)) {
        link.href = s.src.replace(/nearby\.js(\?.*)?$/, "nearby.css");
        break;
      }
    }
    document.head.appendChild(link);
  }

  function boot() {
    injectCSS();
    buildPanel();

    var waited = 0;
    function poll() {
      if (window.__aladin && window.__ztfCatalog) {
        catalog = snapshotCatalog();
        if (catalog) {
          attachAladin();
          update();
          return;
        }
      }
      waited += POLL_MS;
      if (waited >= POLL_TIMEOUT_MS) {
        // bail quietly: show a dim status, never throw.
        countSpan.textContent = "ZTF: catalog unavailable";
        fovSpan.textContent = "";
        return;
      }
      setTimeout(poll, POLL_MS);
    }
    setTimeout(poll, POLL_MS);
  }

  function attachAladin() {
    var al = window.__aladin;
    // Some aladin builds only fire one of these on init; subscribing to both
    // is harmless (debounce coalesces). Defensively also re-check on each.
    try { al.on("zoomChanged", scheduleUpdate); } catch (_) {}
    try { al.on("positionChanged", scheduleUpdate); } catch (_) {}
    // First paint also after a short tick in case the events already fired
    // before we attached (common when the catalog arrives after aladin boot).
    setTimeout(update, 250);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
