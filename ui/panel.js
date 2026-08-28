/* ztf-panel: detection drawer controller.
 *
 * Self-sufficient: injects its own <link rel="stylesheet" href="panel.css">
 * into <head> on DOMContentLoaded, builds the drawer DOM, and registers the
 * `ztf:detection-click` listener. It does NOT depend on index.html wiring
 * the CSS or knowing anything about the panel.
 *
 * Contract (with Worker F2, who emits): we receive a CustomEvent whose
 *   e.detail = { row_id, stamp_path, ra, dec, snr, sign,
 *                final_verdict, braai_pass, braai_p_real, ... }
 * We consume only that event. We do not know how F2 makes the markers.
 *
 * Data: panel.js keeps a parsed map of catalog + verdict rows keyed by
 *   row_id (= stamp_path basename). It first looks for
 *   window.__ztfCatalog (F2 MAY pre-populate it). If absent, it lazily
 *   fetches + parses the two .ecsv files itself and caches them under
 *   the same global so any later consumer benefits.
 */

(function () {
  "use strict";

  // --- Guard against double-registration -----------------------------------
  if (window.__ztfPanelBooted) return;
  window.__ztfPanelBooted = true;

  var CSS_HREF = "panel.css";              // relative to the document base
  var CATALOG_URL = (window.__ztfDataBase || "") + "data/catalog/ztf_20200518187454_stage3_catalog.ecsv";
  var VERDICTS_URL = (window.__ztfDataBase || "") + "data/catalog/stage4_pipeline_verdicts_2020_native.ecsv";
  var THUMB_DIR = (window.__ztfDataBase || "") + "data/thumbs/";
  var HONESTY_TEXT =
    "Detections and classifications from our ZTF pipeline. " +
    "<b>NOT a discovery feed.</b>";

  // --- Tiny DOM helpers ----------------------------------------------------
  function el(tag, cls, html) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }
  function txt(s) { return document.createTextNode(s == null ? "" : String(s)); }

  // --- ECSV parser ---------------------------------------------------------
  // ECSV is a whitespace-delimited table after a `# schema:` header line.
  // The column names live on the line immediately after the comment block.
  // We parse only the columns we use; extras are ignored. Robust to quoted
  // strings ("") and to units-in-header (we skip any non-data line).
  function parseEcsv(text) {
    var lines = text.split(/\r?\n/);
    var i = 0, headerLine = null;
    for (; i < lines.length; i++) {
      var ln = lines[i];
      if (ln.length === 0) continue;
      if (ln[0] === "#") continue;
      // first non-comment, non-empty line = header
      headerLine = ln;
      i++;
      break;
    }
    if (!headerLine) return { columns: [], rows: [] };
    var columns = headerLine.split(/\s+/).filter(function (s) { return s.length; });

    // A data row may contain quoted fields with embedded whitespace ("..."").
    // We split respecting quotes: walk char-by-char.
    function splitRow(line) {
      var out = [], cur = "", inQ = false;
      for (var k = 0; k < line.length; k++) {
        var ch = line[k];
        if (ch === '"') {
          // ECSV escapes a literal " by doubling: "" -> "
          if (inQ && line[k + 1] === '"') { cur += '"'; k++; continue; }
          inQ = !inQ;
          continue;
        }
        if (!inQ && /\s/.test(ch)) {
          if (cur.length) out.push(cur);
          cur = "";
          continue;
        }
        cur += ch;
      }
      if (cur.length) out.push(cur);
      return out;
    }

    var rows = [];
    for (; i < lines.length; i++) {
      var line = lines[i];
      if (line.length === 0) continue;
      if (line[0] === "#") continue;
      var vals = splitRow(line);
      if (vals.length === 0) continue;
      var row = {};
      for (var c = 0; c < columns.length && c < vals.length; c++) {
        row[columns[c]] = vals[c];
      }
      rows.push(row);
    }
    return { columns: columns, rows: rows };
  }

  function rowToMap(rows, key) {
    var m = {};
    for (var i = 0; i < rows.length; i++) {
      var v = rows[i][key];
      if (v != null && v !== "") m[v] = rows[i];
    }
    return m;
  }

  // --- Catalog cache -------------------------------------------------------
  // F2 may pre-populate window.__ztfCatalog = { catalog: {row_id: row}, verdicts: {...} }.
  // If not, we build it lazily on the first event (or at idle boot).
  var catalogPromise = null;
  function ensureCatalog() {
    if (window.__ztfCatalog && window.__ztfCatalog.catalog && window.__ztfCatalog.verdicts) {
      return Promise.resolve(window.__ztfCatalog);
    }
    if (catalogPromise) return catalogPromise;
    catalogPromise = Promise.all([
      fetch(CATALOG_URL).then(function (r) { return r.text(); }),
      fetch(VERDICTS_URL).then(function (r) { return r.text(); })
    ]).then(function (texts) {
      var cat = parseEcsv(texts[0]);
      var ver = parseEcsv(texts[1]);
      var catMap = {}, verMap = {};
      // catalog key: stamp_path basename (e.g. "src_p1_000" from ".../src_p1_000.npy")
      var catRows = cat.rows;
      for (var i = 0; i < catRows.length; i++) {
        var sp = catRows[i].stamp_path;
        if (!sp) continue;
        var rid = sp.split("/").pop().replace(/\.npy$/, "");
        catMap[rid] = catRows[i];
      }
      // verdicts key: row_id directly
      var verRows = ver.rows;
      for (var j = 0; j < verRows.length; j++) {
        var rid2 = verRows[j].row_id;
        if (rid2) verMap[rid2] = verRows[j];
      }
      var cached = { catalog: catMap, verdicts: verMap, catalogCount: catRows.length, verdictsCount: verRows.length };
      window.__ztfCatalog = cached;   // publish for F2 / future consumers
      return cached;
    });
    return catalogPromise;
  }

  // --- Formatting ----------------------------------------------------------
  function fmtNum(v, digits) {
    if (v == null || v === "") return "\u2014";   // em-dash
    var f = parseFloat(v);
    if (!isFinite(f)) return String(v);
    if (digits != null) return f.toFixed(digits);
    if (Math.abs(f) >= 1000) return f.toFixed(2);
    return String(f);
  }
  function fmtBool(v) {
    if (v === true || v === "true" || v === "True" || v === 1 || v === "1") return true;
    if (v === false || v === "false" || v === "False" || v === 0 || v === "0") return false;
    return null;
  }
  function verdictClass(v) {
    if (v === "bogus" || v === "BOGUS") return "ztf-panel-verdict-bogus";
    if (v === "uncertain") return "ztf-panel-verdict-uncertain";
    if (v === "VS" || v === "AGN" || v === "SN" || v === "asteroid" || v === "star" || v === "galaxy") return "ztf-panel-verdict-real";
    return "";
  }

  function addRow(dl, label, value, valueCls) {
    var dt = el("dt", null, null); dt.appendChild(txt(label));
    var dd = el("dd", valueCls || null, null);
    dd.appendChild(txt(value == null ? "" : String(value)));
    dl.appendChild(dt);
    dl.appendChild(dd);
  }

  // --- Drawer DOM ----------------------------------------------------------
  var overlay, drawer, thumbWrap, channels, dl, errBox, emptyState, banner;
  function buildDrawer() {
    overlay = el("div", "ztf-panel-overlay");
    // overlay never intercepts map clicks except to close on a direct hit;
    // we attach the click close on the overlay, and it sits BELOW the drawer.
    // LOAD-BEARING: this full-screen div is z-index 1500 over the whole map, so
    // it MUST start pointer-transparent. openPanel/closePanel toggle it, but the
    // panel starts CLOSED — without this line the overlay defaulted to
    // `pointer-events: auto` and swallowed every wheel-zoom and drag-pan on the
    // Aladin canvas until the user happened to open and close the drawer once.
    overlay.style.pointerEvents = "none";
    drawer = el("div", "ztf-panel-drawer");

    // banner row
    var bannerRow = el("div", "ztf-panel-banner-row");
    banner = el("div", "ztf-panel-banner", HONESTY_TEXT);
    var close = el("button", "ztf-panel-close", "\u00d7");   // x
    close.setAttribute("aria-label", "Close detection panel");
    close.setAttribute("type", "button");
    close.addEventListener("click", closePanel);
    bannerRow.appendChild(banner);
    bannerRow.appendChild(close);
    drawer.appendChild(bannerRow);

    // body
    var body = el("div", "ztf-panel-body");

    errBox = el("div", "ztf-panel-error ztf-panel-hidden", "");
    body.appendChild(errBox);

    thumbWrap = el("div", "ztf-panel-thumb-wrap");
    body.appendChild(thumbWrap);

    channels = el("div", "ztf-panel-channels", "");
    channels.innerHTML =
      '<span class="ztf-panel-c-sci"><b>SCI</b> (blue)</span>' +
      '<span class="ztf-panel-c-ref"><b>REF</b> (green)</span>' +
      '<span class="ztf-panel-c-diff"><b>DIFF</b> (red)</span>';
    body.appendChild(channels);

    body.appendChild(el("div", "ztf-panel-section", "Catalog attributes"));
    dl = el("dl", "ztf-panel-dl");
    body.appendChild(dl);

    body.appendChild(el("div", "ztf-panel-section", "Stage-4 verdict"));
    dl2 = el("dl", "ztf-panel-dl");
    body.appendChild(dl2);

    emptyState = el("div", "ztf-panel-empty");
    emptyState.innerHTML =
      '<div class="ztf-panel-empty-icon">\u25c9</div>' +
      '<div class="ztf-panel-empty-text">Click a detection marker on the ' +
      'map to open its details.</div>';
    body.appendChild(emptyState);

    drawer.appendChild(body);
    overlay.appendChild(drawer);
    document.body.appendChild(overlay);

    // click-outside-drawer closes (z-index stacking means clicks on the
    // transparent overlay area but NOT on the drawer reach here)
    overlay.addEventListener("click", function (e) {
      if (e.target === overlay || e.target === drawer) closePanel();
    });
    // clicks that START on the drawer shouldn't bubble to overlay close
    drawer.addEventListener("click", function (e) { e.stopPropagation(); }, true);

    // ESC closes
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" || e.keyCode === 27) {
        if (isOpen()) closePanel();
      }
    });

    showEmpty();
  }

  var dl2 = null; // verdictdl, assigned in buildDrawer

  function isOpen() { return overlay.classList.contains("ztf-panel-is-open"); }
  window.__ztfDetailPanel = { close: function () { closePanel(); }, isOpen: isOpen };
  function showEmpty() {
    errBox.classList.add("ztf-panel-hidden");
    thumbWrap.classList.add("ztf-panel-hidden");
    channels.classList.add("ztf-panel-hidden");
    dl.classList.add("ztf-panel-hidden");
    dl2.classList.add("ztf-panel-hidden");
    // remove section headings
    var secs = drawer.querySelectorAll(".ztf-panel-section");
    for (var i = 0; i < secs.length; i++) secs[i].classList.add("ztf-panel-hidden");
    emptyState.classList.remove("ztf-panel-hidden");
  }
  function showPopulated() {
    emptyState.classList.add("ztf-panel-hidden");
    errBox.classList.add("ztf-panel-hidden");
    thumbWrap.classList.remove("ztf-panel-hidden");
    channels.classList.remove("ztf-panel-hidden");
    dl.classList.remove("ztf-panel-hidden");
    dl2.classList.remove("ztf-panel-hidden");
    var secs = drawer.querySelectorAll(".ztf-panel-section");
    for (var i = 0; i < secs.length; i++) secs[i].classList.remove("ztf-panel-hidden");
  }

  function openPanel() {
    overlay.classList.add("ztf-panel-is-open");
    drawer.classList.add("ztf-panel-is-open");
    // enable overlay pointer-events ONLY when open (collapsed = no map swallow)
    overlay.style.pointerEvents = "auto";
    // Tell the page's mobile-chrome block to fold its bottom sheets away, so a
    // phone never has two surfaces covering the sky at once.
    try { window.dispatchEvent(new CustomEvent("ztf:ui-open", { detail: { id: "detail" } })); } catch (e) {}
  }
  function closePanel() {
    overlay.classList.remove("ztf-panel-is-open");
    drawer.classList.remove("ztf-panel-is-open");
    overlay.style.pointerEvents = "none";
  }

  function renderLoading() {
    thumbWrap.classList.remove("ztf-panel-hidden");
    thumbWrap.innerHTML = '<div style="padding:24px;color:#6b7585;">Loading\u2026</div>';
  }

  function renderError(msg) {
    emptyState.classList.add("ztf-panel-hidden");
    thumbWrap.classList.add("ztf-panel-hidden");
    channels.classList.add("ztf-panel-hidden");
    dl.classList.add("ztf-panel-hidden");
    dl2.classList.add("ztf-panel-hidden");
    errBox.classList.remove("ztf-panel-hidden");
    errBox.textContent = msg;
  }

  function renderDetection(detail, catalogRow, verdictRow) {
    var rid = detail.row_id;
    // Header row uses banner text as-is; nothing per-detection to inject there.

    // --- Thumbnail ---
    thumbWrap.innerHTML = "";
    var img = new Image();
    img.alt = "sci/ref/diff triplet for " + rid;
    img.onerror = function () {
      thumbWrap.innerHTML =
        '<div class="ztf-panel-thumb-missing">No thumbnail for ' +
        (rid || "this detection") + "</div>";
    };
    img.onload = function () {
      // remove any missing-stub leftover
      var stub = thumbWrap.querySelector(".ztf-panel-thumb-missing");
      if (stub) stub.parentNode.removeChild(stub);
    };
    img.src = THUMB_DIR + encodeURIComponent(rid) + ".png";
    thumbWrap.appendChild(img);

    // --- Catalog attributes dl ---
    dl.innerHTML = "";
    addRow(dl, "row_id", rid);
    addRow(dl, "ra", fmtNum(detail.ra != null ? detail.ra : catalogRow.ra, 5));
    addRow(dl, "dec", fmtNum(detail.dec != null ? detail.dec : catalogRow.dec, 5));
    addRow(dl, "snr", fmtNum(detail.snr != null ? detail.snr : catalogRow.snr, 2));
    addRow(dl, "segment_flux", fmtNum(catalogRow.segment_flux, 2));
    addRow(dl, "elongation", fmtNum(detail.elongation != null ? detail.elongation : catalogRow.elongation, 2));
    addRow(dl, "ellipticity", fmtNum(catalogRow.ellipticity, 3));
    addRow(dl, "sign", detail.sign != null ? detail.sign : catalogRow.sign);

    // --- Verdict dl ---
    dl2.innerHTML = "";
    var fv = detail.final_verdict != null ? detail.final_verdict
              : (verdictRow ? verdictRow.final_verdict : null);
    addRow(dl2, "final_verdict", fv || "\u2014", fv ? verdictClass(fv) : "ztf-panel-na");

    var pReal = detail.braai_p_real != null ? detail.braai_p_real
                : (verdictRow ? verdictRow.braai_p_real : null);
    addRow(dl2, "braai P(real)", fmtNum(pReal, 4));

    var pass = fmtBool(detail.braai_pass != null ? detail.braai_pass : (verdictRow ? verdictRow.braai_pass : null));
    var passCls = pass === true ? "ztf-panel-bool-true"
                : pass === false ? "ztf-panel-bool-false" : "ztf-panel-na";
    var passText = pass === true ? "true" : pass === false ? "false" : "\u2014";
    addRow(dl2, "braai_pass", passText, passCls);

    if (verdictRow) {
      addRow(dl2, "point_source_type", verdictRow.point_source_type || "\u2014",
             verdictRow.point_source_type ? "" : "ztf-panel-na");
      addRow(dl2, "type_path", verdictRow.type_path || "\u2014",
             verdictRow.type_path ? "" : "ztf-panel-na");
      addRow(dl2, "braai_stamp_source", verdictRow.braai_stamp_source || "\u2014",
             verdictRow.braai_stamp_source ? "" : "ztf-panel-na");
    } else {
      ["point_source_type", "type_path", "braai_stamp_source"].forEach(function (k) {
        addRow(dl2, k, "\u2014", "ztf-panel-na");
      });
    }

    showPopulated();
  }

  // --- Event handler -------------------------------------------------------
  function onClick(e) {
    var d = e && e.detail;
    if (!d) return;
    var rid = d.row_id;
    if (!rid) {
      renderError("Detection-click event missing row_id.");
      openPanel();
      return;
    }
    openPanel();
    renderLoading();
    ensureCatalog().then(function (cache) {
      var catRow = cache.catalog[rid] || null;
      var verRow = cache.verdicts[rid] || null;
      renderDetection(d, catRow || {}, verRow || null);
    }).catch(function (err) {
      renderError("Could not load catalog: " + (err && err.message ? err.message : err));
    });
  }

  // --- Boot ----------------------------------------------------------------
  function boot() {
    // Inject CSS link (so we don't depend on index.html wiring it).
    var link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = CSS_HREF;
    // resolve relative to THIS script's URL so it works regardless of base
    var scripts = document.getElementsByTagName("script");
    for (var i = scripts.length - 1; i >= 0; i--) {
      var s = scripts[i];
      if (s.src && /panel\.js(\?|$)/.test(s.src)) {
        link.href = s.src.replace(/panel\.js(\?.*)?$/, "panel.css");
        break;
      }
    }
    document.head.appendChild(link);

    buildDrawer();
    window.addEventListener("ztf:detection-click", onClick);

    // Warm the catalog at idle so the first click is instant; non-fatal.
    if ("requestIdleCallback" in window) {
      window.requestIdleCallback(function () { ensureCatalog().catch(function () {}); });
    } else {
      setTimeout(function () { ensureCatalog().catch(function () {}); }, 800);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
