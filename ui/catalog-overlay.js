/*
 * catalog-overlay.js — Worker F2 (Catalog Overlay)
 *
 * Boots a catalog overlay on top of the Aladin Lite v3 FITS image loaded by
 * ui/index.html. Reads two .ecsv files (browsers can't parse ECSV natively, so
 * a tiny whitespace-split parser is included), joins them on row_id (stamp
 * basename sans ".npy"), builds 4 catalog layers (grouped by sign × braai_pass
 * so color and size vary per group using only Aladin's documented catalog
 * constructor knobs), then wires Aladin's own objectHovered / objectHoveredStop
 * / objectClicked callbacks to a custom floating tooltip + an inviolable click
 * CustomEvent an independent worker's drawer panel will listen for.
 *
 * NO new dependencies: just this file + the edits to index.html that expose
 * `window.__aladin` and add this <script>.
 *
 * Event contract (FX consumers MUST NOT change):
 *   window.dispatchEvent(new CustomEvent('ztf:detection-click', {
 *     detail: {
 *       row_id, stamp_path, ra, dec, snr, sign,
 *       final_verdict, braai_pass, braai_p_real
 *     }
 *   }))
 * All detail fields are present (empty string for missing final_verdict,
 * false for missing braai_pass, null for missing braai_p_real).
 */
(function () {
  'use strict';

  // --- colors + sizes per (sign, braai_pass) group ---------------------------
  // Positive sign = appeared/brightened → green. Negative sign = faded /
  // dipole-lobe → red. braai_pass=true doubles the marker radius
  // (SNR-scale default 4-8px → 8-16px). Aladin's `sourceSize` is a diameter so
  // we double the requested radius value.
  const COLOR_POS = '#8ce99a'; // green
  const COLOR_NEG = '#ff6b6b'; // red
  // Aladin's `sourceSize` is a px DIAMETER. Spec: radius 4-8px norm (→ dia
  // 8-16) and 8-16px pass (→ dia 16-32); "double the marker radius" on pass.
  // We pick the simple doubled pair: norm dia 8 (radius 4), pass dia 16
  // (radius 8) — both at the floor of their spec range, so they read clearly
  // without crowding the diff image.
  const SIZE_NORM = 8;
  const SIZE_PASS = 16;

  // --- tiny ECSV parser ------------------------------------------------------
  // ECSV is plain text: a `#`-comment header block (starting with `# %ECSV
  // 1.0`), an optional `# ---` delimiter, more `#` metadata, then the FIRST
  // non-`#` line is the column-name row, followed by whitespace-separated data
  // rows. Empty-string cells in the 2020 verdicts ecsv are written as the
  // literal two-char token `""`; we strip surrounding quotes during value
  // coercion. This parser is intentionally tiny — it does NOT honor the
  // datatype declarations in the header (we coerce by inference per column)
  // and it does NOT handle multi-line CSV cells (none in these files).
  function parseECSV(text) {
    const rawLines = text.replace(/\r\n/g, '\n').split('\n');
    const lines = [];
    for (const ln of rawLines) {
      if (ln === '') continue;
      if (ln[0] === '#') continue; // header / comment — skip the whole block
      lines.push(ln);
    }
    if (lines.length === 0) return [];
    const colNames = lines[0].split(/\s+/).map(s => s.trim()).filter(s => s.length > 0);
    const n = colNames.length;
    if (n === 0) return [];
    const rows = [];
    for (let i = 1; i < lines.length; i++) {
      const parts = lines[i].split(/\s+/);
      // Robustness: if a row has fewer/more columns than expected (shouldn't
      // happen here — the ECSVs are clean — but we tolerate it), pad/trim.
      const row = {};
      for (let c = 0; c < n; c++) {
        let v = parts[c] === undefined ? '' : parts[c];
        // strip surrounding quotes from empty-string tokens ("") and any
        // quoted-string cells.
        if (v.length >= 2 && v[0] === '"' && v[v.length - 1] === '"') {
          v = v.slice(1, -1);
        }
        row[colNames[c]] = v;
      }
      rows.push(row);
    }
    return rows;
  }

  // Per-cell coercion: numbers stay numbers, ''→null for numeric-ish columns,
  // 'True'/'False' → bool (the catalog ecsv writes booleans as `True`/`False`,
  // the verdicts ecsv writes them as `True`/`False` too) — but we only need a
  // handful of concrete coerce-tos, applied explicitly below after parsing.
  function toBool(v) { return v === true || v === 'True' || v === 'true' || v === 1; }
  function toNum(v) { const n = Number(v); return Number.isFinite(n) ? n : NaN; }

  // stamp_path basename → row_id (".../src_p1_000.npy" → "src_p1_000")
  function stampPathToRowId(stampPath) {
    if (!stampPath) return '';
    const base = stampPath.split('/').pop(); // src_p1_000.npy
    return base.replace(/\.npy$/i, '');
  }

  // --- wait for window.__aladin to be defined by index.html ------------------
  function waitForAladin(timeoutMs) {
    return new Promise((resolve, reject) => {
      if (window.__aladin && typeof window.A !== 'undefined' && window.A.catalog) {
        return resolve(window.__aladin);
      }
      const deadline = Date.now() + (timeoutMs || 30000);
      const timer = setInterval(() => {
        if (window.__aladin && typeof window.A !== 'undefined' && window.A.catalog) {
          clearInterval(timer);
          resolve(window.__aladin);
        } else if (Date.now() > deadline) {
          clearInterval(timer);
          reject(new Error('catalog-overlay: window.__aladin never appeared (Aladin init failed?)'));
        }
      }, 80);
    });
  }

  // --- tooltip DOM -----------------------------------------------------------
  // One DIV appended to <body>, hidden by default. Position is updated by an
  // internal pointermove handler that tracks the latest cursor position; the
  // tooltip's CONTENT is set on objectHovered and cleared on objectHoveredStop.
  // Decoupling position from Aladin's hover callbacks: Aladin fires
  // objectHovered with a relMouseCoords-style {x,y} object (NOT the DOM
  // event), so we wouldn't have clientX/clientY from it — the dedicated
  // pointermove listener on the aladin container gives us pageX/pageY.
  function makeTooltip() {
    const tip = document.createElement('div');
    tip.id = 'ztf-catalog-tooltip';
    tip.style.cssText = [
      'position: fixed',
      'top: 0',
      'left: 0',
      'display: none',
      'pointer-events: none',
      'z-index: 1100',
      'background: rgba(11,14,22,0.92)',
      'color: #cfd7e6',
      'border: 1px solid rgba(255,255,255,0.18)',
      'border-radius: 6px',
      'padding: 7px 10px',
      'font: 12px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif',
      'white-space: nowrap',
      'box-shadow: 0 6px 18px rgba(0,0,0,0.45)',
      'max-width: 380px'
    ].join(';');
    document.body.appendChild(tip);
    return tip;
  }

  // --- main ------------------------------------------------------------------
  function main() {
    const tooltip = makeTooltip();
    let lastClientX = 0, lastClientY = 0;
    // Track the latest cursor position (page-relative) for tooltip anchoring.
    // Listen on window so we capture motion even as Aladin's internal canvas
    // listeners firestopPropagation (which they don't, but be safe).
    window.addEventListener('pointermove', function (e) {
      lastClientX = e.clientX;
      lastClientY = e.clientY;
      if (tooltip.dataset.active === '1') positionTooltip();
    }, { passive: true });

    function positionTooltip() {
      // offset below+right of the cursor so the cursor doesn't cover the text;
      // flip above/left if we'd overflow the viewport.
      let x = lastClientX + 14, y = lastClientY + 16;
      const r = tooltip.getBoundingClientRect();
      if (x + r.width > (window.innerWidth - 8)) x = lastClientX - r.width - 14;
      if (y + r.height > (window.innerHeight - 8)) y = lastClientY - r.height - 12;
      if (x < 8) x = 8;
      if (y < 8) y = 8;
      tooltip.style.left = x + 'px';
      tooltip.style.top = y + 'px';
    }

    function showTooltip(src) {
      if (!src || !src.data) { hideTooltip(); return; }
      const d = src.data;
      const pReal = d.braai_p_real == null ? '—' : Number(d.braai_p_real).toFixed(4);
      const sign = d.sign > 0 ? '+' : (d.sign < 0 ? '−' : '·');
      tipHTML([
        '<b style="color:#ffd166">' + esc(d.row_id) + '</b> · ' +
        '<b style="color:' + (d.sign > 0 ? COLOR_POS : COLOR_NEG) + '">' + sign + '</b> · ' +
        esc(d.final_verdict || '(unclassified)') + ' · ' +
        'P(real)=' + pReal + ' · SNR=' + esc(fmt(d.snr)),
        '<span style="color:#8b95a7;font-size:11px">RA ' + esc(fmt(d.ra, 5)) + '° · Dec ' + esc(fmt(d.dec, 5)) + '°' +
        (toBool(d.braai_pass) ? ' · braai PASS' : '') + '</span>'
      ].join('<br>'));
      tooltip.dataset.active = '1';
      positionTooltip();
      tooltip.style.display = 'block';
    }
    function hideTooltip() {
      tooltip.dataset.active = '0';
      tooltip.style.display = 'none';
    }
    function tipHTML(html) { tooltip.innerHTML = html; }
    function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&' : '&amp;', '<' : '&lt;', '>': '&gt;', '"' : '&quot;', "'" : '&#39;' }[c])); }
    function fmt(v, n) {
      if (v == null || v === '' || !Number.isFinite(Number(v))) return String(v == null ? '' : v);
      return Number(v).toFixed(n == null ? 2 : n);
    }

    // Push the long fetch + build off the page-load critical path; let Aladin render first.
    waitForAladin(30000).then(aladin => {
      const A = window.A;
      const seq = Promise.resolve()
        .then(() => fetch('data/catalog/ztf_20200518187454_stage3_catalog.ecsv').then(r => r.text()))
        .then(catText => {
          const rows = parseECSV(catText);
          // expect: label, x_centroid, y_centroid, segment_flux, elongation, snr, sign, ra, dec, stamp_path, on_edge
          return rows.map(r => ({
            row_id: stampPathToRowId(r.stamp_path),
            stamp_path: r.stamp_path,
            ra: toNum(r.ra),
            dec: toNum(r.dec),
            snr: toNum(r.snr),
            sign: toNum(r.sign),
            elongation: toNum(r.elongation),
            // extra catalog-only fields surfaced for the drawer panel
            x_centroid: toNum(r.x_centroid),
            y_centroid: toNum(r.y_centroid),
            segment_flux: toNum(r.segment_flux),
            max_value: r.max_value,            // absent in our 11-col ECSV, will be undefined — fine
            label: r.label,
            on_edge: toBool(r.on_edge)
          }));
        })
        .then(catalogRows => {
          // also fetch verdicts, then join
          return fetch('data/catalog/stage4_pipeline_verdicts_2020_native.ecsv').then(r => r.text()).then(vText => {
            const vrows = parseECSV(vText);
            // expect: row_id, ra, dec, elongation, braai_p_real, braai_pass, point_source_type,
            //         type_path, type_calibrated, streak_route, final_verdict, braai_stamp_source
            const byRowId = {};
            for (const v of vrows) byRowId[v.row_id] = v;
            // join
            for (const r of catalogRows) {
              const v = byRowId[r.row_id] || {};
              r.braai_p_real = v.braai_p_real == null || v.braai_p_real === '' ? null : toNum(v.braai_p_real);
              r.braai_pass = toBool(v.braai_pass);
              r.final_verdict = v.final_verdict || '';
              r.braai_stamp_source = v.braai_stamp_source || '';
              r.point_source_type = v.point_source_type || '';
              r.type_path = v.type_path || '';
              r.streak_route = v.streak_route || '';
            }
            return catalogRows;
          });
        });

      seq.then(catalogRows => {
        if (!catalogRows || catalogRows.length === 0) {
          console.warn('catalog-overlay: catalog empty'); return;
        }

        // --- 4 catalogs by (sign, braai_pass) -----------------------------------
        // Use only documented Aladin catalog constructor knobs ({name, color,
        // sourceSize, shape}). Per-source size/color is not a documented knob,
        // so we group into 4 catalogs. The hover/click callbacks fire for any
        // of them (Aladin's objectHovered/objectHoveredStop/objectClicked are
        // global on the aladin view).
        function makeCat(name, color, size) {
          return A.catalog({
            name: name,
            color: color,
            sourceSize: size, // px diameter
            shape: 'circle',
            // Aladin uses popup-on-click unless onClick is overridden. We do
            // NOT override — we drive click via aladin.on('objectClicked', ...)
            // so the event is identical regardless of which catalog the
            // source belongs to. readOnly prevents edge-cases where Aladin
            // alters the source on selection.
            readOnly: false
          });
        }
        const catPosNorm = makeCat('ZTF +sign',         COLOR_POS, SIZE_NORM);
        const catPosPass = makeCat('ZTF +sign braai',   COLOR_POS, SIZE_PASS);
        const catNegNorm = makeCat('ZTF −sign',         COLOR_NEG, SIZE_NORM);
        const catNegPass = makeCat('ZTF −sign braai',   COLOR_NEG, SIZE_PASS);

        const sources = [];
        for (const r of catalogRows) {
          if (!Number.isFinite(r.ra) || !Number.isFinite(r.dec)) continue;
          // The XA source stores the WHOLE data dict; Aladin's onClick/hover
          // callbacks hand us this source back, so we include every field the
          // drawer panel will need for the click event + tooltip.
          const data = {
            row_id: r.row_id,
            stamp_path: r.stamp_path,
            ra: r.ra,
            dec: r.dec,
            snr: r.snr,
            sign: r.sign,
            final_verdict: r.final_verdict,
            braai_pass: r.braai_pass,
            braai_p_real: r.braai_p_real,
            elongation: r.elongation,
            on_edge: r.on_edge
          };
          const src = A.source(r.ra, r.dec, data);
          src.catalogRef = null; // set below
          // pick catalog by group
          let cat;
          if (r.sign > 0)          cat = r.braai_pass ? catPosPass : catPosNorm;
          else                     cat = r.braai_pass ? catNegPass : catNegNorm;
          cat.addSources(src);
          src.catalogRef = cat;
          sources.push(src);
        }

        // add all 4 to the view (the order determines layer stacking; pass
        // catalogs last so they paint on top — but the difference is purely
        // cosmetic, both have hover/click).
        aladin.addCatalog(catPosNorm);
        aladin.addCatalog(catNegNorm);
        aladin.addCatalog(catPosPass);
        aladin.addCatalog(catNegPass);

        // --- hover tooltip --------------------------------------------------
        // aladin.on('objectHovered', cb) registers a callback fn in the view's
        // callbacksByEventName registry. The cb fires with (source, coords)
        // where source is the XA object (has .ra/.dec/.data) and coords is a
        // relMouseCoords-style {x, y} in view-pixel space — NOT a DOM event,
        // which is why we maintain our own lastClientX/Y for tooltip anchoring.
        function isOurSource(src) {
          // Only react to sources whose .data carries a row_id (a ZTF
          // detection marker), ignoring Simbad/other catalog sources the
          // user might add later.
          return src && src.data && typeof src.data.row_id === 'string';
        }

        aladin.on('objectHovered', function (src /*, coords */) {
          if (isOurSource(src)) showTooltip(src);
          else hideTooltip();
        });
        aladin.on('objectHoveredStop', function (/* src */) {
          hideTooltip();
        });
        // If the user clicks empty sky, Aladin still calls objectClicked with
        // src === null — we hide the tooltip in that case too.
        aladin.on('objectClicked', function (src /*, coords */) {
          if (!isOurSource(src)) { hideTooltip(); return; }
          showTooltip(src);
          const d = src.data;
          // INVARIANT event contract — Worker F3's drawer panel matches on
          // 'ztf:detection-click' with exactly these detail fields.
          window.dispatchEvent(new CustomEvent('ztf:detection-click', {
            detail: {
              row_id:        d.row_id,
              stamp_path:    d.stamp_path,
              ra:            d.ra,
              dec:           d.dec,
              snr:           d.snr,
              sign:          d.sign,
              final_verdict: d.final_verdict,
              braai_pass:    d.braai_pass,
              braai_p_real:  d.braai_p_real
            }
          }));
        });

        // Report count for debugging (visible in the console at page load).
        console.info(
          'catalog-overlay: ' + sources.length + ' sources added across 4 catalogs ' +
          '(+pass:' + countCat(catPosPass) + ' −pass:' + countCat(catNegPass) +
          ' +norm:' + countCat(catPosNorm) + ' −norm:' + countCat(catNegNorm) + ')'
        );
      }).catch(err => {
        console.error('catalog-overlay: build failed:', err);
      });
    }).catch(err => {
      console.error('catalog-overlay: aladin never became ready:', err);
    });
  }

  function countCat(cat) {
    try { return cat.sources ? cat.sources.length : 0; } catch (_) { return '?'; }
  }

  // Boot once the DOM is ready (so the tooltip DIV can append), regardless of
  // whether Aladin init has finished (we wait for window.__aladin separately).
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', main);
  } else {
    main();
  }
})();
