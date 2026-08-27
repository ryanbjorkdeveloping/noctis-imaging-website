/*
 * catalog-overlay.js — Worker F2 (Catalog Overlay)
 *
 * Boots a catalog overlay on top of the Aladin Lite v3 image layers loaded by
 * ui/index.html. Reads two .ecsv files (browsers can't parse ECSV natively, so
 * a tiny whitespace-split parser is included), joins them on row_id (stamp
 * basename sans ".npy"), builds ONE catalog layer whose markers are drawn by a
 * custom canvas routine (thin open reticles), then wires Aladin's own
 * objectHovered / objectHoveredStop / objectClicked callbacks to a custom
 * floating tooltip + an inviolable click CustomEvent an independent worker's
 * drawer panel will listen for.
 *
 * NO new dependencies: just this file, its self-injected overlay-emphasis.css,
 * and the edits to index.html that expose `window.__aladin` + add this <script>.
 *
 * ---------------------------------------------------------------------------
 * RETICLE RENDERING — verified against the vendored Aladin Lite v3.8.2 source
 * ---------------------------------------------------------------------------
 * An older note in CLAUDE.md said "A.catalog does NOT support per-source
 * color/size". That is OUT OF DATE for the vendored v3.8.2 build. Source-read
 * of ui/vendor/aladin/aladin.js confirms:
 *
 *   - the catalog constructor ends with `this.updateShape(I)`, and updateShape
 *     does: `typeof this.shape=="function" && (this.shapeFn=this.shape, ...)`
 *     then `this._shapeOperatesOnCtx = this.shapeFn.length > 1`.
 *   - `Catalog.prototype.drawSource` then short-circuits to
 *     `this.shapeFn(source, ctx, this.view.getViewParams())` for EVERY source.
 *
 * So a `shape` option that is a function of (source, ctx, viewParams) gives us
 * full per-source canvas drawing — thin unfilled reticles, per-source color,
 * per-source size, and hover-aware styling — from a SINGLE catalog. That is
 * what this file now does; the old 4-catalog (sign × braai_pass) split existed
 * only to work around the styling limit that no longer applies.
 *
 * Two more facts that this design leans on (both source-verified):
 *   - `Source.prototype.hover()/unhover()` set `source.isHovered` and call
 *     `catalog.reportChange()` → the view redraws, so reading `src.isHovered`
 *     inside the draw fn is enough to implement hover brightening.
 *   - hit-testing is `View.closestObjects()`, a ±5px box lookup around
 *     `Math.round(source.x/y)` in `objLookup`. It is INDEPENDENT of sourceSize
 *     and of the draw fn, so custom drawing cannot break hover/click. It DOES
 *     skip catalogs with `readOnly === true`, so readOnly must stay false.
 *   - the catalog 2d context is pre-scaled by devicePixelRatio, so source.x/y
 *     and lineWidth are in CSS pixels and hairlines stay crisp on retina.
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

  if (window.__ztfOverlayBooted) return;
  window.__ztfOverlayBooted = true;

  // --- semantic palette ------------------------------------------------------
  // The sky beneath these markers is a deep, colorful astronomical image, so
  // the overlay reads as an instrument annotation rather than as content: thin
  // unfilled strokes, restrained opacity, a clear gap at the marker centre so
  // the actual source pixels are never covered.
  //
  // The two semantic splits from the original 4-catalog design are preserved,
  // but expressed quietly and REDUNDANTLY (colour AND shape), so they survive
  // both colour-blindness and a busy background:
  //   sign      → hue.   positive (appeared/brightened) = warm amber,
  //                      negative (faded / dipole lobe) = cool cyan.
  //   braai_pass → shape. passed = corner brackets (a "locked on" reticle),
  //                       not passed = a broken open ring. Passed markers are
  //                       also slightly larger and slightly brighter.
  //
  // Amber and cyan were chosen over the previous green/red because both keep
  // high chroma against BOTH black sky and a bright white star field, and are
  // distinguishable under the common red-green colour deficiencies.
  //
  // Legibility over any background is carried by a dark under-stroke drawn
  // beneath every reticle (the standard observatory-overlay trick): a thin
  // black halo means the coloured stroke never dissolves into a saturated star.
  const PALETTE = {
    pos: { base: '#ffc76b', hot: '#fff3d6' }, // positive sign — warm amber
    neg: { base: '#6fd3ff', hot: '#e4f7ff' }  // negative sign — cool cyan
  };
  const HALO = 'rgba(0,0,0,0.55)';

  // Per-state reticle geometry. `r` is the reticle RADIUS in CSS px (the marker
  // centre stays empty out to this radius), `lw` the stroke width, `alpha` the
  // stroke opacity. "subtle" is the default reading; "bold" is the emphasis
  // toggle, for when the detector output should be unmistakable at a glance.
  const GEOM = {
    subtle: {
      norm: { r: 7,  lw: 1.0, alpha: 0.50 },
      pass: { r: 9,  lw: 1.3, alpha: 0.78 },
      glow: 0
    },
    bold: {
      norm: { r: 9,  lw: 1.7, alpha: 0.88 },
      pass: { r: 12, lw: 2.2, alpha: 1.00 },
      glow: 6
    }
  };
  // Hover is a delta on top of whichever state is active.
  const HOVER = { dr: 3, dlw: 0.9, alpha: 1.0, glow: 10 };

  const LS_KEY = 'ztf-overlay-emphasis';
  const CSS_HREF = 'overlay-emphasis.css';

  // Mutable overlay state, read by the draw fn on every frame.
  const STATE = { emphasis: false };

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

  // --- reticle drawing -------------------------------------------------------
  // Two paths, both leaving the centre completely clear.

  // braai_pass === true → four L-shaped corner brackets: the "instrument has
  // locked on to this" reading. Corners sit on a square of half-width r.
  function pathBrackets(ctx, r) {
    const t = r * 0.42; // tick length along each arm
    for (let sx = -1; sx <= 1; sx += 2) {
      for (let sy = -1; sy <= 1; sy += 2) {
        const x = sx * r, y = sy * r;
        ctx.moveTo(x - sx * t, y);
        ctx.lineTo(x, y);
        ctx.lineTo(x, y - sy * t);
      }
    }
  }

  // braai_pass === false → a broken open ring: four arcs with gaps on the
  // diagonals. Quieter than a solid circle and never reads as a filled blob.
  function pathBrokenRing(ctx, r) {
    const gap = 0.30; // radians trimmed from each end of each quadrant arc
    for (let k = 0; k < 4; k++) {
      const a0 = k * Math.PI / 2 + gap;
      const a1 = (k + 1) * Math.PI / 2 - gap;
      ctx.moveTo(r * Math.cos(a0), r * Math.sin(a0));
      ctx.arc(0, 0, r, a0, a1, false);
    }
  }

  // The custom Aladin catalog `shape` function. Arity is 3 (>1), which is what
  // makes Aladin set `_shapeOperatesOnCtx` and hand us the raw 2d context.
  // Signature is fixed by Aladin: (source, ctx, viewParams).
  function drawReticle(src, ctx /*, viewParams */) {
    const d = src && src.data;
    if (!d || typeof d.row_id !== 'string') return;

    const g = STATE.emphasis ? GEOM.bold : GEOM.subtle;
    const pass = !!d.braai_pass;
    const spec = pass ? g.pass : g.norm;
    const hovered = !!src.isHovered;
    const tone = (d.sign > 0) ? PALETTE.pos : PALETTE.neg;

    const r = spec.r + (hovered ? HOVER.dr : 0);
    const lw = spec.lw + (hovered ? HOVER.dlw : 0);
    const alpha = hovered ? HOVER.alpha : spec.alpha;
    const glow = hovered ? HOVER.glow : g.glow;
    const color = hovered ? tone.hot : tone.base;

    ctx.save();
    ctx.translate(src.x, src.y);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Trace the path once, stroke it twice: a dark halo underneath keeps the
    // reticle legible over a saturated star, then the semantic colour on top.
    ctx.beginPath();
    if (pass) pathBrackets(ctx, r); else pathBrokenRing(ctx, r);

    ctx.globalAlpha = alpha * 0.7;
    ctx.strokeStyle = HALO;
    ctx.lineWidth = lw + 1.6;
    ctx.stroke();

    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    if (glow > 0) { ctx.shadowColor = color; ctx.shadowBlur = glow; }
    ctx.stroke();

    ctx.restore();
  }

  // --- emphasis toggle (subtle ⇄ bold) --------------------------------------
  // Keyboard: "E" (grepped ui/*.js first — panel.js/sidebar.js own Escape,
  // sidebar.js owns "L"; nearby.js and sky-context.js bind only element-scoped
  // handlers. "E" is free.) Plus a small on-screen pill appended to <body>, so
  // this file needs no edit to index.html.
  function injectCSS() {
    const link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = CSS_HREF; // fallback: relative to the document base
    // Prefer resolving relative to THIS script's own src, so the stylesheet is
    // found regardless of where the page sets its base URL.
    const scripts = document.getElementsByTagName('script');
    for (let i = scripts.length - 1; i >= 0; i--) {
      const s = scripts[i];
      if (s.src && /catalog-overlay\.js(\?|$)/.test(s.src)) {
        link.href = s.src.replace(/catalog-overlay\.js(\?.*)?$/, CSS_HREF);
        break;
      }
    }
    document.head.appendChild(link);
  }

  // Set once the catalog exists; used to request a redraw after a toggle.
  let overlayCatalog = null;
  let emphasisBtn = null;

  function readStoredEmphasis() {
    try { return localStorage.getItem(LS_KEY) === '1'; } catch (_) { return false; }
  }

  function setEmphasis(on, persist) {
    STATE.emphasis = !!on;
    if (emphasisBtn) {
      emphasisBtn.classList.toggle('ztf-emph-on', STATE.emphasis);
      emphasisBtn.setAttribute('aria-pressed', STATE.emphasis ? 'true' : 'false');
      const label = emphasisBtn.querySelector('.ztf-emph-label');
      // textContent, never innerHTML — these are static strings, but keeping
      // the DOM-text path means no escaping question can ever arise here.
      if (label) label.textContent = STATE.emphasis ? 'markers: bold' : 'markers: subtle';
      emphasisBtn.title = STATE.emphasis
        ? 'Detection markers emphasised — press E for the subtle overlay'
        : 'Detection markers subtle — press E to emphasise them';
    }
    if (persist) { try { localStorage.setItem(LS_KEY, STATE.emphasis ? '1' : '0'); } catch (_) {} }
    // Ask Aladin to repaint the catalog layer with the new geometry.
    if (overlayCatalog && typeof overlayCatalog.reportChange === 'function') {
      try { overlayCatalog.reportChange(); } catch (_) {}
    }
  }

  function buildEmphasisControl() {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.id = 'ztf-emph-toggle';
    btn.className = 'ztf-emph-btn';
    btn.setAttribute('aria-pressed', 'false');

    const dot = document.createElement('span');
    dot.className = 'ztf-emph-dot';
    dot.setAttribute('aria-hidden', 'true');

    const label = document.createElement('span');
    label.className = 'ztf-emph-label';
    label.textContent = 'markers: subtle';

    const kbd = document.createElement('kbd');
    kbd.className = 'ztf-emph-kbd';
    kbd.textContent = 'E';

    btn.appendChild(dot);
    btn.appendChild(label);
    btn.appendChild(kbd);
    btn.addEventListener('click', function () { setEmphasis(!STATE.emphasis, true); });
    // Mount INSIDE the instrument toolbar when it exists (ui/index.html's
    // #viewer-controls) so this becomes one more control in the same row
    // instead of a separately-floating top-centre pill — at narrow widths a
    // fixed-position centre pill collides with the toolbar/HiPS picker, and
    // a flex child inside the (horizontally-scrollable) toolbar never can.
    // overlay-emphasis.css's #viewer-controls .ztf-emph-btn override switches
    // it from fixed/centred to a normal flex item only when nested this way;
    // falls back to document.body (the original standalone placement) if the
    // toolbar isn't present, e.g. this file is ever reused on another page.
    const mount = document.getElementById('viewer-controls') || document.body;
    mount.appendChild(btn);
    emphasisBtn = btn;

    document.addEventListener('keydown', function (e) {
      if (e.key !== 'e' && e.key !== 'E') return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const t = e.target;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' ||
                t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
      setEmphasis(!STATE.emphasis, true);
    });
  }

  // --- main ------------------------------------------------------------------
  function main() {
    injectCSS();
    buildEmphasisControl();
    // Restore the persisted choice (no persist-write, nothing to redraw yet).
    setEmphasis(readStoredEmphasis(), false);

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
        '<b style="color:' + (d.sign > 0 ? PALETTE.pos.base : PALETTE.neg.base) + '">' + sign + '</b> · ' +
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
        .then(() => fetch((window.__ztfDataBase || '') + 'data/catalog/ztf_20200518187454_stage3_catalog.ecsv').then(r => r.text()))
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
          return fetch((window.__ztfDataBase || '') + 'data/catalog/stage4_pipeline_verdicts_2020_native.ecsv').then(r => r.text()).then(vText => {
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

        // --- ONE catalog, custom per-source reticle drawing ------------------
        // `shape` is a 3-arg function, which is what makes Aladin v3 set
        // `_shapeOperatesOnCtx` and route every source through drawReticle
        // with the live 2d context (see the header note). `readOnly` MUST stay
        // false: View.updateObjectsLookup() skips read-only catalogs, which
        // would silently kill hover + click.
        //
        // We do NOT override `onClick`; click is driven by
        // aladin.on('objectClicked', ...) below so the emitted CustomEvent is
        // identical no matter how the source was reached.
        const cat = A.catalog({
          name: 'ZTF detections',
          shape: drawReticle,
          color: PALETTE.pos.base, // only a fallback tint; drawReticle owns colour
          sourceSize: 18,
          readOnly: false
        });

        // Graceful degradation: if this Aladin build does not accept a custom
        // draw fn, fall back to per-source colour/size on plain circles.
        // drawSource reads `source.color` / `source.size` before the catalog
        // defaults, so the semantic split survives even on the fallback path.
        const customDraw = !!cat._shapeOperatesOnCtx;
        if (!customDraw) {
          console.warn('catalog-overlay: custom marker drawing unavailable in this ' +
                       'Aladin build — falling back to per-source circles.');
          try { cat.updateShape({ shape: 'circle', sourceSize: 12 }); } catch (_) {}
        }

        const sources = [];
        for (const r of catalogRows) {
          if (!Number.isFinite(r.ra) || !Number.isFinite(r.dec)) continue;
          // The source stores the WHOLE data dict; Aladin's onClick/hover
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
          if (!customDraw) {
            src.color = (r.sign > 0 ? PALETTE.pos.base : PALETTE.neg.base);
            src.size = r.braai_pass ? 16 : 9;
          }
          cat.addSources(src);
          sources.push(src);
        }

        aladin.addCatalog(cat);
        // Hand the catalog to the emphasis toggle so E / the pill can repaint,
        // and apply the state restored from localStorage at boot.
        overlayCatalog = cat;
        setEmphasis(STATE.emphasis, false);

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

        // Report counts for debugging (visible in the console at page load).
        let nPass = 0, nPos = 0;
        for (const s of sources) {
          if (s.data.braai_pass) nPass++;
          if (s.data.sign > 0) nPos++;
        }
        console.info(
          'catalog-overlay: ' + sources.length + ' detections in 1 catalog ' +
          '(braai pass:' + nPass + '/' + sources.length + ', +sign:' + nPos +
          ', −sign:' + (sources.length - nPos) + '); reticles=' +
          (customDraw ? 'custom' : 'fallback-circles') +
          '; emphasis=' + (STATE.emphasis ? 'bold' : 'subtle')
        );
      }).catch(err => {
        console.error('catalog-overlay: build failed:', err);
      });
    }).catch(err => {
      console.error('catalog-overlay: aladin never became ready:', err);
    });
  }

  // Boot once the DOM is ready (so the tooltip DIV can append), regardless of
  // whether Aladin init has finished (we wait for window.__aladin separately).
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', main);
  } else {
    main();
  }
})();
