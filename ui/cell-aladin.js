/* ═══════════════════════════════════════════════════════════════════════════
 * ui/cell-aladin.js — the real Aladin Lite v3 viewer, parametrized per cell
 * ---------------------------------------------------------------------------
 * Adapts ui/index.html's proven Aladin bootstrap (HiPS-base architecture, the
 * GL texture-filter smoothing shim already installed in cell-aladin.html's
 * <head>, the ztf-change diverging colormap, the Display panel/toolbar
 * chrome from theme.css) to run against ANY cell's own
 * data/survey/cells/<key>/fits/manifest.json instead of one hardcoded field.
 *
 * Deliberately NOT carried over from index.html (no per-cell equivalent):
 *   - the 2-band deepR/deepG synthetic-colour stacks (ui/build_color_layers.py
 *     only ever ran for field 468)
 *   - the 2019 BE5 recovery-track overlay (ui/tracks.js; a field-468-specific
 *     validation dataset)
 *   - the single hardcoded "science 2018-03-22" epoch framing
 *
 * Two overlay layers instead of index.html's five:
 *   ref  — this cell's own deep reference co-add (ref_tan.fits), grayscale,
 *          asinh, cuts from the manifest's own ref_sky_mu/ref_sky_sigma.
 *   diff — the SELECTED epoch's own official difference image, the
 *          ztf-change diverging colormap, cuts from the manifest's own
 *          diff_sigma. EVERY epoch's diff FITS is preloaded as its own Aladin
 *          overlay (a cell has at most 16 epochs, ~70 MB total at the
 *          largest) so stepping between epochs is instant (opacity toggle,
 *          no re-fetch) and shares ONE tuning state across every epoch.
 *
 * Detection markers: adapts catalog-overlay.js's function-valued `shape`
 * reticle technique, but reads data/survey/exposures/<exposure_id>.json
 * directly (already used by cell.js) instead of parsing ECSV — one exposure
 * per epoch, rebuilt on every epoch change. Preserves the pathB_matched
 * tri-state honesty discipline (NULL "not run" vs false "asked, no match"
 * vs true "matched") from cell.js's verdictText/braaiText.
 * ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  'use strict';
  if (window.__ztfCellAladinBooted) return;
  window.__ztfCellAladinBooted = true;

  var BASE = (window.__ztfDataBase || '') + 'data/survey/';
  var manifestUrl = function (key) { return BASE + 'cells/' + key + '/fits/manifest.json'; };
  var fitsUrl = function (key, name) { return BASE + 'cells/' + key + '/fits/' + name; };
  var exposureUrl = function (id) { return BASE + 'exposures/' + id + '.json'; };
  var cellsIndexUrl = BASE + 'cells/index.json';

  function $(id) { return document.getElementById(id); }
  function fetchJSON(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    });
  }
  function esc(s) {
    return String(s === null || s === undefined ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  function num(v, nd) {
    if (v === null || v === undefined || v === '') return '—';
    var f = Number(v);
    return isFinite(f) ? f.toFixed(nd == null ? 2 : nd) : String(v);
  }
  function intf(v) {
    if (v === null || v === undefined || v === '') return '—';
    var f = Number(v);
    return isFinite(f) ? f.toLocaleString('en-US') : String(v);
  }
  var FILTER_NAME = { 1: 'g-band', 2: 'r-band', 3: 'i-band' };
  function filterLabel(fid) { return FILTER_NAME[Number(fid)] || ('filter ' + fid); }
  function jdToDate(jd) { return new Date((jd - 2440587.5) * 86400000); }
  function fmtTimeOfDay(jd) {
    var d = jdToDate(jd);
    return String(d.getUTCHours()).padStart(2, '0') + ':' + String(d.getUTCMinutes()).padStart(2, '0') + ' UTC';
  }

  /* ═══════════════════════════════════════════════════ URL + not-found ══ */
  function keyFromURL() {
    var q = new URLSearchParams(location.search);
    return q.get('key');
  }
  function showEmpty(title, body) {
    var host = $('cellEmpty');
    if (!host) return;
    $('emptyTitle').textContent = title;
    $('emptyBody').innerHTML = body;
    host.classList.add('show');
    var st = $('status'); if (st) st.style.display = 'none';
    ['viewer-controls', 'display-panel', 'hbar'].forEach(function (id) {
      var el = $(id); if (el) el.style.display = 'none';
    });
  }

  var CELL_KEY = keyFromURL();
  if (!CELL_KEY) {
    showEmpty('No cell specified',
      'This page opens with <code>?key=&lt;cell_key&gt;</code>, set automatically when you click ' +
      '"open the difference viewer for this cell" on a cell’s overview page.');
    return;
  }

  var backTab = $('backToCell');
  if (backTab) backTab.href = 'cell.html?key=' + encodeURIComponent(CELL_KEY);

  /* ═══════════════════════════════════════════════ HiPS-picker contract ══
     hips-picker.js polls for these + window.__aladin; script tag order in
     the HTML doesn't matter as long as they're set before it stops polling. */
  var HIPS_DEFS = {
    'P/Mellenger/color': { name: 'Mellenger (color all-sky)', bestFor: 'cinematic' },
    'P/DSS2/color':      { name: 'DSS2 (color POSS plates)',  bestFor: 'canonical' },
    'P/2MASS/color':     { name: '2MASS (near-IR all-sky)',   bestFor: 'dust-piercing' },
  };
  var HIPS_DEFAULT_ID = 'P/Mellenger/color';
  window.__HIPS_DEFS = HIPS_DEFS;
  window.__HIPS_DEFAULT_ID = HIPS_DEFAULT_ID;

  var CUSTOM_CMAPS = {
    // Same diverging ramp as index.html: a wide true-black dead zone through
    // the middle so per-pixel noise (the majority of a diff frame) renders
    // as nothing, and only genuine changes glow — amber = brightened,
    // blue = faded.
    'ztf-change': ['#5a96ff', '#000000', '#000000', '#000000', '#ff783c'],
  };
  var STRETCH_CYCLE = ['asinh', 'linear', 'sqrt', 'log'];
  var REF_CMAP_CYCLE = ['grayscale', 'magma'];
  var DIFF_CMAP_CYCLE = ['ztf-change', 'magma', 'rdbu', 'grayscale'];
  // Default stretch per layer.
  // ref is a real deep co-add (asinh is what index.html's own deep stacks
  // needed to show faint structure without blowing the star cores out).
  // diff: LOAD-BEARING FINDING (screenshot-verified over live CDP, not
  // assumed). The first render of this viewer against ui/build_cell_fits.py's
  // RAW reprojected diff FITS came back as near-total salt-and-pepper static
  // covering most of the frame — REGARDLESS of stretch (asinh/linear/sqrt all
  // tried) or cut width (±30 up to ±5000 all identical) or colormap
  // (ztf-change and plain grayscale both did it). Direct A/B tests proved
  // setCuts()/the colormap's own black dead-zone were NOT what suppressed
  // index.html's noise for its change_overlay.fits — that file is ALREADY
  // NaN-floored + clipped at build time (see build_change_overlay.py); the
  // dead-zone trick only ever had to hide the sliver between the NaN floor
  // and a near-threshold real signal, not raw noise. ui/build_cell_fits.py
  // now applies the SAME kind of build-time floor/clip (NOISE_FLOOR_SIGMA /
  // CEILING_SIGMA there) to every per-cell diff FITS, so this file is clean
  // by the time it reaches the browser — linear stretch + a cut matching the
  // build-time ceiling is what was actually screenshot-verified clean.
  var REF_STRETCH_IDX = STRETCH_CYCLE.indexOf('asinh');
  var DIFF_STRETCH_IDX = STRETCH_CYCLE.indexOf('linear');

  // Calibration constants — same formulas index.html proved, applied to
  // THIS cell's own manifest stats instead of a hardcoded field-468 header.
  var REF_BLACK_SIGMA = 3.0, REF_WHITE_SIGMA = 300;   // sky -> black, bright stars -> white
  // The diff FITS is already floored+clipped at build time to
  // +-CEILING_SIGMA*diff_sigma (see ui/build_cell_fits.py) — 20 here MUST
  // match that script's CEILING_SIGMA constant, so the client cut bounds
  // exactly the file's own real range instead of wasting margin or clipping
  // real data. Screenshot-verified clean at this value (sparse amber/cyan
  // dots on a black/starry sky, not static).
  var DIFF_N_SIGMA = 20;                               // symmetric diff cut = +-N*diff_sigma

  var status = $('status');
  var statusIdleTimer = null;
  function setStatus(html, cls) {
    if (!status) return;
    status.innerHTML = html;
    status.className = cls || '';
    if (statusIdleTimer) window.clearTimeout(statusIdleTimer);
    statusIdleTimer = window.setTimeout(function () { status.classList.add('idle'); }, 6000);
  }

  var aladin = null, A = null;
  var MAN = null;               // the loaded manifest
  var epochs = [];              // sorted ascending by obsjd, each gets .layerName/.url
  var curEpoch = 0;              // index into epochs[]
  var origRA = null, origDec = null, origFoV = null;
  var blinkTimer = null;
  var renderSmooth = true;

  /* ═══════════════════════════════════════ layer state (ref + diff) ═════ */
  var refDef = {
    layerName: 'overlay-ref', name: 'Deep reference (this cell’s co-add)',
    stretchIdx: REF_STRETCH_IDX, cmapIdx: 0, minCut: 0, maxCut: 1, opacity: 100, visible: true,
  };
  var diffDef = {
    layerName: null, name: 'Difference image — selected epoch',
    stretchIdx: DIFF_STRETCH_IDX, cmapIdx: 0, curCut: 20, opacity: 65, visible: true,
  };
  var editTarget = 'ref';

  function getLayer(layerName) {
    if (!aladin || !layerName) return null;
    try { return aladin.getOverlayImageLayer(layerName); } catch (_) { return null; }
  }
  function refLayer() { return getLayer(refDef.layerName); }
  function curDiffLayer() { return epochs[curEpoch] ? getLayer(epochs[curEpoch].layerName) : null; }

  function applyRefVisibility() {
    var il = refLayer();
    if (il) { try { il.setOpacity(refDef.visible ? refDef.opacity / 100 : 0); } catch (_) {} }
  }
  // Only the CURRENT epoch's overlay is ever visible; every other epoch's
  // preloaded layer sits at opacity 0 so switching is instant.
  function applyDiffVisibility() {
    epochs.forEach(function (e, i) {
      var il = getLayer(e.layerName);
      if (!il) return;
      var on = diffDef.visible && i === curEpoch;
      try { il.setOpacity(on ? diffDef.opacity / 100 : 0); } catch (_) {}
    });
  }
  function tuneRef() {
    var il = refLayer();
    if (!il) return;
    try { il.setColormap(REF_CMAP_CYCLE[refDef.cmapIdx], { stretch: STRETCH_CYCLE[refDef.stretchIdx] }); } catch (_) {}
    try { il.setCuts(refDef.minCut, refDef.maxCut); } catch (_) {}
  }
  // Applies to EVERY epoch's layer identically — this is what makes stepping
  // between epochs never re-guess a stretch: they all share one tuning state.
  function tuneDiff() {
    var cmap = DIFF_CMAP_CYCLE[diffDef.cmapIdx];
    var stretch = STRETCH_CYCLE[diffDef.stretchIdx];
    epochs.forEach(function (e) {
      var il = getLayer(e.layerName);
      if (!il) return;
      try { il.setColormap(cmap, { stretch: stretch }); } catch (_) {}
      try { il.setCuts(-diffDef.curCut, diffDef.curCut); } catch (_) {}
    });
  }

  function highlightEditTargetRow() {
    document.querySelectorAll('#layers-rows .layer-card').forEach(function (el) {
      el.classList.toggle('edit-target', el.getAttribute('data-key') === editTarget);
    });
  }

  function liveTune(quiet) {
    var isRef = editTarget === 'ref';
    var ld = isRef ? refDef : diffDef;
    if (isRef) tuneRef(); else tuneDiff();
    window.setTimeout(applyRenderingMode, 0);
    var cmaps = isRef ? REF_CMAP_CYCLE : DIFF_CMAP_CYCLE;
    $('stretch-pill').textContent = STRETCH_CYCLE[ld.stretchIdx];
    $('colormap-pill').textContent = cmaps[ld.cmapIdx];
    if (isRef) {
      var span = ld.maxCut - ld.minCut;
      var base = (ld.baseMaxCut - ld.baseMinCut) || span || 1;
      $('cut-value').textContent = Math.round(ld.minCut) + '..' + Math.round(ld.maxCut);
      $('contrast-slider').value = String(Math.min(200, Math.max(3, Math.round(100 * span / base))));
      $('min-cut-input').value = String(Math.round(ld.minCut));
      $('max-cut-input').value = String(Math.round(ld.maxCut));
    } else {
      $('cut-value').textContent = String(ld.curCut);
      $('contrast-slider').value = String(ld.curCut);
      $('min-cut-input').value = String(-ld.curCut);
      $('max-cut-input').value = String(ld.curCut);
    }
    highlightEditTargetRow();
    if (!quiet) {
      setStatus('<span class="ok">Tuned ' + esc(ld.name) + '.</span>', 'ok');
    }
  }

  function buildLayerRows() {
    var host = $('layers-rows');
    host.innerHTML = '';
    [['diff', diffDef], ['ref', refDef]].forEach(function (pair) {
      var key = pair[0], ld = pair[1];
      var card = document.createElement('div');
      card.className = 'layer-card';
      card.setAttribute('data-key', key);

      var name = document.createElement('div');
      name.className = 'lc-name';
      name.textContent = ld.name;
      card.appendChild(name);

      var vis = document.createElement('input');
      vis.type = 'checkbox'; vis.checked = ld.visible; vis.title = 'Show / hide layer';
      vis.addEventListener('change', function () {
        ld.visible = vis.checked;
        if (key === 'ref') applyRefVisibility(); else applyDiffVisibility();
        if (!ld.visible && editTarget === key) { editTarget = key === 'ref' ? 'diff' : 'ref'; liveTune(); }
        if (blinkTimer) stopBlink();
      });
      card.appendChild(vis);

      var opSlider = document.createElement('input');
      opSlider.type = 'range'; opSlider.min = 0; opSlider.max = 100; opSlider.step = 1;
      opSlider.value = ld.opacity;
      var opLabel = document.createElement('span');
      opLabel.className = 'lc-op-label';
      opLabel.textContent = ld.opacity + '%';
      opSlider.addEventListener('input', function () {
        ld.opacity = parseInt(opSlider.value, 10) || 0;
        opLabel.textContent = ld.opacity + '%';
        if (key === 'ref') applyRefVisibility(); else applyDiffVisibility();
      });
      card.appendChild(opSlider);
      card.appendChild(opLabel);

      var editRow = document.createElement('div');
      editRow.className = 'lc-edit-label';
      var radio = document.createElement('input');
      radio.type = 'radio'; radio.name = 'edit-target'; radio.value = key;
      radio.checked = (editTarget === key);
      radio.addEventListener('change', function () { if (radio.checked) { editTarget = key; liveTune(); } });
      var radioLabel = document.createElement('span');
      radioLabel.textContent = 'tune target';
      editRow.appendChild(radio); editRow.appendChild(radioLabel);
      card.appendChild(editRow);

      host.appendChild(card);
    });
    highlightEditTargetRow();
  }

  /* ═══════════════════════════════════════════════════════ rendering ═══ */
  function applyRenderingMode() {
    var mode = renderSmooth ? 'auto' : 'pixelated';
    document.body.classList.toggle('ztf-pixel-exact', !renderSmooth);
    document.querySelectorAll('#aladin-lite-container canvas').forEach(function (c) { c.style.imageRendering = mode; });
    var tf = window.__ztfTextureFilter;
    if (tf && tf.ok) {
      tf.smooth = renderSmooth;
      try { tf.apply(); } catch (_) {}
      try { if (aladin && aladin.view && aladin.view.requestRedraw) aladin.view.requestRedraw(); } catch (_) {}
    }
  }

  /* ═══════════════════════════════════ FAULT-1 sky-base black-floor fix ═
     Copied from index.html: an additive/alpha HiPS base can never get below
     what's underneath it, so the base starts muted (opacity 0 over a pure
     black background) and is re-asserted on a standing interval + on every
     zoom/pan, because getBaseImageLayer() resolves asynchronously and can
     start returning a live handle well after boot. */
  var skyContextOn = false;
  function baseLayer() {
    if (!aladin) return null;
    try {
      var b = aladin.getBaseImageLayer && aladin.getBaseImageLayer();
      if (b && typeof b.setOpacity === 'function') return b;
    } catch (_) {}
    try {
      var v = aladin.view;
      var id = v && v.overlayLayers && v.overlayLayers[0];
      var b2 = id && v.getImageLayer && v.getImageLayer(id);
      if (b2 && typeof b2.setOpacity === 'function') return b2;
    } catch (_) {}
    return null;
  }
  function applySkyBase() {
    var base = baseLayer();
    if (!base) return false;
    try { base.setOpacity(skyContextOn ? 1 : 0); return true; } catch (_) { return false; }
  }
  function assertSkyBase() {
    [0, 200, 600, 1200, 2500].forEach(function (ms) { window.setTimeout(applySkyBase, ms); });
    window.setInterval(function () { if (!skyContextOn) applySkyBase(); }, 1000);
  }

  /* ═══════════════════════════════════════════════════ epoch stepper ═══ */
  function fmtEpochLabel() {
    if (!epochs.length) return 'no epochs';
    var e = epochs[curEpoch];
    return (curEpoch + 1) + '/' + epochs.length + ' · ' + esc(e.ut_date || '') +
      (e.obsjd ? ' ' + fmtTimeOfDay(e.obsjd) : '');
  }
  function updateEpochUI() {
    var lab = $('epoch-label');
    if (lab) lab.textContent = fmtEpochLabel();
    var prev = $('epoch-prev'), next = $('epoch-next'), blink = $('epoch-blink');
    var multi = epochs.length > 1;
    [prev, next, blink].forEach(function (b) { if (b) b.style.display = multi ? '' : 'none'; });
  }
  function setEpoch(i) {
    if (!epochs.length) return;
    var n = epochs.length;
    curEpoch = ((i % n) + n) % n;
    applyDiffVisibility();
    updateEpochUI();
    var d = diffDef.name;
    if (editTarget === 'diff') {
      var e = epochs[curEpoch];
      $('cut-value').textContent = String(diffDef.curCut);
    }
    loadEpochMarkers(curEpoch);
    var e2 = epochs[curEpoch];
    setStatus('<span class="ok">Epoch ' + (curEpoch + 1) + '/' + epochs.length + '.</span> ' +
      esc(e2.ut_date || '') + (e2.obsjd ? ' ' + fmtTimeOfDay(e2.obsjd) : '') + ' · ' +
      intf(e2.n_detections) + ' detections' + (e2.n_short ? ' · ' + intf(e2.n_short) + ' fast-mover candidate' + (e2.n_short === 1 ? '' : 's') : '') + '.', 'ok');
  }
  function stopBlink() {
    if (blinkTimer) { clearInterval(blinkTimer); blinkTimer = null; }
    var b = $('epoch-blink'); if (b) b.classList.remove('on');
  }

  /* ═══════════════════════════════════════════════════ catalog markers ═
     One Aladin catalog, built once, cleared + rebuilt on every epoch change
     via cat.removeAll() + cat.addSources(...) (confirmed present on the
     Catalog prototype in the vendored aladin.js) rather than adding a new
     catalog per epoch. */
  var PALETTE = { pos: { base: '#ffc76b', hot: '#fff3d6' }, neg: { base: '#6fd3ff', hot: '#e4f7ff' } };
  var HALO = 'rgba(0,0,0,0.55)';
  var GEOM = {
    subtle: { norm: { r: 7, lw: 1.0, alpha: 0.50 }, pass: { r: 9, lw: 1.3, alpha: 0.78 }, glow: 0 },
    bold:   { norm: { r: 9, lw: 1.7, alpha: 0.88 }, pass: { r: 12, lw: 2.2, alpha: 1.00 }, glow: 6 },
  };
  var HOVER = { dr: 3, dlw: 0.9, alpha: 1.0, glow: 10 };
  var MSTATE = { emphasis: false };

  function pathBrackets(ctx, r) {
    var t = r * 0.42;
    for (var sx = -1; sx <= 1; sx += 2) {
      for (var sy = -1; sy <= 1; sy += 2) {
        var x = sx * r, y = sy * r;
        ctx.moveTo(x - sx * t, y); ctx.lineTo(x, y); ctx.lineTo(x, y - sy * t);
      }
    }
  }
  function pathBrokenRing(ctx, r) {
    var gap = 0.30;
    for (var k = 0; k < 4; k++) {
      var a0 = k * Math.PI / 2 + gap, a1 = (k + 1) * Math.PI / 2 - gap;
      ctx.moveTo(r * Math.cos(a0), r * Math.sin(a0));
      ctx.arc(0, 0, r, a0, a1, false);
    }
  }
  function drawReticle(src, ctx) {
    var d = src && src.data;
    if (!d || typeof d.row_id !== 'string') return;
    var g = MSTATE.emphasis ? GEOM.bold : GEOM.subtle;
    var pass = !!d.braai_pass;
    var spec = pass ? g.pass : g.norm;
    var hovered = !!src.isHovered;
    var tone = (d.sign > 0) ? PALETTE.pos : PALETTE.neg;
    var r = spec.r + (hovered ? HOVER.dr : 0);
    var lw = spec.lw + (hovered ? HOVER.dlw : 0);
    var alpha = hovered ? HOVER.alpha : spec.alpha;
    var glow = hovered ? HOVER.glow : g.glow;
    var color = hovered ? tone.hot : tone.base;
    ctx.save();
    ctx.translate(src.x, src.y);
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.beginPath();
    if (pass) pathBrackets(ctx, r); else pathBrokenRing(ctx, r);
    ctx.globalAlpha = alpha * 0.7; ctx.strokeStyle = HALO; ctx.lineWidth = lw + 1.6; ctx.stroke();
    ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = lw;
    if (glow > 0) { ctx.shadowColor = color; ctx.shadowBlur = glow; }
    ctx.stroke();
    ctx.restore();
  }

  var overlayCatalog = null;
  var tooltip = null;
  function makeTooltip() {
    var tip = document.createElement('div');
    tip.id = 'ztf-cell-tooltip';
    tip.style.cssText = [
      'position: fixed', 'top: 0', 'left: 0', 'display: none', 'pointer-events: none', 'z-index: 1100',
      'background: rgba(11,14,22,0.92)', 'color: #cfd7e6', 'border: 1px solid rgba(255,255,255,0.18)',
      'border-radius: 6px', 'padding: 7px 10px',
      'font: 12px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif',
      'white-space: nowrap', 'box-shadow: 0 6px 18px rgba(0,0,0,0.45)', 'max-width: 380px',
    ].join(';');
    document.body.appendChild(tip);
    return tip;
  }
  var lastClientX = 0, lastClientY = 0;
  function positionTooltip() {
    var x = lastClientX + 14, y = lastClientY + 16;
    var r = tooltip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = lastClientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = lastClientY - r.height - 12;
    if (x < 8) x = 8; if (y < 8) y = 8;
    tooltip.style.left = x + 'px'; tooltip.style.top = y + 'px';
  }
  // Same pathB_matched tri-state discipline as cell.js's verdictText/braaiText —
  // NULL "never asked", false "asked, honestly no catalogue match", true "matched".
  function verdictText(fv, matched) {
    if (fv) return esc(fv);
    if (matched === false) return 'no catalogue match';
    if (matched === true) return 'matched, not scored';
    return 'not run';
  }
  function showTooltip(src) {
    if (!src || !src.data) { hideTooltip(); return; }
    var d = src.data;
    var pReal = d.braai_p_real == null ? '—' : Number(d.braai_p_real).toFixed(4);
    var sign = d.sign > 0 ? '+' : (d.sign < 0 ? '−' : '·');
    tooltip.innerHTML =
      '<b style="color:#ffd166">' + esc(d.row_id) + '</b> · ' +
      '<b style="color:' + (d.sign > 0 ? PALETTE.pos.base : PALETTE.neg.base) + '">' + sign + '</b> · ' +
      esc(verdictText(d.final_verdict, d.pathB_matched)) + ' · P(real)=' + pReal + ' · SNR=' + num(d.snr, 1) +
      '<br><span style="color:#8b95a7;font-size:11px">RA ' + num(d.ra, 5) + '° · Dec ' + num(d.dec, 5) + '°' +
      (d.braai_pass ? ' · braai PASS' : '') + (d.streak_route ? ' · ' + esc(d.streak_route) : '') + '</span>';
    tooltip.dataset.active = '1';
    positionTooltip();
    tooltip.style.display = 'block';
  }
  function hideTooltip() { if (!tooltip) return; tooltip.dataset.active = '0'; tooltip.style.display = 'none'; }

  /* Click-through to the shared detection drawer (survey-detail.js), which shows the
     science / reference / difference cutout for this detection alongside every branch's
     verdict. The tooltip answers "what is this dot" in place; the drawer answers "show
     me the pixels it was measured from", which the tooltip structurally cannot.
     `ztf:detection-click` is the project-wide contract — the same event survey.html,
     sidebar.js and nearby.js emit — so the drawer needs no knowledge of this page.
     `detection` carries the full exported record, including `thumb`/`thumb_channels`. */
  var curExposureMeta = null;
  function openDetail(d) {
    if (!d || typeof d.row_id !== 'string') return;
    window.dispatchEvent(new CustomEvent('ztf:detection-click', {
      detail: {
        row_id: d.row_id, ra: d.ra, dec: d.dec, snr: d.snr, sign: d.sign,
        final_verdict: d.final_verdict, braai_pass: d.braai_pass,
        braai_p_real: d.braai_p_real, thumb: d.thumb,
        thumb_channels: d.thumb_channels, category: d.category,
        detection: d, exposure: curExposureMeta,
      },
    }));
  }

  var exposureCache = {};
  function loadEpochMarkers(idx) {
    if (!overlayCatalog || !epochs[idx]) return;
    var exId = epochs[idx].exposure_id;
    if (exId === undefined || exId === null) { overlayCatalog.removeAll(); return; }
    var p = exposureCache[exId] ? Promise.resolve(exposureCache[exId]) : fetchJSON(exposureUrl(exId));
    p.then(function (ex) {
      exposureCache[exId] = ex;
      if (curEpoch !== idx) return; // a later step already superseded this fetch
      overlayCatalog.removeAll();
      curExposureMeta = { key: ex.key, ut_date: ex.ut_date, id: exId };
      var sources = [];
      (ex.detections || []).forEach(function (d) {
        if (!Number.isFinite(d.ra) || !Number.isFinite(d.dec)) return;
        /* The WHOLE exported record rides on the source, not a hand-picked subset.
           The subset was enough for a tooltip, but the click-through drawer
           (survey-detail.js, shared with survey.html) renders the full row —
           cutout, category, realness, novelty, verdict — and a field dropped here
           would silently render as "not run", which is exactly the confusion
           between "absent" and "negative" this UI is careful never to make. */
        sources.push(A.source(d.ra, d.dec, d));
      });
      if (sources.length) overlayCatalog.addSources(sources);
      var t = ex.truncated || {};
      var note = (t.shown !== undefined && t.total !== undefined && t.shown < t.total)
        ? ' (' + intf(t.shown) + ' of ' + intf(t.total) + ' shown)' : '';
      console.info('cell-aladin: epoch ' + (idx + 1) + '/' + epochs.length + ' — ' + sources.length + ' markers' + note);
      /* Broadcast the epoch that is now on screen. cell-detections.js listens and
         rebuilds its list; keeping it an event rather than a direct call means this
         file needs no knowledge of the sidebar, and the sidebar can boot late (or
         not at all) without either one checking for the other. */
      window.dispatchEvent(new CustomEvent('ztf:cell-epoch', {
        detail: {
          exposure: ex, index: idx, count: epochs.length,
          ut_date: epochs[idx].ut_date, obsjd: epochs[idx].obsjd,
        },
      }));
    })['catch'](function (err) {
      console.warn('cell-aladin: could not load exposure markers for epoch ' + (idx + 1) + ':', err);
    });
  }

  /* ═══════════════════════════════════════════════════ markers emphasis ═ */
  function setMarkersEmphasis(on) {
    MSTATE.emphasis = !!on;
    var btn = $('markers-btn');
    if (btn) {
      btn.textContent = 'markers: ' + (MSTATE.emphasis ? 'BOLD' : 'subtle');
      btn.classList.toggle('on', MSTATE.emphasis);
    }
    if (overlayCatalog && typeof overlayCatalog.reportChange === 'function') {
      try { overlayCatalog.reportChange(); } catch (_) {}
    }
  }

  /* ═══════════════════════════════════════════════ manifest -> boot ═════ */
  fetchJSON(manifestUrl(CELL_KEY)).then(boot)['catch'](function (err) {
    fetchJSON(cellsIndexUrl)['catch'](function () { return null; }).then(function (idx) {
      var reason = null;
      (((idx || {}).skipped) || []).forEach(function (s) { if (s.cell_key === CELL_KEY) reason = s.reason; });
      showEmpty('No FITS viewer for “' + esc(CELL_KEY) + '”',
        reason
          ? 'This cell’s frames can’t be reprojected honestly — ' + esc(reason) + '.'
          : 'No <code>fits/manifest.json</code> for this cell yet. Build it with ' +
            '<code>.venv/bin/python ui/build_cell_fits.py --cell ' + esc(CELL_KEY) + '</code>, or it may ' +
            'simply be an unknown cell key (HTTP: ' + esc(err && err.message || err) + ').');
    });
  });

  function boot(man) {
    MAN = man;
    if (!man.ref) {
      showEmpty('No reference for “' + esc(CELL_KEY) + '”',
        'This cell’s manifest has no deep-reference FITS — nothing to view.');
      return;
    }
    epochs = (man.epochs || []).slice().sort(function (a, b) { return (a.obsjd || 0) - (b.obsjd || 0); });
    epochs.forEach(function (e, i) {
      e.layerName = 'overlay-diff-' + i;
      e.url = fitsUrl(CELL_KEY, e.fits);
    });
    curEpoch = epochs.length ? epochs.length - 1 : 0;   // default to the latest visit

    var friendlyName = 'ZTF Field ' + man.field + ' — ' + filterLabel(man.fid);
    document.title = friendlyName + ' — Cell difference viewer — NOCTIS';
    var tag = $('hbarTag');
    if (tag) tag.textContent = friendlyName + ' · c' + man.ccdid + 'q' + man.qid + ' · ' +
      epochs.length + ' epoch' + (epochs.length === 1 ? '' : 's');
    var text = $('hbarText');
    if (text) text.innerHTML =
      'Own deep reference + official difference images, real WCS grid. ' +
      '<strong>NOT a discovery feed.</strong> &middot; Not an official ZTF, Rubin Observatory, SLAC, NASA, or Palomar Observatory project.';

    var refCuts = { lo: man.ref_sky_mu + REF_BLACK_SIGMA * man.ref_sky_sigma, hi: man.ref_sky_mu + REF_WHITE_SIGMA * man.ref_sky_sigma };
    refDef.minCut = refDef.baseMinCut = refCuts.lo;
    refDef.maxCut = refDef.baseMaxCut = refCuts.hi;
    diffDef.curCut = DIFF_N_SIGMA * (man.diff_sigma || 4);

    if (typeof A === 'undefined' || !window.A) {
      // A.init is on window.A once aladin.js has executed (it always has,
      // since this file loads after the <script src="vendor/aladin/aladin.js">
      // tag) — but guard anyway in case of a load-order surprise.
      setStatus('<span class="err">Aladin Lite failed to load.</span>', 'err');
      return;
    }
    A = window.A;

    A.init.then(function () {
      var persistedHipsId = (function () {
        try { return localStorage.getItem('ztf-hips-id') || HIPS_DEFAULT_ID; } catch (_) { return HIPS_DEFAULT_ID; }
      })();
      var bootHipsId = HIPS_DEFS[persistedHipsId] ? persistedHipsId : HIPS_DEFAULT_ID;

      aladin = A.aladin('#aladin-lite-container', {
        survey: bootHipsId,
        projection: 'TAN',
        target: man.ra + ' ' + man.dec,
        fov: 3.0,
        cooFrame: 'ICRS',
        showReticle: true,
        showCooGrid: false,
        showSimbadPointerControl: false,
        showShareControl: false,
        fullScreen: false,
      });
      window.__aladin = aladin;
      window.A = A;
      window.__bootHipsId = bootHipsId;

      try { aladin.setBackgroundColor('#000000'); } catch (_) {}
      assertSkyBase();

      try {
        Object.keys(CUSTOM_CMAPS).forEach(function (n) { aladin.addColormap(n, CUSTOM_CMAPS[n]); });
      } catch (e) {
        console.warn('addColormap failed; the diff layer falls back to a built-in colormap', e);
        DIFF_CMAP_CYCLE = DIFF_CMAP_CYCLE.filter(function (c) { return !CUSTOM_CMAPS[c]; });
        if (!DIFF_CMAP_CYCLE.length) DIFF_CMAP_CYCLE = ['magma'];
      }

      window.setTimeout(function () { try { aladin.setFoV(3.0); } catch (_) {} }, 500);
      window.setTimeout(function () { try { aladin.setFoV(3.0); } catch (_) {} }, 1500);

      setStatus('Loading HiPS sky base (' + bootHipsId + ') + this cell’s FITS&hellip;');

      overlayCatalog = A.catalog({ name: 'ZTF detections', shape: drawReticle, color: PALETTE.pos.base, sourceSize: 18, readOnly: false });
      var customDraw = !!overlayCatalog._shapeOperatesOnCtx;
      if (!customDraw) {
        console.warn('cell-aladin: custom marker drawing unavailable in this Aladin build — falling back to plain circles.');
        try { overlayCatalog.updateShape({ shape: 'circle', sourceSize: 12 }); } catch (_) {}
      }
      aladin.addCatalog(overlayCatalog);

      tooltip = makeTooltip();
      window.addEventListener('pointermove', function (e) {
        lastClientX = e.clientX; lastClientY = e.clientY;
        if (tooltip.dataset.active === '1') positionTooltip();
      }, { passive: true });
      function isOurSource(src) { return src && src.data && typeof src.data.row_id === 'string'; }
      aladin.on('objectHovered', function (src) { if (isOurSource(src)) showTooltip(src); else hideTooltip(); });
      aladin.on('objectHoveredStop', function () { hideTooltip(); });
      aladin.on('objectClicked', function (src) {
        if (!isOurSource(src)) { hideTooltip(); return; }
        showTooltip(src);
        openDetail(src.data);
      });

      var didFlyIn = false;
      // ref is the anchor layer — its successCallback flies from the wide
      // 3deg boot FoV into the cell's own chip FoV.
      var refLayerObj = A.image(fitsUrl(CELL_KEY, man.ref), {
        name: refDef.name, colormap: REF_CMAP_CYCLE[refDef.cmapIdx], stretch: STRETCH_CYCLE[refDef.stretchIdx],
        minCut: refDef.minCut, maxCut: refDef.maxCut,
        successCallback: function (ra, dec, fov) {
          if (!didFlyIn) {
            didFlyIn = true;
            origRA = ra; origDec = dec; origFoV = 0.9;
            try { aladin.gotoRaDec(ra, dec); } catch (_) {}
            try { aladin.setFoV(0.9); } catch (_) {}
          }
          applyRefVisibility();
          tuneRef();
          applyRenderingMode();
          window.setTimeout(tuneRef, 200);
          window.setTimeout(applyRenderingMode, 200);
          try {
            aladin.on('zoomChanged', applyRenderingMode);
            aladin.on('positionChanged', applyRenderingMode);
            aladin.on('zoomChanged', applySkyBase);
            aladin.on('positionChanged', applySkyBase);
          } catch (_) {}
        },
        errorCallback: function (msg) {
          setStatus('<span class="err">Reference FITS failed:</span> ' + (msg || '(no message)'), 'err');
        },
      });
      aladin.setOverlayImageLayer(refLayerObj, refDef.layerName);

      // Preload EVERY epoch's diff overlay. Only the current one is opaque
      // (applyDiffVisibility handles that); the rest sit at opacity 0 so
      // switching epochs later is just a setOpacity call, not a re-fetch.
      epochs.forEach(function (e, i) {
        var layer = A.image(e.url, {
          name: 'ZTF diff — ' + (e.ut_date || '') + ' #' + (i + 1),
          colormap: DIFF_CMAP_CYCLE[diffDef.cmapIdx], stretch: STRETCH_CYCLE[diffDef.stretchIdx],
          minCut: -diffDef.curCut, maxCut: diffDef.curCut,
          successCallback: function () {
            if (i === curEpoch) { applyDiffVisibility(); tuneDiff(); }
            else { var il = getLayer(e.layerName); if (il) { try { il.setOpacity(0); } catch (_) {} } }
          },
          errorCallback: function (msg) {
            console.warn('cell-aladin: diff overlay for epoch ' + (i + 1) + ' failed to load:', msg);
          },
        });
        aladin.setOverlayImageLayer(layer, e.layerName);
      });

      if (!didFlyIn) {
        window.setTimeout(function () {
          if (!didFlyIn) {
            didFlyIn = true;
            origRA = man.ra; origDec = man.dec; origFoV = 0.9;
            try { aladin.gotoRaDec(man.ra, man.dec); } catch (_) {}
            try { aladin.setFoV(0.9); } catch (_) {}
          }
        }, 2500);
      }

      buildLayerRows();
      updateEpochUI();
      setMarkersEmphasis(readStoredEmphasis());
      loadEpochMarkers(curEpoch);

      [1200, 3000, 6000].forEach(function (ms) {
        window.setTimeout(function () {
          applyRefVisibility(); applyDiffVisibility(); tuneRef(); tuneDiff(); applyRenderingMode(); liveTune(true);
        }, ms);
      });
      window.setTimeout(function () {
        applyRefVisibility(); applyDiffVisibility(); tuneRef(); tuneDiff(); applyRenderingMode(); liveTune();
        if (origRA !== null) {
          setStatus('<span class="ok">Loaded.</span> RA ' + origRA.toFixed(4) + '°, Dec ' + origDec.toFixed(4) +
            '° · FoV ' + (origFoV ? origFoV.toFixed(3) : '0.9') + '°. Real-sky base: ' + bootHipsId +
            '. Step epochs with the ←/→ buttons or <b>blink</b>.', 'ok');
        }
      }, 200);
    })['catch'](function (err) {
      var msg = String(err && err.message || err || '(no message)');
      var isWebGL2 = /WebGL2/i.test(msg);
      setStatus('<span class="err">Aladin init failed:</span> ' + msg +
        (isWebGL2 ? '. This viewer needs WebGL2 — open it in a current Chrome / Safari / Firefox (no headless).' : ' Try reloading.'), 'err');
    });
  }

  function readStoredEmphasis() {
    try { return localStorage.getItem('ztf-overlay-emphasis') === '1'; } catch (_) { return false; }
  }
  function persistEmphasis(on) {
    try { localStorage.setItem('ztf-overlay-emphasis', on ? '1' : '0'); } catch (_) {}
  }

  /* ═══════════════════════════════════════════════════ toolbar wiring ══ */
  $('zoom-in').addEventListener('click', function () { if (aladin) aladin.increaseZoom(); });
  $('zoom-out').addEventListener('click', function () { if (aladin) aladin.decreaseZoom(); });

  var renderBtn = $('render-btn');
  renderBtn.addEventListener('click', function () {
    renderSmooth = !renderSmooth;
    renderBtn.textContent = 'render: ' + (renderSmooth ? 'smooth' : 'pixels');
    applyRenderingMode();
  });

  var markersBtn = $('markers-btn');
  markersBtn.addEventListener('click', function () { setMarkersEmphasis(!MSTATE.emphasis); persistEmphasis(MSTATE.emphasis); });
  document.addEventListener('keydown', function (e) {
    if (e.key !== 'e' && e.key !== 'E') return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    var t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    setMarkersEmphasis(!MSTATE.emphasis); persistEmphasis(MSTATE.emphasis);
  });

  $('epoch-prev').addEventListener('click', function () { stopBlink(); setEpoch(curEpoch - 1); });
  $('epoch-next').addEventListener('click', function () { stopBlink(); setEpoch(curEpoch + 1); });
  $('epoch-blink').addEventListener('click', function () {
    if (blinkTimer) { stopBlink(); setStatus('<span class="ok">Blink stopped.</span>', 'ok'); return; }
    if (epochs.length < 2) { setStatus('<span class="err">Only one epoch on file — nothing to blink.</span>', 'err'); return; }
    $('epoch-blink').classList.add('on');
    blinkTimer = setInterval(function () { setEpoch(curEpoch + 1); }, 700);
    setStatus('<span class="ok">Blinking through every epoch every 0.7s.</span> Press blink again to stop.', 'ok');
  });

  var stretchBtn = $('stretch-pill');
  stretchBtn.addEventListener('click', function () {
    var ld = editTarget === 'ref' ? refDef : diffDef;
    ld.stretchIdx = (ld.stretchIdx + 1) % STRETCH_CYCLE.length;
    liveTune();
  });
  var cmapBtn = $('colormap-pill');
  cmapBtn.addEventListener('click', function () {
    var isRef = editTarget === 'ref';
    var ld = isRef ? refDef : diffDef;
    var cycle = isRef ? REF_CMAP_CYCLE : DIFF_CMAP_CYCLE;
    ld.cmapIdx = (ld.cmapIdx + 1) % cycle.length;
    liveTune();
  });

  var skyBaseBtn = $('skybase-btn');
  skyBaseBtn.addEventListener('click', function () {
    skyContextOn = !skyContextOn;
    skyBaseBtn.textContent = skyContextOn ? 'ON' : 'off';
    skyBaseBtn.classList.toggle('on', skyContextOn);
    applySkyBase();
  });

  var gridOn = false;
  var gridBtn = $('grid-btn');
  gridBtn.addEventListener('click', function () {
    if (!aladin) return;
    gridOn = !gridOn;
    gridBtn.textContent = gridOn ? 'ON' : 'off';
    gridBtn.classList.toggle('on', gridOn);
    try { aladin.setCooGrid({ enabled: gridOn }); } catch (_) {}
  });

  var displayBtn = $('display-btn'), displayPanel = $('display-panel'), displayClose = $('display-close');
  function toggleDisplayPanel(force) {
    var open = force === undefined ? !displayPanel.classList.contains('open') : force;
    displayPanel.classList.toggle('open', open);
    displayBtn.classList.toggle('on', open);
  }
  displayBtn.addEventListener('click', function () { toggleDisplayPanel(); });
  displayClose.addEventListener('click', function () { toggleDisplayPanel(false); });

  var contrastSlider = $('contrast-slider');
  contrastSlider.addEventListener('input', function () {
    var isRef = editTarget === 'ref';
    var ld = isRef ? refDef : diffDef;
    var v = parseFloat(contrastSlider.value) || 30;
    if (isRef) {
      var base = (ld.baseMaxCut - ld.baseMinCut) || 1;
      ld.minCut = ld.baseMinCut;
      ld.maxCut = ld.baseMinCut + base * (v / 100);
    } else {
      ld.curCut = v;
    }
    liveTune();
  });

  var minCutInput = $('min-cut-input'), maxCutInput = $('max-cut-input');
  function applyManualCuts() {
    var isRef = editTarget === 'ref';
    var ld = isRef ? refDef : diffDef;
    var lo = parseFloat(minCutInput.value), hi = parseFloat(maxCutInput.value);
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return;
    if (isRef) { ld.minCut = lo; ld.maxCut = hi; tuneRef(); }
    else { ld.curCut = Math.max(Math.abs(lo), Math.abs(hi)); tuneDiff(); }
    window.setTimeout(applyRenderingMode, 0);
    setStatus('<span class="ok">Cuts set (' + esc(ld.name) + ').</span> [' + lo + ' .. ' + hi + '].', 'ok');
  }
  minCutInput.addEventListener('change', applyManualCuts);
  maxCutInput.addEventListener('change', applyManualCuts);

  var rotSlider = $('rot-slider'), rotValue = $('rot-value');
  rotSlider.addEventListener('input', function () {
    if (!aladin) return;
    var deg = parseFloat(rotSlider.value);
    rotValue.textContent = String(deg);
    try { aladin.setRotation(deg); } catch (_) {}
  });

  $('reset-btn').addEventListener('click', function () {
    if (aladin && origRA !== null) {
      try { aladin.gotoRaDec(origRA, origDec); } catch (_) {}
      try { aladin.setFoV(origFoV); } catch (_) {}
      try { aladin.setRotation(0); } catch (_) {}
    }
    rotSlider.value = 0; rotValue.textContent = '0';
    stopBlink();
    if (epochs.length) setEpoch(epochs.length - 1);
    refDef.stretchIdx = REF_STRETCH_IDX; refDef.cmapIdx = 0;
    refDef.minCut = refDef.baseMinCut; refDef.maxCut = refDef.baseMaxCut;
    refDef.opacity = 100; refDef.visible = true;
    diffDef.stretchIdx = DIFF_STRETCH_IDX; diffDef.cmapIdx = 0;
    diffDef.curCut = DIFF_N_SIGMA * (MAN && MAN.diff_sigma || 4);
    diffDef.opacity = 65; diffDef.visible = true;
    applyRefVisibility(); applyDiffVisibility(); tuneRef(); tuneDiff();
    renderSmooth = true; renderBtn.textContent = 'render: smooth'; applyRenderingMode();
    skyContextOn = false; skyBaseBtn.textContent = 'off'; skyBaseBtn.classList.remove('on'); applySkyBase();
    gridOn = false; gridBtn.textContent = 'off'; gridBtn.classList.remove('on');
    try { aladin.setCooGrid({ enabled: false }); } catch (_) {}
    editTarget = 'diff';
    buildLayerRows();
    liveTune();
  });
})();
