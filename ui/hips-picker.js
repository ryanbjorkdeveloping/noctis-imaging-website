/* ztf-hips: runtime HiPS survey picker.
 *
 * Self-sufficient IIFE (mirrors panel.js / sidebar.js / nearby.js): injects its
 *   own <link rel="stylesheet" href="hips-picker.css"> into <head>, polls for
 *   window.__HIPS_DEFS AND window.__aladin to exist (aladin is assigned inside
 *   A.init.then, so still null at our script-parse time), then builds a small
 *   floating toolbar that lets the user swap the all-sky BASE layer between the
 *   three CDS HiPS surveys defined in index.html's HIPS_DEFS.
 *
 * Contract (read-only for us):
 *   - window.__HIPS_DEFS         : { '<CDS-ID>': { name, bestFor } }
 *   - window.__HIPS_DEFAULT_ID   : the canonical fallback ID
 *   - window.__bootHipsId        : the survey ACTUALLY loaded at boot (after
 *                                  persistence validation). Our initial radio
 *                                  state mirrors this so the user sees the
 *                                  truth on load.
 *   - window.__aladin            : the Aladin v3 instance.
 *
 * Aladin v3 API pair (confirmed present in vendored aladin.js):
 *   const survey = aladin.newImageSurvey('<CDS-ID>');
 *   aladin.setBaseImageLayer(survey);
 * (Do NOT use setImageSurvey / addHierarchicalProgressiveSurvey / A.HiPS.)
 *
 * Honesty: this picker swaps only the SKY BASE layer — the all-sky photographic
 *   survey. It is NOT a discovery surface and the UI uses none of the banned
 *   words ("discovery" / "novel" / "candidate"). The info gloss reiterates that
 *   the ZTF overlays are detections, not all of them real.
 */
(function () {
  'use strict';

  if (window.__ztfHipsPickerBooted) return;
  window.__ztfHipsPickerBooted = true;

  var POLL_MS = 80;
  var HONESTY_GLOSS =
    'The base layer is a real all-sky survey; our ZTF cutouts render as ' +
    'transparent overlays at their sky footprint. NOT every detection shown ' +
    'is real — see the detections panel for the model verdict.';

  // --- DOM helper ---------------------------------------------------------
  function el(tag, cls, html) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }

  // --- Self-inject our stylesheet -----------------------------------------
  // Resolve href relative to THIS script's <script src> URL (not the document
  // base), so it works whether served from ui/ or a subdir. Mirrors the
  // canonical pattern panel.js / sidebar.js use.
  function injectStyle() {
    var scripts = document.querySelectorAll('script[src*="hips-picker.js"]');
    var base = '';
    for (var i = 0; i < scripts.length; i++) {
      var src = scripts[i].getAttribute('src') || '';
      var slash = src.lastIndexOf('/');
      if (slash >= 0) { base = src.slice(0, slash + 1); break; }
    }
    var href = base + 'hips-picker.css';

    // Dedup: don't add twice if somehow re-run.
    var existing = document.querySelectorAll('link[href="' + href + '"]');
    if (existing.length) return;

    var link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = href;
    document.head.appendChild(link);
  }
  injectStyle();

  // --- Boot-safe poll -----------------------------------------------------
  // window.__HIPS_DEFS is defined synchronously in index.html's inline block
  // (we run after that block parses, so it's already present). window.__aladin
  // is assigned only inside A.init.then, so we MUST poll for it.
  function boot() {
    if (!window.__HIPS_DEFS || !window.__aladin) {
      setTimeout(boot, POLL_MS);
      return;
    }
    try { main(); } catch (e) { /* never throw into the poll loop */ }
  }
  boot();

  function main() {
    var HIPS_DEFS = window.__HIPS_DEFS;
    var aladin = window.__aladin;
    var bootId = window.__bootHipsId || window.__HIPS_DEFAULT_ID;
    // Validate bootId against HIPS_DEFS; if it isn't a key, fall back to default.
    var ids = Object.keys(HIPS_DEFS);
    if (ids.indexOf(bootId) < 0) bootId = ids[0] || window.__HIPS_DEFAULT_ID;

    // --- Build the toolbar -----------------------------------------------
    var bar = el('div', 'ztf-hips-bar');
    bar.setAttribute('id', 'ztf-hips-picker');

    var title = el('div', 'ztf-hips-title', 'Sky base survey');
    bar.appendChild(title);

    var form = document.createElement('div');
    form.className = 'ztf-hips-form';

    // Preserve insertion order from HIPS_DEFS (object key order = definition
    // order in index.html: Mellenger, DSS2, 2MASS).
    ids.forEach(function (id) {
      var def = HIPS_DEFS[id] || {};
      var label = document.createElement('label');
      label.className = 'ztf-hips-row';
      label.setAttribute('data-hips-id', id);

      var radio = document.createElement('input');
      radio.type = 'radio';
      radio.name = 'ztf-hips-choice';
      radio.value = id;
      radio.checked = (id === bootId);
      radio.title = def.bestFor ? ('best for: ' + def.bestFor) : '';

      var name = el('span', 'ztf-hips-name', def.name || id);

      label.appendChild(radio);
      label.appendChild(name);
      form.appendChild(label);
    });
    bar.appendChild(form);

    // Active-row initial state mirrors the radio's checked property.
    syncActiveRow(form, bootId);

    // --- Tagline + info toggle ------------------------------------------
    var tagline = el('div', 'ztf-hips-tagline', currentTagline(bootId, HIPS_DEFS));
    bar.appendChild(tagline);

    var infoRow = el('div', 'ztf-hips-info-row');
    var infoToggle = el('button', 'ztf-hips-info-btn', 'i');
    infoToggle.type = 'button';
    infoToggle.setAttribute('aria-label', 'What is the sky base layer?');
    var infoBody = el('div', 'ztf-hips-info-body', HONESTY_GLOSS);
    infoBody.style.display = 'none';
    infoRow.appendChild(infoToggle);
    infoRow.appendChild(infoBody);
    bar.appendChild(infoRow);

    infoToggle.addEventListener('click', function () {
      var open = infoBody.style.display !== 'none';
      infoBody.style.display = open ? 'none' : 'block';
      infoToggle.classList.toggle('ztf-hips-info-open', !open);
    });

    // --- Radio change handler ------------------------------------------
    form.addEventListener('change', function (ev) {
      var t = ev.target;
      if (!t || t.name !== 'ztf-hips-choice') return;
      var id = t.value;
      if (!HIPS_DEFS[id]) return;
      try {
        var survey = aladin.newImageSurvey(id);
        aladin.setBaseImageLayer(survey);
      } catch (e) {
        setStatusSafe(
          '<span class="err">Could not switch sky base to ' +
          (HIPS_DEFS[id].name || id) + '.</span>',
          'err'
        );
        // Re-check the prior radio so the UI stays honest about what loaded.
        var prevId = currentCheckedId(form);
        // (setBaseImageLayer threw -> the aladin base didn't change, so leave
        // the just-clicked radio checked but flag the error; do NOT revert to a
        // radio whose state we can't prove either.)
        return;
      }
      try { localStorage.setItem('ztf-hips-id', id); } catch (_) {}
      tagline.innerHTML = currentTagline(id, HIPS_DEFS);
      syncActiveRow(form, id);
      setStatusSafe(
        '<span class="ok">Switched sky base &rarr; ' +
        (HIPS_DEFS[id].name || id) + '.</span>',
        'ok'
      );
    });

    document.body.appendChild(bar);
  }

  // --- Helpers ------------------------------------------------------------
  function currentTagline(id, HIPS_DEFS) {
    var def = HIPS_DEFS[id] || {};
    var bf = def.bestFor ? (' &middot; <i>' + def.bestFor + '</i>') : '';
    return '<i>' + (def.name || id) + '</i>' + bf;
  }

  function currentCheckedId(form) {
    var radios = form.querySelectorAll('input[name="ztf-hips-choice"]');
    for (var i = 0; i < radios.length; i++) {
      if (radios[i].checked) return radios[i].value;
    }
    return null;
  }

  function syncActiveRow(form, id) {
    var rows = form.querySelectorAll('.ztf-hips-row');
    for (var i = 0; i < rows.length; i++) {
      var rid = rows[i].getAttribute('data-hips-id');
      rows[i].classList.toggle('ztf-hips-active', rid === id);
    }
  }

  // --- Status line writer (defensive) ------------------------------------
  // The repo's index.html owns #status and the `setStatus()` helper, but no
  // `ztf:status` CustomEvent is currently listened for by any other script
  // (grep-confirmed across ui/*.js). So we write #status.innerHTML directly
  // ONLY when the element exists; if a future worker introduces a ztf:status
  // listener, that pattern would supersede this and is a one-line swap here.
  function setStatusSafe(html, cls) {
    var node = document.getElementById('status');
    if (!node) return;
    node.innerHTML = html;
    if (cls != null) node.className = cls;
  }
})();
