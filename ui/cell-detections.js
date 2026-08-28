/* ═══════════════════════════════════════════════════════════════════════════
 * ui/cell-detections.js — the difference viewer's detections sidebar.
 * ---------------------------------------------------------------------------
 * The viewer could already open ONE detection, by clicking its reticle on the
 * sky. That is fine once you know which dot you want, and useless for the
 * question a reader actually arrives with: "what did this epoch find?" A marker
 * gives no way to browse, no way to see which detections a model stood behind,
 * and no way to look at a cutout without first hunting for the pixel it sits on.
 *
 * So: a left-hand list of this epoch's detections, each row carrying its own
 * DIFFERENCE cutout, opened from the toolbar (or the L hotkey). Clicking a row
 * flies the sky to that detection AND opens the shared drawer (survey-detail.js)
 * with the full science / reference / difference strip.
 *
 * Contracts it speaks, both already established elsewhere in ui/:
 *   in   `ztf:cell-epoch`       {exposure, index, count, ut_date, obsjd}
 *                               — dispatched by cell-aladin.js whenever the
 *                                 markers for an epoch finish loading.
 *   out  `ztf:detection-click`  the project-wide drawer contract, emitted with
 *                               the WHOLE exported detection record.
 *
 * Self-registering, boot-guarded, and self-injecting its own stylesheet — the
 * same shape as panel.js / sidebar.js / nearby.js. If its mount or the event
 * never arrives it does nothing and says nothing.
 *
 * HONESTY: rows are grouped and labelled by the real/bogus axis the export
 * computes (`realness` / `realness_by`), in the same words survey-list.js uses.
 * "bogus" is never left unqualified — in this store almost every bogus row is
 * only the streak cascade saying "not a real streak", which is a much narrower
 * claim than "not a real object". A row with no branch verdict says "not
 * evaluated", never "bogus".
 * ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  'use strict';
  if (window.__ztfCellDetBooted) return;
  window.__ztfCellDetBooted = true;

  var THUMB_BASE = (window.__ztfDataBase || '') + 'data/survey/';
  var LS_OPEN = 'ztf-celldet-open';
  var LS_TIERS = 'ztf-celldet-tiers';

  /* Rendering 1000 rows at once is what makes a list like this feel broken; the
     export already caps an exposure at its most significant ~200 detections, and
     this pages through whatever it is handed. */
  var PAGE = 60;

  var REAL_LABEL = { real: 'REAL', bogus: 'bogus', unevaluated: 'not evaluated' };

  /* Same rule as survey-list.js and survey-detail.js, and it must stay the same:
     a SHORT streak candidate sits off the real/bogus axis on purpose, but calling
     it "not evaluated" contradicts the words SHORT_NEA_CANDIDATE on the same row,
     because the cascade DID evaluate it — just a different question. When the axis
     is silent and the category is not, the category speaks. */
  function badge(d) {
    var rn = d.realness || 'unevaluated';
    if (rn === 'unevaluated' && (d.category === 'candidate' || d.category === 'recovery')) {
      return {
        cls: d.category, text: d.category, tier: 1,
        why: d.category === 'recovery'
          ? 'linked into a track that matches a catalogued object'
          : 'the streak cascade accepted this as a streak — unconfirmed until it links'
      };
    }
    return {
      cls: rn, text: REAL_LABEL[rn] || rn,
      tier: rn === 'real' ? 0 : (rn === 'bogus' ? 2 : 3),
      why: d.realness_by || 'no branch produced a real/bogus judgement'
    };
  }

  var TIER_NAME = ['real', 'candidate', 'bogus', 'unevaluated'];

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
  function intf(n) { return Number(n || 0).toLocaleString('en-US'); }

  /* Verbatim from survey-list.js — the two lists must not tell different stories
     about the same detection. Order matters and is the whole point: the VERDICT
     leads, and the streak route only speaks when there is no verdict. Reading the
     route first (which this file did in its first draft) printed "bogus" under a
     REAL badge for every variable star the streak cascade had declined as
     "not a real streak" — a narrower claim than the badge, about a different
     question, contradicting it on screen. And an exposure with no classification
     branch reads "not run", never "bogus". */
  function headline(d) {
    if (d.final_verdict) return d.final_verdict;
    if (d.streak_route === 'SHORT_NEA_CANDIDATE') return 'fast-mover candidate';
    if (d.streak_route === 'LONG_SATELLITE') return 'satellite streak';
    if (d.streak_route === 'COSMIC_RAY') return 'cosmic ray';
    if (d.streak_route === 'BOGUS') return 'streak branch: bogus';
    if (d.pathB_matched === false) return 'no catalogue match';
    if (d.braai_p_real !== null && d.braai_p_real !== undefined) {
      return d.braai_pass ? 'real point source' : 'bogus (point source)';
    }
    return 'no classification branch run';
  }

  /* ─────────────────────────────────────────────────────────── state ─── */
  var host = null, listEl = null, headEl = null, tallyEl = null, moreBtn = null;
  var rows = [];          // this epoch's detections, already sorted
  var shown = PAGE;
  var meta = null;        // {exposure, index, count, ut_date}
  var tiers = loadTiers();

  function loadTiers() {
    try {
      var v = window.localStorage.getItem(LS_TIERS);
      if (v) return JSON.parse(v);
    } catch (_) { /* private window, blocked storage — fall through */ }
    // real + candidate on by default: the sidebar answers "what did this epoch
    // find", and 4/5 of a full-frame exposure is rejected noise.
    return { real: true, candidate: true, bogus: false, unevaluated: false };
  }
  function saveTiers() {
    try { window.localStorage.setItem(LS_TIERS, JSON.stringify(tiers)); } catch (_) {}
  }

  /* ──────────────────────────────────────────────────────────── build ─── */
  function injectCss() {
    var own = document.currentScript;
    if (!own) {
      var all = document.querySelectorAll('script[src]');
      for (var i = 0; i < all.length; i++) {
        if (/cell-detections\.js/.test(all[i].getAttribute('src') || '')) own = all[i];
      }
    }
    var href = 'cell-detections.css';
    if (own) {
      href = (own.getAttribute('src') || '').replace(/[^/]*$/, '') + 'cell-detections.css';
    }
    if (document.querySelector('link[href$="cell-detections.css"]')) return;
    var l = document.createElement('link');
    l.rel = 'stylesheet';
    l.href = href;
    document.head.appendChild(l);
  }

  function build() {
    host = document.createElement('aside');
    host.id = 'cd-panel';
    host.setAttribute('aria-label', 'Detections in this epoch');
    host.innerHTML =
      '<div class="cd-head">' +
      '<div class="cd-title">Detections<span id="cd-epoch"></span></div>' +
      '<button id="cd-close" class="zc-close" type="button" aria-label="Close detections list">&times;</button>' +
      '</div>' +
      '<div class="cd-filters" id="cd-filters"></div>' +
      '<div class="cd-tally" id="cd-tally"></div>' +
      '<div class="cd-list" id="cd-list"></div>' +
      '<button class="cd-more" id="cd-more" type="button" hidden></button>' +
      '<div class="cd-foot">Our pipeline&rsquo;s detections, not confirmed objects. ' +
      'Each thumbnail is this detection&rsquo;s own 63&times;63 px difference cutout &mdash; ' +
      'click a row for the full science / reference / difference strip.</div>';
    document.body.appendChild(host);

    headEl = host.querySelector('#cd-epoch');
    listEl = host.querySelector('#cd-list');
    tallyEl = host.querySelector('#cd-tally');
    moreBtn = host.querySelector('#cd-more');

    host.querySelector('#cd-close').addEventListener('click', function () { setOpen(false); });
    moreBtn.addEventListener('click', function () { shown += PAGE; renderList(); });

    var f = host.querySelector('#cd-filters');
    f.innerHTML = TIER_NAME.map(function (k) {
      return '<label class="cd-f" data-real="' + k + '"><input type="checkbox" data-tier="' + k +
        '"' + (tiers[k] ? ' checked' : '') + '><span>' + (REAL_LABEL[k] || k) + '</span></label>';
    }).join('');
    f.addEventListener('change', function (e) {
      var k = e.target.getAttribute('data-tier');
      if (!k) return;
      tiers[k] = !!e.target.checked;
      saveTiers();
      shown = PAGE;
      renderList();
    });

    /* The list is a slide-over on a full-bleed viewer, so it sits on top of the
       sky-base picker's corner. Shift the picker rather than letting the two
       overlap — it is 220px wide at left:14px and cannot move itself. */
    document.addEventListener('keydown', function (e) {
      if (e.key !== 'l' && e.key !== 'L') return;
      var t = e.target || {};
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName || '') || t.isContentEditable) return;
      setOpen(!host.classList.contains('open'));
    });
  }

  function setOpen(on) {
    if (!host) return;
    host.classList.toggle('open', !!on);
    document.body.classList.toggle('cd-open', !!on);
    var btn = document.getElementById('cd-btn');
    if (btn) {
      btn.classList.toggle('on', !!on);
      btn.setAttribute('aria-expanded', on ? 'true' : 'false');
    }
    try { window.localStorage.setItem(LS_OPEN, on ? '1' : '0'); } catch (_) {}
  }

  function mountButton() {
    var bar = document.getElementById('viewer-controls');
    if (!bar || document.getElementById('cd-btn')) return;
    var b = document.createElement('button');
    b.id = 'cd-btn';
    b.className = 'zc-btn';
    b.type = 'button';
    b.title = 'List this epoch’s detections with their cutouts (hotkey: L)';
    b.setAttribute('aria-expanded', 'false');
    b.textContent = 'detections ···';
    b.addEventListener('click', function () { setOpen(!host.classList.contains('open')); });
    // first in the toolbar: it is the reason most readers open this page
    bar.insertBefore(b, bar.firstChild);
  }

  /* ─────────────────────────────────────────────────────────── render ─── */
  function rowHtml(d) {
    var b = badge(d);
    var bits = [];
    if (d.snr !== null && d.snr !== undefined) bits.push('S/N ' + num(d.snr, 1));
    if (d.elongation !== null && d.elongation !== undefined) bits.push('elong ' + num(d.elongation, 2));
    if (d.sign === 1) bits.push('appeared'); else if (d.sign === -1) bits.push('faded');

    /* The thumbnail is the DIFFERENCE panel only. The strip is 63px tall with one
       63px panel per channel, so pinning it to the right edge of a 46px-square box
       at 46px tall crops to exactly the last panel — "what changed", which is the
       question this whole viewer exists to answer. The full strip is one click
       away in the drawer. `loading="lazy"` matters: an epoch can list 200 rows. */
    var thumb = d.thumb
      ? '<span class="cd-thumb"><img src="' + esc(THUMB_BASE + d.thumb) +
        '" alt="" loading="lazy" decoding="async"></span>'
      : '<span class="cd-thumb cd-thumb-none" title="This exposure’s images could ' +
        'not be identified on disk">no cutout</span>';

    return '<button class="cd-row" type="button" data-uid="' + esc(d.det_uid || d.row_id) +
      '" data-real="' + esc(b.cls) + '">' + thumb +
      '<span class="cd-body">' +
      '<span class="cd-line"><b>' + esc(d.row_id) + '</b>' +
      '<span class="realness" data-real="' + esc(b.cls) + '" title="' + esc(b.why) + '">' +
      esc(b.text) + '</span></span>' +
      '<span class="cd-sub">' + esc(headline(d)) + '</span>' +
      '<span class="cd-sub cd-dim">' + esc(bits.join(' · ')) + '</span>' +
      '</span></button>';
  }

  function visible() {
    return rows.filter(function (d) { return !!tiers[badge(d).cls]; });
  }

  function renderTally() {
    /* Counted over EVERY row, before filtering, so hiding a tier never changes the
       numbers the reader is shown. Same discipline as the survey map's HUD. */
    var c = { real: 0, candidate: 0, bogus: 0, unevaluated: 0 };
    rows.forEach(function (d) { c[badge(d).cls] = (c[badge(d).cls] || 0) + 1; });
    var t = meta && meta.exposure && meta.exposure.truncated;
    var trunc = (t && t.shown < t.total)
      ? ' <span class="cd-dim">&mdash; ' + intf(t.shown) + ' of ' + intf(t.total) +
        ' detections exported</span>' : '';
    tallyEl.innerHTML = '<b>' + intf(c.real) + '</b> real · ' + intf(c.candidate) +
      ' candidate · ' + intf(c.bogus) + ' bogus · ' + intf(c.unevaluated) +
      ' not evaluated' + trunc;
  }

  function renderList() {
    var vis = visible();
    if (!vis.length) {
      listEl.innerHTML = '<div class="cd-empty">' + (rows.length
        ? 'Nothing in the categories you have ticked. This epoch has ' +
          intf(rows.length) + ' detections in total.'
        : 'No detections exported for this epoch.') + '</div>';
      moreBtn.hidden = true;
      return;
    }
    var slice = vis.slice(0, shown);
    listEl.innerHTML = slice.map(rowHtml).join('');
    moreBtn.hidden = vis.length <= shown;
    if (!moreBtn.hidden) {
      moreBtn.textContent = 'Show ' + Math.min(PAGE, vis.length - shown) +
        ' more (' + intf(vis.length - shown) + ' left)';
    }
    var byUid = {};
    vis.forEach(function (d) { byUid[d.det_uid || d.row_id] = d; });
    listEl.querySelectorAll('.cd-row').forEach(function (el) {
      el.addEventListener('click', function () {
        var d = byUid[el.getAttribute('data-uid')];
        if (d) open(d, el);
      });
    });
  }

  function open(d, el) {
    listEl.querySelectorAll('.cd-row.on').forEach(function (o) { o.classList.remove('on'); });
    if (el) el.classList.add('on');

    /* Fly the sky to it as well as opening the drawer. Reading a cutout without
       being able to find the thing on the frame is only half the answer, and the
       viewer's own FoV is the natural place to see it in context.

       Recenter ALWAYS, zoom only when the view is too wide to find a point source
       in (`getFov()` returns DEGREES — a whole ZTF quadrant is ~0.9 deg and one
       cutout is 63 px ~ 0.017 deg). Browsing a list should not keep yanking the
       zoom the reader chose; it should only rescue them from a view where the
       source would be a single pixel. */
    var A = window.__aladin;
    if (A && Number.isFinite(d.ra) && Number.isFinite(d.dec)) {
      try {
        A.gotoRaDec(d.ra, d.dec);
        if (typeof A.getFov === 'function' && A.getFov()[0] > 0.35) A.setFoV(0.15);
      } catch (_) { /* the view is not ready yet; the drawer still opens */ }
    }

    window.dispatchEvent(new CustomEvent('ztf:detection-click', {
      detail: {
        row_id: d.row_id, ra: d.ra, dec: d.dec, snr: d.snr, sign: d.sign,
        final_verdict: d.final_verdict, braai_pass: d.braai_pass,
        braai_p_real: d.braai_p_real, thumb: d.thumb,
        thumb_channels: d.thumb_channels, category: d.category,
        detection: d,
        exposure: meta && meta.exposure
          ? { id: meta.exposure.id, key: meta.exposure.key, ut_date: meta.exposure.ut_date }
          : null,
      },
    }));
  }

  /* ──────────────────────────────────────────────────────────── epoch ─── */
  function onEpoch(ev) {
    meta = ev.detail || {};
    var ex = meta.exposure || {};
    rows = (ex.detections || []).slice().sort(function (a, b) {
      var ta = badge(a).tier, tb = badge(b).tier;
      if (ta !== tb) return ta - tb;                       // real, candidate, bogus, rest
      return (b.snr || 0) - (a.snr || 0);                  // then brightest first
    });
    shown = PAGE;
    if (!host) return;
    headEl.textContent = (meta.count > 1)
      ? '  ·  epoch ' + (meta.index + 1) + '/' + meta.count +
        (meta.ut_date ? '  ·  ' + meta.ut_date : '')
      : (meta.ut_date ? '  ·  ' + meta.ut_date : '');
    renderTally();
    renderList();
  }

  /* ───────────────────────────────────────────────────────────── boot ─── */
  function boot() {
    injectCss();
    build();
    mountButton();
    var again = window.setInterval(mountButton, 400);      // the toolbar may boot later
    window.setTimeout(function () { window.clearInterval(again); }, 8000);

    /* Open on a first visit. The viewer's whole subject is what this epoch's
       difference image contains, and a reader who arrives to a bare sky has no way
       to know the list exists — the first version of this page shipped with the
       detections reachable only by finding and clicking a 20px reticle. Once the
       reader closes it, that choice is remembered.

       NOT on a phone. There the panel is a bottom sheet covering half the
       screen, and opening it by default means the first thing a reader sees of
       a sky viewer is a list with no sky. The `detections ···` button is the
       first control in the toolbar for exactly this reason, so the list is one
       tap away rather than hidden. An explicit stored choice still wins in
       both directions. */
    var wasOpen = null;
    try { wasOpen = window.localStorage.getItem(LS_OPEN); } catch (_) {}
    var narrow = !!(window.matchMedia && window.matchMedia('(max-width: 700px)').matches);
    setOpen(wasOpen === null ? !narrow : wasOpen !== '0');

    window.addEventListener('ztf:cell-epoch', onEpoch);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
