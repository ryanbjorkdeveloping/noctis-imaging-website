(function () {
  'use strict';

  if (window.__ztfSidebarBooted) return;
  window.__ztfSidebarBooted = true;

  var POLL_MS = 100;
  var POLL_TIMEOUT_MS = 30000;
  var FOV_FLY = 0.05;
  var HONESTY_TEXT = ' detections · NOT a discovery feed';
  var VERDICT_PRIORITY = {
    'VS': 0, 'AGN': 0, 'SN': 0, 'SNIa': 0, 'SNII': 0, 'SNIbc': 0,
    'asteroid': 0, 'star': 0, 'galaxy': 0, 'comet': 0,
    'uncertain': 1,
    'bogus': 2
  };

  function el(tag, cls) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    return n;
  }
  function txt(s) { return document.createTextNode(s == null ? '' : String(s)); }

  function toNum(v) {
    if (v == null || v === '') return NaN;
    var n = Number(v);
    return Number.isFinite(n) ? n : NaN;
  }
  function toBool(v) {
    if (v === true || v === 'True' || v === 'true' || v === 1 || v === '1') return true;
    if (v === false || v === 'False' || v === 'false' || v === 0 || v === '0') return false;
    return null;
  }
  function fmtNum(v, digits) {
    var n = toNum(v);
    if (!Number.isFinite(n)) return '\u2014';
    return n.toFixed(digits);
  }
  function signLabel(s) {
    var n = toNum(s);
    if (Number.isFinite(n)) return n > 0 ? 'positive' : (n < 0 ? 'negative' : 'zero');
    if (s === '+' || s === 'pos' || s === 'positive') return 'positive';
    if (s === '-' || s === 'neg' || s === 'negative') return 'negative';
    return String(s == null ? '' : s);
  }
  function signIsPos(s) {
    var lbl = signLabel(s);
    return lbl === 'positive';
  }
  function verdictPriority(v) {
    if (v == null || v === '') return 3;
    if (Object.prototype.hasOwnProperty.call(VERDICT_PRIORITY, v)) return VERDICT_PRIORITY[v];
    return 3;
  }
  function verdictClass(v) {
    if (v === 'bogus') return 'ztf-sidebar-verdict-bogus';
    if (v === 'uncertain') return 'ztf-sidebar-verdict-uncertain';
    if (v === 'VS' || v === 'AGN' || v === 'SN' || v === 'asteroid' || v === 'star' || v === 'galaxy' || v === 'comet') return 'ztf-sidebar-verdict-real';
    return 'ztf-sidebar-verdict-na';
  }

  function normalizeRow(raw) {
    if (!raw) return null;
    var rid = raw.row_id || raw.rowId;
    if (!rid && raw.stamp_path) {
      rid = String(raw.stamp_path).split('/').pop().replace(/\.npy$/i, '');
    }
    var row = {
      row_id: rid ? String(rid) : '',
      stamp_path: raw.stamp_path != null ? String(raw.stamp_path) : '',
      ra: toNum(raw.ra),
      dec: toNum(raw.dec),
      snr: toNum(raw.snr != null ? raw.snr : raw.SNR),
      elongation: toNum(raw.elongation != null ? raw.elongation : raw.elong),
      orientation: toNum(raw.orientation),
      area: raw.area != null ? raw.area : raw.area_px,
      sign: raw.sign != null ? raw.sign : raw.sign_str,
      final_verdict: raw.final_verdict != null ? String(raw.final_verdict) : '',
      braai_pass: toBool(raw.braai_pass),
      braai_p_real: toNum(raw.braai_p_real),
      type_path: raw.type_path != null ? String(raw.type_path) : ''
    };
    return row;
  }

  function snapshotCatalog() {
    var c = window.__ztfCatalog;
    if (!c) return null;
    if (Array.isArray(c)) {
      var out = [];
      for (var i = 0; i < c.length; i++) {
        var r = normalizeRow(c[i]);
        if (r) out.push(r);
      }
      return out;
    }
    if (c && c.catalog && typeof c.catalog === 'object') {
      var merged = [];
      var catKeys = Object.keys(c.catalog);
      for (var k = 0; k < catKeys.length; k++) {
        var rid = catKeys[k];
        var catRow = c.catalog[rid] || {};
        var verRow = (c.verdicts && c.verdicts[rid]) || {};
        var joined = {};
        for (var f in catRow) joined[f] = catRow[f];
        for (var fv in verRow) joined[fv] = verRow[fv];
        joined.row_id = rid;
        var nr = normalizeRow(joined);
        if (nr) merged.push(nr);
      }
      merged.sort(function (a, b) { return a.row_id < b.row_id ? -1 : (a.row_id > b.row_id ? 1 : 0); });
      return merged;
    }
    return null;
  }

  var overlay, drawer, triggerBtn, headerCount, ul, filterForm, searchInput, snrSlider, snrValue, braaiChk, bogusChk, signSel, sortSel, emptyMsg;
  var allRows = [];
  var state = {
    search: '',
    snrMin: 3,
    braaiOnly: false,
    includeBogus: false,
    sign: 'both',
    sort: 'snr-desc',
    open: false
  };

  function applyStateFromForm() {
    state.search = (searchInput.value || '').toLowerCase();
    state.snrMin = toNum(snrSlider.value);
    if (!Number.isFinite(state.snrMin)) state.snrMin = 3;
    state.braaiOnly = braaiChk.checked;
    state.includeBogus = bogusChk.checked;
    state.sign = signSel.value;
    state.sort = sortSel.value;
    snrValue.textContent = fmtNum(state.snrMin, 1);
    renderRows();
  }

  function passesFilter(row) {
    if (state.search) {
      var hay = (row.row_id + ' ' + row.final_verdict).toLowerCase();
      if (hay.indexOf(state.search) === -1) return false;
    }
    if (Number.isFinite(row.snr) && row.snr < state.snrMin) return false;
    if (state.braaiOnly && row.braai_pass !== true) return false;
    if (!state.includeBogus && row.final_verdict === 'bogus') return false;
    if (state.sign === 'pos' && !signIsPos(row.sign)) return false;
    if (state.sign === 'neg' && signIsPos(row.sign)) return false;
    return true;
  }

  function sortRows(rows) {
    var arr = rows.slice();
    if (state.sort === 'snr-desc') {
      arr.sort(function (a, b) { return (b.snr || 0) - (a.snr || 0); });
    } else if (state.sort === 'elong-desc') {
      arr.sort(function (a, b) { return (b.elongation || 0) - (a.elongation || 0); });
    } else if (state.sort === 'elong-asc') {
      arr.sort(function (a, b) { return (a.elongation || 0) - (b.elongation || 0); });
    } else if (state.sort === 'sign-desc') {
      arr.sort(function (a, b) {
        var aPos = signIsPos(a.sign) ? 1 : 0;
        var bPos = signIsPos(b.sign) ? 1 : 0;
        if (aPos !== bPos) return bPos - aPos;
        return (b.snr || 0) - (a.snr || 0);
      });
    } else if (state.sort === 'verdict') {
      arr.sort(function (a, b) {
        var pa = verdictPriority(a.final_verdict);
        var pb = verdictPriority(b.final_verdict);
        if (pa !== pb) return pa - pb;
        return (b.snr || 0) - (a.snr || 0);
      });
    }
    return arr;
  }

  function renderRows() {
    if (!ul) return;
    while (ul.firstChild) ul.removeChild(ul.firstChild);
    var filtered = [];
    for (var i = 0; i < allRows.length; i++) {
      if (passesFilter(allRows[i])) filtered.push(allRows[i]);
    }
    filtered = sortRows(filtered);
    if (filtered.length === 0) {
      emptyMsg.style.display = 'block';
      var msgTxt = allRows.length === 0
        ? 'No detections available.'
        : 'No rows match the current filters.';
      while (emptyMsg.firstChild) emptyMsg.removeChild(emptyMsg.firstChild);
      emptyMsg.appendChild(txt(msgTxt));
      return;
    }
    emptyMsg.style.display = 'none';
    for (var j = 0; j < filtered.length; j++) {
      ul.appendChild(buildRow(filtered[j]));
    }
  }

  function buildRow(row) {
    var li = el('li', 'ztf-sidebar-row');
    var details = el('details', 'ztf-sidebar-details');
    var summary = el('summary', 'ztf-sidebar-summary');

    var dotSpan = el('span', 'ztf-sidebar-dot');
    dotSpan.style.background = signIsPos(row.sign) ? '#8ce99a' : '#ff6b6b';
    dotSpan.appendChild(txt('\u25CF'));
    summary.appendChild(dotSpan);

    var idSpan = el('span', 'ztf-sidebar-id');
    idSpan.appendChild(txt(row.row_id || '(no id)'));
    idSpan.title = row.row_id || '';
    summary.appendChild(idSpan);

    var snrSpan = el('span', 'ztf-sidebar-snr');
    snrSpan.appendChild(txt('SNR ' + fmtNum(row.snr, 1)));
    summary.appendChild(snrSpan);

    var verdictBadge = el('span', 'ztf-sidebar-verdict ' + verdictClass(row.final_verdict));
    verdictBadge.appendChild(txt(row.final_verdict || '\u2014'));
    summary.appendChild(verdictBadge);

    var braaiSpan = el('span', 'ztf-sidebar-braai');
    if (row.braai_pass === true) {
      braaiSpan.appendChild(txt('\u2713'));
    }
    summary.appendChild(braaiSpan);

    details.appendChild(summary);

    var expanded = el('div', 'ztf-sidebar-expanded');
    var lines = [
      'ra: ' + fmtNum(row.ra, 5) + '    dec: ' + fmtNum(row.dec, 5),
      'elongation: ' + fmtNum(row.elongation, 2) + '    orientation: ' + fmtNum(row.orientation, 1) + '\u00B0',
      'area: ' + (row.area != null ? row.area : '\u2014') + ' px    sign: ' + signLabel(row.sign)
    ];
    for (var i = 0; i < lines.length; i++) {
      var p = el('div', 'ztf-sidebar-meta-line');
      p.appendChild(txt(lines[i]));
      expanded.appendChild(p);
    }
    var flyLink = el('a', 'ztf-sidebar-fly');
    flyLink.href = '#';
    flyLink.appendChild(txt('click to fly there'));
    expanded.appendChild(flyLink);

    details.appendChild(expanded);
    li.appendChild(details);

    summary.addEventListener('click', function (e) {
      e.preventDefault();
      var open = details.hasAttribute('open');
      if (open) {
        details.removeAttribute('open');
      } else {
        details.setAttribute('open', '');
        emitNavigation(row);
      }
    });

    flyLink.addEventListener('click', function (e) {
      e.preventDefault();
      e.stopPropagation();
      if (!details.hasAttribute('open')) details.setAttribute('open', '');
      emitNavigation(row);
    });

    return li;
  }

  function emitNavigation(row) {
    window.dispatchEvent(new CustomEvent('ztf:detection-click', {
      detail: {
        row_id: row.row_id,
        stamp_path: row.stamp_path,
        ra: Number.isFinite(row.ra) ? row.ra : null,
        dec: Number.isFinite(row.dec) ? row.dec : null,
        snr: Number.isFinite(row.snr) ? row.snr : null,
        sign: row.sign,
        final_verdict: row.final_verdict,
        braai_pass: row.braai_pass === true,
        braai_p_real: Number.isFinite(row.braai_p_real) ? row.braai_p_real : null
      }
    }));
    if (Number.isFinite(row.ra) && Number.isFinite(row.dec)) {
      window.dispatchEvent(new CustomEvent('ztf:detection-navigate', {
        detail: {
          ra: row.ra,
          dec: row.dec,
          fov: FOV_FLY,
          row_id: row.row_id
        }
      }));
    }
  }

  function openSidebar() {
    if (!overlay) return;
    try { window.dispatchEvent(new CustomEvent('ztf:ui-open', { detail: { id: 'sidebar' } })); } catch (e) {}
    overlay.classList.add('ztf-sidebar-is-open');
    overlay.style.pointerEvents = 'auto';
    state.open = true;
    if (triggerBtn) triggerBtn.setAttribute('aria-expanded', 'true');
  }
  function closeSidebar() {
    if (!overlay) return;
    overlay.classList.remove('ztf-sidebar-is-open');
    overlay.style.pointerEvents = 'none';
    state.open = false;
    if (triggerBtn) triggerBtn.setAttribute('aria-expanded', 'false');
  }
  function toggleSidebar() { state.open ? closeSidebar() : openSidebar(); }
  window.__ztfSidebarOpen = function () { openSidebar(); };
  // Small public handle so the page's mobile-chrome block can keep exactly one
  // surface open at a time on a phone without reaching into this closure.
  // Announcing the open (rather than being polled) is what lets the bottom
  // sheets close themselves the moment this drawer slides in.
  window.__ztfSidebar = {
    open: openSidebar, close: closeSidebar, toggle: toggleSidebar,
    isOpen: function () { return !!state.open; }
  };

  function buildTrigger() {
    triggerBtn = el('button', 'ztf-sidebar-trigger');
    triggerBtn.type = 'button';
    triggerBtn.setAttribute('aria-label', 'Toggle detections sidebar');
    triggerBtn.setAttribute('aria-expanded', 'false');
    triggerBtn.appendChild(txt('\u2261'));
    triggerBtn.addEventListener('click', function (e) {
      e.preventDefault();
      e.stopPropagation();
      toggleSidebar();
    });
    document.body.appendChild(triggerBtn);
  }

  function buildDrawer() {
    overlay = el('div', 'ztf-sidebar-overlay');
    drawer = el('div', 'ztf-sidebar-drawer');

    var header = el('div', 'ztf-sidebar-header');
    var titleWrap = el('div', 'ztf-sidebar-title-wrap');
    var title = el('div', 'ztf-sidebar-title');
    title.appendChild(txt('Detections'));
    titleWrap.appendChild(title);
    headerCount = el('div', 'ztf-sidebar-honest');
    titleWrap.appendChild(headerCount);
    header.appendChild(titleWrap);

    var closeBtn = el('button', 'ztf-sidebar-close');
    closeBtn.type = 'button';
    closeBtn.setAttribute('aria-label', 'Close detections sidebar');
    closeBtn.appendChild(txt('\u00D7'));
    closeBtn.addEventListener('click', function (e) {
      e.preventDefault();
      e.stopPropagation();
      closeSidebar();
    });
    header.appendChild(closeBtn);
    drawer.appendChild(header);

    filterForm = el('div', 'ztf-sidebar-filters');

    var searchRow = el('div', 'ztf-sidebar-filter-row');
    var searchLabel = el('label', 'ztf-sidebar-filter-label');
    searchLabel.appendChild(txt('Search:'));
    searchInput = el('input', 'ztf-sidebar-search');
    searchInput.type = 'text';
    searchInput.placeholder = 'row_id / verdict';
    searchInput.spellcheck = false;
    searchLabel.appendChild(searchInput);
    searchRow.appendChild(searchLabel);
    filterForm.appendChild(searchRow);

    var snrRow = el('div', 'ztf-sidebar-filter-row');
    var snrLabel = el('label', 'ztf-sidebar-filter-label ztf-sidebar-snr-label');
    var snrText = el('span', null); snrText.appendChild(txt('SNR \u2265 '));
    snrValue = el('span', 'ztf-sidebar-snr-value'); snrValue.appendChild(txt('3.0'));
    snrText.appendChild(snrValue);
    snrLabel.appendChild(snrText);
    snrSlider = el('input', 'ztf-sidebar-slider');
    snrSlider.type = 'range';
    snrSlider.min = '3'; snrSlider.max = '200'; snrSlider.step = '0.5'; snrSlider.value = '3';
    snrLabel.appendChild(snrSlider);
    snrRow.appendChild(snrLabel);
    filterForm.appendChild(snrRow);

    var chkRow = el('div', 'ztf-sidebar-filter-row ztf-sidebar-checks');
    var braaiLabel = el('label', 'ztf-sidebar-check');
    braaiChk = el('input', 'ztf-sidebar-checkbox');
    braaiChk.type = 'checkbox';
    braaiLabel.appendChild(braaiChk);
    braaiLabel.appendChild(txt(' braai_pass only'));
    chkRow.appendChild(braaiLabel);

    var bogusLabel = el('label', 'ztf-sidebar-check');
    bogusChk = el('input', 'ztf-sidebar-checkbox');
    bogusChk.type = 'checkbox';
    bogusLabel.appendChild(bogusChk);
    bogusLabel.appendChild(txt(' include bogus'));
    chkRow.appendChild(bogusLabel);
    filterForm.appendChild(chkRow);

    var selRow = el('div', 'ztf-sidebar-filter-row ztf-sidebar-selects');
    var signLabel = el('label', 'ztf-sidebar-select-label');
    signLabel.appendChild(txt('Sign '));
    signSel = el('select', 'ztf-sidebar-select');
    var signOpts = [['both', 'pos+neg'], ['pos', 'pos'], ['neg', 'neg']];
    for (var si = 0; si < signOpts.length; si++) {
      var o1 = el('option'); o1.value = signOpts[si][0]; o1.appendChild(txt(signOpts[si][1]));
      signSel.appendChild(o1);
    }
    signLabel.appendChild(signSel);
    selRow.appendChild(signLabel);

    var sortLabel = el('label', 'ztf-sidebar-select-label');
    sortLabel.appendChild(txt('Sort '));
    sortSel = el('select', 'ztf-sidebar-select');
    var sortOpts = [
      ['snr-desc', 'SNR \u2193'],
      ['elong-desc', 'elongation \u2193'],
      ['elong-asc', 'elongation \u2191'],
      ['sign-desc', 'sign-desc'],
      ['verdict', 'verdict-priority']
    ];
    for (var so = 0; so < sortOpts.length; so++) {
      var o2 = el('option'); o2.value = sortOpts[so][0]; o2.appendChild(txt(sortOpts[so][1]));
      sortSel.appendChild(o2);
    }
    sortLabel.appendChild(sortSel);
    selRow.appendChild(sortLabel);
    filterForm.appendChild(selRow);

    drawer.appendChild(filterForm);

    var listWrap = el('div', 'ztf-sidebar-list-wrap');
    emptyMsg = el('div', 'ztf-sidebar-empty');
    emptyMsg.style.display = 'none';
    listWrap.appendChild(emptyMsg);
    ul = el('ul', 'ztf-sidebar-list');
    listWrap.appendChild(ul);
    drawer.appendChild(listWrap);

    overlay.appendChild(drawer);
    document.body.appendChild(overlay);

    overlay.addEventListener('click', function (e) {
      if (e.target === overlay) closeSidebar();
    });
    drawer.addEventListener('click', function (e) { e.stopPropagation(); }, true);

    searchInput.addEventListener('input', applyStateFromForm);
    snrSlider.addEventListener('input', applyStateFromForm);
    braaiChk.addEventListener('change', applyStateFromForm);
    bogusChk.addEventListener('change', applyStateFromForm);
    signSel.addEventListener('change', applyStateFromForm);
    sortSel.addEventListener('change', applyStateFromForm);
  }

  function showEmptyCatalogMessage() {
    if (!headerCount) return;
    while (headerCount.firstChild) headerCount.removeChild(headerCount.firstChild);
    headerCount.appendChild(txt('0' + HONESTY_TEXT));
    if (ul) {
      while (ul.firstChild) ul.removeChild(ul.firstChild);
    }
    if (emptyMsg) {
      emptyMsg.style.display = 'block';
      while (emptyMsg.firstChild) emptyMsg.removeChild(emptyMsg.firstChild);
      emptyMsg.appendChild(txt('Catalog unavailable — no detections to display.'));
    }
  }

  function populate(rows) {
    allRows = rows || [];
    if (!headerCount) return;
    while (headerCount.firstChild) headerCount.removeChild(headerCount.firstChild);
    headerCount.appendChild(txt(String(allRows.length) + HONESTY_TEXT));
    applyStateFromForm();
  }

  function waitForCatalog() {
    return new Promise(function (resolve, reject) {
      var deadline = Date.now() + POLL_TIMEOUT_MS;
      function check() {
        var rows = snapshotCatalog();
        if (rows && rows.length > 0) return resolve(rows);
        if (Date.now() > deadline) return reject(new Error('sidebar: catalog never populated'));
        setTimeout(check, POLL_MS);
      }
      check();
    });
  }

  function boot() {
    var link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = 'sidebar.css';
    var scripts = document.getElementsByTagName('script');
    for (var i = scripts.length - 1; i >= 0; i--) {
      var s = scripts[i];
      if (s.src && /sidebar\.js(\?|$)/.test(s.src)) {
        link.href = s.src.replace(/sidebar\.js(\?.*)?$/, 'sidebar.css');
        break;
      }
    }
    document.head.appendChild(link);

    buildTrigger();
    buildDrawer();

    document.addEventListener('keydown', function (e) {
      if (e.key === 'l' || e.key === 'L') {
        var tgt = e.target;
        if (tgt && (tgt.tagName === 'INPUT' || tgt.tagName === 'SELECT' || tgt.tagName === 'TEXTAREA' || tgt.isContentEditable)) return;
        toggleSidebar();
      } else if (e.key === 'Escape' || e.keyCode === 27) {
        if (state.open) closeSidebar();
      }
    });

    waitForCatalog().then(populate).catch(function () {
      showEmptyCatalogMessage();
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
