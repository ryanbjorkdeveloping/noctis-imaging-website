/* ═══════════════════════════════════════════════════════════════════════════
 * ONE CELL'S DIFFERENCE VIEWER — ui/cell-viewer.html
 * ---------------------------------------------------------------------------
 * The stack-viewer rendering that used to live embedded on cell.html (mixed
 * in with identity/timeline/detections), moved to its own dedicated page —
 * opened in a new tab, nothing else on it. Same real per-cell data (this
 * cell's own deep reference co-add + its own official difference images per
 * epoch — see build_cell_stacks.py), just given the full page instead of a
 * panel squeezed next to other information.
 *
 * Reads ?key=<cell_key> from the URL, same as cell.html.
 * ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  "use strict";
  if (window.__ztfCellViewerBooted) return;
  window.__ztfCellViewerBooted = true;

  var BASE = (window.__ztfDataBase || "") + "data/survey/";
  var VIEW_URL = BASE + "views/cells.json";
  var STACK_URL = function (k) { return BASE + "cells/" + k + "/manifest.json"; };
  var STACK_DIR = function (k) { return BASE + "cells/" + k + "/"; };
  var STACK_INDEX_URL = BASE + "cells/index.json";
  var LS_THEME = "ztf-survey-theme";
  /* Touch vs mouse decides how the detection markers work — see showMarks(). */
  var COARSE = !!(window.matchMedia && window.matchMedia("(pointer: coarse)").matches);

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

  var FILTER_NAME = { 1: "g-band", 2: "r-band", 3: "i-band" };
  function filterLabel(fid) {
    var n = Number(fid);
    return FILTER_NAME[n] || ("filter " + fid);
  }

  function jdToDate(jd) { return new Date((jd - 2440587.5) * 86400000); }
  function fmtTimeOfDay(jd) {
    var d = jdToDate(jd);
    return String(d.getUTCHours()).padStart(2, "0") + ":" +
           String(d.getUTCMinutes()).padStart(2, "0") + " UTC";
  }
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

  var ROUTE_TEXT = {
    SHORT_NEA_CANDIDATE: "fast-mover candidate",
    LONG_SATELLITE: "satellite streak",
    COSMIC_RAY: "cosmic ray",
    BOGUS: "rejected by the streak cascade"
  };

  /* ═══════════════════════════════════════════════════════ page chrome ══ */
  function bootChrome() {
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
        applyTheme(root.dataset.theme === "night" ? "plate" : "night");
      });
    }

    var nav = $("nav");
    function onScroll() { if (nav) nav.classList.toggle("stuck", window.scrollY > 60); }
    addEventListener("scroll", onScroll, { passive: true });
    onScroll();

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

  function fetchJSON(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    });
  }

  function keyFromURL() {
    var q = new URLSearchParams(location.search);
    return q.get("key");
  }

  function notFound(key) {
    var root = $("viewerRoot");
    if (!root) return;
    root.innerHTML = "";
    root.appendChild(el("div", "empty",
      "<h3>" + (key ? "No cell called “" + esc(key) + "”" : "No cell specified") + "</h3>" +
      "<p><a class=\"back\" href=\"cells.html\" style=\"display:inline-flex\">" +
      "&larr;&nbsp;&nbsp;back to all sky cells</a></p>"));
  }

  /* ═══════════════════════════════════════════════════════ the viewer ══ */
  function render(cell) {
    var friendlyName = "ZTF Field " + cell.field + " — " + filterLabel(cell.fid);
    document.title = friendlyName + " — Cell difference viewer — NOCTIS";

    var back = $("backToCell");
    if (back) back.href = "cell.html?key=" + encodeURIComponent(cell.cell_key);

    var tag = $("viewerTag");
    if (tag) tag.textContent = friendlyName + " · ccd " + cell.ccdid + ", q" + cell.qid +
      " · internal id " + cell.cell_key;

    var title = $("viewerTitle");
    if (title) title.textContent = "This cell's difference viewer";

    var lede = $("viewerLede");
    if (lede) lede.innerHTML =
      "Built from this cell's OWN ZTF products, not a shared demo: the static sky is its real " +
      "deep reference co-add, and " + (cell.n_epochs > 1
        ? "each visit's overlay is its real official difference image — " + cell.n_epochs +
          " visits over " + esc(fmtSpan(cell.span_hours)) + ", blinkable below."
        : "the overlay is its one real official difference image — only one visit is on file " +
          "for this cell, so there's nothing to blink it against yet.") +
      " <strong>NOT a discovery feed.</strong>";

    renderStack(cell);
  }

  function renderStack(cell) {
    var host = $("viewerRoot");
    if (!host) return;
    host.innerHTML = "";

    if ((cell.n_epochs || 0) < 1) {
      host.appendChild(el("div", "hint", "No difference image on file for this cell yet."));
      return;
    }

    var status = el("div", "hint", "Loading the image stack…");
    host.appendChild(status);

    fetchJSON(STACK_URL(cell.cell_key)).then(function (man) {
      host.innerHTML = "";
      mountStack(host, cell, man);
    })["catch"](function () {
      return fetchJSON(STACK_INDEX_URL)["catch"](function () { return null; }).then(function (idx) {
        var why = null;
        (((idx || {}).skipped) || []).forEach(function (s) {
          if (s.cell_key === cell.cell_key) why = s.reason;
        });
        host.innerHTML = "";
        host.appendChild(el("div", "hint", why
          ? "No image stack for this cell — " + esc(why) + "."
          : "No baked image stack for this cell yet. The pictures are a separate " +
            "build step from the catalog: <code>.venv/bin/python ui/build_cell_stacks.py</code>."));
      });
    });
  }

  function mountStack(host, cell, man) {
    var W = man.grid.width, H = man.grid.height;
    var dir = STACK_DIR(cell.cell_key);
    var epochs = man.epochs || [];

    var view = el("div", "stk-view", null);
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

    epochs.forEach(function (e) { var i = new Image(); i.src = dir + e.image; });

    var S = { i: 0, scale: 1, tx: 0, ty: 0, playing: false, timer: null, showMarks: true };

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
        /* A marker is a 16px ring drawn at a detection's own pixel, and a
           frame carries ~150 of them. On a MOUSE it is a hover target and a
           <button> is right. On a FINGER it cannot be one: a 16px ring is far
           under the 44px minimum, and growing 150 rings to 44px would make
           every one of them overlap its neighbours — the tap would land on
           whichever ring happened to paint last, not the one aimed at. So on
           a coarse pointer the rings become inert marks and the FRAME takes
           the tap, resolving it to the nearest detection (see onTap). Same
           information, a target a thumb can actually hit. */
        var m = el(COARSE ? "span" : "button", cls, null);
        if (!COARSE) m.type = "button";
        m.setAttribute("data-x", k.x);
        m.setAttribute("data-y", k.y);
        m.setAttribute("aria-label", k.row_id);
        m.__k = k;
        if (!COARSE) {
          m.addEventListener("mouseenter", function () { showTip(k, m); });
          m.addEventListener("mouseleave", hideTip);
          m.addEventListener("focus", function () { showTip(k, m); });
          m.addEventListener("blur", hideTip);
        }
        marks.appendChild(m);
      });
      placeMarks();
    }

    /* Tap-to-identify: the nearest marker within a thumb's radius of where the
       finger landed. Only bound on coarse pointers — a mouse still hovers. */
    function onTap(e) {
      var r = view.getBoundingClientRect();
      var px = e.clientX - r.left, py = e.clientY - r.top;
      var best = null, bestD = 44 * 44;      // one finger-width, squared
      var kids = marks.children;
      for (var i = 0; i < kids.length; i++) {
        var m = kids[i];
        var dx = parseFloat(m.style.left) - px, dy = parseFloat(m.style.top) - py;
        var d = dx * dx + dy * dy;
        if (d < bestD) { bestD = d; best = m; }
      }
      if (best && best.__k) showTip(best.__k, best); else hideTip();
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

    function setEpoch(i) {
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
    }

    function play(on) {
      S.playing = on;
      playBtn.textContent = on ? "❚❚  pause" : "▶  blink";
      playBtn.setAttribute("aria-pressed", String(on));
      if (S.timer) { clearInterval(S.timer); S.timer = null; }
      if (on) S.timer = setInterval(function () { setEpoch(S.i + 1); }, 700);
    }

    var bar = el("div", "stk-bar", null);
    var label = el("div", "stk-label", null);

    var prev = el("button", "stk-b", "◀");
    prev.type = "button"; prev.title = "previous visit";
    prev.addEventListener("click", function () { play(false); setEpoch(S.i - 1); });

    var playBtn = el("button", "stk-b stk-play", "▶  blink");
    playBtn.type = "button";
    playBtn.addEventListener("click", function () { play(!S.playing); });

    var next = el("button", "stk-b", "▶");
    next.type = "button"; next.title = "next visit";
    next.addEventListener("click", function () { play(false); setEpoch(S.i + 1); });

    var slider = el("input", "stk-range", null);
    slider.type = "range"; slider.min = "0"; slider.max = String(epochs.length - 1);
    slider.step = "1"; slider.value = "0";
    slider.setAttribute("aria-label", "visit");
    slider.addEventListener("input", function () { play(false); setEpoch(Number(slider.value)); });

    if (epochs.length > 1) {
      bar.appendChild(prev); bar.appendChild(playBtn); bar.appendChild(next);
      bar.appendChild(slider);
    }
    bar.appendChild(label);
    host.appendChild(bar);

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

    var lg = el("div", "stk-legend", null);
    lg.innerHTML =
      '<span class="stk-key"><i class="sw pos"></i>brightened / appeared</span>' +
      '<span class="stk-key"><i class="sw neg"></i>faded</span>' +
      '<span class="stk-key"><i class="sw base"></i>deep sky (unchanged)</span>' +
      '<span class="stk-key"><i class="sw mk"></i>catalogued detection</span>';
    host.appendChild(lg);

    var sd = man.sky_display, dd = man.display;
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

    view.addEventListener("wheel", function (e) {
      e.preventDefault();
      var r = view.getBoundingClientRect();
      var cx = e.clientX - r.left, cy = e.clientY - r.top;
      var min = (view.clientWidth || W) / W;
      var s2 = Math.min(8, Math.max(min, S.scale * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
      S.tx = cx - (cx - S.tx) * (s2 / S.scale);
      S.ty = cy - (cy - S.ty) * (s2 / S.scale);
      S.scale = s2;
      layout();
    }, { passive: false });

    var drag = null;
    view.addEventListener("pointerdown", function (e) {
      if (e.target.classList.contains("stk-m")) return;
      drag = { x: e.clientX, y: e.clientY, tx: S.tx, ty: S.ty, moved: false };
      view.setPointerCapture(e.pointerId);
      view.classList.add("grabbing");
    });
    view.addEventListener("pointermove", function (e) {
      if (!drag) return;
      if (Math.abs(e.clientX - drag.x) > 6 || Math.abs(e.clientY - drag.y) > 6) drag.moved = true;
      S.tx = drag.tx + (e.clientX - drag.x);
      S.ty = drag.ty + (e.clientY - drag.y);
      layout();
    });
    function endDrag() { drag = null; view.classList.remove("grabbing"); }
    view.addEventListener("pointerup", function (e) {
      /* A tap that did not pan is an identify gesture, not a drag. */
      if (COARSE && drag && !drag.moved) onTap(e);
      endDrag();
    });
    view.addEventListener("pointercancel", endDrag);

    window.addEventListener("resize", fit);

    setEpoch(0);
    fit();
  }

  /* ══════════════════════════════════════════════════════════════ boot ══ */
  function boot() {
    bootChrome();
    var key = keyFromURL();
    if (!key) { notFound(null); return; }

    fetchJSON(VIEW_URL).then(function (doc) {
      var rows = doc.rows || [];
      var cell = null;
      for (var i = 0; i < rows.length; i++) if (rows[i].cell_key === key) { cell = rows[i]; break; }
      if (!cell) { notFound(key); return; }
      render(cell);
    })["catch"](function () { notFound(key); });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
