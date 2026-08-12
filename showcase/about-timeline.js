/* ═══════════════════════════════════════════════════════════════════════════
   NOCTIS ARRAY — build-log timeline
   ---------------------------------------------------------------------------
   Renders the array's construction history into <div id="about-timeline">.

   Self-sufficient, like ui/panel.js: it injects its own stylesheet (resolved
   from THIS script's own src, not the document base), builds all of its DOM,
   and registers its own observers. The page only has to provide the mount
   point and a plain <script src> at the end of <body>.

   Contract:
     · mount point is #about-timeline — if it is absent we return silently
     · every class is prefixed `ntl-` so nothing can collide with the page
     · all colour comes from the page's design tokens (--ink, --cy, --am …)
       so the night/plate theme swap is free and needs no JS

   The marker glyph beside each entry is procedural and carries information:
   the number of ticks around the ring is the number of tubes on the mount at
   that moment. Entry one has none — it is a bare reticle, because at that
   point the observatory was a set of seeing monitors on a ridge. The final
   entries wear a full eighteen-tick crown. The same figure is repeated as
   text in each entry's meta row, so nothing lives only in the graphic.
   ═══════════════════════════════════════════════════════════════════════════ */

(function () {
  "use strict";

  /* Guard: a double <script> include must be harmless. */
  if (window.__aboutTimelineBooted) return;
  window.__aboutTimelineBooted = true;

  /* Captured at parse time — document.currentScript is null once we are
     inside a DOMContentLoaded callback. */
  var SELF = document.currentScript || null;

  var MOUNT_ID = "about-timeline";
  var CSS_FILE = "about-timeline.css";

  /* ═════════════════════════════════════════════════════════════════════
     THE DATA — edit here. Everything below is generated from this array.
     `tubes` drives the marker glyph. `accent` picks a token: cy / am / vi / gr.
     ═════════════════════════════════════════════════════════════════════ */
  var ENTRIES = [
    {
      year: "2026",
      month: "APR",
      datetime: "2026-04",
      tag: "01 — SITE",
      accent: "vi",
      tubes: 0,
      title: "Two winters spent measuring nothing.",
      body:
        "Seventeen ridges across the Atacama carried seeing monitors for twenty-six months and " +
        "were otherwise ignored. Tácana won on the least romantic number in the dossier — not " +
        "the darkest sky, but the most boring one.",
      meta: [["Tubes", "00 / 18"], ["Median seeing", "1.28″"]]
    },
    {
      year: "2027",
      month: "FEB",
      datetime: "2027-02",
      tag: "02 — FIRST LIGHT",
      accent: "am",
      tubes: 1,
      title: "One tube on a mount built for eighteen.",
      body:
        "First light was a thirty-second frame of a field chosen because nothing in it ever " +
        "happens. It came back with 203 411 sources and a hairline tilt in the focal plane that " +
        "cost us the rest of the month.",
      meta: [["Tubes", "01 / 18"], ["First field", "N–0468"]]
    },
    {
      year: "2028",
      month: "SEP",
      datetime: "2028-09",
      tag: "03 — SUBTRACTION",
      accent: "cy",
      tubes: 6,
      title: "The static sky finally cancelled.",
      body:
        "Two years of pointing at a boring field paid for itself in one night: the reference " +
        "stack crossed two hundred epochs and the subtraction went flat. Two hundred million " +
        "stars vanished at once, leaving forty-one thousand residuals — almost all of them garbage.",
      meta: [["Tubes", "06 / 18"], ["Reference depth", "214 epochs"]]
    },
    {
      year: "2029",
      month: "NOV",
      datetime: "2029-11",
      tag: "04 — CASCADE",
      accent: "vi",
      tubes: 12,
      title: "Forty thousand residuals is not a feed. It is a staffing problem.",
      body:
        "Three gates went in behind the subtraction — real or bogus, keep or ditch, short or " +
        "long — each permitted to be wrong in only one direction. The nightly human queue fell " +
        "from forty thousand to about ninety.",
      meta: [["Tubes", "12 / 18"], ["Queue / night", "~90"]]
    },
    {
      year: "2030",
      month: "JUN",
      datetime: "2030-06",
      tag: "05 — FULL ARRAY",
      accent: "am",
      tubes: 18,
      title: "Eighteen of eighteen, co-pointed.",
      body:
        "The last six tubes went up in a single shutdown. Aligning eighteen optical trains onto " +
        "one shared pixel grid took four months longer than bolting them to the platform, which " +
        "surprised nobody who had done it before.",
      meta: [["Tubes", "18 / 18"], ["Field of view", "94 deg²"]]
    },
    {
      year: "2031",
      month: "JAN",
      datetime: "2031-01",
      tag: "06 — OPEN STREAM",
      accent: "gr",
      tubes: 18,
      live: true,
      title: "The stream went public, with no embargo.",
      body:
        "Every alert leaves the building the moment it clears the cascade — no proprietary " +
        "period, no internal look first, median latency 9.4 seconds. We are routinely scooped " +
        "on our own data, which is the intended behaviour.",
      meta: [["Tubes", "18 / 18"], ["Alert latency", "9.4 s"]]
    }
  ];

  var HEAD_LABEL = "Build log — 2026 → 2031";
  var LEGEND_TEXT = "Ring ticks = tubes on the mount";
  var FOOT_TEXT = "Log ends · survey epoch 2031.4 · 18 of 18 tubes · nominal";

  /* ═════════════════════════════════════════════════════════════════════
     Helpers
     ═════════════════════════════════════════════════════════════════════ */
  var SVGNS = "http://www.w3.org/2000/svg";

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  function svg(tag, attrs) {
    var n = document.createElementNS(SVGNS, tag);
    for (var k in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, k)) n.setAttribute(k, attrs[k]);
    }
    return n;
  }

  function reducedMotion() {
    try {
      return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    } catch (e) {
      return false;
    }
  }

  /* Resolve about-timeline.css against this script's own URL so the component
     works whether it is loaded from showcase/, from a harness, or over file://. */
  function injectCss() {
    var href = CSS_FILE;
    var src = SELF && SELF.src ? SELF.src : null;

    if (!src) {
      var scripts = document.getElementsByTagName("script");
      for (var i = scripts.length - 1; i >= 0; i--) {
        if (scripts[i].src && /about-timeline\.js(\?|#|$)/.test(scripts[i].src)) {
          src = scripts[i].src;
          break;
        }
      }
    }
    if (src) href = src.replace(/about-timeline\.js(\?[^#]*)?(#.*)?$/, CSS_FILE);

    /* Don't double-inject if the page happened to add a <link> anyway. */
    var links = document.getElementsByTagName("link");
    for (var j = 0; j < links.length; j++) {
      if (links[j].rel === "stylesheet" && links[j].href === href) return;
    }

    var link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = href;
    (document.head || document.documentElement).appendChild(link);
  }

  /* ═════════════════════════════════════════════════════════════════════
     The marker glyph — a ring with one radial tick per tube on the mount.
     Zero tubes draws a bare four-point reticle instead: a surveyed site
     with no instrument on it yet.
     ═════════════════════════════════════════════════════════════════════ */
  function buildMarker(tubes, isStatic) {
    var CX = 22, CY = 22, R = 11, IN = R + 2, OUT = R + 5.6;

    var s = svg("svg", {
      viewBox: "0 0 44 44",
      "aria-hidden": "true",
      focusable: "false"
    });
    s.setAttribute("class", "ntl-mark" + (isStatic ? " ntl-mark-static" : ""));

    s.appendChild(svg("circle", { cx: CX, cy: CY, r: OUT + 2.4, class: "ntl-halo" }));

    /* rotate so the dash-draw starts at 12 o'clock */
    s.appendChild(
      svg("circle", { cx: CX, cy: CY, r: R, class: "ntl-ring", transform: "rotate(-90 22 22)" })
    );

    var i, a, t;
    if (tubes > 0) {
      for (i = 0; i < tubes; i++) {
        a = ((-90 + (i * 360) / tubes) * Math.PI) / 180;
        t = svg("line", {
          x1: (CX + Math.cos(a) * IN).toFixed(2),
          y1: (CY + Math.sin(a) * IN).toFixed(2),
          x2: (CX + Math.cos(a) * OUT).toFixed(2),
          y2: (CY + Math.sin(a) * OUT).toFixed(2),
          class: "ntl-tick"
        });
        t.style.setProperty("--i", String(i));
        s.appendChild(t);
      }
    } else {
      var CARD = [[0, -1], [1, 0], [0, 1], [-1, 0]];
      for (i = 0; i < CARD.length; i++) {
        t = svg("line", {
          x1: CX + CARD[i][0] * IN,
          y1: CY + CARD[i][1] * IN,
          x2: CX + CARD[i][0] * OUT,
          y2: CY + CARD[i][1] * OUT,
          class: "ntl-tick ntl-tick-idle"
        });
        t.style.setProperty("--i", String(i));
        s.appendChild(t);
      }
    }

    s.appendChild(svg("circle", { cx: CX, cy: CY, r: 2.5, class: "ntl-core" }));
    return s;
  }

  /* ═════════════════════════════════════════════════════════════════════
     DOM construction
     ═════════════════════════════════════════════════════════════════════ */
  function buildHead() {
    var head = el("div", "ntl-head");

    var left = el("div", "ntl-htag");
    left.appendChild(el("i", "ntl-hbar"));
    left.appendChild(el("span", null, HEAD_LABEL));

    var legend = el("div", "ntl-legend");
    legend.appendChild(buildMarker(6, true));
    legend.appendChild(el("span", null, LEGEND_TEXT));

    head.appendChild(left);
    head.appendChild(legend);
    return head;
  }

  function buildMeta(pairs) {
    var dl = el("dl", "ntl-kv");
    for (var i = 0; i < pairs.length; i++) {
      var cell = el("div", "ntl-kv-cell");
      cell.appendChild(el("dt", null, pairs[i][0]));
      cell.appendChild(el("dd", null, pairs[i][1]));
      dl.appendChild(cell);
    }
    return dl;
  }

  function buildItem(entry, index) {
    var li = el("li", "ntl-item ntl-a-" + (entry.accent || "cy") + (entry.live ? " ntl-live" : ""));
    li.style.setProperty("--n", String(index));

    /* — year column — */
    var yearWrap = el("div", "ntl-year");
    var time = el("time", "ntl-y", entry.year);
    time.setAttribute("datetime", entry.datetime);
    yearWrap.appendChild(time);
    yearWrap.appendChild(el("span", "ntl-m", entry.month));

    /* — rail column: marker + the spine segment that draws itself — */
    var rail = el("div", "ntl-rail");
    rail.setAttribute("aria-hidden", "true");
    rail.appendChild(buildMarker(entry.tubes, false));
    rail.appendChild(el("i", "ntl-spine"));

    /* — content column: prose left, spec block right (they stack narrow) — */
    var body = el("div", "ntl-body");
    body.appendChild(el("i", "ntl-rule"));

    var cols = el("div", "ntl-cols");
    var main = el("div", "ntl-main");
    main.appendChild(el("span", "ntl-tag", entry.tag));
    main.appendChild(el("h3", "ntl-title", entry.title));
    main.appendChild(el("p", "ntl-copy", entry.body));

    var side = el("div", "ntl-side");
    side.appendChild(buildMeta(entry.meta || []));

    cols.appendChild(main);
    cols.appendChild(side);
    body.appendChild(cols);

    li.appendChild(yearWrap);
    li.appendChild(rail);
    li.appendChild(body);
    return li;
  }

  function buildFoot() {
    var foot = el("div", "ntl-foot");
    foot.appendChild(el("i", "ntl-footrule"));
    var line = el("span", "ntl-footline");
    line.appendChild(el("i", "ntl-dot"));
    line.appendChild(el("span", null, FOOT_TEXT));
    foot.appendChild(line);
    return foot;
  }

  /* ═════════════════════════════════════════════════════════════════════
     Reveal — IntersectionObserver, with the two fallbacks the homepage
     also needs: (a) elements jumped past by an anchor / restored scroll
     never intersect, so sweep anything now above the viewport; (b) no IO
     support at all means show everything.
     ═════════════════════════════════════════════════════════════════════ */
  function reveal(items) {
    var pending = [];
    var i;

    function show(node) {
      node.classList.add("is-in");
    }

    if (reducedMotion() || typeof IntersectionObserver !== "function") {
      for (i = 0; i < items.length; i++) show(items[i]);
      return;
    }

    for (i = 0; i < items.length; i++) pending.push(items[i]);

    var io = new IntersectionObserver(
      function (entries) {
        for (var k = 0; k < entries.length; k++) {
          if (!entries[k].isIntersecting) continue;
          show(entries[k].target);
          io.unobserve(entries[k].target);
          var at = pending.indexOf(entries[k].target);
          if (at !== -1) pending.splice(at, 1);
        }
      },
      /* threshold stays tiny — a tall entry on a short viewport would never
         reach a larger ratio */
      { threshold: 0.02, rootMargin: "0px 0px -6% 0px" }
    );

    for (i = 0; i < items.length; i++) io.observe(items[i]);

    /* Sweep for anything that was carried above the fold without ever
       intersecting (anchor jump, browser find, restored scroll position). */
    var t = 0;
    function sweep() {
      for (var k = pending.length - 1; k >= 0; k--) {
        var r = pending[k].getBoundingClientRect();
        if (r.bottom < 0 || r.top < window.innerHeight * 0.98) {
          show(pending[k]);
          io.unobserve(pending[k]);
          pending.splice(k, 1);
        }
      }
      if (!pending.length) window.removeEventListener("scroll", onScroll);
    }
    function onScroll() {
      clearTimeout(t);
      t = setTimeout(sweep, 90);
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    /* and once after layout settles, for a deep-linked load */
    setTimeout(sweep, 220);
  }

  /* ═════════════════════════════════════════════════════════════════════
     Boot
     ═════════════════════════════════════════════════════════════════════ */
  function boot() {
    var mount = document.getElementById(MOUNT_ID);
    if (!mount) return; /* silently — the page may not include this component */

    injectCss();

    var root = el("div", "ntl");
    root.appendChild(buildHead());

    var list = el("ol", "ntl-list");
    for (var i = 0; i < ENTRIES.length; i++) list.appendChild(buildItem(ENTRIES[i], i));
    root.appendChild(list);

    root.appendChild(buildFoot());

    mount.textContent = "";
    mount.appendChild(root);

    reveal(list.querySelectorAll(".ntl-item"));
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
