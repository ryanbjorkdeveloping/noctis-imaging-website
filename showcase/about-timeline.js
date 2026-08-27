/* ═══════════════════════════════════════════════════════════════════════════
   NOCTIS ARRAY — build-log timeline
   ---------------------------------------------------------------------------
   Renders the REAL project's build history into <div id="about-timeline">.
   Unlike the rest of the NOCTIS ARRAY design skin, about.html and this
   component describe the actual astronomical_image_ai_detection pipeline —
   see CLAUDE.md at the project root for the full technical record each
   entry below is a condensed version of.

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
   the number of ticks around the ring is how many of the six pipeline stages
   were working by that entry. Entry one has none — it is a bare reticle,
   because at that point there was raw data and no pipeline yet. The final
   entry wears a full six-tick ring. The same figure is repeated as text in
   each entry's meta row, so nothing lives only in the graphic.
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
     `tubes` drives the marker glyph (repurposed here as "stages complete").
     `accent` picks a token: cy / am / vi / gr. `datetime` is left unset
     where the exact date isn't on record — buildItem() skips the <time>
     datetime attribute rather than guess one.
     ═════════════════════════════════════════════════════════════════════ */
  var ENTRIES = [
    {
      year: "01",
      month: "ALIGN",
      tag: "01 — ALIGNMENT",
      accent: "vi",
      tubes: 1,
      title: "The pixels wouldn't stay still.",
      body:
        "Raw ZTF epochs of the same field don't land on identical pixels — a small pointing " +
        "drift is enough to make a star that never moved look like it did. Fixed by reprojecting " +
        "every epoch onto one shared WCS grid, verified by subtracting two aligned frames and " +
        "watching the stars cancel to flat gray with no dipoles.",
      meta: [["Stage", "01 / 06"], ["Method", "WCS reproject"]]
    },
    {
      year: "02",
      month: "DIFF",
      tag: "02 — SUBTRACTION",
      accent: "am",
      tubes: 2,
      title: "Naive subtraction wasn't enough.",
      body:
        "Candidate minus reference, with no matching, left a dipole at every star. PSF and " +
        "photometric matching (ois, then ZOGY) closed most of the gap, and the result was " +
        "checked against ZTF's own official difference image for the same exposure — same " +
        "residual, same spot on the frame.",
      meta: [["Stage", "02 / 06"], ["Validated vs", "ZTF's own diff"]]
    },
    {
      year: "03",
      month: "DETECT",
      tag: "03 — DETECTION",
      accent: "cy",
      tubes: 3,
      title: "Detect everything, judge nothing yet.",
      body:
        "Segmentation over the difference image at a deliberately loose 3σ threshold — a missed " +
        "real object is permanent, a false one is cheap to filter later. Produces a catalog plus " +
        "a sci/ref/diff cutout per candidate, format-checked against ZTF's own 63×63 alert stamps.",
      meta: [["Stage", "03 / 06"], ["Threshold", "3σ, on purpose"]]
    },
    {
      year: "04",
      month: "CLASSIFY",
      tag: "04 — CLASSIFICATION",
      accent: "vi",
      tubes: 4,
      title: "Most detections are noise. Say so.",
      body:
        "A pretrained CNN (braai) gates real from bogus — 0.957 recall on ZTF's own clean " +
        "reference stamps, only ~0.05 on this project's shallower own reference, a gap traced to " +
        "a registration dipole rather than a broken model. Type classification (variable star, " +
        "AGN, supernova, asteroid) layers on top via ALeRCE plus a locally-run backup CNN.",
      meta: [["Stage", "04 / 06"], ["braai recall (native)", "0.957"]]
    },
    {
      year: "05",
      month: "LINK",
      tag: "05 — MOTION",
      accent: "am",
      tubes: 5,
      title: "A fast asteroid is a streak, not a dot.",
      body:
        "A second, parallel cascade (DeepStreaks) flags streak candidates and separates fast " +
        "asteroids from satellites; a custom cross-field linker fuses same-night detections into " +
        "one track with a measured rate. Blind-recovered the real near-Earth asteroid 2019 BE5 " +
        "across two ZTF fields with no ephemeris fed into detection.",
      meta: [["Stage", "05 / 06"], ["Recovered", "2019 BE5, blind"]]
    },
    {
      year: "06",
      month: "SURVEY",
      datetime: "2026-08",
      tag: "06 — SURVEY + UI",
      accent: "gr",
      tubes: 6,
      live: true,
      title: "From one field to a resumable, browsable survey.",
      body:
        "The pipeline was pulled out of a single notebook into a callable library, wrapped in a " +
        "resumable harvester that can be pointed at any night or region, backed by a results " +
        "store, and exported as the difference viewer, survey map, and per-cell aligned-image " +
        "stacks linked from the nav above.",
      meta: [["Stage", "06 / 06"], ["Built with", "Claude Code"]]
    }
  ];

  var HEAD_LABEL = "Build log — six stages, one pipeline";
  var LEGEND_TEXT = "Ring ticks = pipeline stages complete";
  var FOOT_TEXT = "Log ends · six stages built · survey + UI live";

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
    if (entry.datetime) time.setAttribute("datetime", entry.datetime);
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
