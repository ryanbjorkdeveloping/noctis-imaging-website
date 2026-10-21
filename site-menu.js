/* ═══════════════════════════════════════════════════════════════════════════
   site-menu.js — the mobile site menu.

   WHY THIS EXISTS. The header's tab ladder used to survive a narrow screen by
   DROPPING tabs: at 980px "Viewer guide" went, at 760px "Overview" and
   "Tutorials", at 700px the whole "Objects" group. On a phone that left three
   tabs, and eleven of the site's destinations -- including every one of the six
   object explainers -- were unreachable from the header at all. Dropping is a
   reasonable way to keep a header from overflowing; it is a bad way to build
   navigation, because what you can reach depends on how wide your phone is.

   So below MENU_MAX the ladder is all-or-nothing: either every tab is shown, or
   none are and this one centred MENU button replaces them, opening a sheet that
   lists EVERY page on the site. Nothing is ever silently unreachable.

   The map below is the single source of truth and is deliberately NOT read from
   the page's own header -- the three standalone tools (survey, and the two
   per-cell viewers) carry only a back button and a local link or two, so
   scraping their headers would give their readers a menu missing most of the
   site. Every page offers the same complete map.

   Paths are written "../showcase/..." and "../ui/..." from BOTH directories:
   showcase/ and ui/ are each one level below the root, so one spelling is
   correct from either -- the same reason site-nav.css keys tabs on data-nav
   rather than on href.

   Styling lives in site-nav.css, which owns the header.
   ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  "use strict";
  if (window.__siteMenuBooted) return;
  window.__siteMenuBooted = true;

  /* Must match the max-width of the .nav-links hide rule in site-nav.css.
     If these two disagree you get either two navigations at once or none. */
  var MENU_MAX = 980;

  var MAP = [
    { title: "Start", links: [
      ["../showcase/index.html",     "Overview",  "The array, the sky it watches, and what the pipeline found"],
      ["../showcase/about.html",     "About",     "What this project is, and what it honestly is not"]
    ]},
    { title: "The pipeline, in order", links: [
      ["../showcase/tutorials.html",              "All tutorials",     "Every stage of the pipeline, explained in order"],
      ["../showcase/tutorial-acquisition.html",   "01 · Acquisition",  "Why survey at all"],
      ["../showcase/tutorial-alignment.html",     "02 · Alignment",    "Lining every exposure up"],
      ["../showcase/tutorial-subtraction.html",   "03 · Subtraction",  "Subtracting the sky away"],
      ["../showcase/tutorial-detection.html",     "04 · Detection",    "Finding and measuring the changes"],
      ["../showcase/tutorial-classification.html","05 · Classification","Real, bogus, and type"],
      ["../showcase/tutorial-motion.html",        "06 · Motion",       "Streaks, cascades, and linking"],
      ["../showcase/tutorial-viewer.html",        "07 · Reading it",   "Reading the viewer"]
    ]},
    { title: "What the pipeline finds", links: [
      ["../showcase/variable-star.html", "Variable stars",          "What a variable star is, and how the pipeline types one"],
      ["../showcase/agn.html",           "Active galactic nuclei",  "What an AGN is, and how the pipeline types one"],
      ["../showcase/supernova.html",     "Supernovae",              "A star that varies exactly once"],
      ["../showcase/asteroid.html",      "Asteroids & fast movers", "Rocks that move — a dot between visits, or a streak inside one"],
      ["../showcase/satellite.html",     "Satellites",              "The long trails we put there ourselves"],
      ["../showcase/artifact.html",      "Cosmic rays & artifacts", "Most of what a difference image finds is not an object"]
    ]},
    { title: "Look at the data", links: [
      ["../ui/survey.html",  "Survey browser",   "Every ZTF exposure processed, and how each was classified"],
      ["../ui/cells.html",   "Sky cells",        "Repeat-visit browser, one row per sky cell"],
      ["../ui/index.html",   "Difference viewer","The full-resolution difference image, layer by layer"],
      ["../ui/guide.html",   "Viewer guide",     "How to use the difference-image viewer"]
    ]}
  ];

  var nav = document.querySelector("header.nav");
  if (!nav) return;

  /* Which entry is the page we are on -- compared on the final path segment,
     because "../ui/cells.html" and "/ui/cells.html" are the same page. */
  var here = location.pathname.replace(/\/+$/, "/index.html").split("/").slice(-2).join("/");

  var btn = document.createElement("button");
  btn.type = "button";
  btn.id = "navMenuBtn";
  btn.className = "nav-menu-btn";
  btn.setAttribute("aria-expanded", "false");
  btn.setAttribute("aria-controls", "siteMenu");
  btn.innerHTML =
    '<span class="nmb-bars" aria-hidden="true"><i></i><i></i><i></i></span>' +
    '<span class="nmb-txt">Menu</span>';

  var sheet = document.createElement("div");
  sheet.id = "siteMenu";
  sheet.className = "site-menu";
  sheet.setAttribute("aria-labelledby", "navMenuBtn");
  sheet.hidden = true;

  var html = '<div class="site-menu-inner">';
  MAP.forEach(function (group) {
    html += '<section class="sm-group"><h5>' + group.title + "</h5><ul>";
    group.links.forEach(function (l) {
      var slug = l[0].split("/").slice(-2).join("/");
      var on = slug === here ? ' aria-current="page" class="sm-on"' : "";
      html += '<li><a href="' + l[0] + '"' + on + '><b>' + l[1] +
              "</b><span>" + l[2] + "</span></a></li>";
    });
    html += "</ul></section>";
  });
  html += "</div>";
  sheet.innerHTML = html;

  var scrim = document.createElement("div");
  scrim.className = "site-menu-scrim";
  scrim.hidden = true;

  nav.appendChild(btn);
  nav.parentNode.insertBefore(scrim, nav.nextSibling);
  nav.parentNode.insertBefore(sheet, scrim.nextSibling);

  /* The header is NOT the same height on every page: theme.css sizes it by
     --nav-h (67), the showcase pages and ui/cells.css size it by padding (73
     here). A CSS `top:var(--nav-h)` therefore tucked the sheet under the last
     few pixels of the bar. Measure the real header instead of trusting a token
     that only some pages define. */
  function place() {
    var b = Math.round(nav.getBoundingClientRect().bottom);
    sheet.style.top = b + "px";
    sheet.style.maxHeight = "calc(100dvh - " + b + "px)";
  }

  function open() {
    place();
    sheet.hidden = false; scrim.hidden = false;
    /* a frame between "in the DOM" and "animate", or the transition is skipped */
    requestAnimationFrame(function () {
      sheet.classList.add("in"); scrim.classList.add("in");
    });
    btn.setAttribute("aria-expanded", "true");
    document.documentElement.classList.add("site-menu-open");
  }
  function close() {
    sheet.classList.remove("in"); scrim.classList.remove("in");
    btn.setAttribute("aria-expanded", "false");
    document.documentElement.classList.remove("site-menu-open");
    /* keep it in the DOM until the transition ends so it animates out */
    setTimeout(function () {
      if (btn.getAttribute("aria-expanded") === "false") {
        sheet.hidden = true; scrim.hidden = true;
      }
    }, 260);
  }
  function isOpen() { return btn.getAttribute("aria-expanded") === "true"; }
  function toggle() { isOpen() ? close() : open(); }

  btn.addEventListener("click", function (e) { e.stopPropagation(); toggle(); });
  scrim.addEventListener("click", close);
  sheet.addEventListener("click", function (e) {
    if (e.target.closest("a")) close();      /* same-page anchors too */
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && isOpen()) { close(); btn.focus(); }
  });
  /* Rotating a phone to landscape can cross the threshold with the sheet up;
     leaving it open would cover a page that has its full tab ladder back. */
  window.addEventListener("resize", function () {
    if (!isOpen()) return;
    if (window.innerWidth > MENU_MAX) close();
    else place();          /* the bar can change height when it reflows */
  }, { passive: true });
})();
