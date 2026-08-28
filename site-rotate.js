/* ═══════════════════════════════════════════════════════════════════════════
   site-rotate.js — "turn your phone sideways" hint for the full-bleed tools.

   The difference viewer, the survey map and the per-cell viewers are sky
   images with floating instrument chrome around them. In phone PORTRAIT the
   image gets a narrow slot and the panels eat most of it; the same page in
   landscape is genuinely usable. So on a portrait handheld we say so, once.

   Deliberate behaviour:
     - Only on pages that opt in with <body data-rotate-hint> (or by setting
       window.__rotateHint = true before this script runs). It must never fire
       on the reading pages, which are perfectly fine in portrait.
     - Only when the viewport is PORTRAIT *and* short enough that the tool is
       actually cramped, and only on a touch device. A narrow desktop window is
       not a phone and gets nothing.
     - Dismissible, and the dismissal sticks (localStorage). Nagging a reader
       who has already said "no" on every page load is worse than not asking.
     - Auto-hides the moment the device is rotated — the advice has been taken,
       so the hint has no reason to remain on screen.
     - Re-armed if the reader returns to portrait later in the same session,
       but only while they have not dismissed it.

   Styling lives in site-mobile.css so it themes with the rest of the site.
   ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  "use strict";
  if (window.__rotateHintBooted) return;
  window.__rotateHintBooted = true;

  var KEY = "noctis-rotate-dismissed";
  var SHOW_DELAY = 900;    // let the tool paint before we talk over it
  var AUTO_HIDE = 11000;   // it is a hint, not a dialog

  function optedIn() {
    return !!(window.__rotateHint || (document.body && document.body.hasAttribute("data-rotate-hint")));
  }
  function dismissed() {
    try { return localStorage.getItem(KEY) === "1"; } catch (e) { return false; }
  }
  function remember() {
    try { localStorage.setItem(KEY, "1"); } catch (e) {}
  }

  /* A touch device in portrait whose short side is phone/small-tablet sized.
     The height test is what keeps a tall narrow desktop window out of it. */
  function shouldShow() {
    if (dismissed()) return false;
    var coarse = window.matchMedia("(hover:none) and (pointer:coarse)").matches;
    if (!coarse) return false;
    var portrait = window.innerHeight > window.innerWidth;
    return portrait && window.innerWidth <= 900;
  }

  var el = null, showTimer = null, hideTimer = null;

  function build() {
    if (el) return el;
    el = document.createElement("div");
    el.className = "rotate-hint";
    el.setAttribute("role", "status");
    el.innerHTML =
      '<svg class="rh-ico" viewBox="0 0 24 24" aria-hidden="true">' +
        '<rect x="7" y="2.5" width="10" height="19" rx="2"></rect>' +
        '<path d="M10.6 19.2h2.8"></path>' +
      '</svg>' +
      '<span><b>More room sideways</b>' +
      'Turn your phone horizontal — the sky image gets the full width and the ' +
      'controls move out of its way.</span>' +
      '<button class="rh-x" type="button" aria-label="Dismiss">×</button>';
    el.querySelector(".rh-x").addEventListener("click", function () {
      remember();
      hide();
    });
    document.body.appendChild(el);
    return el;
  }

  function show() {
    if (!shouldShow()) return;
    build();
    // force a frame so the transition runs from the initial state
    document.body.classList.add("rotate-hint-on");
    requestAnimationFrame(function () { el && el.classList.add("in"); });
    clearTimeout(hideTimer);
    hideTimer = setTimeout(hide, AUTO_HIDE);
  }

  function hide() {
    clearTimeout(hideTimer);
    document.body.classList.remove("rotate-hint-on");
    if (el) el.classList.remove("in");
  }

  function evaluate() {
    clearTimeout(showTimer);
    if (shouldShow()) showTimer = setTimeout(show, SHOW_DELAY);
    else hide();
  }

  function boot() {
    if (!optedIn()) return;
    evaluate();
    // Rotation arrives as a resize on every browser; orientationchange is the
    // older signal and is still what some iOS versions fire first.
    window.addEventListener("resize", evaluate, { passive: true });
    window.addEventListener("orientationchange", function () {
      setTimeout(evaluate, 250);   // dimensions lag the event on iOS
    }, { passive: true });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
