/* ═══════════════════════════════════════════════════════════════════════
   site-audio.js — the ambient drone, shared by every page that carries the
   header's top-right control pair (sound + night/plate).

   The showcase pages have carried this drone since they were built, but it
   lived INSIDE showcase/index.html's big inline script, so ui/ had a theme
   button and no sound button at all — the same per-page drift site-nav.css
   was written to end for the tabs. This file is the ui/ side of that fix:
   one definition, linked by every ui/ page, wiring whatever #sound button
   it finds.

   The showcase copies are deliberately NOT refactored onto this file: their
   audio object is also called by other modules on those pages (blips on
   state changes), so it has callers this one does not. Two identical drone
   recipes, one shared wiring — if you retune the oscillators, retune both.

   Nothing is audible until the reader asks for it. Browsers require a user
   gesture before an AudioContext may sound, and that is the right default
   anyway: no page on this site makes noise on arrival.
   ═══════════════════════════════════════════════════════════════════════ */
(function siteAudio() {
  'use strict';
  if (window.__siteAudioBooted) return;
  window.__siteAudioBooted = true;

  var btn = document.getElementById('sound');
  if (!btn) return;                       // page has no sound control — nothing to wire

  var ac = null, on = false, master = null;

  /* The drone is four detuned low voices through a lowpass, plus a pink-ish
     noise bed standing in for detector read noise. Same recipe as the
     showcase pages, so the site sounds like one place. */
  function build() {
    var AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return false;
    ac = new AC();
    master = ac.createGain();
    master.gain.value = 0;
    master.connect(ac.destination);

    var filt = ac.createBiquadFilter();
    filt.type = 'lowpass'; filt.frequency.value = 340; filt.Q.value = 0.7;
    filt.connect(master);

    [55, 55.4, 82.5, 110.3].forEach(function (f, i) {
      var o = ac.createOscillator();
      o.type = i < 2 ? 'sawtooth' : 'sine';
      o.frequency.value = f;
      var g = ac.createGain();
      g.gain.value = i < 2 ? 0.055 : 0.035;
      var lfo = ac.createOscillator();
      lfo.frequency.value = 0.03 + i * 0.017;
      var lg = ac.createGain();
      lg.gain.value = i < 2 ? 0.03 : 0.02;
      lfo.connect(lg); lg.connect(g.gain); lfo.start();
      o.connect(g); g.connect(filt); o.start();
    });

    var len = ac.sampleRate * 2;
    var buf = ac.createBuffer(1, len, ac.sampleRate);
    var dat = buf.getChannelData(0);
    var b0 = 0, b1 = 0, b2 = 0;
    for (var i = 0; i < len; i++) {
      var w = Math.random() * 2 - 1;
      b0 = 0.99765 * b0 + w * 0.0990460;
      b1 = 0.96300 * b1 + w * 0.2965164;
      b2 = 0.57000 * b2 + w * 1.0526913;
      dat[i] = (b0 + b1 + b2 + w * 0.1848) * 0.06;
    }
    var src = ac.createBufferSource(); src.buffer = buf; src.loop = true;
    var nf = ac.createBiquadFilter();
    nf.type = 'bandpass'; nf.frequency.value = 900; nf.Q.value = 0.4;
    var ng = ac.createGain(); ng.gain.value = 0.10;
    src.connect(nf); nf.connect(ng); ng.connect(master); src.start();
    return true;
  }

  function toggle() {
    if (!ac && !build()) return false;    // no Web Audio in this browser
    if (ac.state === 'suspended') ac.resume();
    on = !on;
    master.gain.cancelScheduledValues(ac.currentTime);
    master.gain.setTargetAtTime(on ? 0.30 : 0, ac.currentTime, 0.5);
    return on;
  }

  btn.addEventListener('click', function () {
    this.setAttribute('aria-pressed', String(toggle()));
  });

  /* S toggles sound, matching the showcase pages. Guarded on typing targets:
     ui/survey.html and the detections sidebar both carry text inputs, and
     showcase's unguarded version would fire mid-search. */
  document.addEventListener('keydown', function (e) {
    if (e.key !== 's' && e.key !== 'S') return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    var t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' ||
              t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    btn.click();
  });

  window.siteAudio = { toggle: toggle, get on() { return on; } };
})();
