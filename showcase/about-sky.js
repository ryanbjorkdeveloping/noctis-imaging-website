/* ═══════════════════════════════════════════════════════════════════════════
   NOCTIS ARRAY — ABOUT PAGE ATMOSPHERE                      #about-sky
   ───────────────────────────────────────────────────────────────────────────
   The homepage hero is loud: a raymarched nebula and a sphere-traced ring of
   18 apertures front and centre. This page sits behind long-form body copy,
   so it deliberately does the opposite job — it is the same observatory seen
   as ARCHITECTURE rather than as spectacle.

   Four layers, back to front:
     1 · SEEING WASH   two enormous, glacial colour blooms. Rendered at 1/8
                       scale into an offscreen buffer and upscaled, so a
                       full-viewport gradient costs almost nothing.
     2 · FIELD         one coherent star field on a single sidereal rotation
                       (~7 min/turn) about a pole off the lower-left. Depth is
                       carried by size, alpha and pointer/scroll parallax —
                       never by giving each layer its own spin, because a real
                       sky turns as one piece.
     3 · THE ARRAY     the one deliberate callback: a ring of EIGHTEEN
                       apertures — the array's tube count — drawn huge, steeply
                       inclined, and bleeding off the right edge. A single
                       aperture warms and decays as a readout walks the ring.
     4 · RETICLE       every ~10 s one star in the field is quietly bracketed,
                       held, and released. The observatory doing its job at a
                       whisper.

   THEME: the page ships two art directions and this must be right in both.
   `night` is deep space — light accumulates (`lighter`), stars are bright
   marks on dark. `plate` is a photographic glass-plate NEGATIVE — cream paper,
   dark ink — so the SAME field is drawn as DARK marks on warm paper with plain
   source-over. The switch is driven by the measured luminance of `--bg`, not
   by the theme's name, so a third theme would still land correctly.

   Contract: owns only the backing-store pixels of #about-sky. Never touches
   its CSS box. Silent no-op if the canvas is absent.
   ═══════════════════════════════════════════════════════════════════════════ */
(function aboutSky(){
  'use strict';

  if (window.__aboutSkyBooted) return;

  var cv = document.getElementById('about-sky');
  if (!cv) return;                                  // silent, never throws

  var ctx = null;
  try { ctx = cv.getContext('2d'); } catch (e) { ctx = null; }
  if (!ctx) return;

  window.__aboutSkyBooted = true;

  var TAU = Math.PI * 2;
  var RM  = false;
  try { RM = window.matchMedia('(prefers-reduced-motion: reduce)').matches; } catch (e) {}

  /* ── deterministic RNG ─────────────────────────────────────────────────
     The field must survive a resize unchanged; a reader who rotates a tablet
     should not get a different sky. Same LCG the homepage canvases use.      */
  var seed = 0x4E4F4354;
  function rnd(){ seed = (seed * 1664525 + 1013904223) & 0x7fffffff; return seed / 0x7fffffff; }

  /* ── colour plumbing ───────────────────────────────────────────────────
     Everything is read off the documentElement's custom properties, so the
     backdrop follows the design tokens rather than duplicating them.        */
  function cssVar(n){
    try { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
    catch (e) { return ''; }
  }
  function parseCol(s, fb){
    s = (s || '').trim();
    if (!s) return fb;
    if (s.charAt(0) === '#') {
      var h = s.slice(1);
      if (h.length === 3) h = h[0]+h[0]+h[1]+h[1]+h[2]+h[2];
      if (h.length >= 6) {
        var n = parseInt(h.slice(0,6), 16);
        if (!isNaN(n)) return [(n>>16)&255, (n>>8)&255, n&255, 1];
      }
      return fb;
    }
    var m = s.match(/rgba?\(([^)]+)\)/i);
    if (m) {
      var p = m[1].split(/[,\/\s]+/).filter(Boolean).map(parseFloat);
      if (p.length >= 3 && isFinite(p[0]) && isFinite(p[1]) && isFinite(p[2])) {
        return [p[0]|0, p[1]|0, p[2]|0, (p.length > 3 && isFinite(p[3])) ? p[3] : 1];
      }
    }
    return fb;
  }
  function rgba(c, a){
    var al = c[3] * a;
    if (al < 0) al = 0; else if (al > 1) al = 1;
    return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + (Math.round(al*1000)/1000) + ')';
  }
  function mix(a, b, t){
    return [ Math.round(a[0]+(b[0]-a[0])*t),
             Math.round(a[1]+(b[1]-a[1])*t),
             Math.round(a[2]+(b[2]-a[2])*t), 1 ];
  }
  var WHITE = [255,255,255,1], BLACK = [0,0,0,1];

  var C = {};              // resolved token colours
  var DARK = true;         // night (light-on-dark) vs plate (dark-on-light)
  var BLEND = 'lighter';   // how star light accumulates

  function readTokens(){
    C.cy   = parseCol(cssVar('--cy'),    [122,226,255,1]);
    C.am   = parseCol(cssVar('--am'),    [255,138, 61,1]);
    C.vi   = parseCol(cssVar('--vi'),    [166,139,250,1]);
    C.gr   = parseCol(cssVar('--gr'),    [ 95,242,180,1]);
    C.ink2 = parseCol(cssVar('--ink-2'), [150,161,187,1]);
    C.ink3 = parseCol(cssVar('--ink-3'), [ 89,100,126,1]);
    C.line = parseCol(cssVar('--line'),  [160,185,235,0.16]);
    C.bg   = parseCol(cssVar('--bg'),    [  4,  6, 12,1]);

    // Perceptual luminance of the page ground decides the whole polarity.
    var L = (0.2126*C.bg[0] + 0.7152*C.bg[1] + 0.0722*C.bg[2]) / 255;
    DARK  = L < 0.5;
    BLEND = DARK ? 'lighter' : 'source-over';

    // On night, push the neutral star toward white so bright cores read hot.
    // On plate, push it toward black so a star is a DARK grain on cream —
    // a bright dot on paper would be plainly the wrong photograph.
    C.star = DARK ? mix(C.ink2, WHITE, 0.55) : mix(C.ink2, BLACK, 0.40);
    buildSprites();
    buildGrain();
  }

  /* ── star sprites ──────────────────────────────────────────────────────
     One pre-rendered airy disc per tint (and a spiked variant for the few
     bright ones) so a frame is N drawImage calls instead of N gradients.
     Four tints stand in for the hero shader's blackbody tinting.            */
  var SPR = [], SPR_X = [], SPR_S = 64;
  function makeSprite(col, spikes){
    var c = document.createElement('canvas');
    c.width = SPR_S; c.height = SPR_S;
    var g = c.getContext('2d');
    if (!g) return null;
    var h = SPR_S / 2;
    var grad = g.createRadialGradient(h, h, 0, h, h, h);
    grad.addColorStop(0.00, rgba(col, 1.00));
    grad.addColorStop(0.08, rgba(col, 0.82));
    grad.addColorStop(0.20, rgba(col, 0.30));
    grad.addColorStop(0.44, rgba(col, 0.070));
    grad.addColorStop(1.00, rgba(col, 0));
    g.fillStyle = grad;
    g.fillRect(0, 0, SPR_S, SPR_S);
    if (spikes) {
      // Four-point diffraction cross — the array's spider vanes, echoed from
      // the hero shader. Baked in, so it costs nothing at draw time.
      g.globalCompositeOperation = DARK ? 'lighter' : 'source-over';
      var lg = g.createLinearGradient(0, h, SPR_S, h);
      lg.addColorStop(0, rgba(col, 0)); lg.addColorStop(0.5, rgba(col, 0.5)); lg.addColorStop(1, rgba(col, 0));
      g.fillStyle = lg; g.fillRect(0, h - 0.6, SPR_S, 1.2);
      var vg = g.createLinearGradient(h, 0, h, SPR_S);
      vg.addColorStop(0, rgba(col, 0)); vg.addColorStop(0.5, rgba(col, 0.5)); vg.addColorStop(1, rgba(col, 0));
      g.fillStyle = vg; g.fillRect(h - 0.6, 0, 1.2, SPR_S);
      g.globalCompositeOperation = 'source-over';
    }
    return c;
  }
  function buildSprites(){
    var tints = [
      C.star,
      mix(C.star, C.cy, DARK ? 0.42 : 0.50),
      mix(C.star, C.am, DARK ? 0.34 : 0.42),
      mix(C.star, C.vi, DARK ? 0.30 : 0.38)
    ];
    SPR = []; SPR_X = [];
    for (var i = 0; i < tints.length; i++) {
      SPR.push(makeSprite(tints[i], false));
      SPR_X.push(makeSprite(tints[i], true));
    }
  }

  /* ── plate grain ───────────────────────────────────────────────────────
     A single tiled noise fill. Cheap, kills gradient banding in the wash,
     and is what makes the `plate` theme read as emulsion rather than as flat
     vector art.                                                             */
  var grainPat = null;
  function buildGrain(){
    grainPat = null;
    var S = 128;
    var c = document.createElement('canvas');
    c.width = S; c.height = S;
    var g = c.getContext('2d');
    if (!g) return;
    var img;
    try { img = g.createImageData(S, S); } catch (e) { return; }
    var d = img.data;
    var base = DARK ? WHITE : BLACK;
    var gs = 0x9E3779B1;
    for (var i = 0; i < d.length; i += 4) {
      gs = (gs * 1664525 + 1013904223) & 0x7fffffff;
      var v = gs / 0x7fffffff;
      d[i] = base[0]; d[i+1] = base[1]; d[i+2] = base[2];
      d[i+3] = Math.round(v * v * 255);
    }
    g.putImageData(img, 0, 0);
    try { grainPat = ctx.createPattern(c, 'repeat'); } catch (e) { grainPat = null; }
  }

  /* ── geometry / state ──────────────────────────────────────────────────── */
  var W = 0, H = 0, CW = 0, CH = 0, DPR = 1;
  var stars = [];
  var wash = null, wctx = null, washT = -99;

  var pxT = 0, pyT = 0, px = 0, py = 0;   // pointer parallax (target / eased)
  var scrollY = 0;

  function sizeIt(){
    var r = cv.getBoundingClientRect();
    CW = Math.max(1, Math.round(r.width  || window.innerWidth  || 1));
    CH = Math.max(1, Math.round(r.height || window.innerHeight || 1));
    DPR = Math.min(window.devicePixelRatio || 1, 2);
    W = Math.max(2, Math.round(CW * DPR));
    H = Math.max(2, Math.round(CH * DPR));
    cv.width = W; cv.height = H;          // backing store ONLY — never the CSS box

    if (!wash) { wash = document.createElement('canvas'); wctx = wash.getContext('2d'); }
    wash.width  = Math.max(16, Math.ceil(W / 8));
    wash.height = Math.max(16, Math.ceil(H / 8));
    washT = -99;

    ctx.imageSmoothingEnabled = true;
    buildField();
  }

  /* Density, not a fixed count — a phone gets a sparse sky and a 5K display
     does not get a threadbare one. Bounded at both ends so the loop can never
     grow without limit.                                                      */
  function buildField(){
    seed = 0x4E4F4354;
    var n = Math.round(CW * CH / 5200);
    if (n < 90) n = 90; else if (n > 380) n = 380;
    stars = [];
    for (var i = 0; i < n; i++) {
      var mag = Math.pow(rnd(), 3.1);              // many faint, very few bright
      stars.push({
        x:  -0.12 + rnd() * 1.24,                  // over-scan so parallax finds no edge
        y:  -0.12 + rnd() * 1.24,
        m:  mag,
        d:  rnd(),                                 // depth 0 far → 1 near
        t:  (rnd() * 4) | 0,                       // tint index
        tw: rnd(),                                 // scintillation rate
        ph: rnd() * TAU
      });
    }
  }

  /* ── 1 · SEEING WASH ───────────────────────────────────────────────────
     Two blooms on incommensurate Lissajous periods (97 s / 143 s) so the
     pattern never visibly repeats. Rendered 1/8 scale; the upscale IS the
     blur, which is why this costs a blit instead of a filter.                */
  function drawWash(t){
    if (!wctx) return;
    var w = wash.width, h = wash.height;
    wctx.clearRect(0, 0, w, h);
    var blooms = [
      { c: DARK ? C.vi : C.am, a: DARK ? 0.125 : 0.050,
        x: 0.32 + 0.16*Math.sin(t/97*TAU),  y: 0.30 + 0.13*Math.cos(t/113*TAU), r: 0.80 },
      { c: DARK ? C.cy : C.vi, a: DARK ? 0.080 : 0.036,
        x: 0.74 + 0.14*Math.cos(t/143*TAU), y: 0.72 + 0.11*Math.sin(t/131*TAU), r: 0.72 },
      { c: C.ink3, a: DARK ? 0.070 : 0.028,
        x: 0.55 + 0.20*Math.sin(t/181*TAU), y: 0.52 + 0.18*Math.cos(t/167*TAU), r: 1.05 }
    ];
    for (var i = 0; i < blooms.length; i++) {
      var b = blooms[i];
      var R = b.r * Math.max(w, h);
      var g = wctx.createRadialGradient(b.x*w, b.y*h, 0, b.x*w, b.y*h, R);
      g.addColorStop(0,    rgba(b.c, b.a));
      g.addColorStop(0.42, rgba(b.c, b.a * 0.38));
      g.addColorStop(1,    rgba(b.c, 0));
      wctx.fillStyle = g;
      wctx.fillRect(0, 0, w, h);
    }
  }

  /* ── 2 · FIELD ─────────────────────────────────────────────────────────
     One rotation for the whole sky (a real field turns as a single piece);
     depth lives in size, alpha and parallax.                                 */
  var SID = TAU / 420;                    // one turn per seven minutes
  function drawField(t){
    var rot = t * SID;
    var cr = Math.cos(rot), sr = Math.sin(rot);
    var pxc = -0.34, pyc = 1.30;          // pole, off the lower-left corner

    ctx.globalCompositeOperation = BLEND;
    for (var i = 0; i < stars.length; i++) {
      var s = stars[i];
      var dx = s.x - pxc, dy = s.y - pyc;
      var X = pxc + dx*cr - dy*sr;
      var Y = pyc + dx*sr + dy*cr;

      // parallax: pointer + a gentle pull from the scroll position
      var dep = 0.25 + s.d * 0.75;
      X += px * dep;
      Y += py * dep + scrollY * 0.000045 * dep;

      var sx = X * CW, sy = Y * CH;
      if (sx < -60 || sx > CW + 60 || sy < -60 || sy > CH + 60) continue;

      var tw = 0.87 + 0.13 * Math.sin(t * (0.35 + s.tw * 1.15) + s.ph);
      var a  = (0.09 + 0.80 * s.m) * (0.42 + 0.58 * s.d) * tw * (DARK ? 1 : 0.72);
      if (a < 0.006) continue;
      var sz = (3.0 + 26 * s.m * s.m) * (0.62 + 0.55 * s.d) * DPR;

      var sp = (s.m > 0.62 ? SPR_X : SPR)[s.t];
      if (!sp) continue;
      ctx.globalAlpha = a;
      ctx.drawImage(sp, sx*DPR - sz/2, sy*DPR - sz/2, sz, sz);
    }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
  }

  /* ── 3 · THE ARRAY — eighteen apertures ────────────────────────────────
     The one deliberate callback to the hero. Drawn as a huge inclined ring
     that runs off the right edge, so it reads as the building the reader is
     standing in rather than as an object on the page. A readout walks the
     ring one tube at a time; a full circuit takes about a minute.            */
  var APERTURES = 18;
  var SLOT = 3.1;                                  // seconds per tube
  function drawArray(t){
    /* NARROW VIEWPORTS HAVE NO MARGIN. A phone runs its measure edge to edge,
       so the desktop trick — park the weight in the right gutter — has nothing
       to park in. There the hoop is pushed almost entirely off the right of the
       screen and dimmed, leaving one quiet arc in the last quarter-width.
       Radius is anchored on WIDTH, never on max(CW,CH): on a portrait phone the
       larger dimension is the HEIGHT, which sizes the ring off a number that
       has nothing to do with how much horizontal room it has to hide in.       */
    var narrow = CW < 720;
    var AS = narrow ? 0.55 : 1;                    // array weight
    var cx = CW * (narrow ? 1.30  : 0.875);
    var cy = CH * (narrow ? 0.30  : 0.340);
    var R  = narrow ? CW * 0.62 : (CW * 0.40 + CH * 0.055);
    var RY = R * 0.38;                             // inclination
    var rot = -t * (TAU / 640);                    // slower than the sky, and counter to it
    var breath = 0.86 + 0.14 * Math.sin(t / 37 * TAU);

    // parallax: the instrument is NEAR, so it leads the sky
    var ox = px * CW * 1.45, oy = py * CH * 1.45 + scrollY * 0.012;

    ctx.save();
    ctx.translate((cx + ox) * DPR, (cy + oy) * DPR);
    ctx.rotate(-0.13);
    ctx.lineCap = 'round';

    /* The two structural rings, stroked through a DIAGONAL gradient rather than
       at a flat alpha — upper-left faint, lower-right strong. That single
       choice does three jobs at once:
         · the far limb (top of an inclined ellipse) fades, so the ring reads
           as a hoop in three dimensions instead of a flat outline;
         · the left limb — the arc that crosses the reading column — drops to
           near-nothing, which is the whole reason the ring can be this large;
         · the weight lands in the right margin, where there is no text.
       One stroke each, no per-segment loop.

       The ramp is anchored at the READING-COLUMN EDGE, not at the ring centre:
       the hoop runs off the right of the viewport, so the half that is actually
       on screen is its LEFT half. A gradient centred on the ring would fade
       precisely the part anyone can see. Ending the ramp near ring-space
       x ≈ -0.1R puts full weight everywhere clear of the column and ramps down
       only across the arc that crosses text.                                   */
    function limbGrad(rx, ry, near, far){
      // narrow: the hoop is already off-screen, so only the depth fade applies
      var g = narrow ? ctx.createLinearGradient(0, -ry, 0, ry)
                     : ctx.createLinearGradient(-rx, -ry, -rx * 0.06, ry);
      near *= AS; far *= AS;
      g.addColorStop(0.00, rgba(C.line, far * breath));
      g.addColorStop(0.42, rgba(C.line, (far + (near-far)*0.18) * breath));
      g.addColorStop(1.00, rgba(C.line, near * breath));
      return g;
    }
    ctx.lineWidth = Math.max(1, 1.0 * DPR);
    ctx.strokeStyle = limbGrad(R*DPR, RY*DPR,
                               DARK ? 3.10 : 2.10, DARK ? 0.10 : 0.12);
    ctx.beginPath(); ctx.ellipse(0, 0, R*DPR, RY*DPR, 0, 0, TAU); ctx.stroke();
    ctx.strokeStyle = limbGrad(R*0.47*DPR, RY*0.47*DPR,
                               DARK ? 1.55 : 1.10, DARK ? 0.06 : 0.07);
    ctx.beginPath(); ctx.ellipse(0, 0, R*0.47*DPR, RY*0.47*DPR, 0, 0, TAU); ctx.stroke();

    // far side first, so the ring reads as a solid inclined hoop
    var order = [], k;
    for (k = 0; k < APERTURES; k++) order.push(k);
    order.sort(function(a, b){
      return Math.sin(rot + a/APERTURES*TAU) - Math.sin(rot + b/APERTURES*TAU);
    });

    var scan = t / SLOT;
    for (var i = 0; i < APERTURES; i++) {
      k = order[i];
      var ang = rot + (k / APERTURES) * TAU;
      var ax = Math.cos(ang) * R * DPR;
      var ay = Math.sin(ang) * RY * DPR;
      var near  = (Math.sin(ang) + 1) * 0.5;       // 1 = front of the hoop
      // Same anchoring as the ring stroke: full weight once the tube clears the
      // reading column, ramping to nothing across the arc that crosses it — so
      // a tube never outshines the hoop it is mounted on, and never lights up
      // over text.
      var right = 1;
      if (!narrow) {
        right = (Math.cos(ang) + 0.42) / 0.55;
        if (right < 0) right = 0; else if (right > 1) right = 1;
        right = 0.06 + 0.94 * right;
      }
      var dep = (0.12 + 0.88 * near * near) * right * AS;

      // the readout walking the ring
      var u = (scan - k) % APERTURES; if (u < 0) u += APERTURES;
      var hot = u < 1.7 ? (1 - u / 1.7) : 0;
      hot *= hot;

      var rad = (2.5 + 1.7 * near) * DPR;
      var aBase = (DARK ? 0.66 : 0.55) * dep * breath;

      // the tube: a short inward stalk, then the aperture itself
      ctx.strokeStyle = rgba(C.line, dep * (DARK ? 2.2 : 1.5));
      ctx.lineWidth = Math.max(1, 0.9 * DPR);
      ctx.beginPath();
      ctx.moveTo(ax * 0.955, ay * 0.955);
      ctx.lineTo(ax * 0.885, ay * 0.885);
      ctx.stroke();

      ctx.strokeStyle = rgba(C.cy, aBase);
      ctx.lineWidth = Math.max(1, 1.0 * DPR);
      ctx.beginPath(); ctx.arc(ax, ay, rad, 0, TAU); ctx.stroke();

      if (hot > 0.004) {
        ctx.globalCompositeOperation = BLEND;
        ctx.fillStyle = rgba(C.am, hot * (DARK ? 0.62 : 0.55) * dep);
        ctx.beginPath(); ctx.arc(ax, ay, rad * 0.62, 0, TAU); ctx.fill();
        ctx.fillStyle = rgba(C.am, hot * (DARK ? 0.14 : 0.10) * dep);
        ctx.beginPath(); ctx.arc(ax, ay, rad * 3.4, 0, TAU); ctx.fill();
        ctx.globalCompositeOperation = 'source-over';
      }
    }
    ctx.restore();
  }

  /* ── 4 · RETICLE ───────────────────────────────────────────────────────
     Every ~10 s one star is bracketed, held, released. Four corner marks,
     never a filled box, so it can never obscure the pixel it is pointing at
     — and never anything the reader is reading.                             */
  var RET_PERIOD = 10.5, RET_IN = 1.9, RET_HOLD = 2.4, RET_OUT = 3.0;
  function drawReticle(t){
    var cyc = Math.floor(t / RET_PERIOD);
    var u = t - cyc * RET_PERIOD;
    var env;
    if (u < RET_IN) env = u / RET_IN;
    else if (u < RET_IN + RET_HOLD) env = 1;
    else if (u < RET_IN + RET_HOLD + RET_OUT) env = 1 - (u - RET_IN - RET_HOLD) / RET_OUT;
    else return;
    env = env * env * (3 - 2 * env);
    if (env < 0.01 || !stars.length) return;

    /* Suppressed on narrow viewports. The whole safety of this gesture is that
       it fires in a margin; a phone sets its measure edge to edge, so there is
       nowhere it can land that is not on top of a word. Atmosphere only there. */
    if (CW < 720) return;

    var rot = t * SID, cr = Math.cos(rot), sr = Math.sin(rot);
    var pxc = -0.34, pyc = 1.30;

    /* Deterministic pick from the cycle index — no allocation, no drift. Then
       walk forward until the target lands OUTSIDE the central reading column.
       A long-form page puts its measure in the middle; a bracket blinking on
       top of a headline is exactly the distraction this backdrop must not be.
       Bounded tries, and if none qualifies this cycle simply stays quiet.     */
    var h = (cyc * 2654435761) % stars.length;
    if (h < 0) h += stars.length;
    var X = 0, Y = 0, ok = false, s = null;
    for (var k = 0; k < 32; k++) {   // ~a fifth of the field is in the over-scan
      s = stars[(h + k) % stars.length];
      var dx = s.x - pxc, dy = s.y - pyc;
      var dp = 0.25 + s.d * 0.75;
      X = pxc + dx*cr - dy*sr + px*dp;
      Y = pyc + dx*sr + dy*cr + py*dp + scrollY * 0.000045 * dp;
      if (X > 0.03 && X < 0.97 && Y > 0.04 && Y < 0.96 &&
          (X < 0.255 || X > 0.745)) { ok = true; break; }
    }
    if (!ok) return;
    var sx = X * CW * DPR, sy = Y * CH * DPR;

    var r = (13 + 5 * Math.sin(t * 0.6)) * DPR;
    var arm = r * 0.42;
    ctx.save();
    ctx.strokeStyle = rgba(C.gr, env * (DARK ? 0.50 : 0.62));
    ctx.lineWidth = Math.max(1, 1.0 * DPR);
    ctx.lineCap = 'butt';
    for (var q = 0; q < 4; q++) {
      var qx = (q & 1) ? 1 : -1, qy = (q & 2) ? 1 : -1;
      ctx.beginPath();
      ctx.moveTo(sx + qx*r, sy + qy*r - qy*arm);
      ctx.lineTo(sx + qx*r, sy + qy*r);
      ctx.lineTo(sx + qx*r - qx*arm, sy + qy*r);
      ctx.stroke();
    }
    ctx.restore();
  }

  /* ── compositor ────────────────────────────────────────────────────────── */
  function render(t){
    if (!W || !H) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    ctx.clearRect(0, 0, W, H);

    // the wash crawls, so it does not need a fresh render every frame
    if (t - washT > 0.11 || washT < -50) { drawWash(t); washT = t; }
    if (wash) ctx.drawImage(wash, 0, 0, W, H);

    drawArray(t);
    drawField(t);
    drawReticle(t);

    if (grainPat) {
      ctx.globalAlpha = DARK ? 0.030 : 0.070;
      ctx.fillStyle = grainPat;
      ctx.fillRect(0, 0, W, H);
      ctx.globalAlpha = 1;
    }
  }

  /* ── loop ──────────────────────────────────────────────────────────────── */
  var raf = 0, visible = true, onScreen = true, t0 = 0, started = false;

  function frame(now){
    raf = 0;
    if (!started) { t0 = now; started = true; }
    var t = (now - t0) / 1000;
    px += (pxT - px) * 0.035;               // slow enough to read as drift, not tracking
    py += (pyT - py) * 0.035;
    render(t);
    schedule();
  }
  function schedule(){
    if (RM || raf || !visible || !onScreen) return;
    raf = requestAnimationFrame(frame);
  }
  function stop(){ if (raf) { cancelAnimationFrame(raf); raf = 0; } }

  /* One good static frame. Not t=0 — nothing has drifted, no tube has warmed
     and no reticle is up. 34.5 s lands mid-HOLD of the fourth reticle cycle
     (u = 3.0, inside [RET_IN, RET_IN+RET_HOLD]) with the readout part-way round
     the ring, so the still shows the whole composition rather than its idle. */
  var STILL_T = 34.5;
  function still(){
    px = pxT; py = pyT;
    render(STILL_T);
  }

  /* ── inputs ────────────────────────────────────────────────────────────── */
  var rzT = 0;
  function onResize(){
    clearTimeout(rzT);
    rzT = setTimeout(function(){
      sizeIt();
      if (RM) still(); else { washT = -99; schedule(); }
    }, 140);
  }
  window.addEventListener('resize', onResize, { passive: true });
  window.addEventListener('orientationchange', onResize, { passive: true });

  window.addEventListener('scroll', function(){
    scrollY = window.pageYOffset || document.documentElement.scrollTop || 0;
  }, { passive: true });

  if (!RM) {
    window.addEventListener('pointermove', function(e){
      pxT = ((e.clientX / (window.innerWidth  || 1)) - 0.5) * 0.030;
      pyT = ((e.clientY / (window.innerHeight || 1)) - 0.5) * 0.020;
    }, { passive: true });
  }

  document.addEventListener('visibilitychange', function(){
    visible = !document.hidden;
    if (visible) { started = false; schedule(); } else stop();
  });

  document.addEventListener('noctis:theme', function(){
    readTokens();
    washT = -99;
    if (RM) still(); else schedule();
  });

  if (typeof IntersectionObserver === 'function') {
    var io = new IntersectionObserver(function(es){
      for (var i = 0; i < es.length; i++) onScreen = es[i].isIntersecting;
      if (onScreen) { started = false; schedule(); } else stop();
    }, { threshold: 0 });
    io.observe(cv);
  }

  /* ── boot ──────────────────────────────────────────────────────────────── */
  readTokens();
  sizeIt();
  scrollY = window.pageYOffset || 0;
  if (RM) still(); else schedule();

  // Webfonts / late CSS can settle after first paint and change the token
  // values out from under us; re-read once the page has fully loaded.
  window.addEventListener('load', function(){
    readTokens();
    sizeIt();
    if (RM) still(); else { washT = -99; schedule(); }
  }, { once: true });
})();
