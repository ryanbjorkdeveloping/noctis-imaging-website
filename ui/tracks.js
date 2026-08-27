(function () {
  'use strict';
  if (window.__ztfTracksBooted) return;
  window.__ztfTracksBooted = true;

  const TRUTH_JSON = (window.__ztfDataBase || '') + 'data/be5_truth.json';
  const COLOR_LINKER = '#ff8c42';
  const COLOR_TRUTH = '#22d3ee';
  const SIZE_LINKER = 14;
  const SIZE_TRUTH = 18;
  const TOOLTIP_OFFSET = 14;

  const HONEST_BANNER =
    'Track 2019 BE5 &middot; recovery vs. truth (validation of a known object)';

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({
      '&': '&', '<': '<', '>': '>', '"': '"', "'": '&#39;'
    }[c]));
  }
  function fmt(v, n) {
    if (v == null || v === '' || !Number.isFinite(Number(v))) return String(v == null ? '' : v);
    return Number(v).toFixed(n == null ? 2 : n);
  }

  function waitForAladin(timeoutMs) {
    return new Promise((resolve, reject) => {
      if (window.__aladin && typeof window.A !== 'undefined' && window.A.catalog) {
        return resolve(window.__aladin);
      }
      const deadline = Date.now() + (timeoutMs || 30000);
      const t = setInterval(() => {
        if (window.__aladin && typeof window.A !== 'undefined' && window.A.catalog) {
          clearInterval(t);
          resolve(window.__aladin);
        } else if (Date.now() > deadline) {
          clearInterval(t);
          reject(new Error('tracks: aladin never ready'));
        }
      }, 80);
    });
  }

  function injectStyle() {
    const css = `
#ztf-be5-banner {
  position: fixed; bottom: 14px; left: 50%; transform: translateX(-50%);
  z-index: 1050;
  background: var(--card-2, rgba(11,14,22,0.92)); color: var(--ink, #cfd7e6);
  padding: 8px 14px; border-radius: 2px;
  font: 12px/1.45 var(--ff-d, -apple-system, sans-serif);
  border: 1px solid var(--line, rgba(255,255,255,0.14));
  white-space: nowrap; pointer-events: none; display: none;
}
#ztf-be5-banner b { color: var(--am, #ff8c42); }
#ztf-be5-banner .truth { color: var(--cy, #22d3ee); }
#ztf-be5-banner .rx { color: var(--am, #ffd166); }
#ztf-be5-toggle {
  position: fixed; bottom: 58px; left: 50%; transform: translateX(-50%); z-index: 1050;
  background: var(--card-2, rgba(11,14,22,0.92)); color: var(--ink, #cfd7e6);
  padding: 6px 12px; border-radius: 2px; cursor: pointer;
  font: 11px/1 var(--ff-m, monospace); letter-spacing: .06em; text-transform: uppercase;
  border: 1px solid var(--line, rgba(255,255,255,0.16));
  display: none; user-select: none;
}
#ztf-be5-toggle:hover { background: color-mix(in srgb, var(--cy, #22d3ee) 18%, transparent); border-color: var(--cy, #22d3ee); color: var(--cy, #22d3ee); }
#ztf-be5-toggle .led {
  display: inline-block; width: 8px; height: 8px; border-radius: 50%;
  background: var(--gr, #8ce99a); margin-right: 6px; vertical-align: middle;
}
#ztf-be5-toggle.off .led { background: #ff6b6b; }
#ztf-tracks-canvas {
  position: absolute; left: 0; top: 0; width: 100%; height: 100%;
  z-index: 1040; pointer-events: none;
}
#ztf-tracks-tooltip {
  position: fixed; top: 0; left: 0; display: none;
  background: var(--card-2, rgba(11,14,22,0.94)); color: var(--ink, #cfd7e6);
  border: 1px solid var(--line, rgba(255,255,255,0.18)); border-radius: 2px;
  padding: 7px 10px; max-width: 380px;
  font: 12px/1.45 var(--ff-d, -apple-system, sans-serif);
  white-space: nowrap; pointer-events: none; z-index: 1100;
  box-shadow: 0 6px 18px rgba(0,0,0,0.45);
}
    `.trim();
    const style = document.createElement('style');
    style.id = 'ztf-tracks-style';
    style.textContent = css;
    document.head.appendChild(style);

    const banner = document.createElement('div');
    banner.id = 'ztf-be5-banner';
    document.body.appendChild(banner);

    const toggle = document.createElement('button');
    toggle.id = 'ztf-be5-toggle';
    toggle.type = 'button';
    document.body.appendChild(toggle);

    const tip = document.createElement('div');
    tip.id = 'ztf-tracks-tooltip';
    document.body.appendChild(tip);
    return { banner, toggle, tip };
  }

  function StatusBarMaxX() {
    return 14 + 420;
  }

  function makeTooltipRef(tip) {
    let lastX = 0, lastY = 0;
    window.addEventListener('pointermove', e => {
      lastX = e.clientX; lastY = e.clientY;
      if (tip.dataset.active === '1') position();
    }, { passive: true });
    function position() {
      const r = tip.getBoundingClientRect();
      let x = lastX + TOOLTIP_OFFSET, y = lastY + 16;
      if (x + r.width > window.innerWidth - 8) x = lastX - r.width - TOOLTIP_OFFSET;
      if (y + r.height > window.innerHeight - 8) y = lastY - r.height - 12;
      if (x < 8) x = 8; if (y < 8) y = 8;
      tip.style.left = x + 'px'; tip.style.top = y + 'px';
    }
    return {
      show(html) { tip.innerHTML = html; tip.dataset.active = '1'; position(); tip.style.display = 'block'; },
      hide() { tip.dataset.active = '0'; tip.style.display = 'none'; }
    };
  }

  function buildPolylineCanvas(aladin, container) {
    let canvas = document.createElement('canvas');
    canvas.id = 'ztf-tracks-canvas';
    document.getElementById('aladin-lite-container').appendChild(canvas);
    let W = canvas.clientWidth, H = canvas.clientHeight;

    function resize() {
      const r = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.floor(r.width));
      canvas.height = Math.max(1, Math.floor(r.height));
      W = canvas.width; H = canvas.height;
      draw();
    }
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    function project(ra, dec) {
      try {
        if (aladin.world2pix) {
          const px = aladin.world2pix(ra, dec);
          if (!px) return null;
          return [px[0] || px.x, px[1] || px.y];
        }
        return null;
      } catch (e) { return null; }
    }

    let polylineState = null;
    function setPolylines(linkerPts, truthPts) {
      polylineState = { linker: linkerPts || [], truth: truthPts || [] };
      draw();
    }
    function draw() {
      if (!polylineState) return;
      resizeCanvasIfNeeded();
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, W, H);
      if (!polylineState || polylineState.linker.length < 2) return;
      drawPath(ctx, polylineState.linker, COLOR_LINKER, false);
      drawPath(ctx, polylineState.truth, COLOR_TRUTH, true);
    }
    function resizeCanvasIfNeeded() {
      const r = canvas.getBoundingClientRect();
      const w = Math.max(1, Math.floor(r.width)), h = Math.max(1, Math.floor(r.height));
      if (w !== W || h !== H) { W = w; H = h; canvas.width = w; canvas.height = h; }
    }
    function drawPath(ctx, pts, color, dotted) {
      ctx.lineWidth = 2;
      ctx.strokeStyle = color;
      ctx.setLineDash(dotted ? [4, 4] : []);
      ctx.beginPath();
      let started = false;
      for (const p of pts) {
        if (!p) continue;
        if (!started) { ctx.moveTo(p[0], p[1]); started = true; }
        else ctx.lineTo(p[0], p[1]);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    return {
      setPolylines,
      draw,
      visible: true,
      getAllowedPoints: () => {
        if (!polylineState) return { linker: [], truth: [] };
        return polylineState;
      },
      setVisibility(v) {
        canvas.style.display = v ? '' : 'none';
      }
    };
  }

  function projectAll(aladin, coordsList) {
    const out = [];
    for (const c of coordsList) {
      if (!c) { out.push(null); continue; }
      try {
        let px = null;
        if (aladin.world2pix) {
          const p = aladin.world2pix(c.ra, c.dec);
          if (p) px = [p[0] || p.x, p[1] || p.y];
        }
        out.push(px);
      } catch (_) { out.push(null); }
    }
    return out;
  }

  function main() {
    const ui = injectStyle();
    const tooltip = makeTooltipRef(ui.tip);

    waitForAladin(30000).then(aladin => {
      fetch(TRUTH_JSON).then(r => {
        if (!r.ok) return null;
        return r.json();
      }).then(data => {
        if (!data || !data.n_detections || !Array.isArray(data.linker) || data.linker.length === 0) {
          if (data != null) console.info('tracks: be5_truth.json present but empty (n_detections=0) — skipping overlay.');
          return;
        }
        render(aladin, data, ui, tooltip);
      }).catch(err => {
        console.warn('tracks: could not load data/be5_truth.json — overlay skipped. Run ui/build_tracks.py to generate it.', err);
      });
    }).catch(err => {
      console.error('tracks: aladin never ready:', err);
    });
  }

  function render(aladin, data, ui, tooltip) {
    const A = window.A;
    const linkerCat = A.catalog({
      name: 'BE5 recovery', color: COLOR_LINKER, sourceSize: SIZE_LINKER, shape: 'circle', readOnly: true
    });
    const truthCat = A.catalog({
      name: 'BE5 Horizons truth', color: COLOR_TRUTH, sourceSize: SIZE_TRUTH, shape: 'diamond', readOnly: true
    });

    for (let i = 0; i < data.linker.length; i++) {
      const l = data.linker[i];
      const h = data.horizons[i] || null;
      const resid = data.residuals_arcsec[i] != null ? Number(data.residuals_arcsec[i]) : NaN;
      const ids = (l.row_ids || []).join('; ') || '(no id)';
      const dataL = {
        kind: 'linker', row_id: ids, obsjd: l.obsjd, ra: l.ra, dec: l.dec,
        resid: resid, n_detections: data.n_detections
      };
      const srcL = A.source(l.ra, l.dec, dataL);
      linkerCat.addSources(srcL);

      if (h) {
        const dataT = {
          kind: 'truth', obsjd: h.obsjd, ra: h.ra, dec: h.dec, resid: resid
        };
        const srcT = A.source(h.ra, h.dec, dataT);
        truthCat.addSources(srcT);
      }
    }

    aladin.addCatalog(linkerCat);
    aladin.addCatalog(truthCat);

    ui.banner.innerHTML =
      `Track <b>2019 BE5</b> &middot; recovery vs. truth <span class="truth">(JPL Horizons)</span> ` +
      `&middot; <span class="rx">${data.n_detections}</span> detections ` +
      `&middot; rate <span class="rx">${fmt(data.rate_arcsec_hr, 0)}</span>"/hr @ PA <span class="rx">${fmt(data.motion_pa, 0)}</span>&deg; ` +
      `&middot; residual RMS <span class="rx">${fmt(data.residual_rms_arcsec, 1)}</span>" <span style="color:#8b95a7">(validation of a known object)</span>`;
    ui.banner.style.display = 'block';

    ui.toggle.innerHTML = '<span class="led"></span>BE5 overlay: on / off';
    ui.toggle.style.display = 'block';
    ui.toggle.title = 'Toggle the BE5 recovery + Horizons truth overlay';

    const canvas = buildPolylineCanvas(aladin, document.getElementById('aladin-lite-container'));
    function rebuildPolylines() {
      const linkerPts = projectAll(aladin, data.linker);
      const truthPts = projectAll(aladin, data.horizons);
      canvas.setPolylines(linkerPts, truthPts);
    }
    rebuildPolylines();
    try { aladin.on('zoomChanged', rebuildPolylines); } catch (_) {}
    try { aladin.on('positionChanged', rebuildPolylines); } catch (_) {}

    let overlayVisible = true;
    function syncOverlay() {
      try { linkerCat.setVisible(overlayVisible); } catch (_) {}
      try { truthCat.setVisible(overlayVisible); } catch (_) {}
      canvas.setVisibility(overlayVisible);
      ui.toggle.classList.toggle('off', !overlayVisible);
    }
    ui.toggle.addEventListener('click', () => {
      overlayVisible = !overlayVisible;
      syncOverlay();
    });
    syncOverlay();

    function isOurs(src) {
      return src && src.data && (src.data.kind === 'linker' || src.data.kind === 'truth');
    }
    try {
      aladin.on('objectHovered', function (src) {
        if (!isOurs(src)) { tooltip.hide(); return; }
        const d = src.data;
        if (d.kind === 'linker') {
          const resid = (d.resid != null && Number.isFinite(Number(d.resid)))
            ? (Number(d.resid)).toFixed(1) + '"' : '—';
          tooltip.show(
            `<b style="color:${COLOR_LINKER}">Our recovery</b> ${esc(d.row_id)}<br>` +
            `<span style="color:#8b95a7">RA ${fmt(d.ra, 5)}&deg; Dec ${fmt(d.dec, 5)}&deg; &middot; ` +
            `obsjd ${fmt(d.obsjd, 4)} &middot; ${fmt(resid)} from truth</span>`
          );
        } else {
          tooltip.show(
            `<b style="color:${COLOR_TRUTH}">JPL Horizons truth</b> <span style="color:#8b95a7">predicted position</span><br>` +
            `<span style="color:#8b95a7">RA ${fmt(d.ra, 5)}&deg; Dec ${fmt(d.dec, 5)}&deg; &middot; ` +
            `obsjd ${fmt(d.obsjd, 4)}</span>`
          );
        }
      });
      aladin.on('objectHoveredStop', function () { tooltip.hide(); });
      aladin.on('objectClicked', function (src) {
        if (!isOurs(src)) { tooltip.hide(); return; }
      });
    } catch (_) {}

    console.info(
      'tracks: BE5 overlay added  n=' + data.n_detections +
      ' rate=' + data.rate_arcsec_hr + '"/hr pa=' + data.motion_pa +
      ' rms=' + data.residual_rms_arcsec + '" source=' + data.truth_source
    );
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', main);
  } else {
    main();
  }
})();
