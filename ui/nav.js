(function () {
  'use strict';
  if (window.__ztfNavBooted) return;
  window.__ztfNavBooted = true;

  window.addEventListener('ztf:detection-navigate', function (e) {
    const aladin = window.__aladin;
    if (!aladin) return;
    const d = e.detail || {};
    const ra = Number(d.ra), dec = Number(d.dec);
    if (!Number.isFinite(ra) || !Number.isFinite(dec)) return;
    try { aladin.gotoRaDec(ra, dec); } catch (_) {}
    const fov = Number(d.fov);
    if (Number.isFinite(fov) && fov > 0) {
      try { aladin.setFoV(fov); } catch (_) {}
    }
  }, false);
})();
