/* ui/data-base.js — the ONE place that knows WHERE ui/data/ is served from.
 *
 * Everything under ui/data/ (3.4 GB, ~112k files: the survey shards, the per-cell
 * FITS, the detection thumbnails) is far too large to ship inside a static-site
 * deploy, so in production it lives in an object-storage bucket on its own origin
 * while the ~1 MB of HTML/CSS/JS is served from the site host.
 *
 * Every consumer builds its URLs as:
 *     (window.__ztfDataBase || "") + "data/survey/..."
 * so the ONLY thing that changes between local and production is the origin
 * prefix — the path after it is byte-identical. Sync ui/data/ into the bucket
 * under a "data/" prefix and both sides stay in step.
 *
 * LOCAL DEV IS NEVER AFFECTED: on localhost the prefix is forced empty, so
 * ./serve.sh keeps serving ui/data/ off disk exactly as before, even after
 * REMOTE below is filled in.
 *
 * This file MUST be loaded (synchronously, no defer) before any script that
 * fetches data. See the <script src="data-base.js"> tag in each page's <head>
 * or above its other <script> tags.
 */
(function () {
  "use strict";
  if (window.__ztfDataBaseBooted) return;
  window.__ztfDataBaseBooted = true;

  /* ------------------------------------------------------------------ *
   * THE ONE LINE YOU EDIT TO DEPLOY.
   *
   * ""                                  -> serve data from this same origin
   * "https://pub-<hash>.r2.dev/"        -> R2 dev URL (staging, before a domain)
   * "https://data.noctisimaging.com/"   -> R2 custom domain (after registering)
   * ------------------------------------------------------------------ */
  var REMOTE = "https://pub-d70d64db39f74fd99ec6c32cbfc27a60.r2.dev/";

  var h = location.hostname;
  var isLocal = (h === "localhost" || h === "127.0.0.1" || h === "::1" ||
                 h === "" || /\.local$/.test(h));

  var base = (isLocal || !REMOTE) ? "" : REMOTE;
  if (base && base.charAt(base.length - 1) !== "/") base += "/";

  window.__ztfDataBase = base;
})();
