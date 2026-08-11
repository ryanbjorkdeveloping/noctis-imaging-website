/* survey-detail.js — the per-detection drawer.
 *
 * Deliberately NOT panel.js. panel.js fetches two exposure-specific ECSVs and
 * OVERWRITES window.__ztfCatalog at idle, so loading it here would pull the 2020
 * single-field catalog into this page. This drawer receives the whole detection
 * object in the event detail and therefore does zero fetching and zero parsing.
 *
 * Honesty rules enforced HERE as well as in the export, because this is the surface
 * a reader actually reads:
 *   - novelty renders as one of three literal phrases; 'unchecked' says the service
 *     was unreachable and is styled neutral, never as a candidate;
 *   - an absent branch says "not run", never "bogus";
 *   - an uncalibrated probability is struck through and labelled ranking-only.
 */
(function () {
  "use strict";
  if (window.__svyDetailBooted) return;
  window.__svyDetailBooted = true;

  var BANNER = {
    recovery: "Found blind by the pipeline, and already in the catalogue. " +
      "This is a validation of the detector, not a discovery.",
    candidate: "Unconfirmed. Per-detection candidates are dominated by artifacts " +
      "until several of them link into a track. Not a discovery.",
    verdict: "A classification of a real point source — a type call, not a " +
      "detection of anything new.",
    none: "Detected and measured. No classification branch flagged this one."
  };

  var drawer, thumbEl, bodyEl, titleEl;

  function esc(s) {
    return String(s === null || s === undefined ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function num(v, nd) {
    return (v === null || v === undefined) ? "—" : Number(v).toFixed(nd || 2);
  }

  function build() {
    drawer = document.createElement("div");
    drawer.id = "svy-drawer";
    drawer.innerHTML =
      '<button id="svy-close" aria-label="Close">&times;</button>' +
      '<h3 id="svy-title"></h3>' +
      '<div id="svy-banner"></div>' +
      '<img id="svy-thumb" alt="science / reference / difference cutouts">' +
      '<div class="chan">left to right: science · reference · difference ' +
      "(63×63 px each)</div>" +
      '<div id="svy-body"></div>';
    document.body.appendChild(drawer);
    thumbEl = drawer.querySelector("#svy-thumb");
    bodyEl = drawer.querySelector("#svy-body");
    titleEl = drawer.querySelector("#svy-title");

    drawer.querySelector("#svy-close").addEventListener("click", close);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") close();
    });
    document.addEventListener("click", function (e) {
      if (drawer.classList.contains("open") && !drawer.contains(e.target) &&
        !e.target.closest(".row")) close();
    });
  }

  function close() { drawer.classList.remove("open"); }

  function dl(pairs) {
    var rows = pairs.filter(function (p) { return p; }).map(function (p) {
      return "<dt>" + esc(p[0]) + "</dt><dd>" + p[1] + "</dd>";
    }).join("");
    return rows ? '<dl class="svy-dl">' + rows + "</dl>" : "";
  }

  // three literal phrases. The absence of a check is never silence.
  function noveltyText(d) {
    if (!d.novelty_status) return "not checked (this branch did not run)";
    if (d.novelty_status === "unchecked") {
      return "<b>not checked</b> — SkyBoT was unreachable, so novelty is " +
        "<b>unknown</b>, not novel";
    }
    if (d.novelty_status === "known") {
      return "known object nearby" +
        (d.nearest_known ? " — " + esc(d.nearest_known) : "");
    }
    return "no catalogued fast mover in the search cone — <b>unconfirmed</b>, " +
      "which is not a discovery";
  }

  function render(ev) {
    var det = ev.detail.detection || ev.detail;
    var ex = ev.detail.exposure;
    if (!drawer) build();

    titleEl.textContent = det.row_id || ev.detail.row_id || "detection";
    var cat = det.category || "none";
    drawer.querySelector("#svy-banner").innerHTML =
      '<div class="banner" data-cat="' + esc(cat) + '">' + esc(BANNER[cat] || "") +
      "</div>";

    var thumb = det.thumb || ev.detail.thumb;
    if (thumb) {
      thumbEl.src = "data/survey/" + thumb;
      thumbEl.style.display = "";
      thumbEl.nextElementSibling.style.display = "";
    } else {
      thumbEl.removeAttribute("src");
      thumbEl.style.display = "none";
      thumbEl.nextElementSibling.style.display = "none";
    }

    var html = '<div class="svy-sec">Measured</div>' + dl([
      ["RA / Dec", num(det.ra, 5) + " , " + num(det.dec, 5)],
      ["S/N", num(det.snr, 1)],
      ["elongation", num(det.elongation, 2)],
      ["sign", det.sign === 1 ? "+1 (appeared / brightened)"
        : (det.sign === -1 ? "−1 (faded)" : "—")],
      det.on_edge ? ["on frame edge", "yes — measurement is less reliable"] : null,
      ex ? ["exposure", esc(ex.key || "")] : null,
      ex && ex.ut_date ? ["night", esc(ex.ut_date)] : null
    ]);

    html += '<div class="svy-sec">Motion branch (DeepStreaks)</div>';
    html += det.streak_route ? dl([
      ["route", esc(det.streak_route)],
      ["streak angle", num(det.streak_pa, 1) + "°"],
      ["novelty", noveltyText(det)],
      det.nearest_sep_arcsec !== null && det.nearest_sep_arcsec >= 0
        ? ["nearest known", num(det.nearest_sep_arcsec, 1) + "″ away"] : null
    ]) : '<div class="banner">Not run for this detection — it was not elongated ' +
      "enough to enter the streak branch.</div>";

    html += '<div class="svy-sec">Point-source branch</div>';
    if (det.braai_p_real === null || det.braai_p_real === undefined) {
      html += '<div class="banner">Not run for this exposure. This is the absence ' +
        "of a test, <b>not</b> a bogus verdict.</div>";
    } else {
      var p = num(det.braai_p_real, 4);
      var typeVal = det.type ? esc(det.type) : "—";
      if (det.type && det.type_calibrated === false) {
        typeVal = '<span class="strike">' + typeVal + "</span> ranking only, " +
          "uncalibrated";
      }
      html += dl([
        ["P(real), braai", p + (det.braai_pass ? " — passes" : " — below threshold")],
        ["stamp source", det.braai_stamp_source === "native"
          ? "ZTF's own alert stamp"
          : "our cutout — recall here is limited by registration dipoles"],
        ["type", typeVal],
        det.type_path ? ["typed by", esc(det.type_path)] : null
      ]);
    }

    html += '<div class="svy-sec">Verdict</div>' + dl([
      ["final", det.final_verdict
        ? esc(det.final_verdict)
        : "no verdict — the classification branch was not run for this exposure"],
      det.track_uid ? ["part of track", esc(det.track_uid)] : null
    ]);

    bodyEl.innerHTML = html;
    drawer.classList.add("open");
  }

  window.addEventListener("ztf:detection-click", render);
})();
