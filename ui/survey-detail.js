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

  /* Both pages that open this drawer live in ui/, so one relative prefix serves
     both. Exposed as a global override for any future page at a different depth. */
  var THUMB_BASE = window.__svyThumbBase || ((window.__ztfDataBase || "") + "data/survey/");

  var drawer, thumbEl, figEl, capEl, noStampEl, bodyEl, titleEl;
  var openedAt = 0;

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
      '<figure id="svy-fig"><img id="svy-thumb" alt="cutout stamps around this ' +
      'detection"><figcaption class="chan"></figcaption>' +
      '<div class="chan-note">63×63 px each, cut on this detection\'s sky ' +
      'position. Same scale in every panel.</div></figure>' +
      '<div id="svy-nostamp" class="banner"></div>' +
      '<div id="svy-body"></div>';
    document.body.appendChild(drawer);
    thumbEl = drawer.querySelector("#svy-thumb");
    figEl = drawer.querySelector("#svy-fig");
    capEl = drawer.querySelector("#svy-fig .chan");
    noStampEl = drawer.querySelector("#svy-nostamp");
    bodyEl = drawer.querySelector("#svy-body");
    titleEl = drawer.querySelector("#svy-title");

    drawer.querySelector("#svy-close").addEventListener("click", close);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") close();
    });
    document.addEventListener("click", function (e) {
      // The click that OPENS the drawer must not also close it. That was invisible
      // while the only emitter was a .row element, but a click on a detection marker
      // lands on the Aladin canvas, which is "outside" by every test here — the
      // drawer opened on mousedown and shut again on the matching click. Ignore
      // document clicks for a moment after an open instead of whitelisting the
      // canvas, so clicking empty sky still dismisses.
      if (Date.now() - openedAt < 350) return;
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

  /* Channel captions. The strip is NOT always three panels: a streaks_only harvest
     downloads only the difference, and ZTF's cached reference exists for most cells
     but not all — so the caption is generated from the channel list the exporter
     recorded for that image, never assumed. Claiming a "science · reference ·
     difference" triplet over a two-panel image would be the caption lying about the
     pixels, which is the one thing this page must not do. */
  var CHAN_NAME = {
    sci: ["science", "this night"],
    ref: ["reference", "ZTF's deep co-add"],
    diff: ["difference", "what changed"]
  };
  var CHAN_LONG = {
    sci: "science frame from the night this detection was made",
    ref: "ZTF's deep reference co-add of the same sky",
    diff: "difference: amber where flux appeared, cyan where it faded"
  };

  function setThumb(thumb, channels) {
    if (!thumb) {
      figEl.style.display = "none";
      thumbEl.removeAttribute("src");
      /* Say WHY there is no picture. The only exposures that cannot produce one are
         the legacy `quadrant_ambiguous` runs, whose (ccdid, qid) label predates the
         resolve_local fix — no file on disk can be identified as theirs, and a
         relaxed match would show a DIFFERENT quadrant, i.e. a different patch of
         sky, with nothing on screen to reveal the substitution. Blank silence would
         read as "the pipeline never looked". */
      noStampEl.style.display = "";
      noStampEl.textContent = "No cutout for this detection — its exposure's " +
        "images could not be identified on disk (a legacy run with an untrustworthy " +
        "quadrant label). The measurement below is still this detection's own.";
      return;
    }
    noStampEl.style.display = "none";
    figEl.style.display = "";
    thumbEl.src = THUMB_BASE + thumb;
    var ch = (channels && channels.length) ? channels : ["diff"];
    // one caption cell per panel, on a grid of the same column count, so a label sits
    // under the panel it names instead of a run-on list the reader has to count off
    capEl.style.gridTemplateColumns = "repeat(" + ch.length + ", 1fr)";
    capEl.innerHTML = ch.map(function (c) {
      var n = CHAN_NAME[c] || [c, ""];
      return "<span><b>" + esc(n[0]) + "</b>" +
        (n[1] ? "<i>" + esc(n[1]) + "</i>" : "") + "</span>";
    }).join("");
    thumbEl.alt = ch.map(function (c) { return CHAN_LONG[c] || c; }).join("; ") +
      ". 63 by 63 pixels each, centred on this detection's sky position.";
  }

  function render(ev) {
    var det = ev.detail.detection || ev.detail;
    var ex = ev.detail.exposure;
    if (!drawer) build();

    titleEl.textContent = det.row_id || ev.detail.row_id || "detection";
    var cat = det.category || "none";
    /* The real/bogus verdict leads, because that is the first question a reader has
       and the map now encodes it in the marker shape. It is stated WITH the branch
       that decided: "bogus" alone would read as "not a real object", when almost
       every bogus row here is only the streak cascade saying "not a real streak". */
    var rn = det.realness || "unevaluated";
    var head = {
      real: ["REAL", "A model accepted this detection"],
      bogus: ["bogus", "A model rejected this detection"],
      unevaluated: ["not evaluated", "No real/bogus branch ever looked at this detection"]
    }[rn];
    var why = det.realness_by;
    // the axis is deliberately silent on streak candidates; the category is not
    if (rn === "unevaluated" && (cat === "candidate" || cat === "recovery")) {
      head = [cat, cat === "recovery"
        ? "Linked into a track that matches a catalogued object"
        : "The streak cascade accepted this as a streak"];
      why = cat === "recovery" ? null : "unconfirmed until it links into a track";
    }
    drawer.querySelector("#svy-banner").innerHTML =
      '<div class="verdict-head" data-real="' + esc(rn) + '">' +
      '<span class="realness" data-real="' + esc(head[0] === "REAL" ? "real" : head[0]) +
      '">' + esc(head[0]) + "</span><span>" + esc(head[1]) +
      (why ? " — " + esc(why) : "") + "</span></div>" +
      '<div class="banner" data-cat="' + esc(cat) + '">' + esc(BANNER[cat] || "") +
      "</div>";

    setThumb(det.thumb || ev.detail.thumb,
             det.thumb_channels || ev.detail.thumb_channels);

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
    openedAt = Date.now();
  }

  window.addEventListener("ztf:detection-click", render);
})();
