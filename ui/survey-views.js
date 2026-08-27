/* survey-views.js — the cross-survey questions a per-exposure shard cannot answer.
 *
 * Each view is one small precomputed file written by ui/build_survey.py. Clicking a
 * row flies the map there and opens the same detail drawer, so the two entry points
 * (map and views) converge on one presentation.
 *
 * The three honesty categories get their own tabs and their own coloured notes; they
 * are never merged into one "results" list. `unchecked` is deliberately its own tab
 * so a SkyBoT outage is browsable as UNKNOWN and can never be read as a candidate.
 */
(function () {
  "use strict";
  if (window.__svyViewsBooted) return;
  window.__svyViewsBooted = true;

  // order matters: the honest framing reads recoveries -> candidates -> verdicts
  var VIEWS = [
    { key: "recoveries", label: "Recoveries", cls: "recovery", kind: "track" },
    { key: "candidates", label: "Candidates", cls: "candidate", kind: "det" },
    { key: "tracks_unconfirmed", label: "Unconfirmed tracks", cls: "candidate", kind: "track" },
    { key: "verdicts", label: "Verdicts", cls: "verdict", kind: "det" },
    { key: "top_snr", label: "Brightest", cls: "", kind: "det" },
    { key: "nights", label: "By night", cls: "", kind: "night" },
    { key: "unchecked", label: "Novelty unchecked", cls: "unchecked", kind: "det" }
  ];

  var cache = {};

  function esc(s) {
    return String(s === null || s === undefined ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function num(v, nd) {
    return (v === null || v === undefined) ? "—" : Number(v).toFixed(nd || 2);
  }

  function detRow(r, cls) {
    var bits = [];
    if (r.snr !== null) bits.push("S/N " + num(r.snr, 1));
    if (r.ut_date) bits.push(esc(r.ut_date));
    if (r.novelty_status === "unchecked") bits.push("novelty not checked");
    else if (r.novelty_status) bits.push("novelty: " + r.novelty_status);
    if (r.nearest_known) bits.push("near " + esc(r.nearest_known));
    if (r.braai_p_real !== null && r.braai_p_real !== undefined) {
      bits.push("P(real) " + num(r.braai_p_real, 3));
    }
    // same real/bogus badge the map and the exposure list use, so the three entry
    // points never disagree about what a detection is
    var rn = r.realness || "unevaluated";
    var RN = { real: "REAL", bogus: "bogus", unevaluated: "not evaluated" };
    // same rule as survey-list.js: when the real/bogus axis is silent but the category
    // is not, the category speaks - a SHORT candidate was evaluated, just on a
    // different question, and "not evaluated" beside SHORT_NEA_CANDIDATE reads wrong
    var bCls = rn, bText = RN[rn] || rn;
    var bWhy = r.realness_by || "no branch produced a real/bogus judgement";
    if (rn === "unevaluated" && (r.category === "candidate" || r.category === "recovery")) {
      bCls = r.category; bText = r.category;
      bWhy = r.category === "recovery"
        ? "linked into a track that matches a catalogued object"
        : "the streak cascade accepted it as a streak — unconfirmed until it links";
    }
    return '<div class="row" data-cat="' + esc(cls || "none") + '" data-real="' +
      esc(rn) + '" data-ra="' + r.ra +
      '" data-dec="' + r.dec + '" data-exp="' + r.exposure_id + '" data-uid="' +
      esc(r.det_uid) + '">' +
      '<div class="row-top"><span class="row-id">' + esc(r.row_id) + "</span>" +
      '<span class="realness" data-real="' + esc(bCls) + '" title="' + esc(bWhy) +
      '">' + esc(bText) + "</span></div>" +
      '<div class="row-sub">' + esc(r.final_verdict || r.streak_route || "") + "</div>" +
      '<div class="row-sub">' + bits.join(" · ") + "</div></div>";
  }

  function trackRow(t, cls) {
    // A recovery names its object and its rate agreement: that is what makes it a
    // validation rather than a claim.
    var bits = [t.n_det + " detections", t.n_fields + " fields",
      num(t.arc_min, 1) + " min arc", num(t.rate_arcsec_hr, 0) + "″/hr"];
    var sub = t.honesty_class === "recovery"
      ? "matches " + esc(t.nearest_known) + " · rate ratio " + num(t.rate_ratio, 2)
      : (t.honesty_class === "unchecked"
        ? "novelty not checked (SkyBoT unreachable)"
        : "no catalogue match — unconfirmed, not a discovery");
    return '<div class="row" data-cat="' + esc(cls) + '" data-ra="' + t.ra +
      '" data-dec="' + t.dec + '">' +
      '<div class="row-top"><span class="row-id">' + esc(t.ut_date) + "</span>" +
      '<span class="cat" data-cat="' + esc(cls) + '">' + esc(t.honesty_class) +
      "</span></div>" +
      '<div class="row-sub">' + sub + "</div>" +
      '<div class="row-sub">' + bits.join(" · ") + "</div></div>";
  }

  function nightRow(n) {
    return '<div class="row" data-cat="none">' +
      '<div class="row-top"><span class="row-id">' + esc(n.ut_date) + "</span>" +
      "<span>" + n.n_exposures + " exposures</span></div>" +
      '<div class="row-sub">' + n.n_detections.toLocaleString() + " detections · " +
      n.n_short + " candidates · " + n.n_tracks + " tracks</div></div>";
  }

  function render(view, payload) {
    var body = document.getElementById("view-body");
    if (!body) return;
    var rows = payload.rows || [];
    var html = '<p class="view-note"' + (view.cls ? ' data-cls="' + view.cls + '"' : "") +
      ">" + esc(payload.note || "") + "</p>";
    if (!rows.length) {
      html += '<div class="empty">Nothing in this category.</div>';
    } else {
      html += rows.map(function (r) {
        if (view.kind === "track") return trackRow(r, view.cls || "none");
        if (view.kind === "night") return nightRow(r);
        return detRow(r, view.cls);
      }).join("");
      var t = payload.truncated || {};
      if (t.shown < t.total) {
        html += '<div class="truncnote">Showing ' + t.shown + " of " + t.total +
          ".</div>";
      }
    }
    body.innerHTML = html;

    body.querySelectorAll(".row").forEach(function (el, i) {
      var ra = parseFloat(el.getAttribute("data-ra"));
      var dec = parseFloat(el.getAttribute("data-dec"));
      if (isNaN(ra) || isNaN(dec)) return;
      /* The row's own record, kept by index rather than re-read from attributes:
         the drawer wants the whole detection (cutout, channels, every branch), and
         a track/night row has no detection behind it at all. */
      var rec = (view.kind === "track" || view.kind === "night") ? null : rows[i];
      el.addEventListener("click", function () {
        window.dispatchEvent(new CustomEvent("ztf:detection-navigate", {
          detail: { ra: ra, dec: dec, fov: 1.0, row_id: el.getAttribute("data-uid") }
        }));
        var exp = el.getAttribute("data-exp");
        if (exp && window.__svySelectExposure) {
          window.__svySelectExposure(parseInt(exp, 10));
        }
        /* Open the same drawer the map and the exposure list open, so a reader who
           arrives from Candidates or Brightest sees the cutout too. Before this,
           these rows only flew the map somewhere and the pixels stayed hidden. */
        if (rec && window.__svyEmitDetection) {
          window.__svyEmitDetection(rec, rec.exposure_id ? {
            id: rec.exposure_id, key: rec.science_filefracday
              ? String(rec.science_filefracday) : null, ut_date: rec.ut_date
          } : null);
        }
      });
    });
  }

  function select(key) {
    var view = VIEWS.filter(function (v) { return v.key === key; })[0];
    if (!view) return;
    document.querySelectorAll("#view-tabs .vtab").forEach(function (b) {
      b.setAttribute("aria-selected", String(b.getAttribute("data-key") === key));
    });
    if (cache[key]) return render(view, cache[key]);
    fetch((window.__ztfDataBase || "") + "data/survey/views/" + key + ".json")
      .then(function (r) { return r.json(); })
      .then(function (p) { cache[key] = p; render(view, p); })
      .catch(function () {
        var body = document.getElementById("view-body");
        if (body) body.innerHTML = '<div class="empty">This view has not been ' +
          "exported yet — run ui/build_survey.py.</div>";
      });
  }

  function boot() {
    var tabs = document.getElementById("view-tabs");
    if (!tabs) return;
    tabs.innerHTML = VIEWS.map(function (v) {
      return '<button class="vtab" data-key="' + v.key + '" aria-selected="false">' +
        esc(v.label) + "</button>";
    }).join("");
    tabs.querySelectorAll(".vtab").forEach(function (b) {
      b.addEventListener("click", function () { select(b.getAttribute("data-key")); });
    });
    select("recoveries");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
