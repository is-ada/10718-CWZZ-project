"""Part 3 pilot as a Google Apps Script web app: one link for everyone, random assignment on entry,
answers saved to the Google Sheet that the script belongs to.

    python scripts/pilot_webapp.py      # -> results/ml_v2/pilot/webapp/Code.gs

Setup, once (free with a personal Google account): create a Google Sheet; Extensions > Apps Script;
replace the contents of Code.gs with the generated file and save; choose setup in the function menu and
press Run (authorizes the script and creates the sheets); Deploy > New deployment > Web app, Execute as:
Me, Who has access: Anyone; Deploy. Everyone gets the same /exec link. To change the code later without
changing the link: Deploy > Manage deployments > edit > Version: New version.

Assignment: pressing Start gives the participant the next arm in a concealed list of random blocks of
four (two ml, two control) and logs slot, token and arm in the "assignments" sheet. The list and a
preview key are random and kept in webapp/secrets.json, so rebuilding keeps them (the folder is
gitignored). The token is kept in the browser and in the page address (?t=...), so reloading or reopening does not
assign again even where the browser drops the storage (Safari keeps it only until it quits), and the
server shows "thank you" to a token that has already submitted. The server sends only the
participant's own version: for control, the label data, the label code and the trust question are cut
out (template code between /*ML{*/ and /*}ML*/), and the build checks that nothing about the label is
left. Finishing writes one row to "responses"; if that fails the page offers to retry and shows an answer
code for scripts/pilot_collect.py. Preview links (<exec>?preview=<key>&arm=ml or &arm=control) show either
version without using a slot and write to the "preview" sheet.
"""
from __future__ import annotations

import json
import re
import secrets
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results/ml_v2/pilot"
OUT = PILOT / "webapp"
STUDY = "flight-choice-pilot-2026"
LABEL = "Lowest predicted disruption risk among these flights"  # Part 2 wording
BLOCKS = 25  # 100 slots in balanced blocks; later entrants get a coin flip
AIRPORTS = {"ATL": "Atlanta", "ATW": "Appleton", "BOS": "Boston", "BWI": "Baltimore", "CLT": "Charlotte",
            "DCA": "Washington Reagan", "DEN": "Denver", "DFW": "Dallas/Fort Worth", "DTW": "Detroit",
            "EWR": "Newark", "FLL": "Fort Lauderdale", "HNL": "Honolulu", "HPN": "White Plains", "IAD": "Washington Dulles",
            "IAH": "Houston", "ICT": "Wichita", "IND": "Indianapolis", "JFK": "New York JFK", "LAS": "Las Vegas",
            "LAX": "Los Angeles", "LGA": "New York LaGuardia", "MCO": "Orlando", "MDW": "Chicago Midway", "MIA": "Miami",
            "MKE": "Milwaukee", "MSP": "Minneapolis", "ORD": "Chicago O'Hare", "PHL": "Philadelphia", "PHX": "Phoenix",
            "PIT": "Pittsburgh", "RDU": "Raleigh-Durham", "SAN": "San Diego", "SEA": "Seattle", "SFO": "San Francisco",
            "SLC": "Salt Lake City", "STL": "St. Louis", "TPA": "Tampa", "SAF": "Santa Fe", "BIS": "Bismarck",
            "OKC": "Oklahoma City", "TUS": "Tucson", "RNO": "Reno", "SJU": "San Juan"}
ML_BLOCK = re.compile(r"/\*ML\{\*/(.*?)/\*\}ML\*/", re.S)
# "label" alone is fine (HTML <label> elements); these are not.
CONTROL_FORBIDDEN = ["label_text", "o.label", "the label", "trust", "tag", "SHIELD", "cancel", "delay", "p_ml",
                     "ml_label", "control", "model", "score", "ML{", "}ML", "lowest", "predicted", "disruption",
                     "risk"]


def trips(sets: pd.DataFrame, ml: bool) -> list[dict]:
    out = []
    for i, s in sets.sort_values(["set", "option"]).groupby("set", sort=True):
        f = s.iloc[0]
        options = []
        for _, r in s.iterrows():
            o = {"option": r.option, "airline": r.airline, "flight": f"{r.carrier} {r.flight_number}",
                 "departs": r.departs, "arrives": r.arrives,
                 # Arrival earlier than departure means the next day (times are local; none of these
                 # flights crosses midnight westbound).
                 "next_day": bool(r.arrives < r.departs), "on_time": int(r.on_time_pct)}
            if ml and bool(r.ml_label):
                o["label"] = True
            options.append(o)
        missing = {f.origin, f.destination} - AIRPORTS.keys()
        assert not missing, f"add city names for {missing}"
        out.append({"set": int(i), "origin": f.origin, "origin_name": AIRPORTS[f.origin],
                    "destination": f.destination, "destination_name": AIRPORTS[f.destination],
                    "day": f.weekday, "period": f.period, "options": options})
    return out


def load_secrets() -> dict:
    """The allocation list and preview key, made once; later builds only append blocks."""
    path = OUT / "secrets.json"
    s = json.loads(path.read_text()) if path.exists() else {"sequence": [], "preview_key": secrets.token_hex(8)}
    rng = secrets.SystemRandom()
    while len(s["sequence"]) < 4 * BLOCKS:
        block = ["ml", "ml", "control", "control"]
        rng.shuffle(block)
        s["sequence"] += block
    path.write_text(json.dumps(s, indent=1))
    return s


def js(value) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def main():
    sets = pd.read_csv(PILOT / "sets.csv")
    assert sets.groupby("set").ml_label.sum().eq(1).all(), "every set needs exactly one labeled option"
    OUT.mkdir(parents=True, exist_ok=True)
    sec = load_secrets()
    t_ml, t_control = trips(sets, True), trips(sets, False)
    start = START_HTML.replace("__STUDY__", STUDY).replace("__N__", str(len(t_ml))).replace("__BASE_CSS__", BASE_CSS)
    # What a control participant can ever receive: the start page and the control form.
    control = start + ML_BLOCK.sub("", FORM_CSS) + ML_BLOCK.sub("", FORM_JS) + js(t_control)
    bad = [w for w in CONTROL_FORBIDDEN + [LABEL] if w.lower() in control.lower()]
    assert not bad, f"control version mentions {bad}"
    ml = ML_BLOCK.sub(r"\1", FORM_JS)
    assert "label_text" in ml and "trust" in ml and LABEL not in ml
    header = (["submitted_at", "slot", "arm", "token"] + [f"set_{t['set']}" for t in t_ml]
              + ["looked_up", "knew", "trust", "label_reason", "seconds", "reasons", "trip_seconds", "code"])
    code = CODE_GS
    for k, v in {"__RESPONSE_HEADER__": js(header), "__STUDY__": js(STUDY), "__SEQUENCE__": js(sec["sequence"]), "__PREVIEW_KEY__": js(sec["preview_key"]),
                 "__LABEL__": js(LABEL), "__TRIPS_ML__": js(t_ml), "__TRIPS_CONTROL__": js(t_control),
                 "__START_HTML__": js(start), "__FORM_CSS__": js(FORM_CSS), "__FORM_JS__": js(FORM_JS)}.items():
        assert code.count(k) == 1, k
        code = code.replace(k, v)
    (OUT / "Code.gs").write_text(code)
    print(f"wrote {OUT / 'Code.gs'} ({len(code) / 1024:.0f} KB); first block: {sec['sequence'][:4]}")
    print(f"preview links: <exec URL>?preview={sec['preview_key']}&arm=ml  and  &arm=control")


CODE_GS = r"""// Flight choice study (Part 3 pilot): Google Apps Script web app.
// Generated by scripts/pilot_webapp.py; paste over Code.gs in the Apps Script project of a Google Sheet.
// Then choose "setup" in the function menu and press Run once (authorizes and creates the sheets), and
// Deploy > New deployment > Web app, Execute as: Me, Who has access: Anyone. Test only with the preview
// links: every Start on the real link uses a slot of the allocation list.

var STUDY = __STUDY__;
var SEQUENCE = __SEQUENCE__;  // concealed allocation list: random blocks of four
var PREVIEW_KEY = __PREVIEW_KEY__;
var LABEL_TEXT = __LABEL__;
var TRIPS_ML = __TRIPS_ML__;
var TRIPS_CONTROL = __TRIPS_CONTROL__;
var START_HTML = __START_HTML__;
var FORM_CSS = __FORM_CSS__;
var FORM_JS = __FORM_JS__;
var HEADERS = {assignments: ["slot", "token", "arm", "assigned_at"], responses: __RESPONSE_HEADER__};
HEADERS.preview = HEADERS.responses;

// Run once from the editor. Web apps may not see the active spreadsheet, so its id is stored.
function setup() {
  var book = SpreadsheetApp.getActiveSpreadsheet();
  if (book) PropertiesService.getScriptProperties().setProperty("SHEET_ID", book.getId());
  ["assignments", "responses", "preview"].forEach(function (n) { sheet_(n); });
  return "ready";
}

function doGet(e) {
  var p = (e && e.parameter) || {};
  var preview = p.preview === PREVIEW_KEY && (p.arm === "ml" || p.arm === "control")
    ? "preview-" + p.arm + "-" + PREVIEW_KEY : "";
  var html = START_HTML.replace("__PREVIEW__", function () { return JSON.stringify(preview); });
  return HtmlService.createHtmlOutput(html)
    .setTitle("Flight choice study")
    .addMetaTag("viewport", "width=device-width, initial-scale=1");
}

// Called by the page (google.script.run). Names ending in _ cannot be called from the page.
function assign() {
  return withLock_(function () {
    var props = PropertiesService.getScriptProperties();
    var slot = Number(props.getProperty("next_slot") || 1);
    var arm = slot <= SEQUENCE.length ? SEQUENCE[slot - 1] : (Math.random() < 0.5 ? "ml" : "control");
    var token = Utilities.getUuid();
    sheet_("assignments").appendRow([slot, token, arm, new Date()]);
    props.setProperty("next_slot", String(slot + 1));
    return token;
  });
}

function getForm(token) {
  var a = find_(token);
  if (!a) throw new Error("unknown token");
  var ml = a.arm === "ml";
  var data = {study: STUDY, token: token, trips: ml ? TRIPS_ML : TRIPS_CONTROL};
  if (ml) data.label_text = LABEL_TEXT;
  if (a.preview) data.preview = "Preview (" + a.arm + " version): answers go to the preview sheet.";
  else if (submitted_(token)) data.done = true;
  return {css: strip_(FORM_CSS, ml), js: strip_(FORM_JS, ml), data: data};
}

function submit(token, code) {
  var a = find_(token);
  if (!a) throw new Error("unknown token");
  if (typeof code !== "string" || code.length > 20000) throw new Error("bad code");
  var c = JSON.parse(code);
  if (c.token !== token) throw new Error("token mismatch");
  // Only known values reach the sheet (a cell starting with "=" would become a formula).
  var row = [new Date(), a.slot, a.arm, token];
  for (var i = 0; i < TRIPS_ML.length; i++) {
    var choice = c.choices && c.choices[String(TRIPS_ML[i].set)];
    var options = TRIPS_ML[i].options.map(function (o) { return o.option; });
    if (options.indexOf(choice) < 0) throw new Error("bad answer");
    row.push(choice);
  }
  var yesno = ["yes", "no"];
  if (yesno.indexOf(c.looked_up) < 0 || yesno.indexOf(c.knew) < 0) throw new Error("bad answer");
  var trust = a.arm === "ml" ? c.trust : undefined;
  if (a.arm === "ml" && [1, 2, 3, 4, 5].indexOf(trust) < 0) throw new Error("bad answer");
  var labelReason = a.arm === "ml" && c.label_reason ? JSON.stringify(String(c.label_reason).slice(0, 300)) : "";
  row.push(c.looked_up, c.knew, trust === undefined ? "" : trust, labelReason,
           Math.max(0, Math.round(Number(c.seconds) || 0)),
           JSON.stringify(c.reasons || {}), JSON.stringify(c.trip_seconds || {}), code);
  return withLock_(function () {
    if (!a.preview && submitted_(token)) return "ok";  // a resend after a lost reply
    sheet_(a.preview ? "preview" : "responses").appendRow(row);
    return "ok";
  });
}

function find_(token) {
  if (typeof token !== "string") return null;
  var m = /^preview-(ml|control)-(.+)$/.exec(token);
  if (m) return m[2] === PREVIEW_KEY ? {slot: 0, arm: m[1], preview: true} : null;
  var rows = sheet_("assignments").getDataRange().getValues();
  for (var i = 1; i < rows.length; i++) {
    if (rows[i][1] === token) return {slot: rows[i][0], arm: rows[i][2], preview: false};
  }
  return null;
}

function submitted_(token) {
  var rows = sheet_("responses").getDataRange().getValues();
  for (var i = 1; i < rows.length; i++) if (rows[i][3] === token) return true;
  return false;
}

function strip_(s, ml) {
  return s.replace(/\/\*ML\{\*\/([\s\S]*?)\/\*\}ML\*\//g, ml ? "$1" : "");
}

function sheet_(name) {
  var id = PropertiesService.getScriptProperties().getProperty("SHEET_ID");
  var book = id ? SpreadsheetApp.openById(id) : SpreadsheetApp.getActiveSpreadsheet();
  var sheet = book.getSheetByName(name);
  if (!sheet) {
    sheet = book.insertSheet(name);
    sheet.appendRow(HEADERS[name]);
  }
  return sheet;
}

function withLock_(fn) {
  var lock = LockService.getScriptLock();
  lock.waitLock(30000);
  try {
    var result = fn();
    SpreadsheetApp.flush();  // commit before another execution can read the sheet
    return result;
  } finally { lock.releaseLock(); }
}
"""

BASE_CSS = """:root{--bg:#f6f7f9;--card:#fff;--ink:#1b1f24;--muted:#5d6670;--line:#d9dde3;--accent:#1f5fbf;
--accent-ink:#fff;--sel:#eaf1fc;--ok:#0f6b4f;--ok-bg:#e3f4ec;--warn:#9a5b00;--shadow:0 1px 2px rgba(0,0,0,.06)}
@media (prefers-color-scheme:dark){:root{--bg:#14171b;--card:#1d2127;--ink:#e6e8eb;--muted:#a1a9b3;
--line:#343a42;--accent:#6ea3ff;--accent-ink:#0b1220;--sel:#1f2b3f;--ok:#7ad9b0;--ok-bg:#173328;
--warn:#f0b35a;--shadow:none}}
*{box-sizing:border-box}
html,body{background:var(--bg)}
body{margin:0;color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
-webkit-text-size-adjust:100%}
main{max-width:560px;margin:0 auto;padding:20px 16px 40px}
h1{font-size:1.5rem;line-height:1.25;margin:8px 0 12px}
h2{font-size:1.15rem;line-height:1.35;margin:0 0 4px}
p{margin:0 0 12px}
ul{margin:0 0 16px;padding-left:20px}
li{margin:4px 0}
.muted{color:var(--muted)}
.small{font-size:.875rem}
.note{background:var(--ok-bg);color:var(--ok);border-radius:8px;padding:6px 10px;font-size:.85rem;margin:0 0 12px}
.progress{display:flex;align-items:center;gap:10px;margin:4px 0 16px;color:var(--muted);font-size:.875rem}
.bar{flex:1;height:6px;background:var(--line);border-radius:3px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--accent);border-radius:3px}
fieldset{border:0;margin:0;padding:0;min-width:0}
legend{padding:0;margin-bottom:12px;width:100%}
.route,.line,.times,.opt .top{display:block}
.route{font-size:1.15rem;font-weight:600}
.opt{display:block;position:relative;background:var(--card);border:1.5px solid var(--line);border-radius:12px;
padding:12px 14px 12px 46px;margin:0 0 10px;cursor:pointer;box-shadow:var(--shadow)}
.opt input{position:absolute;left:16px;top:16px;width:20px;height:20px;margin:0;accent-color:var(--accent)}
.opt.sel{border-color:var(--accent);background:var(--sel)}
.opt:has(input:focus-visible){outline:3px solid var(--accent);outline-offset:2px}
.opt .top{display:flex;justify-content:space-between;gap:8px;font-weight:600}
.opt .times{font-size:1.05rem;font-variant-numeric:tabular-nums;margin:2px 0}
.opt .times sup{font-size:.7rem;color:var(--warn);font-weight:600}
.letter{color:var(--muted);font-weight:600}
label.field{display:block;font-size:.9rem;color:var(--muted);margin:14px 0 4px}
input[type=text],textarea{width:100%;font:inherit;color:var(--ink);background:var(--card);border:1.5px solid var(--line);
border-radius:10px;padding:10px 12px}
input[type=text]:focus,textarea:focus{outline:3px solid var(--accent);outline-offset:1px}
.q{background:var(--card);border:1.5px solid var(--line);border-radius:12px;padding:12px 14px;margin:0 0 12px}
.q legend{font-weight:600;margin-bottom:6px;float:left;width:100%}
.q .choices{clear:both}
.choices{display:flex;flex-wrap:wrap;gap:8px}
.choices label{display:inline-flex;align-items:center;gap:6px;border:1.5px solid var(--line);border-radius:999px;
padding:6px 14px;cursor:pointer}
.choices label.sel{border-color:var(--accent);background:var(--sel)}
.choices input{accent-color:var(--accent);margin:0}
.nav{display:flex;gap:10px;margin-top:18px}
button{font:inherit;font-weight:600;border-radius:10px;padding:12px 18px;cursor:pointer;border:1.5px solid var(--line);
background:var(--card);color:var(--ink);min-height:48px}
button.primary{flex:1;background:var(--accent);border-color:var(--accent);color:var(--accent-ink)}
button:disabled{opacity:.45;cursor:not-allowed}
button:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
button,.opt,.choices label{touch-action:manipulation}
textarea.code{display:block;width:100%;height:10.5em;resize:vertical;word-break:break-all;overflow-wrap:anywhere;
font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;margin:0 0 4px}
.status{min-height:1.5em;font-size:.9rem;color:var(--ok)}
.warn{color:var(--warn);font-weight:600}"""

# Arm-specific styles (sent with the form; the ML block is removed for control).
FORM_CSS = """/*ML{*/.opt .tag{display:flex;width:fit-content;align-items:center;gap:6px;margin-top:8px;padding:3px 10px 3px 8px;
border-radius:999px;background:var(--ok-bg);color:var(--ok);font-size:.85rem;font-weight:600;line-height:1.3}
.opt .tag svg{flex:none}/*}ML*/"""

START_HTML = r"""<!doctype html>
<html lang="en">
<head>
<base target="_top">
<meta charset="utf-8">
<meta name="robots" content="noindex">
<style>
__BASE_CSS__
</style>
</head>
<body>
<main id="app" aria-live="polite"><h1>Flight choice study</h1><p class="muted">Loading&hellip;</p></main>
<script>
(function () {
  "use strict";
  var PREVIEW = __PREVIEW__;
  var TKEY = "fcs:__STUDY__:token";
  var TOKEN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
  var app = document.getElementById("app");
  var STORE = (function () {
    try { localStorage.setItem(TKEY + ":probe", "1"); localStorage.removeItem(TKEY + ":probe"); return true; }
    catch (e) { return false; }
  })();
  function stored() { try { return localStorage.getItem(TKEY); } catch (e) { return null; } }
  function keep(t) { try { localStorage.setItem(TKEY, t); } catch (e) { /* storage blocked */ } }
  function forget() { try { localStorage.removeItem(TKEY); } catch (e) { /* storage blocked */ } }
  function status(text) { var s = document.getElementById("status"); if (s) s.textContent = text; }
  function problem(text) {
    app.innerHTML = "<h1>Flight choice study</h1><p class=\"warn\">Something went wrong: " +
      String(text).replace(/[&<>]/g, "") + "</p><p>Please reload this page in a minute, or open the link in a " +
      "private (incognito) window. If it keeps happening, tell the person who invited you.</p>";
  }

  function intro() {
    app.innerHTML = "<h1>Flight choice study</h1>" +
      "<p>You will see __N__ trips. For each one, pick the nonstop flight you would book.</p>" +
      "<ul><li>Assume the fares are the same.</li>" +
      "<li>Answer only from what is shown. Please do not look up these flights, the weather or the news.</li>" +
      "<li>There are no right or wrong answers. It takes about 5 minutes.</li>" +
      "<li>All times are local.</li></ul>" +
      (STORE ? "<p class=\"muted small\">Your answers are saved when you finish.</p>"
        : "<p class=\"warn\">This browser will not keep your progress. Please finish in one go and do not reload the page.</p>") +
      "<div class=\"nav\"><button type=\"button\" class=\"primary\" id=\"start\">Start</button></div>" +
      "<p class=\"status\" id=\"status\" role=\"status\"></p>";
    var button = document.getElementById("start");
    button.onclick = function () {
      button.disabled = true;
      status("Starting…");
      if (PREVIEW) { open(PREVIEW); return; }
      google.script.run
        .withSuccessHandler(begin)
        .withFailureHandler(function (e) { problem(e && e.message || e); })
        .assign();
    };
  }

  // Keep the token in the browser and in the address, so reopening the page continues the same person.
  function begin(token) {
    keep(token);
    try { google.script.history.replace(null, {t: token}); } catch (e) { /* address stays as it was */ }
    open(token);
  }

  function open(token) {
    google.script.run
      .withSuccessHandler(mount)
      .withFailureHandler(function (e) {
        var msg = String(e && e.message || e);
        if (!PREVIEW && msg.indexOf("unknown token") >= 0) {
          forget();
          try { google.script.history.replace(null, {}); } catch (err) { /* ignore */ }
          intro();
        } else { problem(msg); }
      })
      .getForm(token);
  }

  function mount(f) {
    var style = document.createElement("style");
    style.textContent = f.css;
    document.head.appendChild(style);
    window.__FORM__ = f.data;
    var script = document.createElement("script");
    script.textContent = f.js;
    try { document.body.appendChild(script); } catch (e) { problem("the form did not load"); return; }
    setTimeout(function () { if (!window.__FORM_OK__) problem("the form did not load"); }, 4000);
  }

  if (PREVIEW) { intro(); return; }
  google.script.url.getLocation(function (loc) {
    var t = loc && loc.parameter && loc.parameter.t;
    if (!TOKEN.test(t || "")) t = stored();
    if (TOKEN.test(t || "")) begin(t); else intro();
  });
})();
</script>
</body>
</html>"""

# The form, sent after the participant is assigned. Code between /*ML{*/ and /*}ML*/ is only in the ML version.
FORM_JS = r"""(function () {
  "use strict";
  var D = window.__FORM__;
  var N = D.trips.length, POST = N + 1, DONE = N + 2;
  // A preview starts fresh on every load; a participant's progress is kept.
  var KEY = "fcs:" + D.study + ":" + D.token + (D.preview ? ":" + Date.now() : "");
  var app = document.getElementById("app");
  var STORE = (function () {
    try { localStorage.setItem(KEY + ":probe", "1"); localStorage.removeItem(KEY + ":probe"); return true; }
    catch (e) { return false; }
  })();
  var S = load() || {step: 1, choices: {}, reasons: {}, post: {}, trip_seconds: {}, started: Date.now(),
                     finished: null, submitted: false};
  var entered = Date.now(), shownAt = 0, sending = false, error = "";
  if (D.done) { S.step = DONE; S.submitted = true; }  // the server already has this person's answers

  function load() { try { return JSON.parse(localStorage.getItem(KEY)); } catch (e) { return null; } }
  function save() { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { /* storage blocked */ } }
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c];
    });
  }
  function leaveTrip() {
    if (S.step >= 1 && S.step <= N) {
      var k = String(D.trips[S.step - 1].set);
      S.trip_seconds[k] = Math.round(((S.trip_seconds[k] || 0) * 1000 + Date.now() - entered) / 100) / 10;
    }
  }
  function go(step) {
    leaveTrip();
    S.step = step;
    entered = Date.now();
    save();
    render();
    window.scrollTo(0, 0);
    var h = app.querySelector("h1,h2,legend");
    if (h) { h.setAttribute("tabindex", "-1"); h.focus({preventScroll: true}); }
  }
  function nav(back, label, enabled) {
    return '<div class="nav">' + (back ? '<button type="button" id="back">Back</button>' : "") +
      '<button type="button" class="primary" id="next"' + (enabled ? "" : " disabled") + ">" + label + "</button></div>";
  }
  function banner() { return D.preview ? '<p class="note">' + esc(D.preview) + "</p>" : ""; }
  /*ML{*/var SHIELD = '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" ' +
    'd="M8 1 2.5 3v4.2c0 3.3 2.3 6.3 5.5 7.3 3.2-1 5.5-4 5.5-7.3V3L8 1Zm-1 9.6L4.6 8.2l1-1L7 8.6l3.4-3.4 1 1L7 10.6Z"/></svg>';/*}ML*/

  function trip(i) {
    var t = D.trips[i - 1], k = String(t.set), chosen = S.choices[k] || "";
    var opts = t.options.map(function (o) {
      var id = "o" + k + o.option;
      return '<label class="opt' + (chosen === o.option ? " sel" : "") + '" for="' + id + '">' +
        '<input type="radio" name="choice" id="' + id + '" value="' + esc(o.option) + '"' +
        (chosen === o.option ? " checked" : "") + ">" +
        '<span class="top"><span>' + esc(o.airline) + " " + esc(o.flight) + '</span><span class="letter">' +
        esc(o.option) + "</span></span>" +
        '<span class="times">' + esc(o.departs) + " &rarr; " + esc(o.arrives) +
        (o.next_day ? ' <sup title="arrives the next day">+1 day</sup>' : "") + "</span>" +
        '<span class="line muted small">On time ' + esc(o.on_time) + "% of the time</span>" +
        /*ML{*/(o.label ? '<span class="tag">' + SHIELD + esc(D.label_text) + "</span>" : "") + /*}ML*/"</label>";
    }).join("");
    app.innerHTML = banner() +
      '<div class="progress"><span>Trip ' + i + " of " + N + '</span><span class="bar"><i style="width:' +
      Math.round(100 * (i - 1) / N) + '%"></i></span></div>' +
      '<fieldset><legend><span class="route">' + esc(t.origin_name) + " (" + esc(t.origin) + ") &rarr; " +
      esc(t.destination_name) + " (" + esc(t.destination) + ")</span>" +
      '<span class="line muted">' + esc(t.day) + ", leaving " + esc(t.period) + "</span></legend>" + opts + "</fieldset>" +
      '<label class="field" for="reason">What mattered most? (optional)</label>' +
      '<input type="text" id="reason" maxlength="200" autocomplete="off" value="' + esc(S.reasons[k] || "") + '">' +
      nav(i > 1, i < N ? "Next" : "Continue", !!chosen);
    var next = document.getElementById("next");
    Array.prototype.forEach.call(app.querySelectorAll('input[name="choice"]'), function (el) {
      el.onchange = function () {
        S.choices[k] = el.value;
        Array.prototype.forEach.call(app.querySelectorAll(".opt"), function (l) {
          l.classList.toggle("sel", l.querySelector("input").checked);
        });
        next.disabled = false;
        save();
      };
    });
    document.getElementById("reason").oninput = function () { S.reasons[k] = this.value; save(); };
    if (i > 1) document.getElementById("back").onclick = function () { go(i - 1); };
    next.onclick = function () { if (S.choices[k]) go(i + 1); };
  }

  function question(name, text, values) {
    return '<fieldset class="q"><legend>' + text + '</legend><div class="choices">' + values.map(function (v) {
      var id = name + "-" + v[0], on = String(S.post[name]) === String(v[0]);
      return '<label for="' + id + '"' + (on ? ' class="sel"' : "") + '><input type="radio" name="' + name +
        '" id="' + id + '" value="' + v[0] + '"' + (on ? " checked" : "") + ">" + v[1] + "</label>";
    }).join("") + "</div></fieldset>";
  }
  var YESNO = [["no", "No"], ["yes", "Yes"]];
  function needed() { return ["looked_up", "knew"/*ML{*/, "trust"/*}ML*/]; }
  function ready() { return needed().every(function (n) { return S.post[n] !== undefined; }); }
  function post() {
    app.innerHTML = banner() + "<h2>Last questions</h2>" +
      question("looked_up", "Did you look up any of these flights, the weather, the news or this project’s files?",
        YESNO) +
      question("knew", "Did you know what this study is testing before you started?", YESNO) +
      /*ML{*/question("trust", "How much do you trust the label “" + esc(D.label_text) +
        "”? (1 = not at all, 5 = completely)", [[1, "1"], [2, "2"], [3, "3"], [4, "4"], [5, "5"]]) +
      '<label class="field" for="label_reason">If you did not choose the labeled flight in some trips, what was ' +
      'the main reason? (optional)</label><input type="text" id="label_reason" maxlength="300" autocomplete="off" ' +
      'value="' + esc(S.post.label_reason || "") + '">' + /*}ML*/
      nav(true, "Finish", ready());
    Array.prototype.forEach.call(app.querySelectorAll("fieldset.q input"), function (el) {
      el.onchange = function () {
        S.post[el.name] = /^[0-9]$/.test(el.value) ? Number(el.value) : el.value;
        Array.prototype.forEach.call(app.querySelectorAll('input[name="' + el.name + '"]'), function (x) {
          x.parentNode.classList.toggle("sel", x.checked);
        });
        document.getElementById("next").disabled = !ready();
        save();
      };
    });
    /*ML{*/document.getElementById("label_reason").oninput = function () { S.post.label_reason = this.value; save(); };/*}ML*/
    document.getElementById("back").onclick = function () { go(N); };
    document.getElementById("next").onclick = function () {
      if (!ready()) return;
      S.finished = Date.now();
      go(DONE);
    };
  }

  function answerCode() {
    var choices = {}, reasons = {};
    D.trips.forEach(function (t) {
      var k = String(t.set);
      choices[k] = S.choices[k];
      if (S.reasons[k] && S.reasons[k].trim()) reasons[k] = S.reasons[k].trim();
    });
    var out = {study: D.study, token: D.token, choices: choices, reasons: reasons,
      looked_up: S.post.looked_up, knew: S.post.knew,
      seconds: Math.round((S.finished - S.started) / 1000), trip_seconds: S.trip_seconds,
      finished_at: new Date(S.finished).toISOString()};
    /*ML{*/out.trust = S.post.trust;
    if (S.post.label_reason && S.post.label_reason.trim()) out.label_reason = S.post.label_reason.trim();/*}ML*/
    // ASCII only, so chat apps that curl quotes or change encodings cannot break the backup code.
    return JSON.stringify(out).replace(/[\u007f-￿]/g, function (c) {
      return "\\u" + ("000" + c.charCodeAt(0).toString(16)).slice(-4);
    });
  }
  function send() {
    sending = true;
    error = "";
    render();
    google.script.run
      .withSuccessHandler(function () { sending = false; S.submitted = true; save(); render(); })
      .withFailureHandler(function (e) { sending = false; error = String(e && e.message || e); render(); })
      .submit(D.token, answerCode());
  }
  function copyText(text, status) {
    function fallback() {
      var ta = document.createElement("textarea");
      ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select();
      var ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      document.body.removeChild(ta);
      status.textContent = ok ? "Copied." : "Could not copy automatically. Please select the code and copy it.";
    }
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(function () { status.textContent = "Copied."; }, fallback);
    } else { fallback(); }
  }
  function done() {
    if (S.submitted) {
      app.innerHTML = banner() + "<h1>Thank you!</h1><p>Your answers have been recorded. You can close this page.</p>";
      return;
    }
    if (sending) {
      app.innerHTML = banner() + "<h1>Saving your answers&hellip;</h1><p class=\"muted\">Please keep this page open.</p>";
      return;
    }
    if (!error) { send(); return; }
    var code = answerCode();
    app.innerHTML = banner() + "<h1>Your answers were not saved yet</h1>" +
      '<p class="warn">' + esc(error) + "</p>" +
      '<div class="nav"><button type="button" class="primary" id="retry">Try again</button></div>' +
      "<p>If it keeps failing, send this code to the person who invited you:</p>" +
      '<textarea class="code" id="code" readonly aria-label="Your answer code">' + esc(code) + "</textarea>" +
      '<div class="nav"><button type="button" id="copy">Copy code</button></div>' +
      '<p class="status" id="status" role="status"></p>';
    var status = document.getElementById("status"), box = document.getElementById("code");
    box.onfocus = function () { box.select(); };
    document.getElementById("retry").onclick = send;
    document.getElementById("copy").onclick = function () { copyText(code, status); };
  }

  function render() {
    shownAt = Date.now();
    if (S.step <= N) trip(Math.max(1, S.step));
    else if (S.step === POST) post();
    else done();
  }
  // A second click of a double click must not land on the next screen (it could pick an option).
  app.addEventListener("click", function (e) {
    if (e.detail > 0 && Date.now() - shownAt < 400) { e.preventDefault(); e.stopPropagation(); }
  }, true);
  // Count time up to a reload, tab switch or close; do not count time while hidden.
  function flush() { leaveTrip(); entered = Date.now(); save(); }
  window.addEventListener("pagehide", flush);
  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "hidden") flush(); else entered = Date.now();
  });
  // Another tab with the same link saved newer progress: show it instead of overwriting it.
  window.addEventListener("storage", function (e) {
    if (e.key !== KEY) return;
    var s = load();
    if (s) { S = s; entered = Date.now(); render(); }
  });
  save();
  render();
  window.__FORM_OK__ = true;
})();"""

if __name__ == "__main__":
    main()
