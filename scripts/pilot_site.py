"""Part 3 pilot web form: one self-contained page per participant, for a static host or to send as a file.

    python scripts/pilot_site.py            # reads results/ml_v2/pilot/{sets,assignment}.csv

Writes results/ml_v2/pilot/site/ (what gets published: index.html, one <token>.html per participant,
.nojekyll) and results/ml_v2/pilot/site_links.csv (who gets which page; gitignored, never published).
Tokens are random and kept in site_links.csv, so rebuilding keeps the links that were sent.

Each page holds only what its participant sees: the six trips in departure order and, on ML-arm pages
only, the label on the model's flight. Code between /*ML{*/ and /*}ML*/ in the template is removed from
control pages, so their source has no label, label code, trust question, score or arm name; no page
holds outcomes. The build checks both. The page keeps progress in the browser, times each trip, and at the end shows an
answer code to send back; scripts/pilot_collect.py turns the codes into answers.csv and post.csv.
"""
from __future__ import annotations

import json
import re
import secrets
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results/ml_v2/pilot"
SITE = PILOT / "site"
STUDY = "flight-choice-pilot-2026"
LABEL = "Lowest chance of cancellation or 1-hour delay"
AIRPORTS = {"BWI": "Baltimore", "DCA": "Washington Reagan", "DEN": "Denver", "FLL": "Fort Lauderdale",
            "IND": "Indianapolis", "LAS": "Las Vegas", "MKE": "Milwaukee", "PHL": "Philadelphia",
            "PIT": "Pittsburgh", "RDU": "Raleigh-Durham", "STL": "St. Louis", "TPA": "Tampa"}


CONTROL_FORBIDDEN = ["label_text", "trust", "tag", "SHIELD", "cancel", "delay", "p_ml", "ml_label", "control",
                     "model", "score", "ML{", "}ML"]


def tokens(participants: list[str]) -> dict[str, str]:
    path = PILOT / "site_links.csv"
    old = pd.read_csv(path, dtype=str).set_index("participant").token.to_dict() if path.exists() else {}
    return {p: old.get(p) or secrets.token_hex(6) for p in participants}


def trips(sets: pd.DataFrame, ml: bool) -> list[dict]:
    out = []
    for i, s in sets.sort_values(["set", "option"]).groupby("set", sort=True):
        f = s.iloc[0]
        options = []
        for _, r in s.iterrows():
            o = {"option": r.option, "airline": r.airline, "flight": f"{r.carrier} {r.flight_number}",
                 "departs": r.departs, "arrives": r.arrives,
                 # Arrival earlier than departure means the next day for these sets (no midnight
                 # crossing westbound); times are local.
                 "next_day": r.arrives < r.departs, "on_time": int(r.on_time_pct)}
            if ml and bool(r.ml_label):
                o["label"] = True
            options.append(o)
        out.append({"set": int(i), "origin": f.origin, "origin_name": AIRPORTS.get(f.origin, f.origin),
                    "destination": f.destination, "destination_name": AIRPORTS.get(f.destination, f.destination),
                    "day": f.weekday, "period": f.period, "options": options})
    return out


def page(data: dict, ml: bool) -> str:
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = re.sub(r"/\*ML\{\*/(.*?)/\*\}ML\*/", r"\1" if ml else "", TEMPLATE, flags=re.S)
    html = html.replace("__DATA__", blob)
    if ml:
        assert LABEL in html and "ML{" not in html
    else:
        bad = [w for w in CONTROL_FORBIDDEN + [LABEL] if w in html]
        assert not bad, f"control page source mentions {bad}"
    return html


def main():
    sets = pd.read_csv(PILOT / "sets.csv")
    assignment = pd.read_csv(PILOT / "assignment.csv")
    labels = sets.groupby("set").ml_label.sum()
    assert labels.eq(1).all(), "every set needs exactly one labeled option"
    SITE.mkdir(parents=True, exist_ok=True)
    for old in SITE.glob("*.html"):
        old.unlink()
    links, tok = [], tokens(list(assignment.participant))
    for r in assignment.itertuples():
        ml = r.arm == "ml"
        data = {"study": STUDY, "pid": r.participant, "trips": trips(sets, ml)}
        if ml:
            data["label_text"] = LABEL
        t = tok[r.participant]
        (SITE / f"{t}.html").write_text(page(data, ml))
        links.append({"participant": r.participant, "arm": r.arm, "token": t, "file": f"{t}.html"})
    (SITE / "index.html").write_text(INDEX)
    (SITE / ".nojekyll").write_text("")
    pd.DataFrame(links).to_csv(PILOT / "site_links.csv", index=False)
    print(pd.DataFrame(links).to_string(index=False))


INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>Flight choice study</title>
<style>body{font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;margin:0;padding:48px 16px;
background:#f6f7f9;color:#1b1f24}main{max-width:520px;margin:auto}@media (prefers-color-scheme:dark){
body{background:#14171b;color:#e6e8eb}}</style></head>
<body><main><h1>Flight choice study</h1><p>This study uses personal links. Please open the link you were
sent. If you do not have one, contact the person who invited you.</p></main></body></html>
"""

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex">
<title>Flight choice study</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1b1f24;--muted:#5d6670;--line:#d9dde3;--accent:#1f5fbf;
--accent-ink:#fff;--sel:#eaf1fc;--ok:#0f6b4f;--ok-bg:#e3f4ec;--warn:#9a5b00;--shadow:0 1px 2px rgba(0,0,0,.06)}
@media (prefers-color-scheme:dark){:root{--bg:#14171b;--card:#1d2127;--ink:#e6e8eb;--muted:#a1a9b3;
--line:#343a42;--accent:#6ea3ff;--accent-ink:#0b1220;--sel:#1f2b3f;--ok:#7ad9b0;--ok-bg:#173328;
--warn:#f0b35a;--shadow:none}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
-webkit-text-size-adjust:100%}
main{max-width:560px;margin:0 auto;padding:20px 16px 40px}
h1{font-size:1.5rem;line-height:1.25;margin:8px 0 12px}
h2{font-size:1.15rem;line-height:1.35;margin:0 0 4px}
p{margin:0 0 12px}
ul{margin:0 0 16px;padding-left:20px}
li{margin:4px 0}
.muted{color:var(--muted)}
.small{font-size:.875rem}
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
/*ML{*/.opt .tag{display:flex;width:fit-content;align-items:center;gap:6px;margin-top:8px;padding:3px 10px 3px 8px;
border-radius:999px;background:var(--ok-bg);color:var(--ok);font-size:.85rem;font-weight:600;line-height:1.3}
.opt .tag svg{flex:none}
/*}ML*/label.field{display:block;font-size:.9rem;color:var(--muted);margin:14px 0 4px}
input[type=text],textarea{width:100%;font:inherit;color:var(--ink);background:var(--card);border:1.5px solid var(--line);
border-radius:10px;padding:10px 12px}
input[type=text]:focus,textarea:focus{outline:3px solid var(--accent);outline-offset:1px}
.q{background:var(--card);border:1.5px solid var(--line);border-radius:12px;padding:12px 14px;margin:0 0 12px}
.q legend{font-weight:600;margin-bottom:6px}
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
textarea.code{display:block;width:100%;height:10.5em;resize:vertical;word-break:break-all;overflow-wrap:anywhere;
font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;margin:0 0 4px}
.status{min-height:1.5em;font-size:.9rem;color:var(--ok)}
.warn{color:var(--warn);font-weight:600}
button,.opt,.choices label{touch-action:manipulation}
</style>
</head>
<body>
<main id="app" aria-live="polite"></main>
<noscript><main><p>This form needs JavaScript. Please turn it on, or ask for the paper version.</p></main></noscript>
<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
  "use strict";
  var D = JSON.parse(document.getElementById("data").textContent);
  var N = D.trips.length, POST = N + 1, DONE = N + 2;
  var KEY = "fcs:" + D.study + ":" + D.pid;
  var app = document.getElementById("app");
  var S = load() || {step: 0, choices: {}, reasons: {}, post: {}, trip_seconds: {}, started: null, finished: null};
  var entered = Date.now(), shownAt = 0;
  var STORE = (function () {
    try { localStorage.setItem(KEY + ":probe", "1"); localStorage.removeItem(KEY + ":probe"); return true; }
    catch (e) { return false; }
  })();

  function load() { try { return JSON.parse(localStorage.getItem(KEY)); } catch (e) { return null; } }
  function save() { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { /* private mode */ } }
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
  function nav(back, next, label, enabled) {
    return '<div class="nav">' + (back ? '<button type="button" id="back">Back</button>' : "") +
      '<button type="button" class="primary" id="next"' + (enabled ? "" : " disabled") + ">" + label + "</button></div>";
  }
  /*ML{*/var SHIELD = '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" ' +
    'd="M8 1 2.5 3v4.2c0 3.3 2.3 6.3 5.5 7.3 3.2-1 5.5-4 5.5-7.3V3L8 1Zm-1 9.6L4.6 8.2l1-1L7 8.6l3.4-3.4 1 1L7 10.6Z"/></svg>';/*}ML*/

  function intro() {
    app.innerHTML = '<h1>Flight choice study</h1>' +
      '<p>You will see ' + N + ' trips. For each one, pick the nonstop flight you would book.</p>' +
      '<ul><li>Assume the fares are the same.</li>' +
      '<li>Answer only from what is shown. Please do not look up these flights, the weather or the news.</li>' +
      '<li>There are no right or wrong answers. It takes about 5 minutes.</li>' +
      '<li>All times are local.</li></ul>' +
      (STORE ? '<p class="muted small">Your answers stay in this browser until you finish; then you get a code to send back.</p>'
        : '<p class="warn">This browser will not keep your progress. Please finish in one go and do not reload the page.</p>') +
      nav(false, true, "Start", true);
    document.getElementById("next").onclick = function () {
      if (!S.started) S.started = Date.now();
      go(1);
    };
  }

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
    app.innerHTML =
      '<div class="progress"><span>Trip ' + i + " of " + N + '</span><span class="bar"><i style="width:' +
      Math.round(100 * (i - 1) / N) + '%"></i></span></div>' +
      "<fieldset><legend><span class=\"route\">" + esc(t.origin_name) + " (" + esc(t.origin) + ") &rarr; " +
      esc(t.destination_name) + " (" + esc(t.destination) + ")</span>" +
      '<span class="line muted">' + esc(t.day) + ", leaving " + esc(t.period) + "</span></legend>" + opts + "</fieldset>" +
      '<label class="field" for="reason">What mattered most? (optional)</label>' +
      '<input type="text" id="reason" maxlength="200" autocomplete="off" value="' + esc(S.reasons[k] || "") + '">' +
      nav(true, true, i < N ? "Next" : "Continue", !!chosen);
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
    document.getElementById("back").onclick = function () { go(i - 1); };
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
  function post() {
    app.innerHTML = "<h2>Last questions</h2>" +
      question("looked_up", "Did you look up any of these flights, the weather, the news or this project’s files?",
        YESNO) +
      question("knew", "Did you know what this study is testing before you started?", YESNO) +
      /*ML{*/question("trust", "How much do you trust the label “" + esc(D.label_text) +
        "”? (1 = not at all, 5 = completely)", [[1, "1"], [2, "2"], [3, "3"], [4, "4"], [5, "5"]]) + /*}ML*/
      nav(true, true, "Finish", ready());
    function ready() { return needed().every(function (n) { return S.post[n] !== undefined; }); }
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
    var out = {study: D.study, pid: D.pid, choices: choices, reasons: reasons,
      looked_up: S.post.looked_up, knew: S.post.knew,
      seconds: Math.round((S.finished - S.started) / 1000), trip_seconds: S.trip_seconds,
      finished_at: new Date(S.finished).toISOString()};
    /*ML{*/out.trust = S.post.trust;/*}ML*/
    // ASCII only, so chat apps that curl quotes or change encodings cannot break the code.
    return JSON.stringify(out).replace(/[\u007f-\uffff]/g, function (c) {
      return "\\u" + ("000" + c.charCodeAt(0).toString(16)).slice(-4);
    });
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
    var code = answerCode();
    app.innerHTML = "<h1>Thank you!</h1>" +
      "<p>Please send this code to the person who invited you (paste it in a message):</p>" +
      '<textarea class="code" id="code" readonly aria-label="Your answer code">' + esc(code) + "</textarea>" +
      '<div class="nav"><button type="button" class="primary" id="copy">Copy code</button>' +
      '<button type="button" id="dl">Download</button></div>' +
      '<p class="status" id="status" role="status"></p>' +
      (STORE ? '<p class="muted small">Your answers are saved. You can close this page; opening the link again shows this code.</p>'
        : '<p class="warn">Copy or download the code now: this browser does not keep it, so it will not be shown again.</p>');
    var status = document.getElementById("status"), box = document.getElementById("code");
    box.onfocus = function () { box.select(); };
    document.getElementById("copy").onclick = function () { copyText(code, status); };
    document.getElementById("dl").onclick = function () {
      var a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([code + "\n"], {type: "application/json"}));
      a.download = "flight-study-" + D.pid + ".json";
      document.body.appendChild(a); a.click(); document.body.removeChild(a);
      status.textContent = "Downloaded.";
    };
  }

  function render() {
    shownAt = Date.now();
    if (S.step === 0) intro();
    else if (S.step <= N) trip(S.step);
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
  if (S.step > 0 && S.step < DONE && !S.started) S.started = Date.now();
  render();
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
