"""Part 3 pilot: turn the answer codes from the web form into answers.csv and post.csv.

    python scripts/pilot_collect.py codes.txt [more.txt ...]   # -> results/ml_v2/pilot/{answers,post}.csv
    python scripts/pilot_analyze.py
    python scripts/pilot_collect.py --folder DIR codes.txt     # read and write another pilot folder

The input is any text with the pasted codes (one JSON object per participant, as the page shows it;
chat apps may add text around it or curly quotes). Each code is checked against sets.csv and
assignment.csv; a later code for the same participant replaces an earlier one.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results/ml_v2/pilot"
STUDY = "flight-choice-pilot-2026"
CURLY = {0x201C: '"', 0x201D: '"', 0x201E: '"', 0x2033: '"'}


def codes(text: str) -> list[dict]:
    """Every answer code in the text. Codes are ASCII JSON without line breaks, so line breaks that a mail
    client inserted are removed, and curly quotes a chat app made are straightened if the text as pasted
    does not parse (the swap is one character for one, so positions stay the same)."""
    text = re.sub(r"[\r\n]+", "", text)
    curly = text.translate(CURLY)
    dec, out = json.JSONDecoder(), []
    for m in re.finditer(r'\{\s*"study"', curly):
        obj = None
        for t in (text, curly):
            try:
                obj = dec.raw_decode(t, m.start())[0]
                break
            except json.JSONDecodeError:
                continue
        if isinstance(obj, dict) and obj.get("study") == STUDY:
            out.append(obj)
        else:
            print(f"WARNING: could not read the code starting {curly[m.start():m.start() + 80]!r}; ask for it again")
    return out


def main(paths: list[str], folder: Path = PILOT):
    sets = pd.read_csv(folder / "sets.csv")
    arms = pd.read_csv(folder / "assignment.csv").set_index("participant").arm
    valid = sets.groupby("set").option.apply(set).to_dict()
    found = {}
    for p in paths:
        for c in codes(Path(p).read_text(encoding="utf-8")):
            if c["pid"] in found:
                print(f"{c['pid']}: replacing an earlier code with the one finished at {c.get('finished_at')}")
            found[c["pid"]] = c
    answers, post = [], []
    for pid in sorted(found):
        c = found[pid]
        if pid not in arms.index:
            raise SystemExit(f"unknown participant {pid}")
        for s in sorted(valid):
            choice = str(c["choices"].get(str(s), "")).strip().upper()
            if choice not in valid[s]:
                raise SystemExit(f"{pid}: set {s} has choice {choice!r}, expected one of {sorted(valid[s])}")
            answers.append({"participant": pid, "set": s, "choice": choice,
                            "reason": c.get("reasons", {}).get(str(s), "")})
        post.append({"participant": pid, "arm": arms[pid], "looked_up": c.get("looked_up"), "knew": c.get("knew"),
                     "minutes": round(c["seconds"] / 60, 1), "trust": c.get("trust"),
                     "finished_at": c.get("finished_at")})
    if not answers:
        raise SystemExit("no answer codes found")
    pd.DataFrame(answers).to_csv(folder / "answers.csv", index=False)
    pd.DataFrame(post).to_csv(folder / "post.csv", index=False)
    missing = sorted(set(arms.index) - set(found))
    print(pd.DataFrame(post).to_string(index=False))
    print(f"{len(found)} participants, {len(answers)} choices" + (f"; still missing: {missing}" if missing else ""))


if __name__ == "__main__":
    args = sys.argv[1:]
    folder = PILOT
    if args[:1] == ["--folder"] and len(args) >= 2:
        folder, args = Path(args[1]), args[2:]
    if not args:
        raise SystemExit(__doc__)
    main(args, folder)
