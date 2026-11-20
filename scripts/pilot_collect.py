"""Part 3 pilot: turn the web app's responses into answers.csv, post.csv and assignment.csv.

    python scripts/pilot_collect.py responses.csv              # the "responses" sheet, File > Download > CSV
    python scripts/pilot_collect.py responses.csv assignments.csv codes.txt   # plus backup codes, if any
    python scripts/pilot_analyze.py
    python scripts/pilot_collect.py --folder DIR ...           # read and write another pilot folder

Inputs, in any order: the "responses" sheet as CSV (one row per submission; slot and arm come from the
server), the "assignments" sheet as CSV (needed only to place backup codes), and text with backup codes
that participants pasted when saving failed (chat apps may add text around them, wrap lines or curl
quotes). Participants are named S<slot>; a later submission for the same token replaces an earlier one.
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


def read_inputs(paths: list[Path]) -> tuple[dict, dict]:
    """(submissions by token, {token: (slot, arm)})."""
    subs, where = {}, {}
    for p in paths:
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p, dtype={"token": str, "arm": str})
            if {"slot", "token", "arm"} <= set(df.columns):
                for r in df.itertuples():
                    if int(r.slot) > 0:
                        where[r.token] = (int(r.slot), r.arm)
            if "code" in df.columns:
                for r in df.itertuples():
                    c = json.loads(r.code)
                    if int(r.slot) > 0 and c.get("study") == STUDY and c.get("token") == r.token:
                        subs[r.token] = c
                        # The server copies these from the code, so a difference means the sheet was corrected
                        # later; the sheet's yes/no answers win, choices must agree.
                        for col in ["looked_up", "knew"]:
                            cell = getattr(r, col, None)
                            if isinstance(cell, str) and cell in ("yes", "no") and cell != c.get(col):
                                print(f"slot {r.slot}: {col}={cell!r} from the sheet (submitted {c.get(col)!r})")
                                c[col] = cell
                        for k, v in c.get("choices", {}).items():
                            cell = getattr(r, f"set_{k}", None)
                            if isinstance(cell, str) and cell != v:
                                raise SystemExit(f"slot {r.slot}: the sheet has set_{k}={cell!r} but the code has {v!r}")
            continue
        for c in codes(p.read_text(encoding="utf-8")):
            if c.get("token") in subs:
                print(f"{c['token'][:8]}: replacing an earlier submission with the one finished at {c.get('finished_at')}")
            subs[c.get("token")] = c
    return subs, where


def main(paths: list[str], folder: Path = PILOT):
    sets = pd.read_csv(folder / "sets.csv")
    valid = sets.groupby("set").option.apply(set).to_dict()
    subs, where = read_inputs([Path(p) for p in paths])
    slots = [s for s, _ in where.values()]
    if len(slots) != len(set(slots)):
        raise SystemExit(f"two tokens share a slot in the assignments: {sorted(s for s in slots if slots.count(s) > 1)}")
    answers, post, arms = [], [], []
    for token, c in subs.items():
        if token not in where:
            raise SystemExit(f"code with token {str(token)[:8]}... is not in the assignments: add assignments.csv")
        slot, arm = where[token]
        pid = f"S{slot}"
        for s in sorted(valid):
            choice = str(c["choices"].get(str(s), "")).strip().upper()
            if choice not in valid[s]:
                raise SystemExit(f"{pid}: set {s} has choice {choice!r}, expected one of {sorted(valid[s])}")
            answers.append({"participant": pid, "set": s, "choice": choice,
                            "reason": c.get("reasons", {}).get(str(s), "")})
        post.append({"participant": pid, "arm": arm, "looked_up": c.get("looked_up"), "knew": c.get("knew"),
                     "minutes": round(c["seconds"] / 60, 1), "trust": c.get("trust"),
                     "label_reason": c.get("label_reason", ""),
                     "finished_at": c.get("finished_at")})
        arms.append({"participant": pid, "slot": slot, "arm": arm})
    if not answers:
        raise SystemExit("no submissions found")
    order = lambda df: df.sort_values("participant", key=lambda x: x.str[1:].astype(int))
    pd.DataFrame(answers).to_csv(folder / "answers.csv", index=False)
    order(pd.DataFrame(post)).to_csv(folder / "post.csv", index=False)
    order(pd.DataFrame(arms)).to_csv(folder / "assignment.csv", index=False)
    started = sorted(set(where) - set(subs), key=lambda t: where[t][0])
    print(order(pd.DataFrame(post)).to_string(index=False))
    print(f"{len(subs)} participants, {len(answers)} choices" +
          (f"; started but not submitted: {[f'S{where[t][0]}' for t in started]}" if started else ""))


if __name__ == "__main__":
    args = sys.argv[1:]
    folder = PILOT
    if args[:1] == ["--folder"] and len(args) >= 2:
        folder, args = Path(args[1]), args[2:]
    if not args:
        raise SystemExit(__doc__)
    main(args, folder)
