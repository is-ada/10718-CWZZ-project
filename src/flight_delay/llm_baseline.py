"""Zero-shot LLM baseline: an off-the-shelf model reads the same pre-flight inputs.

Calls the Claude Code CLI in headless mode (`claude -p`) with no tools, no MCP
servers, no settings, and a fixed system prompt, so the model sees only the text
below. Each response is cached as JSON; re-running resumes.

Leakage control: the calendar year and exact date are withheld (month, weekday
and day-of-month remain), because the model's pretraining may include news of
2025 disruptions. Labels are never sent.
"""
from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .evaluation import DELAY_PROBABILITIES, disruption_probability

MODEL = "claude-sonnet-5"

SYSTEM_PROMPT = """You are an airline operations analyst helping travelers judge flight reliability.
For each U.S. domestic flight you are given, estimate:
- p_cancelled: probability the flight is cancelled.
- p_delay_lt15, p_delay_15_59, p_delay_ge60: probabilities that the arrival delay is
  under 15 minutes (including early), 15-59 minutes, or 60 minutes or more, CONDITIONAL on
  the flight operating normally (not cancelled, not diverted). These three must sum to 1.

How to read the inputs:
- Schedule times are local clock times (HHMM). month_of_year 1-12; day_of_week 1=Monday..7=Sunday.
- history_<level>_* are outcome statistics of past flights for this flight number (flight),
  origin-destination route (route), airline (carrier), and all flights in scope (global),
  over a 30-day window ending about 90 days before the prediction time. n_flights /
  n_completed are sample sizes; *_rate are fractions; mean_arrival_delay_minutes is the mean.
  Null means no history. Small samples are noisy; the global rates are the network-wide base rate.
- Weather fields (when present) are the latest airport observations at least 15 minutes
  old at the prediction time, two hours before departure: Celsius, m/s, km, mm, hPa,
  ceiling in meters. They are current conditions, not a forecast. Null means unknown.

Use all of the supplied information plus your general knowledge of U.S. aviation
(airlines, airports, seasons, time of day, weather impacts). Do not attempt to recall
what actually happened to any specific flight. Your probabilities will be scored with the
Brier score against real outcomes and also used to rank flights by risk, so make them
calibrated and make meaningful distinctions between flights. Return one entry per flight
ref, using the output schema."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"flights": {"type": "array", "items": {
        "type": "object",
        "properties": {"ref": {"type": "string"}, "p_cancelled": {"type": "number"},
                       "p_delay_lt15": {"type": "number"}, "p_delay_15_59": {"type": "number"},
                       "p_delay_ge60": {"type": "number"}},
        "required": ["ref", "p_cancelled", *DELAY_PROBABILITIES]}}},
    "required": ["flights"],
}

WITHHELD = {"year", "carrier_dot_id"}


def flight_record(row, columns):
    record = {}
    for c in columns:
        if c in WITHHELD:
            continue
        v = row[c]
        if pd.isna(v):
            v = None
        elif isinstance(v, float):
            v = round(v, 4)
        elif hasattr(v, "item"):
            v = v.item()
        record[c] = v
    return record


def build_prompt(frame, columns, context):
    flights = [{"ref": ref, **flight_record(row, columns)} for ref, (_, row) in zip(refs(len(frame)), frame.iterrows())]
    return f"{context}\n\nFlights (JSON):\n{json.dumps(flights, separators=(',', ':'))}"


def refs(n):
    return [f"F{i + 1}" for i in range(n)]


def call_claude(prompt, model=MODEL, timeout=600):
    command = ["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
               "--no-session-persistence", "--system-prompt", SYSTEM_PROMPT, "--output-format", "json",
               "--json-schema", json.dumps(OUTPUT_SCHEMA)]
    completed = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=timeout)
    result = json.loads(completed.stdout)
    if result.get("is_error"):
        raise RuntimeError(result.get("result") or completed.stderr[:500])
    return result


def parse(result, n):
    payload = result.get("structured_output") or json.loads(result["result"])
    rows = {item["ref"]: item for item in payload["flights"]}
    missing = set(refs(n)) - set(rows)
    if missing:
        raise ValueError(f"LLM omitted flights {sorted(missing)}")
    raw = pd.DataFrame([rows[r] for r in refs(n)])[["p_cancelled", *DELAY_PROBABILITIES]].astype(float)
    total = raw[DELAY_PROBABILITIES].sum(axis=1)
    if (total <= 0).any():
        raise ValueError("LLM returned an all-zero delay distribution")
    out = raw.clip(0, 1)
    out[DELAY_PROBABILITIES] = out[DELAY_PROBABILITIES].div(out[DELAY_PROBABILITIES].sum(axis=1), axis=0)
    # Recorded, not hidden: outputs outside [0, 1] or delay sums off by > 0.01 were repaired.
    out["repaired"] = (raw.lt(0) | raw.gt(1)).any(axis=1) | (total - 1).abs().gt(0.01)
    return out


def run_batches(batches, columns, context, cache_dir, *, model=MODEL, workers=4, retries=2):
    """batches: list of (batch_id, DataFrame). Returns predictions indexed like the inputs."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def one(item):
        batch_id, frame = item
        path = cache_dir / f"{batch_id}.json"
        prompt = build_prompt(frame, columns, context)
        for attempt in range(retries + 2):
            if not path.exists():
                try:
                    result = call_claude(prompt, model)
                    path.write_text(json.dumps({"prompt": prompt, "flight_ids": frame.flight_id.tolist(), "response": result}))
                except Exception as error:  # retried below; final failure is reported
                    if attempt == retries:
                        return batch_id, None, repr(error)
                    continue
            cached = json.loads(path.read_text())
            if (cached["prompt"] != prompt or cached["flight_ids"] != frame.flight_id.tolist()
                    or model not in cached["response"].get("modelUsage", {})):
                path.unlink()  # stale cache entry for a different batch, prompt or model
                continue
            try:
                predictions = parse(cached["response"], len(frame))
                predictions.index = frame.index
                return batch_id, predictions, None
            except Exception as error:
                path.unlink()
                if attempt == retries:
                    return batch_id, None, repr(error)
        return batch_id, None, "exhausted retries"

    with ThreadPoolExecutor(workers) as pool:
        outcomes = list(pool.map(one, batches))
    failures = {b: e for b, p, e in outcomes if p is None}
    predictions = pd.concat([p for _, p, _ in outcomes if p is not None])
    predictions["p_disrupted"] = disruption_probability(predictions)
    return predictions, failures


def usage_summary(cache_dir):
    rows = []
    for path in sorted(Path(cache_dir).glob("*.json")):
        r = json.loads(path.read_text())["response"]
        rows.append({"models": ",".join(r.get("modelUsage", {})), "cost_usd": r.get("total_cost_usd", 0),
                     "input_tokens": r["usage"]["input_tokens"], "output_tokens": r["usage"]["output_tokens"],
                     "api_ms": r.get("duration_api_ms", 0)})
    df = pd.DataFrame(rows)
    return {"calls": len(df), "models": sorted(set(df.models)), "cost_usd_list_price": float(df.cost_usd.sum()),
            "input_tokens": int(df.input_tokens.sum()), "output_tokens": int(df.output_tokens.sum()),
            "median_seconds_per_call": float(df.api_ms.median() / 1000)} if len(df) else {}
