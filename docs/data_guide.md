# Data guide

This implements the data preparation in `scope_and_proposal.md`. It supplies both
the non-ML frequency/rule baseline described in the proposal's notes and the same
inputs for tree models and a zero-shot LLM. It does not train an ML model or call
an LLM service.

## Scope and sources

The fixed airport list in `config/data.json` contains ATL, DFW, DEN, ORD, LAX, JFK,
LAS, MCO, MIA, CLT, SEA, PHX, EWR, SFO, IAH, BOS, FLL, MSP, LGA, DTW, PHL, SLC,
BWI, DCA, SAN, IAD, TPA, BNA, AUS, and MDW. This is a manually specified project
scope, **not a ranking fitted using held-out flight outcomes**. Keep every BTS row
whose origin **or** destination belongs to that list, including flights to smaller
counterpart airports and U.S. territories. Do not interpret the result as complete
coverage of every flight at each counterpart airport.

| Source | Download and use |
|---|---|
| [BTS monthly archives](https://transtats.bts.gov/PREZIP/) | Reporting Carrier On-Time Performance, 126 monthly ZIPs, January 2016–June 2026; national archives retained, scope filtering applied afterward |
| [BTS release information](https://transtats.bts.gov/releaseinfo.asp) | June 2026 was the latest available reporting-carrier month at retrieval |
| [BTS field definitions](https://transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ) | Schedule, carrier, airport, cancellation/diversion, and arrival delay semantics |
| [NOAA LCDv2](https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data) | Station-year CSVs, 2015–2026, for stations mapped to endpoints; 2015 supplies weather before early January 2016 departures |
| [LCDv2 documentation](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/doc/lcdv2_DOCUMENTATION.pdf) | Version 2 units, report types, quality flags, and standard-time convention |
| [LCDv2 station inventory](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/doc/lcdv2-station-list.txt) and [ISD station history](https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv) | Airport ICAO → WBAN → GHCN station mapping, checked against station coordinates |
| [airportsdata](https://github.com/mborsetti/airportsdata) | IATA/ICAO identifiers, airport coordinates, IANA time zones; exact installed version and a JSON snapshot are preserved |

NOAA citation: Kantor, Diana; Casey, Nancy W.; Menne, Matthew J.; Buddenberg,
Andrew. 2023. *Local Climatological Data (LCD), Version 2*. NOAA NCEI.
https://doi.org/10.25921/96dw-mb77. Subset and retrieval timestamps are recorded in
the manifests. LCDv1 is not mixed into the weather data; its units differ.

Each downloaded source has a neighboring JSON manifest containing its URL,
retrieval timestamp, byte length, SHA-256, and HTTP Last-Modified header where
available. `data/reports/bts_download_manifest.json` lists every flight archive.
Source snapshots remain in `data/raw/`. NOAA 404 station-years are explicitly
recorded as unavailable; other download failures are retried and fail the stage.
Incomplete `.part` files are never consumed.

## Grain, labels, and duplicates

One row represents one scheduled reporting-carrier flight operation. `flight_id`
is the first 24 hexadecimal characters of SHA-256 over local flight date, carrier,
flight number, origin, destination, and scheduled departure HHMM. It is stable
across reruns and joins all tables. Codeshare marketing records are not separately
downloaded, avoiding a second copy of the same operating flight population.

- `is_cancelled`: 0/1, on every accepted flight; cancellation-model target.
- `is_diverted`: 0/1, retained for auditing and cohort definitions.
- `delay_class`: nullable integer. 0 = arrival delay <15 minutes, including early
  arrival; 1 = 15–59 minutes; 2 = at least 60 minutes.
- `delay_label_eligible`: cancelled=0, diverted=0, and arrival delay present.
  Cancelled, diverted, and missing-arrival-label rows never become on-time examples.

Thus the three modeled delay probabilities are conditional on an ordinary
non-diverted completed flight with an observed arrival. This is narrower than
"all flights that eventually complete"; diversion is not a fourth delay class.
If the application needs all-completion probabilities, add a separate diversion
policy/model before combining outputs.

Exact duplicate selected records are collapsed. For duplicate scheduled-flight
keys, consistent labels and schedule fields permit keeping the most populated
record. Conflicting keys are excluded from modeling; their IDs and counts are
recorded in `flights_quality.json`, and the source rows remain in the raw ZIPs.
Records lacking a required schedule identity field (for example, a missing flight
number) are excluded and counted separately instead of inventing an identifier.

## Prediction timing and leakage controls

**Travel day:** cutoff = scheduled departure UTC minus two hours. Both origin and
destination weather are looked up at this same absolute cutoff. Destination
weather is not taken at scheduled/actual arrival, and is not an arrival forecast.

**Booking:** select an absolute timezone-aware timestamp, a per-flight timestamp,
or a relative lead time using `flight_delay.booking.build_booking_dataset` or
`scripts/build_booking_features.py`. Each query recomputes its historical window
and, if enabled, weather from that booking cutoff. Booking time must strictly
precede scheduled departure. The full-size monthly `booking/` table is only a
**30-day reference snapshot**, configured by `booking_horizon_days`; the custom
query API replaces that cutoff without rebuilding those monthly tables.
The default booking inputs contain schedule and history. `include_weather=True`
adds observations available **at booking time**, never weather observed at the
future departure/arrival. For long lead times these are current conditions, not
a weather forecast for the trip.

BTS schedules use local civil airport time. Convert departure time with the IANA
time zone applicable to the flight date. Handle `2400` as midnight on the next
day. Ambiguous/nonexistent daylight-saving timestamps are left null and flagged,
not silently shifted. Scheduled arrival UTC is departure UTC plus scheduled
elapsed minutes, which handles overnight flights and route time-zone changes.
Invalid timestamps remain in the normalized audit data but are excluded by the
default loaders.

LCD timestamps normally use **local standard time** without daylight saving.
The explicit UTC timestamp in the original METAR remark takes precedence, with
the closest valid month resolving month/year boundaries. Lake Charles station
USW00003937 was found to encode UTC directly in the CSV `DATE` field. For reports
without an explicit METAR timestamp, a consistent offset verified from at least
50 station-year observations is used; otherwise the standard offset is the
fallback only when there are fewer than 50 comparisons. When at least 50
comparisons contradict a single stable offset, reports without METAR times are
dropped. Offset discrepancies and their resolution are recorded in quality reports. Only
FM-15/METAR and FM-16/SPECI observations are used; daily/monthly summaries are
excluded. Keep one deterministic, most-complete observation per station/time.

Weather lookup is a backward as-of join. The observation must be at least
**15 minutes before cutoff** (assumed reporting latency) and no more than
**three hours old** at cutoff. Older or absent observations produce missing
weather flags and null measurements. There is no forward interpolation and no
zero fill for unknown precipitation. Missing weather does not remove a flight.

### Historical reliability

At each horizon, the default is a 30-calendar-day window of flight outcomes ending 90 days
before the query date. Precisely, for UTC query date `D`, include local flight
dates **D−120 through D−91**, inclusive. The latest included flight is therefore
more than 90 days before the query. This is a conservative, explicit assumed
publication lag for monthly BTS data, not a measured release timestamp for each
historical record. Booking features consequently use older information than
travel-day features.

For a custom booking window of `W` days and assumed publication lag `L`, use
local flight dates **D−(L+W) through D−(L+1)** inclusive, where `D` is the booking
timestamp's UTC date. `history_window_days=` / `--history-window-days` selects W.
All downloaded historical years remain available; W controls the summary used by
the baseline, rather than the amount of raw history retained. Changing booking
time actually recomputes these values. Missing required historical partitions
raise an error; insufficient history before the source starts is explicitly flagged.

Counts, cancellation rates, conditional delay-category rates, and mean signed
arrival delay are calculated at four levels: same carrier/flight number/route;
route; carrier; all in-scope flights. Counts accompany every rate. Sparse groups
stay missing rather than borrowing future data. Historical aggregation is scoped
to the retained flight population, including for carrier/global averages.

The source begins in 2016, so the first history windows are incomplete. The default
loader excludes these warm-up rows using `history_full_window_available`; raw
feature tables retain them for audit and cold-start experiments. History during
validation/test can incorporate sufficiently old earlier validation/test outcomes
that would precede the query by the configured lag. This is a sequential backtest,
not a frozen-history experiment. Model training remains limited to the train split.

### Fields excluded from model inputs

Labels, actual departure/arrival times, departure/arrival delay, delay-cause
minutes, cancellation reason, actual elapsed time, and tail number are retained
only in the normalized flight audit table. They are absent from safe feature
allowlists. Flight ID, date, cutoff, and split are metadata rather than numeric
features; season/day/time schedule features are supplied explicitly.

Actual prior-leg or tail assignment at two hours before departure cannot be
reliably established from retrospective BTS records. These fields are not
provided as ready-to-train incoming-aircraft features.

## Files and APIs

| Path or DuckDB view | Contents |
|---|---|
| `data/raw/bts/` | Untouched national monthly ZIP archives |
| `data/raw/noaa_lcdv2/YYYY/` | Untouched station-year CSVs and download manifests |
| `data/raw/reference/` | Downloaded inventories, documentation, index, and airport snapshot |
| `data/interim/flights/YYYY-MM.parquet` / `flights` | Scope-filtered normalized operations, including audit-only fields |
| `data/interim/weather/YYYY/STATION.parquet` / `weather` | Clean, deduplicated hourly observations with UTC times |
| `data/processed/airports.parquet` / `airports` | Airport/time-zone/station mapping, provenance, and station distance |
| `data/processed/booking/YYYY-MM.parquet` / `booking_features` | Booking schedule and historical features |
| `data/processed/travel_day/YYYY-MM.parquet` / `travel_day_features` | Two-hour schedule, historical, and weather features |
| `data/processed/labels/YYYY-MM.parquet` / `labels` | Shared cancellation and conditional-delay labels |
| `booking_dataset`, `travel_day_dataset` | Convenience DuckDB joins of features and labels; use explicit feature selection |
| `data/processed/feature_schema.json` | Feature allowlists, categorical fields, class names, and configuration |
| `data/reports/data_dictionary.csv` | Actual field names and physical types for every delivered table |
| `data/processed/llm/` | Fixed 500-flight samples per evaluation split/horizon, JSONL requests and separate labels |
| `data/processed/example_travel_day.csv` | 200 example rows and fixed non-ML probabilities for easy inspection |
| Custom query output directory | `features.parquet`, `labels.parquet`, `schema.json`, and label-free `inputs.jsonl`, one row per query |

Parquet preserves nulls and compact types, works with pandas/Polars/Arrow/DuckDB,
and permits loading selected columns/months. Avoid reading the entire multi-year
data into pandas at once. Use `flight_delay.dataset.iter_batches` or SQL.

`load_dataset` returns `(X, y, metadata)`, with explicitly allowlisted features.
It reads the fixed monthly reference snapshots. For selected booking times,
`build_booking_dataset(requests, booking_time=..., ...)` returns a `BookingDataset`;
its `.for_task("cancellation" | "delay")` method has the same `(X, y, metadata)`
interface. `.save(path)` exports the query batch for any baseline. Requests can
instead provide per-row `booking_time` or use `lead_time_hours=`. See README for
runnable examples. The original booking/travel-day snapshots have 46/88 model
features; custom booking queries add `lead_time_hours`, giving 47 or 89 features.
`query_id` distinguishes multiple booking times for the same `flight_id`. Join
baseline predictions and labels by query ID for those experiments, and keep all
queries of one flight in the same chronological split.

`task="delay"` applies the eligible-completion filter. `limit=` selects a
deterministic uniformly hashed sample, not the first flights in chronological
order. Tree/LLM/non-ML comparisons should join on the same `flight_id` cohort.
LLM booking and travel-day samples use the same seed and evaluation populations.
LLM prompts include feature facts but no outcomes; true labels are separate files.
The 500-flight exports are starter cohorts, not a sufficient sample for reliable
rare-cancellation calibration or a claimed 10% improvement. Increase `n` through
`export_llm_sample`, keep the same flight IDs across baselines, and quantify
uncertainty when running the project's final evaluation.
The prompt cannot guarantee that a pretrained LLM has never encountered a
historical flight outcome; record model version and evaluate prospective data too.

Weather feature suffixes declare units: `_c`, `_mps`, `_km`, `_mm`, `_hpa`, `_m`.
LCDv2 cloud heights in hundreds of meters are converted to ceiling meters.
Trace precipitation is 0 mm plus a separate trace flag. Suspect, erroneous,
unparseable, and out-of-range numeric measurements become null and are counted.
No ceiling is distinct from unknown sky; the `no_ceiling_reported` flag identifies
reports containing only clear/few/scattered layers. Missing gusts are not zero.

`empirical_probabilities(X)` implements a fixed non-ML frequency baseline with
flight→route→carrier→global backoff and fixed smoothing, using the causal history
features. `weather_checklist(X)` adds observed-weather threshold flags; it is not
an official NWS warning archive and does not assign weather-derived probabilities.

## Splits and preprocessing

| Split | Local departure dates | Intended use |
|---|---|---|
| train | 2016–2023, excluding incomplete-history rows by default | Fit model, encoders, imputers |
| validation | 2024 | Model selection and calibration; subdivide chronologically if both need independent samples |
| test | 2025 | Final locked evaluation |
| recent_test | Available 2026 months | Additional temporal generalization check |

Do not randomly split flight rows, fit preprocessing on all years, or treat
class-balanced sampling as an unbiased probability-calibration cohort. Cancellation
models need all accepted scheduled flights, including cancelled ones. Delay
models need only the eligible completion cohort. Preserve 2020/2021 and assess
period-specific performance rather than silently removing pandemic years.

The chronological split is based on flight date, not booking date. For a true
booking-time backtest, training/calibration labels and fitted preprocessing must
also be available by the query time. Under the same BTS lag assumption, restrict
their flight dates to at most `history_window_end` for that query (or the earliest
such date in a cohort using one frozen model). Apply this availability filter
**in addition to** the train/validation role restrictions; it does not authorize
training on held-out test labels. Long booking lead times near split boundaries
need particular care. This pipeline prepares inputs; it does not train a model
or automatically enforce a downstream training policy.

The BTS reporting-carrier threshold changed in 2018, so source-population growth
is not purely a change in travel demand. Dataset coverage refers to reporting
carriers, not every U.S. airline or charter flight.

## Reproduce, resume, inspect

To use the prepared snapshot directly, follow the general environment setup in
README and run `python scripts/download_prepared_data.py`. The default restores
both model tables and the history required for custom booking queries, verifying
every file. Use `python scripts/download_prepared_data.py --verify-only` to check
that installation. See [data distribution](data_distribution.md) for access and
release details. The following commands instead reproduce from publisher sources:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/prepare_data.py
python -m pytest -q
python scripts/validate_data.py --verify-downloads
```

Stages are independently callable with `--stage download|flights|weather|features|catalog|validate`.
Use `--stage catalog` to reconnect the DuckDB views after moving the data directory.
Feature creation uses two year-processing workers by default; use `--workers 1`
for lower memory use. Download concurrency is configured separately in `data.json`.
The initial run may download tens of gigabytes. Existing complete downloads and
processed partitions are reused. The configuration records all project defaults.
Download index discovery fails if required historical months are missing; source
errors do not masquerade as successful zero-row months.

The snapshot is immutable by default: repeat runs reuse station-year files even
if the publisher later revises them. For a refreshed snapshot, use a fresh copy
of `data/` or explicitly remove the affected generated/raw cache before rerunning.
Processing signatures invalidate cached flight/features partitions when source
snapshots, transformation code, or configuration change. After changing parameters,
rerun the full pipeline; do not manually combine partitions from different runs.

The detailed validation code is in `scripts/validate_data.py`; the companion
notebook `notebooks/data_quality.ipynb` runs the same inspectable queries. Reports
include split/class counts, monthly and airport weather coverage, source errors,
duplicate decisions, invalid timestamp counts, and raw-file checksums. Exact
run totals are in `data/reports/summary.json`.

## Limitations that affect interpretation

1. NOAA LCD is a revised historical archive, not a capture of messages received
   in real time. Observation cutoff and latency rules prevent timestamp leakage,
   but cannot prove historical publication availability or exclude later corrections.
2. BTS is retrospective. Scheduled fields are not a saved booking-time schedule
   snapshot; cancellations announced before the cutoff and schedule revisions
   cannot be reconstructed as they appeared to a traveler.
3. The 90-day BTS availability lag and 15-minute weather lag are assumptions.
   Prospective deployment needs actual publication/ingestion timestamps.
4. The original airline-status/official-alert checklist and live previous-leg
   features require additional time-stamped operational feeds. Neither BTS nor
   LCD contains them. No current alerts or retrospective delay causes are
   substituted for historical warnings.
5. Station moves and historical mappings are not a complete station-history
   reconstruction. The closed ISN airport is explicitly restored from historical
   NOAA references. XWA is linked to USW00094099 using KXWA in NOAA's raw METAR
   remarks. Unavailable station-years and unmatched observations stay visible
   in coverage reports.
6. NOAA's supplied hourly precipitation and station-pressure fields become much
   sparser in the newer records, especially 2026. An observation match does not
   imply every variable was reported. Values remain null, with rain/freezing/
   thunderstorm flags and altimeter pressure available separately. Compare
   `data/reports/feature_missingness_by_year.csv` before attributing a 2026 model
   performance change entirely to flight behavior; consider ablations of these
   sparse variables.
