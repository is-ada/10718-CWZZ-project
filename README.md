# Weather-aware flight disruption data

Data preparation for the [project proposal](docs/scope_and_proposal.md). The pipeline
downloads BTS Reporting Carrier On-Time Performance and NOAA LCD **Version 2**, then
produces common, time-aware inputs for historical-frequency, weather-rule, tree, and
zero-shot LLM baselines.

From the repository root, create an isolated environment with **Python 3.10 or
later** (the current data build was tested with Python 3.10). On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/download_prepared_data.py
```

On Windows PowerShell, use `py -3 -m venv .venv` and
`.venv\Scripts\Activate.ps1`, then the same `python -m pip` / `python` commands.
An existing virtual environment or Conda environment with a compatible Python is
also suitable; no particular environment name or local interpreter path is required.
To match the tested **direct dependency versions**, install
`python -m pip install -r requirements-lock.txt` before the editable installation.
The file pins direct dependencies, not every transitive dependency or the OS.
For notebooks, additionally install `python -m pip install jupyterlab ipykernel`
and launch `python -m jupyterlab` from this environment.

Prepared data is distributed in the repository's
[versioned data release](https://github.com/is-ada/10718-CWZZ-project/releases/tag/data-2026-09-19-v1).
The default download is **13.21 GiB**, restoring **13.35 GiB** of features, labels,
normalized flights, and weather. Allow at least 16 GiB of free space. The repository
is private: use an existing Git HTTPS credential with repository access, or supply
`GH_TOKEN` / `GITHUB_TOKEN` through your environment. Tokens are not saved in files.
An SSH-only Git login does not automatically authenticate the HTTPS Releases API.

```bash
# Optional smaller download: fixed booking/travel-day snapshots and labels only.
python scripts/download_prepared_data.py --profile models

# Verify every restored file against the version-controlled SHA-256 manifest.
python scripts/download_prepared_data.py --verify-only
```

The default `all` profile includes the cleaned history needed to choose arbitrary
booking times; `models` does not. Re-running the downloader skips verified files
and resumes interrupted transfers. It rebuilds the DuckDB catalog with local paths.
Downloaded archives are removed after successful extraction. Existing files with
different checksums are preserved; use a fresh `--data-dir` for another snapshot.
For a models-only installation, also pass `--profile models` when verifying.
See [data distribution details](docs/data_distribution.md) for manifest and release layout.

To reproduce from the original BTS/NOAA sources instead, run
`python scripts/prepare_data.py`. Raw plus generated data occupies about 52 GiB,
with additional temporary working space needed. Existing completed source downloads
are reused. Use `--workers 1` to reduce feature-building memory use.

The local download contains January 2016–June 2026 flights involving **at least one
of 30 configured major airports**. Weather is collected for mapped counterpart
airports too. See [the data guide](docs/data_guide.md) for coverage, assumptions,
schemas, source links, and limitations, or the [中文数据说明](docs/data_guide_zh.md).
The measured results of this run are in
[data/reports/summary.json](data/reports/summary.json).

```python
from flight_delay.dataset import load_dataset, empirical_probabilities, iter_batches

# Same safe feature interface for both ML and the non-ML frequency baseline.
X, y, metadata = load_dataset(
    horizon="travel_day", split="test", task="cancellation", limit=10_000
)
probabilities = empirical_probabilities(X)

# This loader reads the precomputed 30-day booking reference snapshot.
X_booking, y_booking, metadata = load_dataset(
    horizon="booking", split="test", task="delay", limit=10_000
)

# Full training data should be streamed to keep memory use bounded.
for X_batch, y_batch, metadata in iter_batches(split="train", task="delay"):
    pass  # train/export with the model of your choice
```

**Booking time is selectable.** Use `build_booking_dataset` to recompute inputs
at the requested time; changing the timestamp on a cached feature row is unsafe.
The existing full-size `booking/` table remains a 30-day reference snapshot.

```python
import duckdb
from flight_delay.booking import build_booking_dataset

with duckdb.connect("data/flight_delay.duckdb", read_only=True) as con:
    requests = con.sql("""
        SELECT flight_id FROM flights
        WHERE flight_date = DATE '2025-07-15' AND timestamp_valid
        ORDER BY flight_id LIMIT 20
    """).df()

# One absolute booking time for this cohort; include Z or an explicit UTC offset.
booking = build_booking_dataset(requests, booking_time="2025-07-01T12:00:00Z")
X, y, metadata = booking.for_task("cancellation")
probabilities = empirical_probabilities(X)
booking.save("data/processed/my_booking_queries")

# Alternative: seven days before each flight; optional weather is AT BOOKING.
booking_7d = build_booking_dataset(
    requests, lead_time_hours=7 * 24, include_weather=True
)
```

For a different time per row, supply `flight_id,booking_time` columns in a
DataFrame or CSV; add unique `query_id` values when comparing multiple queries
for the same flight. These queries share the same flight label and split.

```bash
python scripts/build_booking_features.py --requests requests.csv \
  --output data/processed/my_booking_queries

# Here flight_ids.csv has only flight_id; use one relative lead time for all rows.
python scripts/build_booking_features.py --requests flight_ids.csv \
  --lead-time-hours 168 --include-weather \
  --output data/processed/booking_7d
```

Outputs are `features.parquet`, separate `labels.parquet`, `schema.json`, and
label-free LLM `inputs.jsonl`. Custom booking inputs have 47 features, or 89 with
weather, including `lead_time_hours`. `--history-window-days` selects the size of
the historical window; its end is always recomputed from booking time. Use bounded
request batches for large experiments. The API reads normalized Parquet directly
and does not require rebuilding the full monthly feature tables.

Only past information admitted by the configured availability rules enters the
feature allowlist: by default a 90-day assumed BTS publication lag, and weather
at least 15 minutes before booking and no more than three hours old. The archives
do **not** preserve booking-time schedule revisions or original publication
versions, so this is an as-of backtest under stated assumptions. Training labels
and calibration data must also have been available before the evaluated booking
time; a flight-date train/test split alone does not guarantee that.

The delay task includes only non-cancelled, non-diverted flights with recorded
arrival delay. Classes are **0: <15 minutes**, **1: 15–59 minutes**, **2: ≥60 minutes**.
Feature loaders exclude IDs, labels, actual operational measurements, and delay causes.
Missing values are preserved; fit encoders and imputers on training data only.

```python
import duckdb
con = duckdb.connect("data/flight_delay.duckdb", read_only=True)
con.sql("SELECT split, count(*) FROM labels GROUP BY split").show()
```

- Train: 2016–2023; validation: 2024; test: 2025; recent test: available 2026.
- Parquet: `data/processed/{booking,travel_day,labels}/YYYY-MM.parquet`.
- LLM inputs: `data/processed/llm/*.jsonl`; matching labels are separate Parquet files.
- Inspectable example: `data/processed/example_travel_day.csv`.
- Tests: `python -m pytest -q`.
- Custom booking smoke test on real flights: `python scripts/validate_booking_queries.py`.
- Verify downloaded prepared data: `python scripts/download_prepared_data.py --verify-only`.
- Audit a build including original source downloads: `python scripts/validate_data.py --verify-downloads`.

## Baselines

The baseline assignment writeup is [docs/baselines_report.md](docs/baselines_report.md)
(PDF: `docs/baselines_report.pdf`, built by `python scripts/build_report_pdf.py`).
All baselines use one split, outcome and metric set, defined in
`src/flight_delay/evaluation.py`:

```bash
python -m pip install -e '.[baselines]'   # scikit-learn, markdown
python scripts/run_baselines.py --skip-llm   # non-ML + logistic regression, full 2025 test
python scripts/run_baselines.py              # adds the zero-shot LLM subsample (needs `claude` CLI)
```

Results are written to `results/baselines/metrics.{csv,json}`. LLM prompts and raw
responses are cached in `results/llm/`, and re-runs reuse them.

## Initial ML solution

The writeup is [docs/ml_report.md](docs/ml_report.md) (PDF: `docs/ml_report.pdf`, built by
`python scripts/build_report_pdf.py docs/ml_report.md`). Models and baselines are evaluated on
rolling quarterly folds (`src/flight_delay/rolling.py`): select on 2024, test on 2025, later test
on 2026 H1, back-test 2022–2023.

```bash
python -m pip install -e '.[ml]'                    # adds LightGBM
export CWZZ_ML_EXTRA=$PWD/data/processed/ml_extra    # or any local folder (6.5 GB)
python scripts/build_ml_features.py                 # engineered features, ~10 min
python scripts/run_ml.py tune   --horizon travel_day   # stage 1: 33 configurations
python scripts/run_ml.py select --horizon travel_day   # stage 2: 2024 quarterly folds
python scripts/run_ml.py test   --horizon travel_day   # frozen model: 2025, 2026 H1, 2022-23
python scripts/run_ml.py legacy --horizon travel_day   # old single split, old metrics
python scripts/analyze_ml.py    --horizon travel_day   # subgroups and calibration
```

Repeat with `--horizon booking`. Outputs go to `results/ml/` (logs in `results/ml/logs/`).
A full run of both horizons takes about 5 hours on a 12-core, 32 GB laptop.

Large datasets are release attachments; their manifests are tracked under
`data/releases/`. Source code, configuration, documentation, and coverage reports
are committed to Git. Raw publisher downloads, generated local copies, transfer
caches, and DuckDB files are ignored by Git. The DuckDB
views reference this checkout's absolute paths; after moving the checkout, recreate
them with `python scripts/prepare_data.py --stage catalog`.

## Revised evaluation (ML System Evaluation, Part 1)

The revision report is [docs/ml_revision/main.pdf](docs/ml_revision/main.pdf) (source `part1.tex`;
build with `cd docs/ml_revision && latexmk -pdf main.tex`). It replaces the single 2024-select /
2025-test split with triage-style temporal cross-validation and measures both decisions in minutes.

```bash
scripts/run_backtest.sh       # first pass: screen -> candidates -> matrix -> audition (both horizons)
scripts/run_revision2.sh      # travel-day minutes evaluation + booking re-run with capped minutes
scripts/run_travel_l1.sh      # travel day: absolute-error (L1) LightGBM trials for the MAE evaluation
scripts/run_travel_dist.sh    # travel day: distribution models (median of binned multiclass LightGBM)
scripts/run_travel_subgroups.sh  # travel day: pre-departure subgroups where the selected model gains
python scripts/report_tables.py --concise   # rows of the report's results table
python scripts/analyze_backtest.py          # figures (docs/ml_revision/figures)
```

- Every shortlisted model and every baseline is retrained, deployment-style, for each quarter
  2019Q1–2026Q2 (`rolling.MATRIX_QUARTERS`; training starts no earlier than April 2017).
- One choice per test quarter (2022Q1–2026Q2): the configuration with the lowest mean model metric on
  the non-COVID quarters already published when that quarter's model is built (`run_ml.labeled_by`,
  `run_ml.quarter_picks`); test quarters are pooled by year (2022 supplementary, 2023, 2024, 2025,
  2026H1). The protocol figure is `scripts/fig_protocol.py`.
- Effective minutes (`evaluation.effective_minutes`): minutes late at arrival (early = 0), capped at
  420; cancelled or diverted = 420 (180 as sensitivity).
- Booking task/model metric: minutes regret against the best option of the choice set
  (`scripts/run_ml.py`, outputs `results/ml_v2/*_booking*`).
- Travel-day task/model metric: mean absolute error (minutes per flight) of the delay estimate made
  2 hours before departure, used for validation (selection) and test (`scripts/run_travel_minutes.py
  audition --metric mae`; outputs `results/ml_v2/travel_minutes/*_mae.*`, RMSE as sensitivity in
  `*_rmse.*`). Candidates include median-of-distribution models (multiclass LightGBM over minute bins).
  It replaces the warning at a 5% false-alarm rate (still in `results/ml_v2/*_travel_day*`).
  Subgroup comparison: `results/ml_v2/travel_minutes/subgroups_mae.csv`.
- Per-quarter unit files (`matrix/*/*_units.parquet`) are regenerated and not tracked; superseded
  first-pass outputs (uncapped minutes) are in `results/ml_v2/superseded_uncapped/`.

## Final report

The final report is LaTeX in [docs/final_report/](docs/final_report/) (`main.tex`, one file per section in
`sections/`). Build with `cd docs/final_report && latexmk -pdf main.tex`, or upload
`docs/final_report/final_report_overleaf.zip` to Overleaf. Tables in `docs/final_report/tables/` are generated;
regenerate them instead of editing numbers by hand.

```bash
python scripts/temporal_frozen.py          # Module 2: booking model frozen vs. retrained, 2023Q1-2026Q2 (~15 min)
python scripts/temporal_sweep.py           # Module 2: configurations frozen at COVID-era and later anchors (~1 h)
python scripts/final_report_tables.py      # every method by test year + Module 2 tables -> docs/final_report/tables/, figures/
for q in 2025Q1 2025Q2 2025Q3 2025Q4; do python scripts/field_power_sets.py $q results/ml_v2/field_power; done
python scripts/field_power_ideal.py results/ml_v2/field_power   # power for the ideal booking-site trial
python scripts/fig_protocol.py --no-footnote --out docs/final_report/figures/train_val_test.pdf   # Figure 1
(cd docs/final_report && rm -f final_report_overleaf.zip && zip -qr final_report_overleaf.zip main.tex *.sty sections tables figures)
```

`temporal_frozen.py` reuses the per-quarter units of the backtest (`results/ml_v2/matrix/booking/`), so run the
revised evaluation above first. Its fitted models and units are cached under `results/ml_v2/temporal/` (not tracked). `temporal_sweep.py` runs after
it and reuses two of its models; results go to `results/ml_v2/temporal/sweep/` (`summary.json`, `sweep.csv`, figure).
