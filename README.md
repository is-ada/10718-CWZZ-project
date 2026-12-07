# Weather-Aware Flight Delay Prediction

10-718 final project (team CWZZ). For domestic nonstop flights at 30 large US hubs, the system supports two
traveler decisions:

- **At booking, 30 days before departure:** it labels the most reliable flight among comparable nonstop options,
  to cut *regret*, the delay a traveler could have avoided by booking another flight.
- **On the travel day, 2 hours before departure:** it estimates how many minutes late the flight will arrive.

Both models are LightGBM models trained on BTS on-time records; the travel-day model also uses NOAA weather.
Every model and baseline is retrained each quarter on data published before that quarter and tested on
2023–2026 H1.

## Final deliverables

| Deliverable | File |
|---|---|
| Final report | [docs/final_report/main.pdf](docs/final_report/main.pdf) (LaTeX source in [docs/final_report/](docs/final_report/); Overleaf upload: `docs/final_report/final_report_overleaf.zip`) |
| Final presentation | [docs/final_presentation/CWZZ_final_presentation.pdf](docs/final_presentation/CWZZ_final_presentation.pdf) (`.pptx` next to it) |
| 3-minute pitch | `docs/CWZZ 3 min pitch.pptx` |

## Main results

All numbers are from the final report, on the test years 2023–2026 H1.

- **Booking.** If travelers book the labeled flight, they have 0.8–1.4 minutes less regret per trip than if they
  book the flight with the highest on-time rate, in every test year. From 2024 Q1 on, the selection rule chose
  LightGBM classifier trial 08 (5-year training window) every quarter; in 2023 it switched between a LightGBM
  Tweedie model, a random forest and logistic regression.
- **Travel day.** The delay estimate is 0.5–1.1 minutes per flight closer to the actual delay than assuming the
  flight is on time, with most of the gain in bad weather.
- **Module 2 (distribution and temporal shift).** The booking model chosen for 2023 Q1, trained once and never
  updated, saved 0.20 minutes per trip in 2026 H1, against 1.32 for the system retrained every quarter. Our final
  model, frozen at 2024 Q1, lost only 0.04 minutes per trip, so how fast a frozen model ages depends on the model.
- **Field evaluation.** We designed a randomized trial on a booking site that compares our label with the same
  label on the flight with the highest on-time rate; it has not been run. We ran a four-person pilot on a web form
  with six past trips, in which the control arm saw no label.

## Repository layout

| Path | Contents |
|---|---|
| `src/flight_delay/` | Data pipeline, features, quarterly retraining (`rolling.py`), metrics (`evaluation.py`) |
| `scripts/` | One script per step; see [Reproducing the final results](#reproducing-the-final-results) |
| `results/ml_v2/` | Final results: backtest, travel-day minutes (`travel_minutes/`), Module 2 (`temporal/`), pilot (`pilot/`) |
| `docs/final_report/`, `docs/final_presentation/` | Final deliverables |
| `docs/` | Earlier submissions and the data guide |
| `data/releases/`, `data/reports/` | Data release manifests and data quality reports |
| `tests/` | Tests (`python -m pytest -q`) |

## Setup

Use Python 3.10 or later. From the repository root:

```bash
python3 -m venv .venv                # Windows PowerShell: py -3 -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e '.[dev,baselines,ml]'
python -m pytest -q
python scripts/download_prepared_data.py
```

`requirements-lock.txt` pins the tested versions of the core dependencies and pytest (not scikit-learn, LightGBM
or matplotlib); run `python -m pip install -r requirements-lock.txt` before the editable install to match them.

The prepared data is a [versioned release](https://github.com/is-ada/10718-CWZZ-project/releases/tag/data-2026-09-19-v1):
a 13.21 GiB download that restores 13.35 GiB, so allow at least 16 GiB of free space. The repository is private:
use a Git HTTPS credential with access, or set `GH_TOKEN` / `GITHUB_TOKEN` in your environment (tokens are not
saved to files). `python scripts/download_prepared_data.py --verify-only` checks every file against the SHA-256
manifest. To rebuild the data from the BTS and NOAA sources instead, run `python scripts/prepare_data.py`
(about 52 GiB of raw and generated data). See [docs/data_distribution.md](docs/data_distribution.md) for the
release layout.

## Reproducing the final results

Run the steps in order; every step is resumable. The tables in `docs/final_report/tables/` (including the body of
the main results and subgroup tables) are written by `final_report_tables.py` and `final_report_significance.py`,
so do not edit them by hand. Other numbers in the report are copied from the result
files named at the top of each `docs/final_report/sections/*.tex` file; update them from those files after a
rerun.

**1. Engineered features** (about 10 minutes, 6.5 GB in `data/processed/ml_extra/`, or set `CWZZ_ML_EXTRA` to
another folder):

```bash
python scripts/build_ml_features.py
```

**2. Quarterly backtest.** Every candidate model and baseline is retrained for each quarter from 2019 Q1 to
2026 Q2, and the selection rule picks one model per test quarter. The scripts are tuned for a 40-core, 500 GB
machine. On a smaller one, set `WORKERS` and `THREADS` for the stage of `run_backtest.sh` that trains every
quarter, and lower the worker and thread counts written in the other four scripts.

```bash
scripts/run_backtest.sh           # screening, shortlist, every quarter, selection (both decisions)
scripts/run_revision2.sh          # travel-day minutes and booking with capped minutes
scripts/run_travel_l1.sh          # travel day: absolute-error LightGBM trials
scripts/run_travel_dist.sh        # travel day: distribution models (median of delay ranges)
scripts/run_travel_subgroups.sh   # travel day: results by subgroup
```

**3. Module 2: frozen versus retrained** (booking only):

```bash
python scripts/temporal_frozen.py   # three models frozen at 2022 Q1, 2023 Q1 and 2024 Q1 (about 15 minutes)
python scripts/temporal_sweep.py    # trial 08 and 07 frozen at more dates; every shortlisted LightGBM frozen at 2024 Q1 (about 1 hour)
```

`temporal_sweep.py` reuses two models cached by `temporal_frozen.py`. Results go to `results/ml_v2/temporal/`.

**4. Field evaluation: power for the ideal trial**

```bash
mkdir -p results/ml_v2/field_power
for q in 2025Q1 2025Q2 2025Q3 2025Q4; do python scripts/field_power_sets.py $q results/ml_v2/field_power; done
python scripts/field_power_ideal.py results/ml_v2/field_power   # prints the power numbers
```

The per-set files in `results/ml_v2/field_power/` are regenerated and not tracked.

**5. Pilot.** The pilot's choice sets, answers and results are in `results/ml_v2/pilot/`. To redo it:

```bash
python scripts/pilot_build.py              # choice sets, labeled by the model deployment would have used
python scripts/pilot_webapp.py             # the web form as a Google Apps Script app (setup steps in the script)
python scripts/pilot_collect.py responses.csv   # the app's responses -> answers.csv, assignment.csv, post.csv
python scripts/pilot_analyze.py --one-block     # regret and label uptake, as reported
python scripts/pilot_label_pool.py         # the label on the whole pool the sets came from (about 10 minutes)
```

The generated web app (`results/ml_v2/pilot/webapp/`) is not tracked.

**6. Report tables and figures, then the report**

```bash
python scripts/report_tables.py --concise   # prints the main results by test year (ours, best baseline, difference)
python scripts/final_report_tables.py       # appendix tables (every method, Module 2) and the Module 2 figure
python scripts/final_report_significance.py # p-values (Holm-corrected), quarter-level tests, significance stars,
                                            # main results/subgroup table rows, error-bar figure; rewrites the tables
python scripts/fig_protocol.py --no-footnote --out docs/final_report/figures/train_val_test.pdf
(cd docs/final_report && latexmk -pdf main.tex \
  && rm -f final_report_overleaf.zip && zip -qr final_report_overleaf.zip main.tex *.sty sections tables figures)
```

The pilot screenshots and the trial mockup in `docs/final_report/figures/` are static images.

**7. Presentation**

```bash
python -m pip install python-pptx
python docs/final_presentation/charts.py        # charts -> docs/final_presentation/figures/
python docs/final_presentation/build_slides.py  # -> CWZZ_final_presentation.pptx
```

### Which script produces what

| Report content | Scripts |
|---|---|
| Main results by test year (from `results/ml_v2/frames_booking.csv`, `results/ml_v2/travel_minutes/frames_mae.csv`) | `run_backtest.sh`, `run_revision2.sh`, `run_travel_l1.sh`, `run_travel_dist.sh`; `report_tables.py` prints them |
| Train/validation/test figure | `fig_protocol.py` |
| Travel-day subgroups (from `results/ml_v2/travel_minutes/subgroups_mae.csv`) | `run_travel_subgroups.sh` |
| Module 2 figure and tables | `temporal_frozen.py`, `temporal_sweep.py`, `final_report_tables.py` |
| Every method by test year (appendix) | `final_report_tables.py` |
| Significance: p-values, Holm correction, quarter-level permutation tests, error-bar figure (from the files above; writes `results/ml_v2/report/significance_main.csv`, `quarter_tests_*.csv`) | `final_report_significance.py` |
| Power for the ideal trial | `field_power_sets.py`, `field_power_ideal.py` |
| Pilot | `pilot_build.py`, `pilot_webapp.py`, `pilot_collect.py`, `pilot_analyze.py`, `pilot_label_pool.py` |
| Zero-shot LLM baseline (appendix) | `run_baselines.py` |

## How the evaluation works

- **Retraining.** For every quarter from 2019 Q1 to 2026 Q2, each candidate model and baseline is retrained on
  outcomes already published when the quarter starts. Outcomes are published about 90 days late, so the model for
  a quarter starting on day T uses outcomes up to day T−90 for the travel day and T−120 for booking, which happens
  30 days before the flight. The last 91 of those days are held out to stop training early; the training window
  before them (1, 2, 3 or 5 years) is a tuned setting.
- **Selection.** For each test quarter, the rule picks the configuration with the lowest mean model metric over
  the quarters already published, leaving out the COVID quarters (2020–2021).
- **Test years.** 2023, 2024, 2025 and 2026 H1; 2022 is a supplementary year.
- **Booking metric.** Regret in minutes per trip: the booked flight's effective minutes minus those of the best
  flight in the choice set. Effective minutes are minutes late at arrival (early = 0), capped at 420; a cancelled
  or diverted flight counts as 420.
- **Travel-day metric.** Mean absolute error of the delay estimate, in minutes per flight.
- **Intervals.** 95% intervals from 2,000 resamples of whole days.

## Data

Flights from January 2016 to June 2026 with at least one endpoint at the 30 hubs (BTS Reporting Carrier On-Time
Performance), and hourly weather from NOAA Local Climatological Data v2 for every endpoint airport. Inputs follow
assumed availability rules: outcomes only after a 90-day publication lag, and weather observations at least 15
minutes and at most 3 hours old. The archives keep only the final schedule, so this is a backtest under these
assumptions, not a record of what was known at the time. See the [data guide](docs/data_guide.md) ([中文](docs/data_guide_zh.md)) for coverage,
schemas and limitations; measured coverage is in [data/reports/summary.json](data/reports/summary.json).

<details>
<summary>Data interface (loaders and custom booking times)</summary>

```python
from flight_delay.dataset import load_dataset, empirical_probabilities, iter_batches

X, y, metadata = load_dataset(horizon="travel_day", split="test", task="cancellation", limit=10_000)
probabilities = empirical_probabilities(X)

# Stream full training data to keep memory bounded.
for X_batch, y_batch, metadata in iter_batches(split="train", task="delay"):
    pass
```

These loaders use fixed splits (train 2016–2023, validation 2024, test 2025, recent test 2026 H1), not the
quarterly retraining of the final results. Delay classes are 0: under 15 minutes, 1: 15–59, 2: 60 or more.

The full-size `booking/` table is a 30-day reference snapshot. To compute inputs at another booking time, use
`build_booking_dataset`; changing the timestamp on a cached row is unsafe.

```python
import duckdb
from flight_delay.booking import build_booking_dataset

with duckdb.connect("data/flight_delay.duckdb", read_only=True) as con:
    requests = con.sql("""
        SELECT flight_id FROM flights
        WHERE flight_date = DATE '2025-07-15' AND timestamp_valid
        ORDER BY flight_id LIMIT 20
    """).df()

booking = build_booking_dataset(requests, booking_time="2025-07-01T12:00:00Z")
X, y, metadata = booking.for_task("cancellation")
booking_7d = build_booking_dataset(requests, lead_time_hours=7 * 24, include_weather=True)
```

The same from the command line:

```bash
# flight_ids.csv has a flight_id column; one booking time for all rows
python scripts/build_booking_features.py --requests flight_ids.csv --booking-time 2025-07-01T12:00:00Z \
  --output data/processed/my_booking_queries
python scripts/build_booking_features.py --requests flight_ids.csv --lead-time-hours 168 --include-weather \
  --output data/processed/booking_7d
# a different time per row: give requests.csv flight_id and booking_time columns and omit --booking-time
```

Checks: `python scripts/validate_booking_queries.py` (custom booking times on real flights) and
`python scripts/validate_data.py --verify-downloads` (a build including the source downloads). The DuckDB views
use this checkout's absolute paths; after moving the checkout, run `python scripts/prepare_data.py --stage catalog`.

</details>

## Earlier submissions

The final report replaces the numbers in these documents.

| Submission | Document | Code |
|---|---|---|
| Proposal | [docs/scope_and_proposal.md](docs/scope_and_proposal.md) | |
| Baselines | [docs/baselines_report.md](docs/baselines_report.md) (PDF next to it) | `python scripts/run_baselines.py`; `--skip-llm` skips the LLM, which otherwise needs the `claude` CLI for calls not cached in `results/llm/` |
| ML solution | [docs/ml_report.md](docs/ml_report.md) (PDF next to it) | `python scripts/run_ml.py {tune,select,test} --horizon travel_day`, then `--horizon booking`; outputs in `results/ml/` |
| ML system evaluation | [docs/ml_revision/main.pdf](docs/ml_revision/main.pdf) | The backtest above; figures from `python scripts/analyze_backtest.py` |
