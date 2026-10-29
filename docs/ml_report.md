# Initial ML Solution — Weather-Aware Flight Disruption Prediction

**Team CWZZ** · Ada Chen, Frank Wu, Oliver Zhang, Tianjie Zhang · 10-718
Code: <https://github.com/is-ada/10718-CWZZ-project/tree/ml-solution> — `scripts/run_ml.py`,
`scripts/analyze_ml.py`, `src/flight_delay/{rolling,ml_features,models,evaluation}.py`; results in
`results/ml/`.

The system supports two traveler decisions, unchanged from the baselines report:
(1) **at booking** (30 days out), recommend the nonstop flight least likely to be disrupted among
comparable options; (2) **on the travel day** (2 hours before departure), warn a ticket holder whose
flight is at high risk. *Disrupted* = cancelled, diverted, or arriving 60+ minutes late (about 10%
of flights). Section numbers follow the assignment's parts.

*The submitted version is the LaTeX report in `docs/ml_report_latex/` (`main.tex`, `main.pdf`), which
adds limitations and model-default details to this text.*

## Part 1 · Revisions from the midpoint feedback

Three items were marked Needs Work (capacity, metric and split). The zero-shot LLM baseline met
expectations but drew a comment, which we also act on. Everything else met expectations and is
unchanged.

**1. Capacity (Needs Work) and 2. Metric (Needs Work): the daily 5% warning budget.**
*Feedback:* a daily top-5% budget does not fit travelers. On a bad-weather day every flight may be
late, and a passenger cares whether *their* flight is disrupted, not whether it ranks in the top 5%
of that day's flights.
*Change:* the travel-day warning no longer has a quota. Each flight is judged on its own: it is
warned when its predicted risk is at or above a **threshold fixed before the quarter begins**. The
capacity constraint is now the traveler's tolerance for false alarms. The threshold is the score
that would have warned **5% of non-disrupted trips in the same quarter one year earlier** (1 in 20
trips that turn out fine). Because conditions change between years, the false-alarm rate in the
new quarter is only approximately 5% (2.9–8.0% across 2025's quarters), so we report it for every
quarter. The task metric is **recall**: the share of disrupted trips that were warned. On a storm
day many flights can be warned; on a calm day almost none are. We also report how often the
threshold produces mass warnings (days with more than 20% of flights warned).
*Why:* this is the trade-off one traveler faces: how many disruptions are caught for a tolerable
number of false alarms. It does not depend on how other flights that day are doing.
The booking capacity (k = 1 flight per choice set) was not flagged and is unchanged.

**3. Split (Needs Work): one time split is not enough, and training data should be recent.**
*Feedback:* use several time splits (for example, train on data before 2022 and test on 2022, then
before 2023 and test on 2023), and more realistic windows such as three months ("do people book
flights a year out?").
*Change:* we replaced the single train-2016–2023 / test-2025 split with **rolling-origin,
quarterly retraining**. For each calendar quarter, a model is trained only on flights whose
outcomes would already be published when that quarter begins. That gives 18 folds:

| Purpose | Quarters | Used for |
|---|---|---|
| Model selection | 2024 Q1–Q4 (4 folds) | choosing hyperparameters and the final model |
| **Test** | **2025 Q1–Q4 (4 folds)** | the reported results; nothing was tuned on it |
| Later test | 2026 Q1–Q2 (2 folds) | checking that results hold one more year out |
| Back-tests | 2022 Q1 – 2023 Q4 (8 folds) | stability of the frozen final model in other years |

Each fold's training data ends 90 days (travel day) or 120 days (booking: 30-day lead + 90 days)
before the quarter starts. So the newest training data is at most about 6 months (travel day) or
7 months (booking) older than any flight the model predicts. Under the old split, a December 2025 flight was predicted by a model whose newest
data was 24 months old. The baselines were re-run on exactly these folds (Part 2).

**4. LLM baseline: travelers would not use an LLM for this.**
*Change:* the zero-shot LLM is dropped from the comparison. The baselines are now the non-ML rules
travelers actually use (published on-time percentage, earliest flight, checking the weather) and
logistic regression. The LLM's earlier numbers stay in the baselines report for the record; they
were no better than the simple rules.

## Part 2 · Evaluation setup

The setup **changed** from the baselines report in two ways the feedback asked for (the travel-day
metric and the split). We therefore **re-ran every baseline on the new setup**: same folds, same
rows, same scoring code as the ML models (`scripts/run_ml.py`). The booking metric is unchanged.

**Task metrics** (what the traveler experiences):

| Decision | Unit | Population | Task metric | Constraint |
|---|---|---|---|---|
| Booking | a choice set (one trip) | all 2025 choice sets: nonstop flights with the same origin, destination, date and departure period (morning / afternoon / evening), ≥ 2 options; 1.5 M sets | disruption rate of the recommended flight (lower is better) | k = 1 recommendation per set |
| Travel day | a flight (one ticket holder's trip) | all 2025 flights touching one of the 30 hubs, with a known outcome; 6.5 M | **recall**: share of disrupted flights that were warned (higher is better) | warn when risk ≥ a threshold fixed *before* the quarter, set so 5% of non-disrupted flights in **the same quarter one year earlier** would be warned (see below) |

For the travel day we also report the realized false-alarm rate (does the constraint hold?),
precision (how often a warning comes true), the share of flights warned, and how many days more
than 20% of flights are warned. Uncertainty: 95% intervals from resampling whole days (2,000
draws), because disruptions cluster on storm and outage days, and paired differences against a
reference baseline on the same resampled days.

**Model metrics** (what we choose models by, on the 2024 folds):

- *Booking:* the task metric itself. The capacity (one pick per choice set) applies directly to
  the ranking, and the metric depends only on the order of scores within each set.
- *Travel day:* **recall at a 5% false-alarm rate with the threshold set within the evaluated
  quarter** (one point on the ROC curve). Here the threshold is computed from the quarter's own
  outcomes, so exactly 5% of its normal flights are warned. That uses hindsight and could not be
  deployed, but it removes threshold drift and measures only how well the model ranks flights. The
  task metric cannot separate the two: with a pre-set threshold, a model whose scores happen to
  rise in a stormy quarter warns more flights and gets both more recall *and* more false alarms.
  Choosing on the task metric would reward that drift, not better ranking.
- Secondary: Brier score and log loss of P(disrupted), because users see the probability.

**Validation setting.** Rolling-origin folds (Part 1): each quarter is predicted by a model
trained on outcomes published before it starts, and the warning threshold comes from data
published before it starts. We planned to set the threshold on the last 91 labeled days. The
2024 selection folds showed that this window always comes from a different season (Part 6), so
before testing we switched to the same calendar quarter one year earlier, chosen by a rule written
into the code before 2025 was scored. This matches deployment: the service would retrain every
quarter on newly published BTS data and could set its threshold only from past data. Selection
used the four 2024 folds; the four 2025 folds are the test.

**Why the best model on the model metric should do well on the task metric, and when it would
not.** At booking they are the same quantity. On the travel day, at a fixed false-alarm rate,
recall depends only on how well the scores rank disrupted above normal flights, so a better
ranking gives more recall at the same false-alarm rate. That holds only if the pre-set threshold
lands near 5% false alarms in the new quarter. It breaks if the score distribution shifts between
the threshold window and the quarter: a season change (this is why the last-91-days window
failed on 2024), a year-to-year change in the same season (weather, airline staffing), a schedule change, or a model whose probabilities are sensitive to features that
drift (for example, long-window history after a disruption-heavy year). Then a model can rank
better but warn too often or too rarely. We check this by reporting the realized false-alarm rate
for every quarter, and by showing both metrics side by side in Part 7. A method that gains task
recall only by warning more shows up as a higher false-alarm rate.

**Deployment targets.** The booking and probability targets are the ones the baselines report set
before any model was built. The travel-day targets replace that report's precision target, because
the metric changed. We set them after the 2024 tuning runs and before any 2025 result was computed.

- *Travel day:* recall of **at least 25% at a 5% false-alarm rate** (model metric, 2025 pooled), and
  at least **5 pp above the best baseline**, with the paired day-bootstrap interval excluding zero.
  At a 10% base rate, 25% recall at 5% false alarms means about 36% of warnings come true, above
  the 30% precision the baselines report required. With the pre-set threshold, the realized
  false-alarm rate must stay between 3% and 7% in every quarter.
- *Booking:* a picked-flight disruption rate at least **1.0 pp below the best baseline** (pooled
  2025), with the paired interval excluding zero: one fewer disrupted trip per 100 bookings.
- *Probabilities:* disruption Brier score below the logistic-regression baseline's, in each horizon.

## Part 3 · Methodology: from raw data to a trained model

**Raw data → flight table** (unchanged from the baselines; `docs/data_guide.md`). BTS on-time
performance records for every domestic flight touching one of 30 large US hubs, 2016 – June 2026,
joined to NOAA hourly surface observations (ISD) at both airports. One row per scheduled flight,
keyed by a hashed `flight_id`. Outcome labels (cancelled, diverted, arrival-delay class) are kept
in a separate table and joined only for training and scoring.

**What is computed when.** Every input is computed as of the prediction time, from information
that exists then:

| Input group | Booking (30 days before) | Travel day (2 h before departure) | Why it helps |
|---|---|---|---|
| Schedule: carrier, origin, destination, departure/arrival time, distance, block time, month, weekday, day of month, hub flags | published schedule | same | time of day and route structure are the strongest single signals |
| 30-day history (features already in our released dataset): cancel / 15–59 min / 60+ min rates and counts for flight number, route, airline, all flights | window ends 90 days before the booking date | ends 90 days before the flight | recent reliability of this flight and its route |
| **New:** 365-day history: disruption rate, cancel rate and count for flight number, route, airline, origin, destination, airline×origin, origin×hour, destination×hour | flight dates d−485 … d−121 | d−455 … d−91 | a 30-day window is noisy; a year is not, and adds airport- and hour-level reliability |
| **New:** same season last year: disruption rate and count for flight, route, origin, destination | d−380 … d−350 | same | seasonal risk (winter storms, summer thunderstorms) for this place |
| **New:** schedule congestion: departures at the origin in that hour and that day, arrivals at the destination, route frequency and this flight's position in the day, airline's flights at the origin and minutes since its first departure | published schedule (no outcomes) | same | crowded banks and late-in-the-day rotations accumulate delay |
| **New:** holiday proximity: signed days to the nearest major US travel holiday (±15) | calendar | same | holiday peaks |
| Weather at origin and destination (the latest observation made at least 15 minutes before the cutoff, allowing for reporting delay): temperature, dew point, humidity, wind, gusts, visibility, ceiling, pressure, precipitation, thunderstorm/snow/freezing/fog/rain flags, observation age, checklist count | — (weather 30 days out is not knowable) | at the cutoff | current conditions drive same-day disruption |
| **New:** network weather: number of the 30 hubs reporting an adverse condition in the clock hour before this flight's cutoff, and the largest such count over the 3 hours before it | — | observations from earlier clock hours only | storms at other hubs propagate through aircraft rotations |

That gives **85 model inputs at booking and 132 on the travel day** (43 and 88 without the new
features). Excluded on purpose: `year` (would extrapolate a trend), the flight number itself (a
high-cardinality ID; its history enters through the flight-level rates), and anything known only
after departure (tail number, actual times, inbound-aircraft delay; see the data guide).

**Leakage checks.** (1) Every history window ends at or before the last flight date whose outcome
would be published at prediction time (90-day BTS lag), verified against a direct SQL recount on
sampled flights (exact match for every window and level). (2) Congestion counts use only the
schedule, never outcomes. (3) Network weather counts only observations from the clock hours before
the flight's own cutoff. (4) Each fold's model is trained only on flights before the fold's label
cutoff. The last 91 labeled days before the quarter (the *calibration window*) are held out of
training and used for early stopping. The warning threshold uses the same quarter one year earlier,
which lies inside the training window. Training uses only a hashed sample of the flights in that
window (below), so the threshold is computed on the remaining flights, which the model never saw.
(5) Imputation medians, clipping bounds, category lists and one-hot levels are fit on the training
rows only. (6) Model and hyperparameter choices used only
2024 folds; 2025 and 2026 were scored once, after the final model was frozen.

**Missing values.** Missing history is common and informative (a new flight number has no record:
54–65% of flights, depending on the season, lack 365-day flight-level history; about 1% lack route
history). LightGBM handles missing values natively, learning which branch they take. For the
logistic regression, random forest and MLP, numeric inputs are median-imputed with a
missing-indicator column. Weather values flagged as suspect or erroneous by NOAA are set to
missing rather than used. Some weather gaps carry meaning: gusts are reported only when they occur
(missing 83% of the time), and ceiling is missing (38%) when the sky has no ceiling, which a
separate flag records.

**Outliers.** Tree models are insensitive to monotone transforms and extreme values. For the
linear and neural models, numeric inputs are clipped to their training 0.1–99.9th percentiles and
standardized. Flagged weather readings are removed upstream (above).

**Training rows.** Each fold trains on a deterministic hashed sample of 2 M flights from its
training window (about 6% of the final model's 5-year window). The logistic regression, random
forest and MLP candidates use 0.5 M because they are slower; the logistic-regression baseline uses
1 M. A completed flight with no recorded arrival delay has an unknown outcome: it is left out of
training and of recall and false-alarm counts, but still gets a prediction. All models predict
P(disrupted) directly as a binary target.

## Part 4 · Model families

Every family below was run on both horizons, with the same features, training rows and folds.
Stage 1 (tuning) trains each configuration once, on the training window of the 2024 Q1 fold, and
scores it on a hashed 30% of routes over all of 2024 (about 2 M flights; whole routes are kept so booking choice
sets stay intact). Stage 2 (Part 6) retrains the best candidates on all four 2024 folds.

| Family | Tuned hyperparameters and ranges | Runs per horizon | Best stage-1 score: travel day (recall @ 5% false alarms) / booking (picked disruption rate) |
|---|---|---|---|
| **Gradient-boosted trees (LightGBM)** | random search: learning rate 0.03–0.15 (log); leaves 15–511 (log); min. rows per leaf 20–5,000 (log); feature fraction 0.4–1.0; row (bagging) fraction 0.5–1.0; L2 penalty 10⁻³–30 (log); categorical smoothing 1–100; **training window 1, 2, 3 or 5 years** | 20 random trials + 1 with library defaults (3-year window) | 25.3% / 7.67% (trial 08, 5-year window) |
| LightGBM, history-only ablation | defaults; only the released schedule and 30-day history features (no new features, no weather) | 1 | 22.2% / 7.94% |
| Logistic regression (all features) | L2 strength C ∈ {0.01, 0.1, 1, 10} | 4 | 20.6% / 7.78% (C = 0.01) |
| Random forest | min. rows per leaf ∈ {50, 500} × features per split ∈ {10%, 30%} | 4 | 21.6% / 8.00% |
| Neural network (MLP) | three (hidden layers, L2 α) pairs: ((64), 10⁻⁴), ((128, 64), 10⁻⁴), ((256, 128), 10⁻³) | 3 | 22.8% / 7.82% |
| *Baselines on the same sample* | — | — | logistic baseline 16.1% / 8.17%; checklist 11.1%; earliest flight 8.12%; on-time % 4.5% / 8.34% |

In total **33 model configurations per horizon** were trained in stage 1 (66 overall), plus the
re-run baselines. With 20 random trials, the chance that at least one lands in the best 5% of the
search space is 1 − 0.95²⁰ = 64%. The other families got a small grid over the one or two settings
that matter most for each. The two best trials in *both* horizons were the same two
configurations (trials 08 and 03), and the three best on the travel day all used the longest window
we tried (5 years) with a learning rate ≤ 0.05. The other two 5-year trials used a learning rate
near 0.13 and stopped after 43–69 trees. Window
length mattered more than any tree setting, and longer windows are a next step.

**Defaults and why.** LightGBM uses `bagging_freq = 1`, `max_cat_to_onehot = 4` and a maximum of
3,000 trees with early stopping (100 rounds) on the calibration window's log loss (Part 3), so the number of
trees is chosen per fold rather than tuned. Random forest uses 150 trees, fixed for compute (adding trees
does not overfit a forest; it only reduces variance). The MLP uses Adam with learning rate 10⁻³,
batch 4,096, and early stopping on a 10% internal split. The training sample is fixed at 2 M rows
(0.5 M for the slower families) for compute. Within LightGBM, the training-window length is tuned
(1, 2, 3 or 5 years) while the number of rows is held fixed, so a longer window is a sparser
sample of more seasons.

**Considered but not run.**

- *XGBoost / CatBoost:* the same family as LightGBM (gradient-boosted trees); with 20 tuned
  LightGBM trials, a second implementation would mostly measure implementation noise.
- *Tabular foundation models (TabPFN and similar):* designed for up to roughly 10⁴ training rows and a
  few hundred features; our folds have 2 M rows and the signal is in rare (10%) events spread over
  many airports and seasons, so a 10⁴-row context would discard most of it.
- *LLMs (few-shot or fine-tuned):* dropped per the feedback (travelers would not use one), and the
  zero-shot version was no better than the simple rules.
- *Sequence or graph models of aircraft rotations / the airport network:* the strongest known
  same-day signal is the inbound aircraft's delay, but tail numbers and real-time positions are
  not available at our prediction times in this dataset. The network-weather count is our
  available-at-prediction-time substitute.

## Part 6 · Model selection

**Two stages, both on 2024 only.**

1. *Tuning* (Part 4): 33 configurations per horizon, trained once on the 2024 Q1 fold's windows and
   scored on the 2024 route sample with the model metric (booking: picked-flight disruption rate;
   travel day: recall at a 5% false-alarm rate).
2. *Selection:* the three best LightGBM trials, LightGBM with default parameters, and the best
   configuration of each other family (seven candidates per horizon) were each **retrained four times**, once per 2024 quarterly fold,
   exactly as they would be deployed, together with all baselines. Candidates were compared on the
   model metric pooled over the four quarters (all 2024 choice sets / all 2024 disrupted flights),
   with day-bootstrap intervals. The best one was frozen in `results/ml/final_{horizon}.json`
   before any 2025 flight was scored.

**2024 selection results** (pooled over four quarterly folds; brackets: 95% day-bootstrap interval):

| Candidate | Travel day: recall at 5% false alarms | Booking: picked-flight disruption rate | Brier (travel / booking) |
|---|---|---|---|
| **LightGBM trial 03 (selected in both)** | **25.0%** [22.7, 27.4] | **7.74%** [7.12, 8.37] | 0.0745 / 0.0797 |
| LightGBM trial 08 | 24.8% | 7.75% | 0.0746 / 0.0804 |
| LightGBM trial 01 (travel) / 15 (booking) | 24.8% | 7.80% | 0.0747 / 0.0800 |
| LightGBM, default parameters | 23.6% | 7.86% | 0.0757 / 0.0806 |
| MLP (best per horizon) | 22.1% | 7.81% | 0.0761 / 0.0795 |
| Random forest (best per horizon) | 21.7% | 7.77% | 0.0769 / 0.0795 |
| Logistic regression, all features | 21.1% | 7.84% | 0.0768 / 0.0798 |
| *C logistic-regression baseline* | *16.5%* | *8.23%* | *0.0785 / 0.0805* |
| *Weather checklist (travel) / earliest flight (booking)* | *11.5%* | *8.27%* | — |
| *Published on-time %* | *5.9%* | *8.44%* | — |
| *Random pick (booking; average over the options)* | — | *9.03%* | — |

The same configuration (trial 03: 5-year window, learning rate 0.030, 206 leaves, ≥ 608 flights per
leaf, 83% of features per tree) won both horizons, and its margin over the next two LightGBM trials
is within noise (0.2 pp on the travel day; 0.01–0.06 pp at booking). LightGBM was clearly ahead of the other families on
the travel day (+2.9 pp recall over the MLP). On booking, all ML families are within 0.12 pp of each
other, and the random forest and MLP have slightly better Brier scores. Booking has little signal
beyond what every model finds, so the choice there matters little. We kept one model per horizon,
the best on the model metric, rather than an ensemble, so the result is a single reproducible
configuration.

**What the selection folds showed about the warning threshold.** With the threshold set on the
most recent 91 labeled days (the rule planned in Part 2), the selected model's realized false-alarm
rate in 2024 was 2.4%, 9.9%, 13.6% and 1.5% in Q1–Q4, far from the 5% target. Because of the
90-day publication lag, the 91-day window always comes from a different season than the quarter it
serves (for Q3 it is roughly January–March). This was a validation finding, so we were free to
change the rule before testing. The test stage computes three threshold windows for every method,
all from data available before the quarter: the last 91 labeled days; the same quarter one year
earlier; and the last 365 labeled days. The latter two overlap the training window, so flights in
the training sample are left out of them. The rule is chosen by
a criterion fixed in code (`choose_threshold_rule`): the window whose realized false-alarm rate for
the final model is closest to 5% on average over the four 2024 quarters. The choice is written to
`results/ml/threshold_rule_travel_day.json` before 2025 is scored. Part 7 reports the chosen rule's
results as the task metric.

The criterion chose **the same quarter one year earlier**. Mean absolute deviation of the selected
model's false-alarm rate from 5% over 2024 was 1.5 pp for that window, 2.6 pp for the last 365
days and 4.9 pp for the last 91 days. With it, the 2024 realized false-alarm rates were 3.8%, 4.7%,
5.4% and 9.1% (Q1–Q4). The baselines' rates also became much steadier; for example, the published
on-time percentage's quarterly false-alarm rate ranged 0.4–34% under the 91-day rule and 0.9–7.1%
under the chosen one. Q4 still ran high, so our 3–7% target already failed once on validation data.
We kept the target unchanged and report it against 2025 in Part 7.

## Part 7 · Results

Every number below is from the four **2025 quarterly test folds**, pooled (one frozen
configuration, retrained per quarter; baselines re-run on the same folds and rows). Brackets are
95% day-bootstrap intervals; Δ is the paired difference on the same resampled days. Files:
`results/ml/test_*_pooled_2025.csv`, `test_*_folds.csv`, `subgroups_*.csv`.

### Travel day: warn a ticket holder 2 hours before departure (6.5 M flights, 10.0% disrupted)

| Method | **Recall at pre-set threshold (task)** | Realized false-alarm rate (pooled) | Precision | Recall at 5% false alarms (model) | Days (of 365) with > 20% of flights warned | Brier |
|---|---|---|---|---|---|---|
| **ML: LightGBM** | **25.6%** [23.2, 27.9] | 5.0% | **36.2%** | **26.3%** [24.0, 28.5] | 20 | **0.0817** |
| C Logistic-regression baseline | 19.6% [17.7, 21.3] | 5.5% | 28.4% | 18.5% [16.9, 20.2] | 17 | 0.0860 |
| A4 Weather checklist, history ties (current-practice proxy) | 12.7% [11.5, 14.0] | 4.7% | 23.0% | 13.3% [12.0, 14.5] | 3 | — |
| A4b Weather checklist only | 11.5% [10.3, 12.7] | 4.7% | 21.3% | 12.0% [10.8, 13.3] | 3 | — |
| A2 Major-disruption frequency | 7.5% [6.7, 8.4] | 5.4% | 13.4% | 7.1% [6.4, 7.9] | 3 | 0.0915 |
| A1 Published on-time % | 5.9% [5.2, 6.6] | 4.3% | 13.3% | 7.0% [6.3, 7.7] | 2 | — |

**ML − best baseline (logistic regression):** task metric **+6.0 pp** [+4.3, +7.8]; model metric
**+7.8 pp** [+6.0, +9.6]. Against the weather checklist: +12.8 pp and +13.0 pp. ML is ahead of
logistic regression in every 2025 quarter (task metric: +5.8, +4.9, +3.5, +10.3 pp, all intervals
above zero). On the model metric it is also ahead in 2026 H1 (27.6% vs 20.1%) and in all eight
2022–2023 back-test quarters (23.3% vs 16.8% pooled). Under the baselines report's original metric (old single split,
top 5% of flights per day) it reaches 32.2% precision against 25.4% for logistic regression and
19.7% for the checklist, which clears that report's 30% target.

**Against our deployment targets:** recall at 5% false alarms ≥ 25% — **met** (26.3%); ≥ 5 pp
above the best baseline with the interval excluding zero — **met** (+7.8 [6.0, 9.6]); Brier below
logistic regression — **met** (0.0817 vs 0.0860); realized false-alarm rate between 3% and 7% in
every quarter — **not met**: 4.8%, 4.4%, **2.9%**, **8.0%** for Q1–Q4, and 18.9% in December 2025
alone. On its worst day in Q4 2025, the model warned 70% of that day's flights.

### Booking: recommend 1 flight per choice set (1.5 M sets)

| Method | **Picked-flight disruption rate** | Δ vs A1 (current practice) | Brier |
|---|---|---|---|
| *Random pick (average over the options)* | *10.09%* | | |
| A1 Published on-time % (current practice) | 9.33% [8.74, 9.95] | — | — |
| A2 Major-disruption frequency | 9.37% [8.77, 9.98] | +0.04 pp [+0.01, +0.06] | 0.0909 |
| A3 Earliest departure | 9.15% [8.58, 9.73] | −0.19 pp [−0.24, −0.14] | — |
| C Logistic-regression baseline | 9.14% [8.57, 9.73] | −0.20 pp [−0.24, −0.15] | 0.0884 |
| **ML: LightGBM** | **8.64%** [8.06, 9.23] | **−0.69 pp** [−0.75, −0.64] | **0.0876** |
| *Oracle (best option in hindsight)* | *2.46%* | | |

**ML − best baseline (logistic regression): −0.50 pp** [−0.56, −0.45], one fewer disrupted trip
per 200 bookings, and 19% of the gap between a random pick and the oracle (baselines: 9–12%).
It is ahead of every baseline in every 2025 quarter, in 2026 H1 (8.77% vs 9.40% for the best
baseline) and in 2022–2023 (8.03% vs 8.45%).
**Against our target** (≥ 1.0 pp below the best baseline): **not met**. The gain is consistent across
periods but half the size we set as worth a new product.

### How much better, and is it enough to deploy?

- **Travel day: worth deploying as a pilot, not yet as a product.** ML catches about one
  disrupted trip in four (26%) at 1 false alarm per 20 normal trips, 8 pp (42%) more than the best
  baseline and twice the weather checklist, and 36% of its warnings come true. What blocks a full
  launch is the **threshold**, not the ranking. A threshold set from last year's same quarter
  missed the 5% false-alarm rate by up to 3 pp per quarter, and by 14 pp in December 2025 (18.9%).
  A deployed version needs a
  monitored threshold (for example, re-set monthly as outcomes are published, or a cap on the
  share of flights warned per day) before travelers can trust "1 false alarm in 20".
- **Booking: not worth a separate product by our own bar.** The model is consistently better than
  the on-time percentage travelers use today (−0.69 pp, or 7% fewer disrupted bookings), but a
  half-point gain is hard for a traveler to notice. The better product is the simple advice
  ("prefer earlier flights and the more reliable airline") with the model as a tie-breaker. ML
  effort belongs on the travel day.
- **Probabilities.** Brier improves on both horizons, but the model **under-predicts**: in 2025,
  in every tenth of flights sorted by predicted risk, the observed disruption rate was higher than
  the average prediction, by 5–16% of the prediction on the travel day and 16–32% at booking. The logistic baseline under-predicts too (3–29%), so this is mostly 2025 being a
  worse year than the training years; the 5-year window, which includes the low-disruption
  2020–2021 period, likely adds to it. Ranking is unaffected, but probabilities shown to users need
  recalibration on recent data.

### Where the model does worse than the baselines

Travel day, at the pre-set threshold (recall and false-alarm rate per subgroup vs logistic regression
and the checklist; `results/ml/subgroups_travel_day.csv`):

- **Time:** at the model metric (threshold set within the quarter) ML beats logistic regression in
  every quarter. With the pre-set threshold, **August 2025** recall is 4.8 pp *lower* than logistic
  regression [−7.7, −1.7], and in **September** ML recall is only 5.2%. These were calm months where
  last year's threshold was too high (ML false alarms 2.2% and 0.4%). **December 2025** is the opposite failure: 18.9% false alarms.
  The weakness is threshold drift by month, which the quarterly rule cannot follow.
- **Geography and airline:** recall is lower than logistic regression's at **Delta's hubs**
  (ATL −3.4, DTW −3.4, MSP −4.6, SLC −4.6, SEA −1.8 pp) and for **Delta flights** (−3.2 pp
  [−5.7, −0.8]), and at PHX (−1.2 pp). The false-alarm rate there is also 2–5 pp lower: the model has
  learned that these operations are reliable and warns less. That points to a more cautious
  operating point rather than worse ranking, though we did not measure ranking per hub. Either way,
  travelers at those hubs get fewer of their disruptions flagged.
- **Weather:** on flights with 2+ adverse conditions, the checklist warns almost everyone (recall
  99%, false alarms 99%). ML's recall there is lower (72%), with a third of the false alarms (33%).
  On **morning flights**, ML recall is 12.4%, 2.8 pp below the checklist's 15.2%, again with 4 pp
  fewer false alarms (1.8% vs 5.8%).
- **Where ML gains most:** evening flights (+8.2 pp vs logistic regression), flights with thin
  flight-number history (+8.1 pp, vs +1.8 pp for flights with ≥ 20 past operations), the New York
  airports, FLL/MCO, JetBlue and the regional carriers.
- **Small airports:** flights between a hub and a small airport gain less (+5.1 pp vs logistic
  regression) than hub-to-hub flights (+7.4 pp). ML recall is therefore 2.2 pp lower for
  small-airport flights (24.7% vs 26.9%). Logistic regression has no such gap (19.6% vs 19.5%), so
  the model slightly widens the small-community gap we committed to watching. Its false-alarm rate
  there is also lower (4.7% vs 5.5%).

Booking (`results/ml/subgroups_booking.csv`): ML is better than *every* baseline in every quarter,
departure period, set size and endpoint type, with every interval below zero. It is **not**
significantly better than logistic regression or earliest departure at **LGA, JFK, EWR, BOS, FLL,
TPA and MDW** (point differences −0.25 to +0.22 pp, intervals include zero), possibly because
congestion at these airports affects every option similarly. Gains are smallest when all options
are on **one airline** (−0.08 pp vs logistic regression; −0.06 pp vs earliest departure, with an
interval that just reaches zero) and when every option has ≥ 20 past operations (−0.11 pp,
interval includes zero), and largest
for **evening** sets (−1.26 pp), sets with **4+ options** (−0.81 pp) and **several airlines**
(−0.74 pp). The model mostly helps by choosing among airlines and among later departures.

### Next steps

1. Fix the warning threshold: re-set it monthly as outcomes are published, add a cap on the daily
   warning share, and test both on the 2024 folds before touching 2025 again.
2. Recalibrate probabilities on the most recent labeled year (for example, isotonic regression on
   the calibration window), and test training windows longer than 5 years or with 2020–2021
   down-weighted.
3. For booking, add airline-level operational features (recent cancellations by airline and hub)
   and evaluate whether a ranking objective (LambdaRank within choice sets) helps more than a
   better P(disrupted).
