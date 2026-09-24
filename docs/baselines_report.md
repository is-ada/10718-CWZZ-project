# Baselines — Weather-Aware Flight Disruption Prediction

**Team CWZZ** · Ada Chen, Frank Wu, Oliver Zhang, Tianjie Zhang · 10-718
Code: <https://github.com/is-ada/10718-CWZZ-project> — `scripts/run_baselines.py`,
`src/flight_delay/{evaluation,baselines,llm_baseline}.py`, results in `results/baselines/`.

## Part 1 · Revised proposal

We revised every answer that received a 1 (Q2, Q4a, Q7, Q8, Q9, Q11). The central change,
following the Q2 feedback, is that the system's goal is a *traveler's decision*, not a
well-calibrated probability. That decision determines the capacity (Q4), the metric (Part 2)
and the baselines (Q8, Q9, Part 3).

### Q2 · The goal

**Original.** Our goal is to provide accurate, well-calibrated predictions of each flight's
cancellation probability and arrival-delay severity. We will measure success using probability
prediction error and calibration on unseen flights. For example, among flights assigned a 20%
cancellation probability, approximately 20% should actually be cancelled.

**Revised.** The goal is to reduce the travel disruption our users experience. A *disruption* is
a flight that is cancelled, diverted, or arrives 60 minutes or more late: the outcomes that break
connections, appointments and ground arrangements. The system supports two decisions.
(1) **At booking**, a traveler chooses one of the nonstop flights on their route and day; we
recommend the option least likely to be disrupted. (2) **On the travel day**, a traveler who
already holds a ticket gets a warning two hours before departure if their flight is at unusually
high risk, so they can make backup plans (rebook, alert a pickup, protect a connection). We
measure (1) by the disruption rate of the flights users book, compared with flights chosen using
the on-time statistics travel sites already show; and (2) by the fraction of warnings that are
followed by a real disruption. Calibrated probabilities remain a secondary goal because the
report shows them to the user.

**What changed.** The goal moved from model accuracy to the traveler outcome (disruptions
experienced), and names the two concrete decisions the output supports.

### Q4a · Capacity

**Original.** They can act on one flight's risk report per query.

**Revised.** At booking, a traveler books exactly **one flight per trip** from the nonstop options
on their route and date that leave in the part of the day they can travel (morning, afternoon or
evening). So the constraint is *k = 1 per choice set*. In 2025 there are 1.5 M such choice sets, with
a median of 2 and a mean of 3.1 options. On the
travel day the constraint is the traveler's attention: a warning costs effort (calling the airline,
rebooking, changing plans), and warnings that fire too often are ignored. We set a warning budget
of **5% of flights per day** (about one trip in twenty), roughly half the 2025 disruption base rate
of about 10%. At that level a warning is unusual enough to be acted on.

**What changed.** The capacity is now tied to the two decisions: one booking per choice set, and
a fixed warning budget per day.

### Q7 · How would you know it worked?

**Original.** The main metrics will be Brier scores for cancellation and delay-category
probabilities. We will also measure calibration and PR-AUC for cancellation and major delays.
After launch, we will save predictions and compare them with confirmed flight outcomes. At 3
months, we will check early accuracy, calibration, and system reliability; at 6 and 9 months, we
will evaluate performance across airlines, airports, routes, and seasons; and at 12 months, we will
evaluate a full year of predictions and determine whether performance remains stable. We will also
prospectively test the interface with approximately 20–30 travelers to assess whether the
predictions are understandable and useful for travel planning.

**Revised.** *Model evaluation* (offline, this course). The primary metrics come from the two
decisions: (i) the **disruption rate of the top-1 recommended flight per choice set** (same route,
date and departure period) on the 2025 test year, compared with ranking by the published on-time
percentage; and (ii) **precision of the top 5% highest-risk flights per day** two hours before
departure. Brier score and
calibration are secondary: they matter because users read the probabilities, but a model that
does not improve (i) or (ii) is not worth deploying. For the ML model we will also break (i) and
(ii) down by airport size and airline (see Q11); this first pass reports only the overall numbers. *System evaluation* (beyond the course). The real test is whether users
experience fewer disruptions and are more satisfied. We would run a randomized comparison: users
shown our recommendation versus users shown only the airline's on-time percentage. Outcomes: the
disruption rate of booked flights, hours of delay experienced, missed connections, whether warned
travelers acted and whether that saved them time, and satisfaction surveys. At 3/6/9/12 months we
would compare these arms, and re-check the offline metrics on logged predictions to detect drift.

**What changed.** Separated model and system evaluation; prioritized the decision metrics over
Brier/PR-AUC; added a randomized system evaluation on traveler outcomes.

### Q8 · The non-ML version

**Original.** The simplest version is a flight-status and weather checklist. It displays the
airline's published status and official weather alerts for the departure and arrival airports.
Fixed rules highlight flights with an announced disruption or an active severe-weather warning.
This provides a coarse indication of risk. ML adds flight-specific cancellation probabilities and
estimates of delay severity by combining schedules, historical patterns, and weather conditions.

**Revised.** We use a different non-ML baseline for each decision. **At booking**: the flight's
*published on-time percentage*, which travel sites and airlines already show (share of recent
operations that arrived within 15 minutes and were not cancelled). The traveler takes the option
with the best record. We compute it with the same 90-day publication lag our model faces, backing
off to the route and airline when a flight number has little history. We also score the same
record re-targeted to our outcome (*major-disruption frequency*: cancelled or 60+ minutes late),
and the common travel advice to **take the earliest flight**. **On the travel day**: a *weather
checklist* that counts adverse conditions currently observed at the departure and arrival airports
(low ceiling or visibility, strong wind or gusts, thunderstorm, freezing precipitation, snow). The
airline-status half of the original checklist cannot be evaluated: historical status pages and
official alerts are not archived with the flight data. The checklist is therefore a
**weather-only proxy** for current practice. ML adds flight-specific combinations of these signals, for example season ×
time of day × airport, and weather interactions the checklist cannot weigh.

**What changed.** Added the historical on-time-percentage baseline for booking, as the feedback
asked, plus two other simple booking rules; kept the checklist for the travel-day decision only.

### Q9 · A simple ML baseline

**Original.** Our simple ML baseline will be a zero-shot LLM. A fixed prompt will provide the
flight's airline, route, scheduled times, historical summary features, and available weather
information. The LLM will return a structured cancellation probability and three conditional
arrival-delay probabilities. We will evaluate the LLM and gradient-boosted models on the same
flights with the same available input information. Our initial target is at least a 10% relative
reduction in Brier score for each prediction task compared with the LLM baseline. We will also
compare calibration, inference cost, and response time. We may additionally use logistic
regression as a conventional simple ML baseline.

**Revised.** The simplest statistical baseline is the historical frequency itself: the probability
of disruption is the share of this flight's past operations that were disrupted (one feature,
smoothed toward the route/airline rate when history is short). Our simple ML baseline is a
**logistic regression on seven feature families** (historical cancellation, 60+ and 15–59 minute
delay rates, amount of history, departure hour, distance, season/weekend; 10 encoded columns),
plus the weather-checklist indicators on the travel day (28 columns), trained on 2016–2023. The zero-shot LLM stays as a separate
baseline. To be worth deploying, the gradient-boosted model must beat the **best** of these on the
decision metrics by the margins in Part 5, not only on Brier score.

**What changed.** The primary simple baseline is now the one-feature historical frequency the
feedback suggested; logistic regression is the ML baseline; the LLM is kept but no longer the
bar; and the target is set on the decision metrics.

### Q11 · Ethical considerations

**Original.** We will use only public flight and weather data and avoid collecting unnecessary
personal information. We will evaluate whether model performance differs across airports, airlines,
or routes and clearly communicate prediction uncertainty and limitations. The predictions are
intended to support travelers' decisions, not replace their judgment, so probabilities will be
presented as estimates rather than guarantees.

**Revised.** As above, plus: our scope is flights touching 30 large hubs, and smaller airports and
thin routes have far less history. The system will likely serve travelers in large metro areas
better than those in smaller communities, who already have fewer flight options. For the ML model
we will report the decision metrics separately for flights whose other endpoint is a small airport, and for choice
sets with few options, and we will show users when an estimate rests on thin history (route or
airline back-off) instead of presenting it with the same confidence. Recommendations could also
steer demand toward a few "reliable" flights; at course scale this is negligible, but a deployed
system should monitor it.

**What changed.** Added the large-hub versus small-community coverage bias, how we will measure
it, and how uncertainty from thin history is disclosed.

## Part 2 · Evaluation setup

**Split.** Chronological by scheduled flight date: **train 2016–2023, validation 2024, test 2025**
(6.5 M flights), with January–June 2026 held back as a later second test. The model predicts
*future* flights from *past* data, so a random split would leak same-day weather and operational
shocks, such as a storm or an ATC outage, between train and test. Every feature is computed as of
the prediction time. Historical statistics come from a 30-day window ending 90 days before the
query date, an assumed BTS publication lag. Weather is the latest observation at least 15 minutes
old at the cutoff. The booking reference snapshot is 30 days before the flight; the travel-day
cutoff is 2 hours before scheduled departure. Every method is scored on the same rows: test-2025
flights with a valid timestamp and a full history window (6,498,968 flights). Thresholds and
constraints below were fixed before looking at test results; nothing is tuned on 2025.

**Outcome.** *Disrupted* = cancelled, diverted, or arrival delay ≥ 60 minutes (10.0% of 2025 test
flights). Probabilistic methods output the proposal's two quantities, and we rank by P(disrupted) ≈
P(cancel) + (1 − P(cancel)) · P(≥60 min | completed). This omits P(divert) because no method
predicts diversion; diversions are 0.28% of flights. One 2025 flight has an unknown outcome
(completed, no arrival delay recorded). Decisions are made without looking at outcomes, and a pick
or warning that lands on an unknown outcome is left unscored.

**Metrics and constraints.**

| Decision | Metric (lower/higher is better) | Constraint |
|---|---|---|
| **Booking (primary)** | Disruption rate of the recommended flight (lower) | **k = 1 per choice set**: nonstop options with the same origin, destination, local date and departure period (before 12:00 / 12:00–16:59 / 17:00+), ≥ 2 options; each set weighted equally |
| Booking (secondary) | Same | k = 1 per whole-day route-date set (traveler can shift time of day) |
| **Travel day (primary)** | Precision of warnings (higher), with recall | **top ⌈5%⌉ of each travel day's flights** by predicted risk |
| Probability quality (secondary) | Brier score | Cancellation: all evaluated flights. Delay class (3-class, summed): completed non-diverted flights with an observed delay. Disruption: flights with known outcome |

Each booking result also reports two reference points on the same sets: the *uninformed* rate
(the average option, i.e. picking at random; a sanity check, not a baseline) and the *oracle* rate
(the best option in hindsight). The earlier whole-day version of this metric mostly rewarded
moving travelers to morning flights. Fixing the departure period asks the question the model
must answer: which of *comparable* flights is safer.

**Uncertainty.** Disruptions cluster on bad-weather and outage days, so a flight-level standard
error is too optimistic. We resample the 365 test days (2,000 bootstrap draws) and report 95%
intervals for each method and for its **paired difference** against the current-practice baseline
on the same resampled days.

**Ties.** Rankings break ties with a stated key, never the file order. Historical-record methods,
logistic regression and the LLM break ties by earlier departure. The earliest-departure rule
breaks same-minute ties by major-disruption frequency. The weather checklist, an integer count
where most flights score 0, is reported two ways: with ties broken by major-disruption frequency
(the practical version), and with ties broken only by `flight_id` (pure weather). Any remaining tie
is broken by `flight_id`, a hash of the flight identity, which gives a fixed pseudo-random order.
Warnings take exactly ⌈0.05·n⌉ flights per day.

## Part 3 · Baselines

All code is in `src/flight_delay/baselines.py`; nothing is fit on validation or test data.

**A1 · Published on-time percentage (booking; non-ML; current practice).** Travel sites and
airlines show each flight's recent on-time record (arrived < 15 minutes late and not cancelled).
A traveler picks the option with the best record. We rebuild that record from data that would
already have been published: the flight number's outcomes over a 30-day window ending 90 days
earlier. With fewer than 20 past operations we back off to the route, then the airline (≥ 100),
then the global rate, each smoothed toward the global rate (weight 20). This is what users rely on
today, so it is the bar the model must clear.

**A2 · Major-disruption frequency (booking and travel day; non-ML).** The same flight record, but
counting our outcome (cancelled or ≥ 60 minutes late) instead of the < 15-minute on-time
definition. It is the "one reasonable feature, simple calculation" baseline the feedback suggested,
and it supplies probabilities for the Brier score.

**A3 · Earliest departure (booking; non-ML).** Standard travel advice is that early flights are
less exposed to delays that build up during the day. Recommend the earliest option. It produces no
probability, so it has no Brier score.

**A1 · Weather checklist (travel day; non-ML).** Two hours before departure, count adverse
conditions observed at the origin and destination: ceiling < 300 m, visibility < 1.6 km, wind
≥ 12 m/s, gusts ≥ 18 m/s, thunderstorm, freezing precipitation, snow. Warn on the flights with the
most conditions. This is what a traveler does by checking the weather at both ends. Airline-status
announcements are not archived, so this is a weather-only proxy for current practice (see Q8).
**A1b** is the same score with hash-only tie-breaking, which isolates the weather signal.

**B · Zero-shot LLM.** Model `claude-sonnet-5` (Anthropic Claude Sonnet 5, confirmed in every
response's metadata), called on 2026-09-24 through Claude Code CLI 2.1.281 in headless mode:
default sampling settings, **no tools, web access, MCP servers or user settings**, a fixed system
prompt, JSON-schema-constrained output. It receives exactly the model's feature set as JSON
(schedule, airline, airports, the historical statistics, and on the travel day the weather).
It returns P(cancel) and the three conditional delay probabilities per flight, so we get both a
ranking score and a Brier score. The calendar year and exact date are withheld to limit recall
of reported 2025 events. For booking, one prompt holds a whole route-day's options, the way a
traveler pastes their choices. For the travel day, flights are sent in batches of 20 unrelated
flights. Cost limits it to a hashed random subsample: **400 route-days (1,464 flights)** and
**2,000 travel-day flights**. Every other baseline is re-scored on exactly the same subsample. Full
prompt: appendix and `src/flight_delay/llm_baseline.py`.
*Caveats.* (1) The model's training data may include news about 2025 disruptions. Withholding the
date reduces but does not remove this, so any LLM advantage is an upper bound. (2) Probabilities
for different travel-day batches may not share a scale, which can only hurt its pooled ranking.
(3) Out-of-range outputs or delay probabilities not summing to 1 are repaired (clip and
renormalize) and counted; see Part 4.

**C · Logistic regression (simple ML).** Two models, as in the proposal: a binary cancellation
model and a multinomial conditional-delay model. Inputs are seven feature families in 10 columns:
historical frequency (3 rates), log amount of flight history, departure hour (+ square), log
distance, and winter/summer/weekend flags. The travel-day version adds the checklist indicators,
missing-weather flags and precipitation at each end (28 columns). Features are standardized, L2
regularized (C = 1), and fit on a hashed 1 M-flight sample of the 2016–2023 training split with no
tuning.

## Part 4 · First-pass results

All numbers are from `results/baselines/metrics.csv` (one run of `scripts/run_baselines.py`, data
release `data-2026-09-19-v1`). Brackets are 95% day-clustered bootstrap intervals; Δ is the paired
difference against current practice on the same resampled days.

### Booking: recommend 1 flight per choice set (test 2025)

| Method | **Same departure period (primary)** 1,513,114 sets | Δ vs A1 | Whole day (secondary) 1,148,664 sets |
|---|---|---|---|
| *Uninformed pick (sanity check)* | *10.09%* | | *9.76%* |
| A1 Published on-time % (current practice) | 9.34% [8.74, 9.95] | — | 7.76% |
| A2 Major-disruption frequency | 9.39% [8.79, 10.00] | +0.05 pp [+0.03, +0.08] | 7.93% |
| A3 Earliest departure | 9.15% [8.58, 9.73] | −0.19 pp [−0.24, −0.14] | **5.69%** |
| C Logistic regression | **9.14%** [8.57, 9.73] | −0.20 pp [−0.24, −0.15] | 5.72% |
| *Oracle (best option in hindsight)* | *2.46%* | | *0.84%* |

Choice sets have a median of 2 options (mean 3.1) within a departure period, and 4 (mean 5.3) over
the whole day.

**Zero-shot LLM subsample** (400 hashed route-days, 1,464 flights; all methods on the same sets):

| Method | Same departure period (375 sets) | Whole day (400 sets) |
|---|---|---|
| *Uninformed* | *8.38%* | *9.07%* |
| A1 Published on-time % | **7.47%** | 7.50% |
| A2 Major-disruption frequency | 8.53% | 8.00% |
| A3 Earliest departure | 9.07% | 6.25% |
| C Logistic regression | 8.53% | **6.00%** |
| B Zero-shot LLM (claude-sonnet-5) | 8.00% | **6.00%** |

On 375 sets, one disrupted pick moves a rate by 0.27 pp, and every paired interval against A1
includes zero (for example LLM − A1: [−1.1, +2.4] pp). The subsample cannot separate these
methods. It shows only that the LLM is not clearly better than the on-time percentage.

### Travel day: warn on the top 5% of flights per day (test 2025)

Base rate 10.02%; 325,119 warnings over 365 days.

| Method | **Precision (primary)** | Δ vs A1 | Recall |
|---|---|---|---|
| A1 Weather checklist, history tiebreak (current-practice proxy) | 19.7% [18.2, 21.3] | — | 9.9% |
| A1b Weather checklist only (hash ties) | 17.7% [16.3, 19.2] | −2.0 pp [−2.3, −1.7] | 8.9% |
| A1 Published on-time % | 15.1% [14.1, 16.2] | −4.6 pp [−5.8, −3.5] | 7.6% |
| A2 Major-disruption frequency | 15.6% [14.5, 16.7] | −4.1 pp [−5.3, −3.0] | 7.8% |
| C Logistic regression (with weather) | **25.4%** [23.4, 27.4] | +5.6 pp [+4.9, +6.4] | 12.7% |

85.6% of flights have no adverse condition (checklist score 0), 11.4% have one, and 2.9% have
two or more. The history tiebreak therefore decides which flights fill the remainder of the
budget on calm days.

**Zero-shot LLM subsample** (2,000 hashed flights, spread over the year; a per-day 5% budget is
meaningless at about 5 flights per day, so *every* method warns on the top 100 of the pooled
sample): LLM **21%**, checklist 19% (pure weather 20%), on-time % 12%, major-disruption frequency
13%, logistic regression **29%**, base rate 9.6%. With 100 warnings, ±4 pp is roughly one standard
error.

### Probability quality: Brier score (lower is better)

| Method | Booking: cancel / delay / disruption | Travel day: cancel / delay / disruption |
|---|---|---|
| *Constant training-period rates (sanity)* | *0.01495 / 0.3767 / 0.0905* | *0.01495 / 0.3767 / 0.0905* |
| A2 Major-disruption frequency | 0.01505 / 0.3768 / 0.0909 | 0.01514 / 0.3779 / 0.0915 |
| C Logistic regression | **0.01494 / 0.3655 / 0.0886** | **0.01467 / 0.3597 / 0.0861** |
| LLM subsample: LLM vs constant | 0.01486 vs 0.01484 / 0.3346 vs 0.3346 / 0.0803 vs 0.0810 | 0.01164 vs 0.01146 / 0.3828 vs 0.3896 / 0.0872 vs 0.0870 |

The LLM returned valid JSON for all 500 calls. 9 of 3,464 flights (0.3%) needed their delay
probabilities renormalized. It cost $37.75 at list price (median 19 s per booking set and 64 s per
20-flight batch). Every other baseline scores all 6.5 M test flights in minutes on a laptop, at no
per-query cost.

## Part 5 · What this tells you

**The baselines are easy to beat in some places and hard in others.** At booking, the headroom is
large (10.1% uninformed vs 2.5% oracle within a departure period), but every simple rule, current
practice and the LLM included, captures only about 1 pp of it. Time of day is the dominant
signal. Across a whole day, "take the earliest flight" cuts disruption by 42%, and the logistic
regression essentially rediscovers that rule. Within a fixed period, the flight's own history
adds very little, because a 30-day window lagged 90 days is noisy and out of season; the
historical frequency's Brier score is *worse* than a constant. The travel-day decision is where
information pays: current weather doubles precision over the base rate (19.7% vs 10.0%), and a
28-column logistic regression that combines weather with history reaches 25.4%. The zero-shot LLM
is no better than the simple rules on either decision (booking: 8.0% vs 7.5% for the on-time
percentage; travel day: 21% vs 19% for the checklist and 29% for logistic regression, on the same
subsamples). Its Brier scores are within 1% of a constant forecast. An off-the-shelf LLM therefore
does not already solve this problem, and it is not the bar that matters.

**What the ML model must do to be worth deploying.** We set these targets now, before building it,
against the *strongest* baseline on each decision (not the weakest), and require the paired
day-bootstrap interval against that baseline to exclude zero:

- **Booking (same departure period):** a picked-flight disruption rate of **≤ 8.2%**, i.e. at least
  1 pp below the best baseline (9.14%). That is twice the improvement all simple rules achieve over
  a random pick, and it means one fewer disrupted trip per 100 bookings. Smaller gains are within
  the noise of season-to-season variation and would not justify a new product over "check the
  on-time % and prefer early flights."
- **Travel day:** warning precision of **≥ 30%** at the 5% daily budget, 5 pp over logistic
  regression and 10 pp over the weather checklist. Travelers act on warnings only if a meaningful
  share come true: at 30%, roughly one warning in three is followed by a cancellation or a 1-hour+
  delay, three times the base rate.
- **Probabilities shown to users:** a disruption Brier score below logistic regression's (0.0886
  booking, 0.0861 travel day), with calibration checked on 2024 validation data.

If gradient-boosted trees cannot clear the booking target, the honest product at booking is the
simple rule, and ML effort belongs on the travel-day warning.

## Appendix · LLM prompt (verbatim)

System prompt:

```text
You are an airline operations analyst helping travelers judge flight reliability.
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
ref, using the output schema.
```

User message for a booking choice set (the travel-day context line differs, see code), followed
by the options as compact JSON with every booking feature except `year` and `carrier_dot_id`:

```text
A traveler is choosing ONE of these nonstop flights on the same route and day and wants the one
least likely to be cancelled or arrive 60+ minutes late. The prediction is made at booking, 30 days
before the travel date. Estimate probabilities for every option.

Flights (JSON):
[{"ref":"F1","carrier":"DL","flight_number":"372","origin":"BNA","destination":"SEA",
  "scheduled_departure_hhmm":725, ..., "history_flight_n_flights":30, ...}, ...]
```

Output schema: `{"flights": [{"ref", "p_cancelled", "p_delay_lt15", "p_delay_15_59",
"p_delay_ge60"}]}`. All prompts and raw responses are saved in `results/llm/`.
