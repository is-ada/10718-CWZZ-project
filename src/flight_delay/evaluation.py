"""Evaluation setup shared by every baseline and, later, every ML model.

Decision outcome
    A flight is *disrupted* if it is cancelled, diverted, or arrives at least 60
    minutes late. Completed flights with no recorded arrival delay have an unknown
    outcome and are excluded from decision metrics.

Split
    Chronological: train 2016-2023, validation 2024, test 2025 (recent_test
    January-June 2026). Only rows with a valid timestamp and a full history
    window are evaluated, identical for every method.

Metrics (see docs/baselines_report.md for how they follow from the decision)
    Booking: ``choice_top1`` - disruption rate of the single flight recommended
    in each choice set: same origin, destination, local date and departure
    period (primary), or the whole day (secondary); >= 2 options.
    Travel day (revised): ``warnings_at_threshold`` - each flight is warned when its
    risk score reaches a threshold fixed beforehand on a calibration window so that
    5% of non-disrupted flights would be warned; metric = recall, with realized
    false-alarm rate and precision. No daily quota. ``recall_at_fpr`` is the
    threshold-free model metric. (``daily_precision_at``, the baselines' original
    top-5%-per-day metric, is kept for comparison.)
    Probability quality (secondary): Brier score for cancellation and for the
    three conditional delay classes.

Ties are always broken by an explicit, documented secondary key and finally by
``flight_id`` (a hash, so effectively a fixed pseudo-random order).
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .dataset import DEFAULT_DATA, feature_columns

LABEL_COLUMNS = ["is_cancelled", "is_diverted", "delay_class", "delay_label_eligible", "arrival_delay_minutes"]
# Minutes a traveler loses when the flight never arrives as booked (cancelled or diverted): fixed
# before any revised result was computed. Passenger-delay studies put the average loss per disrupted
# passenger at about 7.5 h (Barnhart et al., NEXTOR 2015); L = 180 is reported as a sensitivity.
NO_ARRIVAL_MINUTES = 420
MINUTES_SENSITIVITY = {"": NO_ARRIVAL_MINUTES, "_L180": 180}
DELAY_PROBABILITIES = ["p_delay_lt15", "p_delay_15_59", "p_delay_ge60"]


def load_eval_frame(horizon, split, *, columns=None, data_dir=DEFAULT_DATA, limit=None, seed=718):
    """Features plus labels for one horizon/split under the shared readiness filter."""
    columns = columns or feature_columns(horizon, data_dir)
    suffix = f" ORDER BY hash(f.flight_id, {int(seed)}) LIMIT {int(limit)}" if limit else ""
    query = f"""SELECT f.flight_id, f.flight_date, {','.join('f.' + c for c in columns)},
                {','.join('l.' + c for c in LABEL_COLUMNS)}
                FROM {horizon}_features f JOIN labels l USING(flight_id)
                WHERE f.split = ? AND f.timestamp_valid AND f.history_full_window_available{suffix}"""
    with duckdb.connect(str(Path(data_dir) / "flight_delay.duckdb"), read_only=True) as con:
        df = con.execute(query, [split]).fetchdf()
    return add_outcome(df)


def add_outcome(df):
    df = df.copy()
    cancelled, diverted = df.is_cancelled.astype(bool), df.is_diverted.astype(bool)
    known = cancelled | diverted | df.delay_class.notna()
    disrupted = cancelled | diverted | df.delay_class.eq(2).fillna(False).astype(bool)
    df["disrupted"] = disrupted.where(known).astype("float")
    if "arrival_delay_minutes" in df:  # minutes late at arrival (early = 0); NaN when it never arrived
        df["no_arrival"] = (cancelled | diverted).astype(float).where(known)
        df["lateness"] = pd.to_numeric(df.arrival_delay_minutes, errors="coerce").clip(lower=0).where(~(cancelled | diverted))
    return df


def effective_minutes(df, no_arrival_minutes=NO_ARRIVAL_MINUTES):
    """Traveler-time cost of a flight: minutes late at arrival (early counts as 0), capped at
    ``no_arrival_minutes`` (a delay cannot cost more than not arriving); a cancellation or diversion
    costs ``no_arrival_minutes``. NaN when the outcome is unknown."""
    late = df.lateness.clip(upper=float(no_arrival_minutes))
    return late.where(df.no_arrival.ne(1), float(no_arrival_minutes)).where(df.disrupted.notna())


def disruption_probability(probabilities):
    """P(cancelled) + P(not cancelled) * P(arrival delay >= 60 | completed)."""
    p_cancel = probabilities["p_cancelled"]
    return p_cancel + (1 - p_cancel) * probabilities["p_delay_ge60"]


def _ordered(df, score, tiebreak=None, ascending=True):
    """Sort by score, then optional tiebreak columns, then flight_id."""
    frame = pd.DataFrame({"flight_id": df.flight_id.values, "_score": np.asarray(score, dtype=float)}, index=df.index)
    keys, orders = ["_score"], [ascending]
    for i, (values, asc) in enumerate(tiebreak or []):
        frame[f"_tb{i}"] = np.asarray(values, dtype=float)
        keys.append(f"_tb{i}")
        orders.append(asc)
    keys.append("flight_id")
    orders.append(True)
    return frame.sort_values(keys, ascending=orders, kind="mergesort", na_position="last")


def choice_sets(df, min_options=2, by_period=False):
    """Route-day choice sets: same origin, destination and local flight date.

    With ``by_period`` a set is further limited to one departure period (before
    12:00, 12:00-16:59, 17:00 and later), i.e. a traveler whose time of day is fixed.
    """
    df = df.copy()
    keys = ["origin", "destination", "flight_date"]
    if by_period:
        df["departure_period"] = pd.cut(df.departure_hour.astype(float), [-1, 11, 16, 24], labels=False)
        keys.append("departure_period")
    size = df.groupby(keys, observed=True).flight_id.transform("size")
    return df[size.ge(min_options)].assign(choice_set=lambda d: d.groupby(keys, observed=True).ngroup())


def choice_top1(df, risk, tiebreak=None, minutes=True):
    """Book the lowest-risk flight in each choice set (k = 1 per set).

    The pick is made without looking at outcomes; a pick whose outcome is
    unknown is then left unscored. The uninformed (average option) and oracle
    (best option in hindsight) references use each set's known outcomes.
    Regret compares the pick with the best option of its set in hindsight:
    ``binary_regret`` = disrupted(pick) - min disrupted (its mean is picked minus oracle rate), and,
    when ``df`` carries arrival minutes, ``minutes_regret`` = effective minutes of the pick minus the
    set's minimum (cancellation/diversion = NO_ARRIVAL_MINUTES; one column per MINUTES_SENSITIVITY).
    Returns (summary, picks) where picks has one row per scored choice set.
    """
    risk = pd.Series(np.asarray(risk, dtype=float), index=df.index)
    tiebreak = [(pd.Series(np.asarray(v, dtype=float), index=df.index), asc) for v, asc in (tiebreak or [])]
    order = _ordered(df, risk, tiebreak, ascending=True)
    order["choice_set"] = df.loc[order.index, "choice_set"].values
    picks = df.loc[order.drop_duplicates("choice_set").index, ["choice_set", "flight_date", "flight_id", "disrupted"]]
    by_set = df.groupby("choice_set").disrupted
    picks = picks.assign(set_average=picks.choice_set.map(by_set.mean()), set_best=picks.choice_set.map(by_set.min()))
    picks["binary_regret"] = picks.disrupted - picks.set_best
    with_minutes = minutes and "lateness" in df
    if with_minutes:
        for tag, L in MINUTES_SENSITIVITY.items():
            m = effective_minutes(df, L)
            by_set_m = m.groupby(df.choice_set)
            best = picks.choice_set.map(by_set_m.min())
            picks[f"minutes{tag}"] = m.loc[picks.index].to_numpy()
            picks[f"minutes_regret{tag}"] = picks[f"minutes{tag}"] - best
            picks[f"minutes_random_regret{tag}"] = picks.choice_set.map(by_set_m.mean()) - best
    scored = picks[picks.disrupted.notna()]
    summary = {
        "choice_sets": int(len(scored)),
        "flights": int(df.choice_set.isin(scored.choice_set).sum()),
        "picked_disruption_rate": float(scored.disrupted.mean()),
        "uninformed_pick_rate": float(scored.set_average.mean()),
        "oracle_pick_rate": float(scored.set_best.mean()),
        "relative_reduction_vs_uninformed": float(1 - scored.disrupted.mean() / scored.set_average.mean()),
        "picks_unscored_unknown_outcome": int(len(picks) - len(scored)),
        "binary_regret": float(scored.binary_regret.mean()),
    }
    if with_minutes:
        for tag in MINUTES_SENSITIVITY:
            summary[f"picked_minutes{tag}"] = float(scored[f"minutes{tag}"].mean())
            summary[f"minutes_regret{tag}"] = float(scored[f"minutes_regret{tag}"].mean())
            summary[f"uninformed_minutes_regret{tag}"] = float(scored[f"minutes_random_regret{tag}"].mean())
    return summary, scored


def daily_precision_at(df, risk, fraction=0.05, tiebreak=None, group="flight_date"):
    """Flag the ceil(fraction * n) highest-risk flights of each day; precision/recall.

    n counts every scheduled flight of the day (outcomes are not consulted);
    flagged flights with unknown outcome are left unscored.
    Returns (summary, flagged) with one row per scored warning.
    """
    risk = pd.Series(np.asarray(risk, dtype=float), index=df.index)
    tiebreak = [(pd.Series(np.asarray(v, dtype=float), index=df.index), asc) for v, asc in (tiebreak or [])]
    order = _ordered(df, risk, tiebreak, ascending=False)
    order[group] = df.loc[order.index, group].values
    rank = order.groupby(group).cumcount()
    k = np.ceil(fraction * order.groupby(group)[group].transform("size"))
    flagged = df.loc[order.index[rank.values < k.values], [group, "flight_id", "disrupted"]]
    flagged = flagged[flagged.disrupted.notna()]
    known = df.disrupted.notna()
    summary = {
        "fraction_flagged": fraction,
        "days": int(df[group].nunique()),
        "flights": int(len(df)),
        "flagged": int(len(flagged)),
        "precision": float(flagged.disrupted.mean()),
        "recall": float(flagged.disrupted.sum() / df.loc[known, "disrupted"].sum()),
        "base_rate": float(df.loc[known, "disrupted"].mean()),
    }
    return summary, flagged


def threshold_for_fpr(df, score, fpr=0.05):
    """Score threshold at which a fraction ``fpr`` of known non-disrupted flights is warned.

    Used on a calibration window *before* the evaluated period, so the threshold is
    fixed in advance. Warnings fire when score >= threshold.
    """
    score = np.asarray(score, dtype=float)
    negatives = score[(df.disrupted == 0).to_numpy()]
    return float(np.quantile(negatives, 1 - fpr, method="higher"))


def warnings_at_threshold(df, score, threshold):
    """Per-flight warnings (score >= threshold), with no daily quota.

    Returns (summary, positives): positives has one row per disrupted flight with
    ``warned``, for day-clustered bootstrap of recall.
    """
    score = pd.Series(np.asarray(score, dtype=float), index=df.index)
    warned = score.ge(threshold)
    known = df.disrupted.notna()
    pos, neg = known & df.disrupted.eq(1), known & df.disrupted.eq(0)
    per_day = warned.groupby(df.flight_date).mean()
    summary = {
        "flights": int(len(df)), "threshold": float(threshold),
        "recall": float(warned[pos].mean()), "false_alarm_rate": float(warned[neg].mean()),
        "precision": float(df.loc[warned & known, "disrupted"].mean()) if (warned & known).any() else float("nan"),
        "warning_rate": float(warned.mean()), "base_rate": float(df.loc[known, "disrupted"].mean()),
        "max_daily_warning_share": float(per_day.max()), "days_with_over_20pct_warned": int(per_day.gt(0.2).sum()),
    }
    positives = df.loc[pos, ["flight_date", "flight_id"]].assign(warned=warned[pos].astype(float).values)
    return summary, positives


def recall_at_fpr(df, score, fpr=0.05):
    """Model metric: recall when the threshold is set *within* the period so that the
    false-alarm rate equals ``fpr`` (a point on the ROC curve, pooled over all flights)."""
    return warnings_at_threshold(df, score, threshold_for_fpr(df, score, fpr))


def day_bootstrap(units, reference=None, group="flight_date", n=2000, seed=718, column="disrupted"):
    """95% intervals for each method's hit rate, resampling whole days.

    ``units`` maps method -> DataFrame with ``group`` and ``disrupted`` (one row per
    pick or warning). With ``reference``, also the paired difference
    (method - reference) on the same resampled days. Days are the cluster
    because storms and outages hit many flights at once.
    """
    days = pd.Index(sorted(set().union(*[set(u[group]) for u in units.values()])))
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=n)
    rates = {}
    for name, u in units.items():
        g = u.groupby(group)[column].agg(["sum", "count"]).reindex(days, fill_value=0)
        rates[name] = (weights @ g["sum"].to_numpy()) / (weights @ g["count"].to_numpy())
    out = {}
    for name, r in rates.items():
        out[name] = {"ci_low": float(np.quantile(r, .025)), "ci_high": float(np.quantile(r, .975))}
        if reference is not None and name != reference:
            d = r - rates[reference]
            out[name].update(diff_vs_reference=reference, diff_ci_low=float(np.quantile(d, .025)),
                             diff_ci_high=float(np.quantile(d, .975)))
    return out


def brier_scores(df, probabilities):
    """Cancellation Brier (all evaluated flights), 3-class delay Brier (completed,
    non-diverted flights with an observed delay; summed over classes), and the
    Brier score of P(disrupted) on flights with a known disruption outcome."""
    out = {"cancel_brier": float(np.mean((probabilities["p_cancelled"] - df.is_cancelled) ** 2)),
           "cancel_rows": int(len(df))}
    if "p_disrupted" in probabilities:
        known = df.disrupted.notna()
        out["disruption_brier"] = float(np.mean((probabilities.loc[known, "p_disrupted"] - df.loc[known, "disrupted"]) ** 2))
    eligible = df.delay_label_eligible.astype(bool) & df.delay_class.notna()
    if eligible.any() and all(c in probabilities for c in DELAY_PROBABILITIES):
        y = np.eye(3)[df.loc[eligible, "delay_class"].astype(int)]
        p = probabilities.loc[eligible, DELAY_PROBABILITIES].to_numpy()
        out.update(delay_brier=float(np.mean(np.sum((p - y) ** 2, axis=1))), delay_rows=int(eligible.sum()))
    return out
