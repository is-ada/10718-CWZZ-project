"""Power for the ideal field trial: the booking label live on a booking site (final report, Appendix).

    python scripts/field_power_ideal.py results/ml_v2/field_power   # uses the 2025 sets of field_power_sets.py

Design: travelers are randomized (by account) to a control arm, where the label marks the flight with the best
published on-time rate (A1), or a treatment arm, where it marks our model's pick (binary LightGBM trial 08).
Each booking is one choice set; the outcome is the regret (minutes) of the booked flight.
Planning model, as in the evaluation assignment: in both arms a share c of bookings follow the label and the rest
choose as if there were no label (uniformly over the set's options). Then the effect per booking is
c * mean_s(r_a1 - r_ml). Arms book different trips, so between-set variation is noise:
Var(Y | arm) = E_s[c r_s^2 + (1-c)(v_s + r_rand_s^2)] - (E_s[c r_s + (1-c) r_rand_s])^2, with v_s the variance of
the options' minutes. Shared departure dates add c^2 Var_t(g_t) / D for D days of flights.
N per arm = z^2 (Var_T + Var_C) / effect^2 after the date term is subtracted from the allowed variance.
"""
import glob
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{sys.argv[1]}/sets_2025Q*.parquet"))])
d = d.dropna(subset=["r_ml", "r_a1", "r_random"])
d["g"] = d.r_a1 - d.r_ml
Z = norm.ppf(0.975) + norm.ppf(0.8)
G = d.g.mean()
VB = d.groupby("flight_date").g.mean().var()
print(f"2025 sets {len(d):,}; regret per booking if the label is always followed: on-time {d.r_a1.mean():.2f}, "
      f"ours {d.r_ml.mean():.2f}, random {d.r_random.mean():.2f}; gain G = {G:.2f} min; "
      f"sets where the two labels' regret differs {(d.g != 0).mean():.1%}; var of daily mean gain {VB:.2f}")


MEAN = {k: float(v.mean()) for k, v in {"ml": d.r_ml, "a1": d.r_a1, "rand": d.r_random, "ml2": d.r_ml ** 2,
                                          "a12": d.r_a1 ** 2, "rand2": d["var"] + d.r_random ** 2}.items()}


def arm_var(c, arm):
    """Variance of one booking's regret in an arm whose label marks ``arm``'s pick ("ml" or "a1")."""
    m1 = c * MEAN[arm] + (1 - c) * MEAN["rand"]
    m2 = c * MEAN[arm + "2"] + (1 - c) * MEAN["rand2"]
    return m2 - m1 ** 2


def n_per_arm(c, days):
    effect = c * G
    allowed = (effect / Z) ** 2 - c ** 2 * VB / days  # variance left for the bookings after the date term
    return int(np.ceil((arm_var(c, "ml") + arm_var(c, "a1")) / allowed)) if allowed > 0 else None


def mde(n, days, c_grid=np.linspace(0.001, 1, 2000)):
    for c in c_grid:
        se = np.sqrt((arm_var(c, "ml") + arm_var(c, "a1")) / n + c ** 2 * VB / days)
        if c * G / se >= Z:
            return c
    return None


for c in [0.15, 0.25, 0.5]:
    sd = np.sqrt((arm_var(c, "ml") + arm_var(c, "a1")) / 2)
    print(f"c={c}: effect {c * G:.2f} min/booking ({c * G / d.r_a1.mean():.1%} of control's planning regret "
          f"{c * d.r_a1.mean() + (1 - c) * d.r_random.mean():.1f}); sd per booking {sd:.1f}")
    for weekly in [25_000, 50_000, 100_000]:  # eligible bookings per arm per week (assumed partner traffic)
        for weeks in range(1, 105):
            n = n_per_arm(c, 7 * weeks)
            if n is not None and n <= weekly * weeks:
                print(f"    {weekly:,}/arm/week: N/arm {n:,} -> {weeks} weeks")
                break
        else:
            print(f"    {weekly:,}/arm/week: more than two years")
for weekly in [25_000, 50_000]:
    n, days = 4 * weekly, 28
    c = mde(n, days)
    print(f"MDE, 4 weeks at {weekly:,}/arm/week (N/arm {n:,}): c = {c:.3f}, {c * G:.2f} min per booking")
