"""Power for the Part 2 choice experiment, from 2025 booking choice sets.

    python scripts/field_power.py results/ml_v2/field_power


Control choices ignore disruption risk (uniform over a set's options); in the ML arm a share c of
choices follow the label (the ML pick), the rest as in control. Per-set effect tau_s = c*g_s,
g_s = r_rand_s - r_ml_s. Both arms answer the same sets. Sets are sampled as D departure dates
(7 per week) x n sets per date. Var(tau_hat) = c^2 [Var_t(mu_t)/D + E_t(s2_t)/(D n)]
+ E_s(v_T + v_C) / (m S), with m choices per set per arm and S = D n.
"""
import glob, sys
import numpy as np, pandas as pd
from scipy.stats import norm
S_DIR = sys.argv[1]
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{S_DIR}/sets_*.parquet"))]).rename(columns={"r_random": "r_rand"})
d = d.dropna(subset=["r_ml", "r_rand"])
d["g"] = d.r_rand - d.r_ml
Z = norm.ppf(0.975) + norm.ppf(0.8)
print(f"sets {len(d):,}; dates {d.flight_date.nunique()}; mean k {d.k.mean():.2f}; k=2 share {(d.k==2).mean():.2f}")
print("regret per choice: random %.2f, on-time%% %.2f, logistic %.2f, ML %.2f" % tuple(d[c].mean() for c in ["r_rand", "r_a1", "r_lr", "r_ml"]))
G = d.g.mean()
print(f"G={G:.2f}, sd(g_s)={d.g.std():.1f}, share g_s!=0 {(d.g.abs()>1e-9).mean():.2f}; within-set sd {np.sqrt(d['var'].mean()):.1f}")
print(f"ML pick differs from on-time pick (regret differs) {(d.r_ml != d.r_a1).mean():.2f}")
t = d.groupby("flight_date").g.agg(["mean", "var", "size"])
VB, VW = t["mean"].var(), t["var"].mean()
Gd = t["mean"].mean()
print(f"date-level: G (date-weighted) {Gd:.2f}; var of date means {VB:.2f}; mean within-date var {VW:.1f}")
R0 = d.r_rand.mean()

def noise(c):
    vC = d["var"]
    ET2 = c * d.r_ml ** 2 + (1 - c) * (d["var"] + d.r_rand ** 2)
    vT = ET2 - (c * d.r_ml + (1 - c) * d.r_rand) ** 2
    return (vT + vC).mean()

def sd(c, D, n_per_date, N, K):
    S = D * n_per_date
    m = N * K / S
    return np.sqrt(c ** 2 * (VB / D + VW / (D * n_per_date)) + noise(c) / (m * S))

def power(c, D, npd, N, K):
    return norm.cdf(c * Gd / sd(c, D, npd, N, K) - norm.ppf(0.975))

K = 12
print(f"\n# realistic: 40 hand-priced sets/week (7 dates x ~6), 20 participants/arm/week, K={K}")
for weeks in [2, 4, 8]:
    D, npd, N = 7 * weeks, 6, 20 * weeks
    cs = np.linspace(0.01, 1, 1000)
    ok = [c for c in cs if power(c, D, npd, N, K) >= 0.8]
    mde = ok[0] if ok else None
    print(f"weeks {weeks}: S={D*npd}, N/arm={N}: MDE c={mde}, " + (f"{mde*Gd:.2f} min ({mde*Gd/R0*100:.0f}%)" if mde else f"not reachable even at c=1 (power {power(1, D, npd, N, K):.2f})"))
print(f"\n# full design: 100 sets/week (7 dates x ~14), 250 participants/arm/week, K={K}")
for c in [0.15, 0.25, 0.35]:
    for weeks in range(1, 200):
        D, npd, N = 7 * weeks, 14, 250 * weeks
        if power(c, D, npd, N, K) >= 0.8:
            S = D * npd
            print(f"c={c}: effect {c*Gd:.2f} min ({c*Gd/R0*100:.1f}%), {weeks} weeks, S={S}, N/arm={N}, m/set/arm={N*K/S:.0f}")
            break
# what dominates at the full design, c=0.25, 12 weeks
c, w = 0.25, 12
D, npd, N = 7 * w, 14, 250 * w
S = D * npd; m = N * K / S
print(f"c=0.25, 12 wk: var parts days {c**2*VB/D:.4f}, sets {c**2*VW/(D*npd):.4f}, choices {noise(c)/(m*S):.4f}")
# label uptake
p0 = (1 / d.k).mean()
for c, icc in [(0.25, 0.2), (0.15, 0.2)]:
    p1 = p0 + c * (1 - p0)
    deff = 1 + (K - 1) * icc
    n = Z ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / (p1 - p0) ** 2 * deff / K
    print(f"uptake c={c}: label share {p0:.2f}->{p1:.2f}; participants/arm {int(np.ceil(n))} (ICC {icc})")
# pilot: 2 per arm x 12 sets: MDE for uptake
for N in [2, 20]:
    for c in np.linspace(0.01, 1, 100):
        p1 = p0 + c * (1 - p0)
        se = np.sqrt((p0*(1-p0) + p1*(1-p1)) * (1 + (K-1)*0.2) / (N*K))
        if (p1 - p0) / se >= Z:
            print(f"uptake MDE with {N}/arm: c={c:.2f} ({p0:.2f}->{p1:.2f})"); break

print("\n# design variants for c=0.25")
for K, spw, ppw in [(12, 100, 250), (20, 100, 250), (20, 200, 300), (20, 300, 500)]:
    npd = spw // 7
    for weeks in range(1, 200):
        D, N = 7 * weeks, ppw * weeks
        if power(0.25, D, npd, N, K) >= 0.8:
            print(f"K={K}, {spw} sets/wk, {ppw}/arm/wk: {weeks} weeks, S={D*npd}, N/arm={N}"); break
print("\n# realistic MDE in minutes (c=1 noise), K=12, 40 sets/wk, 20/arm/wk")
for weeks in [1, 4, 8]:
    D, npd, N = 7 * weeks, 6, 20 * weeks
    print(f"weeks {weeks}: N/arm={N}, S={D*npd}: MDE {Z*sd(1.0, D, npd, N, K):.1f} min vs full-compliance gain {Gd:.2f}")
print(f"pilot (2/arm, 6 sets on 6 dates, 6 choices each): MDE {Z*sd(1.0, 6, 1, 2, 6):.0f} min")

print("\n# final numbers, K=20")
K = 20
for weeks in [4]:
    D, npd, N = 7 * weeks, 6, 20 * weeks
    print(f"realistic {weeks} wk: N/arm={N}, S={D*npd}: regret MDE {Z*sd(1.0, D, npd, N, K):.1f} min; power at c=1 {power(1.0, D, npd, N, K):.2f}")
    for c in np.linspace(0.01, 1, 100):
        p1 = p0 + c * (1 - p0)
        se = np.sqrt((p0*(1-p0) + p1*(1-p1)) * (1 + (K-1)*0.2) / (N*K))
        if (p1 - p0) / se >= Z:
            print(f"  uptake MDE c={c:.2f} ({p0:.2f}->{p1:.2f})"); break
for c in [0.25]:
    p1 = p0 + c * (1 - p0)
    n = Z ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / (p1 - p0) ** 2 * (1 + (K-1)*0.2) / K
    print(f"uptake c=0.25 needs {int(np.ceil(n))}/arm")
D, npd, N = 7*21, 200//7, 300*21
print(f"full: 21 wk S={D*npd} N={N} power {power(0.25, D, npd, N, K):.3f}; 20 wk power {power(0.25, 140, 28, 6000, K):.3f}")

for c in np.linspace(0.01, 1, 100):
    p1 = p0 + c * (1 - p0)
    se = np.sqrt((p0*(1-p0) + p1*(1-p1)) * (1 + 5*0.2) / (2*6))
    if (p1 - p0) / se >= Z:
        print(f"pilot uptake MDE (2/arm, 6 choices): c={c:.2f} ({p0:.2f}->{p1:.2f})"); break
else:
    print("pilot uptake: not detectable even at c=1")
