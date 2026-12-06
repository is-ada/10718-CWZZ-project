"""Per-choice-set inputs for the Part 2 power calculation (booking, one quarter).

    python scripts/field_power_sets.py 2025Q1 results/ml_v2/field_power   # then 2025Q2..Q4
Refits the selected booking model (lightgbm trial 08) deployment-style and the baselines for the
quarter, then writes one row per choice set: size k, flight date, effective minutes of the ML pick,
the on-time % pick (A1), the set mean and min (L = 420)."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("run_ml", ROOT / "scripts/run_ml.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
from flight_delay import rolling
from flight_delay.evaluation import choice_sets, effective_minutes

q = sys.argv[1]
out = Path(sys.argv[2])
cand = json.loads((ROOT / "results/ml_v2/candidates_booking.json").read_text())["candidates"]
specs = {"lightgbm trial 08": cand["lightgbm trial 08"]}
fold = rolling.Fold(q, "booking", train_years=specs["lightgbm trial 08"].get("train_years", 3.0), floor=True)
test, cal, methods, _ = R.methods_for_fold(fold, specs, with_baselines=True)
dep = R.departure_minutes(test).to_numpy()
sets = choice_sets(test, by_period=True)
m = effective_minutes(sets)
pos = test.index.get_indexer(sets.index)
frame = pd.DataFrame({"choice_set": sets.choice_set.values, "flight_date": sets.flight_date.values,
                      "carrier": sets.carrier.values, "minutes": m.values, "dep": dep[pos]}, index=sets.index)
for name, col in [("lightgbm trial 08", "ml"), ("A1 published on-time %", "a1"), ("C logistic regression (baseline)", "lr")]:
    s = np.asarray(methods[name][0], dtype=float)[pos]
    frame[col] = s
g = frame.groupby("choice_set")
known = g.minutes.transform(lambda x: x.notna().all())
frame = frame[known]
g = frame.groupby("choice_set")
def pick(col):
    idx = frame.sort_values([col, "dep"]).drop_duplicates("choice_set").set_index("choice_set").minutes
    return idx
res = pd.DataFrame({"k": g.size(), "flight_date": g.flight_date.first(), "mean": g.minutes.mean(),
                    "min": g.minutes.min(), "var": g.minutes.var(ddof=0),
                    "carriers": g.carrier.nunique()})
for col in ["ml", "a1", "lr"]:
    res["r_" + col] = pick(col).reindex(res.index) - res["min"]
res["r_random"] = res["mean"] - res["min"]
res["quarter"] = q
res.to_parquet(out / f"sets_{q}.parquet")
print(q, len(res), res[["r_ml", "r_a1", "r_lr", "r_random"]].mean().round(3).to_dict())
