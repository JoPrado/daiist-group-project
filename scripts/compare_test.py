"""
One-off check: the previous forecaster recipe (Nov 2025+ data, min_samples_leaf=10) against the new one
(Jan 2024+ data, leaf 10 and 20) on the Oct-Nov 2026 test, all trained up to 2026-09-30, 5 seeds each,
plus the naive baselines. `uv run python scripts/compare_test.py`
"""
import sys, warnings; from pathlib import Path; warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score, accuracy_score
from scripts import experiments as X
from components import features as F

prices, stale, market, product, extra, comps, groups = X.load()
t = X.build_table(prices, stale, market, product, extra, comps, groups)
t = t[t["product"]]
train_all = t[t.date < "2026-10-01"]
test = t[(t.date >= "2026-10-01") & (t.date <= "2026-11-28")]
print("test rows:", len(test), test.target.value_counts().to_dict())

def score(y, p):
    return {"F1": f1_score(y, p, average="macro", zero_division=0), "acc": accuracy_score(y, p),
            "down_rec": recall_score(y, p, labels=["down"], average="macro", zero_division=0),
            "up_rec": recall_score(y, p, labels=["up"], average="macro", zero_division=0)}

m = test.comp_chg_1d
rep = np.select([m > F.THRESHOLD_EUR, m < -F.THRESHOLD_EUR], ["up", "down"], "flat")
rows = [{"setup": "baseline: repeat today's move", "part": "Oct+Nov", **score(test.target, rep)},
        {"setup": "baseline: always flat", "part": "Oct+Nov", **score(test.target, np.full(len(test), "flat"))}]
nov = test.date >= "2026-11-01"
setups = {"current (Nov 2025+, leaf 10)": ("2025-11-01", 10), "2024+ leaf 10": (None, 10), "2024+ leaf 20": (None, 20)}
keep = {}
for name, (since, leaf) in setups.items():
    tr = train_all if since is None else train_all[train_all.date >= since]
    for seed in (42, 1, 2, 3, 4):
        X.SEED = seed
        model = X.rf(leaf).fit(tr[F.FEATURES], tr.target)
        proba = model.predict_proba(test[F.FEATURES]); pred = model.classes_[proba.argmax(1)]
        for part, mask in [("Oct+Nov", np.ones(len(test), bool)), ("Oct", ~nov.to_numpy()), ("Nov", nov.to_numpy())]:
            rows.append({"setup": name, "part": part, "seed": seed, **score(test.target[mask], pred[mask])})
        if seed == 42:
            keep[name] = (pred, proba.max(1))
r = pd.DataFrame(rows)
print(r.groupby(["setup", "part"], sort=False)[["F1", "acc", "down_rec", "up_rec"]].agg(["mean"]).round(3).to_string())
print(r[r.part == "Oct+Nov"].groupby("setup", sort=False).F1.agg(["min", "max"]).round(3).to_string())
for name, (pred, conf) in keep.items():
    print(f"\n{name} (seed 42) confusion, rows true down/flat/up, cols pred:")
    print(confusion_matrix(test.target, pred, labels=F.CLASSES))
    bands = pd.cut(conf, [0, .4, .5, .6, .7, .8, 1])
    print(pd.DataFrame({"b": bands.astype(str), "ok": pred == test.target.to_numpy()}).groupby("b", observed=True).ok.agg(["mean", "count"]).round(2).T.to_string())
