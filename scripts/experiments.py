"""
Phase 1 experiments for component A (the competitor-move forecaster). `uv run python scripts/experiments.py`

Nothing here touches the app's model or data: it reads data/raw/*, data/stations.csv and writes only
eval/experiments.csv and eval/experiments.json.

Split (by date, never at random):
    model choice  rolling origin over Jun, Jul, Aug, Sep 2026: train on everything before the month,
                  validate on it, average macro F1
    test          2026-10-01 .. 2026-11-28: NOT used here (phase 2 scores it once)
Scores are always on the product's 20 stations, even when training uses more.

Experiments, added one at a time:
    E0  as today: data from Nov 2025, 20 stations, current features, random forest, argmax
    E1  + history since Jan 2024
    E2  + the 18 other stations inside the M-30 as extra training rows
    E3  + delayed Brent features
    E4  random-forest settings search
    E5  + decision cut-offs for "down"/"up" (tuned leave-one-month-out on the validation months)
    E6  + probability calibration (sigmoid on the last 60 days before each validation month)
"""

import io
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from components import economics  # noqa: E402
from components import features as F  # noqa: E402
from scripts.build_dataset import N_COMPETITORS, brand_group, build_market, inside, km  # noqa: E402

VAL_MONTHS = ["2026-06", "2026-07", "2026-08", "2026-09"]
TEST_START = "2026-10-01"
SEED = 42
MAX_STALE_DAYS = 3          # drop rows where a price involved was carried forward longer than this
DELAYED_BRENT = ["brent_chg_7to14", "brent_chg_14to21", "brent_since_comp_change"]
OUT = ROOT / "eval"


# --- Data ---------------------------------------------------------------------------------

def load():
    raw = pd.read_csv(ROOT / "data/raw/madrid_g95_daily.csv.gz", dtype={"station_id": str})
    raw["date"] = pd.to_datetime(raw["date"])
    product = pd.read_csv(ROOT / "data/stations.csv", dtype={"station_id": str}).set_index("station_id")

    # The 18 extra stations: inside the M-30 with a near-complete history over the ORIGINAL period
    # (Nov 2025 - Nov 2026), the same rule build_dataset.py used to pick the 20.
    info = raw.groupby("station_id").agg(lat=("lat", "median"), lon=("lon", "median"), brand=("brand", "last"))
    recent = raw[raw.date >= "2025-11-01"]
    n_days = recent.date.nunique()
    complete = recent.groupby("station_id").date.nunique() >= n_days - 5
    m30 = [s for s, r in info.iterrows() if inside(r.lat, r.lon) and complete.get(s, False)]
    extra = [s for s in m30 if s not in product.index]

    observed = (raw[raw.station_id.isin(m30)]
                .pivot_table(index="date", columns="station_id", values="price", aggfunc="last").asfreq("D"))
    prices = observed.ffill()
    # Days since each station's price was last actually observed (0 = observed today).
    seen = observed.notna()
    stale = seen.apply(lambda c: c.groupby(c.cumsum()).cumcount())
    market = build_market(prices.index)

    # Competitors: the product's 20 keep theirs (5 nearest among the 20); each extra station gets its
    # 5 nearest among all 38 inside-M-30 stations.
    comps = {s: product.loc[s, "competitors"].split() for s in product.index}
    for s in extra:
        d = pd.Series(np.asarray(km(info.loc[m30, "lat"].to_numpy(), info.loc[m30, "lon"].to_numpy(),
                                    info.loc[s, "lat"], info.loc[s, "lon"])), index=m30)
        comps[s] = [t for t in d.sort_values().index if t != s][:N_COMPETITORS]
    groups = {s: brand_group(info.loc[s, "brand"]) for s in m30}
    return prices, stale, market, list(product.index), extra, comps, groups


def station_table(prices, stale, market, sid, comps, groups, area_cols) -> pd.DataFrame:
    """Same features as components/features.station_features, for any station, plus delayed Brent."""
    competitors = comps[sid]
    own, comp = prices[sid], prices[competitors].mean(axis=1)
    cheapest = prices[competitors].min(axis=1)
    area_prices = prices[area_cols]             # "area" = the product's 20 stations, as in the app
    area = area_prices.mean(axis=1)
    brent = market["brent_eur_l"].shift(1).reindex(prices.index)
    tomorrow = market.reindex(prices.index + pd.Timedelta(days=1))
    f = pd.DataFrame(index=prices.index)
    f["price"] = own
    for k in (1, 3, 7):
        f[f"own_chg_{k}d"] = own.diff(k)
        f[f"comp_chg_{k}d"] = comp.diff(k)
    f["gap_comp_mean"] = own - comp
    f["gap_cheapest"] = own - cheapest
    f["gap_area_avg"] = own - area
    f["area_chg_1d"] = area.diff(1)
    for k in (1, 3, 7, 14):
        f[f"brent_chg_{k}d"] = brent.pct_change(k, fill_method=None)
    f["comp_chg_14d"] = comp.diff(14)
    spread = comp / (1 + economics.VAT) - economics.FUEL_TAX_EUR_L - brent
    f["spread_over_brent"] = spread
    f["spread_dev_28d"] = spread - spread.rolling(28, min_periods=7).mean()
    comp_diff, area_diff = prices[competitors].diff(), area_prices.diff()
    f["n_comp_up_1d"] = (comp_diff > 1e-4).sum(axis=1)
    f["n_comp_down_1d"] = (comp_diff < -1e-4).sum(axis=1)
    f["n_area_up_1d"] = (area_diff > 1e-4).sum(axis=1)
    f["n_area_down_1d"] = (area_diff < -1e-4).sum(axis=1)
    changed = own.diff().abs() > 1e-4
    f["days_since_own_change"] = changed.groupby(changed.cumsum()).cumcount()
    f["dow"] = prices.index.dayofweek
    f["holiday_tomorrow"] = tomorrow["holiday"].to_numpy()
    f["weekend_tomorrow"] = ((prices.index.dayofweek + 1) % 7 >= 5).astype(int)
    for b in F.BRANDS:
        f[f"brand_{b}"] = int(groups[sid] == b)
    # Delayed Brent: what oil did 1-3 weeks ago (pumps pass it on with a lag), and how much Brent has
    # moved since the competitors' mean price last changed (not yet passed on).
    f["brent_chg_7to14"] = brent.shift(7) / brent.shift(14) - 1
    f["brent_chg_14to21"] = brent.shift(14) / brent.shift(21) - 1
    comp_moved = comp.diff().abs() > F.THRESHOLD_EUR
    f["brent_since_comp_change"] = brent / brent.where(comp_moved).ffill() - 1

    move = comp.shift(-1) - comp
    f["target"] = np.where(move.isna(), None,
                           np.select([move > F.THRESHOLD_EUR, move < -F.THRESHOLD_EUR], ["up", "down"], "flat"))
    involved = stale[[sid] + competitors]
    f["max_stale"] = np.maximum(involved.max(axis=1), involved.shift(-1).max(axis=1))
    f["station_id"] = sid
    return f


def build_table(prices, stale, market, product, extra, comps, groups) -> pd.DataFrame:
    frames = [station_table(prices, stale, market, s, comps, groups, product) for s in product + extra]
    t = pd.concat(frames)
    t.index.name = "date"
    t = t.reset_index()
    t["product"] = t.station_id.isin(product)
    t = t.dropna(subset=F.FEATURES + DELAYED_BRENT + ["target"])
    return t[t.max_stale <= MAX_STALE_DAYS].reset_index(drop=True)


# --- Models and scoring -------------------------------------------------------------------

def rf(leaf=10, max_features="sqrt"):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features=max_features,
                                  class_weight="balanced", n_jobs=-1, random_state=SEED)


def macro_f1(y, pred):
    return f1_score(y, pred, average="macro", zero_division=0)


def down_recall(y, pred):
    return recall_score(y, pred, labels=["down"], average="macro", zero_division=0)


def apply_cutoffs(proba, classes, w):
    """Multiply each class's probability by a weight, then take the largest (w = 1 is plain argmax)."""
    weights = np.array([w.get(c, 1.0) for c in classes])
    return classes[(proba * weights).argmax(axis=1)]


GRID = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0]


def best_cutoffs(folds):
    """Weights for down/up that maximise mean macro F1 over the given folds."""
    best, best_score = {"down": 1.0, "up": 1.0}, -1
    for wd in GRID:
        for wu in GRID:
            w = {"down": wd, "up": wu}
            s = np.mean([macro_f1(f["y"], apply_cutoffs(f["proba"], f["classes"], w)) for f in folds])
            if s > best_score:
                best, best_score = w, s
    return best


def run_folds(table, feats, make_model, since=None, product_only=False, calibrate=False):
    """Rolling-origin validation; returns per-month predictions on the product's 20 stations."""
    folds = []
    for month in VAL_MONTHS:
        start = pd.Period(month).start_time
        train = table[table.date < start]
        if since:
            train = train[train.date >= since]
        if product_only:
            train = train[train["product"]]
        val = table[(table.date.dt.to_period("M") == pd.Period(month)) & table["product"]]
        if calibrate:
            cut = start - pd.Timedelta(days=60)
            base = make_model().fit(train[train.date < cut][feats], train[train.date < cut].target)
            tail = train[train.date >= cut]
            model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid").fit(tail[feats], tail.target)
        else:
            model = make_model().fit(train[feats], train.target)
        proba = model.predict_proba(val[feats])
        folds.append({"month": month, "y": val.target.to_numpy(), "proba": proba,
                      "classes": np.asarray(model.classes_), "n_train": len(train)})
    return folds


def summarise(name, folds, cutoffs=None, loo_cutoffs=False):
    row = {"experiment": name}
    f1s, recs, preds_all, y_all, losses = [], [], [], [], []
    for i, f in enumerate(folds):
        if loo_cutoffs:   # tune on the other 3 months, apply to this one (no peeking at this month)
            w = best_cutoffs([g for j, g in enumerate(folds) if j != i])
        else:
            w = cutoffs or {}
        pred = apply_cutoffs(f["proba"], f["classes"], w)
        f1s.append(macro_f1(f["y"], pred))
        recs.append(down_recall(f["y"], pred))
        row[f"f1_{f['month']}"] = round(f1s[-1], 3)
        preds_all.append(pred)
        y_all.append(f["y"])
        losses.append(log_loss(f["y"], f["proba"], labels=f["classes"]))
    y, p = np.concatenate(y_all), np.concatenate(preds_all)
    row.update({"val_macro_f1": round(float(np.mean(f1s)), 3), "val_accuracy": round(float((y == p).mean()), 3),
                "down_recall": round(down_recall(y, p), 3), "log_loss": round(float(np.mean(losses)), 3),
                "train_rows_last_fold": folds[-1]["n_train"]})
    return row


def reliability(folds):
    proba = np.concatenate([f["proba"] for f in folds])
    classes = folds[0]["classes"]
    y = np.concatenate([f["y"] for f in folds])
    pred, conf = classes[proba.argmax(axis=1)], proba.max(axis=1)
    bands = pd.cut(conf, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
    return (pd.DataFrame({"band": bands.astype(str), "correct": pred == y})
            .groupby("band", observed=True)["correct"].agg(["mean", "count"]).round(3))


def main():
    t0 = time.time()
    prices, stale, market, product, extra, comps, groups = load()
    table = build_table(prices, stale, market, product, extra, comps, groups)
    table = table[table.date < TEST_START]     # the test months never enter phase 1
    print(f"{len(product)} product + {len(extra)} extra stations; rows before {TEST_START}: {len(table)} "
          f"({table['product'].sum()} product). Built in {time.time() - t0:.0f}s")
    print("class counts by year (product stations):")
    print(table[table["product"]].groupby(table.date.dt.year).target.value_counts().unstack(fill_value=0))

    base_feats, all_feats = F.FEATURES, F.FEATURES + DELAYED_BRENT
    rows, kept = [], {}

    def record(name, folds, **kw):
        r = summarise(name, folds, **kw)
        rows.append(r)
        print(f"{name:60s} F1 {r['val_macro_f1']:.3f}  down recall {r['down_recall']:.3f}  "
              f"log loss {r['log_loss']:.3f}  ({time.time() - t0:.0f}s)")
        return r

    # Baselines on the same validation rows.
    baseline_folds = []
    for month in VAL_MONTHS:
        val = table[(table.date.dt.to_period("M") == pd.Period(month)) & table["product"]]
        m = val.comp_chg_1d
        rep = np.select([m > F.THRESHOLD_EUR, m < -F.THRESHOLD_EUR], ["up", "down"], "flat")
        baseline_folds.append((val.target.to_numpy(), rep))
    f1s = [macro_f1(y, p) for y, p in baseline_folds]
    rows.append({"experiment": "baseline: competitors repeat today's move", "val_macro_f1": round(float(np.mean(f1s)), 3),
                 **{f"f1_{m}": round(s, 3) for m, s in zip(VAL_MONTHS, f1s)},
                 "down_recall": round(down_recall(np.concatenate([y for y, _ in baseline_folds]),
                                                  np.concatenate([p for _, p in baseline_folds])), 3)})
    print(f"{'baseline: competitors repeat today':60s} F1 {rows[-1]['val_macro_f1']:.3f}")

    kept["E0"] = run_folds(table, base_feats, rf, since="2025-11-01", product_only=True)
    record("E0 as today (Nov 2025+, 20 stations)", kept["E0"])
    kept["E1"] = run_folds(table, base_feats, rf, product_only=True)
    record("E1 + history since Jan 2024", kept["E1"])
    kept["E2"] = run_folds(table, base_feats, rf)
    record("E2 + 18 extra M-30 stations", kept["E2"])
    kept["E2b"] = run_folds(table, base_feats, rf, since="2025-11-01")
    record("E2b 18 extra stations, but Nov 2025+ only", kept["E2b"])
    kept["E3"] = run_folds(table, all_feats, rf)
    record("E3 + delayed Brent", kept["E3"])
    kept["E3b"] = run_folds(table, all_feats, rf, product_only=True)
    record("E3b delayed Brent, 2024+, 20 stations only", kept["E3b"])

    # Pick the best data/feature setup so far for the settings search.
    setups = {"E1": (base_feats, {"product_only": True}), "E2": (base_feats, {}),
              "E3": (all_feats, {}), "E3b": (all_feats, {"product_only": True})}
    scores = {k: next(r["val_macro_f1"] for r in rows if r["experiment"].startswith(k + " ")) for k in setups}
    best_setup = max(scores, key=scores.get)
    feats, kw = setups[best_setup]
    print(f"best setup for the search: {best_setup}")

    search = {}
    for leaf in (5, 10, 20, 40):
        for mf in ("sqrt", 0.5):
            key = f"leaf={leaf}, max_features={mf}"
            folds = run_folds(table, feats, lambda leaf=leaf, mf=mf: rf(leaf, mf), **kw)
            search[key] = (folds, record(f"E4 {best_setup} rf {key}", folds)["val_macro_f1"])
    best_key = max(search, key=lambda k: search[k][1])
    leaf, mf = [v.split("=")[1] for v in best_key.split(", ")]
    leaf, mf = int(leaf), (mf if mf == "sqrt" else float(mf))
    best_folds = search[best_key][0]

    for name, make in {
        "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight="balanced", C=0.5)),
        "gradient boosting": lambda: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
            class_weight="balanced", random_state=SEED),
    }.items():
        record(f"E4 {best_setup} {name}", run_folds(table, feats, make, **kw))

    record(f"E5 {best_setup} rf {best_key} + cut-offs (leave-one-month-out)", best_folds, loo_cutoffs=True)
    final_cutoffs = best_cutoffs(best_folds)
    print("cut-offs tuned on all 4 months:", final_cutoffs)

    cal_folds = run_folds(table, feats, lambda: rf(leaf, mf), calibrate=True, **kw)
    record(f"E6 {best_setup} rf {best_key} + calibration", cal_folds)
    record(f"E6 {best_setup} rf {best_key} + calibration + cut-offs (leave-one-month-out)", cal_folds, loo_cutoffs=True)

    print("\nreliability, best uncalibrated:\n", reliability(best_folds).to_string())
    print("reliability, calibrated:\n", reliability(cal_folds).to_string())
    print("reliability, E0 (as today):\n", reliability(kept["E0"]).to_string())

    # Size of the model phase 2 would save (fit on everything before the test).
    train = table if not kw.get("product_only") else table[table["product"]]
    model = rf(leaf, mf).fit(train[feats], train.target)
    buffer = io.BytesIO()
    joblib.dump({"model": model}, buffer, compress=3)
    size_mb = buffer.tell() / 1e6
    importance = dict(sorted(zip(feats, model.feature_importances_.round(4).tolist()), key=lambda kv: -kv[1])[:12])

    pd.DataFrame(rows).to_csv(OUT / "experiments.csv", index=False)
    (OUT / "experiments.json").write_text(json.dumps({
        "validation_months": VAL_MONTHS, "test_start_not_used": TEST_START, "max_stale_days": MAX_STALE_DAYS,
        "extra_stations": extra, "best_setup": best_setup, "best_rf": best_key,
        "cutoffs_all_val_months": final_cutoffs, "model_size_mb": round(size_mb, 1),
        "top_features": importance,
        "reliability_best": reliability(best_folds).to_dict(orient="index"),
        "reliability_calibrated": reliability(cal_folds).to_dict(orient="index"),
        "reliability_E0": reliability(kept["E0"]).to_dict(orient="index"),
    }, indent=2), encoding="utf-8")
    print(f"\nmodel size {size_mb:.1f} MB; top features {list(importance)[:6]}")
    print(f"done in {time.time() - t0:.0f}s; wrote eval/experiments.csv and eval/experiments.json")


if __name__ == "__main__":
    main()
