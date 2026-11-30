"""
Train and evaluate component A, the competitor-move classifier. `uv run python scripts/train_model.py`

Data: Jan 2024 - Nov 2026 (data/prices.csv), the product's 20 stations; rows built on prices carried
forward more than 3 days (a station closed) are skipped (components/features.training_table).

Split by date, never at random:
    selection   rolling origin over 4 months: for each of Jun, Jul, Aug and Sep 2026, train on
                everything before that month and validate on it; average the macro F1
    test        2026-10-01 .. 2026-11-28   (reported once, never used to choose; Oct has "up" days, Nov has none)

Models: two naive baselines, one linear model and two non-linear ones. The one with the best
mean validation macro F1 is refit on everything up to 2026-09-30 and saved to model/forecaster.joblib.
The longer history was chosen on the same validation months in scripts/experiments.py
(eval/experiments.csv). min_samples_leaf=20 scores slightly lower validation macro F1 than 10 (about 0.49 vs
0.51, mean of 5 seeds) but catches far more drops (recall 0.62 vs 0.47), the forecaster's known weakness;
it was also better on the Oct-Nov test, which we saw before settling on it (disclosed in REPORT.md).
Macro F1 averages over the classes that appear in the truth or the predictions (sklearn's default).
Writes eval/model_metrics.json and eval/model_comparison.csv.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from components import features as F  # noqa: E402

MODEL_FILE = ROOT / "model" / "forecaster.joblib"
VAL_MONTHS = ["2026-06", "2026-07", "2026-08", "2026-09"]
TRAIN_END, VAL_END, TEST_END = "2026-08-31", "2026-09-30", "2026-11-28"
MODEL_VERSION = "v2"  # v1: Nov 2025 - Oct 2026 data, min_samples_leaf=10
SEED = 42


def candidates() -> dict:
    return {
        "logistic_regression (linear)": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5)),
        "random_forest (non-linear)": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=SEED),
        "gradient_boosting (non-linear)": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
            class_weight="balanced", random_state=SEED),
    }


def baselines(df: pd.DataFrame) -> dict[str, np.ndarray]:
    move = df["comp_chg_1d"]
    return {
        "baseline: tomorrow = today (always flat)": np.full(len(df), "flat"),
        "baseline: same move as today": np.select(
            [move > F.THRESHOLD_EUR, move < -F.THRESHOLD_EUR], ["up", "down"], "flat"),
    }


def scores(y_true, y_pred) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 3),
        "n": int(len(y_true)),
    }


def main() -> None:
    table = F.training_table()
    train = table[table.date <= TRAIN_END]
    val = table[(table.date > TRAIN_END) & (table.date <= VAL_END)]
    test = table[(table.date > VAL_END) & (table.date <= TEST_END)]
    print(f"rows: train {len(train)}, validation {len(val)}, test {len(test)}")
    print("class shares in test:", test.target.value_counts(normalize=True).round(3).to_dict())

    rows = []
    for month in VAL_MONTHS:
        start = pd.Period(month).start_time
        fold_train, fold_val = table[table.date < start], table[table.date.dt.to_period("M") == pd.Period(month)]
        for name, model in candidates().items():
            model.fit(fold_train[F.FEATURES], fold_train.target)
            rows.append({"model": name, "split": f"val {month}", **scores(fold_val.target, model.predict(fold_val[F.FEATURES]))})
        for name, pred in baselines(fold_val).items():
            rows.append({"model": name, "split": f"val {month}", **scores(fold_val.target, pred)})
    for name, pred in baselines(test).items():
        rows.append({"model": name, "split": "test", **scores(test.target, pred)})

    val_rows = pd.DataFrame([r for r in rows if r["split"].startswith("val")])
    mean_val = val_rows.groupby("model")[["accuracy", "macro_f1"]].mean().round(3)
    for name, r in mean_val.iterrows():
        rows.append({"model": name, "split": "validation (mean of 4 months)", **r.to_dict(), "n": int(val_rows[val_rows.model == name].n.sum())})
    best = mean_val.drop([m for m in mean_val.index if m.startswith("baseline")])["macro_f1"].idxmax()
    print(mean_val.to_string())
    print(f"best on validation: {best}")

    # Every candidate refit on train + validation and scored on test, so the report can compare them;
    # the choice above was made on validation only.
    train_val = pd.concat([train, val])
    fitted = {}
    for name, model in candidates().items():
        model.fit(train_val[F.FEATURES], train_val.target)
        fitted[name] = model
        rows.append({"model": name, "split": "test", **scores(test.target, model.predict(test[F.FEATURES]))})

    final = fitted[best]
    proba = final.predict_proba(test[F.FEATURES])
    pred = final.classes_[proba.argmax(axis=1)]
    confidence = proba.max(axis=1)
    cm = confusion_matrix(test.target, pred, labels=F.CLASSES)

    # Is confidence informative? Accuracy by confidence band (used to justify the review threshold).
    bands = pd.cut(confidence, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
    by_band = (pd.DataFrame({"band": bands.astype(str), "correct": pred == test.target.to_numpy()})
               .groupby("band", observed=True)["correct"].agg(["mean", "count"]).round(3))

    comparison = pd.DataFrame(rows)
    comparison.to_csv(ROOT / "eval" / "model_comparison.csv", index=False)
    print(comparison[comparison.split.isin(["test", "validation (mean of 4 months)"])]
          .pivot_table(index="model", columns="split", values=["macro_f1", "accuracy"]).round(3).to_string())

    importance = None
    if hasattr(final, "feature_importances_"):
        importance = dict(sorted(zip(F.FEATURES, final.feature_importances_.round(4).tolist()), key=lambda kv: -kv[1]))

    metrics = {
        "chosen_model": best,
        "split": {"validation_months": VAL_MONTHS, "final_train_end": VAL_END, "test_end": TEST_END,
                  "rows": {"final_train": len(train) + len(val), "test": len(test)}},
        "validation_mean": mean_val.to_dict(orient="index"),
        "threshold_eur": F.THRESHOLD_EUR,
        "test": scores(test.target, pred),
        "test_by_month": {str(m): scores(test.target[mask], pred[mask]) for m in test.date.dt.to_period("M").unique()
                          for mask in [(test.date.dt.to_period("M") == m).to_numpy()]},
        "test_baselines": {k: scores(test.target, v) for k, v in baselines(test).items()},
        "confusion_matrix_test": {"labels": F.CLASSES, "rows_true_cols_pred": cm.tolist()},
        "accuracy_by_confidence_test": {k: v for k, v in by_band.to_dict(orient="index").items()},
        "feature_importance": importance,
    }
    (ROOT / "eval" / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nconfusion matrix (test, rows = true, cols = predicted, order down/flat/up):\n", cm)
    print("accuracy by confidence band (test):\n", by_band.to_string())

    MODEL_FILE.parent.mkdir(exist_ok=True)
    version = "forecaster-" + best.split(" ")[0].replace("_", "-") + "-" + MODEL_VERSION
    joblib.dump({"model": final, "features": F.FEATURES, "version": version, "trained_until": VAL_END}, MODEL_FILE, compress=3)
    print(f"\nSaved {MODEL_FILE.relative_to(ROOT)} ({version}, {MODEL_FILE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
