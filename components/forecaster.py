"""
Component A (tabular ML): will the station's nearby competitors move their price tomorrow?

Loads model/forecaster.joblib (trained by scripts/train_model.py) and predicts up / flat / down
for the mean price of the station's 5 nearest competitors, with the class probabilities.
"""

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from components import data, features

MODEL_FILE = Path(__file__).resolve().parents[1] / "model" / "forecaster.joblib"


@lru_cache(maxsize=1)
def _bundle() -> dict:
    return joblib.load(MODEL_FILE)


def version() -> str:
    return _bundle()["version"]


def predict(ctx: data.Context) -> dict:
    """Component A's output for one request."""
    bundle = _bundle()
    row = features.for_context(ctx)
    X = pd.DataFrame([row])[bundle["features"]]
    proba = bundle["model"].predict_proba(X)[0]
    probabilities = {str(c): round(float(p), 3) for c, p in zip(bundle["model"].classes_, proba)}
    prediction = max(probabilities, key=probabilities.get)
    return {
        "prediction": prediction,                       # up / flat / down: competitors' mean price tomorrow
        "confidence": probabilities[prediction],        # probability of the predicted class
        "probabilities": probabilities,
        "threshold_eur": features.THRESHOLD_EUR,
        "_features": row,                               # kept for the drift check, not shown to the user
    }
