"""
RL bonus: a Thompson-sampling bandit that chooses the agent's explanation style and learns from 👍/👎.

Arms: the 3 styles in components/agent.py (plain, numbers_first, action_first).
Reward: 1 for 👍, 0 for 👎 on a request answered in that style. Requests nobody rates give no reward.
Policy: each arm has a Beta(a, b) posterior; for every request we draw one sample per arm and use the
style with the highest draw (Thompson sampling), so styles that look worse are still tried sometimes,
less and less as evidence accumulates.

Where the evidence comes from:
- SIMULATED warm-up (monitoring/bandit_prior.json, written by scripts/bandit_warmup.py): the LLM judge's
  good/bad verdicts on explanations written in each style for reference inputs, each counted as
  PRIOR_WEIGHT of a real vote, because the judge is not a manager.
- REAL: the 👍/👎 in the app's own logs (logbook.load()), read again at most every REFRESH_S seconds.
  This is how the loop closes: feedback -> logs -> posterior -> the style the next request gets.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from components.agent import STYLES

ROOT = Path(__file__).resolve().parents[1]
PRIOR_FILE = ROOT / "monitoring" / "bandit_prior.json"
PRIOR_WEIGHT = 0.5   # one judge verdict = half a manager's vote
REFRESH_S = 30

_rng = np.random.default_rng()
_cached: tuple[float, pd.DataFrame] | None = None


def style_of(versions) -> str | None:
    """The style a logged request was answered in (from versions.component_b '...|style-<name>')."""
    if not isinstance(versions, dict):
        return None
    tag = str(versions.get("component_b", "")).rsplit("|style-", 1)
    return tag[1] if len(tag) == 2 and tag[1] in STYLES else None


def prior() -> dict[str, dict[str, float]]:
    """Simulated pseudo-counts per arm: {style: {"good": n, "bad": n}}."""
    counts = json.loads(PRIOR_FILE.read_text(encoding="utf-8")) if PRIOR_FILE.is_file() else {}
    return {s: {"good": float(counts.get(s, {}).get("good", 0)), "bad": float(counts.get(s, {}).get("bad", 0))}
            for s in STYLES}


def real_feedback(logs: pd.DataFrame) -> dict[str, dict[str, int]]:
    """👍/👎 per arm from the app's logs (only rated requests count)."""
    out = {s: {"up": 0, "down": 0} for s in STYLES}
    if logs is None or logs.empty or "feedback" not in logs:
        return out
    for versions, feedback in zip(logs["versions"], logs["feedback"]):
        style = style_of(versions)
        if style is None or pd.isna(feedback):
            continue
        out[style]["up" if float(feedback) > 0 else "down"] += 1
    return out


def posterior(logs: pd.DataFrame) -> pd.DataFrame:
    """One row per arm: simulated and real evidence, Beta parameters, posterior mean, requests served."""
    p, r = prior(), real_feedback(logs)
    served = pd.Series([style_of(v) for v in logs["versions"]]).value_counts() if logs is not None and not logs.empty else pd.Series(dtype=int)
    rows = []
    for s in STYLES:
        a = 1 + PRIOR_WEIGHT * p[s]["good"] + r[s]["up"]
        b = 1 + PRIOR_WEIGHT * p[s]["bad"] + r[s]["down"]
        rows.append({"style": s, "simulated good": p[s]["good"], "simulated bad": p[s]["bad"],
                     "real 👍": r[s]["up"], "real 👎": r[s]["down"], "alpha": a, "beta": b,
                     "posterior mean": round(a / (a + b), 3), "requests served": int(served.get(s, 0))})
    return pd.DataFrame(rows)


def _logs() -> pd.DataFrame:
    global _cached
    import logbook  # imported here: logbook is only needed by the app

    if _cached is None or time.time() - _cached[0] > REFRESH_S:
        try:
            _cached = (time.time(), logbook.load())
        except Exception:  # noqa: BLE001 - never block a request on the logs
            _cached = (time.time(), pd.DataFrame())
    return _cached[1]


def invalidate() -> None:
    """Forget the cached logs, so new feedback counts from the very next request."""
    global _cached
    _cached = None


def choose() -> tuple[str, dict]:
    """Thompson sampling: the style for the next request, and the draws (logged with the request)."""
    table = posterior(_logs())
    draws = {row.style: float(_rng.beta(row.alpha, row.beta)) for row in table.itertuples()}
    return max(draws, key=draws.get), {k: round(v, 3) for k, v in draws.items()}
