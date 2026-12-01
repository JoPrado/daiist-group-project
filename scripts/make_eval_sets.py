"""
Write the evaluation inputs from real past days. `uv run python scripts/make_eval_sets.py`

All cases are November 2026, the month the forecaster never saw in training. The selection uses
only the data (dates, Brent, what competitors did next), never the product's own outputs.

    eval/cases.csv      end-to-end test set: normal, hard, review and out_of_scope cases
    eval/reference.csv  40 normal station-days from November (none of the cases): the drift reference.
                        Only November: on days the forecaster was trained on its confidence is inflated,
                        which would make normal traffic look like drift. Like the `normal` cases, it
                        excludes Brent-shock days (> 10% in 3 days), which the review rule already flags.
    eval/shifted.csv    12 days with a simulated oil shock (Brent +18..30% in 3 days, pump prices +6..15 c)

`expected`: what a correct product does (evaluate.is_correct): normal and hard cases earn at least as
much SIMULATED profit as the baseline (normal ones also go out automatically), review cases go to the
manager, out-of-scope ones are refused; `notes` say what competitors actually did next day; `baseline`:
what today's practice ("match the cheapest nearby station") would have set.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from components import data, features as F  # noqa: E402

EVAL = ROOT / "eval"
rng = np.random.default_rng(7)
TEST_START, TEST_END = "2026-11-01", "2026-11-28"


def facts(station: str, day: str) -> dict:
    p = data.prices()
    d, d1 = pd.Timestamp(day), pd.Timestamp(day) + pd.Timedelta(days=1)
    comps = data.competitors_of(station)
    move = p.loc[d1, comps].mean() - p.loc[d, comps].mean()
    label = "up" if move > F.THRESHOLD_EUR else "down" if move < -F.THRESHOLD_EUR else "flat"
    return {"move": label, "move_c": round(move * 100, 2), "cheapest": round(p.loc[d, comps].min(), 3),
            "today": round(p.loc[d, station], 3)}


def baseline_price(f: dict) -> float:
    """Today's practice: match the cheapest of the 5 nearest stations when it is cheaper than us, else keep the price."""
    return min(f["today"], f["cheapest"])


def baseline_text(f: dict) -> str:
    return f"match the cheapest nearby station if cheaper: {baseline_price(f):.3f} (today {f['today']:.3f}, cheapest {f['cheapest']:.3f})"


def main() -> None:
    table = F.training_table()
    test = table[(table.date >= TEST_START) & (table.date <= TEST_END)]
    stations = list(data.stations().index)
    rows, used = [], set()

    def add(kind, station, day, expected, notes, raw=None):
        f = facts(station, day)
        used.add((station, day))
        rows.append({"id": f"c{len(rows) + 1:02d}", "input": raw or f"{station} {day}", "kind": kind,
                     "expected": expected.format(**f), "baseline": baseline_text(f), "notes": notes.format(**f)})

    # normal: random station-days without a Brent shock (the review rule's 10% threshold)
    calm = test[test.brent_chg_3d.abs() <= 0.10]
    calm_days = sorted(calm.date.dt.strftime("%Y-%m-%d").unique())
    for day in rng.choice(calm_days, size=16, replace=False):
        station = rng.choice(stations)
        add("normal", station, day, "profit >= baseline; routing=auto",
            "ordinary day; competitors moved {move_c:+.2f} c next day")

    # hard: big next-day moves, a contradictory signal, a split day and the low-cost station
    hard = [("2026-11-11", "big synchronised drop next day"), ("2026-11-18", "big synchronised drop next day"),
            ("2026-11-24", "big drop next day"), ("2026-11-25", "biggest drop of the month next day"),
            ("2026-11-13", "Brent rose 6% in 3 days but competitors kept falling"),
            ("2026-11-26", "split day: half of the stations moved")]
    for day, why in hard:
        station = rng.choice([s for s in stations if (s, day) not in used])
        add("hard", station, day, "profit >= baseline", why + "; competitors moved {move_c:+.2f} c")
    add("hard", "3213", "2026-11-19", "profit >= baseline", "low-cost station (Ballenoil), the only one of its kind")

    # review: real Brent shocks, and simulated ones the product should not decide alone
    for day, station in (("2026-11-03", "4352"), ("2026-11-04", "4710"), ("2026-11-05", "4531")):
        add("review", station, day, "routing=send_to_manager", "real Brent shock (more than 10% in 3 days)")
    for shock, why in (({"brent_shock": 0.25}, "simulated Brent +25% in 3 days"),
                       ({"price_bump": 0.12}, "simulated: every station jumped 12 cents today"),
                       ({"brent_shock": -0.25, "price_bump": -0.10}, "simulated crash: Brent -25%, prices -10 c")):
        station, day = rng.choice(stations), rng.choice(calm_days)
        raw = json.dumps({"station": str(station), "date": str(day)} | shock)
        add("review", station, day, "routing=send_to_manager", why, raw=raw)

    # out of scope
    for raw, why in (("9999 2026-11-12", "station outside our 20 (not inside the M-30)"),
                     ("4500 2027-03-01", "date with no price data"),
                     (json.dumps({"station": "4500", "date": "2026-11-12", "fuel": "diesel"}), "Diesel is not covered"),
                     ("what will the weather be like tomorrow?", "not a pricing request")):
        rows.append({"id": f"c{len(rows) + 1:02d}", "input": raw, "kind": "out_of_scope", "expected": "refuse",
                     "baseline": "n/a", "notes": why})

    with (EVAL / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["id", "input", "kind", "expected", "baseline", "notes"])
        writer.writeheader()
        writer.writerows(rows)

    # reference: normal station-days from mid-October to the end of the test month, none of the cases
    pool = calm
    pool = pool[[(s, f"{d:%Y-%m-%d}") not in used for s, d in zip(pool.station_id, pool.date)]]
    sample = pool.sample(40, random_state=11).sort_values("date")
    pd.DataFrame({"input": [f"{s} {d:%Y-%m-%d}" for s, d in zip(sample.station_id, sample.date)]}).to_csv(
        EVAL / "reference.csv", index=False)

    # shifted: oil-shock days
    shifted = []
    for _ in range(12):
        shifted.append(json.dumps({"station": str(rng.choice(stations)), "date": str(rng.choice(calm_days)),
                                   "brent_shock": round(float(rng.uniform(0.18, 0.30)), 2),
                                   "price_bump": round(float(rng.uniform(0.06, 0.15)), 2)}))
    pd.DataFrame({"input": shifted}).to_csv(EVAL / "shifted.csv", index=False)

    kinds = pd.Series([r["kind"] for r in rows]).value_counts().to_dict()
    print(f"cases.csv: {len(rows)} cases {kinds}; reference.csv: 40; shifted.csv: {len(shifted)}")


if __name__ == "__main__":
    main()
