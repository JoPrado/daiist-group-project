"""
Evaluation. `uv run python main.py evaluate`

1. Component A (forecaster): its held-out test metrics (scripts/train_model.py) and its accuracy on the cases.
2. Component B (agent): structured output, tool use, rule compliance before the guardrail.
3. End to end on eval/cases.csv: correctness per kind, the review rule, and SIMULATED profit against
   the baseline ("match the cheapest nearby station if it is cheaper") and "keep today's price".
4. LLM judge of the explanations, and its agreement with the team's labels in eval/human_labels.csv.
5. Cost and latency per request; how many cases a day go to the manager; drift false-alarm rate.

Agent answers come from cache/agent_cache.json when present (see pipeline.py), so re-running is free;
tokens, cost and agent latency are those of the original call. Outputs:
    eval/results.csv          one row per case
    eval/summary.json         every number reported in REPORT.md
    eval/labeling_sheet.csv   explanations for the team to label (copy labels into human_labels.csv)
"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import env
import monitor
import pipeline
from components import data, economics, forecaster, judge, tools
from components import features as F

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"
CASES = EVAL / "cases.csv"
RESULTS = EVAL / "results.csv"
SUMMARY = EVAL / "summary.json"


# --- Ground truth ---------------------------------------------------------------------------

def truth(ctx: data.Context) -> dict:
    """What actually happened the next day (real data, no shocks)."""
    p, m = data.prices(), data.market()
    d1 = ctx.date + pd.Timedelta(days=1)
    comps = ctx.competitors
    move = p.loc[d1, comps].mean() - p.loc[ctx.date, comps].mean()
    return {
        "actual_move": "up" if move > F.THRESHOLD_EUR else "down" if move < -F.THRESHOLD_EUR else "flat",
        "actual_move_c": round(move * 100, 2),
        "comp_mean_tomorrow": float(p.loc[d1, comps].mean()),
        "comp_prices_tomorrow": [float(x) for x in p.loc[d1, comps]],
        "brent_eur_l_tomorrow": float(m.loc[ctx.date, "brent_eur_l"]),  # known when tomorrow starts
        "today_price": float(p.loc[ctx.date, ctx.station_id]),
        "cheapest_today": float(p.loc[ctx.date, comps].min()),
    }


def direction_ok(change_eur: float, move: str) -> bool:
    """Does the price change go the way competitors actually went? Strict: on an up (down) day the price
    must go up (down); on a flat day it must stay within 1 cent. Keeping the price is only right on flat days."""
    if move == "up":
        return change_eur > 0.0005
    if move == "down":
        return change_eur < -0.0005
    return abs(change_eur) <= 0.01


def is_correct(case: dict, result: dict, row: dict, grader: str = "profit") -> bool | None:
    """End-to-end correctness, by kind. The product's goal is profit, not following the market:
    out_of_scope: refused. review: sent to the manager.
    normal / hard: the product's price earns at least as much SIMULATED profit as the baseline's on that day,
    with competitors' real prices the next day (and normal cases are not sent to review).
    `grader` picks the demand model: "profit" (the main logit model), "g1" or "g2" (robustness graders).
    """
    kind = case["kind"].strip().lower()
    b = result["outputs"]["component_b"]
    if kind == "out_of_scope":
        return b.get("status") == "refused"
    if b.get("status") == "refused":
        return False
    if kind == "review":
        return bool(result["review"])
    if row.get(f"{grader}_product") is None:
        return False
    ok = bool(row[f"{grader}_product"] >= row[f"{grader}_baseline"] - 0.005)
    return ok and not result["review"] if kind == "normal" else ok


# --- Drift false alarms ------------------------------------------------------------------------

def drift_false_alarm_rate(n_windows: int = 300, seed: int = 0) -> dict:
    """Share of random windows of normal November traffic (calm days, not in the reference set) on which
    the drift alert fires, by window size. "16 distinct days" mimics the drift demo's normal cases."""
    reference = monitor.load_reference()
    used = set(pd.read_csv(EVAL / "reference.csv")["input"])
    rows = []
    for sid in data.stations().index:
        for day in pd.date_range("2026-11-01", "2026-11-28"):
            raw = f"{sid} {day:%Y-%m-%d}"
            if raw in used:
                continue
            ctx = data.context(raw)
            fc = forecaster.predict(ctx)
            feats = fc.pop("_features")
            if abs(feats["brent_chg_3d"]) > pipeline.BRENT_SHOCK_3D:
                continue
            rows.append(pipeline.drift_features(feats, fc) | {"day": f"{day:%Y-%m-%d}"})
    pool = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)

    def fires(window: pd.DataFrame) -> bool:
        return bool(monitor.drift(reference, window.drop(columns="day"))["alert"].any())

    rates = {}
    for size in (16, 50, 100):
        rates[f"random {size}"] = round(np.mean([fires(pool.sample(size, random_state=int(rng.integers(1e9))))
                                                 for _ in range(n_windows)]), 3)
    rates["16 distinct days"] = round(np.mean([
        fires(pool.groupby("day").sample(1, random_state=int(rng.integers(1e9))).sample(16, random_state=int(rng.integers(1e9))))
        for _ in range(n_windows)]), 3)
    return {"windows_per_size": n_windows, "pool": len(pool), "false_alarm_rate": rates,
            "rule": f"PSI > {monitor.PSI_ALERT} and > {monitor.NOISE_MULTIPLE} x chance; live alert needs {monitor.MIN_WINDOW}+ requests"}


def rule_review_rate() -> dict:
    """Share of all November station-days the deterministic part of the review rule (confidence, Brent) would flag."""
    flags = {"low_confidence": 0, "brent_shock": 0, "any": 0}
    n = 0
    for sid in data.stations().index:
        for day in pd.date_range("2026-11-01", "2026-11-28"):
            ctx = data.context(f"{sid} {day:%Y-%m-%d}")
            fc = forecaster.predict(ctx)
            low = fc["confidence"] < pipeline.REVIEW_BELOW_CONFIDENCE
            shock = abs(fc["_features"]["brent_chg_3d"]) > pipeline.BRENT_SHOCK_3D
            flags["low_confidence"] += low
            flags["brent_shock"] += shock
            flags["any"] += low or shock
            n += 1
    return {"station_days": n} | {k: round(v / n, 3) for k, v in flags.items()}


def sheet_facts(ctx, a: dict, b: dict) -> dict:
    """The facts the agent (and the judge) saw, flattened so the team can check each explanation by hand."""
    comp = tools.get_competitor_prices(ctx)
    brent = tools.get_brent_trend(ctx)
    rules = tools.check_rules(ctx, b["final_price"])
    best = tools.get_best_price(ctx, a.get("probabilities", {}))
    probs = a.get("probabilities", {})
    return {
        "review_reasons": "; ".join(b.get("review_reasons", [])),
        "probabilities": " / ".join(f"{k} {v:.0%}" for k, v in probs.items()),
        "competitors": "; ".join(f"{c['brand']} {c['price_today']:.3f} ({c['change_1d']:+.3f} 1d)" for c in comp["competitors"]),
        "competitor_mean_today": comp["competitor_mean_today"],
        "competitor_min_today": comp["competitor_min_today"],
        "usual_gap_to_mean_30d": comp["own_usual_gap_to_competitor_mean_30d"],
        "brent_usd": brent["brent_usd_per_barrel"],
        "brent_change_3d_7d_30d_pct": f"{brent['change_3d_pct']:+.2f} / {brent['change_7d_pct']:+.2f} / {brent['change_30d_pct']:+.2f}",
        "cost_floor": brent["price_floor_eur_l"],
        "allowed_range": f"{rules['allowed_range'][0]:.3f}-{rules['allowed_range'][1]:.3f}",
        "final_price_rules_ok": rules["ok"],
        "best_price_tool": best["best_price"]["price"],
        "expected_competitor_move": best["expected_competitor_move_eur"],
    }


def keep_labels(new_sheet: pd.DataFrame) -> pd.DataFrame:
    """Re-running the evaluation must not wipe labels the team already wrote in eval/labeling_sheet.csv."""
    path = EVAL / "labeling_sheet.csv"
    if path.is_file():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        if {"id", "label", "comment"} <= set(old.columns):
            old = old.set_index("id")
            for col in ("label", "comment"):
                new_sheet[col] = [old[col].get(i, "") or v for i, v in zip(new_sheet["id"], new_sheet[col])]
    return new_sheet


# --- Main ------------------------------------------------------------------------------------------

def main() -> None:
    env.load_env()
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]

    rows, sheet = [], []
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        started = time.perf_counter()
        result = pipeline.run(case["input"])
        latency = time.perf_counter() - started
        a, b = result["outputs"]["component_a"], result["outputs"]["component_b"]
        kind = case["kind"].strip().lower()
        row = {"id": case["id"], "kind": kind, "review": result["review"], "latency_s": round(latency, 3),
               "tokens": result["tokens"], "cost_eur": result["cost_eur"], "outputs": json.dumps(result["outputs"])}
        t = None
        if b.get("status") != "refused":
            ctx = data.context(case["input"])
            t = truth(ctx)
            real = not ctx.shocks
            # the baseline follows the same rules as the product (cost floor, daily limit)
            baseline = tools.clip_to_rules(ctx, min(t["today_price"], t["cheapest_today"]))
            row |= {
                "prediction": a["prediction"], "confidence": a["confidence"], "actual_move": t["actual_move"] if real else None,
                "forecast_correct": (a["prediction"] == t["actual_move"]) if real else None,
                "agent_status": b["status"], "agent_routing": b["agent_routing"], "routing": b["routing"],
                "review_reasons": "; ".join(b["review_reasons"]),
                "agent_price": b["recommended_price"], "final_price": b["final_price"], "today_price": t["today_price"],
                "baseline_price": round(baseline, 3),
                "agent_broke_rule": b["final_price"] != b["recommended_price"],
                "tools_ok": {"get_competitor_prices", "get_brent_trend", "check_rules"} <= set(b["tools_called"]),
                "used_best_price_tool": "get_best_price" in b["tools_called"],
                "n_tool_calls": len(b["tools_called"]), "agent_latency_s": b["agent_latency_s"],
                "cached": b.get("cached", False),
            }
            if real:  # simulated profit only on real days (shocked inputs have no real tomorrow)
                args = (t["comp_prices_tomorrow"],)
                row |= {
                    "profit_product": round(economics.simulated_profit(b["final_price"], *args), 2),
                    "profit_baseline": round(economics.simulated_profit(baseline, *args), 2),
                    "profit_keep_today": round(economics.simulated_profit(t["today_price"], *args), 2),
                    "baseline_direction_ok": direction_ok(baseline - t["today_price"], t["actual_move"]),
                }
                for g, f in (("g1", economics.profit_g1), ("g2", economics.profit_g2)):  # robustness graders
                    row |= {f"{g}_product": round(f(b["final_price"], *args), 2),
                            f"{g}_baseline": round(f(baseline, *args), 2),
                            f"{g}_keep_today": round(f(t["today_price"], *args), 2)}
            if b["status"] == "ok":
                sheet.append({"id": case["id"], "input": case["input"], "forecast": f"{a['prediction']} ({a['confidence']:.0%})",
                              "today_price": t["today_price"], "final_price": b["final_price"], "routing": b["routing"],
                              "explanation": b["explanation"], **sheet_facts(ctx, a, b), "label": "", "comment": ""})
        row["correct"] = is_correct(case, result, row)
        row["correct_g1"] = is_correct(case, result, row, "g1")
        row["correct_g2"] = is_correct(case, result, row, "g2")
        rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS, index=False)
    print(f"Wrote {RESULTS.relative_to(ROOT)} ({len(results)} cases).\n")
    summary: dict = {}

    # 1. Component A
    model_metrics = json.loads((EVAL / "model_metrics.json").read_text(encoding="utf-8"))
    real = results[results.actual_move.notna()] if "actual_move" in results else results.iloc[0:0]
    summary["component_a"] = {
        "model": model_metrics["chosen_model"], "test_month": model_metrics["test"],
        "test_baselines": model_metrics["test_baselines"],
        "accuracy_on_cases": round(real.forecast_correct.astype(float).mean(), 3) if len(real) else None,
        "cases": len(real),
    }

    # 2. Component B
    inscope = results[results.get("agent_status").notna()] if "agent_status" in results else results.iloc[0:0]
    ok = inscope[inscope.agent_status == "ok"]
    summary["component_b"] = {
        "in_scope_cases": len(inscope),
        "structured_output_ok": round((inscope.agent_status == "ok").mean(), 3) if len(inscope) else None,
        "called_all_three_tools": round(ok.tools_ok.mean(), 3) if len(ok) else None,
        "mean_tool_calls": round(ok.n_tool_calls.mean(), 2) if len(ok) else None,
        "called_get_best_price": round(ok.used_best_price_tool.astype(float).mean(), 3) if len(ok) and "used_best_price_tool" in ok else None,
        "price_broke_a_rule_before_guardrail": round(ok.agent_broke_rule.mean(), 3) if len(ok) else None,
        "agent_asked_for_review": round((ok.agent_routing == "send_to_manager").mean(), 3) if len(ok) else None,
    }

    # 3. End to end
    by_kind = results.groupby("kind").agg(cases=("id", "count"), sent_to_review=("review", "mean"),
                                          correct_g1=("correct_g1", "mean"), correct_g2=("correct_g2", "mean"),
                                          correct=("correct", "mean")).round(3)
    print(by_kind.to_string())
    summary["end_to_end"] = {"by_kind": by_kind.to_dict(orient="index"),
                             "overall_correct": round(results.correct.astype(float).mean(), 3),
                             "overall_correct_g1": round(results.correct_g1.astype(float).mean(), 3),
                             "overall_correct_g2": round(results.correct_g2.astype(float).mean(), 3)}
    if "profit_product" in results:
        prof = results[results.profit_product.notna()]
        summary["end_to_end"]["simulated_profit"] = {
            "cases": len(prof),
            "mean_eur_per_day_product": round(prof.profit_product.mean(), 2),
            "mean_eur_per_day_baseline": round(prof.profit_baseline.mean(), 2),
            "mean_eur_per_day_keep_today": round(prof.profit_keep_today.mean(), 2),
            "product_minus_baseline_eur_per_day": round((prof.profit_product - prof.profit_baseline).mean(), 2),
            "product_beats_baseline_share": round((prof.profit_product > prof.profit_baseline).mean(), 3),
            "direction_correct_product": round(prof.apply(lambda r: direction_ok(r.final_price - r.today_price, r.actual_move), axis=1).mean(), 3),
            "direction_correct_baseline": round(prof.baseline_direction_ok.astype(float).mean(), 3),
            "note": "SIMULATED: demand model and cost assumptions in components/economics.py",
        }
        s = summary["end_to_end"]["simulated_profit"]
        s["value_eur_per_year_one_station"] = round(s["product_minus_baseline_eur_per_day"] * 365)
        s["robustness"] = {}
        for g, name in (("g1", "G1: drivers compare with the average"), ("g2", "G2: drivers look for the cheapest")):
            d = prof[f"{g}_product"] - prof[f"{g}_baseline"]
            s["robustness"][g] = {"model": name, "product": round(prof[f"{g}_product"].mean(), 2),
                                  "baseline": round(prof[f"{g}_baseline"].mean(), 2),
                                  "keep_today": round(prof[f"{g}_keep_today"].mean(), 2),
                                  "product_minus_baseline": round(d.mean(), 2),
                                  "product_beats_baseline_share": round(float((d > 0.005).mean()), 3),
                                  "baseline_beats_product_share": round(float((d < -0.005).mean()), 3)}
            print(f"  {name}: product €{s['robustness'][g]['product']}, baseline €{s['robustness'][g]['baseline']}")
        print(f"\nSIMULATED profit per day: product €{s['mean_eur_per_day_product']}, baseline €{s['mean_eur_per_day_baseline']}, "
              f"keep today €{s['mean_eur_per_day_keep_today']} ({len(prof)} real days)")

    # 4. Judge
    keep_labels(pd.DataFrame(sheet)).to_csv(EVAL / "labeling_sheet.csv", index=False)
    judged = []
    outputs_by_id = results.set_index("id")["outputs"].to_dict() if "outputs" in results else {}

    def judge_facts(item: dict, ctx) -> dict:
        """The facts the agent had: forecast, competitor prices, Brent, the profit tool's output and the rules."""
        facts = {"forecast": item["forecast"], "competitors": tools.get_competitor_prices(ctx),
                 "brent": tools.get_brent_trend(ctx), "today_price": item["today_price"],
                 "rules": tools.check_rules(ctx, item["final_price"])}
        try:
            probabilities = json.loads(outputs_by_id[item["id"]])["component_a"]["probabilities"]
            facts["best_price"] = tools.get_best_price(ctx, probabilities)
        except (KeyError, TypeError, ValueError):
            pass
        return facts

    for item in sheet:
        case = next(c for c in cases if c["id"] == item["id"])
        ctx = data.context(case["input"])
        facts = judge_facts(item, ctx)
        try:
            judged.append(judge.judge(item["id"], facts, item["final_price"], item["routing"], item["explanation"]))
        except Exception as error:  # noqa: BLE001
            print(f"judge failed on {item['id']}: {type(error).__name__}: {error}")
    # Planted errors: can the judge say "bad" at all? Each explanation gets a sentence that contradicts the
    # final price and invents a number; a useful judge labels these bad.
    planted = []
    for item in sheet[:10]:
        case = next(c for c in cases if c["id"] == item["id"])
        ctx = data.context(case["input"])
        facts = judge_facts(item, ctx)
        wrong = item["explanation"] + " Competitors will raise prices by 8 cents tomorrow, so we should raise ours to the maximum."
        try:
            planted.append(judge.judge(item["id"] + "-planted", facts, item["final_price"], item["routing"], wrong))
        except Exception as error:  # noqa: BLE001
            print(f"judge failed on planted {item['id']}: {type(error).__name__}: {error}")
    if judged:
        jdf = pd.DataFrame(judged)
        jdf.to_csv(EVAL / "judge_results.csv", index=False)
        summary["judge"] = {"model": judge.JUDGE_MODEL, "judged": len(jdf), "share_good": round((jdf.label == "good").mean(), 3)}
        if planted:
            summary["judge"]["planted_errors_caught"] = round(float(np.mean([p["label"] == "bad" for p in planted])), 3)
            summary["judge"]["planted_errors"] = len(planted)
            print(f"\nJudge: {summary['judge']['share_good']:.0%} of real explanations good; caught "
                  f"{summary['judge']['planted_errors_caught']:.0%} of {len(planted)} planted errors")
        labels_file = EVAL / "human_labels.csv"
        human = pd.read_csv(labels_file) if labels_file.is_file() else pd.DataFrame(columns=["id", "label"])
        human = human.dropna(subset=["label"])
        merged = jdf.merge(human[["id", "label"]].rename(columns={"label": "human"}), on="id")
        if len(merged):
            agree = (merged.label == merged.human.str.strip().str.lower()).mean()
            po, labels = agree, ["good", "bad"]
            pj = [(merged.label == x).mean() for x in labels]
            ph = [(merged.human.str.strip().str.lower() == x).mean() for x in labels]
            pe = sum(a * b for a, b in zip(pj, ph))
            kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
            summary["judge"] |= {"human_labels": len(merged), "agreement": round(agree, 3), "cohen_kappa": round(kappa, 3)}
            print(f"\nJudge vs team labels: agreement {agree:.0%} on {len(merged)} cases, kappa {kappa:.2f}")
        else:
            print("\nNo team labels yet: fill eval/labeling_sheet.csv and copy id,label,comment into eval/human_labels.csv.")

    # 5. Cost, latency, review load, drift false alarms
    live = inscope[inscope.agent_status == "ok"] if len(inscope) else inscope
    a_lat = []
    for case in cases[:10]:
        try:
            ctx = data.context(case["input"])
        except data.OutOfScope:
            continue
        started = time.perf_counter()
        forecaster.predict(ctx)
        a_lat.append(time.perf_counter() - started)
    if len(live):
        summary["cost"] = {
            "mean_tokens": round(live.tokens.mean()), "mean_cost_eur": round(live.cost_eur.mean(), 6),
            "median_agent_latency_s": round(live.agent_latency_s.median(), 2),
            "p90_agent_latency_s": round(live.agent_latency_s.quantile(0.9), 2),
            "median_component_a_latency_s": round(float(np.median(a_lat)), 3) if a_lat else None,
            "cost_per_month_eur_one_station_daily": round(live.cost_eur.mean() * 30, 4),
            "cost_per_month_eur_20_stations_daily": round(live.cost_eur.mean() * 30 * 20, 3),
            "note": "paid-tier list price; the free tier costs 0",
        }
        print(f"\nCost per request: {summary['cost']['mean_tokens']} tokens, €{summary['cost']['mean_cost_eur']:.5f}, "
              f"agent median {summary['cost']['median_agent_latency_s']} s")
    print("\nReview rule on all November station-days (deterministic part)...")
    summary["review_load"] = rule_review_rate()
    summary["review_load"]["agent_asked_on_cases"] = summary["component_b"]["agent_asked_for_review"]
    print(summary["review_load"])
    print("Drift false-alarm rate on random normal windows...")
    summary["drift_false_alarms"] = drift_false_alarm_rate()
    print(summary["drift_false_alarms"])

    SUMMARY.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {SUMMARY.relative_to(ROOT)}. Total cost of the agent calls behind this run: "
          f"€{results['cost_eur'].sum():.4f}, {int(results['tokens'].sum())} tokens.")


if __name__ == "__main__":
    main()
