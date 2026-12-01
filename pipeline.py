"""
The product: component A (tabular ML forecast) feeds component B (LLM agent with tools).

    input "4500 2026-11-12"  (station id + today's date; JSON for what-if shocks, see components/data.py)
      -> A: will the 5 nearest competitors' mean price go up / flat / down tomorrow? (+ probability)
      -> B: Gemini agent checks competitor prices, Brent and the rules with tools, and returns
            tomorrow's price, a routing (auto / send_to_manager) and an explanation
      -> guardrails: the price is forced inside the rules, and the review rule below decides `review`

`run()` returns exactly the dict app.py, evaluate.py, main.py and check.py read:

    run(raw_input) -> {
        "input_summary": str,          # station, date and shocks: no personal data
        "features": {name: number},    # what the drift check watches
        "outputs": {component: ...},   # each component's output, JSON-serialisable
        "versions": {component: str},  # model and prompt versions
        "review": bool,                # does this case go to the manager?
        "tokens": int,                 # tokens spent on this request
        "cost_eur": float,             # cost of this request in euros (paid-tier list price)
    }

`live=True` (the app) always calls Gemini. `live=False` (evaluation, reference set, drift demo, the
default for main.py) reuses cached agent answers from cache/agent_cache.json when they exist.
"""

from components import agent, data, forecaster, tools

# --- The review rule (justified in REPORT.md) ---------------------------------------------
# Send to the manager when ANY of these holds:
REVIEW_BELOW_CONFIDENCE = 0.50   # component A is unsure: test accuracy is 45-47% below 0.5 vs 61-91% above
BRENT_SHOCK_3D = 0.10            # Brent moved more than 10% in 3 days (about the 90th percentile of the year)
# ... or the agent's price broke a rule, or the agent itself asked for review, or the agent was unavailable.

# The input features the drift check watches (plus component A's confidence).
DRIFT_FEATURES = ["brent_chg_3d", "area_chg_1d", "own_chg_1d", "gap_comp_mean"]


def drift_features(feats: dict, forecast: dict) -> dict:
    """The `features` the drift check watches (rounded, so equal prices compare equal)."""
    return {k: round(feats[k], 5) for k in DRIFT_FEATURES} | {"confidence": forecast["confidence"]}


def versions(style: str = "plain") -> dict:
    return {"component_a": forecaster.version(), "component_b": agent.version(style)}


def review_reasons(forecast: dict, feats: dict, b: dict, rule_check: dict) -> list[str]:
    reasons = []
    if forecast["confidence"] < REVIEW_BELOW_CONFIDENCE:
        reasons.append(f"forecast confidence {forecast['confidence']:.1%} < {REVIEW_BELOW_CONFIDENCE:.1%}")
    if abs(feats["brent_chg_3d"]) > BRENT_SHOCK_3D:
        reasons.append(f"Brent moved {feats['brent_chg_3d']:+.1%} in 3 days")
    if not rule_check["ok"]:
        reasons.append("agent's price broke a rule: " + "; ".join(rule_check["violations"]))
    if b["status"] != "ok":
        reasons.append("AI assistant unavailable (fallback price)")
    elif b["agent_routing"] == "send_to_manager":
        reasons.append("the agent asked for review")
    return reasons


def out_of_scope(raw_input: str, reason: str) -> dict:
    return {
        "input_summary": f"out of scope: {str(raw_input)[:80]}",
        "features": {},
        "outputs": {
            "component_a": {"status": "out_of_scope"},
            "component_b": {"status": "refused", "routing": "refused", "explanation": f"I can't help with this input. {reason}"},
        },
        "versions": versions(),
        "review": False,
        "tokens": 0,
        "cost_eur": 0.0,
    }


def run(raw_input: str, live: bool = False, style: str = "plain") -> dict:
    try:
        ctx = data.context(raw_input)
    except data.OutOfScope as error:
        return out_of_scope(raw_input, str(error))

    forecast = forecaster.predict(ctx)
    feats = forecast.pop("_features")
    b = agent.recommend(ctx, forecast, raw_input, style=style, use_cache=not live,
                        forecaster_version=forecaster.version())

    # Guardrail: whatever the agent says, the price that leaves the product respects the rules.
    rule_check = tools.check_rules(ctx, b["recommended_price"])
    final_price = b["recommended_price"] if rule_check["ok"] else tools.clip_to_rules(ctx, b["recommended_price"])
    reasons = review_reasons(forecast, feats, b, rule_check)
    today_price = float(ctx.prices.loc[ctx.date, ctx.station_id])

    shocks = f", shocks {ctx.shocks}" if ctx.shocks else ""
    return {
        "input_summary": f"station {ctx.station_id} ({ctx.brand}), {ctx.date:%Y-%m-%d}{shocks}",
        "features": drift_features(feats, forecast),
        "outputs": {
            "component_a": forecast,
            "component_b": b | {
                "today_price": round(today_price, 3),
                "final_price": final_price,
                "price_change_cents": round((final_price - today_price) * 100, 1),
                "routing": "send_to_manager" if reasons else "auto",
                "review_reasons": reasons,
            },
        },
        "versions": versions(style),
        "review": bool(reasons),
        "tokens": int(b["tokens"]),
        "cost_eur": float(b["cost_eur"]),
    }
