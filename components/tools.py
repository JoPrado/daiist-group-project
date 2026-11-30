"""
The agent's tools: plain Python functions over our data, bound to one request's context.

Each tool returns a small JSON-serialisable dict. The agent sees them through Gemini function
calling (components/agent.py); they are also what the deterministic fallback uses.
"""

import pandas as pd

from components import data, economics


def _r(x: float, n: int = 3) -> float:
    return round(float(x), n)


def get_competitor_prices(ctx: data.Context) -> dict:
    """Today's Gasolina 95 price of the station and its 5 nearest competitors, and their recent changes."""
    p = ctx.prices
    today, d1, d7 = ctx.date, ctx.date - pd.Timedelta(days=1), ctx.date - pd.Timedelta(days=7)
    stations = data.stations()
    competitors = []
    for sid in ctx.competitors:
        competitors.append({
            "station_id": sid,
            "brand": str(stations.loc[sid, "brand"]),
            "price_today": _r(p.loc[today, sid]),
            "change_1d": _r(p.loc[today, sid] - p.loc[d1, sid]),
            "change_7d": _r(p.loc[today, sid] - p.loc[d7, sid]),
        })
    comp_today = p.loc[today, ctx.competitors]
    own = p[ctx.station_id]
    gap_30d = (own - p[ctx.competitors].mean(axis=1)).loc[today - pd.Timedelta(days=30): today]
    return {
        "date": f"{today:%Y-%m-%d}",
        "own_station": {"station_id": ctx.station_id, "brand": ctx.brand, "price_today": _r(own.loc[today]),
                        "change_1d": _r(own.loc[today] - own.loc[d1])},
        "competitors": competitors,
        "competitor_mean_today": _r(comp_today.mean(), 4),
        "competitor_min_today": _r(comp_today.min()),
        "own_usual_gap_to_competitor_mean_30d": _r(gap_30d.median(), 4),
        "area_mean_today_20_stations": _r(p.loc[today].mean(), 4),
    }


def get_brent_trend(ctx: data.Context) -> dict:
    """Brent crude: latest price in USD/bbl and EUR/litre, its change over 3 and 7 days, and the cost it implies."""
    m = ctx.market["brent_eur_l"].loc[: ctx.date - pd.Timedelta(days=1)]  # yesterday's close is the latest known
    usd = ctx.market["brent_usd"].loc[: ctx.date - pd.Timedelta(days=1)]
    latest = float(m.iloc[-1])
    return {
        "brent_usd_per_barrel": _r(usd.iloc[-1], 2),
        "brent_eur_per_litre": _r(latest, 4),
        "change_3d_pct": _r(100 * (latest / m.iloc[-4] - 1), 2),
        "change_7d_pct": _r(100 * (latest / m.iloc[-8] - 1), 2),
        "change_30d_pct": _r(100 * (latest / m.iloc[-31] - 1), 2),
        "unit_cost_eur_l_before_tax": _r(economics.unit_cost(latest), 4),
        "price_floor_eur_l": economics.price_floor(latest),
        "note": "Pump prices usually follow Brent with a lag of days to weeks.",
    }


def check_rules(ctx: data.Context, proposed_price: float) -> dict:
    """Does a proposed price for tomorrow respect the station's rules (cost floor, max ±5 cents a day)?"""
    today_price = float(ctx.prices.loc[ctx.date, ctx.station_id])
    brent = float(ctx.market["brent_eur_l"].loc[: ctx.date - pd.Timedelta(days=1)].iloc[-1])
    floor = economics.price_floor(brent)
    low, high = today_price - economics.MAX_DAILY_CHANGE_EUR, today_price + economics.MAX_DAILY_CHANGE_EUR
    violations = []
    if proposed_price < floor - 1e-9:
        violations.append(f"below the cost floor of {floor:.3f} €/l")
    if proposed_price < low - 1e-9 or proposed_price > high + 1e-9:
        violations.append(f"changes the price by more than ±{economics.MAX_DAILY_CHANGE_EUR * 100:.0f} cents (allowed {low:.3f}-{high:.3f})")
    return {
        "proposed_price": _r(proposed_price),
        "ok": not violations,
        "violations": violations,
        "allowed_range": [_r(max(low, floor)), _r(high)],
        "floor_unreachable_within_daily_limit": floor > high,
        "pre_tax_margin_eur_l": _r(economics.margin_per_litre(proposed_price, brent), 4),
    }


def clip_to_rules(ctx: data.Context, price: float) -> float:
    """The closest price to `price` that respects the rules (the daily limit wins if the floor is out of reach)."""
    low, high = check_rules(ctx, price)["allowed_range"]
    return round(min(max(price, low), high), 3) if low <= high else round(high, 3)


EXPECTED_MOVE_PER_CLASS_EUR = 0.015  # a typical competitor move is about 1.5 cents


def get_best_price(ctx: data.Context, probabilities: dict) -> dict:
    """The most profitable price for tomorrow within the rules, given the forecast (SIMULATED demand model).

    Competitors' prices tomorrow are assumed to be today's prices plus the forecast's expected move,
    1.5 c x (P(up) - P(down)). Every price in the allowed range (in steps of 0.1 c) is scored with the
    simulated profit in components/economics.py (fixed cost, 5,000-litre cluster pool, logit split), and the
    best one is returned. Its value depends on that demand model: see REPORT.md, robustness check.
    """
    expected_move = EXPECTED_MOVE_PER_CLASS_EUR * (probabilities.get("up", 0) - probabilities.get("down", 0))
    comp_expected = [float(x) + expected_move for x in ctx.prices.loc[ctx.date, ctx.competitors]]
    today_price = float(ctx.prices.loc[ctx.date, ctx.station_id])
    low, high = check_rules(ctx, today_price)["allowed_range"]
    if low > high:
        low = high
    steps = int(round((high - low) / 0.001))
    grid = [round(low + i * 0.001, 3) for i in range(steps + 1)]
    best = max(grid, key=lambda x: economics.simulated_profit(x, comp_expected))

    def scored(x: float) -> dict:
        return {"price": _r(x), "litres": round(economics.simulated_litres(x, comp_expected)),
                "margin_eur_l": _r(economics.simulated_margin(x), 4),
                "profit_eur": _r(economics.simulated_profit(x, comp_expected), 2)}

    return {
        "expected_competitor_move_eur": _r(expected_move, 4),
        "expected_competitor_mean_tomorrow": _r(sum(comp_expected) / len(comp_expected), 4),
        "best_price": scored(best),
        "if_price_unchanged": scored(today_price),
        "note": "SIMULATED: assumes competitors move as forecast and drivers split a 5,000-litre pool by price.",
    }
