"""
The business assumptions: cost, taxes, pricing rules and the simulated demand.

Everything here is an ASSUMPTION of the team, stated in REPORT.md. Volumes are not public,
so every volume, margin-in-euros and value figure computed from them is SIMULATED.
"""

import math

# --- Taxes (Spain, Gasolina 95) --------------------------------------------------------
VAT = 0.21                    # IVA
FUEL_TAX_EUR_L = 0.47269      # Impuesto sobre Hidrocarburos, "demás gasolinas sin plomo" (400.69 + 72 €/1000 L)

# --- Cost: the team chose a Brent-based cost ----------------------------------------------
# Product cost per litre before tax = Brent in EUR/litre + a fixed spread for refining,
# biofuel blending, logistics and storage.
REFINING_LOGISTICS_EUR_L = 0.12
MIN_MARGIN_EUR_L = 0.03       # the station never sells below cost + this (pre-tax, per litre)

# --- Pricing rules the agent must respect ------------------------------------------------------
MAX_DAILY_CHANGE_EUR = 0.05   # at most ±5 cents per day (about 99 % of real daily moves since 2024 are within this)

# --- Simulated demand and profit (evaluation only) ----------------------------------------------
# The rules above (cost floor, ±5 c a day) are what the agent and the guardrails use; they follow Brent.
# The SIMULATED profit below is a deliberately simple model used only to compare pricing policies:
#
# 1. One fixed cost per litre, the same for every station and every day:
#    the mean Brent price Jan-Sep 2026 (€0.506/l, data/market.csv) + an operating cost of €0.112/l.
#    The operating cost is set so that, at our 20 stations' mean pump price over Jan-Sep 2026, the pre-tax
#    margin equals €0.29/l, the typical gross margin on Gasolina 95 reported by the CNMC
#    (Boletín de distribución de carburantes, 2025: 27-31 c€/l a month in Península y Baleares).
# 2. A station and its 5 nearest competitors (a cluster) share 5,000 litres a day.
#    Each station's share follows a logit: exp(-beta * price) / sum over the 6 stations.
#    beta = 3.4 per euro: pricing 1 c above the other 5 loses about 3 % of the station's customers. It is the
#    value at which a €0.29/l margin is profit-maximising for 6 identical stations: 1 / (1.21 * 0.29 * 5/6).
REFERENCE_MARGIN_EUR_L = 0.29
FIXED_COST_EUR_L = 0.506 + 0.112      # mean Brent Jan-Sep 2026 + operating cost
CLUSTER_SIZE = 6
CLUSTER_LITRES_PER_DAY = 5000
PRICE_SENSITIVITY_PER_EUR = 3.4


def unit_cost(brent_eur_l: float) -> float:
    """Pre-tax cost of one litre, following Brent (used by the pricing rules)."""
    return brent_eur_l + REFINING_LOGISTICS_EUR_L


def price_floor(brent_eur_l: float) -> float:
    """Lowest allowed pump price (tax included): cost + minimum margin, plus fuel tax, plus VAT."""
    return round((unit_cost(brent_eur_l) + MIN_MARGIN_EUR_L + FUEL_TAX_EUR_L) * (1 + VAT), 3)


def margin_per_litre(price: float, brent_eur_l: float) -> float:
    """Pre-tax gross margin of one litre sold at `price` over the Brent-based cost (used by the rules)."""
    return price / (1 + VAT) - FUEL_TAX_EUR_L - unit_cost(brent_eur_l)


def simulated_margin(price: float) -> float:
    """SIMULATED pre-tax margin of one litre over the fixed cost."""
    return price / (1 + VAT) - FUEL_TAX_EUR_L - FIXED_COST_EUR_L


def simulated_litres(price: float, competitor_prices) -> float:
    """SIMULATED daily litres: the station's logit share of its cluster's 5,000 litres."""
    own = math.exp(-PRICE_SENSITIVITY_PER_EUR * price)
    others = sum(math.exp(-PRICE_SENSITIVITY_PER_EUR * float(c)) for c in competitor_prices)
    return CLUSTER_LITRES_PER_DAY * own / (own + others)


def simulated_profit(price: float, competitor_prices) -> float:
    """SIMULATED gross profit of one day, in euros."""
    return simulated_margin(price) * simulated_litres(price, competitor_prices)


# --- Robustness check: two other demand models, used ONLY to grade prices -------------------------
# get_best_price chooses prices with the logit model above, so grading it with the same model would be
# circular. These two models were fixed before we looked at their results, and nothing chooses prices with them.
# Each station sells 5,000 / 6 litres a day at its reference price.
#   G1, "drivers compare with the average": reference = competitors' mean; -3 % per cent above, +3 % per cent below
#       (capped at 1.5x).
#   G2, "drivers look for the cheapest": reference = the cheapest competitor; -5 % per cent above it, only +1 % per
#       cent below it (capped at 1.5x).
GRADER_LITRES = CLUSTER_LITRES_PER_DAY / CLUSTER_SIZE


def profit_g1(price: float, competitor_prices) -> float:
    comps = [float(c) for c in competitor_prices]
    cents_above = (price - sum(comps) / len(comps)) * 100
    return simulated_margin(price) * GRADER_LITRES * min(math.exp(-0.03 * cents_above), 1.5)


def profit_g2(price: float, competitor_prices) -> float:
    cents_above = (price - min(float(c) for c in competitor_prices)) * 100
    multiple = math.exp(-0.05 * cents_above) if cents_above > 0 else min(1 + 0.01 * -cents_above, 1.5)
    return simulated_margin(price) * GRADER_LITRES * multiple
