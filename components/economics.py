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
MAX_DAILY_CHANGE_EUR = 0.03   # at most ±3 cents per day

# --- Simulated demand ------------------------------------------------------------------------------
BASE_LITRES_PER_DAY = 5000    # a central-Madrid station priced exactly at its competitors' mean
# Each cent above the competitors' mean loses 3% of volume (and each cent below gains 3%).
# Calibration: with profit = margin x exp(-k x gap), the best margin is 1 / (1.21 k) per litre before tax.
# k = 3 per cent gives 0.275 €/l, close to the competitors' mean pre-tax margin over Brent-based cost
# in our data (about 0.29 €/l), i.e. we assume the local market is roughly in equilibrium.
VOLUME_LOSS_PER_CENT = 0.03
MAX_VOLUME_MULTIPLE = 1.5     # cap: undercutting cannot more than 1.5x volume


def unit_cost(brent_eur_l: float) -> float:
    """Pre-tax cost of one litre."""
    return brent_eur_l + REFINING_LOGISTICS_EUR_L


def price_floor(brent_eur_l: float) -> float:
    """Lowest allowed pump price (tax included): cost + minimum margin, plus fuel tax, plus VAT."""
    return round((unit_cost(brent_eur_l) + MIN_MARGIN_EUR_L + FUEL_TAX_EUR_L) * (1 + VAT), 3)


def margin_per_litre(price: float, brent_eur_l: float) -> float:
    """Pre-tax gross margin of one litre sold at `price` (pump price, tax included)."""
    return price / (1 + VAT) - FUEL_TAX_EUR_L - unit_cost(brent_eur_l)


def simulated_litres(price: float, competitor_mean: float) -> float:
    """SIMULATED daily volume: falls exponentially as the price goes above the competitors' mean."""
    cents_above = (price - competitor_mean) * 100
    multiple = math.exp(-VOLUME_LOSS_PER_CENT * cents_above)
    return BASE_LITRES_PER_DAY * min(multiple, MAX_VOLUME_MULTIPLE)


def simulated_profit(price: float, competitor_mean: float, brent_eur_l: float) -> float:
    """SIMULATED gross profit of one day, in euros."""
    return margin_per_litre(price, brent_eur_l) * simulated_litres(price, competitor_mean)
