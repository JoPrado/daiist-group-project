"""
Features of one station on one day, and the target, computed the same way for training and for the app.

One row = one station on one day d ("today"). Everything uses prices up to d and Brent up to d-1
(Brent's close of day d is not known when the manager decides in the morning).

Target: how the mean price of the station's 5 nearest competitors moves from d to d+1:
"up" (> +THRESHOLD), "down" (< -THRESHOLD), or "flat".
"""

import numpy as np
import pandas as pd

from components import data, economics

THRESHOLD_EUR = 0.005  # half a cent
CLASSES = ["down", "flat", "up"]
BRANDS = ["REPSOL", "CEPSA/MOEVE", "SHELL", "BP", "LOW_COST/OTHER"]

FEATURES = [
    "price", "own_chg_1d", "own_chg_3d", "own_chg_7d",
    "comp_chg_1d", "comp_chg_3d", "comp_chg_7d",
    "gap_comp_mean", "gap_cheapest", "gap_area_avg", "area_chg_1d",
    "brent_chg_1d", "brent_chg_3d", "brent_chg_7d", "brent_chg_14d", "comp_chg_14d",
    "spread_over_brent", "spread_dev_28d",
    "n_comp_up_1d", "n_comp_down_1d", "n_area_up_1d", "n_area_down_1d", "days_since_own_change",
    "dow", "holiday_tomorrow", "weekend_tomorrow",
] + [f"brand_{b}" for b in BRANDS]


def station_features(prices: pd.DataFrame, market: pd.DataFrame, station_id: str) -> pd.DataFrame:
    """All feature rows of one station, indexed by date (the first 7 days are NaN)."""
    competitors = data.competitors_of(station_id)
    own = prices[station_id]
    comp = prices[competitors].mean(axis=1)
    cheapest = prices[competitors].min(axis=1)
    area = prices.mean(axis=1)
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
    # How far the competitors' price is above Brent-based cost: high -> room to fall, low -> pressure to rise.
    spread = comp / (1 + economics.VAT) - economics.FUEL_TAX_EUR_L - brent
    f["spread_over_brent"] = spread
    f["spread_dev_28d"] = spread - spread.rolling(28, min_periods=7).mean()
    # How many stations moved today (a move often spreads to the rest over the next days).
    comp_diff, area_diff = prices[competitors].diff(), prices.diff()
    f["n_comp_up_1d"] = (comp_diff > 1e-4).sum(axis=1)
    f["n_comp_down_1d"] = (comp_diff < -1e-4).sum(axis=1)
    f["n_area_up_1d"] = (area_diff > 1e-4).sum(axis=1)
    f["n_area_down_1d"] = (area_diff < -1e-4).sum(axis=1)
    changed = own.diff().abs() > 1e-4
    f["days_since_own_change"] = changed.groupby(changed.cumsum()).cumcount()
    f["dow"] = prices.index.dayofweek
    f["holiday_tomorrow"] = tomorrow["holiday"].to_numpy()
    f["weekend_tomorrow"] = ((prices.index.dayofweek + 1) % 7 >= 5).astype(int)
    group = data.stations().loc[station_id, "brand_group"]
    for b in BRANDS:
        f[f"brand_{b}"] = int(group == b)
    return f[FEATURES]


def target(prices: pd.DataFrame, station_id: str) -> pd.Series:
    """Tomorrow's move of the competitors' mean price, as a class label (NaN on the last day)."""
    comp = prices[data.competitors_of(station_id)].mean(axis=1)
    move = comp.shift(-1) - comp
    label = np.select([move > THRESHOLD_EUR, move < -THRESHOLD_EUR], ["up", "down"], "flat")
    return pd.Series(np.where(move.isna(), None, label), index=prices.index, name="target")


MAX_STALE_DAYS = 3  # training skips rows whose prices were carried forward longer than this (station closed)


def training_table() -> pd.DataFrame:
    """Every station-day with features and target (rows with missing values or stale prices dropped)."""
    prices, market = data.prices(), data.market()
    stale_file = data.DATA / "stale_days.csv"
    stale = pd.read_csv(stale_file, index_col=0, parse_dates=True) if stale_file.is_file() else None
    frames = []
    for sid in data.stations().index:
        f = station_features(prices, market, sid)
        f["target"] = target(prices, sid)
        f["comp_move"] = prices[data.competitors_of(sid)].mean(axis=1).diff().shift(-1)
        f["station_id"] = sid
        if stale is not None:  # today's and tomorrow's prices of the station and its competitors must be real
            involved = stale[[sid] + data.competitors_of(sid)].reindex(prices.index)
            f = f[np.maximum(involved.max(axis=1), involved.shift(-1).max(axis=1)) <= MAX_STALE_DAYS]
        frames.append(f)
    table = pd.concat(frames).dropna(subset=FEATURES + ["target"])
    table.index.name = "date"
    return table.reset_index()


def for_context(ctx: data.Context) -> dict[str, float]:
    """The feature row of one request."""
    row = station_features(ctx.prices, ctx.market, ctx.station_id).loc[ctx.date]
    return {k: float(v) for k, v in row.items()}
