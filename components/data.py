"""
The data every component reads, and the request context built from one input.

An input (App tab, eval/*.csv, /run) is text in one of two forms:

    "4500 2026-11-12"                                     station id and date
    {"station": "4500", "date": "2026-11-12",             the same, as JSON, with optional
     "brent_shock": 0.20, "price_bump": 0.10}             what-if shocks (used by the drift demo)

- brent_shock: Brent rises by this share over the 3 days before `date` (0.20 = +20%).
- price_bump:  every station's price jumps by this many euros/litre on `date`.

The date is "today": the day the manager decides tomorrow's price, with the prices
of today and earlier known.
"""

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class OutOfScope(ValueError):
    """The input is not something the product can answer."""


@lru_cache(maxsize=1)
def stations() -> pd.DataFrame:
    return pd.read_csv(DATA / "stations.csv", dtype={"station_id": str, "postcode": str}).set_index("station_id")


@lru_cache(maxsize=1)
def prices() -> pd.DataFrame:
    return pd.read_csv(DATA / "prices.csv", index_col=0, parse_dates=True)


@lru_cache(maxsize=1)
def market() -> pd.DataFrame:
    return pd.read_csv(DATA / "market.csv", index_col=0, parse_dates=True)


def competitors_of(station_id: str) -> list[str]:
    return stations().loc[station_id, "competitors"].split()


@dataclass
class Context:
    """One request: which station, which day, and the data as this request sees it (shocks applied)."""

    station_id: str
    date: pd.Timestamp
    prices: pd.DataFrame          # history up to and including `date`
    market: pd.DataFrame          # history up to and including `date` (+ tomorrow's calendar)
    shocks: dict = field(default_factory=dict)

    @property
    def competitors(self) -> list[str]:
        return competitors_of(self.station_id)

    @property
    def brand(self) -> str:
        return str(stations().loc[self.station_id, "brand"])


MIN_HISTORY_DAYS = 8  # the features look back 7 days


def parse(raw_input: str) -> tuple[str, pd.Timestamp, dict]:
    """(station_id, date, shocks) from an input, or OutOfScope with the reason."""
    text = str(raw_input).strip()
    shocks: dict = {}
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as error:
            raise OutOfScope(f"Could not read the JSON input: {error}") from error
        station, day = str(obj.get("station", "")).strip(), str(obj.get("date", "")).strip()
        shocks = {k: float(obj[k]) for k in ("brent_shock", "price_bump") if k in obj}
        if obj.get("fuel") and str(obj["fuel"]).lower() not in ("gasolina 95", "g95", "gasolina95"):
            raise OutOfScope(f"Only Gasolina 95 is covered, not {obj['fuel']}.")
    else:
        parts = text.replace(",", " ").split()
        if len(parts) != 2:
            raise OutOfScope("Expected a station id and a date, e.g. `4500 2026-11-12`.")
        station, day = parts
    if station not in stations().index:
        raise OutOfScope(f"Station {station!r} is not one of the {len(stations())} stations covered (central Madrid, inside the M-30).")
    try:
        date = pd.Timestamp(day).normalize()
    except (ValueError, TypeError) as error:
        raise OutOfScope(f"Could not read the date {day!r}; use YYYY-MM-DD.") from error
    first, last = prices().index.min() + pd.Timedelta(days=MIN_HISTORY_DAYS), prices().index.max()
    if not first <= date <= last:
        raise OutOfScope(f"No price data for {date:%Y-%m-%d}: the data covers {first:%Y-%m-%d} to {last:%Y-%m-%d}.")
    return station, date, shocks


def context(raw_input: str) -> Context:
    station, date, shocks = parse(raw_input)
    p = prices().loc[:date].copy()
    m = market().loc[: date + pd.Timedelta(days=1)].copy()
    if bump := shocks.get("price_bump"):
        p.loc[date] = p.loc[date] + bump
    if shock := shocks.get("brent_shock"):
        # Brent climbs linearly over the 3 days before `date` and stays there.
        ramp = pd.Series(0.0, index=m.index)
        for k, share in ((3, 1 / 3), (2, 2 / 3), (1, 1.0), (0, 1.0), (-1, 1.0)):
            day = date - pd.Timedelta(days=k)
            if day in ramp.index:
                ramp[day] = share * shock
        for column in ("brent_usd", "brent_eur_l"):
            m[column] = m[column] * (1 + ramp)
    return Context(station, date, p, m, shocks)
