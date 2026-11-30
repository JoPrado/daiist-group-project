"""
Clean the raw downloads into the files the app uses. `uv run python scripts/build_dataset.py`

    data/raw/*  ->  data/stations.csv   the 20 stations (inside the M-30, closest to Sol) and their 5 nearest competitors
                    data/prices.csv     daily Gasolina 95 E5 price of those 20 stations (wide: one column per station)
                    data/market.csv     daily Brent in USD/bbl and EUR/litre, and the Madrid holiday calendar
                    data/stale_days.csv days since each station's price was last actually observed (0 = observed
                                        that day); training drops rows built on prices carried forward too long

Prices cover everything in data/raw/ (Jan 2024 on). The 20 stations are chosen on the period since
STATION_SELECTION_START only, so the set does not depend on how far back the history goes.

Run scripts/fetch_data.py first if data/raw/ is missing. Both outputs are committed.
"""

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, DATA = ROOT / "data" / "raw", ROOT / "data"

N_STATIONS = 20
STATION_SELECTION_START = "2025-11-01"  # the 20 must have a near-complete history from here on
N_COMPETITORS = 5
SOL = (40.4168, -3.7038)  # Puerta del Sol, the centre we measure distance from
LITRES_PER_BARREL = 158.987

# The M-30 ring road, approximated by 17 points on its route (clockwise from the Nudo Norte).
# A station is "inside the M-30" when it is inside this polygon.
M30 = [(40.4760, -3.6880), (40.4790, -3.7000), (40.4720, -3.7180), (40.4600, -3.7420), (40.4450, -3.7300),
       (40.4320, -3.7250), (40.4145, -3.7225), (40.4000, -3.7200), (40.3925, -3.7165), (40.3840, -3.6950),
       (40.3880, -3.6780), (40.3960, -3.6650), (40.4120, -3.6600), (40.4250, -3.6600), (40.4385, -3.6625),
       (40.4550, -3.6680), (40.4660, -3.6730)]


def inside(lat: float, lon: float, polygon=M30) -> bool:
    """Ray casting point-in-polygon."""
    result, j = False, len(polygon) - 1
    for i, (yi, xi) in enumerate(polygon):
        yj, xj = polygon[j]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi) + xi:
            result = not result
        j = i
    return result


def km(lat1, lon1, lat2, lon2):
    """Distance in km (equirectangular approximation, fine at city scale)."""
    return np.hypot((np.asarray(lat1) - lat2) * 111.2, (np.asarray(lon1) - lon2) * 111.2 * np.cos(np.radians(40.42)))


def brand_group(brand: str) -> str:
    b = brand.upper()
    for group in ("REPSOL", "CEPSA", "MOEVE", "SHELL", "BP", "GALP"):
        if group in b:
            return "CEPSA/MOEVE" if group in ("CEPSA", "MOEVE") else group
    return "LOW_COST/OTHER"


def build_stations(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw[raw["date"] >= STATION_SELECTION_START]
    days = raw["date"].nunique()
    st = raw.groupby("station_id").agg(
        brand=("brand", "last"), address=("address", "last"), postcode=("postcode", "last"),
        lat=("lat", "median"), lon=("lon", "median"), days=("date", "nunique"),
    ).reset_index()
    st = st[[inside(a, b) for a, b in zip(st.lat, st.lon)]]
    st = st[st.days >= days - 5]  # nearly complete price history
    st["km_to_sol"] = km(st.lat, st.lon, *SOL).round(2)
    st = st.sort_values(["km_to_sol", "station_id"]).head(N_STATIONS).reset_index(drop=True)
    st["brand_group"] = st.brand.map(brand_group)
    competitors = []
    for row in st.itertuples():
        d = km(st.lat, st.lon, row.lat, row.lon)
        order = [st.station_id[i] for i in np.argsort(d) if st.station_id[i] != row.station_id]
        competitors.append(" ".join(order[:N_COMPETITORS]))
    st["competitors"] = competitors
    return st.drop(columns="days")


def build_market(dates: pd.DatetimeIndex) -> pd.DataFrame:
    brent = pd.read_csv(RAW / "brent_usd.csv", parse_dates=[0], index_col=0, na_values=".").iloc[:, 0]
    fx = pd.read_csv(RAW / "usd_per_eur.csv", parse_dates=[0], index_col=0, na_values=".").iloc[:, 0]
    calendar = pd.date_range(min(brent.index.min(), dates.min()), dates.max() + pd.Timedelta(days=1), freq="D")
    m = pd.DataFrame(index=calendar)
    # Markets are closed at weekends and on holidays: carry the last known value forward.
    m["brent_usd"] = brent.reindex(calendar).ffill()
    m["usd_per_eur"] = fx.reindex(calendar).ffill()
    m["brent_eur_l"] = m.brent_usd / m.usd_per_eur / LITRES_PER_BARREL
    years = range(calendar.min().year, calendar.max().year + 1)
    madrid = holidays.Spain(subdiv="MD", years=years)
    m["holiday"] = [int(d in madrid) for d in calendar.date]
    m.index.name = "date"
    return m.loc[dates.min(): dates.max() + pd.Timedelta(days=1)].round(5)


def main() -> None:
    raw = pd.read_csv(RAW / "madrid_g95_daily.csv.gz", dtype={"station_id": str, "postcode": str})
    stations = build_stations(raw)
    prices = (raw[raw.station_id.isin(stations.station_id)]
              .pivot_table(index="date", columns="station_id", values="price", aggfunc="last"))
    prices.index = pd.to_datetime(prices.index)
    observed = prices.asfreq("D")[list(stations.station_id)]
    seen = observed.notna()
    stale_days = seen.apply(lambda c: c.groupby(c.cumsum()).cumcount())
    prices = observed.ffill()  # a missing day keeps yesterday's price
    market = build_market(prices.index)

    DATA.mkdir(exist_ok=True)
    stations.to_csv(DATA / "stations.csv", index=False)
    prices.round(4).to_csv(DATA / "prices.csv")
    market.to_csv(DATA / "market.csv")
    stale_days.to_csv(DATA / "stale_days.csv")
    print(f"{len(stations)} stations, {len(prices)} days ({prices.index.min():%Y-%m-%d} to {prices.index.max():%Y-%m-%d}).")
    print(stations[["station_id", "brand", "address", "km_to_sol", "brand_group"]].to_string(index=False))
    print(f"Missing prices filled forward: {int(prices.isna().sum().sum())} left NaN.")


if __name__ == "__main__":
    main()
