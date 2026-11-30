"""
Download the raw data. `uv run python scripts/fetch_data.py [--start 2024-01-01] [--end 2026-11-29]`

1. Daily Gasolina 95 E5 prices of every station in the municipality of Madrid, from the
   Ministerio para la Transición Ecológica historical API (public data, no key):
   https://sedeaplicaciones.minetur.gob.es/ServiciosRESTCarburantes/PreciosCarburantes/help
   -> data/raw/madrid_g95_daily.csv.gz (one row per station and day)
2. Brent (FRED DCOILBRENTEU, USD/bbl) and the USD/EUR rate (FRED DEXUSEU)
   -> data/raw/brent_usd.csv, data/raw/usd_per_eur.csv

Already downloaded days are skipped, so the script can be re-run to extend the data.
The files it writes are committed, so nobody needs to run it to use the app.
"""

import argparse
import csv
import gzip
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PRICES_FILE = RAW / "madrid_g95_daily.csv.gz"

API = "https://sedeaplicaciones.minetur.gob.es/ServiciosRESTCarburantes/PreciosCarburantes"
MUNICIPIO_MADRID = "4354"
PRODUCT_G95_E5 = "1"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}&coed={end}"

COLUMNS = ["date", "station_id", "brand", "address", "postcode", "lat", "lon", "price"]


def _get(url: str, accept: str = "application/json", tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"Accept": accept})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except Exception:  # noqa: BLE001 - retry on any network error
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def _num(text: str) -> str:
    return text.replace(",", ".").strip()


def fetch_day(day: date) -> list[dict]:
    url = f"{API}/EstacionesTerrestresHist/FiltroMunicipioProducto/{day:%d-%m-%Y}/{MUNICIPIO_MADRID}/{PRODUCT_G95_E5}"
    payload = json.loads(_get(url).decode("utf-8-sig"))
    rows = []
    for s in payload.get("ListaEESSPrecio", []):
        price = _num(s.get("PrecioProducto", ""))
        if not price:
            continue
        rows.append({
            "date": day.isoformat(),
            "station_id": s["IDEESS"],
            "brand": s.get("Rótulo", "").strip(),
            "address": s.get("Dirección", "").strip(),
            "postcode": s.get("C.P.", "").strip(),
            "lat": _num(s.get("Latitud", "")),
            "lon": _num(s.get("Longitud (WGS84)", "")),
            "price": price,
        })
    return rows


def fetch_prices(start: date, end: date) -> None:
    existing: list[dict] = []
    if PRICES_FILE.is_file():
        with gzip.open(PRICES_FILE, "rt", encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))
    have = {r["date"] for r in existing}
    days = [start + timedelta(d) for d in range((end - start).days + 1)]
    todo = [d for d in days if d.isoformat() not in have]
    print(f"Prices: {len(have)} days already downloaded, {len(todo)} to fetch.")
    new: list[dict] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, rows in enumerate(pool.map(fetch_day, todo), 1):
            new.extend(rows)
            print(f"  {i}/{len(todo)}", end="\r", flush=True)
    rows = sorted(existing + new, key=lambda r: (r["date"], int(r["station_id"])))
    RAW.mkdir(parents=True, exist_ok=True)
    with gzip.open(PRICES_FILE, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {PRICES_FILE.relative_to(ROOT)}: {len(rows)} rows, {len({r['date'] for r in rows})} days.")


def fetch_fred(series: str, out: Path, start: date, end: date) -> None:
    text = _get(FRED.format(series=series, start=start - timedelta(30), end=end), accept="text/csv").decode()
    rows = list(csv.reader(io.StringIO(text)))
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}: {len(rows) - 1} rows (last {rows[-1]}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default=(date.today() - timedelta(1)).isoformat())
    args = parser.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    fetch_prices(start, end)
    fetch_fred("DCOILBRENTEU", RAW / "brent_usd.csv", start, end)
    fetch_fred("DEXUSEU", RAW / "usd_per_eur.csv", start, end)
