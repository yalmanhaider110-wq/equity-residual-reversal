"""Rebuild the reference panel from a pinned public StockNet snapshot."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import exchange_calendars as xcals
import pandas as pd

REVISION = "330708b5ddc359961078bef469f43f48992fd6e4"
BASE = f"https://raw.githubusercontent.com/yumoxu/stocknet-dataset/{REVISION}/price/raw"
BASKETS = {
    "Health care": [
        "ABBV",
        "AMGN",
        "CELG",
        "JNJ",
        "MDT",
        "MRK",
        "NVS",
        "PFE",
        "SNY",
        "UNH",
    ],
    "Industrials": ["ABB", "BA", "CAT", "GD", "GE", "HON", "LMT", "MMM", "UPS", "UTX"],
    "Utilities": ["AEP", "D", "DUK", "EXC", "NEE", "NGG", "PCG", "PPL", "SO", "SRE"],
}
MARKET = [
    "AAPL",
    "BAC",
    "BP",
    "CSCO",
    "CVX",
    "HD",
    "JPM",
    "KO",
    "MCD",
    "MSFT",
    "PEP",
    "WMT",
]


def build(destination, cache):
    cache = Path(cache) / REVISION
    cache.mkdir(parents=True, exist_ok=True)

    def load(symbol):
        path = cache / f"{symbol}.csv"
        if not path.exists():
            for attempt in range(3):
                try:
                    with urlopen(f"{BASE}/{symbol}.csv", timeout=25) as response:
                        body = response.read()
                    if not body.startswith(b"Date,Open,"):
                        raise ValueError(f"Unexpected data for {symbol}")
                    path.write_bytes(body)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
        g = pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()
        return symbol, g

    tickers = MARKET + [s for group in BASKETS.values() for s in group]
    with ThreadPoolExecutor(max_workers=6) as pool:
        data = dict(pool.map(load, tickers))
    closes = pd.DataFrame({s: g["Adj Close"] for s, g in data.items()})
    # Fixed study interval; reject gaps instead of silently reweighting baskets.
    closes = closes.loc["2013-02-01":"2017-09-01"]
    if closes.isna().any().any():
        raise ValueError(f"Incomplete snapshot: {closes.isna().sum()[lambda x: x > 0]}")
    r = closes.pct_change(fill_method=None)
    market = r[MARKET].mean(axis=1)
    rows = []
    for sector, members in BASKETS.items():
        for s in members:
            g = data[s].reindex(closes.index)
            peer = r[[other for other in members if other != s]].mean(axis=1)
            rows.append(
                pd.DataFrame(
                    {
                        "asset": s,
                        "sector": sector,
                        "open": g.Open * g["Adj Close"] / g.Close,
                        "close": g["Adj Close"],
                        "market_return": market,
                        "sector_return": peer,
                    }
                ).iloc[1:]
            )
    panel = pd.concat(rows).rename_axis("date").reset_index()
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    sessions = xcals.get_calendar("XNYS", start="2013-01-01", end="2017-12-31").schedule
    panel["session_close"] = panel.date.map(sessions["close"])
    if panel.session_close.isna().any():
        raise ValueError("Source date missing from exchange calendar")
    panel["event_covered"] = (panel.asset == "JNJ") & (panel.date >= "2016-01-04")
    panel.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/panel.csv")
    parser.add_argument("--cache", default="data/cache")
    args = parser.parse_args()
    print(build(args.output, args.cache))
