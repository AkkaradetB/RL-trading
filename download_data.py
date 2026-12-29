"""Download real market prices from Yahoo Finance into data/real/.

    python download_data.py           all daily files
    python download_data.py hourly    only the hourly file

ndx.csv     Nasdaq-100 index: open, high, low, close
qqq.csv     QQQ ETF: open, high, low, close, volume (split-adjusted) and the dividend paid per share
gold.csv    gold futures close      bonds.csv   IEF close including dividends      rates.csv   T-bill yield, %

qqq_hourly.csv   QQQ in regular hours, one bar per hour. Yahoo only serves the last 730 trading days, so new bars are
            added to the ones already saved.

qqq_hourly_2014_2024.csv   the same for January 2014 to 16 January 2024. This file is not downloaded here. It was made once
            from public one-minute QQQ prices (huggingface.co/datasets/Maxim37/timeseries-1m-QQQ-10y, no licence or
            source stated) and, for 11, 12 and 16 January 2024, Dukascopy. The dividend adjustment was taken out. Opens
            and closes were checked against the official daily prices: 99% are within 0.13%, the worst is 0.84% off.

Files end on the last day for which every market has a close. Nothing is filled in or estimated; the
script stops if the data looks wrong. Yahoo restates adjusted prices, so a new download can differ slightly.
"""
from __future__ import annotations

import json
import os
import ssl
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "real")
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?period1=946684800&period2={}&interval=1d&events=div%2Csplits"


def certificates() -> ssl.SSLContext:
    """Verified HTTPS. Python from python.org on macOS ships without root certificates: use the system's."""
    ctx = ssl.create_default_context()
    if not ctx.get_ca_certs() and os.path.exists("/etc/ssl/cert.pem"):
        ctx.load_verify_locations("/etc/ssl/cert.pem")
    return ctx


def fetch(symbol: str) -> pd.DataFrame:
    url = URL.format(urllib.parse.quote(symbol), int(time.time()))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60, context=certificates()) as resp:
        r = json.load(resp)["chart"]["result"][0]

    def day(ts):
        return pd.to_datetime(ts, unit="s", utc=True).tz_convert(r["meta"]["exchangeTimezoneName"]).normalize().tz_localize(None)

    df = pd.DataFrame(r["indicators"]["quote"][0])
    df["adj_close"] = r["indicators"]["adjclose"][0]["adjclose"]
    df.index = pd.DatetimeIndex([day(t) for t in r["timestamp"]], name="date")
    df["dividend"] = 0.0
    for d in r.get("events", {}).get("dividends", {}).values():
        df.loc[day(d["date"]), "dividend"] = d["amount"]
    return df[~df.index.duplicated()].dropna(subset=["close"]).sort_index()


def hourly():
    url = "https://query1.finance.yahoo.com/v8/finance/chart/QQQ?interval=60m&range=730d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60, context=certificates()) as resp:
        r = json.load(resp)["chart"]["result"][0]
    df = pd.DataFrame(r["indicators"]["quote"][0])[["open", "high", "low", "close", "volume"]]
    df.index = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    df = df.dropna(subset=["close"]).between_time("09:30", "15:59")
    path = os.path.join(OUT, "qqq_hourly.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        old.index = pd.to_datetime(old.pop("time"), utc=True).dt.tz_convert("America/New_York")
        df = pd.concat([old[old.index < df.index[0]], df])
    daily = pd.read_csv(os.path.join(OUT, "qqq.csv"), parse_dates=["date"]).set_index("date")["close"]
    day = pd.DatetimeIndex(df.index.tz_localize(None).normalize())
    df = df[day <= daily.index[-1]]
    check("qqq_hourly", df)
    last = df["close"].groupby(pd.DatetimeIndex(df.index.tz_localize(None).normalize())).last()
    gap = (last / daily.reindex(last.index) - 1).abs()
    if gap.isna().any() or gap.max() > 0.01:
        raise ValueError(f"hourly and daily closes disagree: {gap.max():.2%}")
    df.round(6).rename_axis("time").to_csv(path)
    print(f"hourly {last.index[0].date()} -> {last.index[-1].date()}  {len(df)} bars, last bar within {gap.max():.2%} of the daily close")


def check(name: str, df: pd.DataFrame, positive: bool = True):
    problems = []
    if (df.index.dayofweek > 4).any():
        problems.append("weekend dates")
    if positive and (df["close"] <= 0).any():
        problems.append("prices at or below zero")
    if {"open", "high", "low"} <= set(df.columns) and (
            (df["high"] < df[["open", "close"]].max(axis=1) * 0.999) | (df["low"] > df[["open", "close"]].min(axis=1) * 1.001)).any():
        problems.append("close or open outside the day's range")
    if problems:
        raise ValueError(f"{name}: {', '.join(problems)}")


def main():
    raw = {n: fetch(s) for n, s in (("ndx", "^NDX"), ("qqq", "QQQ"), ("gold", "GC=F"), ("bonds", "IEF"), ("rates", "^IRX"))}
    end = min(df.index[-1] for df in raw.values())
    files = {"ndx": raw["ndx"][["open", "high", "low", "close"]],
             "qqq": raw["qqq"][["open", "high", "low", "close", "volume", "dividend"]],
             "gold": raw["gold"][["close"]],
             "bonds": raw["bonds"][["adj_close"]].rename(columns={"adj_close": "close"}),
             "rates": raw["rates"][["close"]]}
    files = {n: df.loc[:end] for n, df in files.items()}
    for name, df in files.items():
        check(name, df, positive=name != "rates")
    both = files["ndx"].index.intersection(files["qqq"].index)
    corr = files["ndx"]["close"].reindex(both).pct_change().corr(files["qqq"]["close"].reindex(both).pct_change())
    if corr < 0.95:
        raise ValueError(f"index and QQQ disagree: correlation of daily moves is {corr:.3f}")
    os.makedirs(OUT, exist_ok=True)
    for name, df in files.items():
        df.round(6).to_csv(os.path.join(OUT, f"{name}.csv"))
        print(f"{name:6s} {df.index[0].date()} -> {df.index[-1].date()}  {len(df)} days")
    print(f"index and QQQ daily moves: correlation {corr:.3f}")
    hourly()


if __name__ == "__main__":
    hourly() if sys.argv[1:] == ["hourly"] else main()
