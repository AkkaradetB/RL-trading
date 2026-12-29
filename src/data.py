"""Load the Nasdaq-100 splits and the cross-asset inputs from data/."""
from __future__ import annotations

import os

import pandas as pd

NDX_FILES = [
    "train/nasdaq100_2000-2012.csv",
    "validation/nasdaq100_2013-2017.csv",
    "online_learning/nasdaq100_2018-2023.csv",
    "test/nasdaq100_2024-2025.csv",
]


def _read(path: str, col: str) -> pd.Series:
    d = pd.read_csv(path, parse_dates=["date"]).set_index("date")[col].astype(float).dropna()
    return d[~d.index.duplicated()].sort_index()


def load_nasdaq(data_dir: str = "data", files: list[str] | None = None) -> pd.Series:
    """Daily Nasdaq-100 closes (FRED series NASDAQ100). The split files are joined in date order,
    because the model walks forward through the whole history."""
    parts = [_read(os.path.join(data_dir, f), "close") for f in (files or NDX_FILES)]
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated()]
    s = s[s > 0]
    s.name = "close"
    return s


def load_cross_assets(data_dir: str = "data") -> dict:
    """Other markets the memory model looks at (previous-day moves only):
    gold futures, US Treasury bonds (IEF total return) and the 3-month T-bill yield."""
    d = os.path.join(data_dir, "cross_assets")
    return {
        "gold": ("price", _read(os.path.join(d, "gold_futures.csv"), "close")),
        "bonds": ("price", _read(os.path.join(d, "us_bond_ief_total_return.csv"), "ief_adj_close")),
        "rates": ("yield", _read(os.path.join(d, "us_tbill_3m_yield.csv"), "tbill_3m_yield_pct")),
    }


def load_real(data_dir: str = "data") -> tuple[pd.Series, pd.DataFrame, dict]:
    """Verified market data written by download_data.py: (Nasdaq-100 closes, QQQ prices, cross assets).

    Use this instead of load_nasdaq: on most days from 22 Jan 2003 to 6 May 2005 the FRED file holds the
    day's high or low instead of the close, and it has rows for two market holidays."""
    d = os.path.join(data_dir, "real")
    if not os.path.exists(os.path.join(d, "ndx.csv")):
        raise FileNotFoundError(f"{d}/ndx.csv not found: run `python download_data.py` first")
    qqq = pd.read_csv(os.path.join(d, "qqq.csv"), parse_dates=["date"]).set_index("date")
    ndx = _read(os.path.join(d, "ndx.csv"), "close")
    days = ndx.index.intersection(qqq.index)
    cross = {"gold": ("price", _read(os.path.join(d, "gold.csv"), "close")),
             "bonds": ("price", _read(os.path.join(d, "bonds.csv"), "close")),
             "rates": ("yield", _read(os.path.join(d, "rates.csv"), "close"))}
    return ndx.reindex(days).rename("close"), qqq.reindex(days), cross


def load_hourly(data_dir: str = "data") -> pd.DataFrame:
    """Real hourly QQQ bars (New York time, regular hours), from January 2014, up to the last day of load_real. Yahoo's
    bars start on 26 January 2024; older ones are in qqq_hourly_2014_2024.csv (17-25 January 2024 are missing)."""
    path = os.path.join(data_dir, "real", "qqq_hourly.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run `python download_data.py hourly` first")
    older = os.path.join(data_dir, "real", "qqq_hourly_2014_2024.csv")
    bars = pd.concat([pd.read_csv(p) for p in (older, path) if os.path.exists(p)], ignore_index=True)
    bars.index = pd.to_datetime(bars.pop("time"), utc=True).dt.tz_convert("America/New_York")
    return bars[bars.index.tz_localize(None).normalize() <= load_real(data_dir)[0].index[-1]]


def load_real_ohlc(data_dir: str = "data") -> pd.DataFrame:
    """Real Nasdaq-100 candles (open, high, low, close) on the same days as load_real."""
    days = load_real(data_dir)[0].index
    return pd.read_csv(os.path.join(data_dir, "real", "ndx.csv"), parse_dates=["date"]).set_index("date").reindex(days)
