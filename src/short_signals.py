"""Shorts for the original agent + price action: more signals, a small window, out on a buy signal.

The original agent's own learned shorts lost money in 2003-2017, so this version replaces them. It shorts on two
price-action entries (ENTRIES), both of them a bet that a small rally is about to end. The long signals do not change,
and a long signal comes first.

    window  a short lasts sh_window day (1), and one more for every day the entry repeats
    exit    a buy signal from price action (price_action.buy_signal) closes the short and blocks a new one
    longs   a long lasts longer in a calm market than in a wild one: sh_long_hold days after its last signal. As
            before, price action closes it early at a downtrend, and a short signal replaces it
    size    for each entry the agent keeps a decayed Bayesian mean of what its shorts earned after costs. It learns
            from every entry, taken or not, once the result is known. The short is full size while that record is
            fine, and sh_weak_size when every entry of the day has a clearly bad one (mean + sh_z · uncertainty < 0).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .backtest import cost_per_side, signal_positions
from .config import Config
from .features import ewma_vol
from .price_action import swing_labels

ENTRIES = {"rally in a downtrend": "an up day while the price is below a falling 50-day average",
           "new lower high": "a swing high below the one before it has just been confirmed"}


def short_entries(ohlc: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """True on the days each entry appears, known at that day's close."""
    close = ohlc["close"]
    average = close.rolling(cfg.sh_average).mean()
    rally = (close > close.shift(1)) & (close < average) & (average < average.shift(cfg.sh_slope))
    lower_high = (swing_labels(ohlc, cfg.pa_swing)["swing_high"] == "LH").shift(cfg.pa_swing, fill_value=False)
    return pd.DataFrame({"rally in a downtrend": rally, "new lower high": lower_high}, index=ohlc.index).astype(bool)


def short_results(price: np.ndarray, traded: np.ndarray, sigma: np.ndarray, buy: np.ndarray, cfg: Config,
                  spec: dict) -> np.ndarray:
    """What a short opened at each close earned, after costs, in σ·√window units. It ends at the first buy signal
    or after sh_window days, so it is known sh_window days later."""
    n, h, out = len(price), cfg.sh_window, np.full(len(price), np.nan)
    for t in range(n - h):
        end = next((s for s in range(t + 1, t + h) if buy[s]), t + h)
        out[t] = 1 - traded[end] / traded[t] - 2 * cost_per_side(spec) / price[t]
    return out / (sigma * math.sqrt(h))


def long_window(vol_rank: pd.Series, cfg: Config) -> np.ndarray:
    """Days a long signal lasts, by the day's volatility rank (0 = calmest, 1 = wildest of the last years)."""
    if not cfg.sh_long_hold:
        return np.full(len(vol_rank), cfg.h)
    third = (vol_rank >= 1 / 3).astype(int) + (vol_rank >= 2 / 3).astype(int)
    return np.array(cfg.sh_long_hold)[third.to_numpy()]


def add_shorts(run: pd.DataFrame, ohlc: pd.DataFrame, states: pd.DataFrame, price: pd.Series, traded: np.ndarray,
               cfg: Config, spec: dict) -> pd.DataFrame:
    """run = the original agent + price action (run_rl_agent with rl_pa) on all days of ohlc. price = closes of the
    traded asset, traded = its value with dividends. Returns the run with the new shorts, plus the columns
    short_entry, short_record (mean result of the entry so far), size (share of the full position), hold (days the
    signal lasts) and long_window (days a long signal of that day would last)."""
    if not (run.index.equals(ohlc.index) and run.index.equals(price.index)):
        raise ValueError("run, candles and prices must have the same dates")
    buy, names = states["buy_signal"].to_numpy(bool), np.array(list(ENTRIES), dtype=object)
    says = short_entries(ohlc, cfg)[list(ENTRIES)].to_numpy() & ~buy[:, None]
    result = short_results(price.to_numpy(float), traded, ewma_vol(ohlc["close"], cfg.lam_fast).to_numpy(), buy, cfg, spec)
    n, k = says.shape
    days, total, squares = np.zeros(k), np.zeros(k), np.zeros(k)
    mean, fine = np.zeros((n, k)), np.zeros((n, k), bool)
    d, n0 = cfg.rl_decay, cfg.rl_prior_n
    for t in range(n):
        s = t - cfg.sh_window
        if s >= 0 and not np.isnan(result[s]):                        # shorts opened sh_window days ago are known now
            a, r = np.flatnonzero(says[s]), result[s]
            days[a] = d * days[a] + 1; total[a] = d * total[a] + r; squares[a] = d * squares[a] + r * r
        m = total / (days + n0)
        se = np.sqrt(np.maximum((squares + n0) / (days + n0) - m * m, 1e-6) / (days + n0))
        mean[t], fine[t] = m, m + cfg.sh_z * se > 0
    long = (run["action"] == "long").to_numpy()
    short = says.any(1) & ~long & run["valid"].to_numpy(bool)
    best = np.where(says, mean + 1e6 * fine, -np.inf).argmax(1)       # a fine entry comes before a weak one
    row = np.arange(n)
    out = run.copy()
    out["action"] = np.select([long, short], ["long", "short"], "cash")
    out["short_entry"] = np.where(short, names[best], "")
    out["short_record"] = np.where(short, mean[row, best], np.nan)
    out["size"] = np.where(short & ~fine[row, best], cfg.sh_weak_size, 1.0)
    out["long_window"] = long_window(run["vol_pct"], cfg)
    out["hold"] = np.where(short, cfg.sh_window, out["long_window"])
    out["pred_sign"] = np.select([long, short], [1.0, -1.0], run["pred_sign"])
    out["accepted"] = long | short
    out["close_long"] = states["price_action"].str.contains("downtrend").to_numpy(bool) & ~long
    out["close_short"] = buy
    return out


def short_positions(run: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Position held after each close as a share of a full one, negative = short."""
    side = signal_positions(run, cfg.h, short_h=cfg.sh_window, stop_short=run["close_short"].to_numpy(bool),
                            stop_long=run["close_long"].to_numpy(bool), long_h=run["hold"].to_numpy())
    size = run["size"].where(run["action"] == "short").ffill().fillna(1.0).to_numpy()
    return np.where(side < 0, -size, side)
