"""Price action from real daily candles (open, high, low, close). Row t uses candles up to and including t.

Three readings, each up / down / neutral:

    structure   swing highs and lows. Rising highs and lows = "uptrend", falling highs and lows =
                "downtrend", anything else = "range". A swing high is the highest high of the pa_swing
                days on both sides, so it only counts pa_swing days later, once it is confirmed.
    breakout    the latest close, within pa_memory days, above the previous pa_range-day high
                ("breakout") or below its low ("breakdown"), else "inside range"
    candle      the latest reversal candle within pa_candle_days: hammer or bullish engulfing
                ("bullish candle"), shooting star or bearish engulfing ("bearish candle"), else "no candle"

The drawdown agent uses the readings listed in cfg.pa_readings (rl_agent.run_drawdown_agent).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

LABELS = {"structure": ("uptrend", "downtrend", "range"),
          "breakout": ("breakout", "breakdown", "inside range"),
          "candle": ("bullish candle", "bearish candle", "no candle")}


def swing_labels(ohlc: pd.DataFrame, k: int) -> pd.DataFrame:
    """Each swing against the one before it, on the day of the swing: HH / LH = higher / lower high,
    HL / LL = higher / lower low, EH / EL = equal. For charts only: a swing is known k days after its date."""
    high, low = ohlc["high"].to_numpy(float), ohlc["low"].to_numpy(float)
    out = pd.DataFrame("", index=ohlc.index, columns=["swing_high", "swing_low"])
    for col, v, best, (up, down, tie) in ((0, high, np.max, ("HH", "LH", "EH")), (1, low, np.min, ("HL", "LL", "EL"))):
        last = None
        for i in range(k, len(v) - k):
            if v[i] == best(v[i - k:i + k + 1]):
                if last is not None:
                    out.iat[i, col] = up if v[i] > last else down if v[i] < last else tie
                last = v[i]
    return out


def market_structure(ohlc: pd.DataFrame, k: int) -> np.ndarray:
    """+1 = last two confirmed swing highs and lows both rising, -1 = both falling, 0 = mixed."""
    high, low = ohlc["high"].to_numpy(float), ohlc["low"].to_numpy(float)
    highs, lows, out = [], [], np.zeros(len(ohlc))
    for t in range(2 * k, len(ohlc)):
        i = t - k                                       # the only swing that can be confirmed today
        if high[i] == high[t - 2 * k:t + 1].max():
            highs.append(high[i])
        if low[i] == low[t - 2 * k:t + 1].min():
            lows.append(low[i])
        if len(highs) > 1 and len(lows) > 1:
            up = highs[-1] > highs[-2] and lows[-1] > lows[-2]
            down = highs[-1] < highs[-2] and lows[-1] < lows[-2]
            out[t] = 1.0 if up else -1.0 if down else 0.0
    return out


def breakout(ohlc: pd.DataFrame, window: int, memory: int) -> np.ndarray:
    top = ohlc["high"].rolling(window).max().shift(1)
    bottom = ohlc["low"].rolling(window).min().shift(1)
    event = pd.Series(np.select([ohlc["close"] > top, ohlc["close"] < bottom], [1.0, -1.0], np.nan), ohlc.index)
    return event.ffill(limit=memory - 1).fillna(0.0).to_numpy() if memory > 1 else event.fillna(0.0).to_numpy()


def reversal_candle(ohlc: pd.DataFrame, days: int) -> np.ndarray:
    o, h, l, c = (ohlc[x] for x in ("open", "high", "low", "close"))
    body, size = (c - o).abs(), (h - l).replace(0, np.nan)
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
    big_enough = size >= 0.8 * size.rolling(20).mean()                        # ignore tiny candles
    hammer = (lower >= 0.6 * size) & (upper <= 0.15 * size) & big_enough
    star = (upper >= 0.6 * size) & (lower <= 0.15 * size) & big_enough
    po, pc = o.shift(1), c.shift(1)
    bull = (c > o) & (pc < po) & (c >= po) & (o <= pc) & (body > (po - pc).abs()) & big_enough
    bear = (c < o) & (pc > po) & (c <= po) & (o >= pc) & (body > (po - pc).abs()) & big_enough
    event = pd.Series(np.select([hammer | bull, star | bear], [1.0, -1.0], np.nan), ohlc.index)
    return event.ffill(limit=days - 1).fillna(0.0).to_numpy() if days > 1 else event.fillna(0.0).to_numpy()


def price_action_signals(ohlc: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """+1 / -1 / 0 for each reading."""
    return pd.DataFrame({"structure": market_structure(ohlc, cfg.pa_swing),
                         "breakout": breakout(ohlc, cfg.pa_range, cfg.pa_memory),
                         "candle": reversal_candle(ohlc, cfg.pa_candle_days)}, index=ohlc.index)


def buy_signal(ohlc: pd.DataFrame, cfg: Config) -> np.ndarray:
    """True on a day with a bullish reversal candle, a close above the previous pa_range-day high, or an uptrend."""
    return ((reversal_candle(ohlc, 1) > 0) | (breakout(ohlc, cfg.pa_range, 1) > 0)
            | (market_structure(ohlc, cfg.pa_swing) > 0))


def near_high(close: pd.Series, cfg: Config) -> np.ndarray:
    """True when the close is within rw_trend_near of its highest close of the last 252 days."""
    return (close > (1 - cfg.rw_trend_near) * close.rolling(252, min_periods=200).max()).to_numpy()


def big_downtrend(close: pd.Series, cfg: Config) -> np.ndarray:
    """True when the close is rw_bear_drop below its highest close of the last 252 days, and that high is at
    least rw_bear_days old."""
    last_year = close.rolling(252, min_periods=200)
    age = last_year.apply(lambda v: len(v) - 1 - np.argmax(v), raw=True)
    return ((close < (1 - cfg.rw_bear_drop) * last_year.max()) & (age >= cfg.rw_bear_days)).to_numpy()


def price_action_labels(ohlc: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    sig = price_action_signals(ohlc, cfg)
    return pd.DataFrame({c: np.select([sig[c] > 0, sig[c] < 0], LABELS[c][:2], LABELS[c][2]) for c in sig},
                        index=ohlc.index)
