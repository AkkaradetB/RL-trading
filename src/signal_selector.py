"""The signal-selection model: simple trading algorithms make the signals, the RL agent selects which one to
follow and sets the size of the position.

1. ALGORITHMS  ten rules (algorithm_signals) each say buy, short or nothing at every close.
2. SELECT      for every algorithm and direction the agent keeps a decayed Bayesian mean of the drawdown reward
               (reward.py) that its signals earned. It learns from every signal, followed or not, and only once
               the outcome is known. Adding the main agent's own states to this score did not help in 2003-2017.
               The record is then adjusted to today: first by how the same signals did under today's price action
               and momentum together (uptrend, range or downtrend x momentum up, flat or down), then by how they did
               when the memory model said the same as today (up, down, nothing). Each adjustment starts at zero and
               grows with the days seen in that situation.
3. SIZE        size s is 0, 25, 50, 75 or 100% of the target size of risk_policy.py and maximises

                   s · (value - z · uncertainty) - sg_risk · s² · risk

               where risk is the average squared drawdown after that algorithm's signals. Size 0 = do not follow.
4. POSITION    the best signal of the day opens its own position (position_book.py). A long closes after h days
               and a short after rw_short_h days, or on an opposite signal.

Shorts: only the short rule (falling price action, momentum down, high volatility) may open one. Other
algorithms' short signals lost money in 2003-2017. The rule starts at size sg_short_size and is dropped once its
record is clearly bad. All open positions together stay within the target size, which is at most 1x the account.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import Config
from .features import ewma_vol, technical_indicators, valid_rows
from .price_action import breakout, market_structure, reversal_candle
from .reward import trade_rewards

ALGORITHMS = {
    "MACD": "MACD line above its signal line: buy, below: short",
    "RSI": "RSI(14) under 30: buy, over 70: short",
    "Bollinger": "close more than 2 standard deviations under the 20-day average: buy, over: short",
    "momentum": "20-day move above +1σ: buy, below -1σ: short",
    "pullback": "three falling days above the 200-day average: buy, three rising days below it: short",
    "breakout": "close above the previous 20-day high: buy, below the 20-day low: short",
    "swing trend": "higher highs and higher lows: buy, lower highs and lower lows: short",
    "candle": "bullish reversal candle: buy, bearish: short",
    "memory model": "what followed similar past price patterns: up = buy, down = short",
    "trend / short rule": "big uptrend: buy; falling price action, momentum down and high volatility: short",
}
SHORT_RULE = list(ALGORITHMS).index("trend / short rule")
SIZES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
SITUATIONS = 9                 # price action x momentum
ORDINARY_RISK = 0.7            # squared drawdown of an ordinary trade, the starting point of every record


def signal_selection(base: Config) -> Config:
    """Settings chosen on 2003-2017 only."""
    return replace(base, rl_reward="drawdown", sg_select=True, pb_positions=1, pb_early_exit=False,
                   rl_confidence_z=0.75, rw_tp_bonus=0.6, pa_h=base.h, rw_long_h=base.h, rw_bear_short=False,
                   rk_bear_long=1.0, rk_lot=0.0)


def algorithm_signals(feat: pd.DataFrame, states: pd.DataFrame, cfg: Config, ohlc: pd.DataFrame) -> pd.DataFrame:
    """+1 buy, -1 short, 0 nothing for every day and algorithm, known at that day's close."""
    close = feat["close"]
    ind = technical_indicators(close, cfg)
    stretch = (close - close.rolling(20).mean()) / close.rolling(20).std()
    momentum = np.log(close / close.shift(20)) / (ewma_vol(close, cfg.lam_fast) * math.sqrt(20))
    average, move = close.rolling(200).mean(), close.diff()
    falling = (move < 0) & (move.shift(1) < 0) & (move.shift(2) < 0)
    rising = (move > 0) & (move.shift(1) > 0) & (move.shift(2) > 0)
    uptrend = states["near_high"] & ~states["price_action"].str.contains("downtrend")
    rule = states["short_rule"] & ~states["buy_signal"]

    def sign(buy, short):
        return np.select([buy, short], [1, -1], 0)

    out = {"MACD": sign(ind["macd_hist"] > 0, ind["macd_hist"] < 0),
           "RSI": sign(ind["rsi"] < 30, ind["rsi"] > 70),
           "Bollinger": sign(stretch < -2, stretch > 2),
           "momentum": sign(momentum > 1, momentum < -1),
           "pullback": sign((close > average) & falling, (close < average) & rising),
           "breakout": breakout(ohlc, cfg.pa_range, 1),
           "swing trend": market_structure(ohlc, cfg.pa_swing),
           "candle": reversal_candle(ohlc, 1),
           "memory model": sign(states["model"] == "model up", states["model"] == "model down"),
           "trend / short rule": sign(uptrend, rule)}
    return pd.DataFrame({k: np.asarray(out[k]).astype(int) for k in ALGORITHMS}, index=feat.index)


def situations(states: pd.DataFrame, cfg: Config) -> list[tuple[np.ndarray, float]]:
    """(today's situation as a number below SITUATIONS, days the general record counts for), first for price action
    with momentum and then for the memory model."""
    reading, momentum, memory = states["price_action"], states["mom"], states["model"]
    place = np.select([reading.str.contains("uptrend"), reading.str.contains("downtrend")], [1, 2], 0)
    if cfg.sg_momentum:
        place = 3 * place + np.select([momentum == "momentum up", momentum == "momentum down"], [1, 2], 0)
    out = [(place, cfg.sg_pa_days), (np.select([memory == "model up", memory == "model down"], [1, 2], 0), cfg.sg_memory_days)]
    return [(codes, prior) for codes, prior in out if prior > 0]


def squared_drawdowns(close: np.ndarray, sigma: np.ndarray, cfg: Config) -> np.ndarray:
    """Squared worst fall during a long (column 0) and a short (column 1) opened each day, in σ·√h units."""
    logp, out = np.log(close), np.full((len(close), 2), np.nan)
    for side, (sign, h) in enumerate(((1, cfg.h), (-1, cfg.rw_short_h))):
        for s in range(len(close) - h):
            if sigma[s] > 0:
                path = np.r_[0.0, sign * (logp[s + 1:s + h + 1] - logp[s]) / (sigma[s] * math.sqrt(h))]
                out[s, side] = (np.maximum.accumulate(path) - path).max() ** 2
    return out


def run_signal_selector(feat: pd.DataFrame, states: pd.DataFrame, signals: pd.DataFrame, cfg: Config,
                        traded: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Walk forward day by day. Returns the daily decisions (action, algorithm followed, size as a share of the
    target size, score, how many algorithms agree) and, for every algorithm's signal that day, the size the agent
    would give it and the reward it had learned to expect from it."""
    valid, price = np.asarray(valid_rows(feat), bool), feat["close"].to_numpy(float)
    sigma = ewma_vol(feat["close"], cfg.lam_fast).to_numpy()
    rewards, falls = trade_rewards(price, sigma, cfg, traded), squared_drawdowns(price, sigma, cfg)
    says = signals.to_numpy()
    n, k = says.shape
    days, total, squares, risk = (np.zeros((k, 2)) for _ in range(4))      # decayed record per algorithm and direction
    d, n0, z = cfg.rl_decay, cfg.rl_prior_n, cfg.rl_confidence_z
    today = situations(states, cfg)
    seen, earned = np.zeros((2, len(today), k, 2, SITUATIONS))             # the same record per situation
    sizes, expected, picked = np.zeros((n, k)), np.full((n, k), np.nan), np.full(n, -1)
    value, uncertain, score = (np.full(n, np.nan) for _ in range(3))
    for t in range(n):
        # learn: signals given h days ago (shorts: rw_short_h days ago) now have a known outcome
        for i, h in enumerate((cfg.h, cfg.rw_short_h)):
            s = t - h
            if s >= 0 and valid[s] and not np.isnan(rewards[s, i]):
                a = np.flatnonzero(says[s] == (1, -1)[i])
                r = rewards[s, i]
                days[a, i] = d * days[a, i] + 1
                total[a, i] = d * total[a, i] + r
                squares[a, i] = d * squares[a, i] + r * r
                risk[a, i] = d * risk[a, i] + falls[s, i]
                for c, (codes, _) in enumerate(today):
                    seen[c, a, i, codes[s]] = d * seen[c, a, i, codes[s]] + 1
                    earned[c, a, i, codes[s]] = d * earned[c, a, i, codes[s]] + r
        a = np.flatnonzero(says[t]) if valid[t] else np.empty(0, int)
        if not len(a):
            continue
        # select and size: value of each signal given today, from the algorithm's record so far
        i = (says[t, a] < 0).astype(int)
        weight = days[a, i] + n0
        m = total[a, i] / weight
        variance = np.maximum((squares[a, i] + n0) / weight - m * m, 1e-6)
        se = np.sqrt(variance / weight)
        for c, (codes, prior) in enumerate(today):
            count = seen[c, a, i, codes[t]]
            g = prior / (count + prior)                               # weight of the record so far
            m = g * m + (1 - g) * earned[c, a, i, codes[t]] / np.maximum(count, 1e-9)
            se = np.sqrt((g * se) ** 2 + (1 - g) ** 2 * variance / np.maximum(count, 1.0))
        danger = (risk[a, i] + ORDINARY_RISK * n0) / weight
        gain = (m - z * se)[:, None] * SIZES - cfg.sg_risk * SIZES ** 2 * danger[:, None]
        best, size = gain.max(1), SIZES[gain.argmax(1)]
        size = np.where((i == 1) & (a != SHORT_RULE), 0.0, size)
        trial = (i == 1) & (a == SHORT_RULE) & (m + z * se > 0)      # not clearly bad: follow it at a reduced size
        size, best = np.where(trial, cfg.sg_short_size, size), np.where(trial, np.maximum(best, 1e-6), best)
        sizes[t, a], expected[t, a] = size, m
        if (size > 0).any():
            j = int(np.argmax(np.where(size > 0, best, -np.inf)))
            picked[t], value[t], uncertain[t], score[t] = a[j], m[j], se[j], best[j]
    took, row = picked >= 0, np.arange(n)
    side = np.where(took, says[row, picked], 0)
    names = np.array(list(ALGORITHMS), dtype=object)
    out = pd.DataFrame({"state": states["state"], "pred_mean": value, "se": uncertain, "lcb": value - z * uncertain,
                        "score": score}, index=feat.index)
    out["action"] = np.select([side > 0, side < 0], ["long", "short"], "cash")
    out["algorithm"] = np.where(took, names[picked], "")
    out["decided_by"] = out["algorithm"]
    out["size"] = np.where(took, sizes[row, picked], 0.0)
    out["agree"] = np.where(took, (says == side[:, None]).sum(1), 0)
    out["buy_signals"], out["short_signals"] = (says > 0).sum(1), (says < 0).sum(1)
    out["price_action"], out["buy_signal"] = states["price_action"], states["buy_signal"].astype(bool)
    out["sigma"], out["valid"], out["predicted"], out["accepted"] = sigma, valid, valid, took
    out["pred_sign"] = side.astype(float)
    for col in ("y", "fwd_ret", "vol_pct"):
        out[col] = feat[col].to_numpy()
    return out, *(pd.DataFrame(v, index=feat.index, columns=list(ALGORITHMS)) for v in (sizes, expected))
