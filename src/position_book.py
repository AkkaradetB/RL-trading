"""The multi-position model: the original agent's 5-day window and price action, the drawdown reward, and
several small positions instead of one big one.

Decisions come from rl_agent.run_drawdown_agent with the settings in multi_position(). Every day with a signal
opens its own position:

    size    the target size of risk_policy.target_leverage (smaller when the market is wild or the account is
            down) divided by pb_positions. All positions together stay within the target, which is at most 1x the account.
    window  a long closes h days after it was opened and a short after rw_short_h days, whatever happens in between.
    early   all positions close when price action turns against them and the agent gives no new signal their way
            that day: longs at a downtrend, shorts at an uptrend or a buy signal. An opposite signal closes them too.

When a position closes on the day a new one opens, only the difference is traded and paid for.

The signal-selection model (signal_selector.py) uses the same book. Its decisions also carry a "size", the share of
the target size to open, and the "algorithm" that gave the signal. It does not close positions early.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .backtest import account_summary, cost_per_side
from .config import START_CAPITAL, Config
from .risk_policy import target_leverage

MIN_SHARE = 0.25      # skip a position smaller than this share of a full one: the target size is already used


def multi_position(base: Config) -> Config:
    """Settings chosen on 2003-2017 only. Shorts come only from the short rule, and the big-trend policy opens
    longs in a big uptrend. The reward keeps every part of the drawdown reward, with a larger TP bonus."""
    return replace(base, rl_reward="drawdown", pb_positions=2, rl_confidence_z=0.75, rw_tp_bonus=0.6, pa_h=base.h,
                   rw_long_h=base.h, rw_bear_short=False, rk_bear_long=1.0, rk_lot=0.0)


def early_exits(rl: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Days on which price action closes the longs and the shorts."""
    reading, action = rl["price_action"], rl["action"]
    close_long = reading.str.contains("downtrend") & (action != "long")
    close_short = (reading.str.contains("uptrend") | rl["buy_signal"]) & (action != "short")
    return close_long.to_numpy(bool), close_short.to_numpy(bool)


def run_position_book(close: pd.Series, rl: pd.DataFrame, spec: dict, cfg: Config, start: float = START_CAPITAL,
                      dividends: pd.Series | None = None) -> dict:
    """close and rl (from run_drawdown_agent) must share one index. Besides the usual account figures it returns
    "open" (positions open after each close, negative = short) and "positions" (one row per position; profit
    includes dividends but not costs, because costs are paid on the day's net trade)."""
    if not close.index.equals(rl.index):
        raise ValueError("close and rl must have the same dates")
    px, sigma, dates = close.to_numpy(float), rl["sigma"].to_numpy(float), close.index
    direction = rl["action"].map({"long": 1, "short": -1, "cash": 0}).to_numpy(int)
    close_long, close_short = early_exits(rl) if cfg.pb_early_exit else np.zeros((2, len(rl)), bool)
    wanted = rl["size"].to_numpy(float) if "size" in rl else np.ones(len(rl))
    source = rl["algorithm"].to_numpy() if "algorithm" in rl else None
    n_days, per_side, mult = len(px), cost_per_side(spec), spec["mult"]
    div = np.zeros(n_days) if dividends is None else dividends.reindex(dates).fillna(0.0).to_numpy()
    eq = np.empty(n_days); eq[0] = equity = start
    held, count = np.zeros(n_days), np.zeros(n_days, int)
    book, done, pos, costs, max_lev = [], [], 0, 0.0, 0.0
    for t in range(n_days):
        side, notional = direction[t], px[t] * mult
        for p in book:
            against = close_long[t] if p["side"] > 0 else close_short[t]
            p["why"] = ("window over" if p["end"] <= t else "opposite signal" if side * p["side"] < 0
                        else "price action" if against else "")
        for p in [p for p in book if p["why"]]:
            done.append({**p, "closed": t})
        book = [p for p in book if not p["why"]]
        if side and equity > 0:
            drawdown = 1 - equity / eq[max(0, t - cfg.rw_peak_window + 1):t + 1].max()
            target = target_leverage(drawdown, sigma[t], cfg) * equity / notional
            full = target / cfg.pb_positions * wanted[t]
            shares = int(min(full, max(target - abs(sum(p["shares"] for p in book)), 0.0)))
            if shares >= max(1, MIN_SHARE * full):
                book.append({"side": int(side), "shares": int(side) * shares, "opened": t, "why": "",
                             "end": t + (cfg.h if side > 0 else cfg.rw_short_h),
                             "size": wanted[t], "algorithm": source[t] if source is not None else ""})
        new = sum(p["shares"] for p in book)
        c = abs(new - pos) * per_side
        equity -= c; costs += c
        pos = new
        held[t], count[t] = pos, sum(p["side"] for p in book)
        if equity > 0:
            max_lev = max(max_lev, abs(pos) * notional / equity)
        if t + 1 < n_days:
            equity += pos * mult * (px[t + 1] + div[t + 1] - px[t])
            eq[t + 1] = equity
    rows, paid = [], np.cumsum(div)
    for p in sorted(done + [{**p, "closed": None} for p in book], key=lambda p: p["opened"]):
        a, b = p["opened"], n_days - 1 if p["closed"] is None else p["closed"]
        rows.append({"opened": dates[a], "closed": dates[b] if p["closed"] is not None else pd.NaT,
                     "side": "long" if p["side"] > 0 else "short", "shares": abs(p["shares"]), "entry": px[a],
                     "exit": px[b] if p["closed"] is not None else np.nan, "result": p["side"] * (px[b] / px[a] - 1),
                     "closed_by": p["why"] if p["closed"] is not None else "still open",
                     "days_left": p["end"] - (n_days - 1) if p["closed"] is None else np.nan,
                     "profit": p["shares"] * mult * (px[b] + paid[b] - px[a] - paid[a]),
                     "algorithm": p["algorithm"], "size": p["size"]})
    columns = ["opened", "closed", "side", "shares", "entry", "exit", "result", "closed_by", "days_left", "profit"]
    positions = pd.DataFrame(rows, columns=columns + (["algorithm", "size"] if source is not None else []))
    out = account_summary(pd.Series(eq, index=dates), pd.Series(held, index=dates), positions["profit"].tolist(),
                          costs, max_lev, start)
    out["open"] = pd.Series(count, index=dates)
    out["positions"] = positions
    return out
