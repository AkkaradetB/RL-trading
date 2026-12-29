"""Position size from the portfolio drawdown: the second half of the drawdown reward.

The agent picks the direction from the learned reward (reward.py). This step picks the size:

    room  = rk_fraction · (rk_max_drawdown - account drawdown)
    cost  = leverage · rw_drawdown_normal · σ · √h      drawdown an ordinary trade causes, as a share of equity

A size whose cost is above the room is punished more than it can earn, so the best size is the one
where cost = room. rk_leverage multiplies that size, and rk_max_size caps it (1 = never borrow). With
rk_lot the size is rounded to whole lots, each rk_lot of the account. The deeper the account is below
its 1-year peak, or the wilder the market, the smaller the position. rk_max_drawdown is a target, not
a guarantee: sizes change only at the close, and the peak is the highest equity of the last
rw_peak_window days.
"""
from __future__ import annotations

import bisect
import math

import numpy as np
import pandas as pd

from .backtest import account_summary, cost_per_side, layered_positions, signal_positions
from .config import START_CAPITAL, Config


def score_multiplier(rl: pd.DataFrame, cfg: Config, warmup: int = 100) -> pd.Series:
    """Size multiplier from the signal's score, for a full run starting at the first day.

    Score = the learned reward's lower confidence bound (lcb). It is ranked against all earlier signals
    (so no look-ahead): weakest so far -> rk_score_low, strongest -> rk_score_high, 1 on average.
    The first `warmup` signals get 1. A signal keeps its multiplier for the h days it is held."""
    past: list[float] = []
    out = np.full(len(rl), np.nan)
    for t, (accepted, score) in enumerate(zip(rl["accepted"].to_numpy(bool), rl["lcb"].to_numpy(float))):
        if accepted:
            rank = bisect.bisect_right(past, score) / len(past) if len(past) >= warmup else 0.5
            out[t] = cfg.rk_score_low + (cfg.rk_score_high - cfg.rk_score_low) * rank
            bisect.insort(past, score)
    return pd.Series(out, index=rl.index).ffill(limit=max(cfg.rw_long_h, cfg.rw_short_h) - 1).fillna(1.0)


def target_leverage(drawdown: float, sigma: float, cfg: Config) -> float:
    room = cfg.rk_fraction * max(0.0, cfg.rk_max_drawdown - (drawdown if cfg.rk_portfolio else 0.0))
    return min(cfg.rk_max_size, cfg.rk_leverage * room / (cfg.rw_drawdown_normal * sigma * math.sqrt(cfg.h)))


def run_risk_policy(close: pd.Series, rl: pd.DataFrame, spec: dict, cfg: Config,
                    start: float = START_CAPITAL, rates: pd.Series | None = None,
                    dividends: pd.Series | None = None) -> dict:
    """close and rl (from run_drawdown_agent) must share one index. Contracts are rounded down.
    With cfg.rk_score_sizing, rl needs a "size_multiplier" column (score_multiplier on the full run).
    rates (yearly T-bill yield in %): charge interest on the part of a long position above equity.
    Needed for shares; a futures price already contains it, so leave it out there.
    dividends (per share, on the ex-date): received by a long position, paid by a short one."""
    if not close.index.equals(rl.index):
        raise ValueError("close and rl must have the same dates")
    px, sigma = close.to_numpy(float), rl["sigma"].to_numpy(float)
    stop = rl["buy_signal"].to_numpy(bool) if cfg.rw_short_rule and cfg.rw_short_exit else None
    if cfg.rw_confidence_hold:
        direction, share = layered_positions(rl, cfg, stop)
    else:
        direction = signal_positions(rl, cfg.rw_long_h, short_h=cfg.rw_short_h, stop_short=stop)
        share = np.ones(len(px))
    strength = share * rl["size_multiplier"].to_numpy(float) if cfg.rk_score_sizing else share
    if cfg.rk_bear_long != 1.0:                         # smaller longs in a big downtrend
        strength = np.where(rl["small_long"].to_numpy(bool) & (direction > 0), cfg.rk_bear_long, 1.0) * strength
    interest = np.zeros(len(px))
    div = np.zeros(len(px)) if dividends is None else dividends.reindex(close.index).fillna(0.0).to_numpy()
    if rates is not None:                               # yield known the day before, per trading day
        y = rates.reindex(rates.index.union(close.index)).ffill().shift(1).reindex(close.index).fillna(0.0)
        interest = (y.to_numpy() / 100 + cfg.rk_borrow_spread) / 252
    n_days, mult, per_side = len(px), spec["mult"], cost_per_side(spec)
    eq = np.empty(n_days); eq[0] = start
    held = np.zeros(n_days)
    equity, costs, max_lev, trades = start, 0.0, 0.0, []
    pos, entry_eq = 0, start                            # signed contracts
    lots, held_lots = 0, np.zeros(n_days)
    for t in range(n_days):
        drawdown = 1 - equity / eq[max(0, t - cfg.rw_peak_window + 1):t + 1].max()
        notional = px[t] * mult
        new = want = 0
        if direction[t] and equity > 0:
            size = min(cfg.rk_max_size, strength[t] * target_leverage(drawdown, sigma[t], cfg))
            if cfg.rk_lot:
                want = int(size / cfg.rk_lot + 0.5)     # nearest whole number of lots; under half a lot = no trade
                size = want * cfg.rk_lot
            new = int(direction[t]) * int(size * equity / notional)
            unchanged = want == lots if cfg.rk_lot else abs(new - pos) <= cfg.rk_resize_band * abs(pos)
            if new * pos > 0 and unchanged:
                new = pos                               # same lots, or a small size change: keep the position
        lots = want if new else 0
        held_lots[t] = lots * np.sign(new)
        if pos and new * pos <= 0:
            trades.append(equity - abs(pos) * per_side - entry_eq)
        if new and new * pos <= 0:
            entry_eq = equity - abs(pos) * per_side
        c = abs(new - pos) * per_side
        equity -= c; costs += c
        pos = new
        held[t] = pos
        if equity > 0:
            max_lev = max(max_lev, abs(pos) * notional / equity)
        if t + 1 < n_days:
            fee = max(0.0, pos * notional - equity) * interest[t]
            equity += pos * mult * (px[t + 1] + div[t + 1] - px[t]) - fee
            costs += fee
            eq[t + 1] = equity
    if pos:
        trades.append(equity - entry_eq)
    out = account_summary(pd.Series(eq, index=close.index), pd.Series(held, index=close.index),
                          trades, costs, max_lev, start)
    out["share"] = pd.Series(share, index=close.index)
    out["lots"] = pd.Series(held_lots, index=close.index).astype(int)
    return out
