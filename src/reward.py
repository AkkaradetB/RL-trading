"""Reward that punishes drawdown, for one trade held h days (a short: rw_short_h days, also called h here).

Everything is in σ units: u_k = direction · log(P[s+k] / P[s]) / (σ_s · √h), k = 1..h.

    reward =  u_h                                          position profit: +, loss: -
            + rw_account · G                             account gain: +, account loss: -
            - rw_drawdown · (D - rw_drawdown_normal)       position drawdown
            + rw_tp_bonus    if u ever reached +rw_tp      take-profit: higher reward
            - rw_sl_penalty  if u ever reached -rw_sl      stop-loss: small punishment
            - rl_cost
    cash   =  0

D is the position drawdown: the worst fall from the trade's best level so far (entry counts as 0).
It is scored against the drawdown of an ordinary trade. Punishing all drawdown instead makes nearly
every trade negative and teaches the agent to stay in cash. For the same reason the TP bonus and SL
penalty are set so that together they cancel the cost of a coin-flip trade.

G is what the trade does to the account: the traded price's return with dividends, times the position
size risk_policy.py would take for an account at its peak. It is divided by the account move of an
ordinary trade, so G and u_h are on the same scale. Without a traded price, G is 0.

TP and SL are scoring events, they do not close the trade. The portfolio-drawdown part of the reward
depends on position size and is in risk_policy.py.
"""
from __future__ import annotations

import math

import numpy as np

from .config import Config
from .risk_policy import target_leverage

# Drawdown of an ordinary trade held k days, relative to a 5-day trade, both in their own σ·√k units.
# Measured on real Nasdaq-100 closes up to 2017. Without it, short windows would look better than they are.
NORMAL_BY_DAYS = {1: 0.51, 2: 0.72, 3: 0.85, 4: 0.94, 5: 1.0}


def trade_reward(path: np.ndarray, cfg: Config, account_gain: float = 0.0) -> float:
    """path = u_1..u_h, the trade's profit at each daily close; account_gain = G."""
    normal = cfg.rw_drawdown_normal * NORMAL_BY_DAYS.get(len(path), 1.0)
    levels = np.concatenate([[0.0], path])
    drawdown = float((np.maximum.accumulate(levels) - levels).max())
    r = path[-1] + cfg.rw_account * account_gain - cfg.rw_drawdown * (drawdown - normal) - cfg.rl_cost
    if path.max() >= cfg.rw_tp:
        r += cfg.rw_tp_bonus
    if path.min() <= -cfg.rw_sl:
        r -= cfg.rw_sl_penalty
    return float(r)


def trade_rewards(close: np.ndarray, sigma: np.ndarray, cfg: Config,
                  traded: np.ndarray | None = None) -> np.ndarray:
    """traded = value of the traded asset with dividends reinvested (total_return), same days as close.
    Reward of going long (column 0) and short (column 1) at each day; NaN when the outcome is not in
    the data. Column 0 uses closes up to s+h and column 1 up to s+rw_short_h, so each may only be
    learned from once that day has passed."""
    logp = np.log(close)
    out = np.full((len(close), 2), np.nan)
    ordinary = cfg.rk_leverage * cfg.rk_fraction * cfg.rk_max_drawdown / cfg.rw_drawdown_normal
    for side, (sign, h) in enumerate(((1, cfg.h), (-1, cfg.rw_short_h))):
        for s in range(len(close) - h):
            if not sigma[s] > 0:
                continue
            path = sign * (logp[s + 1:s + h + 1] - logp[s]) / (sigma[s] * math.sqrt(h))
            gain = 0.0
            if traded is not None:                          # √(h_long / h): same scale as a 5-day trade
                gain = (sign * target_leverage(0.0, sigma[s], cfg) * (traded[s + h] / traded[s] - 1)
                        / ordinary * math.sqrt(cfg.h / h))
            out[s, side] = trade_reward(path, cfg, gain)
    return out


def total_return(price: np.ndarray, dividend: np.ndarray) -> np.ndarray:
    """Value of 1 unit of money held in the asset, dividends reinvested on the ex-date."""
    growth = np.ones(len(price))
    growth[1:] = (price[1:] + dividend[1:]) / price[:-1]
    return np.cumprod(growth)
