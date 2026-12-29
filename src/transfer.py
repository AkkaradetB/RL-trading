"""Use the agent on another market without training it there.

The memory model and the agent keep learning day by day from the Nasdaq-100, exactly as in memory_model.run_memory_model
and rl_agent.run_rl_agent. The other market only asks: "you know this much today, what would you do with my day?" Its own
results are never learned, and a question on day t is answered with what was known at the close of day t. Its features are
scaled with its own past (features.build_features), so a "big move" means big for that market.

Asked about the Nasdaq-100 itself, both functions return the model's own decisions.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import pandas as pd

from .config import Config
from .features import feature_cols, valid_rows
from .memory_model import PatternMemory


def ask_memory(home: pd.DataFrame, other: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Learn from home, forecast for other (both from build_features, same dates). The gate is that of run_memory_model."""
    cols = feature_cols(home)
    if not home.index.equals(other.index) or cols != feature_cols(other):
        raise ValueError("both markets must have the same dates and features")
    x_home, x_other, y = home[cols].to_numpy(), other[cols].to_numpy(), home["y"].to_numpy()
    learnable, askable, vol = valid_rows(home), valid_rows(other), other["vol_pct"].to_numpy()
    memory, pending = PatternMemory(len(cols), cfg), deque()
    accepted, sign = np.zeros(len(home), bool), np.full(len(home), np.nan)
    for t in range(len(home)):
        while pending and pending[0][0] + cfg.h <= t:                      # outcomes known by the close of day t
            s, j, guess = pending.popleft()
            if not np.isnan(y[s]):
                if guess:
                    memory.shadow_score(j, guess * y[s] > 0)
                memory.learn(x_home[s], y[s], t)
        if cfg.retraction and t % cfg.retract_every == 0:
            memory.retract(t)
        if askable[t]:
            j, distance = memory.nearest(x_other[t])
            if j >= 0:
                radius = cfg.r_gate / (1 + cfg.vol_shrink * max(0.0, 2 * (vol[t] - 0.5)) if cfg.vol_gate else 1)
                mean, n, t_stat = memory.stats(j)
                useful, seen = memory.utility(j)
                sign[t] = 1.0 if mean > 0 else -1.0
                accepted[t] = not cfg.gating or (
                    distance <= radius and n >= cfg.n_min and abs(t_stat) >= cfg.t_min
                    and (not cfg.util_gate or (seen >= cfg.util_min_obs and useful >= cfg.util_prob)))
        if learnable[t]:
            j, distance = memory.nearest(x_home[t])
            guess = 0
            if j >= 0 and distance <= cfg.r_new and memory.count[j] >= cfg.shadow_min_n:
                guess = 1 if memory.stats(j)[0] > 0 else -1
            pending.append((t, j, guess))
    return pd.DataFrame({"accepted": accepted, "pred_sign": sign}, index=home.index)


def ask_agent(home: pd.DataFrame, home_states: pd.DataFrame, other: pd.DataFrame, other_states: pd.DataFrame,
              cfg: Config) -> pd.DataFrame:
    """The original agent + price action: learn from home, decide for other. Returns the columns of run_rl_agent that
    trend_following and signal_positions use."""
    if cfg.rl_reward != "simple" or not cfg.rl_pa:
        raise ValueError("only the original agent + price action can be asked (rl_reward='simple', rl_pa=True)")
    if not home.index.equals(other.index):
        raise ValueError("both markets must have the same dates")
    n, y = len(home), home["y"].to_numpy()
    learnable, askable = valid_rows(home), valid_rows(other)
    codes, names = pd.factorize(pd.concat([home_states["state"], other_states["state"]]))
    reading = pd.concat([home_states["price_action"], other_states["price_action"]])
    subs, sub_names = pd.factorize(pd.Series(list(zip(codes, reading))))
    w, sy, syy = (np.zeros(len(names)) for _ in range(3))                  # per state, as in run_rl_agent
    pw, py = np.zeros(len(sub_names)), np.zeros(len(sub_names))            # per (state, price action)
    d, n0, z, c = cfg.rl_decay, cfg.rl_prior_n, cfg.rl_confidence_z, cfg.rl_cost
    action, pending = np.zeros(n), deque()
    for t in range(n):
        while pending and pending[0] + cfg.h <= t:
            s = pending.popleft()
            if not np.isnan(y[s]):
                j, i = codes[s], subs[s]
                w[j] = d * w[j] + 1; sy[j] = d * sy[j] + y[s]; syy[j] = d * syy[j] + y[s] ** 2
                pw[i] = d * pw[i] + 1; py[i] = d * py[i] + y[s]
        if learnable[t]:
            pending.append(t)
        if askable[t]:
            j, i = codes[n + t], subs[n + t]
            mean = sy[j] / (w[j] + n0)
            var = max((syy[j] + n0) / (w[j] + n0) - mean * mean, 1e-6)
            g = cfg.pa_prior_days / (pw[i] + cfg.pa_prior_days)
            se = math.sqrt(g * g * var / (w[j] + n0) + (1 - g) ** 2 * var / max(pw[i], 1.0))
            mean = g * mean + (1 - g) * py[i] / max(pw[i], 1e-9)
            action[t] = 1 if mean - z * se > c else -1 if -mean - z * se > c else 0
    reading = other_states["price_action"]
    return pd.DataFrame({
        "state": other_states["state"], "action": np.select([action > 0, action < 0], ["long", "short"], "cash"),
        "pred_sign": np.where(action != 0, action, 1.0), "valid": askable, "accepted": askable & (action != 0),
        "close_long": reading.str.contains("downtrend") & (action <= 0),
        "close_short": (reading.str.contains("uptrend") | other_states["buy_signal"].astype(bool)) & (action >= 0)},
        index=other.index)
