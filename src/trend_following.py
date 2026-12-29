"""Trend following on top of the original agent + price action.

    up trend     the Nasdaq-100 closes above its tf_average-day average (200): always long, full size
    otherwise    the agent decides as before: long, cash or short

So in an up trend the model no longer waits in cash or shorts. Averages of 150 to 250 days gave similar results in
2003-2017; fast rules, such as 20- or 55-day breakouts, helped much less.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import signal_positions
from .config import Config


def add_trend(run: pd.DataFrame, close: pd.Series, cfg: Config) -> pd.DataFrame:
    """run = the original agent + price action (run_rl_agent with rl_pa) on all days of close. Returns it with the
    model's own action and the columns agent_action, trend_up and trend_gap (distance from the average)."""
    if not run.index.equals(close.index):
        raise ValueError("run and closes must have the same dates")
    average = close.rolling(cfg.tf_average).mean()
    out = run.copy()
    out["agent_action"] = run["action"]
    out["trend_up"] = (close > average).to_numpy()
    out["trend_gap"] = (close / average - 1).to_numpy()
    out["action"] = np.where(out["trend_up"] & run["valid"], "long", run["action"])
    return out


def trend_positions(run: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Direction held after each close. The agent's own trades keep running underneath and take over when the trend ends."""
    agent = signal_positions(run, cfg.h, stop_short=run["close_short"].to_numpy(bool),
                             stop_long=run["close_long"].to_numpy(bool))
    return np.where(run["trend_up"], 1.0, agent)
