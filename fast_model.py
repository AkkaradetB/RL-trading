"""A copy of src/fast_trading.py that runs on its own: python fast_model.py [first year] [last year]
The dashboards still use src/fast_trading.py, so changes here do not affect them.

Fast trading: the trend model's position overnight, hourly breakout trades during the day.

    overnight   from the close to the next open: the position of the original agent + price action + trend
    first hour  cash
    then        at the end of every hour the price is compared with its normal range for that time of day: the average
                distance from the open at that hour over the last ft_days days (14), around the open and the last close
                (the "noise area" of published intraday trend studies). Above it: long. Below it: short. Inside: cash.
    close       every day trade ends; the overnight position starts again

Trades are made at real prices: the open, the hourly closes and the official close, $0.03 per share each. This is
hourly trading, not high-frequency trading in milliseconds: that needs tick data and an exchange connection.
The version was chosen on April-December 2024. On days without hourly prices it holds the overnight position all day.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from src.backtest import cost_per_side
from src.config import QQQ_SPEC, Config
from src.data import load_hourly, load_real, load_real_ohlc
from src.features import build_features
from src.memory_model import run_memory_model
from src.rl_agent import rl_states, run_rl_agent
from src.trend_following import add_trend, trend_positions

ZONES = ("below", "inside", "above", "overnight", "first hour", "not ready")


def holding_periods(bars: pd.DataFrame, qqq: pd.DataFrame, night: pd.Series, cfg: Config) -> pd.DataFrame:
    """One row per holding period: overnight (slot 0), then one per hourly bar. All columns but `end` and `dividend`
    are known at the start of the period. night = position decided at each daily close."""
    day = pd.DatetimeIndex(bars.index.tz_localize(None).normalize())
    previous, held = qqq["close"].shift(1), night.reindex(qqq.index).shift(1)
    rows = []
    hours = dict(list(bars.groupby(day)))
    for d in qqq.loc[day[0]:day[-1]].index:
        if np.isnan(previous[d]) or np.isnan(held[d]):
            continue
        if d not in hours:
            begin = qqq.at[d, "open"]
            rows += [(d, 0, "close", previous[d], begin, qqq.at[d, "dividend"], held[d], begin, previous[d]),
                     (d, 1, "09:30", begin, qqq.at[d, "close"], 0.0, held[d], begin, previous[d])]
            continue
        g = hours[d]
        edge = np.r_[g["open"].iloc[0], g["close"].to_numpy()]
        edge[-1] = qqq.at[d, "close"]                              # the last trade is at the official close
        time = [t.strftime("%H:%M") for t in g.index]
        rows.append((d, 0, "close", previous[d], edge[0], qqq.at[d, "dividend"], held[d], edge[0], previous[d]))
        rows += [(d, k + 1, time[k], edge[k], edge[k + 1], 0.0, held[d], edge[0], previous[d]) for k in range(len(g))]
    p = pd.DataFrame(rows, columns=["day", "slot", "time", "start", "end", "dividend", "night", "open", "last_close"])
    away = (p["start"] / p["open"] - 1).abs().where(p["slot"] > 1)
    noise = away.groupby(p["slot"]).transform(lambda x: x.rolling(cfg.ft_days).mean().shift(1))      # earlier days only
    p["top"] = p[["open", "last_close"]].max(axis=1) * (1 + cfg.ft_width * noise)
    p["bottom"] = p[["open", "last_close"]].min(axis=1) * (1 - cfg.ft_width * noise)
    ready = p["day"].map(p[p["slot"] == 2].set_index("day")["top"].notna()).fillna(False).astype(bool)
    p["zone"] = np.select([p["slot"] == 0, ~ready, p["slot"] == 1, p["start"] > p["top"], p["start"] < p["bottom"]],
                          ["overnight", "not ready", "first hour", "above", "below"], "inside")
    p["position"] = np.select([p["zone"].isin(["overnight", "not ready"]), p["zone"] == "above", p["zone"] == "below"],
                              [p["night"], 1.0, -1.0], 0.0)
    return p


def fast_backtest(p: pd.DataFrame, spec: dict, start: float) -> dict:
    """Trade p["position"] with the whole account. Returns the account after each period, its daily values, the
    shares held and one row per trade."""
    fee = cost_per_side(spec)
    begin, end, dividend, want = (p[c].to_numpy(float) for c in ("start", "end", "dividend", "position"))
    month = p["day"].dt.to_period("M").to_numpy()
    equity, shares, side, costs = start, 0, 0.0, 0.0
    value, held, trades, trade = np.empty(len(p)), np.zeros(len(p), int), [], None
    for t in range(len(p)):
        change = want[t] != side
        if change or (want[t] != 0 and t and month[t] != month[t - 1]):
            new = int(equity // begin[t]) * int(want[t])
            paid = abs(new - shares) * fee
            if change and trade is not None:
                trades.append({**trade, "last": t, "exit": begin[t]})
                trade = None
            if change and want[t] != 0:
                trade = {"first": t, "side": int(want[t]), "shares": abs(new), "entry": begin[t]}
            equity, costs, shares, side = equity - paid, costs + paid, new, want[t]
        equity += shares * (end[t] + dividend[t] - begin[t])
        value[t], held[t] = equity, shares
    if trade is not None:
        trades.append({**trade, "last": len(p), "exit": end[-1]})
    trades = pd.DataFrame(trades, columns=["first", "side", "shares", "entry", "last", "exit"])
    trades["result"] = trades["side"] * (trades["exit"] / trades["entry"] - 1)
    daily = pd.Series(value, pd.DatetimeIndex(p["day"])).groupby(level=0).last()
    return {"value": value, "held": held, "equity": daily, "costs": costs, "trades": trades}


DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
START = 10_000.0
# the settings of the fast model; change them here
CFG = replace(Config(h=5), r_gate=0.55, t_min=2.0, rl_pa=True, tf_average=200,       # overnight: original agent + price action + trend
              ft_days=14, ft_width=1.0)                                              # by day: hourly breakouts


def overnight_positions(cfg: Config) -> tuple[pd.DataFrame, pd.Series]:
    """QQQ's daily prices and the trend model's position after each close: 1 long, 0 cash, -1 short."""
    close, qqq, cross = load_real(DATA)
    feat = build_features(close, cfg, cross)
    memory, _ = run_memory_model(feat, cfg)
    agent, _ = run_rl_agent(feat, rl_states(feat, memory, cfg, load_real_ohlc(DATA)), cfg)
    run = add_trend(agent, close, cfg)
    run = run[run["valid"]]                                                          # days the agent has enough history for
    return qqq, pd.Series(trend_positions(run, cfg), run.index)


def main(first: int = 2018, last: int = 2026) -> None:
    first = max(first, 2014)                                                         # hourly prices start in 2014
    qqq, night = overnight_positions(CFG)
    periods = holding_periods(load_hourly(DATA), qqq, night, CFG)
    periods = periods[periods["day"] >= "2014-02-03"]                                # the first day with 14 days before it
    year = periods["day"].dt.year

    def report(name, p):
        r = fast_backtest(p.reset_index(drop=True), QQQ_SPEC, START)
        equity = np.r_[START, r["equity"]]
        fall = (equity / np.maximum.accumulate(equity) - 1).min()
        print(f"{name:>10}  ${equity[-1]:>9,.0f}  {fall:>14.1%}  {len(r['trades']):>6}  ${r['costs']:>7,.0f}")

    print(f"{'years':>10}  {'$10,000 is':>10}  {'worst drawdown':>14}  {'trades':>6}  {'costs':>8}")
    report(f"{first}-{last}", periods[(year >= first) & (year <= last)])
    for y in range(first, last + 1):
        report(str(y), periods[year == y])


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
