"""Fast trading: the trend model's position overnight, hourly breakout trades during the day.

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

import numpy as np
import pandas as pd

from .backtest import cost_per_side
from .config import Config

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
