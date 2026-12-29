"""Everything new_dashboard.html shows: every model's account, started with $10,000 before each year since 2003.

An account that starts in year Y begins at the last close before Y (2003: the first day the agent could trade). Any
period from Y to a later year is the first part of that account, so the page shows exact accounts for every choice of
years without running a backtest itself. Accounts are stored as daily changes of round(100,000 x ln(account)).
"""
from __future__ import annotations

import base64
import json

import numpy as np
import pandas as pd

from .backtest import cost_per_side, futures_backtest
from .config import QQQ_SPEC
from .fast_trading import fast_backtest

START = 10_000.0


def _pack(values, kind: str) -> str:
    return base64.b64encode(np.asarray(values).astype(kind).tobytes()).decode()


def _account(equity: np.ndarray) -> str:
    steps = np.diff(np.round(1e5 * np.log(equity / START)))
    if len(steps) and np.abs(steps).max() > 32_000:
        raise ValueError("a daily change is too large to store")
    return _pack(steps, "<i2")


def _by_year(held: np.ndarray, years: np.ndarray, first: int, last: int) -> tuple[list, list]:
    """Orders and costs in each year; held = shares after each decision."""
    traded = np.abs(np.diff(held, prepend=0.0))
    return ([int((traded[years == y] > 0).sum()) for y in range(first, last + 1)],
            [round(float(traded[years == y].sum()) * cost_per_side(QQQ_SPEC), 2) for y in range(first, last + 1)])


def save_history(path: str, *args, **kwargs) -> None:
    """Write history(...) to a file."""
    with open(path, "w") as f:
        json.dump(history(*args, **kwargs), f, separators=(",", ":"))


def history(qqq: pd.DataFrame, positions: dict, accounts: dict, periods: pd.DataFrame, now: list,
            hourly_from: str = "2014-02-03") -> dict:
    """positions = model -> share of the account held after each close (-1 to 1), for models without their own sizing.
    accounts = model -> function(days) that runs the model from the first of these days.
    periods = holding_periods(...) of the hourly model. now = one row per model for the table of latest signals.
    hourly_from = first day of the hourly model: it needs 14 days of hourly prices before it."""
    days = next(iter(positions.values())).index
    px, year = qqq["close"].reindex(days), days.year.to_numpy()
    first_year, last_year = int(year[0]), int(year[-1])
    starts = {y: max(int(np.searchsorted(year, y)) - 1, 0) for y in range(first_year, last_year + 1)}
    models = {}

    def add(name, y, equity, orders, costs, size=None):
        m = models.setdefault(name, {"first": y, "account": {}, "orders": {}, "costs": {}})
        m["account"][y], m["orders"][y], m["costs"][y] = _account(equity), orders, costs
        if size is not None:
            m.setdefault("size", {})[y] = _pack(np.clip(np.round(100 * size), -100, 100), "i1")

    for y, s in starts.items():
        d = days[s:]
        # the first order of an account is made at the last close of the year before: count it in the first year
        order_year = np.maximum(year[s:], y)
        for name, side in positions.items():
            r = futures_backtest(px[d], side[d].to_numpy(), QQQ_SPEC, START, rebalance_monthly=True, dividends=qqq["dividend"])
            add(name, y, r["equity"].to_numpy(), *_by_year(r["held"].to_numpy(), order_year, y, last_year))
        for name, run in accounts.items():
            r = run(d)
            add(name, y, r["equity"].to_numpy(), *_by_year(r["held"].to_numpy(), order_year, y, last_year),
                (r["held"] * px[d] / r["equity"]).to_numpy())
    for name, side in positions.items():
        models[name]["side"] = _pack(np.round(100 * side), "i1")

    ready = periods[periods["day"] >= hourly_from].reset_index(drop=True)
    for y in range(int(hourly_from[:4]), last_year + 1):
        part = ready[ready["day"].dt.year >= y].reset_index(drop=True)
        r = fast_backtest(part, QQQ_SPEC, START)
        if not part["day"].drop_duplicates().isin(days).all() or len(r["equity"]) != (days >= part["day"].iloc[0]).sum():
            raise ValueError("the hourly model skips trading days")
        add("fast", y, np.r_[START, r["equity"].to_numpy()], *_by_year(r["held"], part["day"].dt.year.to_numpy(), y, last_year))
    models["fast"]["start"] = int(days.get_loc(ready["day"].iloc[0])) - 1             # its first year starts later

    return {"dates": [str(d.date()) for d in days], "price": _pack(px, "<f4"), "starts": starts, "last_year": last_year,
            "models": models, "now": now,
            "hours": {"day": _pack(days.get_indexer(ready["day"]), "<u2"), "slot": _pack(ready["slot"], "u1"),
                      "price": _pack(ready["start"], "<f4"), "end": float(ready["end"].iloc[-1]),
                      "side": _pack(ready["position"], "i1"), "top": _pack(ready["top"], "<f4"), "bottom": _pack(ready["bottom"], "<f4")}}


def latest_signal(name: str, side: pd.Series, action: pd.Series, hold, px: pd.Series, size: float | None = None,
                  stays: str = "") -> dict:
    """What a one-position model holds after the last close. side = share of the account, action = its daily decision, hold = days a signal lasts
    (a number, or a series with one number per day), stays = text to use instead of the day count."""
    size = float(side.iloc[-1]) if size is None else size
    side = np.sign(side)
    now, t = float(side.iloc[-1]), len(side) - 1
    row = {"model": name, "side": int(now), "size": round(abs(size), 2), "since": None, "result": None, "next": "stays in cash"}
    if now == 0:
        return row
    change = np.flatnonzero(side.to_numpy() != now)
    opened = int(change[-1]) + 1 if len(change) else 0
    last = int(np.flatnonzero(action.reindex(side.index).to_numpy() == ("long" if now > 0 else "short"))[-1])
    left = int(hold.reindex(side.index).iloc[last] if isinstance(hold, pd.Series) else hold) + last - t
    row.update(since=str(side.index[opened].date()), result=round(now * float(px.iloc[-1] / px[side.index[opened]] - 1), 4),
               next=stays or f"{'sells' if now > 0 else 'buys back'} in {left} trading day{'' if left == 1 else 's'}")
    return row


def latest_positions(name: str, run: dict, px: pd.Series) -> dict:
    """The same for a model with several open positions."""
    p = run["positions"][run["positions"]["closed"].isna()]
    size = float(run["held"].iloc[-1] * px.iloc[-1] / run["equity"].iloc[-1])
    if not len(p):
        return {"model": name, "side": 0, "size": 0, "since": None, "result": None, "next": "stays in cash"}
    left = [str(int(n)) for n in sorted(set(p["days_left"]))]
    left = left[0] if len(left) == 1 else ", ".join(left[:-1]) + " and " + left[-1]
    return {"model": name, "side": int(np.sign(size)), "size": round(abs(size), 2), "since": str(p["opened"].min().date()),
            "result": round(float((p["shares"] * p["result"]).sum() / p["shares"].sum()), 4),
            "next": f"closes {len(p)} position{'' if len(p) == 1 else 's'} in {left} trading day{'' if left == '1' else 's'}"}
