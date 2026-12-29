"""$10,000 account trading Micro E-mini Nasdaq-100 futures, marked to market daily."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import (COMMISSION_PER_SIDE, MARGIN_RATE, MAX_SINGLE_LEVERAGE, SLIPPAGE_TICKS,
                     START_CAPITAL)


def signal_positions(run: pd.DataFrame, h: int, long_only: bool = False, short_h: int | None = None,
                     stop_short: np.ndarray | None = None, stop_long: np.ndarray | None = None,
                     long_h: np.ndarray | None = None) -> np.ndarray:
    """Direction held from each close to the next: the latest accepted decision made within the
    last h days (most recent wins), else flat. With h = 5 a trade is held for 5 days unless a newer
    decision replaces it. long_only: short signals become cash. short_h: days a short is held, if not h.
    stop_short, stop_long: days on which an open short or long is closed at the close.
    long_h: days a long is held, one number for each day, taken on the day of the signal; if not given, h."""
    short_h = h if short_h is None else short_h
    long_h = np.full(len(run), h) if long_h is None else long_h
    acc = run["accepted"].to_numpy()
    sign = np.nan_to_num(run["pred_sign"].to_numpy())
    pos = np.zeros(len(run))
    last_t, last_d, window = -10 ** 9, 0.0, 0
    for t in range(len(run)):
        if acc[t]:
            last_t, last_d = t, sign[t]
            window = short_h if last_d < 0 else long_h[t]
        if stop_short is not None and stop_short[t] and last_d < 0:
            last_t = -10 ** 9
        if stop_long is not None and stop_long[t] and last_d > 0:
            last_t = -10 ** 9
        d = last_d if t - last_t < window else 0.0
        pos[t] = max(d, 0.0) if long_only else d
    return pos


def layered_positions(run: pd.DataFrame, cfg: Config, stop_short: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Direction and share of the normal size held from each close to the next.

    A long has up to two layers, each with its own window: the big uptrend holds rk_trend_size of the normal
    size, and a learned signal lifts it to the full size, for rw_high_h days at high confidence and rw_long_h
    days otherwise. A new signal never shortens a window. A short closes every long, a long closes a short."""
    acc, sign = run["accepted"].to_numpy(bool), np.nan_to_num(run["pred_sign"].to_numpy())
    learned = (run["decided_by"] == "learned signal").to_numpy()
    high, up = run["high_confidence"].to_numpy(bool), run["big_uptrend"].to_numpy(bool)
    direction, share = np.zeros(len(run)), np.ones(len(run))
    signal_end = trend_end = short_end = -1                       # first day on which each layer is gone
    for t in range(len(run)):
        if acc[t] and sign[t] < 0:
            short_end, signal_end, trend_end = t + cfg.rw_short_h, -1, -1
        elif acc[t] and sign[t] > 0:
            short_end = -1
            if learned[t]:
                signal_end = max(signal_end, t + (cfg.rw_high_h if high[t] else cfg.rw_long_h))
            if up[t]:
                trend_end = t + cfg.rw_trend_h
        if stop_short is not None and stop_short[t]:
            short_end = -1
        if t < short_end:
            direction[t] = -1.0
        elif t < signal_end:
            direction[t] = 1.0
        elif t < trend_end:
            direction[t], share[t] = 1.0, cfg.rk_trend_size
    return direction, share


def cost_per_side(spec: dict) -> float:
    return spec.get("commission", COMMISSION_PER_SIDE) + SLIPPAGE_TICKS * spec["tick"] * spec["mult"]


def account_summary(eq_s: pd.Series, held: pd.Series, trades: list, costs: float, max_lev: float,
                    start: float) -> dict:
    """Performance figures of a daily equity curve; `held` = signed contracts per day."""
    rets = eq_s.pct_change().dropna()
    dd = eq_s / eq_s.cummax() - 1
    years = max(len(eq_s) / 252, 1e-9)
    final = float(eq_s.iloc[-1])
    trades = np.array(trades)
    return {"equity": eq_s, "held": held,
            "final_equity": final, "total_return": final / start - 1,
            "cagr": (final / start) ** (1 / years) - 1 if final > 0 else -1.0,
            "max_drawdown": float(dd.min()),
            "sharpe": float(rets.mean() / (rets.std() + 1e-12) * math.sqrt(252)),
            "trades": int(len(trades)), "win_rate": float((trades > 0).mean()) if len(trades) else np.nan,
            "costs": costs, "time_in_market": float((held != 0).mean()),
            "days_long": int((held > 0).sum()), "days_short": int((held < 0).sum()),
            "max_leverage": max_lev}


def futures_backtest(close: pd.Series, direction: np.ndarray, spec: dict, start: float = START_CAPITAL,
                     rebalance_monthly: bool = False, dividends: pd.Series | None = None) -> dict:
    """Daily mark-to-market futures account.

    * When the wanted direction changes: close the old position, open n = floor(equity / (price * mult))
      contracts. If that is 0, one contract is still allowed when its value is <= 5 x equity
      and equity covers the margin; otherwise stay flat.
    * P&L from close t to t+1 = n * direction * mult * (P[t+1] - P[t]).
    * Costs per contract per side = $1.25 commission + 1 tick slippage.
    * rebalance_monthly (buy & hold): resize the contract count on the first trading day of each month.
    * dividends (per share, on the ex-date): received by a long position, paid by a short one.
    * A fractional direction (grid trading, e.g. 0.5 = half position) scales the contract count; the
      count is changed whenever the grid level changes.
    """
    px = close.to_numpy(float)
    n_days = len(px)
    mult, per_side = spec["mult"], cost_per_side(spec)
    div = np.zeros(n_days) if dividends is None else dividends.reindex(close.index).fillna(0.0).to_numpy()
    eq = np.empty(n_days); eq[0] = start
    held = np.zeros(n_days)
    cur_n, cur_d, cur_size = 0, 0.0, 0.0
    costs = 0.0
    trades, entry_eq = [], None
    months = close.index.to_period("M")
    equity = start
    max_lev = 0.0
    for t in range(n_days):
        notional = px[t] * mult
        margin = MARGIN_RATE * notional
        raw = direction[t] if equity > margin else 0.0
        want, size = float(np.sign(raw)), abs(float(raw))    # direction, and fraction of a full position
        target_n = 0
        if want != 0:
            full_n = int(equity // notional)
            target_n = int(round(size * full_n))
            if target_n < 1 and size >= 0.5 and notional <= MAX_SINGLE_LEVERAGE * equity:
                target_n = 1
            if target_n == 0 and want != cur_d:      # can't afford to OPEN; an open position is kept
                want = 0.0
        resize = rebalance_monthly and t > 0 and months[t] != months[t - 1] and want == cur_d and want != 0
        regrid = want != 0 and want == cur_d and size != cur_size and target_n != cur_n   # grid level changed
        if want != cur_d or resize or regrid:
            new_n = target_n
            if want != cur_d:
                traded = cur_n + new_n
                if cur_n > 0 and entry_eq is not None:
                    trades.append(equity - entry_eq)
                entry_eq = equity if new_n > 0 else None
            else:
                traded = abs(new_n - cur_n)
            c = traded * per_side
            equity -= c; costs += c
            cur_n, cur_d = new_n, want if new_n > 0 else 0.0
        cur_size = size
        held[t] = cur_n * cur_d
        if cur_n and equity > 0:
            max_lev = max(max_lev, cur_n * notional / equity)
        if t + 1 < n_days:
            equity += held[t] * mult * (px[t + 1] + div[t + 1] - px[t])
            eq[t + 1] = equity
    if cur_n > 0 and entry_eq is not None:
        trades.append(equity - entry_eq)
    return account_summary(pd.Series(eq, index=close.index), pd.Series(held, index=close.index),
                           trades, costs, max_lev, start)
