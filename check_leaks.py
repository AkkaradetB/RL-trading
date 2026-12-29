"""Data-leak check of the full model (the drawdown agent and its position sizes), of the version trained per
market regime, of the original agent with and without price action, with trend following and with more shorts, of the
multi-position model, of the model that selects between simple algorithms and of the hourly model.

    python3 check_leaks.py

1. Fake future: after a random date every price, candle and other market series is replaced by made-up
   numbers. If any decision, position or account value up to that date changes, the model saw the future.
2. Late trading: every decision is carried out one trading day later. The model decides from a day's close
   and trades at that same close; if results only held up that way, they could not be reached in practice.
The hourly model gets the same two tests by the hour.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from compare_rewards import DATA, total_return
from src.backtest import futures_backtest, signal_positions
from src.config import QQQ_SPEC, Config
from src.data import load_hourly, load_real, load_real_ohlc
from src.fast_trading import fast_backtest, holding_periods
from src.features import build_features
from src.memory_model import run_memory_model
from src.position_book import multi_position, run_position_book
from src.risk_policy import run_risk_policy
from src.rl_agent import rl_states, run_rl_agent
from src.short_signals import add_shorts, short_entries, short_positions
from src.trend_following import add_trend, trend_positions
from src.signal_selector import algorithm_signals, run_signal_selector, signal_selection

DATES = 24
BASE = replace(Config(h=5), r_gate=0.55, t_min=2.0)           # the gate compare_rewards.py picks on 2000-2012
FULL = replace(BASE, rl_reward="drawdown")
MODELS = {"full model": FULL, "trained per market regime": replace(FULL, rg_split=True, rw_trend=False),
          "original agent": BASE, "original agent + price action": replace(BASE, rl_pa=True),
          "original agent + price action + trend": replace(BASE, rl_pa=True, tf_average=200),
          "original agent + price action, more shorts": replace(BASE, rl_pa=True, sh_entries=True),
          "original agent + price action, more shorts, 5-day hold": replace(BASE, rl_pa=True, sh_entries=True, sh_long_hold=()),
          "multi-position model": multi_position(BASE), "algo signals + RL": signal_selection(BASE)}


def run(cut: str | None):
    close, qqq, cross = load_real(DATA)
    candles = load_real_ohlc(DATA)
    if cut is not None:
        rng = np.random.default_rng(int(cut.replace("-", "")))
        after = close.index > cut
        fake = close[~after].iloc[-1] * np.exp(np.cumsum(rng.normal(-0.002, 0.03, int(after.sum()))))
        ratio = fake / close[after].to_numpy()
        close, qqq, candles = close.copy(), qqq.copy(), candles.copy()
        close[after] = fake
        qqq.loc[after, "close"] = qqq.loc[after, "close"].to_numpy() * ratio
        for col in ("open", "high", "low", "close"):
            candles.loc[after, col] = candles.loc[after, col].to_numpy() * ratio
        shifted = {}
        for name, (kind, series) in cross.items():
            series, late = series.copy(), series.index > cut
            series[late] = series[late] * np.exp(rng.normal(0, 0.3, int(late.sum())))
            shifted[name] = (kind, series)
        cross = shifted
    feat = build_features(close, BASE, cross)
    memory, _ = run_memory_model(feat, BASE)
    traded = total_return(qqq["close"].to_numpy(float), qqq["dividend"].to_numpy(float))
    states, money = rl_states(feat, memory, BASE, candles), {"rates": cross["rates"][1], "dividends": qqq["dividend"]}
    signals = algorithm_signals(feat, states, signal_selection(BASE), candles)
    return {name: trade(feat, states, signals, candles, qqq["close"], traded, money, cfg, cut) for name, cfg in MODELS.items()}


def trade_account(px, rl, cfg, money):
    if cfg.pb_positions:
        return run_position_book(px, rl, QQQ_SPEC, cfg, dividends=money["dividends"])
    if cfg.rl_reward == "drawdown":
        return run_risk_policy(px, rl, QQQ_SPEC, cfg, **money)
    if cfg.tf_average:
        return futures_backtest(px, trend_positions(rl, cfg), QQQ_SPEC, rebalance_monthly=True, dividends=money["dividends"])
    if cfg.sh_entries:
        return futures_backtest(px, short_positions(rl, cfg), QQQ_SPEC, rebalance_monthly=True, dividends=money["dividends"])
    stops = {f"stop_{s}": rl[f"close_{s}"].to_numpy(bool) for s in ("long", "short") if cfg.rl_pa}
    return futures_backtest(px, signal_positions(rl, cfg.h, **stops), QQQ_SPEC, rebalance_monthly=True,
                            dividends=money["dividends"])


def trade(feat, states, signals, candles, prices, traded, money, cfg, cut):
    if cfg.sg_select:
        rl, sizes, expected = run_signal_selector(feat, states, signals, cfg, traded)
        rl = rl.join(sizes.add_prefix("size: ")).join(expected.add_prefix("value: ")).join(signals).join(states[["model", "mom"]])
    else:
        rl, _ = run_rl_agent(feat, states, cfg, traded=traded)
    if cfg.tf_average:
        rl = add_trend(rl, feat["close"], cfg)
    if cfg.sh_entries:
        rl = add_shorts(rl, candles, states, prices, traded, cfg, QQQ_SPEC).join(short_entries(candles, cfg))
    rl = rl[rl["valid"]]
    px = prices.reindex(rl.index)
    account = trade_account(px, rl, cfg, money)
    late = {}
    if cut is None:
        for a, b in (("2003-08-29", "2017-12-31"), ("2018-01-01", "2026-12-31")):
            for name, r in (("same day", rl), ("next day", rl.shift(1).iloc[1:].infer_objects())):
                r = r.loc[a:b].astype({c: bool for c in rl.columns if rl[c].dtype == bool})
                late[a[:4] + "-" + b[:4], name] = trade_account(px.reindex(r.index), r, cfg, money)
    late = {k: (v["final_equity"], v["max_drawdown"]) for k, v in late.items()}
    # y and fwd_ret are the outcomes the agent learns from later, so they do lie in the future
    return rl.drop(columns=["y", "fwd_ret"]), account["held"], account["equity"], late


def fast_fake(night: pd.Series, js: list[int], seed: int) -> list:
    """For each hourly bar j: make up every later hourly bar, daily price and overnight position, and compare."""
    cfg, bars, qqq = MODELS["original agent + price action + trend"], load_hourly(DATA), load_real(DATA)[1]
    real = holding_periods(bars, qqq, night, cfg)
    value = fast_backtest(real, QQQ_SPEC, 10_000.0)["value"]
    rng, out = np.random.default_rng(seed), []
    day_of = pd.DatetimeIndex(bars.index.tz_localize(None).normalize())
    for j in js:
        today, fake_bars, fake_qqq, fake_night = day_of[j], bars.copy(), qqq.copy(), night.copy()
        seen = int((day_of[:j + 1] == today).sum())                # bars of that day that are real
        whole = seen == int((day_of == today).sum())
        after = np.arange(len(bars)) > j
        steps = pd.Series(rng.normal(0, 0.01, int(after.sum()))).groupby(day_of[after]).cumsum()     # starts anew each day
        prices = ["open", "high", "low", "close"]
        fake_bars.loc[after, prices] = bars.loc[after, prices].to_numpy() * np.exp(steps.to_numpy())[:, None]
        late = qqq.index > today if whole else qqq.index >= today
        fake_qqq.loc[late, ["open", "close"]] *= np.exp(rng.normal(0, 0.02, int(late.sum())))[:, None]
        late = night.index > today if whole else night.index >= today
        fake_night[late] = rng.choice([-1.0, 0.0, 1.0], int(late.sum()))
        fake = holding_periods(fake_bars, fake_qqq, fake_night, cfg)
        known = (real["day"] < today) | ((real["day"] == today) & (real["slot"] <= seen + 1))
        done = (real["day"] < today) | ((real["day"] == today) & (real["slot"] <= seen))
        cols = ["start", "night", "open", "last_close", "top", "bottom", "zone", "position"]
        same = real.loc[known, cols].equals(fake.loc[known, cols]) and np.allclose(
            value[done], fast_backtest(fake, QQQ_SPEC, 10_000.0)["value"][done])
        out.append((str(bars.index[j]), same, (real.loc[~known, "position"] != fake.loc[~known, "position"]).mean()))
    return out


def fast_check(night: pd.Series) -> bool:
    """The hourly model: from a random hour on, every hourly bar, daily price and overnight position is made up."""
    cfg, bars, qqq = MODELS["original agent + price action + trend"], load_hourly(DATA), load_real(DATA)[1]
    hours = sorted(np.random.default_rng(11).choice(np.arange(200, len(bars) - 50), DATES, replace=False).tolist())
    with ProcessPoolExecutor(6) as pool:
        tests = [t for part in pool.map(fast_fake, [night] * 6, [hours[k::6] for k in range(6)], range(6)) for t in part]
    leaks = [hour for hour, same, _ in tests if not same]
    print(f"[{'FAIL' if leaks else 'PASS'}] fast hourly model: fake future after {len(tests)} random hours: "
          + (f"the past changed at {', '.join(leaks)}" if leaks else "no earlier decision, position or account value changed"))
    print(f"       after those hours {np.mean([m for *_, m in tests]):.0%} of positions did change, so the fake prices were really used")
    real = holding_periods(bars, qqq, night, cfg)
    for a, b in (("2014-02-03", "2021-12-31"), ("2022-01-01", "2024-12-31"), ("2025-01-01", "2026-12-31")):
        part = real[(real["day"] >= a) & (real["day"] <= b)].reset_index(drop=True)
        slow = part["position"].shift(1).where(part["slot"] > 2, 0.0).where(
            (part["slot"] > 0) & (part["zone"] != "not ready"), part["position"])
        for word, p in (("on time", part), ("one hour late", part.assign(position=slow))):
            equity = np.r_[10_000.0, fast_backtest(p, QQQ_SPEC, 10_000.0)["equity"]]
            print(f"       {a[:4]}-{b[:4]}, day trades {word:13s}: $10,000 -> ${equity[-1]:,.0f}, "
                  f"max drawdown {(equity / np.maximum.accumulate(equity) - 1).min():.1%}")
    return not leaks


def main() -> bool:
    days = load_real(DATA)[0].loc["2004":].index[:-10]
    cuts = sorted(str(pd.Timestamp(d).date()) for d in np.random.default_rng(5).choice(days, DATES, replace=False))
    with ProcessPoolExecutor(6) as pool:
        real, *fakes = pool.map(run, [None, *cuts])
    ok = [report(name, cuts, real[name], [f[name] for f in fakes]) for name in MODELS]
    return all([*ok, fast_check(np.sign(real["original agent + price action + trend"][1]))])


def report(name, cuts, real, others) -> bool:
    rl, held, equity, late = real
    leaks, moved = [], []
    for cut, (rl2, held2, equity2, _) in zip(cuts, others):
        same = (rl.loc[:cut].equals(rl2.loc[:cut]) and held.loc[:cut].equals(held2.loc[:cut])
                and np.allclose(equity.loc[:cut], equity2.loc[:cut]))
        if not same:
            leaks.append(cut)
        moved.append((rl["action"].loc[cut:].iloc[1:] != rl2["action"].loc[cut:].iloc[1:]).mean())
    print(f"[{'FAIL' if leaks else 'PASS'}] {name}: fake future after {DATES} random dates: "
          + (f"the past changed at {', '.join(leaks)}" if leaks else "no earlier decision, position or account value changed"))
    print(f"       after those dates {np.mean(moved):.0%} of decisions did change, so the fake prices were really used")
    for (period, day), (final, dd) in late.items():
        print(f"       {period}, traded the {day:8s}: $10,000 -> ${final:,.0f}, max drawdown {dd:.1%}")
    return not leaks


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
