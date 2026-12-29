"""Train the agent with the drawdown reward and compare it with the simple reward (y - c).

    python compare_rewards.py    -> results/drawdown_comparison.csv, drawdown_equity.csv,
                                    drawdown_size.csv, drawdown_decisions.csv, drawdown_policy.csv,
                                    drawdown_price_action.csv (daily candles and swings),
                                    multi_position_trades.csv (every position of the multi-position model),
                                    algo_signals.csv, algo_trades.csv and algo_table.csv (the same for the
                                    model that selects between simple algorithms), fast_*.csv (the hourly
                                    model since 2022, and 2014-2021), model_history.json (every model
                                    from every start year) and rebuilds dashboard.html and
                                    new_dashboard.html

Real market data only (data/real/, see download_data.py): the agents train on Nasdaq-100 index closes
and trade QQQ shares at QQQ's own closing prices, with its dividends. $10,000 account. The drawdown
agent never holds more than the account (1x). It is also run with leverage: n times the positions, up to
n x the account, where borrowed money costs T-bill + 1.5% a year.
The agent also reads price action from real daily candles (src/price_action.py).
2026 was unseen when the sizing was fixed; the account-gain term, price action, the short rule, the
position size and the holding windows were chosen later, on 2003-2017 only.
"same average size" cuts the simple reward's positions to the drawdown agent's average exposure: a
better reward has to beat that, not only the full-size version. "simple reward + price action" is the
original agent that also reads price action (rl_pa in src/config.py); "more shorts" replaces its learned
shorts by price-action entries with a 1-day window and holds longs for 5 to 20 days, longer in calm markets
(src/short_signals.py); "more shorts, 5-day hold" is the same with every long held 5 days. "+ trend" is the original
agent + price action, but always long while the index is above its 200-day average (src/trend_following.py), and the
fast model adds hourly trades during the day to it (src/fast_trading.py). "multi-position model" builds
on it with the drawdown reward and several small positions (src/position_book.py). In "algo signals + RL"
simple trading algorithms make the signals, and the agent only selects one and sets the position size
(src/signal_selector.py). It judges each algorithm by its record under today's price action, momentum
and memory-model signal; "before" is the same model with one record for all days. Two more tests: "score
sizing" gives high-scoring signals bigger positions, and "always long, same sizing" drops the agent's
direction and keeps only the volatility and drawdown sizing. Does not touch the outputs of run.py.
"""
from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pandas as pd

from run import DASHBOARD, DATA, OUT
from src.backtest import cost_per_side, futures_backtest, signal_positions
from src.config import QQQ_SPEC, SLIPPAGE_TICKS, SPLITS, Config
from src.dashboard import build_dashboard
from src.data import load_hourly, load_real, load_real_ohlc
from src.fast_trading import fast_backtest, holding_periods
from src.features import build_features
from src.memory_model import run_memory_model, tune_gate
from src.model_history import latest_positions, latest_signal, save_history
from src.new_dashboard import build_new_dashboard
from src.position_book import multi_position, run_position_book
from src.risk_policy import run_risk_policy, score_multiplier
from src.price_action import swing_labels
from src.reward import total_return
from src.rl_agent import rl_states, run_rl_agent
from src.short_signals import add_shorts, short_positions
from src.trend_following import add_trend, trend_positions
from src.signal_selector import ALGORITHMS, algorithm_signals, run_signal_selector, signal_selection

ABLATIONS = [
    ("  without price action", {"pa_readings": (), "rw_short_rule": False}),
    ("  learned shorts, no rule", {"rw_short_rule": False}),
    ("  without account-gain term", {"rw_account": 0.0}),
    ("  long or cash only", {"rw_short": False}),
    ("  trained per market regime", {"rg_split": True, "rw_trend": False}),
    ("  trained per market regime, with big-trend policy", {"rg_split": True, "rw_trend": True}),
    ("  with confidence holding", {"rw_confidence_hold": True}),
    ("  no big-trend policy", {"rw_trend": False}),
    ("  no lots, exact size", {"rk_lot": 0.0}),
    ("  drawdown limit 20%", {"rk_max_drawdown": 0.20}),
    ("  normal-size buys in big downtrends", {"rk_bear_long": 1.0}),
    ("  no extra shorts in big downtrends", {"rw_bear_short": False}),
    ("  no early exit from shorts", {"rw_short_exit": False}),
    ("  short held 5 days", {"rw_short_h": 5}),
    ("  short as easy as long", {"rw_short_rule": False, "rw_short_z": 1.0}),
    ("  without position-drawdown term", {"rw_drawdown": 0.0}),
    ("  without TP bonus and SL penalty", {"rw_tp_bonus": 0.0, "rw_sl_penalty": 0.0}),
    ("  without portfolio-drawdown term", {"rk_portfolio": False}),
    ("  long held 5 days", {"rw_long_h": 5}),
    ("  price action learns from 5 days", {"pa_h": 5}),
    ("  earlier version", {"rk_leverage": 1.5, "rw_long_h": 8, "rw_short_h": 4, "rw_bear_short": False,
                           "rw_trend": False, "rk_bear_long": 1.0, "rw_confidence_hold": False,
                           "rk_max_drawdown": 0.20, "rk_lot": 0.0}),
]
LEVERAGE = (1, 1.5, 2, 3, 5)
CHARTED = (1, 2)                                      # leverage levels drawn as lines on the dashboard
WINDOWS = {"train 2000-2012": SPLITS["train"], "validation 2013-2017": SPLITS["validation"],
           "stress 2018-2022": ("2018-01-01", "2022-12-31"),
           "test 2023-2024": SPLITS["test_2023_2024"], "test 2024-2025": SPLITS["test"],
           "new 2026": ("2026-01-01", "2026-12-31")}


def scaled(cfg: Config, n: float) -> Config:
    """n times the positions, up to n x the account."""
    return replace(cfg, rk_leverage=cfg.rk_leverage * n, rk_max_size=cfg.rk_max_size * n)


def algorithm_table(signals: pd.DataFrame, sizes: pd.DataFrame, expected: pd.DataFrame, trades: pd.DataFrame,
                    states: pd.DataFrame) -> list[dict]:
    """What each algorithm signalled in one window, what the agent did with it and what it has learned about it."""
    rows = []
    for name in ALGORITHMS:
        s, mine, row = signals[name], trades[trades["algorithm"] == name], {"algorithm": name}
        for word, sign in (("buy", 1), ("short", -1)):
            row |= {f"{word} days": int((s == sign).sum()), f"{word} days approved": int(((s == sign) & (sizes[name] > 0)).sum()),
                    f"expected {word} reward": round(expected[name][s == sign].mean(), 3)}
        for column, words in (("price_action", ("uptrend", "range", "downtrend")), ("mom", ("momentum up", "momentum flat", "momentum down")),
                              ("model", ("model up", "model none", "model down"))):
            row |= {f"buy, {w}": round(expected[name][(s == 1) & (states[column] == w)].mean(), 3) for w in words}
        rows.append(row | {"followed": len(mine), "avg size": round(mine["size"].mean(), 3) if len(mine) else np.nan,
                           "win rate": round((mine["profit"] > 0).mean(), 3) if len(mine) else np.nan,
                           "profit $": round(mine["profit"].sum(), 2)})
    return rows


def exposure(r: dict, px: pd.Series) -> float:
    return float((r["held"].abs() * px / r["equity"]).mean())


# the hourly model: April-December 2024 was used to choose it, the other periods were not
FAST_SPANS = {"2014-2021": ("2014-02-03", "2021-12-31"), **{str(y): (f"{y}-01-01", f"{y}-12-31") for y in range(2022, 2027)},
              "2022-2024": ("2022-01-01", "2024-12-31"), "2025-2026": ("2025-01-01", "2026-12-31"),
              "since 2022": ("2022-01-01", "2026-12-31")}
START = 10_000.0
NEW_DASHBOARD = os.path.join(os.path.dirname(DASHBOARD), "new_dashboard.html")


def fast_model(qqq: pd.DataFrame, night: pd.Series, daily: dict, cfg: Config):
    """Compare the hourly model with daily ones and write results/fast_*.csv. Every account starts at
    the close before the span. daily = name -> function(days) that returns the account of a daily model."""
    periods = holding_periods(load_hourly(DATA), qqq, night, cfg)
    rows, curves = [], {}

    def add(span, name, equity, trades, costs):
        equity = equity / equity.iloc[0] * START
        r = equity.pct_change().dropna()
        rows.append({"span": span, "agent": name, "final $": round(equity.iloc[-1]), "return": round(equity.iloc[-1] / START - 1, 4),
                     "max drawdown": round((equity / equity.cummax() - 1).min(), 4), "worst day": round(r.min(), 4),
                     "sharpe": round(r.mean() / r.std() * np.sqrt(252), 2), "trades": trades, "costs $": round(costs)})
        return equity

    for span, (a, b) in FAST_SPANS.items():
        first = night.index.get_loc(night.loc[a:].index[0]) - 1
        days = night.index[first:].intersection(night.loc[:b].index)
        mine = periods[(periods["day"] > days[0]) & (periods["day"] <= days[-1])].reset_index(drop=True)
        for name, cents in (("fast model", 1), ("fast model, double costs", 2)):
            r = fast_backtest(mine, {**QQQ_SPEC, "commission": cents * cost_per_side(QQQ_SPEC) - SLIPPAGE_TICKS * QQQ_SPEC["tick"]}, START)
            equity = add(span, name, pd.concat([pd.Series({days[0]: START}), r["equity"]]), len(r["trades"]), r["costs"])
            if cents == 1 and span == "since 2022":
                curves[name] = equity
                trades = r["trades"].join(mine[["day", "time", "zone"]], on="first")
                close_of = mine[["day", "time"]].rename(columns={"day": "closed day", "time": "closed time"})
                trades.join(close_of, on="last").to_csv(os.path.join(OUT, "fast_trades.csv"), index=False)
                mine.assign(shares=r["held"], value=r["value"].round(2)).drop(columns=["open", "last_close", "dividend"]).round(
                    4).to_csv(os.path.join(OUT, "fast_periods.csv"), index=False)
        for name, account in daily.items():
            r = account(days)
            equity = add(span, name, r["equity"], r["trades"], r["costs"])
            if span == "since 2022":
                curves[name] = equity
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fast_comparison.csv"), index=False)
    pd.DataFrame(curves).round(2).rename_axis("date").to_csv(os.path.join(OUT, "fast_equity.csv"))


def main():
    close, qqq, cross = load_real(DATA)
    base, _ = tune_gate(close, Config(h=5), cross)    # on 2000-2012 only
    dd_cfg = replace(base, rl_reward="drawdown")
    print(f"Trained on real data to {close.index[-1].date()}. Gate: r_gate={base.r_gate}, t_min={base.t_min}")
    money = {"rates": cross["rates"][1], "dividends": qqq["dividend"]}
    plain = {"rebalance_monthly": True, "dividends": qqq["dividend"]}
    feat = build_features(close, base, cross)
    mem, _ = run_memory_model(feat, base)
    candles = load_real_ohlc(DATA)
    states = rl_states(feat, mem, base, candles)
    simple, _ = run_rl_agent(feat, states, base)
    simple_pa, _ = run_rl_agent(feat, states, replace(base, rl_pa=True))
    short_cfg = replace(base, rl_pa=True, sh_entries=True)
    short_cfg5 = replace(short_cfg, sh_long_hold=())
    traded = total_return(qqq["close"].to_numpy(float), qqq["dividend"].to_numpy(float))
    shorts, shorts5 = (add_shorts(simple_pa, candles, states, qqq["close"], traded, c, QQQ_SPEC)
                       for c in (short_cfg, short_cfg5))
    trend_cfg = replace(base, rl_pa=True, tf_average=200)
    trend = add_trend(simple_pa, close, trend_cfg)
    drawdown, policy = run_rl_agent(feat, states, dd_cfg, snapshot_date=close.index[-1], traded=traded)
    policy.to_csv(os.path.join(OUT, "drawdown_policy.csv"), index=False)
    drawdown["size_multiplier"] = score_multiplier(drawdown, dd_cfg)
    always_long = drawdown.assign(accepted=drawdown["valid"], pred_sign=1.0, decided_by="learned signal")
    multi_cfg = multi_position(base)
    multi, _ = run_rl_agent(feat, states, multi_cfg, traded=traded)
    algo_cfg = signal_selection(base)
    signals = algorithm_signals(feat, states, algo_cfg, candles)
    algo, algo_sizes, algo_expected = run_signal_selector(feat, states, signals, algo_cfg, traded)
    algo_before, _, _ = run_signal_selector(feat, states, signals, replace(algo_cfg, sg_pa_days=0, sg_memory_days=0), traded)
    variants = []
    for name, change in ABLATIONS:
        cfg = replace(dd_cfg, **change)
        variants.append((name, run_rl_agent(feat, states, cfg, traded=traded)[0], cfg))

    rows, curves, sizes, decisions, bars, positions = [], [], [], [], [], []
    algo_trades, algo_rows = [], []
    chart = candles.join(swing_labels(candles, dd_cfg.pa_swing))
    for window, (a, b) in WINDOWS.items():
        days = simple.loc[a:b].index[simple.loc[a:b, "valid"]]
        px = qqq["close"].reindex(days)
        side = signal_positions(simple.reindex(days), base.h)
        pa_run = simple_pa.reindex(days)
        pa_side = signal_positions(pa_run, base.h, stop_short=pa_run["close_short"].to_numpy(bool),
                                   stop_long=pa_run["close_long"].to_numpy(bool))

        def add(name, r, leverage=1):
            dd = r["max_drawdown"]
            day_pnl = r["held"] * (px.shift(-1) + qqq["dividend"].reindex(days).shift(-1) - px)
            rows.append({"window": window, "agent": name, "leverage": leverage, "final $": round(r["final_equity"]),
                         "return": round(r["total_return"], 3), "max drawdown": round(dd, 3),
                         "sharpe": round(r["sharpe"], 2),
                         "return/drawdown": round(r["cagr"] / -dd, 2) if dd < 0 else np.nan,
                         "avg size": round(exposure(r, px), 2), "max size": round(r["max_leverage"], 2),
                         "worst day": round(r["equity"].pct_change().min(), 3), "costs $": round(r["costs"]),
                         "days long": r["days_long"], "days cash": len(px) - r["days_long"] - r["days_short"],
                         "days short": r["days_short"], "short $": round(day_pnl[r["held"] < 0].sum()),
                         "cagr": round(r["cagr"], 4), "trades": r["trades"], "win rate": round(r["win_rate"], 3),
                         "in market": round(r["time_in_market"], 3)})
            return r

        levels = {n: run_risk_policy(px, drawdown.reindex(days), QQQ_SPEC,
                                     scaled(dd_cfg, n), **money) for n in LEVERAGE}
        new = levels[1]
        old = add("simple reward", futures_backtest(px, side, QQQ_SPEC, **plain))
        scale = exposure(new, px) / exposure(old, px)
        small = add("simple reward, same average size",
                    futures_backtest(px, side * scale, QQQ_SPEC, **plain))
        old_pa = add("simple reward + price action", futures_backtest(px, pa_side, QQQ_SPEC, **plain))
        more = add("simple reward + price action, more shorts", futures_backtest(
            px, short_positions(shorts.reindex(days), short_cfg), QQQ_SPEC, **plain))
        more5 = add("simple reward + price action, more shorts, 5-day hold", futures_backtest(
            px, short_positions(shorts5.reindex(days), short_cfg5), QQQ_SPEC, **plain))
        following = add("simple reward + price action + trend", futures_backtest(
            px, trend_positions(trend.reindex(days), trend_cfg), QQQ_SPEC, **plain))
        for n, r in levels.items():
            add("drawdown reward", r, n)
        book = add("multi-position model", run_position_book(px, multi.reindex(days), QQQ_SPEC, multi_cfg,
                                                             dividends=qqq["dividend"]))
        positions.append(book["positions"].assign(window=window))
        chosen = add("algo signals + RL", run_position_book(px, algo.reindex(days), QQQ_SPEC, algo_cfg,
                                                            dividends=qqq["dividend"]))
        add("algo signals + RL, before", run_position_book(px, algo_before.reindex(days), QQQ_SPEC, algo_cfg,
                                                           dividends=qqq["dividend"]))
        algo_trades.append(chosen["positions"].assign(window=window))
        algo_rows += [{"window": window, **r} for r in algorithm_table(
            signals.reindex(days), algo_sizes.reindex(days), algo_expected.reindex(days), chosen["positions"],
            states.reindex(days))]
        double = scaled(dd_cfg, 2)
        add("drawdown reward, score sizing", run_risk_policy(
            px, drawdown.reindex(days), QQQ_SPEC, replace(double, rk_score_sizing=True), **money), 2)
        always = {n: add("always long, same sizing", run_risk_policy(
            px, always_long.reindex(days), QQQ_SPEC, scaled(dd_cfg, n), **money), n) for n in (1, 2)}
        tested = {name: add(name, run_risk_policy(px, run.reindex(days), QQQ_SPEC, cfg, **money))
                  for name, run, cfg in variants}
        hold = add("buy and hold", futures_backtest(px, np.ones(len(px)), QQQ_SPEC, **plain))
        lines = {"simple reward": old, "simple reward + price action": old_pa,
                 "simple reward + price action + trend": following,
                 "simple reward + price action, more shorts": more,
                 "simple reward + price action, more shorts, 5-day hold": more5,
                 "multi-position model": book, "algo signals + RL": chosen,
                 **{f"drawdown reward {n}x": levels[n] for n in CHARTED},
                 "trained per market regime": tested["  trained per market regime"], "buy and hold": hold}
        curves.append(pd.DataFrame({"window": window, **{k: r["equity"] for k, r in lines.items()},
                                    "simple reward, same average size": small["equity"],
                                    "without price action": tested["  without price action"]["equity"],
                                    "always long, same sizing": always[1]["equity"]}))
        bars.append(chart.reindex(days).assign(window=window))
        sizes.append(pd.DataFrame({"window": window, **{k: r["held"] * px / r["equity"]
                                                       for k, r in lines.items()}}))
        run = drawdown.reindex(days)
        by_regime = variants[[v[0] for v in variants].index("  trained per market regime")][1].reindex(days)
        decisions.append(pd.DataFrame({"window": window, "qqq_close": px, "state": run["state"],
                                       "price_action": run["price_action"],
                                       "volatility rank": feat["vol_pct"].reindex(days).round(3),
                                       "short_rule": run["short_rule"], "buy_signal": run["buy_signal"],
                                       "big_downtrend": run["big_downtrend"], "big_uptrend": run["big_uptrend"],
                                       "small_long": run["small_long"],
                                       "learned_long": run["learned_long"], "action": run["action"],
                                       "decided_by": run["decided_by"], "confidence": run["confidence"].round(2),
                                       "high_confidence": run["high_confidence"], "size_share": new["share"], "reward_value (σ)": run["pred_mean"],
                                       "units_held": new["held"], "lots": new["lots"], "equity": new["equity"],
                                       "regime": states["regime"].reindex(days), "regime_action": by_regime["action"],
                                       "regime_units": tested["  trained per market regime"]["held"],
                                       "original_action": simple["action"].reindex(days), "original_units": old["held"],
                                       "original_pa_action": pa_run["action"], "original_pa_units": old_pa["held"],
                                       "trend_action": trend["action"].reindex(days), "trend_units": following["held"],
                                       "trend_up": trend["trend_up"].reindex(days), "trend_gap": trend["trend_gap"].reindex(days).round(4),
                                       "more_shorts_action": shorts["action"].reindex(days), "more_shorts_entry": shorts["short_entry"].reindex(days),
                                       "more_shorts_size": shorts["size"].reindex(days), "more_shorts_units": more["held"],
                                       "more_shorts_hold": shorts["hold"].reindex(days), "more_shorts_long_window": shorts["long_window"].reindex(days),
                                       "more_shorts_5_day_units": more5["held"],
                                       "multi_action": multi["action"].reindex(days), "multi_decided_by": multi["decided_by"].reindex(days),
                                       "multi_units": book["held"], "multi_open": book["open"],
                                       "algo_action": algo["action"].reindex(days), "algo_source": algo["algorithm"].reindex(days),
                                       "algo_size": algo["size"].reindex(days), "algo_units": chosen["held"],
                                       "algo_open": chosen["open"]}))
    pd.concat(curves).rename_axis("date").to_csv(os.path.join(OUT, "drawdown_equity.csv"))
    pd.concat(sizes).round(4).rename_axis("date").to_csv(os.path.join(OUT, "drawdown_size.csv"))
    pd.concat(decisions).rename_axis("date").to_csv(os.path.join(OUT, "drawdown_decisions.csv"))
    pd.concat(bars).rename_axis("date").to_csv(os.path.join(OUT, "drawdown_price_action.csv"))
    pd.concat(positions).to_csv(os.path.join(OUT, "multi_position_trades.csv"), index=False)
    pd.concat(algo_trades).to_csv(os.path.join(OUT, "algo_trades.csv"), index=False)
    pd.DataFrame(algo_rows).to_csv(os.path.join(OUT, "algo_table.csv"), index=False)
    signals[algo["valid"]].rename_axis("date").to_csv(os.path.join(OUT, "algo_signals.csv"))
    run = trend[trend["valid"]]
    night = pd.Series(trend_positions(run, trend_cfg), run.index)
    own = pd.Series(signal_positions(run, base.h, stop_short=run["close_short"].to_numpy(bool),
                                     stop_long=run["close_long"].to_numpy(bool)), run.index)
    fast_model(qqq, night, {
        "original + PA + trend": lambda d: futures_backtest(qqq["close"].reindex(d), night.reindex(d).to_numpy(), QQQ_SPEC, **plain),
        "original + price action": lambda d: futures_backtest(qqq["close"].reindex(d), own.reindex(d).to_numpy(), QQQ_SPEC, **plain),
        "full model": lambda d: run_risk_policy(qqq["close"].reindex(d), drawdown.reindex(d), QQQ_SPEC, dd_cfg, **money),
        "buy and hold": lambda d: futures_backtest(qqq["close"].reindex(d), np.ones(len(d)), QQQ_SPEC, **plain)}, trend_cfg)
    # the new dashboard: every model from every start year
    held = {"trend": night, "pa": own, "orig": pd.Series(signal_positions(simple.reindex(run.index), base.h), run.index),
            "flex": pd.Series(short_positions(shorts.reindex(run.index), short_cfg), run.index),
            "shorts": pd.Series(short_positions(shorts5.reindex(run.index), short_cfg5), run.index),
            "hold": pd.Series(1.0, run.index)}
    accounts = {"full": lambda d: run_risk_policy(qqq["close"].reindex(d), drawdown.reindex(d), QQQ_SPEC, dd_cfg, **money),
                "multi": lambda d: run_position_book(qqq["close"].reindex(d), multi.reindex(d), QQQ_SPEC, multi_cfg, dividends=qqq["dividend"]),
                "algo": lambda d: run_position_book(qqq["close"].reindex(d), algo.reindex(d), QQQ_SPEC, algo_cfg, dividends=qqq["dividend"])}
    px, this_year = qqq["close"].reindex(run.index), run.index[run.index.get_loc(run.loc[str(run.index[-1].year)].index[0]) - 1:]
    book = {k: f(this_year) for k, f in accounts.items()}
    full_side = np.sign(book["full"]["held"])
    up = bool(run["trend_up"].iloc[-1])
    now = [{"model": "fast", "side": int(night.iloc[-1]), "size": abs(float(night.iloc[-1])), "since": str(run.index[-1].date()),
            "result": None, "next": "closes at the next open, then trades by the hour"},
           latest_signal("trend", night, run["agent_action"], base.h, px, stays="stays long while the trend is up" if up else ""),
           latest_signal("pa", own, simple_pa["action"], base.h, px),
           latest_signal("full", full_side, drawdown["action"], dd_cfg.rw_long_h if full_side.iloc[-1] > 0 else dd_cfg.rw_short_h, px,
                         float(book["full"]["held"].iloc[-1] * px.iloc[-1] / book["full"]["equity"].iloc[-1])),
           latest_positions("algo", book["algo"], px), latest_positions("multi", book["multi"], px),
           latest_signal("flex", held["flex"], shorts["action"], shorts["hold"] if held["flex"].iloc[-1] > 0 else short_cfg.sh_window, px),
           latest_signal("shorts", held["shorts"], shorts5["action"], base.h if held["shorts"].iloc[-1] > 0 else short_cfg.sh_window, px),
           latest_signal("orig", held["orig"], simple["action"], base.h, px)]
    save_history(os.path.join(OUT, "model_history.json"), qqq, held, accounts,
                 holding_periods(load_hourly(DATA), qqq, night, trend_cfg), now)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "drawdown_comparison.csv"), index=False)
    for window in WINDOWS:
        print(f"\n{window}, start $10,000")
        print(df[df["window"] == window].drop(columns="window").to_string(index=False))
    print(f"\nDashboard written to {build_dashboard(OUT, DASHBOARD)}")
    print(f"New dashboard written to {build_new_dashboard(OUT, NEW_DASHBOARD)}")


if __name__ == "__main__":
    main()
