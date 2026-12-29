"""The fast model on the S&P 500 (SPX500), without training it there.

    python fast_model_spx500.py                      results for 2022-2026, and spx500_dashboard.html
    python fast_model_spx500.py 2024 2026            other years (the hourly model starts in June 2021)
    python fast_model_spx500.py download             new S&P 500 prices first (run download_data.py before it)

What stays the same: every setting, and everything the memory model and the RL agent know. They learn from the Nasdaq-100
only (src/transfer.py). On each day the agent answers with what it had learned up to that day, never with later knowledge.
What is new: the prices. Signals come from the S&P 500 index, trades are made in SPY, $0.03 per share per side. The 200-day
average and the normal range for each hour are measured on the S&P 500 itself: they are rules, not something learned.

data/spx500/spx.csv, spy.csv    S&P 500 index and SPY, daily (Yahoo Finance)
data/spx500/spy_hourly.csv      SPY by the hour since 29 January 2024 (Yahoo Finance)
data/spx500/us500_hourly_2021_2024.csv    24 May 2021 to 26 January 2024. Made once from real US500 (S&P 500 CFD) ticks:
    huggingface.co/datasets/CarlosSilva1/us500-ticks (CC BY 4.0, from Dukascopy), middle of bid and ask. Each day is scaled
    so that 09:30 equals SPY's official open. SPY's official closes are within 0.05% on 95% of days (worst 0.29%).
    18 October 2022 is left out (its ticks start at 11:24): that day the overnight position is held.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

import download_data
from fast_model import CFG, DATA, START
from src.backtest import signal_positions
from src.config import QQQ_SPEC
from src.data import load_hourly, load_real, load_real_ohlc
from src.fast_trading import fast_backtest, holding_periods
from src.features import build_features
from src.memory_model import run_memory_model
from src.model_history import history, latest_signal
from src.rl_agent import rl_states, run_rl_agent
from src.transfer import ask_agent, ask_memory
from src.trend_following import add_trend, trend_positions

ROOT = os.path.dirname(os.path.abspath(__file__))
SPX = os.path.join(DATA, "spx500")
SPEC = {**QQQ_SPEC, "contract": "SPY share"}
HOURLY_FROM = "2021-06-15"                    # the first day with 14 days of hourly prices before it
TESTED = (2022, 2026)                         # years of the "how sturdy" table on the dashboard
DASHBOARD = os.path.join(ROOT, "spx500_dashboard.html")


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(SPX, name), parse_dates=["date"]).set_index("date")


def read_hourly() -> pd.DataFrame:
    bars = pd.concat([pd.read_csv(os.path.join(SPX, f)) for f in ("us500_hourly_2021_2024.csv", "spy_hourly.csv")])
    bars.index = pd.to_datetime(bars.pop("time"), utc=True).dt.tz_convert("America/New_York")
    return bars[["open", "high", "low", "close"]]


def download() -> None:
    """Daily prices again, and new hourly bars added to the saved ones. Only days with a close in every file are kept."""
    index, spy = download_data.fetch("^GSPC"), download_data.fetch("SPY")
    end = min(index.index[-1], spy.index[-1], load_real(DATA)[0].index[-1])
    gap = load_real(DATA)[0].loc[:end].index.difference(index.index.intersection(spy.index))
    if len(gap):                              # Yahoo sometimes misses the latest close for a day
        end = load_real(DATA)[0].loc[:gap[0]].index[-2]
    url = "https://query1.finance.yahoo.com/v8/finance/chart/SPY?interval=60m&range=730d"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60, context=download_data.certificates()) as response:
        r = json.load(response)["chart"]["result"][0]
    new = pd.DataFrame(r["indicators"]["quote"][0])[["open", "high", "low", "close", "volume"]]
    new.index = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    new = new.dropna(subset=["close"]).between_time("09:30", "15:59")
    old = pd.read_csv(os.path.join(SPX, "spy_hourly.csv"))
    old.index = pd.to_datetime(old.pop("time"), utc=True).dt.tz_convert("America/New_York")
    bars = pd.concat([old[old.index < new.index[0]], new])
    day = pd.DatetimeIndex(bars.index.tz_localize(None).normalize())
    bars, day = bars[day <= end], day[day <= end]
    last = bars["close"].groupby(day).last()
    if (last / spy["close"].reindex(last.index) - 1).abs().fillna(1).max() > 0.02:
        raise ValueError("hourly and daily SPY closes disagree")
    files = {"spx.csv": index[["open", "high", "low", "close"]], "spy.csv": spy[["open", "high", "low", "close", "volume", "dividend"]]}
    for name, df in files.items():
        download_data.check(name, df)
        df.loc[:end].round(6).rename_axis("date").to_csv(os.path.join(SPX, name))
    bars.round(6).rename_axis("time").to_csv(os.path.join(SPX, "spy_hourly.csv"))
    print(f"S&P 500 prices saved to {end.date()}")


def positions() -> dict:
    """For both markets: the traded fund, the agent's decisions and the position after each close."""
    close, qqq, cross = load_real(DATA)
    index, spy = read("spx.csv"), read("spy.csv")
    days = close.index[close.index <= min(index.index[-1], spy.index[-1])]
    index, spy = index.reindex(days), spy.reindex(days)
    if index["close"].isna().any() or spy["close"].isna().any():
        raise ValueError("the S&P 500 files miss days that the Nasdaq-100 files have")
    close, qqq = close[days], qqq.loc[days]

    home = build_features(close, CFG, cross)
    memory, _ = run_memory_model(home, CFG)
    home_states = rl_states(home, memory, CFG, load_real_ohlc(DATA).reindex(days))
    own, _ = run_rl_agent(home, home_states, CFG)
    other = build_features(index["close"], CFG, cross)
    other_states = rl_states(other, ask_memory(home, other, CFG), CFG, index[["open", "high", "low", "close"]])
    asked = ask_agent(home, home_states, other, other_states, CFG)

    out = {}
    for name, fund, level, decisions in (("spx", spy, index["close"], asked), ("ndx", qqq, close, own)):
        run = add_trend(decisions, level, CFG)
        run = run[run["valid"]]
        agent = signal_positions(run, CFG.h, stop_short=run["close_short"].to_numpy(bool), stop_long=run["close_long"].to_numpy(bool))
        out[name] = {"fund": fund, "run": run, "pa": pd.Series(agent, run.index), "trend": pd.Series(trend_positions(run, CFG), run.index)}
    first = max(m["run"].index[0] for m in out.values())
    for m in out.values():
        m.update(run=m["run"].loc[first:], pa=m["pa"][first:], trend=m["trend"][first:])
    out["spx"]["hours"] = holding_periods(read_hourly(), spy, out["spx"]["trend"], CFG)
    out["ndx"]["hours"] = holding_periods(load_hourly(DATA), qqq, out["ndx"]["trend"], CFG)
    return out


def result(periods: pd.DataFrame, first: int, last: int, position=None, costs: float = 1) -> dict:
    """The hourly model from $10,000. position = None (its own), "trend" or a number held all the time; costs = times $0.03."""
    p = periods[(periods["day"] >= max(HOURLY_FROM, f"{first}-01-01")) & (periods["day"] <= f"{last}-12-31")].reset_index(drop=True)
    p = p if position is None else p.assign(position=p["night"] if position == "trend" else position)
    r = fast_backtest(p, {**SPEC, "commission": SPEC["commission"] * costs}, START)
    equity = np.r_[START, r["equity"]]
    return {"final": equity[-1], "fall": (equity / np.maximum.accumulate(equity) - 1).min(), "trades": len(r["trades"]), "costs": r["costs"]}


def sturdy(hours: pd.DataFrame) -> dict:
    """The fast model's result when something goes wrong, and each of its two parts alone."""
    a, b = TESTED
    night = hours["zone"].isin(["overnight", "not ready"])
    late = hours["position"].shift(1).where(hours["slot"] > 2, 0.0).where((hours["slot"] > 0) & (hours["zone"] != "not ready"), hours["position"])
    rows = [("As tested", result(hours, a, b), "Nothing: the model as it is."),
            ("Costs twice as high", result(hours, a, b, costs=2), "6 cents per share instead of 3."),
            ("Hourly trades one hour late", result(hours.assign(position=late), a, b), "An order that waits an hour."),
            ("Only the overnight part", result(hours.assign(position=hours["night"].where(night, 0.0)), a, b), "The trend rule and the agent, cash by day."),
            ("Only the hourly part", result(hours.assign(position=hours["position"].where(~night, 0.0)), a, b), "The breakout rule, cash overnight.")]
    hold = result(hours, a, b, 1.0)
    return {"from": a, "to": b, "hold": [round(hold["final"]), round(hold["fall"], 4)],
            "rows": [[name, round(r["final"]), round(r["fall"], 4), text] for name, r, text in rows]}


def build_dashboard(both: dict) -> str:
    """Every account from every start year on both markets, packed into the page src/spx500_page.html."""
    data = {}
    for name, m in both.items():
        held = {"trend": m["trend"], "pa": m["pa"], "hold": m["pa"] * 0 + 1.0}
        run, px = m["run"], m["fund"]["close"].reindex(m["run"].index)
        up = bool(run["trend_up"].iloc[-1])
        side = float(m["trend"].iloc[-1])
        now = [{"model": "fast", "side": int(side), "size": abs(side), "since": str(run.index[-1].date()), "result": None,
                "next": "closes at the next open, then trades by the hour"},
               latest_signal("trend", m["trend"], run["agent_action"], CFG.h, px, stays="stays long while the trend is up" if up else ""),
               latest_signal("pa", m["pa"], run["agent_action"], CFG.h, px)]
        data[name] = history(m["fund"], held, {}, m["hours"], now, hourly_from=HOURLY_FROM)
    if data["spx"]["dates"] != data["ndx"]["dates"] or data["spx"]["models"]["fast"]["start"] != data["ndx"]["models"]["fast"]["start"]:
        raise ValueError("the two markets must have the same days")
    page = data["spx"] | {"home": data["ndx"]["models"], "tests": sturdy(both["spx"]["hours"])}
    with open(os.path.join(ROOT, "src", "spx500_page.html"), encoding="utf-8") as f:
        html = f.read()
    if html.count("__DATA__") != 1:
        raise ValueError("spx500_page.html must contain __DATA__ once")
    with open(DASHBOARD, "w", encoding="utf-8") as f:
        f.write(html.replace("__DATA__", json.dumps(page, separators=(",", ":")).replace("</", "<\\/")))
    return DASHBOARD


def main(first: int = 2022, last: int = 2026) -> None:
    both = positions()
    first = max(first, int(HOURLY_FROM[:4]))
    print(f"Trained on the Nasdaq-100 only, prices to {both['spx']['run'].index[-1].date()}. $10,000 becomes (worst drawdown):\n")
    print(f"{'':12}{'S&P 500: fast model':>22}{'trend model':>20}{'buy and hold':>20}{'Nasdaq-100: fast':>20}")
    for a, b in [(first, last)] + ([(y, y) for y in range(first, last + 1)] if last > first else []):
        cells = [result(both["spx"]["hours"], a, b), result(both["spx"]["hours"], a, b, "trend"),
                 result(both["spx"]["hours"], a, b, 1.0), result(both["ndx"]["hours"], a, b)]
        text = [f"${c['final']:,.0f} ({c['fall']:.1%})" for c in cells]
        print(f"{f'{a}-{b}' if b > a else a:<12}{text[0]:>22}" + "".join(f"{t:>20}" for t in text[1:]))
    print(f"\nDashboard written to {build_dashboard(both)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
        main()
    else:
        main(*map(int, sys.argv[1:3]))
