"""Build a self-contained HTML dashboard from the CSV files that run.py and compare_rewards.py write to results/.

    python run.py                 full pipeline, then writes dashboard.html
    python compare_rewards.py     drawdown agent and leverage study, then writes dashboard.html
    python run.py --dashboard     rebuild dashboard.html from the existing results/ only (no re-run)

The page has no external dependencies: data is embedded as JSON and drawn with plain SVG + JavaScript.
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
import pandas as pd

from .config import Config
from .regime import REGIMES
from .signal_selector import ALGORITHMS

SPLIT_LABELS = {
    "train": "Train 2000–2012",
    "validation": "Validation 2013–2017",
    "test_2023_2024": "Test 2023–2024",
    "test": "Test 2024–2025",
}


def _clean(obj):
    """Make an object JSON-safe: NaN/inf -> None, numpy/pandas scalars -> Python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            obj = obj.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _records(df: pd.DataFrame) -> list[dict]:
    return _clean(df.astype(object).to_dict(orient="records"))


def _read(results_dir: str, name: str) -> pd.DataFrame | None:
    path = os.path.join(results_dir, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def _curves(df: pd.DataFrame | None) -> dict | None:
    if df is None:
        return None
    return _clean({"dates": df["date"].astype(str).tolist(),
                   "series": {c: df[c].round(2).tolist() for c in df.columns if c != "date"}})


FULL_MODEL = "full model (memory + momentum + PA + drawdown)"
SPLIT_WINDOWS = {"validation": "validation 2013-2017", "test_2023_2024": "test 2023-2024", "test": "test 2024-2025"}


def _add_full_model(data: dict):
    """Put the drawdown agent at 1x next to the first version's strategies: equity curves and backtest table."""
    dd = data["drawdown"]
    for split, window in SPLIT_WINDOWS.items():
        curve, w = data["curves"].get(split), dd["windows"].get(window)
        if curve and w and curve["dates"] == w["dates"]:
            curve["series"][FULL_MODEL] = w["equity"]["drawdown reward 1x"]
        r = next((r for r in dd["rows"] if r["window"] == window and r["agent"] == "drawdown reward" and r["leverage"] == 1), None)
        if r and any(b["split"] == split for b in data["backtest"]):
            data["backtest"].append({"split": split, "strategy": FULL_MODEL, "final_equity": r["final $"],
                                     "total_return": r["return"], "cagr": r["cagr"], "sharpe": r["sharpe"],
                                     "max_drawdown": r["max drawdown"], "trades": r["trades"], "win_rate": r["win rate"],
                                     "costs": r["costs $"], "time_in_market": r["in market"]})


def _positions(trades: pd.DataFrame, window: str, dates: list[str]) -> list[dict]:
    """Every position of a model with several positions in one window, with days as places in `dates`."""
    at = {d: i for i, d in enumerate(dates)}
    return [{"i": at[str(t["opened"])[:10]], "end": at.get(str(t["closed"])[:10]), "side": 1 if t["side"] == "long" else -1,
             "shares": int(t["shares"]), "result": round(float(t["result"]), 5), "by": t["closed_by"],
             "left": None if pd.isna(t["days_left"]) else int(t["days_left"]),
             **({"from": t["algorithm"], "part": float(t["size"])} if "algorithm" in t else {})}
            for t in trades[trades["window"] == window].to_dict("records")]


def _fast(results_dir: str) -> dict | None:
    """The hourly model since 2022: comparison, daily account values, every holding period and every trade."""
    comparison, equity, periods, trades = (_read(results_dir, f"fast_{n}.csv") for n in ("comparison", "equity", "periods", "trades"))
    if comparison is None or periods is None:
        return None
    parts = []
    gain, year = periods["shares"] * (periods["end"] - periods["start"]), pd.to_datetime(periods["day"]).dt.year
    for name, zone in (("Nights", "overnight"), ("Hours long", "above"), ("Hours short", "below")):
        on = (periods["zone"] == zone) & (periods["shares"] != 0)
        parts.append({"part": name, "times": int(on.sum()), "wins": float((gain[on] > 0).mean()),
                      **{str(y): float(gain[on & (year == y)].sum()) for y in range(2022, 2027)}, "profit": float(gain[on].sum())})
    return {"rows": _records(comparison), "dates": equity["date"].astype(str).tolist(), "parts": parts,
            "equity": {c: equity[c].round(0).tolist() for c in equity if c != "date"},
            "periods": {"day": periods["day"].tolist(), "time": periods["time"].tolist(), "price": periods["start"].round(2).tolist(), "end": periods["end"].round(2).tolist(),
                        "top": periods["top"].round(2).tolist(), "bottom": periods["bottom"].round(2).tolist(), "zone": periods["zone"].tolist(),
                        "pos": periods["position"].astype(int).tolist(), "value": periods["value"].round(0).tolist()},
            "trades": _records(trades[["first", "last", "side", "shares", "entry", "exit", "result", "zone"]].round(5))}


def _drawdown(results_dir: str) -> dict | None:
    """The drawdown agent and its leverage levels (written by compare_rewards.py), per window."""
    rows, equity, size, policy, bars, dec = (_read(results_dir, f"drawdown_{n}.csv") for n in (
        "comparison", "equity", "size", "policy", "price_action", "decisions"))
    if rows is None or equity is None or size is None or "leverage" not in rows:
        return None
    trades, algo_trades, says, algo_table = (_read(results_dir, f"{n}.csv") for n in (
        "multi_position_trades", "algo_trades", "algo_signals", "algo_table"))
    windows = {}
    for w in rows["window"].unique():
        e, s = equity[equity["window"] == w], size[size["window"] == w]
        names = [c for c in s.columns if c not in ("date", "window")]
        windows[w] = {"dates": e["date"].astype(str).tolist(),
                      "equity": {c: e[c].round(0).tolist() for c in names},
                      "size": {c: s[c].round(2).tolist() for c in names}}
        if bars is not None and dec is not None and "without price action" in e:
            b, d = bars[bars["window"] == w], dec[dec["window"] == w]
            if not (b["date"].tolist() == d["date"].tolist() == e["date"].tolist()):
                raise ValueError(f"{w}: candles, decisions and equity have different dates")
            windows[w]["pa"] = {
                **{c: b[c].round(1).tolist() for c in ("open", "high", "low", "close")},
                "swing_high": b["swing_high"].fillna("").tolist(), "swing_low": b["swing_low"].fillna("").tolist(),
                "rule": d["short_rule"].astype(int).tolist(), "buy": d["buy_signal"].astype(int).tolist(), "bear": d["big_downtrend"].astype(int).tolist(),
                "big": (d["big_uptrend"].astype(int) - d["big_downtrend"].astype(int)).tolist(),
                "learned": d["learned_long"].astype(int).tolist(), "small": d["small_long"].astype(int).tolist(),
                "conf": d["confidence"].tolist(), "sure": d["high_confidence"].astype(int).tolist(),
                "share": d["size_share"].tolist(), "regime": d["regime"].map(REGIMES.index).tolist(),
                "orig_action": d["original_action"].tolist(), "orig_pos": np.sign(d["original_units"]).astype(int).tolist(), "orig_held": s["simple reward"].round(2).tolist(),
                "mp_action": d["multi_action"].tolist(), "mp_why": d["multi_decided_by"].fillna("").tolist(),
                "mp_open": d["multi_open"].astype(int).tolist(), "mp_units": d["multi_units"].astype(int).tolist(),
                "mp_held": s["multi-position model"].round(2).tolist(), "mp_list": _positions(trades, w, d["date"].astype(str).tolist()),
                "sg_action": d["algo_action"].tolist(), "sg_from": d["algo_source"].fillna("").tolist(), "sg_size": d["algo_size"].tolist(),
                "sg_open": d["algo_open"].astype(int).tolist(), "sg_units": d["algo_units"].astype(int).tolist(),
                "sg_held": s["algo signals + RL"].round(2).tolist(), "sg_list": _positions(algo_trades, w, d["date"].astype(str).tolist()),
                # one letter per day: b = buy, s = short, - = nothing
                "sg_says": {c: "".join(says.set_index("date")[c].reindex(d["date"]).astype(int).map({1: "b", -1: "s", 0: "-"})) for c in ALGORITHMS},
                "opa_action": d["original_pa_action"].tolist(), "opa_pos": np.sign(d["original_pa_units"]).astype(int).tolist(),
                "opa_held": s["simple reward + price action"].round(2).tolist(),
                "tf_action": d["trend_action"].tolist(), "tf_pos": np.sign(d["trend_units"]).astype(int).tolist(),
                "tf_held": s["simple reward + price action + trend"].round(2).tolist(), "tf_up": d["trend_up"].astype(int).tolist(), "tf_gap": d["trend_gap"].tolist(),
                "ms_action": d["more_shorts_action"].tolist(), "ms_entry": d["more_shorts_entry"].fillna("").tolist(),
                "ms_hold": d["more_shorts_hold"].astype(int).tolist(), "ms_window": d["more_shorts_long_window"].astype(int).tolist(), "ms5_action": d["more_shorts_action"].tolist(),
                "ms5_pos": np.sign(d["more_shorts_5_day_units"]).astype(int).tolist(), "ms5_held": s["simple reward + price action, more shorts, 5-day hold"].round(2).tolist(),
                "ms_pos": np.sign(d["more_shorts_units"]).astype(int).tolist(), "ms_held": s["simple reward + price action, more shorts"].round(2).tolist(),
                "rg_action": d["regime_action"].tolist(), "rg_pos": np.sign(d["regime_units"]).astype(int).tolist(), "units": d["units_held"].astype(int).tolist(), "lots": d["lots"].tolist(), "why": d["decided_by"].fillna("").tolist(), "vol": d["volatility rank"].round(2).tolist(),
                "momentum": d["state"].str.split(" · ").str[2].str.replace("momentum ", "").tolist(),
                "reading": d["price_action"].tolist(), "action": d["action"].tolist(),
                "held": s["drawdown reward 1x"].round(2).tolist(), "qqq": d["qqq_close"].round(2).tolist(),
                "pos": ((d["units_held"] > 0).astype(int) - (d["units_held"] < 0).astype(int)).tolist(),
                "equity": {"with price action": e["drawdown reward 1x"].round(0).tolist(),
                           **{c: e[c].round(0).tolist() for c in ("without price action", "always long, same sizing")}}}
    return _clean({"rows": _records(rows), "windows": windows, "swing_days": Config().pa_swing, "confidence_hold": Config().rw_confidence_hold, "big_trend": Config().rw_trend,
                   "limit": Config().rk_max_drawdown, "fast": _fast(results_dir),
                   "hold": {"original": Config(h=5).h, "more_shorts": Config().sh_window, "windows": Config().sh_long_hold, "long": Config().rw_long_h, "short": Config().rw_short_h},
                   "lot": Config().rk_lot, "max_lots": round(Config().rk_max_size / Config().rk_lot) if Config().rk_lot else 0,
                   "algorithms": ALGORITHMS, "algo_table": _records(algo_table) if algo_table is not None else [],
                   "policy": _records(policy) if policy is not None else []})


def collect(results_dir: str) -> dict:
    """Read every results CSV into one JSON-ready dict."""
    bt = _read(results_dir, "backtest_results.csv")
    if bt is None:
        raise FileNotFoundError(f"{results_dir}/backtest_results.csv not found: run `python run.py` first")

    data: dict = {"split_labels": SPLIT_LABELS, "backtest": _records(bt)}
    data["curves"] = {k: v for k, v in {
        "test": _curves(_read(results_dir, "equity_curves_test.csv")),
        "test_2023_2024": _curves(_read(results_dir, "equity_curves_test_2023-2024.csv")),
    }.items() if v is not None}

    mt = _read(results_dir, "metrics_by_split.csv")
    data["metrics"] = _records(mt) if mt is not None else []

    dec = _read(results_dir, "rl_decisions_test.csv")
    if dec is not None:
        data["decisions"] = _clean({
            "dates": dec["date"].astype(str).tolist(),
            "close": dec["close"].round(2).tolist(),
            "held": dec["contracts_held"].tolist(),
            "action": dec["action_today"].tolist(),
            "state": dec["state"].tolist(),
            "m": dec["value_mean_m (σ)"].round(3).tolist(),
            "y": dec["realised_5d_move_y (σ)"].round(3).tolist(),
        })

    mdec = _read(results_dir, "memory_model_decisions_test.csv")
    if mdec is not None:
        data["gate"] = _clean(mdec["gate_result"].value_counts().to_dict())
        data["mem_signal"] = _clean(mdec["signal"].value_counts().to_dict())

    pol_files = sorted(glob.glob(os.path.join(results_dir, "rl_policy_*.csv")))
    if pol_files:
        pol = pd.read_csv(pol_files[-1])
        data["policy"] = _records(pol)
        data["policy_date"] = os.path.basename(pol_files[-1])[len("rl_policy_"):-len(".csv")]

    for key, name in (("sensitivity", "sensitivity.csv"), ("tuning", "tuning_grid_train.csv"),
                      ("runtime", "runtime.csv")):
        df = _read(results_dir, name)
        if df is not None:
            data[key] = _records(df)

    dd = _drawdown(results_dir)
    if dd is not None:
        data["drawdown"] = dd
        _add_full_model(data)

    cfg = _read(results_dir, "config_used.csv")
    if cfg is not None:
        cfg.columns = ["setting", "value"]
        data["config"] = _records(cfg)
    return data


def build_dashboard(results_dir: str, out_path: str) -> str:
    """Write the dashboard HTML to out_path and return the path."""
    payload = json.dumps(collect(results_dir), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")          # never close the <script> tag early
    html = _TEMPLATE.replace("__DATA__", payload)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nasdaq-100 RL agent dashboard</title>
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666666;
--grid:#e6e6e6;--axis:#c8c8c8;--neutral:#8a8a8a;
--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;--series-5:#ee7fac;--series-6:#008a17;
--lev-1:#5f0f3e;--lev-2:#b0307a;--lev-3:#de7fb4;--pa-off:#6a4ce2;--rg:#5a7d00;--orig-pa:#73450d;--more-sh:#5f06e5;--flex:#e71ff9;--trend:#bd0561;--fast:#04a404;--multi:#0424a4;--algo:#279b84;--pa-long:#b07a00;
--good:#0a7a26;--bad:#b42320;--band-long:rgba(37,125,224,.14);--band-short:rgba(244,114,48,.22);
font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--surface-1);color:var(--text-primary);
max-width:1180px;margin:0 auto;padding:20px 24px 48px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#232323;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--axis:#555;--neutral:#8c8c8c;
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--series-5:#e24d8b;--series-6:#0aac23;
--lev-1:#f3b3d3;--lev-2:#d9559c;--lev-3:#a03a72;--pa-off:#8f7cf5;--rg:#8fb300;--orig-pa:#ecd93c;--more-sh:#a710f9;--flex:#fa2efa;--trend:#fa2e2e;--fast:#47d175;--multi:#83fcfc;--algo:#18b394;--pa-long:#d28e05;
--good:#4cc76a;--bad:#f07070;--band-long:rgba(51,140,237,.20);--band-short:rgba(231,102,36,.26)}
:root:where(:not([data-theme="light"])) body{background:#191919}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#232323;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#333;--axis:#555;--neutral:#8c8c8c;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;
--series-4:#d28e05;--series-5:#e24d8b;--series-6:#0aac23;--lev-1:#f3b3d3;--lev-2:#d9559c;--lev-3:#a03a72;--pa-off:#8f7cf5;--rg:#8fb300;--orig-pa:#ecd93c;--more-sh:#a710f9;--flex:#fa2efa;--trend:#fa2e2e;--fast:#47d175;--multi:#83fcfc;--algo:#18b394;--pa-long:#d28e05;--good:#4cc76a;--bad:#f07070;
--band-long:rgba(51,140,237,.20);--band-short:rgba(231,102,36,.26)}
:root[data-theme="dark"] body{background:#191919}
body{margin:0}
h1{font-size:22px;margin:0 0 4px}h2.part{font-size:19px;padding-top:18px;border-top:1px solid var(--grid)}
.card h3{margin:0 0 4px;font-size:14px}.card h3+.note{margin-top:0}[hidden]{display:none}
#ddgrid td:first-child{white-space:nowrap}#ddtable td:first-child{min-width:235px}#ddtable th,#ddtable td{padding:5px 6px}#ddgrid th,#ddgrid td{padding:5px 6px}h2{font-size:17px;margin:34px 0 4px}
p.sub,.note{color:var(--text-secondary)}p.sub{margin:0 0 18px}.note{font-size:12.5px;margin:4px 0 10px}
.card{background:var(--surface-2);border-radius:10px;padding:14px 16px;margin:10px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin:8px 0 6px}
.kpi{background:var(--surface-2);border-radius:10px;padding:12px 14px}
.kpi .lab{font-size:12px;color:var(--text-secondary)}.kpi .val{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums;margin:2px 0}
.kpi .sub{font-size:12px;color:var(--text-secondary)}.up{color:var(--good)}.down{color:var(--bad)}
.ctl{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:0 0 8px;font-size:12.5px}
.grp{display:flex;gap:2px;background:var(--surface-1);border-radius:8px;padding:2px}
.grp button{font:inherit;font-size:12px;border:0;background:none;color:var(--text-secondary);padding:4px 10px;border-radius:6px;cursor:pointer}
.grp button:hover{color:var(--text-primary)}
.grp button.on{background:var(--surface-2);color:var(--text-primary);font-weight:600;box-shadow:0 0 0 1px var(--grid)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 6px}
.chips button{font:inherit;font-size:12px;border:1px solid var(--grid);background:var(--surface-1);color:var(--text-primary);
border-radius:99px;padding:3px 10px;cursor:pointer}.chips button.off{opacity:.4;text-decoration:line-through}
i.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
i.sw.dash{height:0;border-top:2px dashed var(--neutral);border-radius:0;vertical-align:3px}
.wrap{position:relative}svg{display:block;width:100%;height:auto;touch-action:none}
svg text{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}
svg .gl{stroke:var(--grid);stroke-width:1}svg .ax{stroke:var(--axis);stroke-width:1}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--grid);border-radius:8px;
padding:7px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.18);display:none;z-index:4;min-width:190px;max-width:320px}
.tip b{display:block;margin-bottom:3px}.tip div{display:flex;justify-content:space-between;gap:12px;font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media (max-width:860px){.grid2{grid-template-columns:minmax(0,1fr)}}
.grid2 .card{margin:0}
table{border-collapse:collapse;font-size:12.5px;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:5px 9px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal}th{color:var(--text-secondary);font-weight:600}
table.sortable th{cursor:pointer}table.sortable th:hover{color:var(--text-primary)}
table.sortable th.asc::after{content:" ▲";font-size:9px}table.sortable th.desc::after{content:" ▼";font-size:9px}
tr.hl td{font-weight:650}.scroll{overflow-x:auto}
details{background:var(--surface-2);border-radius:10px;padding:10px 14px;margin:10px 0}
details summary{cursor:pointer;font-weight:600}details[open] summary{margin-bottom:8px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--text-secondary);margin:6px 0 0}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-2px;border:1px solid var(--grid)}
#ddctl{position:sticky;top:0;z-index:5;background:var(--surface-1);padding:8px 0;margin:0}
.nav{display:flex;align-items:center;gap:8px;flex:1;min-width:240px}.nav input{flex:1;accent-color:var(--text-secondary)}
.nav button{font:inherit;font-size:12px;border:1px solid var(--grid);background:var(--surface-1);color:var(--text-primary);border-radius:6px;padding:3px 10px;cursor:pointer}
.nav button:disabled{opacity:.4;cursor:default}.mix{display:flex;gap:2px;height:12px;min-width:110px}.mix i{display:block;height:12px;border-radius:2px}
#pacmp th,#pacmp td,#palearn th,#palearn td{padding:5px 7px}#pacmp td:first-child,#palearn td:first-child{white-space:nowrap}#pacmp tr:first-child th{border-bottom:0;text-align:center}
#sgalgos td:first-child{min-width:200px}#sgsit tr:first-child th,#sgcmp tr:first-child th,#origcmp tr:first-child th,#fastcmp tr:first-child th{border-bottom:0;text-align:center}
footer{margin-top:36px;font-size:12px;color:var(--text-secondary)}
</style></head>
<body><div class="viz-root">
<h1>Nasdaq-100 RL agent: momentum + memory model</h1>
<p class="sub">Each day the agent picks long, cash or short on the Nasdaq-100 for the next few trading days, starting from a $10,000
account. Built from <code>results/</code> by <code>src/dashboard.py</code>.</p>
<p class="sub"><b>New models:</b> <a href="#trend" style="color:inherit">original agent + price action + trend following</a>, and a <a href="#fast" style="color:inherit">fast model</a> that adds hourly trades to it.</p>

<div id="dd" hidden>
<h2 class="part">Full model: memory + momentum + price action + drawdown</h2>
<p class="note">The agent is rewarded when a trade makes money and when the account value grows. It is punished for drawdown
inside a trade, gets extra when take-profit is reached and loses a little when stop-loss is reached. Each day it picks one of three actions: long, cash (do nothing) or short. A long is held for up to 3 days after its last signal and a short for up to 2, unless a new decision replaces it. The big-trend policy covers the strongest trends: in a big uptrend, within 5% of the 1-year high while price action is not a downtrend, the agent stays long instead of going to cash. It only shorts when three things agree: price action is a downtrend, 20-day momentum is down and volatility is above its 3-year middle. Even then, a good long comes first, except in a big downtrend: 15% or more below the 1-year high, with that high at least 2 months old. There the short comes first, and a buy is only half the normal size until the price is back above its 50-day average. An open short is closed as soon as price action gives a buy signal: a hammer or bullish engulfing candle, a close above the 20-day high, or an uptrend. It reads price action from real daily candles: rising swing highs and lows (uptrend), falling ones (downtrend) or a range. It trades in whole lots: one lot is 10% of the account and the most it holds is 10. The number of lots falls when volatility rises or the account falls, and it only trades again when that number changes. Under half a lot, it stays out. Positions shrink as the account falls and reach zero at a 25% drawdown. The model never borrows: its largest position is 1x the account. The 2x to 5x versions borrow: they take 2 to 5 times the position, up to 2 to 5 times the account.
Real market data only: trained on daily Nasdaq-100 closes and traded at QQQ's own closing prices with its dividends (Yahoo Finance). Costs are estimates:
$0.03 per share per trade, and the T-bill rate + 1.5% a year on borrowed money. The reward was designed on 2003–2017 only.</p>
<div class="card"><h3 id="nowtitle"></h3><p class="note" id="nownote"></p><div class="scroll" id="nowtable"></div></div>
<div class="ctl" id="ddctl"></div>
<div class="kpis" id="ddkpis"></div>
<div class="card" id="ddchart"></div>

<div id="pa" hidden>
<h2>Signals on the real price: full model</h2>
<p class="note" id="signote"></p>
<div class="card" id="sigchart"></div>
<details><summary>All signals shown in the chart</summary><div class="scroll" id="sigtable"></div></details>
<h2 id="trend">New: original agent + price action + trend following</h2>
<p class="note">While the Nasdaq-100 closes above its 200-day average, the trend is up and the model is always long. It no longer waits in cash or shorts in an up trend. When the price is below that average, the original agent + price action decides as before: long, cash or short.
It always uses the whole account, with no drawdown limit.</p>
<p class="note" id="orignote"></p>
<div class="card" id="origchart"></div>
<details><summary>All signals of the version shown in the chart</summary><div class="scroll" id="origtable"></div></details>
<div class="card" id="origline" style="margin-top:16px"></div>
<div class="card"><h3>Every period</h3><p class="note">Bold is the best of the five. "With PA" is the original agent + price action, without the trend rule. The rules were chosen on the first two periods only.</p><div class="scroll" id="origcmp"></div></div>
<p class="note">As one account, $10,000 became $34,690 in 2003–2017 with a worst drawdown of 35.5% (without the trend rule: $16,771 and 39.2%). In 2018–2026 it became $46,642 against $37,190, with a worst drawdown of 36.7% against 35.1%. Buy and hold made about $44,500 in 2018–2026.
In 2023–2026 it became $24,471 against $22,932, with the same worst drawdown of 19.9%. Trading one day later it is also ahead: $24,897 against $12,629 in 2003–2017 and $58,459 against $46,415 in 2018–2026.</p>
<p class="note">Since 2018 it was long on 98% of days, so it now behaves almost like buy and hold. In 2026 it was exactly buy and hold. Most of the extra money comes from being long more often: with the trend on the wrong dates, it made as much money in 65% of tries, but kept the drawdown as low in only 4%.
Averages of 150 and 250 days gave similar results. Breakouts of 20 and 55 days helped much less. It passed the data-leak check.</p>
<details id="flexhold"><summary>About the versions with a flexible hold and more shorts</summary>
<p class="note">New is how long a long is held. It used to be 5 days after the last buy signal. Now it depends on how wild the market is on the day of the signal: 20 days in a calm market, 12 in a normal one and 5 in a wild one.
Calm, normal and wild are the lowest, middle and highest third of volatility over the last 3 years. Price action still closes a long early at a downtrend, unless the agent says long again that day, and a short signal replaces it. These two end most longs: in 2003–2017 only 27 of 172 lasted until their window ran out.
The buy signals are the same as before: the agent still learns from the result after 5 days. It always uses the whole account, with no drawdown limit or lots.</p>
<p class="note">Shorts come from two price-action entries: an up day while the price is below a falling 50-day average, and a new lower high. A short lasts 1 day, plus one more for each day the entry repeats.
A price-action buy signal closes it and blocks new shorts, and a long signal always comes first. While an entry's record of results is clearly bad, its shorts are half size.</p>
<p class="note"><b>Flexible hold.</b> As one account, $10,000 became $55,502 in 2003–2017 with a worst drawdown of 20.9% (5-day hold: $35,369 and 23.2%; 12 days in every market: $46,954 and 20.9%). In 2018–2026 the gain is small: $32,401 against $31,241, both with a worst drawdown of 30.2%.
In 2024–2026 it made a little less: $15,010 against $15,620. Trading one day later gives $27,114 for 2003–2017 (5-day hold: $22,432) and $33,106 for 2018–2026 ($32,848).
In 2003–2017, volatility taken from the wrong dates never made as much money in 250 tries. Windows that depend on price action, momentum or the agent's confidence helped less, and a window picked by the agent itself did worse than 12 days for every trade.</p>
<p class="note"><b>Shorts.</b> With the 5-day hold, the new shorts earned $4,920 in 2003–2017 but lost $1,482 in 2018–2026. Leaving out all shorts gives $31,518 (28.4% drawdown) and $33,615 (35.0%), so since 2018 they lower the drawdown but do not make money.
The original agent + price action, before the new shorts, made $16,771 (39.2%) in 2003–2017 and $37,190 (35.1%) in 2018–2026. That is still the most money since 2018. Both versions passed the data-leak check.</p>
</details>
<h2 id="fast">New: fast model, hourly trades on top of the trend model</h2>
<p class="note">Overnight it holds the position of the original agent + price action + trend model. At the open it sells and waits one hour. Then, at the end of every hour, it compares the price with its normal range for that time of day, measured over the last 14 days.
Above the range it goes long, below it short, inside it stays in cash. At the close it takes the overnight position again. That is about 1.4 trades a day.</p>
<p class="note">This is hourly trading, not true high-frequency trading. That happens in milliseconds and needs tick data and a direct exchange connection.</p>
<p class="note" id="fastnote"></p>
<div class="card" id="fastchart"></div>
<details><summary>All trades shown in the chart</summary><div class="scroll" id="fasttable"></div></details>
<div class="card" id="fastline" style="margin-top:16px"></div>
<div class="card"><h3>Against the daily models</h3><p class="note">Every account starts with $10,000. The version was chosen on April to December 2024, so 2024 is not a clean test. The other years were not used. Bold is the best of the five.</p><div class="scroll" id="fastcmp"></div></div>
<div class="card"><h3>Where the money came from</h3><p class="note">Since 2022, before costs and dividends. The account grows, so the same move earns more in later years.</p><div class="scroll" id="fastparts"></div></div>
<p class="note"><b>2022–2024.</b> $10,000 became $14,250 with a worst drawdown of 20.3%. The trend model made $12,036 (36.1%), buy and hold $13,022 (34.6%) and the full model $13,628 (15.5%). It beat buy and hold by losing less in 2022 and making more in 2024. In 2023, a strong up year, it made less than half as much as buy and hold.
With day trades one hour late it made $13,325, with double costs $11,945. Other ranges (7 to 30 days, 0.75 to 1.25 times as wide) made $12,900 to $16,200. The same day trades on the wrong days did at least as well in 1% of tries.</p>
<p class="note"><b>Be careful with this one.</b> In 2014–2021 it made $21,182, while the trend model made $52,621 and buy and hold $49,321, and its drawdown was deeper too (31.7% against 25.0% and 28.4%). It trades so often that costs decide a lot: they took $12,082 in those years at 3 cents per share. At 1 cent it would have made $45,536, still less than buy and hold.
It also needs orders filled at the open, at the end of each hour and at the close every day. It passed the data-leak check, by the hour.</p>
<p class="note">Hourly prices since 26 January 2024 come from Yahoo. Older ones come from a public one-minute file without a stated source. They match the official daily opens and closes, 99% of them within 0.13%. On 17 to 25 January 2024 there are no hourly prices, so it held the trend model's position.</p>
<h2>Algorithms give the signals, RL selects one and sets the position</h2>
<p class="note">Ten simple trading algorithms each say buy, short or nothing at every close. The RL agent keeps a record for each one: the drawdown reward its buy signals and its short signals have earned so far. It learns from every signal, also from those it did not follow. The record is adjusted to the day: how did this algorithm do under the same price action and momentum, and when the memory model said the same? Each day it follows the signal with the best adjusted record, but only if it still looks good after allowing for luck.
Then it sets the position: 25, 50, 75 or 100% of the full size, smaller for signals that usually fall a lot before they pay. The full size itself shrinks when the market gets wild or the account falls, and reaches zero at a 25% drawdown.
Every signal it follows opens its own position. A long closes after 5 days and a short after 2, or earlier when the agent follows a signal the other way. Only the trend / short rule may open a short, because the shorts of the other algorithms lost money in 2003–2017. It never borrows.</p>
<p class="note" id="sgnote"></p>
<div class="card" id="sgchart"></div>
<details><summary>All positions shown in the chart</summary><div class="scroll" id="sgtable"></div></details>
<div class="card" style="margin-top:16px"><h3>What RL did with each algorithm</h3><p class="note" id="sgalgonote"></p><div class="scroll" id="sgalgos"></div></div>
<div class="card"><h3>What RL expects from a buy signal, by situation</h3><p class="note" id="sgsitnote"></p><div class="scroll" id="sgsit"></div></div>
<div class="card" id="sgline" style="margin-top:16px"></div>
<div class="card"><h3>Every period</h3><p class="note">Bold is the best of the five. "Before" is the same model without price action, momentum and memory in the selection. "Always long" uses the full model's position sizing but no signals. The settings of the new model were chosen on the first two periods only.</p><div class="scroll" id="sgcmp"></div></div>
<p class="note">As one account, $10,000 became $31,819 in 2003–2017 with a worst drawdown of 16.1% (before price action, momentum and memory were added: $28,901 and 19.5%; full model: $43,829 and 18.2%; buy and hold: $52,419 and 53.4%). In 2018–2026 it became $23,702 with 17.6% (before: $22,856 and 18.5%; full model: $22,657 and 16.7%; buy and hold: $44,717 and 35.1%).
What was added: memory helped most and price action a little. Momentum did not help on its own, but it did a little when it was combined with price action. With all three on wrong dates, the model did at least as well in only 5% of tries.
Simply staying long with the same position sizing still made more: $45,542 (25.8% drawdown) in 2003–2017 and $28,883 (20.7%) in 2018–2026. Following the majority of the ten algorithms, without RL, made much less: $7,011 (50.7%) in 2003–2017.
It is still not certain that it picks good days: the same trades on random dates did at least as well in 23% of tries. Shorts lost $478 in 2003–2017, so the agent had stopped shorting by 2018. Trading one day later gives $28,783 for 2003–2017 and $20,471 for 2018–2026. It passed the data-leak check.</p>
<h2>Multi-position model on the real price</h2>
<p class="note">It builds on the original agent + price action: the same 5-day window, and price action still adjusts what it has learned and closes trades early. Three things are different.
It learns from the drawdown reward, with a bigger take-profit bonus (0.6 instead of 0.2). It opens a new position on every day with a signal, usually half of the full size, instead of one big position. And positions shrink when the market gets wild or the account falls, to zero at a 25% drawdown.
Each long closes after 5 days and each short after 2. Shorts come only from the short rule. In a big uptrend it opens longs even without a learned signal. It never borrows.</p>
<p class="note" id="mpnote"></p>
<div class="card" id="mpchart"></div>
<details><summary>All positions shown in the chart</summary><div class="scroll" id="mptable"></div></details>
<div class="card" id="mpline" style="margin-top:16px"></div>
<div class="card"><h3>Every period</h3><p class="note">Bold is the best of the four. The settings of the multi-position model were chosen on the first two periods only.</p><div class="scroll" id="mpcmp"></div></div>
<p class="note">As one account, $10,000 became $38,639 in 2003–2017 with a worst drawdown of 20.0% (original + price action: $16,771 and 39.2%; full model: $43,829 and 18.2%). In 2018–2026 it became $25,246 with 19.1% (original + price action: $37,190 and 35.1%; full model: $22,657 and 16.7%).
What each part did in 2003–2017: with the old take-profit bonus it made $29,236 (18.7% drawdown), with one big position $42,732 (22.2%), and without shrinking positions $43,825 but with a 41.1% drawdown. So opening more positions lowered the drawdown a little and also the profit. Shrinking positions did most of the work on drawdown.
The gain is not certain. Wrong dates did at least as well in 11% of tries for price action, 28% for the short rule and 5% for the big uptrends. Trading one day later gives $33,173 for 2003–2017 and $25,802 for 2018–2026. It passed the data-leak check.</p>
<h2>Price-action model</h2>
<p class="note">The full model at 1x. It reads swing highs and lows on real Nasdaq-100 daily candles. When the last swing high and the last swing low
are both higher than the ones before, it reads an uptrend. When both are lower, a downtrend. Anything else is a range. The reading adjusts what the agent has learned about each situation, using the result 3 days after each past reading.</p>
<div class="card" id="pachart"></div>
<div class="grid2" style="margin-top:16px">
<div class="card"><h3>What it read and what it did</h3><p class="note" id="palearnnote"></p><div class="scroll" id="palearn"></div>
<div class="legend"><span><i style="background:var(--series-1)"></i>Long</span><span><i style="background:var(--axis)"></i>Cash</span><span><i style="background:var(--series-2)"></i>Short</span></div></div>
<div class="card"><h3>With and without price action</h3><p class="note">Every period at 1x. Bold is the better of the two. "With" includes the short rule and its early exit. Both use the big-trend policy and the smaller buys in big downtrends. Settings were chosen on the first two periods only.</p><div class="scroll" id="pacmp"></div></div>
</div>
<div class="card" id="paline" style="margin-top:16px"></div>
<p class="note">The settings were chosen on 2003–2017. There, moving one part's dates at random did at least as well in 6% of tries for the swing labels, 8% for the short rule, 1% for the big-downtrend shorts and 32% for the big-trend policy. So the big-trend policy earns more mostly by keeping the account invested on more days, not by picking better days.
From 2018 to 2026 as one account, $10,000 became $22,657, with a worst drawdown of 16.7%. It was $16,890 (15.8% drawdown) without the big-trend policy, $19,524 (13.5%) with a 20% drawdown limit, $23,620 (16.4%) with exact sizes instead of lots, $28,022 (18.8%) without price action and the short rule, and $25,751 (16.1%) without any shorts. Always long with the same sizing made $27,299 (19.0%), so in these years the signals lowered the drawdown but also the profit. Shorts made money in 2003–2017 and lost money after that.
Data-leak check: replacing every price after 24 random dates with fake ones changed no earlier decision, position or account value. The model trades at the same close it decides on. Trading one day later turns $43,829 into $34,505 for 2003–2017 and $22,657 into $21,070 for 2018–2026.
"Always long" uses the same position sizing but ignores the agent.</p>
<h2>New training method: one training per market regime</h2>
<p class="note">Every day gets one of five regimes from prices known that day. Big down: 15% or more below a 1-year high that is at least 2 months old. Big up: within 5% of the 1-year high with a rising 50-day average.
Small up: price above a rising 50-day average. Small down: price below a falling one. Sideways: the rest. The agent then learns each situation separately in each regime. It starts from what it learned in all regimes together,
because most situations have too few days in one regime to learn from alone. This method has no big-trend policy.</p>
<div class="card" id="rgchart"></div>
<div class="grid2" style="margin-top:16px">
<div class="card"><h3>What each method did in each regime</h3><p class="note" id="rgnote"></p><div class="scroll" id="rgtable"></div></div>
<div class="card"><h3>New method against the current model</h3><p class="note">Every period at 1x. Bold is the best of the three. "Same rules" is the current model without the big-trend policy, so only the training differs from the new method. Settings were chosen on the first two periods only.</p><div class="scroll" id="rgcmp"></div></div>
</div>
<div class="card" id="rgline" style="margin-top:16px"></div>
<p class="note">On 2003–2017, putting the regimes on wrong dates did at least as well in only 1% of tries, and $10,000 became $45,248 against $43,829 for the current model. It did not last: from 2018 to 2026 it became $13,874 against $22,657. The current model therefore stays the main one.</p>
<h2>Leverage</h2>
</div>
<div class="grid2" style="margin-top:16px">
<div class="card"><h3>Max drawdown by leverage</h3><p class="note" id="ddbarnote"></p><div id="ddbars"></div></div>
<div class="card"><h3>Max drawdown in every period</h3><p class="note">Values deeper than the 25% limit are marked ▲. The 2000–2012 column starts in 2003: the years before are used to warm up the inputs.</p>
<div class="scroll" id="ddgrid"></div></div>
</div>
<div class="card scroll" id="ddtable" style="margin-top:16px"></div>
<p class="note">DD = drawdown. Return ÷ DD uses the yearly return. Costs include interest. "Bigger on high scores" sizes each trade from 0.5x to 1.5x by how the signal's score ranks against earlier signals.
"Always long" uses the same volatility and drawdown sizing but ignores the agent's direction: it shows how much of the result comes from sizing alone.
"Without the short rule" lets the agent learn its own shorts, as it did before. Short profit is before costs.</p>
</div>

<h2 class="part" id="origpart">Original agent, futures account</h2>
<p class="note">The first version of the reward: 5-day move minus cost, with no drawdown term. It trades whole Micro E-mini (MNQ)
contracts, which on $10,000 means up to 3.3x leverage in 2024–2025.</p>
<p class="note"><b>Data warning:</b> this section still uses the project's first price file. On most days from 22 Jan 2003 to 6 May 2005 that file holds the
day's high or low instead of the close, which makes the results below look better than they should. The section above uses corrected data.</p>
<div class="kpis" id="kpis"></div>

<h2>$10,000 account over the test period</h2>
<p class="note">Equity of every strategy after costs. Hover for values; click a name to hide or show it. Four lines are on to start with.
The full model trades QQQ shares, never more than the account can pay for, and cuts the position when the account falls. The others trade whole futures contracts worth up to 3.3x the account, so compare drawdown as well as profit.</p>
<div class="card" id="eq"></div>

<h2>What the agent held, on the real price</h2>
<p class="note">Nasdaq-100 close in the 2024–2025 test. Shading shows the contracts the RL agent actually held that day.</p>
<div class="card" id="px"></div>

<h2>Backtest results by period</h2>
<div class="card" id="bt"></div>

<h2>Forecast quality</h2>
<p class="note">Hit rate = share of trades where the 5-day move went the predicted way. Coverage = share of days the model traded.</p>
<div class="card" id="fq"></div>

<div class="grid2" style="margin-top:16px">
<div class="card"><h3 style="margin:0 0 4px;font-size:14px">Memory model gate, test days</h3>
<p class="note" style="margin-top:0">Why the memory model did or did not issue a signal.</p><div id="gate"></div></div>
<div class="card"><h3 style="margin:0 0 4px;font-size:14px">RL agent actions, test days</h3>
<p class="note" style="margin-top:0">What the agent chose to do each day.</p><div id="acts"></div></div>
</div>

<h2>Learned policy</h2>
<p class="note" id="polnote"></p>
<div class="card scroll" id="pol"></div>

<div id="extra"></div>
<footer id="foot"></footer>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
(function(){
const D = JSON.parse(document.getElementById('data').textContent);
const $ = (s, el=document) => el.querySelector(s);
const NS = 'http://www.w3.org/2000/svg';
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmtUSD = v => v == null ? '–' : '$' + Math.round(v).toLocaleString('en-US');
const fmtPct = (v, d=1) => v == null ? '–' : (v*100).toFixed(d) + '%';
const fmtNum = (v, d=2) => v == null ? '–' : Number(v).toFixed(d);
const SL = D.split_labels;

// Fixed colour per entity (never by rank). Buy & hold is the neutral reference line.
const COLOR = {
  'RL agent (momentum + memory model)': 'var(--series-1)',
  'trend rule (200-day avg)': 'var(--series-2)',
  'memory model alone (long/short)': 'var(--series-3)',
  'memory model alone': 'var(--series-3)',
  'memory model alone (long only)': 'var(--series-6)',
  'grid trading': 'var(--series-4)',
  'mean-reversion rule': 'var(--series-5)',
  'buy and hold': 'var(--neutral)',
  'original agent': 'var(--series-1)',                 // same agent as "RL agent" above, same colour
  'with price action': 'var(--lev-1)', 'without price action': 'var(--pa-off)', 'always long, same sizing': 'var(--pa-long)',
  'full model (memory + momentum + PA + drawdown)': 'var(--lev-1)', 'full model 2x': 'var(--lev-2)', 'trained per market regime': 'var(--rg)', 'original + price action': 'var(--orig-pa)', 'original + PA, more shorts': 'var(--more-sh)', 'original + PA, flexible hold': 'var(--flex)', 'original + PA + trend': 'var(--trend)', 'fast model': 'var(--fast)', 'full model': 'var(--lev-1)', 'multi-position model': 'var(--multi)', 'algo signals + RL': 'var(--algo)',
};
const FULL = 'full model (memory + momentum + PA + drawdown)';
const isMain = n => n === FULL || n === 'with price action';
const colorOf = n => COLOR[n] || 'var(--neutral)';
const isRef = n => n === 'buy and hold';
const swatch = n => isRef(n) ? '<i class="sw dash"></i>' : `<i class="sw" style="background:${colorOf(n)}"></i>`;

function el(tag, attrs={}, parent){ const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }

function niceTicks(lo, hi, n=5){
  if (lo === hi){ lo -= 1; hi += 1; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1,2,2.5,5,10].map(m => m*mag).find(s => s >= raw);
  const a = Math.floor(lo/step)*step, b = Math.ceil(hi/step)*step, out = [];
  for (let v = a; v <= b + step*1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function monthTicks(dates, every=3){
  const out = []; let prev = '';
  dates.forEach((d, i) => { const ym = d.slice(0,7); if (ym !== prev){ prev = ym;
    const m = +d.slice(5,7); if ((m-1) % every === 0) out.push(i); } });
  return out;
}
const MON = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const monLabel = d => MON[+d.slice(5,7)-1] + ' ' + d.slice(0,4);
const dayLabel = d => +d.slice(8,10) + ' ' + MON[+d.slice(5,7)-1] + ' ' + d.slice(0,4);

function segmented(host, options, value, onChange){
  const g = document.createElement('div'); g.className = 'grp';
  options.forEach(([v, label]) => { const b = document.createElement('button'); b.textContent = label;
    b.className = v === value ? 'on' : ''; b.onclick = () => { [...g.children].forEach(x => x.className = '');
      b.className = 'on'; onChange(v); }; g.appendChild(b); });
  host.appendChild(g); return g;
}

// ---------- Line chart with crosshair tooltip ----------
function lineChart(host, {dates, series, yFmt, yTick, height=330, hidden, zero}){
  host.innerHTML = '';
  const W = 1000, H = height, m = {l:70, r:16, t:12, b:28};
  const wrap = document.createElement('div'); wrap.className = 'wrap'; host.appendChild(wrap);
  const svg = el('svg', {viewBox:`0 0 ${W} ${H}`, role:'img'}, wrap);
  const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
  const vis = series.filter(s => !hidden.has(s.name));
  let lo = Infinity, hi = -Infinity;
  vis.forEach(s => s.values.forEach(v => { if (v != null){ lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
  if (zero){ lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  if (!isFinite(lo)){ lo = 0; hi = 1; }
  const ticks = niceTicks(lo, hi); lo = ticks[0]; hi = ticks[ticks.length-1];
  const n = dates.length, x = i => m.l + (W-m.l-m.r) * i / Math.max(n-1, 1), y = v => m.t + (H-m.t-m.b) * (hi - v) / (hi - lo);
  ticks.forEach(t => { el('line', {class:'gl', x1:m.l, x2:W-m.r, y1:y(t), y2:y(t)}, svg);
    el('text', {x:m.l-8, y:y(t)+4, 'text-anchor':'end'}, svg).textContent = (yTick||yFmt)(t); });
  monthTicks(dates, n > 1500 ? 12 : n > 700 ? 6 : 3).forEach(i => { el('line', {class:'ax', x1:x(i), x2:x(i), y1:H-m.b, y2:H-m.b+4}, svg);
    el('text', {x:x(i), y:H-m.b+17, 'text-anchor':'middle'}, svg).textContent = monLabel(dates[i]); });
  el('line', {class:'ax', x1:m.l, x2:W-m.r, y1:H-m.b, y2:H-m.b}, svg);
  // Draw reference first, highlighted series (slot 1) last so it sits on top.
  const order = [...vis].sort((a, b) => (isRef(b.name) - isRef(a.name)) || (isMain(a.name) - isMain(b.name)));
  order.forEach(s => { let d = '';
    s.values.forEach((v, i) => { if (v == null) return; d += (d ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(v).toFixed(1); });
    el('path', {d, fill:'none', stroke:colorOf(s.name), 'stroke-width': isMain(s.name) ? 2.5 : 2,
      'stroke-dasharray': isRef(s.name) ? '6 4' : 'none', 'stroke-linejoin':'round'}, svg); });
  const cross = el('line', {class:'ax', y1:m.t, y2:H-m.b, visibility:'hidden'}, svg);
  const dots = vis.map(s => el('circle', {r:4.5, fill:colorOf(s.name), stroke:'var(--surface-2)', 'stroke-width':2, visibility:'hidden'}, svg));
  const hit = el('rect', {x:m.l, y:m.t, width:W-m.l-m.r, height:H-m.t-m.b, fill:'transparent'}, svg);
  function move(ev){
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
    const i = Math.max(0, Math.min(n-1, Math.round((px - m.l) / (W-m.l-m.r) * (n-1))));
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
    vis.forEach((s, k) => { const v = s.values[i]; dots[k].setAttribute('visibility', v == null ? 'hidden' : 'visible');
      if (v != null){ dots[k].setAttribute('cx', x(i)); dots[k].setAttribute('cy', y(v)); } });
    const rows = vis.map(s => [s.name, s.values[i]]).filter(r => r[1] != null).sort((a, b) => b[1] - a[1]);
    tip.innerHTML = `<b>${dayLabel(dates[i])}</b>` + rows.map(([nm, v]) =>
      `<div><span>${swatch(nm)}${esc(nm)}</span><span>${yFmt(v)}</span></div>`).join('');
    tip.style.display = 'block';
    const tx = (x(i) / W) * r.width, tw = tip.offsetWidth;
    tip.style.left = (tx + 14 + tw > r.width ? tx - tw - 14 : tx + 14) + 'px'; tip.style.top = '8px';
  }
  hit.addEventListener('pointermove', move);
  hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden');
    dots.forEach(d => d.setAttribute('visibility', 'hidden')); });
}

// ---------- Horizontal bar chart ----------
function hbars(host, rows, {fmt, max, ref, labelW=250, W=1000, valueColumn=false}){
  host.innerHTML = '';
  const bh = 20, gap = 10, m = {t:6, b:ref ? 22 : 6}, H = m.t + m.b + rows.length * (bh + gap);
  const svg = el('svg', {viewBox:`0 0 ${W} ${H}`, role:'img'}, host);
  const x0 = labelW, x1 = W - 90, mx = max || Math.max(...rows.map(r => r.value || 0)) || 1, x = v => x0 + (x1 - x0) * v / mx;
  rows.forEach((r, k) => { const yy = m.t + k * (bh + gap);
    el('text', {x:x0 - 10, y:yy + bh/2 + 4, 'text-anchor':'end', style:'fill:var(--text-primary);font-size:12.5px'}, svg).textContent = r.label;
    const w = Math.max(0, x(r.value || 0) - x0);
    const bar = el('rect', {x:x0, y:yy, width:w, height:bh, rx:3, fill:r.color || 'var(--series-1)'}, svg);
    el('title', {}, bar).textContent = `${r.label}: ${fmt(r.value)}${r.extra ? ' · ' + r.extra : ''}`;
    el('text', {x:valueColumn ? x1 + 12 : x0 + w + 8, y:yy + bh/2 + 4}, svg).textContent = fmt(r.value); });
  if (ref){ const rx = x(ref.value);
    el('line', {x1:rx, x2:rx, y1:m.t - 4, y2:H - m.b + 4, stroke:'var(--text-secondary)', 'stroke-width':1.5, 'stroke-dasharray':'4 3'}, svg);
    el('text', {x:rx, y:H - 6, 'text-anchor':'middle'}, svg).textContent = ref.label; }
}

// ---------- Tables ----------
function table(host, cols, rows, {sortable=true, hl}={}){
  const t = document.createElement('table'); if (sortable) t.className = 'sortable';
  const head = document.createElement('tr'); t.appendChild(head);
  cols.forEach((c, j) => { const th = document.createElement('th'); th.textContent = c.label; head.appendChild(th);
    if (sortable) th.onclick = () => { const dir = th.classList.contains('desc') ? 1 : -1;
      [...head.children].forEach(h => h.className = ''); th.className = dir > 0 ? 'asc' : 'desc';
      rows.sort((a, b) => { const va = a[c.key], vb = b[c.key];
        if (typeof va === 'number' && typeof vb === 'number') return dir * (va - vb);
        return dir * String(va).localeCompare(String(vb)); }); body(); }; });
  function body(){ while (t.children.length > 1) t.removeChild(t.lastChild);
    rows.forEach(r => { const tr = document.createElement('tr'); if (hl && hl(r)) tr.className = 'hl';
      tr.innerHTML = cols.map(c => `<td>${c.html ? c.html(r) : esc(c.fmt ? c.fmt(r[c.key], r) : (r[c.key] ?? '–'))}</td>`).join('');
      t.appendChild(tr); }); }
  body(); host.appendChild(t); return t;
}

// ---------- Drawdown agent and leverage ----------
(function(){
  if (!D.drawdown) return;
  $('#dd').hidden = false;
  const R = D.drawdown.rows, W = D.drawdown.windows, wins = Object.keys(W), LIMIT = D.drawdown.limit;
  const title = w => w[0].toUpperCase() + w.slice(1).replace('-', '–');
  const label = n => n === 'simple reward' ? 'original agent' : n === 'simple reward + price action' ? 'original + price action' : n === 'simple reward + price action + trend' ? 'original + PA + trend' : n === 'simple reward + price action, more shorts, 5-day hold' ? 'original + PA, more shorts' : n === 'simple reward + price action, more shorts' ? 'original + PA, flexible hold' : n === 'drawdown reward 1x' ? FULL : n.replace('drawdown reward', 'full model');
  const row = (w, agent, lev=1) => R.find(r => r.window === w && r.agent === agent && r.leverage === lev);
  const levels = [...new Set(R.filter(r => r.agent === 'drawdown reward').map(r => r.leverage))];
  let win = wins[wins.length - 1], mode = 'dd';
  const hidden = new Set(['full model 2x', 'trained per market regime', 'multi-position model', 'original + PA, more shorts', 'original + PA, flexible hold']);    // one click away
  segmented($('#ddctl'), wins.map(w => [w, title(w)]), win, v => { win = v; draw(); });

  const host = $('#ddchart'), ctl = document.createElement('div'); ctl.className = 'ctl'; host.appendChild(ctl);
  segmented(ctl, [['dd', 'Drawdown'], ['equity', 'Account value'], ['size', 'Position size']], mode, v => { mode = v; chart(); });
  const chips = document.createElement('div'); chips.className = 'chips'; host.appendChild(chips);
  const plot = document.createElement('div'); host.appendChild(plot);
  const note = document.createElement('p'); note.className = 'note'; note.style.margin = '8px 0 0'; host.appendChild(note);
  const NOTES = {dd: 'Fall from the highest account value so far in the period.', equity: 'Value of $10,000 after costs and interest.',
    size: 'Position as a multiple of the account. Below zero is short. It shrinks when the market gets wild or the account falls.'};

  function chart(){
    const c = W[win], src = mode === 'size' ? c.size : c.equity, names = Object.keys(src);
    chips.innerHTML = '';
    names.map(label).forEach(nm => { const b = document.createElement('button'); b.innerHTML = swatch(nm) + esc(nm);
      if (hidden.has(nm)) b.className = 'off';
      b.onclick = () => { hidden.has(nm) ? hidden.delete(nm) : hidden.add(nm); chart(); }; chips.appendChild(b); });
    let series = names.map(k => ({name:label(k), values:src[k]}));
    if (mode === 'dd') series = series.map(s => { let peak = -Infinity;
      return {name:s.name, values:s.values.map(v => { peak = Math.max(peak, v); return v / peak - 1; })}; });
    const f = {dd: [v => fmtPct(v), v => fmtPct(v, 0)], equity: [fmtUSD, fmtUSD], size: [v => fmtNum(v) + 'x', v => fmtNum(v, 1) + 'x']}[mode];
    lineChart(plot, {dates:c.dates, series, hidden, zero: mode !== 'equity', yFmt:f[0], yTick:f[1]});
    note.textContent = NOTES[mode];
  }
  // ----- Price-action model: candles with swings, what it did, with / without
  const UP = 'var(--series-1)', DOWN = 'var(--series-2)', FLAT = 'var(--axis)', LAYERS = D.drawdown.confidence_hold, TREND = D.drawdown.big_trend, KINDS = ['buy', ...(LAYERS ? ['add', 'trim'] : []), 'short', 'exit'], HALF = 'color-mix(in srgb, var(--series-1) 50%, var(--surface-2))';
  const READ = {uptrend:UP, downtrend:DOWN, range:FLAT};
  const SWING = {HH:'higher high', LH:'lower high', HL:'higher low', LL:'lower low', EH:'equal high', EL:'equal low'};
  const side = v => v > 0 ? 'long' : v < 0 ? 'short' : 'cash', sideColor = {long:UP, short:DOWN, cash:FLAT};
  // ----- Signals: every change of position, from the units actually held
  const cache = {}, NAME = {buy:'Buy', add:'Add', trim:'Trim', short:'Short', exit:'Exit to cash'};
  function signals(w, who='full'){
    if (cache[w + who]) return cache[w + who];
    const p = W[w].pa, pos = {full:p.pos, orig:p.orig_pos, opa:p.opa_pos, ms:p.ms_pos, ms5:p.ms5_pos, tf:p.tf_pos}[who], out = []; let open = null;
    pos.forEach((s, i) => { const prev = i ? pos[i-1] : 0, more = i && who === 'full' ? p.share[i] - p.share[i-1] : 0;
      if (s === prev){ if (s > 0 && more * (p.units[i] - p.units[i-1]) > 0) out.push({i, kind: more > 0 ? 'add' : 'trim', closed:null}); return; }
      let closed = null;
      if (open){ closed = open.side * (p.qqq[i] / p.qqq[open.i] - 1); open.result = closed; open.end = i; }
      open = s ? {i, kind: s > 0 ? 'buy' : 'short', side:s, closed} : null; out.push(open || {i, kind:'exit', closed}); });
    return cache[w + who] = out;
  }
  const signed1 = v => (v > 0 ? '+' : v < 0 ? '−' : '') + (Math.abs(v) * 100).toFixed(1) + '%';
  const signalText = g => NAME[g.kind] + (g.closed != null ? `, closed ${signed1(g.closed)}` : '');
  function marker(svg, kind, cx, cy, r=6){
    if (kind === 'exit') return el('circle', {cx, cy, r:r - 1.5, fill:'var(--surface-2)', stroke:'var(--text-primary)', 'stroke-width':1.8}, svg);
    if (kind === 'add' || kind === 'trim'){ const k = r * .8, col = kind === 'add' ? UP : 'var(--text-secondary)', g = el('g', {}, svg);
      el('circle', {cx, cy, r:k, fill:'var(--surface-2)', stroke:col, 'stroke-width':1.4}, g);
      el('path', {d:`M${cx - k*.55} ${cy}H${cx + k*.55}` + (kind === 'add' ? `M${cx} ${cy - k*.55}V${cy + k*.55}` : ''), stroke:col, 'stroke-width':1.4}, g); return g; }
    const d = kind === 'buy' ? 1 : -1;
    return el('path', {d:`M${cx} ${cy - d*r}L${cx + r} ${cy + d*r*.8}L${cx - r} ${cy + d*r*.8}Z`, fill: kind === 'buy' ? UP : DOWN, stroke:'var(--surface-2)', 'stroke-width':1.5, 'paint-order':'stroke'}, svg);
  }
  const icon = kind => { const s = el('svg', {viewBox:'0 0 16 16', style:'display:inline-block;width:14px;height:14px;vertical-align:-3px;margin-right:4px'}); marker(s, kind, 8, 8); return s.outerHTML; };
  const MARKS = KINDS.map(k => `<span>${icon(k)}${NAME[k]}</span>`).join('');
  // QQQ's price with coloured strips below it (the first strip in bold) and, if given, trade markers on the line
  function priceStrips(host, {from, end, strips, rows, aria, marks=[]}){
    const p = W[win].pa, dates = W[win].dates, n = end - from + 1, days = p.qqq.slice(from, end + 1);
    const VW = 1000, PH = 266, H = PH + 48 + 20 * strips.length, m = {l:110, r:16, t:14}, wrap = document.createElement('div'); wrap.className = 'wrap'; host.appendChild(wrap);
    const svg = el('svg', {viewBox:`0 0 ${VW} ${H}`, role:'img', 'aria-label':aria}, wrap), tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
    const ticks = niceTicks(Math.min(...days) * .97, Math.max(...days) * 1.03), lo = ticks[0], hi = ticks[ticks.length-1];
    const step = (VW - m.l - m.r) / Math.max(n - 1, 1), x = i => m.l + step * (i - from), y = v => m.t + (PH - m.t) * (hi - v) / (hi - lo), edge = i => Math.max(m.l, Math.min(VW - m.r, x(i) - step/2));
    ticks.forEach(t => { el('line', {class:'gl', x1:m.l, x2:VW-m.r, y1:y(t), y2:y(t)}, svg); el('text', {x:m.l-8, y:y(t)+4, 'text-anchor':'end'}, svg).textContent = '$' + t.toLocaleString('en-US'); });
    el('path', {d:days.map((v, k) => (k ? 'L' : 'M') + x(from + k).toFixed(1) + ' ' + y(v).toFixed(1)).join(''), fill:'none', stroke:'var(--neutral)', 'stroke-width':1.6, 'stroke-linejoin':'round'}, svg);
    strips.forEach(([name, color], row) => {
      const top = PH + 14 + 20 * row; el('text', {x:m.l-8, y:top+11, 'text-anchor':'end', style: row ? '' : 'font-weight:600;fill:var(--text-primary)'}, svg).textContent = name;
      for (let i = from, s = from; i <= end + 1; i++) if (i > end || color(i) !== color(s)){
        const w = edge(i) - edge(s); el('rect', {x:edge(s), y:top, width:Math.max(.8, w - (w > 3 && i <= end ? 1 : 0)), height:14, rx:w > 6 ? 2 : 0, fill:color(s)}, svg); s = i; } });
    let lastX = -99;
    monthTicks(dates.slice(from, end + 1), n > 1500 ? 12 : n > 700 ? 6 : n > 300 ? 3 : 1).forEach(k => { const i = from + k; if (x(i) - lastX < 60 || x(i) > VW - m.r - 26) return; lastX = x(i);
      el('line', {class:'ax', x1:x(i), x2:x(i), y1:H-32, y2:H-28}, svg); el('text', {x:x(i), y:H-14, 'text-anchor':'middle'}, svg).textContent = monLabel(dates[i]); });
    const cross = el('line', {class:'ax', y1:m.t, y2:H-34, visibility:'hidden'}, svg), size = marks.length > 200 ? 3.8 : marks.length > 90 ? 4.6 : 6;
    marks.forEach(g => marker(svg, g.kind, x(g.i), y(p.qqq[g.i]) + (g.kind === 'buy' || g.kind === 'add' ? 11 : -11), size));
    const hit = el('rect', {x:m.l, y:m.t, width:VW-m.l-m.r, height:H-34-m.t, fill:'transparent'}, svg);
    hit.addEventListener('pointermove', ev => { const b = svg.getBoundingClientRect(), at = from + Math.max(0, Math.min(n - 1, Math.round(((ev.clientX - b.left) * VW / b.width - m.l) / step)));
      const g = marks.filter(g => Math.abs(x(g.i) - x(at)) <= 5).sort((a, b) => Math.abs(a.i - at) - Math.abs(b.i - at))[0], i = g ? g.i : at;
      cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
      tip.innerHTML = `<b>${dayLabel(dates[i])}</b>` + [['QQQ close', '$' + p.qqq[i].toFixed(2)], ...rows(i)].map(([l, v]) => `<div><span>${l}</span><span>${esc(v)}</span></div>`).join('');
      tip.style.display = 'block'; const tx = x(i) / VW * b.width, tw = tip.offsetWidth; tip.style.left = (tx + 14 + tw > b.width ? tx - tw - 14 : tx + 14) + 'px'; tip.style.top = '8px'; });
    hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden'); });
  }
  // The multi-position model: a marker when the number of open positions changes, and a list of every position
  const mpCache = {};
  function bookSignals(w){
    if (mpCache[w]) return mpCache[w];
    const c = W[w].pa.mp_open, out = [];
    c.forEach((n, i) => { const prev = i ? c[i-1] : 0; if (n === prev) return;
      out.push({i, n, kind: !n ? 'exit' : Math.sign(n) !== Math.sign(prev) ? (n > 0 ? 'buy' : 'short') : Math.abs(n) > Math.abs(prev) ? 'add' : 'trim'}); });
    return mpCache[w] = out;
  }
  const SHADE = n => !n ? FLAT : `color-mix(in srgb, ${n > 0 ? UP : DOWN} ${[0, 40, 70, 100][Math.min(3, Math.abs(n))]}%, var(--surface-2))`;
  function multiChart(from, end){
    const host = $('#mpchart'), p = W[win].pa, dates = W[win].dates, inside = g => g.i >= from && g.i <= end, all = bookSignals(win).filter(inside), list = p.mp_list.filter(inside); host.innerHTML = '';
    const closed = list.filter(q => q.end != null), won = closed.filter(q => q.result > 0).length, longs = list.filter(q => q.side > 0).length;
    let traded = 0; for (let i = from; i <= end; i++) traded += p.mp_units[i] !== (i ? p.mp_units[i-1] : 0);
    $('#mpnote').textContent = `Same price and same days as above. ${dayLabel(dates[from])} to ${dayLabel(dates[end])}: ${list.length} positions opened (${longs} long, ${list.length - longs} short), against ${signals(win, 'opa').filter(g => inside(g) && g.side).length} for original + price action and ${signals(win).filter(g => inside(g) && g.side).length} for the full model. `
      + `A new position often replaces one that closes the same day, so the account really traded on ${traded} days. ` + (closed.length ? `${won} of ${closed.length} closed positions made money (price change only).` : '');
    const kinds = ['buy', 'add', 'trim', 'short', 'exit'], chips = document.createElement('div'), TEXT = {buy:'First buy', add:'One more position', trim:'One position closed', short:'Short', exit:'All closed'};
    chips.className = 'legend'; chips.style.margin = '0 0 4px'; chips.innerHTML = kinds.map(k => `<span>${icon(k)}${TEXT[k]}</span>`).join(''); host.appendChild(chips);
    const held = (v, h) => side(v) + (v ? ` ${fmtNum(Math.abs(h))}x` : '');
    priceStrips(host, {from, end, marks:all, aria:'QQQ closing price with the signals of the multi-position model, and strips with its daily decision and the number of open positions',
      strips: [['Decision', i => sideColor[p.mp_action[i]]], ['Positions open', i => SHADE(p.mp_open[i])], ['Price action', i => READ[p.reading[i]]], ['Original + PA', i => sideColor[side(p.opa_pos[i])]], ['Full model held', i => sideColor[side(p.pos[i])]]],
      rows: i => { const g = all.find(g => g.i === i); return [['Decision', p.mp_action[i]], ...(p.mp_why[i] ? [['Decided by', p.mp_why[i]]] : []), ...(g ? [['Trade', TEXT[g.kind]]] : []), ['Positions open', Math.abs(p.mp_open[i])], ['Held', held(p.mp_open[i], p.mp_held[i])],
        ['Price action', p.reading[i]], ['Original + PA held', held(p.opa_pos[i], p.opa_held[i])], ['Full model held', held(p.pos[i], p.held[i])]]; }});
    const lg = document.createElement('div'); lg.className = 'legend'; host.appendChild(lg);
    lg.innerHTML = [[1, '1 long position'], [2, '2'], [3, '3 or more']].map(([n, t]) => `<span><i style="background:${SHADE(n)}"></i>${t}</span>`).join('') + `<span><i style="background:${DOWN}"></i>Short · downtrend</span><span><i style="background:${FLAT}"></i>Cash · range</span>`;
    const t = $('#mptable'); t.innerHTML = '';
    table(t, [{key:'date', label:'Opened'}, {key:'side', label:'Side'}, {key:'shares', label:'Shares'}, {key:'entry', label:'Opened at', fmt:v => '$' + v.toFixed(2)}, {key:'closed', label:'Closed'}, {key:'exit', label:'Closed at', fmt:v => v == null ? '–' : '$' + v.toFixed(2)},
      {key:'by', label:'Why it closed'}, {key:'res', label:'Result', fmt:signed1}],
      list.map(q => ({date:dates[q.i], side:side(q.side), shares:q.shares, entry:p.qqq[q.i], closed:q.end == null ? '–' : dates[q.end], exit:q.end == null ? null : p.qqq[q.end], by:q.by, res:q.result})));
  }
  // Algorithms + RL: one strip per algorithm, pale = it gave a signal, solid = the agent followed it
  const SG = Object.keys(D.drawdown.algorithms), sgCache = {}, sgMix = (v, color) => v ? `color-mix(in srgb, ${color} ${Math.round(20 + 80 * v)}%, var(--surface-2))` : FLAT;
  const SGTEXT = {buy:'First buy', add:'Position up', trim:'Position down', short:'Short', exit:'All closed'};
  function algoSignals(w){                                        // every day the number of shares held changed
    if (sgCache[w]) return sgCache[w];
    const u = W[w].pa.sg_units, out = [];
    u.forEach((n, i) => { const prev = i ? u[i-1] : 0; if (n === prev) return;
      out.push({i, kind: !n ? 'exit' : Math.sign(n) !== Math.sign(prev) ? (n > 0 ? 'buy' : 'short') : Math.abs(n) > Math.abs(prev) ? 'add' : 'trim'}); });
    return sgCache[w] = out;
  }
  const sgColor = (name, i) => { const p = W[win].pa, v = p.sg_says[name][i]; return v === '-' ? 'color-mix(in srgb, var(--axis) 45%, var(--surface-2))' : p.sg_from[i] === name ? (v === 'b' ? UP : DOWN) : `color-mix(in srgb, ${v === 'b' ? UP : DOWN} 32%, var(--surface-2))`; };
  function algoChart(from, end){
    const host = $('#sgchart'), p = W[win].pa, dates = W[win].dates, inside = g => g.i >= from && g.i <= end, all = algoSignals(win).filter(inside), list = p.sg_list.filter(inside); host.innerHTML = '';
    const closed = list.filter(q => q.end != null), won = closed.filter(q => q.result > 0).length, longs = list.filter(q => q.side > 0).length;
    let given = 0, followed = 0; for (let i = from; i <= end; i++){ given += SG.reduce((a, n) => a + (p.sg_says[n][i] !== '-'), 0); followed += p.sg_from[i] !== ''; }
    $('#sgnote').textContent = `Same price and same days as above. ${dayLabel(dates[from])} to ${dayLabel(dates[end])}: the algorithms gave ${given.toLocaleString('en-US')} signals and RL followed one on ${followed.toLocaleString('en-US')} of ${(end - from + 1).toLocaleString('en-US')} days. `
      + `That opened ${list.length} positions (${longs} long, ${list.length - longs} short), and the account really traded on ${all.length} days. ` + (closed.length ? `${won} of ${closed.length} closed positions made money (price change only).` : '');
    const chips = document.createElement('div'); chips.className = 'legend'; chips.style.margin = '0 0 4px'; chips.innerHTML = Object.keys(SGTEXT).map(k => `<span>${icon(k)}${SGTEXT[k]}</span>`).join(''); host.appendChild(chips);
    const held = (v, h) => side(v) + (v ? ` ${fmtNum(Math.abs(h))}x` : ''), who = (i, c) => SG.filter(n => p.sg_says[n][i] === c).join(', ') || 'none';
    priceStrips(host, {from, end, marks:all, aria:'QQQ closing price with the trades of the model that selects between algorithms, and strips with its daily decision, the size it chose and the signal of each algorithm',
      strips: [['RL decision', i => sideColor[p.sg_action[i]]], ['Size chosen', i => sgMix(p.sg_size[i], p.sg_action[i] === 'short' ? DOWN : UP)], ...SG.map(n => [n, i => sgColor(n, i)]), ['Full model held', i => sideColor[side(p.pos[i])]]],
      rows: i => { const g = all.find(g => g.i === i); return [['RL decision', p.sg_action[i]], ...(p.sg_from[i] ? [['Followed', p.sg_from[i]], ['Size chosen', fmtPct(p.sg_size[i], 0)]] : []), ['Say buy', who(i, 'b')], ['Say short', who(i, 's')], ['Price action', p.reading[i]], ['Momentum', p.momentum[i]], ['Memory model', {b:'up', s:'down', '-':'nothing'}[p.sg_says['memory model'][i]]], ...(g ? [['Trade', SGTEXT[g.kind]]] : []),
        ['Positions open', Math.abs(p.sg_open[i])], ['Held', held(p.sg_open[i], p.sg_held[i])], ['Full model held', held(p.pos[i], p.held[i])]]; }});
    const lg = document.createElement('div'); lg.className = 'legend'; host.appendChild(lg); const pale = c => `color-mix(in srgb, ${c} 32%, var(--surface-2))`;
    lg.innerHTML = [[UP, 'Buy signal, followed'], [pale(UP), 'Buy signal, not followed'], [DOWN, 'Short signal, followed'], [pale(DOWN), 'Short signal, not followed'], ['color-mix(in srgb, var(--axis) 45%, var(--surface-2))', 'No signal']].map(([c, t]) => `<span><i style="background:${c}"></i>${t}</span>`).join('') + '<span>Size chosen: stronger colour is bigger</span>';
    const t = $('#sgtable'); t.innerHTML = '';
    table(t, [{key:'date', label:'Opened'}, {key:'from', label:'Signal from'}, {key:'side', label:'Side'}, {key:'part', label:'Size chosen', fmt:v => fmtPct(v, 0)}, {key:'shares', label:'Shares'}, {key:'entry', label:'Opened at', fmt:v => '$' + v.toFixed(2)}, {key:'closed', label:'Closed'}, {key:'exit', label:'Closed at', fmt:v => v == null ? '–' : '$' + v.toFixed(2)},
      {key:'by', label:'Why it closed'}, {key:'res', label:'Result', fmt:signed1}],
      list.map(q => ({date:dates[q.i], from:q.from, side:side(q.side), part:q.part, shares:q.shares, entry:p.qqq[q.i], closed:q.end == null ? '–' : dates[q.end], exit:q.end == null ? null : p.qqq[q.end], by:q.by, res:q.result})));
  }
  function algoTable(){
    const host = $('#sgalgos'), money = v => (v < 0 ? '−' : '+') + fmtUSD(Math.abs(v)), learned = v => v == null ? '–' : (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(2); host.innerHTML = '';
    $('#sgalgonote').textContent = `${title(win)}. "Expected" is the average reward the agent expected from the algorithm's signals. 1 is about the size of an ordinary 5-day move. Profit is before costs.`;
    table(host, [{key:'algorithm', label:'Algorithm', html:q => `<b>${esc(q.algorithm)}</b><br><span class="note">${esc(D.drawdown.algorithms[q.algorithm])}</span>`}, {key:'buy days', label:'Buy days'}, {key:'short days', label:'Short days'}, {key:'expected buy reward', label:'Expected, buy', fmt:learned}, {key:'expected short reward', label:'Expected, short', fmt:learned},
      {key:'followed', label:'Positions opened'}, {key:'avg size', label:'Avg size chosen', fmt:v => v == null ? '–' : fmtPct(v, 0)}, {key:'win rate', label:'Made money', fmt:v => v == null ? '–' : fmtPct(v, 0)}, {key:'profit $', label:'Profit', fmt:(v, q) => q.followed ? money(v) : '–'}],
      D.drawdown.algo_table.filter(q => q.window === win).sort((a, b) => b.followed - a.followed));
    // the same expected reward, split by the situation of the day
    const PARTS = [['Price action', [['uptrend', 'Uptrend'], ['range', 'Range'], ['downtrend', 'Downtrend']]], ['Momentum', [['momentum up', 'Up'], ['momentum flat', 'Flat'], ['momentum down', 'Down']]], ['Memory model says', [['model up', 'Up'], ['model none', 'Nothing'], ['model down', 'Down']]]];
    const cell = v => v == null ? '<td>–</td>' : `<td style="background:color-mix(in srgb, ${v > 0 ? UP : DOWN} ${Math.round(Math.min(55, Math.abs(v) * 70))}%, transparent)">${learned(v)}</td>`;
    $('#sgsitnote').textContent = `${title(win)}. Average expected reward of each algorithm's buy signals. Stronger blue is better, orange is negative, – means it gave no buy signal in that situation.`;
    $('#sgsit').innerHTML = `<table><tr><th></th>${PARTS.map(([n]) => `<th colspan="3">${n}</th>`).join('')}</tr><tr><th>Algorithm</th>${PARTS.map(([, c]) => c.map(([, l]) => `<th>${l}</th>`).join('')).join('')}</tr>`
      + D.drawdown.algo_table.filter(q => q.window === win).map(q => `<tr><td>${esc(q.algorithm)}</td>${PARTS.map(([, c]) => c.map(([k]) => cell(q['buy, ' + k])).join('')).join('')}</tr>`).join('') + '</table>';
  }
  // Account value / drawdown of a few models, with buttons to hide a line
  function modelLines(sel, pick, off=[]){
    const st = {mode:'equity', hidden:new Set(off)}, ctl = document.createElement('div'), chips = document.createElement('div'), plot = document.createElement('div');
    ctl.className = 'ctl'; chips.className = 'chips'; $(sel).append(ctl, chips, plot);
    segmented(ctl, [['equity', 'Account value'], ['dd', 'Drawdown']], st.mode, v => { st.mode = v; draw(); });
    function draw(){
      const src = pick(W[win].equity), dd = st.mode === 'dd'; chips.innerHTML = '';
      Object.keys(src).forEach(nm => { const b = document.createElement('button'); b.innerHTML = swatch(nm) + esc(nm); if (st.hidden.has(nm)) b.className = 'off';
        b.onclick = () => { st.hidden.has(nm) ? st.hidden.delete(nm) : st.hidden.add(nm); draw(); }; chips.appendChild(b); });
      const series = Object.keys(src).map(nm => { let peak = -Infinity; return {name:nm, values: dd ? src[nm].map(v => { peak = Math.max(peak, v); return v / peak - 1; }) : src[nm]}; });
      lineChart(plot, {dates:W[win].dates, series, hidden:st.hidden, zero:dd, height:270, yFmt: dd ? v => fmtPct(v) : fmtUSD, yTick: dd ? v => fmtPct(v, 0) : fmtUSD});
    }
    return draw;
  }
  const algoLine = modelLines('#sgline', E => ({'algo signals + RL':E['algo signals + RL'], [FULL]:E['drawdown reward 1x'], 'always long, same sizing':W[win].pa.equity['always long, same sizing'], 'multi-position model':E['multi-position model'], 'buy and hold':E['buy and hold']}));
  const multiLine = modelLines('#mpline', E => ({'multi-position model':E['multi-position model'], 'original + price action':E['simple reward + price action'], [FULL]:E['drawdown reward 1x'], 'buy and hold':E['buy and hold']}));
  const origLine = modelLines('#origline', E => ({'original + PA + trend':E['simple reward + price action + trend'], 'original agent':E['simple reward'], 'original + price action':E['simple reward + price action'], 'original + PA, more shorts':E['simple reward + price action, more shorts, 5-day hold'], 'original + PA, flexible hold':E['simple reward + price action, more shorts'], [FULL]:E['drawdown reward 1x'], 'buy and hold':E['buy and hold']}), ['original agent', 'original + PA, more shorts', 'original + PA, flexible hold']);
  // The original agent's trades in five versions, on the same days as the full model's chart
  const ov = {who:'tf'}, VERSION = {tf:'with trend following', ms:'flexible hold', ms5:'more shorts, 5-day hold', opa:'with price action', orig:'original agent'}, MARKET = ['calm', 'normal', 'wild'], HOLDS = D.drawdown.hold.windows, market = days => MARKET[HOLDS.indexOf(days)], WINDOW = days => `color-mix(in srgb, var(--flex) ${[95, 55, 22][HOLDS.indexOf(days)]}%, var(--surface-2))`;
  function originalChart(from, end){
    const host = $('#origchart'), p = W[win].pa, dates = W[win].dates, who = ov.who, PA = who !== 'orig', TF = who === 'tf', FLEX = who === 'ms', MS = FLEX || who === 'ms5', inside = g => g.i >= from && g.i <= end, all = signals(win, who).filter(inside); host.innerHTML = '';
    const pos = p[who + '_pos'], size = p[who + '_held'], action = p[who + '_action'], than = FLEX ? 'ms5' : MS || TF ? 'opa' : 'orig', other = FLEX ? 'Held, 5-day hold' : TF ? 'Held without trend' : MS ? 'Held before' : 'Held without PA', because = g => TF ? (g.kind === 'exit' ? (p.tf_up[g.i-1] && !p.tf_up[g.i] ? 'trend ended' : 'agent') : p.tf_up[g.i] ? 'trend up' : 'agent') : g.kind === 'short' ? p.ms_entry[g.i] : '', longs = all.filter(g => g.kind === 'buy' && g.end != null), hold = i => p.ms_window[i];
    const count = (k, g=all) => g.filter(g => g.kind === k).length, done = all.filter(g => g.result != null), won = (d => `${d.filter(g => g.result > 0).length} of ${d.length}`);
    const text = (q, h) => side(q) + (q ? ` ${fmtNum(Math.abs(h))}x` : ''), shorts = done.filter(g => g.kind === 'short');
    $('#orignote').textContent = `Same days as the chart above. ${dayLabel(dates[from])} to ${dayLabel(dates[end])}, ${VERSION[who]}: ${all.length} signals (${count('buy')} buys, ${count('short')} shorts, ${count('exit')} exits to cash). `
      + Object.keys(VERSION).filter(k => k !== who).map(k => { const g = signals(win, k).filter(inside); return `${VERSION[k][0].toUpperCase() + VERSION[k].slice(1)}: ${g.length} signals, ${count('short', g)} of them shorts. `; }).join('')
      + (done.length ? `${won(done)} closed trades made money${shorts.length ? `, and ${won(shorts)} shorts` : ''} (price change only).` : '') + (longs.length ? ` The average long lasted ${Math.round(longs.reduce((a, g) => a + g.end - g.i, 0) / longs.length)} trading days.` : '');
    const bar = document.createElement('div'); bar.className = 'ctl'; host.appendChild(bar);
    segmented(bar, [['tf', 'With trend following'], ['ms', 'Flexible hold'], ['ms5', 'More shorts, 5-day hold'], ['opa', 'With price action'], ['orig', 'Original']], who, v => { ov.who = v; originalChart(from, end); });
    const chips = document.createElement('div'); chips.className = 'legend'; chips.style.margin = '0 0 4px'; chips.innerHTML = ['buy', 'short', 'exit'].map(k => `<span>${icon(k)}${NAME[k]}</span>`).join(''); host.appendChild(chips);
    priceStrips(host, {from, end, marks:all, aria:`QQQ closing price with the buy, short and exit signals of the original agent ${VERSION[who]}, and strips with its daily decision and position`,
      strips: [['Decision', i => sideColor[action[i]]], ['Held', i => sideColor[side(pos[i])]], ...(FLEX ? [['Window for longs', i => WINDOW(hold(i))]] : []), ...(TF ? [['200-day trend', i => p.tf_up[i] ? UP : DOWN]] : []), ...(PA ? [['Price action', i => READ[p.reading[i]]], [other, i => sideColor[side(p[than + '_pos'][i])]]] : []), ['Full model held', i => sideColor[side(p.pos[i])]]],
      rows: i => { const g = all.find(g => g.i === i); return [['Decision', action[i]], ...(MS && p.ms_entry[i] ? [['Short because', p.ms_entry[i]]] : []), ...(FLEX ? [['Window for longs', `${hold(i)} days, ${market(hold(i))} market`]] : []), ...(g ? [['Trade', signalText(g)]] : []), ...(TF ? [['200-day trend', `${p.tf_up[i] ? 'up' : 'down'}, price ${signed1(p.tf_gap[i])} from the average`]] : []), ['Held', text(pos[i], size[i])], ...(PA ? [['Price action', p.reading[i] + (p.buy[i] ? ', buy signal' : '')], [other, text(p[than + '_pos'][i], p[than + '_held'][i])]] : []), ['Full model held', text(p.pos[i], p.held[i])]]; }});
    const lg = document.createElement('div'); lg.className = 'legend'; host.appendChild(lg);
    lg.innerHTML = `<span><i style="background:${UP}"></i>Long${PA ? ' · uptrend' : ''}</span><span><i style="background:${DOWN}"></i>Short${PA ? ' · downtrend' : ''}</span><span><i style="background:${FLAT}"></i>Cash${PA ? ' · range' : ''}</span>` + (FLEX ? HOLDS.map((d, k) => `<span><i style="background:${WINDOW(d)}"></i>${d}-day window, ${MARKET[k]} market</span>`).join('') : '');
    const t = $('#origtable'); t.innerHTML = '';
    table(t, [{key:'date', label:'Date'}, {key:'signal', label:'Signal'}, ...(MS || TF ? [{key:'why', label:TF ? 'Because' : 'Short because', fmt:v => v || '–'}] : []), ...(FLEX ? [{key:'win', label:'Window', fmt:v => v ? `${v} day${v === 1 ? '' : 's'}` : '–'}] : []), {key:'price', label:'QQQ price', fmt:v => '$' + v.toFixed(2)}, {key:'pa', label:'Price action'}, {key:'size', label:'Size', fmt:v => v ? fmtNum(v) + 'x' : '–'}, {key:'days', label:'Days held', fmt:v => v ?? '–'},
      {key:'res', label:'Trade result', fmt:(v, r) => r.kind === 'exit' ? '–' : v == null ? 'still open' : signed1(v)}],
      all.map(g => ({kind:g.kind, date:dates[g.i], signal:NAME[g.kind], why:because(g), win:g.kind === 'exit' ? null : p.ms_hold[g.i], price:p.qqq[g.i], pa:p.reading[g.i], size:Math.abs(size[g.i]), days:g.end != null ? g.end - g.i : null, res:g.result ?? null})));
  }
  // The fast model: hourly prices with the normal range, its day trades and what it holds. It has its own dates.
  const F = D.drawdown.fast, fv = {days:21, end:null, mode:'equity', hidden:new Set(['full model'])}, ZONE = {overnight:'overnight', above:'above the normal range', below:'below the normal range', inside:'inside the normal range', 'first hour':'first hour, waits', 'not ready':'overnight position'};
  function fastChart(){
    const host = $('#fastchart'), q = F.periods, days = [...new Set(q.day)]; host.innerHTML = ''; if (fv.end == null) fv.end = days.length - 1;
    const n = Math.min(fv.days, days.length); fv.end = Math.max(n - 1, Math.min(days.length - 1, fv.end));
    const from = q.day.indexOf(days[fv.end - n + 1]), end = q.day.lastIndexOf(days[fv.end]), N = end - from + 1, at = (i, f=v => v) => i >= q.day.length ? `${f(q.day[i-1])}, close` : q.time[i] !== 'close' ? `${f(q.day[i])}, ${q.time[i]}` : i ? `${f(q.day[i-1])}, close` : `${f(q.day[i])}, close before`;
    const trades = F.trades.filter(t => t.first >= from && t.first <= end), day = trades.filter(t => t.zone !== 'overnight'), won = g => `${g.filter(t => t.result > 0).length} of ${g.length}`;
    $('#fastnote').textContent = `${dayLabel(days[fv.end - n + 1])} to ${dayLabel(days[fv.end])}: ${trades.length} trades, ${trades.length - day.length} opened at the close and ${day.length} opened during the day (${day.filter(t => t.side > 0).length} long, ${day.filter(t => t.side < 0).length} short). ${won(trades)} made money, and ${won(day)} of the day trades (price change only).`;
    const bar = document.createElement('div'); bar.className = 'ctl'; host.appendChild(bar);
    segmented(bar, [[5, '1 week'], [21, '1 month'], [63, '3 months'], [251, '1 year']], fv.days, v => { fv.days = v; fastChart(); });
    [['← Earlier', -1, fv.end - n + 1 <= 0], ['Later →', 1, fv.end === days.length - 1]].forEach(([text, by, off]) => { const g = document.createElement('div'); g.className = 'nav'; g.style.cssText = 'flex:none;min-width:0';
      const b = document.createElement('button'); b.textContent = text; b.disabled = off; b.onclick = () => { fv.end += by * Math.max(1, Math.round(fv.days / 2)); fastChart(); }; g.appendChild(b); bar.appendChild(g); });
    segmented(bar, [...new Set(days.map(d => d.slice(0, 4)))].map(y => [y, y]), days[fv.end].slice(0, 4), y => { fv.end = days.findLastIndex(d => d.startsWith(y)); fastChart(); });
    const chips = document.createElement('div'); chips.className = 'legend'; chips.style.margin = '0 0 4px'; host.appendChild(chips);
    chips.innerHTML = `<span>${icon('buy')}Day trade, long</span><span>${icon('short')}Day trade, short</span><span>${icon('exit')}End of a day trade</span><span><i style="background:color-mix(in srgb, var(--neutral) 26%, var(--surface-2))"></i>Normal range for the hour</span>`;
    const wrap = document.createElement('div'); wrap.className = 'wrap'; host.appendChild(wrap);
    const VW = 1000, PH = 290, H = PH + 88, m = {l:110, r:16, t:14}, svg = el('svg', {viewBox:`0 0 ${VW} ${H}`, role:'img', 'aria-label':'Hourly QQQ price with the normal range for each hour, the day trades of the fast model, and strips with what it holds'}, wrap), tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
    const seen = []; for (let i = from; i <= end; i++) seen.push(q.price[i], ...(q.top[i] != null && q.zone[i] !== 'first hour' ? [q.top[i], q.bottom[i]] : []));
    const ticks = niceTicks(Math.min(...seen), Math.max(...seen)), lo = ticks[0], hi = ticks[ticks.length-1], step = (VW - m.l - m.r) / N, x = i => m.l + step * (i - from), y = v => m.t + (PH - m.t) * (hi - v) / (hi - lo);
    ticks.forEach(t => { el('line', {class:'gl', x1:m.l, x2:VW-m.r, y1:y(t), y2:y(t)}, svg); el('text', {x:m.l-8, y:y(t)+4, 'text-anchor':'end'}, svg).textContent = '$' + t.toLocaleString('en-US'); });
    for (let i = from; i <= end; i++) if (q.top[i] != null) el('rect', {x:x(i), y:y(q.top[i]), width:step + .3, height:Math.max(0, y(q.bottom[i]) - y(q.top[i])), fill:'color-mix(in srgb, var(--neutral) 26%, var(--surface-2))'}, svg);
    let path = ''; for (let i = from; i <= end; i++) path += (path ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(q.price[i]).toFixed(1); path += 'L' + x(end + 1).toFixed(1) + ' ' + y(q.end[end]).toFixed(1);
    el('path', {d:path, fill:'none', stroke:'var(--text-secondary)', 'stroke-width':1.5, 'stroke-linejoin':'round'}, svg);
    [['Held', i => sideColor[side(q.pos[i])]], ['Day or night', i => q.zone[i] === 'overnight' ? 'var(--text-secondary)' : 'color-mix(in srgb, var(--text-secondary) 18%, var(--surface-2))']].forEach(([name, color], row) => { const top = PH + 14 + 20 * row;
      el('text', {x:m.l-8, y:top+11, 'text-anchor':'end', style: row ? '' : 'font-weight:600;fill:var(--text-primary)'}, svg).textContent = name;
      for (let i = from, s0 = from; i <= end + 1; i++) if (i > end || color(i) !== color(s0)){ const w = x(i) - x(s0); el('rect', {x:x(s0), y:top, width:Math.max(.8, w - (w > 3 ? 1 : 0)), height:14, rx:w > 6 ? 2 : 0, fill:color(s0)}, svg); s0 = i; } });
    const every = n > 100 ? 42 : n > 40 ? 10 : n > 10 ? 4 : 1; days.slice(fv.end - n + 1, fv.end + 1).forEach((d, k) => { if (k % every) return; const i = q.day.indexOf(d); if (x(i) > VW - m.r - 24) return;
      el('line', {class:'ax', x1:x(i), x2:x(i), y1:H-32, y2:H-28}, svg); el('text', {x:x(i), y:H-14, 'text-anchor': k ? 'middle' : 'start'}, svg).textContent = dayLabel(d).replace(/ \d{4}$/, ''); });
    const cross = el('line', {class:'ax', y1:m.t, y2:H-34, visibility:'hidden'}, svg), size = day.length > 90 ? 3.2 : day.length > 60 ? 4 : 5.5;
    day.forEach(t => { if (t.last <= end) marker(svg, 'exit', x(t.last), y(t.exit) + (t.side > 0 ? -10 : 10), size); marker(svg, t.side > 0 ? 'buy' : 'short', x(t.first), y(t.entry) + (t.side > 0 ? 10 : -10), size); });
    const hit = el('rect', {x:m.l, y:m.t, width:VW-m.l-m.r, height:H-34-m.t, fill:'transparent'}, svg);
    hit.addEventListener('pointermove', ev => { const b = svg.getBoundingClientRect(), i = from + Math.max(0, Math.min(N - 1, Math.floor(((ev.clientX - b.left) * VW / b.width - m.l) / step))), t = F.trades.find(t => i >= t.first && i < t.last);
      cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
      const rows = [['QQQ', '$' + q.price[i].toFixed(2)], ...(q.top[i] != null && q.zone[i] !== 'first hour' ? [['Normal range', `$${q.bottom[i].toFixed(2)} to $${q.top[i].toFixed(2)}`]] : []), ['Reading', ZONE[q.zone[i]]], [q.time[i] === 'close' ? 'Holds until the open' : 'Holds for this hour', side(q.pos[i])], ...(t ? [['Trade result', signed1(t.result)]] : []), ['Account', fmtUSD(q.value[i])]];
      tip.innerHTML = `<b>${at(i, dayLabel)}</b>` + rows.map(([l, v]) => `<div><span>${l}</span><span>${esc(v)}</span></div>`).join('');
      tip.style.display = 'block'; const tx = x(i) / VW * b.width, tw = tip.offsetWidth; tip.style.left = (tx + 14 + tw > b.width ? tx - tw - 14 : tx + 14) + 'px'; tip.style.top = '8px'; });
    hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden'); });
    const lg = document.createElement('div'); lg.className = 'legend'; host.appendChild(lg);
    lg.innerHTML = `<span><i style="background:${UP}"></i>Long</span><span><i style="background:${DOWN}"></i>Short</span><span><i style="background:${FLAT}"></i>Cash</span><span><i style="background:var(--text-secondary)"></i>Overnight</span>`;
    const t = $('#fasttable'); t.innerHTML = '';
    table(t, [{key:'when', label:'Opened'}, {key:'kind', label:'Kind'}, {key:'side', label:'Side'}, {key:'shares', label:'Shares'}, {key:'entry', label:'Price', fmt:v => '$' + v.toFixed(2)}, {key:'till', label:'Closed'}, {key:'exit', label:'Price', fmt:v => '$' + v.toFixed(2)}, {key:'res', label:'Result', fmt:signed1}],
      trades.map(t => ({when:at(t.first), kind:t.zone === 'overnight' ? 'overnight' : 'breakout', side:side(t.side), shares:t.shares, entry:t.entry, till:at(t.last), exit:t.exit, res:t.result})));
  }
  function fastLine(){
    const host = $('#fastline'); host.innerHTML = ''; const bar = document.createElement('div'), chips = document.createElement('div'), plot = document.createElement('div'), dd = fv.mode === 'dd'; bar.className = 'ctl'; chips.className = 'chips'; host.append(bar, chips, plot);
    segmented(bar, [['equity', 'Account value'], ['dd', 'Drawdown']], fv.mode, v => { fv.mode = v; fastLine(); });
    Object.keys(F.equity).forEach(nm => { const b = document.createElement('button'); b.innerHTML = swatch(nm) + esc(nm); if (fv.hidden.has(nm)) b.className = 'off'; b.onclick = () => { fv.hidden.has(nm) ? fv.hidden.delete(nm) : fv.hidden.add(nm); fastLine(); }; chips.appendChild(b); });
    lineChart(plot, {dates:F.dates, series:Object.entries(F.equity).map(([name, v]) => { let peak = -Infinity; return {name, values: dd ? v.map(z => { peak = Math.max(peak, z); return z / peak - 1; }) : v}; }), hidden:fv.hidden, zero:dd, height:270, yFmt: dd ? v => fmtPct(v) : fmtUSD, yTick: dd ? v => fmtPct(v, 0) : fmtUSD});
  }
  if (F){
    fastChart(); fastLine();
    const spans = [['2014-2021', '2014–2021'], ['2022', '2022'], ['2023', '2023'], ['2024', '2024'], ['2022-2024', '<b>2022–2024</b>'], ['2025', '2025'], ['2026', '2026'], ['2025-2026', '<b>2025–2026</b>']], who = ['fast model', 'original + PA + trend', 'original + price action', 'full model', 'buy and hold'], get = (sp, k) => who.map(a => F.rows.find(q => String(q.span) === sp && q.agent === a)[k]);
    const cells = v => v.map(z => { const s = fmtPct(z); return `<td>${v.filter(o => o >= z).length === 1 ? `<b>${s}</b>` : s}</td>`; }).join('');
    $('#fastcmp').innerHTML = '<table><tr><th></th><th colspan="5">Return</th><th colspan="5">Max drawdown</th></tr><tr><th>Period</th>' + '<th>Fast</th><th>Trend</th><th>With PA</th><th>Full model</th><th>Buy and hold</th>'.repeat(2) + '</tr>' + spans.map(([sp, l]) => `<tr><td style="white-space:nowrap">${l}</td>${cells(get(sp, 'return'))}${cells(get(sp, 'max drawdown'))}</tr>`).join('') + '</table>';
    const usd = v => (v < 0 ? '−' : '+') + fmtUSD(Math.abs(v));
    table($('#fastparts'), [{key:'part', label:'Held'}, {key:'times', label:'Times'}, {key:'wins', label:'Made money', fmt:v => fmtPct(v, 0)}, ...['2022', '2023', '2024', '2025', '2026'].map(y => ({key:y, label:y, fmt:usd})), {key:'profit', label:'All', fmt:usd}], F.parts, {sortable:false});
  } else ['#fast', '#fastnote', '#fastchart', '#fastline', '#fastcmp', '#fastparts'].forEach(k => { $(k).hidden = true; });
  const sigOff = new Set(), sv = {span:252, end:0, win:null};
  function signalChart(){                                        // also redraws the other models on the same days
    const host = $('#sigchart'), p = W[win].pa, dates = W[win].dates, N = dates.length; host.innerHTML = '';
    if (sv.win !== win){ sv.win = win; sv.end = N - 1; }
    const n = Math.min(sv.span, N); sv.end = Math.max(n - 1, Math.min(N - 1, sv.end));
    const from = sv.end - n + 1, all = signals(win).filter(g => g.i >= from && g.i <= sv.end), days = p.qqq.slice(from, sv.end + 1);
    const trades = all.filter(g => g.result != null), wins = trades.filter(g => g.result > 0).length, count = k => all.filter(g => g.kind === k).length;
    $('#signote').textContent = `QQQ's real closing price with every trade of the full model at 1x. ${dayLabel(dates[from])} to ${dayLabel(dates[sv.end])}: ${all.length} signals (${count('buy')} buys, ${LAYERS ? `${count('add')} adds, ${count('trim')} trims, ` : ''}${count('short')} shorts, ${count('exit')} exits to cash). `
      + (trades.length ? `${wins} of ${trades.length} closed trades made money (price change only, before dividends and costs). ` : '') + 'Click a day to open its candles below.';
    const bar = document.createElement('div'); bar.className = 'ctl'; host.appendChild(bar);
    segmented(bar, [[252, '1 year'], [1e6, 'Whole period']], sv.span, v => { sv.span = v; signalChart(); });
    if (n < N) [['← Earlier', -126, from === 0], ['Later →', 126, sv.end === N - 1]].forEach(([text, by, off]) => { const g = document.createElement('div'); g.className = 'nav'; g.style.cssText = 'flex:none;min-width:0';
      const b = document.createElement('button'); b.textContent = text; b.disabled = off; b.onclick = () => { sv.end += by; signalChart(); }; g.appendChild(b); bar.appendChild(g); });
    const chips = document.createElement('div'); chips.className = 'chips'; host.appendChild(chips);
    KINDS.forEach(k => { const b = document.createElement('button'); b.innerHTML = icon(k) + NAME[k]; if (sigOff.has(k)) b.className = 'off';
      b.onclick = () => { sigOff.has(k) ? sigOff.delete(k) : sigOff.add(k); signalChart(); }; chips.appendChild(b); });
    const LOTS = D.drawdown.max_lots, VW = 1000, PH = 326, LH = LOTS ? 56 : 0, H = PH + 128 + LH, m = {l:110, r:16, t:14, b:H - PH}, wrap = document.createElement('div'); wrap.className = 'wrap'; host.appendChild(wrap);
    const svg = el('svg', {viewBox:`0 0 ${VW} ${H}`, role:'img', 'aria-label':'QQQ closing price with the buy, short and exit signals of the full model, and strips with its daily decision'}, wrap);
    const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
    const ticks = niceTicks(Math.min(...days) * .97, Math.max(...days) * 1.03), lo = ticks[0], hi = ticks[ticks.length-1];
    const step = (VW - m.l - m.r) / Math.max(n - 1, 1), x = i => m.l + step * (i - from), y = v => m.t + (H - m.t - m.b) * (hi - v) / (hi - lo);
    const edge = i => Math.max(m.l, Math.min(VW - m.r, x(i) - step/2));
    [['Learned signal', i => p.learned[i] ? (p.sure[i] || !LAYERS ? UP : HALF) : FLAT], [TREND ? 'Big trend' : 'Big downtrend', i => [DOWN, FLAT, UP][p.big[i] + 1]], ['Model decision', i => sideColor[p.action[i]]], ['Position held', i => p.pos[i] > 0 && p.share[i] < 1 ? HALF : sideColor[side(p.pos[i])]]].forEach(([name, color], row) => {
      const top = PH + 14 + 20 * row; el('text', {x:m.l-8, y:top+11, 'text-anchor':'end', style: name === 'Model decision' ? 'font-weight:600;fill:var(--text-primary)' : ''}, svg).textContent = name;
      for (let i = from, s = from; i <= sv.end + 1; i++) if (i > sv.end || color(i) !== color(s)){
        const w = edge(i) - edge(s); el('rect', {x:edge(s), y:top, width:Math.max(.8, w - (w > 3 && i <= sv.end ? 1 : 0)), height:14, rx:w > 6 ? 2 : 0, fill:color(s)}, svg); s = i; } });
    ticks.forEach(t => { el('line', {class:'gl', x1:m.l, x2:VW-m.r, y1:y(t), y2:y(t)}, svg); el('text', {x:m.l-8, y:y(t)+4, 'text-anchor':'end'}, svg).textContent = '$' + t.toLocaleString('en-US'); });
    if (LOTS){ const base = PH + 144, bh = 44; el('text', {x:m.l-8, y:base-bh/2+4, 'text-anchor':'end'}, svg).textContent = 'Lots held';
      [[base - bh, LOTS], [base, 0]].forEach(([yy, v]) => { el('line', {class:'gl', x1:m.l, x2:VW-m.r, y1:yy, y2:yy}, svg); el('text', {x:VW-m.r+3, y:yy+4, style:'font-size:10px'}, svg).textContent = v; });
      for (let i = from, s = from; i <= sv.end + 1; i++) if (i > sv.end || p.lots[i] !== p.lots[s]){ const v = p.lots[s], h = bh * Math.abs(v) / LOTS;
        if (v) el('rect', {x:edge(s), y:base - h, width:Math.max(.8, edge(i) - edge(s)), height:h, fill: v > 0 ? UP : DOWN}, svg); s = i; } }
    let lastX = -99;
    monthTicks(dates.slice(from, sv.end + 1), n > 1500 ? 12 : n > 700 ? 6 : n > 300 ? 3 : 1).forEach(k => { const i = from + k; if (x(i) - lastX < 60 || x(i) > VW - m.r - 26) return; lastX = x(i);
      el('line', {class:'ax', x1:x(i), x2:x(i), y1:H-32, y2:H-28}, svg);
      el('text', {x:x(i), y:H-14, 'text-anchor':'middle'}, svg).textContent = monLabel(dates[i]); });
    el('line', {class:'ax', x1:m.l, x2:VW-m.r, y1:H-m.b, y2:H-m.b}, svg);
    el('path', {d:days.map((v, k) => (k ? 'L' : 'M') + x(from + k).toFixed(1) + ' ' + y(v).toFixed(1)).join(''), fill:'none', stroke:'var(--neutral)', 'stroke-width':1.6, 'stroke-linejoin':'round'}, svg);
    const cross = el('line', {class:'ax', y1:m.t, y2:H-34, visibility:'hidden'}, svg), size = all.length > 200 ? 3.8 : all.length > 90 ? 4.6 : 6;
    all.filter(g => !sigOff.has(g.kind)).forEach(g => marker(svg, g.kind, x(g.i), y(p.qqq[g.i]) + (g.kind === 'buy' || g.kind === 'add' ? 11 : -11), size));
    const hit = el('rect', {x:m.l, y:m.t, width:VW-m.l-m.r, height:H-34-m.t, fill:'transparent', style:'cursor:pointer'}, svg);
    const near = ev => { const r = svg.getBoundingClientRect(), i = from + Math.max(0, Math.min(n - 1, Math.round(((ev.clientX - r.left) * VW / r.width - m.l) / step)));
      const g = all.filter(g => !sigOff.has(g.kind) && Math.abs(x(g.i) - x(i)) <= 5).sort((a, b) => Math.abs(a.i - i) - Math.abs(b.i - i))[0]; return g ? g.i : i; };
    hit.addEventListener('pointermove', ev => { const i = near(ev), g = all.find(g => g.i === i), r = svg.getBoundingClientRect(), h = p.held[i], s = p.pos[i];
      cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
      tip.innerHTML = `<b>${dayLabel(dates[i])}</b>` + [['QQQ close', '$' + p.qqq[i].toFixed(2)], ['Model decision', p.action[i]], ...(p.why[i] ? [['Decided by', p.why[i]]] : []), ...(p.conf[i] != null ? [['Confidence', `${p.sure[i] ? 'high' : 'normal'} (${p.conf[i].toFixed(1)})`]] : []), ...(g ? [['Trade', signalText(g)]] : []), ['Held', side(s) + (s ? (LOTS ? ` ${Math.abs(p.lots[i])} lots` : '') + ` ${fmtNum(Math.abs(h))}x` : '') + (s > 0 && (p.small[i] || p.share[i] < 1) ? ' (half size)' : '')],
        ['Price action', p.reading[i]], ['Momentum', p.momentum[i]], ['Volatility', p.vol[i] > .5 ? 'high' : 'low'], TREND ? ['Big trend', ['down', 'none', 'up'][p.big[i] + 1]] : ['Big downtrend', p.big[i] < 0 ? 'yes' : 'no']].map(([l, v]) => `<div><span>${l}</span><span>${esc(v)}</span></div>`).join('');
      tip.style.display = 'block'; const tx = x(i) / VW * r.width, tw = tip.offsetWidth; tip.style.left = (tx + 14 + tw > r.width ? tx - tw - 14 : tx + 14) + 'px'; tip.style.top = '8px'; });
    hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden'); });
    const lg = document.createElement('div'); lg.className = 'legend'; host.appendChild(lg);
    lg.innerHTML = `<span><i style="background:${UP}"></i>Long${TREND ? ' · big uptrend' : ''}</span>${LAYERS ? `<span><i style="background:${HALF}"></i>Normal confidence · half size</span>` : ''}<span><i style="background:${DOWN}"></i>Short · big downtrend</span><span><i style="background:${FLAT}"></i>Cash · no big ${TREND ? 'trend' : 'downtrend'}</span>`;
    const dn = document.createElement('p'), by = k => { let c = 0; for (let i = from; i <= sv.end; i++) c += p.why[i] === k; return c; }; dn.className = 'note'; dn.style.margin = '6px 0 0'; host.appendChild(dn);
    dn.textContent = `Model decision on these ${n.toLocaleString('en-US')} days: long ${by('learned signal') + by('big uptrend')}${TREND || LAYERS ? ` (${by('learned signal')} from the learned signal${LAYERS ? `, ${p.sure.slice(from, sv.end + 1).reduce((a, b) => a + b, 0)} of them with high confidence` : ''}${TREND ? `, and ${by('big uptrend')} from the big uptrend only` : ''})` : ''}, short ${by('short rule')}, cash ${by('')}. The learned signal combines memory, momentum and price action.`;
    hit.addEventListener('click', ev => { pv.end = near(ev) + Math.round(pv.span / 2); candles(); paHost.scrollIntoView({behavior:'smooth', block:'center'}); });
    const t = $('#sigtable'); t.innerHTML = '';
    table(t, [{key:'date', label:'Date'}, {key:'signal', label:'Signal'}, {key:'why', label:'Decided by', fmt:v => v || '–'}, {key:'conf', label:'Confidence', fmt:v => v == null ? '–' : v.toFixed(1)}, {key:'price', label:'QQQ price', fmt:v => '$' + v.toFixed(2)}, {key:'pa', label:'Price action'}, {key:'mom', label:'Momentum'}, {key:'vol', label:'Volatility'},
      ...(LOTS ? [{key:'lots', label:'Lots', fmt:v => v || '–'}] : []), {key:'size', label:'Size', fmt:v => v ? fmtNum(v) + 'x' : '–'}, {key:'days', label:'Days held', fmt:v => v ?? '–'}, {key:'res', label:'Trade result', fmt:(v, r) => !['buy', 'short'].includes(r.kind) ? '–' : v == null ? 'still open' : signed1(v)}],
      all.map(g => ({kind:g.kind, date:dates[g.i], signal:NAME[g.kind], why:g.kind === 'exit' || g.kind === 'trim' ? '' : p.why[g.i], conf:g.kind === 'buy' || g.kind === 'add' ? p.conf[g.i] : null, price:p.qqq[g.i], pa:p.reading[g.i], mom:p.momentum[g.i], vol:p.vol[g.i] > .5 ? 'high' : 'low', lots:Math.abs(p.lots[g.i]), size:Math.abs(p.held[g.i]), days:g.end != null ? g.end - g.i : null, res:g.result ?? null})));
    algoChart(from, sv.end); multiChart(from, sv.end); originalChart(from, sv.end);
  }

  const pv = {span:126, end:0, win:null, mode:'equity', hidden:new Set()};
  const paHost = $('#pachart'), paTop = document.createElement('p'), paCtl = document.createElement('div'), paPlot = document.createElement('div');
  paTop.className = 'note'; paTop.style.marginTop = '0'; paCtl.className = 'ctl';
  paHost.append(paTop, paCtl, paPlot);
  segmented(paCtl, [[63, '3 months'], [126, '6 months'], [252, '1 year']], pv.span, v => { pv.span = v; candles(); });
  const nav = document.createElement('div'); nav.className = 'nav';
  nav.innerHTML = '<button type="button">← Earlier</button><input type="range" min="0" step="1" aria-label="Last day shown"><button type="button">Later →</button>';
  const [back, slider, fwd] = nav.children; paCtl.appendChild(nav);
  const go = i => { pv.end = i; candles(); };
  back.onclick = () => go(pv.end - Math.round(pv.span / 2)); fwd.onclick = () => go(pv.end + Math.round(pv.span / 2));
  slider.oninput = () => go(+slider.value);
  const paLegend = document.createElement('div'); paLegend.className = 'legend';
  paLegend.innerHTML = `<span><i style="background:${UP}"></i>Up day · uptrend · long</span><span><i style="background:${DOWN}"></i>Down day · downtrend · short</span>`
    + `<span><i style="background:${FLAT}"></i>Range · cash</span><span>HH higher high · LH lower high · HL higher low · LL lower low</span>` + MARKS;
  const paNote = document.createElement('p'); paNote.className = 'note'; paNote.style.margin = '6px 0 0';
  paNote.textContent = `A swing is marked on its own day, but the agent only learns of it ${D.drawdown.swing_days} trading days later, so the trend strip changes after the swing. The short rule strip is orange when downtrend, falling momentum and high volatility all agree and there is no buy signal. The agent then shorts, unless it sees a good long. In a big downtrend it shorts anyway. Daily signal is what the model says that day, including the big-trend policy. A long is then held for up to 3 days and a short for up to 2.`;
  paHost.append(paLegend, paNote);

  function candles(){
    const p = W[win].pa, dates = W[win].dates, N = dates.length, n = Math.min(pv.span, N);
    pv.end = Math.max(n - 1, Math.min(N - 1, pv.end));
    const a = pv.end - n + 1, at = k => a + k;
    slider.min = n - 1; slider.max = N - 1; slider.value = pv.end; back.disabled = a === 0; fwd.disabled = pv.end === N - 1;
    paPlot.innerHTML = '';
    const VW = 1000, m = {l:92, r:14, t:10}, PH = 330, S1 = PH + 16, S2 = S1 + 20, S3 = S2 + 20, S4 = S3 + 20, H = S4 + 44;
    const wrap = document.createElement('div'); wrap.className = 'wrap'; paPlot.appendChild(wrap);
    const svg = el('svg', {viewBox:`0 0 ${VW} ${H}`, role:'img', 'aria-label':'Nasdaq-100 daily candles with swing highs and lows, price-action trend and position held'}, wrap);
    const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
    let lo = Math.min(...p.low.slice(a, pv.end + 1)), hi = Math.max(...p.high.slice(a, pv.end + 1)); const pad = (hi - lo) * .1; lo -= pad; hi += pad;
    const step = (VW - m.l - m.r) / n, x = k => m.l + step * (k + .5), y = v => m.t + (PH - m.t) * (hi - v) / (hi - lo);
    niceTicks(lo, hi).filter(t => t >= lo && t <= hi).forEach(t => { el('line', {class:'gl', x1:m.l, x2:VW-m.r, y1:y(t), y2:y(t)}, svg);
      el('text', {x:m.l-8, y:y(t)+4, 'text-anchor':'end'}, svg).textContent = Math.round(t).toLocaleString('en-US'); });
    const shade = el('rect', {y:m.t, width:step, height:S4 + 14 - m.t, fill:'var(--grid)', visibility:'hidden'}, svg);
    const cw = Math.max(1.6, Math.min(9, step * .7));
    const swing = (k, text, v, dir) => { if (!text) return;            // a label too close to the last one moves out a row
      const near = x(k) - swing[dir].x < 17 && !swing[dir].moved; swing[dir] = {x:x(k), moved:near};
      el('text', {x:x(k), y:y(v) + (dir === 'up' ? -6 - 11*near : 14 + 11*near), 'text-anchor':'middle', style:'fill:var(--text-primary);font-size:10.5px'}, svg).textContent = text; };
    swing.up = swing.down = {x:-99, moved:false};
    for (let k = 0; k < n; k++){ const i = at(k), o = p.open[i], c = p.close[i], col = c >= o ? UP : DOWN;
      el('line', {x1:x(k), x2:x(k), y1:y(p.high[i]), y2:y(p.low[i]), stroke:col, 'stroke-width':1}, svg);
      el('rect', {x:x(k)-cw/2, y:y(Math.max(o, c)), width:cw, height:Math.max(1, Math.abs(y(o) - y(c))), fill:col}, svg);
      swing(k, p.swing_high[i], p.high[i], 'up'); swing(k, p.swing_low[i], p.low[i], 'down'); }
    signals(win).forEach(g => { const k = g.i - a; if (k < 0 || k >= n) return;
      marker(svg, g.kind, x(k), g.kind === 'buy' || g.kind === 'add' ? y(p.low[g.i]) + (p.swing_low[g.i] ? 25 : 12) : y(p.high[g.i]) - (p.swing_high[g.i] ? 23 : 12)); });
    [[S1, 'Price action', i => READ[p.reading[i]]], [S2, 'Short rule', i => p.rule[i] ? DOWN : FLAT], [S3, 'Daily signal', i => sideColor[p.action[i]]], [S4, 'Agent held', i => sideColor[side(p.held[i])]]].forEach(([top, name, color]) => {
      el('text', {x:m.l-8, y:top+11, 'text-anchor':'end'}, svg).textContent = name;
      for (let k = 0, s = 0; k <= n; k++) if (k === n || color(at(k)) !== color(at(s))){
        el('rect', {x:m.l + step*s, y:top, width:Math.max(1, step*(k-s) - (k < n ? 1 : 0)), height:14, rx:2, fill:color(at(s))}, svg); s = k; } });
    let lastX = -99;
    monthTicks(dates.slice(a, pv.end + 1), pv.span > 126 ? 2 : 1).filter(k => k > 0 || n < 25).forEach(k => { if (x(k) - lastX < 60 || x(k) > VW - m.r - 26) return; lastX = x(k);
      el('line', {class:'ax', x1:x(k), x2:x(k), y1:S4+18, y2:S4+22}, svg); el('text', {x:x(k), y:S4+36, 'text-anchor':'middle'}, svg).textContent = monLabel(dates[at(k)]); });
    const hit = el('rect', {x:m.l, y:m.t, width:VW-m.l-m.r, height:S4 + 14 - m.t, fill:'transparent'}, svg);
    const num = v => v.toLocaleString('en-US', {minimumFractionDigits:1, maximumFractionDigits:1});
    hit.addEventListener('pointermove', ev => {
      const r = svg.getBoundingClientRect(), k = Math.max(0, Math.min(n - 1, Math.floor(((ev.clientX - r.left) * VW / r.width - m.l) / step))), i = at(k);
      shade.setAttribute('x', m.l + step*k); shade.setAttribute('visibility', 'visible');
      const g = signals(win).find(g => g.i === i), sw = [p.swing_high[i], p.swing_low[i]].filter(Boolean).map(s => SWING[s]).join(', '), h = p.held[i];
      tip.innerHTML = `<b>${dayLabel(dates[i])}</b>` + [['Open', num(p.open[i])], ['High', num(p.high[i])], ['Low', num(p.low[i])], ['Close', num(p.close[i])],
        ...(g ? [['Signal', signalText(g)]] : []), ...(sw ? [['Swing', sw]] : []), ['Price action', p.reading[i]], ['Momentum', p.momentum[i]], ['Volatility', `${p.vol[i] > .5 ? 'high' : 'low'} (above ${fmtPct(p.vol[i], 0)} of 3 years)`],
        ['Short rule', p.rule[i] ? 'yes' : 'no'], ['Buy signal', p.buy[i] ? 'yes, no shorts' : 'no'], ['Big downtrend', p.bear[i] ? 'yes, shorts first' : 'no'], ['Decision', p.action[i] + (p.why[i] ? `, ${p.why[i]}` : '')], ['Held', side(h) + (h ? ` ${fmtNum(Math.abs(h))}x` : '')]]
        .map(([l, v]) => `<div><span>${l}</span><span>${esc(v)}</span></div>`).join('');
      tip.style.display = 'block';
      const tx = x(k) / VW * r.width, tw = tip.offsetWidth; tip.style.left = (tx + 14 + tw > r.width ? tx - tw - 14 : tx + 14) + 'px'; tip.style.top = '8px'; });
    hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; shade.setAttribute('visibility', 'hidden'); });
    const e = pv.end, held = p.held[e];
    paTop.innerHTML = `<b style="color:var(--text-primary)">${dayLabel(dates[a])} to ${dayLabel(dates[e])}.</b> On the last day shown: price action <b>${p.reading[e]}</b>, `
      + `decision <b>${p.action[e]}</b>, holding <b>${side(held)}${held ? ' ' + fmtNum(Math.abs(held)) + 'x' : ''}</b>.`;
  }

  const lineHost = $('#paline'), lineCtl = document.createElement('div'), lineChips = document.createElement('div'), linePlot = document.createElement('div');
  lineCtl.className = 'ctl'; lineChips.className = 'chips'; lineHost.append(lineCtl, lineChips, linePlot);
  segmented(lineCtl, [['equity', 'Account value'], ['dd', 'Drawdown']], pv.mode, v => { pv.mode = v; paLine(); });
  function paLine(){
    const src = W[win].pa.equity, dd = pv.mode === 'dd'; lineChips.innerHTML = '';
    Object.keys(src).forEach(nm => { const b = document.createElement('button'); b.innerHTML = swatch(nm) + esc(nm); if (pv.hidden.has(nm)) b.className = 'off';
      b.onclick = () => { pv.hidden.has(nm) ? pv.hidden.delete(nm) : pv.hidden.add(nm); paLine(); }; lineChips.appendChild(b); });
    const series = Object.keys(src).map(nm => { let peak = -Infinity;
      return {name:nm, values: dd ? src[nm].map(v => { peak = Math.max(peak, v); return v / peak - 1; }) : src[nm]}; });
    lineChart(linePlot, {dates:W[win].dates, series, hidden:pv.hidden, zero:dd, height:270, yFmt: dd ? v => fmtPct(v) : fmtUSD, yTick: dd ? v => fmtPct(v, 0) : fmtUSD});
  }
  // ----- Training by market regime: the regimes on the real price, and the new method next to the current model
  const RG = ['big up', 'small up', 'sideways', 'small down', 'big down'], RGC = [UP, HALF, FLAT, 'color-mix(in srgb, var(--series-2) 50%, var(--surface-2))', DOWN];
  const rv = {span:252, end:0, win:null, mode:'equity', hidden:new Set()};
  const rgCtl = document.createElement('div'), rgChips = document.createElement('div'), rgPlot = document.createElement('div');
  rgCtl.className = 'ctl'; rgChips.className = 'chips'; $('#rgline').append(rgCtl, rgChips, rgPlot);
  segmented(rgCtl, [['equity', 'Account value'], ['dd', 'Drawdown']], rv.mode, v => { rv.mode = v; rgLine(); });
  function rgLine(){
    const E = W[win].equity, src = {[FULL]:E['drawdown reward 1x'], 'trained per market regime':E['trained per market regime'], 'buy and hold':E['buy and hold']}, dd = rv.mode === 'dd'; rgChips.innerHTML = '';
    Object.keys(src).forEach(nm => { const b = document.createElement('button'); b.innerHTML = swatch(nm) + esc(nm); if (rv.hidden.has(nm)) b.className = 'off';
      b.onclick = () => { rv.hidden.has(nm) ? rv.hidden.delete(nm) : rv.hidden.add(nm); rgLine(); }; rgChips.appendChild(b); });
    const series = Object.keys(src).map(nm => { let peak = -Infinity; return {name:nm, values: dd ? src[nm].map(v => { peak = Math.max(peak, v); return v / peak - 1; }) : src[nm]}; });
    lineChart(rgPlot, {dates:W[win].dates, series, hidden:rv.hidden, zero:dd, height:270, yFmt: dd ? v => fmtPct(v) : fmtUSD, yTick: dd ? v => fmtPct(v, 0) : fmtUSD});
  }
  function regimeChart(){
    const host = $('#rgchart'), p = W[win].pa, r = p.regime, dates = W[win].dates, N = dates.length; host.innerHTML = '';
    if (rv.win !== win){ rv.win = win; rv.end = N - 1; }
    const n = Math.min(rv.span, N); rv.end = Math.max(n - 1, Math.min(N - 1, rv.end));
    const from = rv.end - n + 1, days = p.qqq.slice(from, rv.end + 1), bar = document.createElement('div'); bar.className = 'ctl'; host.appendChild(bar);
    segmented(bar, [[252, '1 year'], [1e6, 'Whole period']], rv.span, v => { rv.span = v; regimeChart(); });
    if (n < N) [['← Earlier', -126, from === 0], ['Later →', 126, rv.end === N - 1]].forEach(([text, by, off]) => { const g = document.createElement('div'); g.className = 'nav'; g.style.cssText = 'flex:none;min-width:0';
      const b = document.createElement('button'); b.textContent = text; b.disabled = off; b.onclick = () => { rv.end += by; regimeChart(); }; g.appendChild(b); bar.appendChild(g); });
    priceStrips(host, {from, end:rv.end, aria:'QQQ closing price with the market regime of each day and the position of both methods',
      strips: [['Market regime', i => RGC[r[i]]], ['Decision, new', i => sideColor[p.rg_action[i]]], ['Held, new', i => sideColor[side(p.rg_pos[i])]], ['Held, current', i => sideColor[side(p.pos[i])]]],
      rows: i => [['Market regime', RG[r[i]]], ['Decision, new', p.rg_action[i]], ['Held, new', side(p.rg_pos[i])], ['Held, current', side(p.pos[i])]]});
    const lg = document.createElement('div'); lg.className = 'legend'; host.appendChild(lg);
    lg.innerHTML = RG.map((g, i) => `<span><i style="background:${RGC[i]}"></i>${g[0].toUpperCase() + g.slice(1)}</span>`).join('') + '<span>Positions: blue long, gray cash, orange short</span>';
  }
  function regimePart(){
    regimeChart(); rgLine();
    const p = W[win].pa, N = p.qqq.length, E = W[win].equity, gain = (s, idx) => idx.reduce((a, i) => i + 1 < N ? a + s[i+1] / s[i] - 1 : a, 0);
    const signed = d => v => v == null ? '–' : (v > 0 ? '+' : '') + (v * 100).toFixed(d) + '%';
    $('#rgnote').textContent = `${title(win)}. "Next 5 days" is the average QQQ move after a day in that regime. "Earned" adds up the account's daily returns on those days.`;
    const rows = RG.map((name, k) => { const idx = p.regime.map((r, i) => r === k ? i : -1).filter(i => i >= 0), f = idx.filter(i => i + 5 < N).map(i => p.qqq[i+5] / p.qqq[i] - 1), D = idx.length || 1;
      return {name, days:idx.length, next: f.length ? f.reduce((a, b) => a + b, 0) / f.length : null, inNew: idx.filter(i => p.rg_pos[i] > 0).length / D, inNow: idx.filter(i => p.pos[i] > 0).length / D,
        gNew: gain(E['trained per market regime'], idx), gNow: gain(E['drawdown reward 1x'], idx)}; }).filter(r => r.days);
    const host = $('#rgtable'); host.innerHTML = '';
    table(host, [{key:'name', label:'Regime'}, {key:'days', label:'Days'}, {key:'next', label:'Next 5 days', fmt:signed(2)}, {key:'inNew', label:'Long, new', fmt:v => fmtPct(v, 0)}, {key:'inNow', label:'Long, current', fmt:v => fmtPct(v, 0)},
      {key:'gNew', label:'Earned, new', fmt:signed(1)}, {key:'gNow', label:'Earned, current', fmt:signed(1)}], rows, {sortable:false});
  }
  function priceAction(){
    if (pv.win !== win){ pv.win = win; pv.end = W[win].dates.length - 1; }
    signalChart(); algoTable(); algoLine(); multiLine(); origLine(); candles(); paLine(); regimePart();
    const p = W[win].pa, N = p.close.length;
    $('#palearnnote').textContent = `${title(win)}. "Next 5 days" is the average Nasdaq-100 move after that reading.`;
    const rows = ['uptrend', 'range', 'downtrend'].map(name => { const idx = p.reading.map((r, i) => r === name ? i : -1).filter(i => i >= 0);
      const share = s => idx.length ? idx.filter(i => side(p.held[i]) === s).length / idx.length : 0, f = idx.filter(i => i + 5 < N).map(i => p.close[i+5] / p.close[i] - 1);
      return {name, days:idx.length, long:share('long'), cash:share('cash'), short:share('short'), next: f.length ? f.reduce((s, v) => s + v, 0) / f.length : null}; });
    const host = $('#palearn'); host.innerHTML = '';
    const signed = v => v == null ? '–' : (v > 0 ? '+' : '') + (v * 100).toFixed(2) + '%';
    table(host, [{key:'name', label:'Reading'}, {key:'days', label:'Days'},
      {key:'long', label:'Agent held', html:r => `<div class="mix" title="long ${fmtPct(r.long, 0)}, cash ${fmtPct(r.cash, 0)}, short ${fmtPct(r.short, 0)}">`
        + [['long', UP], ['cash', FLAT], ['short', DOWN]].filter(([k]) => r[k] > 0).map(([k, c]) => `<i style="flex:${r[k]};background:${c}"></i>`).join('') + '</div>'},
      {key:'long', label:'Long', fmt:v => fmtPct(v, 0)}, {key:'cash', label:'Cash', fmt:v => fmtPct(v, 0)}, {key:'short', label:'Short', fmt:v => fmtPct(v, 0)},
      {key:'next', label:'Next 5 days', fmt:signed}], rows, {sortable:false});
  }
  if (W[win].pa){
    $('#pa').hidden = false;
    const get = (w, k) => [row(w, 'drawdown reward'), row(w, '  without price action'), row(w, 'always long, same sizing')].map(r => r[k]);
    const cells = v => { const f = v.map(z => fmtPct(z)), best = f[0] === f[1] ? -1 : v[0] > v[1] ? 0 : 1; return f.map((s, j) => `<td>${j === best ? `<b>${s}</b>` : s}</td>`).join(''); };
    const rget = (w, k) => ['  trained per market regime', 'drawdown reward', '  no big-trend policy'].map(a => row(w, a)[k]), plain = v => v.map((z, j) => { const s = fmtPct(z); return `<td>${v.every((q, i) => i === j || q < z) ? `<b>${s}</b>` : s}</td>`; }).join('');
    const sget = (w, k) => ['algo signals + RL', 'algo signals + RL, before', 'drawdown reward', 'always long, same sizing', 'buy and hold'].map(a => row(w, a)[k]);
    $('#sgcmp').innerHTML = '<table><tr><th></th><th colspan="5">Return</th><th colspan="5">Max drawdown</th></tr><tr><th>Period</th>' + '<th>New</th><th>Before</th><th>Full model</th><th>Always long</th><th>Buy and hold</th>'.repeat(2) + '</tr>'
      + wins.map(w => `<tr><td>${title(w).replace(/^\S+ /, '')}</td>${plain(sget(w, 'return'))}${plain(sget(w, 'max drawdown'))}</tr>`).join('') + '</table>';
    const mget = (w, k) => ['multi-position model', 'simple reward + price action', 'drawdown reward', 'buy and hold'].map(a => row(w, a)[k]);
    $('#mpcmp').innerHTML = '<table><tr><th></th><th colspan="4">Return</th><th colspan="4">Max drawdown</th></tr><tr><th>Period</th>' + '<th>Multi-position</th><th>Original + PA</th><th>Full model</th><th>Buy and hold</th>'.repeat(2) + '</tr>'
      + wins.map(w => `<tr><td>${title(w).replace(/^\S+ /, '')}</td>${plain(mget(w, 'return'))}${plain(mget(w, 'max drawdown'))}</tr>`).join('') + '</table>';
    const oget = (w, k) => ['simple reward + price action + trend', 'simple reward + price action', 'simple reward + price action, more shorts', 'drawdown reward', 'buy and hold'].map(a => row(w, a)[k]);
    $('#origcmp').innerHTML = '<table><tr><th></th><th colspan="5">Return</th><th colspan="5">Max drawdown</th></tr><tr><th>Period</th>' + '<th>With trend</th><th>With PA</th><th>Flexible hold</th><th>Full model</th><th>Buy and hold</th>'.repeat(2) + '</tr>'
      + wins.map(w => `<tr><td>${title(w).replace(/^\S+ /, '')}</td>${plain(oget(w, 'return'))}${plain(oget(w, 'max drawdown'))}</tr>`).join('') + '</table>';
    $('#rgcmp').innerHTML = '<table><tr><th></th><th colspan="3">Return</th><th colspan="3">Max drawdown</th></tr><tr><th>Period</th>' + '<th>New</th><th>Current</th><th>Same rules</th>'.repeat(2) + '</tr>'
      + wins.map(w => `<tr><td>${title(w).replace(/^\S+ /, '')}</td>${plain(rget(w, 'return'))}${plain(rget(w, 'max drawdown'))}</tr>`).join('') + '</table>';
    $('#pacmp').innerHTML = '<table><tr><th></th><th colspan="3">Return</th><th colspan="3">Max drawdown</th></tr><tr><th>Period</th>' + '<th>With</th><th>Without</th><th>Always long</th>'.repeat(2) + '</tr>'
      + wins.map(w => `<tr><td>${title(w).replace(/^\S+ /, '')}</td>${cells(get(w, 'return'))}${cells(get(w, 'max drawdown'))}</tr>`).join('') + '</table>';
  }

  // What each model says on the last day of data
  function latest(){
    const w = wins[wins.length - 1], p = W[w].pa, dates = W[w].dates, t = dates.length - 1, H = D.drawdown.hold;
    if (!p) return;
    $('#nowtitle').textContent = `Latest signal: ${dayLabel(dates[t])}`;
    $('#nownote').textContent = `The last day of data: QQQ at $${p.qqq[t].toFixed(2)}, price action ${p.reading[t]}. Positions are those of a $10,000 account that started on ${dayLabel(dates[0])}. These are backtest signals, not advice.`;
    const models = [['original + PA, more shorts', 'ms5', p.ms5_action, p.ms5_pos, p.ms5_held], ['original + price action', 'opa', p.opa_action, p.opa_pos, p.opa_held], [FULL, 'full', p.action, p.pos, p.held], ['original agent', 'orig', p.orig_action, p.orig_pos, p.orig_held]];
    const rows = [...models, ['original + PA, flexible hold', 'ms', p.ms_action, p.ms_pos, p.ms_held], ['original + PA + trend', 'tf', p.tf_action, p.tf_pos, p.tf_held]].map(([name, who, action, pos, size]) => {
      const now = pos[t], open = now ? signals(w, who).filter(g => g.side && g.end == null).pop() : null;
      const trendUp = who === 'tf' && p.tf_up[t], by = who === 'tf' ? p.opa_action : action;
      let last = t; while (last > 0 && by[last] !== side(now)) last--;
      const days = who === 'full' ? H[now < 0 ? 'short' : 'long'] : who === 'ms' ? p.ms_hold[last] : who === 'ms5' && now < 0 ? H.more_shorts : H.original;
      const left = last + days - t, lots = who === 'full' && D.drawdown.max_lots ? `, ${Math.abs(p.lots[t])} of ${D.drawdown.max_lots} lots` : '';
      return {name, signal:action[t], extra: trendUp ? ', trend up' : (who === 'ms' || who === 'ms5') && p.ms_entry[t] ? `, ${p.ms_entry[t]}` : '', held: now ? `${side(now)} ${fmtNum(Math.abs(size[t]))}x${lots}` : 'cash', since: open ? dayLabel(dates[open.i]) : '–',
        res: open ? open.side * (p.qqq[t] / p.qqq[open.i] - 1) : null, left: trendUp ? 'stays long while the trend is up' : now ? `${who === 'tf' && now > 0 ? 'trend is down now: sells' : now > 0 ? 'sells' : 'buys back'} in ${left} trading day${left === 1 ? '' : 's'}` : 'stays in cash'}; });
    const book = (name, list, signal, openNow, size, extra='') => { const open = list.filter(q => q.end == null), n = open.length, total = open.reduce((a, q) => a + q.shares, 0), left = [...new Set(open.map(q => q.left))].sort((a, b) => a - b);
      return {name, signal, extra, held: n ? `${side(openNow)} ${fmtNum(Math.abs(size))}x, ${n} position${n > 1 ? 's' : ''}` : 'cash', since: n ? dayLabel(dates[open[0].i]) : '–',
        res: n ? open.reduce((a, q) => a + q.shares * q.result, 0) / total : null, left: n ? `closes ${n > 1 ? 'them' : 'it'} in ${left.join(', ').replace(/, (\d+)$/, ' and $1')} trading day${left.length === 1 && left[0] === 1 ? '' : 's'}` : 'stays in cash'}; };
    rows.unshift(book('algo signals + RL', p.sg_list, p.sg_action[t], p.sg_open[t], p.sg_held[t], p.sg_from[t] ? ` from ${p.sg_from[t]}, ${fmtPct(p.sg_size[t], 0)} size` : ''),
      book('multi-position model', p.mp_list, p.mp_action[t], p.mp_open[t], p.mp_held[t]));
    const tfRow = {...rows.splice(rows.findIndex(q => q.name === 'original + PA + trend'), 1)[0], fresh:true}, night = p.tf_pos[t]; rows.unshift(tfRow);
    if (D.drawdown.fast) rows.unshift({name:'fast model', fresh:true, signal:side(night), extra:' overnight', held:night ? `${side(night)} 1x until the open` : 'cash', since:dayLabel(dates[t]), res:null, left:'trades by the hour from the open'});
    table($('#nowtable'), [{key:'name', label:'Model', html:r => swatch(r.name) + esc(r.name) + (r.fresh ? ' <b>(new)</b>' : '')}, {key:'signal', label:'Signal that day', html:r => `${icon({long:'buy', short:'short', cash:'exit'}[r.signal])}<b>${r.signal}</b>${esc(r.extra || '')}`}, {key:'held', label:'Holding'},
      {key:'since', label:'Since'}, {key:'res', label:'Result so far', fmt:v => v == null ? '–' : signed1(v)}, {key:'left', label:'If no new signal comes'}], rows, {sortable:false});
  }
  latest();
  function draw(){
    const a = row(win, 'drawdown reward', 1), o = row(win, 'simple reward'), op = row(win, 'simple reward + price action'), tf = row(win, 'simple reward + price action + trend'), ms = row(win, 'simple reward + price action, more shorts'), ms5 = row(win, 'simple reward + price action, more shorts, 5-day hold'), mp = row(win, 'multi-position model'), sg = row(win, 'algo signals + RL'), h = row(win, 'buy and hold');
    const others = (f, all=true) => [['algo + RL', sg], ['multi-position', mp], ['original + PA', op], ['with trend', tf], ...(all ? [['buy & hold', h]] : [])].map(([n, r]) => `${n} ${f(r)}`).join('<br>');
    $('#ddkpis').innerHTML = [
      ['Full model, $10,000 becomes', fmtUSD(a['final $']), others(r => fmtUSD(r['final $']))],
      ['Max drawdown', fmtPct(a['max drawdown']), others(r => fmtPct(r['max drawdown']))],
      ['Sharpe ratio', fmtNum(a.sharpe), others(r => fmtNum(r.sharpe))],
      ['Average position', fmtNum(a['avg size']) + 'x', others(r => fmtNum(r['avg size']) + 'x', false)],
      ['Days long · cash · short', `<span style="font-size:20px;white-space:nowrap">${a['days long']} · ${a['days cash']} · ${a['days short']}</span>`, others(r => `${r['days long']} · ${r['days cash']} · ${r['days short']}`, false)],
      ['Worst day', fmtPct(a['worst day']), others(r => fmtPct(r['worst day']), false)],
    ].map(([l, v, s]) => `<div class="kpi"><div class="lab">${l}</div><div class="val">${v}</div><div class="sub">${s}</div></div>`).join('');
    chart();
    if (W[win].pa) priceAction();
    const bars = levels.map(n => ({label:`full model ${n}x`, value:-row(win, 'drawdown reward', n)['max drawdown'], color:'var(--lev-2)',
      extra:`return ${fmtPct(row(win, 'drawdown reward', n).return, 0)}`}));
    bars.push({label:'original agent', value:-o['max drawdown'], color:'var(--series-1)', extra:`return ${fmtPct(o.return, 0)}`},
              {label:'algo signals + RL', value:-sg['max drawdown'], color:'var(--algo)', extra:`return ${fmtPct(sg.return, 0)}`},
              {label:'multi-position model', value:-mp['max drawdown'], color:'var(--multi)', extra:`return ${fmtPct(mp.return, 0)}`},
              {label:'original + PA', value:-op['max drawdown'], color:'var(--orig-pa)', extra:`return ${fmtPct(op.return, 0)}`},
              {label:'with trend (new)', value:-tf['max drawdown'], color:'var(--trend)', extra:`return ${fmtPct(tf.return, 0)}`},
              {label:'more shorts', value:-ms5['max drawdown'], color:'var(--more-sh)', extra:`return ${fmtPct(ms5.return, 0)}`},
              {label:'flexible hold', value:-ms['max drawdown'], color:'var(--flex)', extra:`return ${fmtPct(ms.return, 0)}`},
              {label:'buy and hold', value:-h['max drawdown'], color:'var(--neutral)', extra:`return ${fmtPct(h.return, 0)}`});
    $('#ddbarnote').textContent = `${title(win)}, trading from ${dayLabel(W[win].dates[0])}. Shorter is better.`;
    hbars($('#ddbars'), bars, {fmt:v => fmtPct(v), max:Math.max(...bars.map(b => b.value), LIMIT * 1.15), ref:{value:LIMIT, label:`${Math.round(LIMIT * 100)}% limit`}, labelW:140, W:520, valueColumn:true});
    const t = $('#ddtable'); t.innerHTML = '';
    const SHOW = {'drawdown reward': r => `full model ${r.leverage}x`, 'drawdown reward, score sizing': () => 'full model 2x, bigger on high scores',
      'always long, same sizing': r => `always long ${r.leverage}x, same sizing (no agent)`,
      '  earlier version': () => 'full model 1x, earlier version (8-day hold)',
      '  price action learns from 5 days': () => 'full model 1x, price action learns 5 days',
      '  long held 5 days': () => 'full model 1x, longs held 5 days',
      '  without price action': () => 'full model 1x, without price action',
      '  long or cash only': () => 'full model 1x, long or cash only',
      '  trained per market regime': () => 'trained per market regime 1x',
      '  trained per market regime, with big-trend policy': () => 'trained per market regime 1x, with the big-trend policy',
      '  with confidence holding': () => 'full model 1x, with confidence holding',
      '  no big-trend policy': () => 'full model 1x, without the big-trend policy',
      '  no lots, exact size': () => 'full model 1x, exact size instead of lots',
      '  drawdown limit 20%': () => 'full model 1x, drawdown limit 20%',
      '  normal-size buys in big downtrends': () => 'full model 1x, normal-size buys in big downtrends',
      '  no extra shorts in big downtrends': () => 'full model 1x, no extra shorts in big downtrends',
      '  no early exit from shorts': () => 'full model 1x, no early exit from shorts',
      '  learned shorts, no rule': () => 'full model 1x, without the short rule', 'simple reward': () => 'original agent', 'simple reward + price action': () => 'original agent with price action', 'simple reward + price action + trend': () => 'original agent with price action + trend following', 'simple reward + price action, more shorts': () => 'original agent with price action, more shorts, flexible hold', 'simple reward + price action, more shorts, 5-day hold': () => 'original agent with price action, more shorts, 5-day hold', 'multi-position model': () => 'multi-position model', 'algo signals + RL': () => 'algo signals + RL', 'algo signals + RL, before': () => 'algo signals + RL, before price action, momentum and memory',
      'simple reward, same average size': () => 'original agent, cut to the 1x average size', 'buy and hold': () => 'buy and hold'};
    const rows = R.filter(r => r.window === win && SHOW[r.agent]).map(r => ({...r, name: SHOW[r.agent](r)}));
    table(t, [{key:'name', label:title(win)}, {key:'final $', label:'Final $', fmt:fmtUSD}, {key:'return', label:'Return', fmt:v => fmtPct(v, 0)},
      {key:'max drawdown', label:'Max DD', fmt:v => fmtPct(v)}, {key:'worst day', label:'Worst day', fmt:v => fmtPct(v)},
      {key:'sharpe', label:'Sharpe', fmt:v => fmtNum(v)}, {key:'return/drawdown', label:'Return ÷ DD', fmt:v => fmtNum(v)},
      {key:'avg size', label:'Avg size', fmt:v => fmtNum(v) + 'x'}, {key:'max size', label:'Max size', fmt:v => fmtNum(v) + 'x'},
      {key:'costs $', label:'Costs', fmt:fmtUSD}, {key:'days long', label:'Days long'}, {key:'days cash', label:'Days cash'}, {key:'days short', label:'Days short'}, {key:'short $', label:'Short profit', fmt:v => (v < 0 ? '−' : '') + fmtUSD(Math.abs(v))}],
      rows, {hl: r => r.name === 'full model 1x'});
  }
  const cell = v => fmtPct(v, 1) + (v < -LIMIT ? ' ▲' : '');
  const lines = [...levels.map(n => [`full model ${n}x`, 'drawdown reward', n]), ['original agent', 'simple reward', 1], ['original + price action', 'simple reward + price action', 1], ['original + PA + trend', 'simple reward + price action + trend', 1], ['original + PA, more shorts', 'simple reward + price action, more shorts, 5-day hold', 1], ['original + PA, flexible hold', 'simple reward + price action, more shorts', 1], ['multi-position model', 'multi-position model', 1], ['algo signals + RL', 'algo signals + RL', 1], ['buy and hold', 'buy and hold', 1]];
  table($('#ddgrid'), [{key:'name', label:'Agent'}, ...wins.map(w => ({key:w, label:title(w).replace(/^\S+ /, ''), fmt:cell}))],
    lines.map(([name, agent, n]) => ({name:name.replace(' agent', ''), ...Object.fromEntries(wins.map(w => [w, row(w, agent, n)['max drawdown']]))})),
    {hl: r => r.name === 'full model 1x'});
  draw();
})();

// ---------- KPIs ----------
(function(){
  const bt = D.backtest.filter(r => r.split === 'test');
  const rl = bt.find(r => r.strategy.startsWith('RL')), bh = bt.find(r => r.strategy === 'buy and hold');
  if (!rl) return;
  const diff = bh ? rl.final_equity - bh.final_equity : null;
  const k = [
    ['Original agent, $10,000 becomes', fmtUSD(rl.final_equity), `${fmtPct(rl.total_return, 0)} return · ${SL.test}`],
    ['vs buy & hold', bh ? `<span class="${diff >= 0 ? 'up' : 'down'}">${diff >= 0 ? '+' : '−'}${fmtUSD(Math.abs(diff))}</span>` : '–',
      bh ? `buy & hold ends at ${fmtUSD(bh.final_equity)}` : ''],
    ['Sharpe ratio', fmtNum(rl.sharpe), bh ? `buy & hold ${fmtNum(bh.sharpe)}` : ''],
    ['Worst drawdown', fmtPct(rl.max_drawdown), bh ? `buy & hold ${fmtPct(bh.max_drawdown)}` : ''],
    ['Trades', rl.trades, `in market ${fmtPct(rl.time_in_market, 0)} of days`],
  ];
  $('#kpis').innerHTML = k.map(([l, v, s]) => `<div class="kpi"><div class="lab">${l}</div><div class="val">${v}</div><div class="sub">${s}</div></div>`).join('');
})();

// ---------- Equity + drawdown ----------
(function(){
  const host = $('#eq'), keys = Object.keys(D.curves);
  if (!keys.length){ host.textContent = 'No equity curves in results/.'; return; }
  let split = keys.includes('test') ? 'test' : keys[0], mode = 'equity';
  const hidden = new Set(D.curves[split].series[FULL] ? ['memory model alone (long only)', 'trend rule (200-day avg)', 'mean-reversion rule', 'grid trading'] : []);
  const ctl = document.createElement('div'); ctl.className = 'ctl'; host.appendChild(ctl);
  segmented(ctl, keys.map(k => [k, SL[k] || k]), split, v => { split = v; draw(); });
  segmented(ctl, [['equity', 'Account value'], ['dd', 'Drawdown']], mode, v => { mode = v; draw(); });
  const chips = document.createElement('div'); chips.className = 'chips'; host.appendChild(chips);
  const plot = document.createElement('div'); host.appendChild(plot);
  function draw(){
    const c = D.curves[split], names = Object.keys(c.series).sort((a, b) => (b === FULL) - (a === FULL));
    chips.innerHTML = '';
    names.forEach(nm => { const b = document.createElement('button'); b.innerHTML = swatch(nm) + esc(nm);
      if (hidden.has(nm)) b.className = 'off';
      b.onclick = () => { hidden.has(nm) ? hidden.delete(nm) : hidden.add(nm); draw(); }; chips.appendChild(b); });
    let series = names.map(nm => ({name:nm, values:c.series[nm]}));
    if (mode === 'dd') series = series.map(s => { let peak = -Infinity;
      return {name:s.name, values:s.values.map(v => { if (v == null) return null; peak = Math.max(peak, v); return v / peak - 1; })}; });
    lineChart(plot, {dates:c.dates, series, hidden, zero: mode === 'dd',
      yFmt: mode === 'dd' ? v => fmtPct(v) : fmtUSD, yTick: mode === 'dd' ? v => fmtPct(v, 0) : fmtUSD});
  }
  draw();
})();

// ---------- Price with held position ----------
(function(){
  const host = $('#px'), d = D.decisions;
  if (!d){ host.textContent = 'No rl_decisions_test.csv in results/.'; return; }
  const W = 1000, H = 320, m = {l:70, r:16, t:12, b:28}, n = d.dates.length;
  const wrap = document.createElement('div'); wrap.className = 'wrap'; host.appendChild(wrap);
  const svg = el('svg', {viewBox:`0 0 ${W} ${H}`, role:'img', 'aria-label':'Nasdaq-100 close with RL agent position'}, wrap);
  const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
  const ticks = niceTicks(Math.min(...d.close), Math.max(...d.close)), lo = ticks[0], hi = ticks[ticks.length-1];
  const step = (W-m.l-m.r) / Math.max(n-1, 1), x = i => m.l + step * i, y = v => m.t + (H-m.t-m.b) * (hi - v) / (hi - lo);
  // Bands: one rect per run of equal position.
  let s = 0;
  for (let i = 1; i <= n; i++){
    if (i === n || Math.sign(d.held[i]) !== Math.sign(d.held[s])){
      const sg = Math.sign(d.held[s]);
      if (sg !== 0) el('rect', {x:Math.max(m.l, x(s) - step/2), y:m.t, width:Math.min(W-m.r, x(i-1) + step/2) - Math.max(m.l, x(s) - step/2),
        height:H-m.t-m.b, fill: sg > 0 ? 'var(--band-long)' : 'var(--band-short)'}, svg);
      s = i; } }
  ticks.forEach(t => { el('line', {class:'gl', x1:m.l, x2:W-m.r, y1:y(t), y2:y(t)}, svg);
    el('text', {x:m.l-8, y:y(t)+4, 'text-anchor':'end'}, svg).textContent = Math.round(t).toLocaleString('en-US'); });
  monthTicks(d.dates).forEach(i => { el('line', {class:'ax', x1:x(i), x2:x(i), y1:H-m.b, y2:H-m.b+4}, svg);
    el('text', {x:x(i), y:H-m.b+17, 'text-anchor':'middle'}, svg).textContent = monLabel(d.dates[i]); });
  el('line', {class:'ax', x1:m.l, x2:W-m.r, y1:H-m.b, y2:H-m.b}, svg);
  el('path', {d: d.close.map((v, i) => (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(v).toFixed(1)).join(''),
    fill:'none', stroke:'var(--text-primary)', 'stroke-width':2, 'stroke-linejoin':'round'}, svg);
  const cross = el('line', {class:'ax', y1:m.t, y2:H-m.b, visibility:'hidden'}, svg);
  const dot = el('circle', {r:4.5, fill:'var(--text-primary)', stroke:'var(--surface-2)', 'stroke-width':2, visibility:'hidden'}, svg);
  const hit = el('rect', {x:m.l, y:m.t, width:W-m.l-m.r, height:H-m.t-m.b, fill:'transparent'}, svg);
  const pos = h => h > 0 ? `long ${h}` : h < 0 ? `short ${-h}` : 'flat';
  hit.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
    const i = Math.max(0, Math.min(n-1, Math.round((px - m.l) / step)));
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
    dot.setAttribute('cx', x(i)); dot.setAttribute('cy', y(d.close[i])); dot.setAttribute('visibility', 'visible');
    tip.innerHTML = `<b>${dayLabel(d.dates[i])}</b><div><span>Close</span><span>${d.close[i].toLocaleString('en-US')}</span></div>`
      + `<div><span>Decision today</span><span>${esc(d.action[i])}</span></div><div><span>Contracts held</span><span>${pos(d.held[i])}</span></div>`
      + `<div><span>Expected 5-day move</span><span>${fmtNum(d.m[i], 3)} σ</span></div>`
      + `<div><span>Actual 5-day move</span><span>${fmtNum(d.y[i], 3)} σ</span></div>`
      + `<div style="display:block;color:var(--text-secondary);margin-top:4px;white-space:normal">${esc(d.state[i])}</div>`;
    tip.style.display = 'block';
    const tx = (x(i) / W) * r.width, tw = tip.offsetWidth;
    tip.style.left = (tx + 14 + tw > r.width ? tx - tw - 14 : tx + 14) + 'px'; tip.style.top = '8px'; });
  hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden'); dot.setAttribute('visibility', 'hidden'); });
  const lg = document.createElement('div'); lg.className = 'legend';
  lg.innerHTML = '<span><i style="background:var(--band-long)"></i>Long</span><span><i style="background:var(--band-short)"></i>Short</span>'
    + '<span><i style="background:var(--surface-2)"></i>Flat (cash)</span>';
  host.appendChild(lg);
})();

// ---------- Backtest table ----------
(function(){
  const host = $('#bt'), splits = [...new Set(D.backtest.map(r => r.split))];
  let split = splits.includes('test') ? 'test' : splits[0];
  const ctl = document.createElement('div'); ctl.className = 'ctl'; host.appendChild(ctl);
  const box = document.createElement('div'); box.className = 'scroll'; host.appendChild(box);
  segmented(ctl, splits.map(s => [s, SL[s] || s]), split, v => { split = v; draw(); });
  const cols = [
    {key:'strategy', label:'Strategy', html:r => swatch(r.strategy) + esc(r.strategy)},
    {key:'final_equity', label:'Final $', fmt:fmtUSD}, {key:'total_return', label:'Return', fmt:v => fmtPct(v, 0)},
    {key:'cagr', label:'CAGR', fmt:v => fmtPct(v)}, {key:'sharpe', label:'Sharpe', fmt:v => fmtNum(v)},
    {key:'max_drawdown', label:'Max drawdown', fmt:v => fmtPct(v)}, {key:'trades', label:'Trades'},
    {key:'win_rate', label:'Win rate', fmt:v => fmtPct(v, 0)}, {key:'costs', label:'Costs', fmt:fmtUSD},
    {key:'time_in_market', label:'In market', fmt:v => fmtPct(v, 0)},
  ];
  function draw(){ box.innerHTML = '';
    table(box, cols, D.backtest.filter(r => r.split === split).sort((a, b) => b.final_equity - a.final_equity),
      {hl: r => r.strategy === FULL}); }
  draw();
})();

// ---------- Forecast quality ----------
(function(){
  const host = $('#fq'); if (!D.metrics.length){ host.textContent = 'No metrics_by_split.csv in results/.'; return; }
  const splits = [...new Set(D.metrics.map(r => r.split))];
  let split = splits.includes('test') ? 'test' : splits[splits.length-1], what = 'hit_rate';
  const ctl = document.createElement('div'); ctl.className = 'ctl'; host.appendChild(ctl);
  segmented(ctl, splits.map(s => [s, SL[s] || s]), split, v => { split = v; draw(); });
  segmented(ctl, [['hit_rate', 'Hit rate'], ['coverage', 'Coverage'], ['mean_signed_outcome', 'Avg outcome (σ)']], what, v => { what = v; draw(); });
  const plot = document.createElement('div'); host.appendChild(plot);
  const note = document.createElement('p'); note.className = 'note'; note.style.margin = '8px 0 0'; host.appendChild(note);
  function draw(){
    const rows = D.metrics.filter(r => r.split === split).sort((a, b) => (b[what] ?? -9) - (a[what] ?? -9));
    const fmt = what === 'mean_signed_outcome' ? v => fmtNum(v, 3) + ' σ' : v => fmtPct(v);
    const vals = rows.map(r => r[what] || 0);
    hbars(plot, rows.map(r => ({label:r.model, value:Math.max(0, r[what] || 0), color:colorOf(r.model),
      extra:`${r.n_trades} trades of ${r.n_days} days`})),
      {fmt, max: what === 'mean_signed_outcome' ? Math.max(...vals, 0.01) : 1, ref: what === 'hit_rate' ? {value:.5, label:'50% = coin flip'} : null});
    const neg = rows.filter(r => (r[what] || 0) < 0).map(r => r.model);
    note.textContent = (what === 'hit_rate' ? 'Buy and hold\u2019s hit rate equals the share of up weeks in the period: the bar a directional model has to clear. ' : '')
      + (neg.length ? `Negative values drawn at zero: ${neg.join(', ')}.` : '');
  }
  draw();
})();

// ---------- Gate and action breakdowns ----------
(function(){
  if (D.gate){ const order = ['accepted', 'novel_pattern', 'low_confidence', 'poor_track_record'];
    const keys = Object.keys(D.gate).sort((a, b) => (order.indexOf(a) + 99) % 99 - (order.indexOf(b) + 99) % 99 || D.gate[b] - D.gate[a]);
    const tot = keys.reduce((s, k) => s + D.gate[k], 0);
    hbars($('#gate'), keys.map(k => ({label:k.replace(/_/g, ' '), value:D.gate[k],
      color: k === 'accepted' ? 'var(--series-3)' : 'var(--neutral)'})), {fmt:v => `${v} (${fmtPct(v/tot, 0)})`, labelW:130, W:520});
  } else $('#gate').textContent = 'No memory_model_decisions_test.csv in results/.';
  if (D.decisions){ const c = {}; D.decisions.action.forEach(a => c[a] = (c[a] || 0) + 1);
    const tot = D.decisions.action.length, col = {long:'var(--series-1)', short:'var(--series-2)', cash:'var(--neutral)'};
    hbars($('#acts'), ['long', 'short', 'cash'].filter(k => c[k] != null).map(k => ({label:k, value:c[k], color:col[k]})),
      {fmt:v => `${v} (${fmtPct(v/tot, 0)})`, labelW:130, W:520});
  }
})();

// ---------- Policy ----------
(function(){
  if (!D.policy){ $('#pol').textContent = 'No rl_policy_*.csv in results/.'; return; }
  const p = D.policy, cnt = a => p.filter(r => r.action === a).length;
  $('#polnote').textContent = `Every state the agent had visited by ${D.policy_date}: ${p.length} states, ${cnt('long')} long, ${cnt('short')} short, `
    + `${cnt('cash')} cash. It trades only when the confidence range clears the cost. Click a column to sort.`;
  const keys = Object.keys(p[0]);
  table($('#pol'), keys.map(k => ({key:k, label:k,
    fmt: (v) => typeof v === 'number' && !Number.isInteger(v) ? (v >= 0 ? '+' : '') + v.toFixed(3) : v})), p);
})();

// ---------- Extra tables ----------
(function(){
  const host = $('#extra');
  function section(title, rows, fmts={}, open=false){
    if (!rows || !rows.length) return;
    const d = document.createElement('details'); if (open) d.open = true;
    d.innerHTML = `<summary>${esc(title)}</summary>`; const box = document.createElement('div'); box.className = 'scroll'; d.appendChild(box);
    table(box, Object.keys(rows[0]).map(k => ({key:k, label:k, fmt: fmts[k] || (v => typeof v === 'number' && !Number.isInteger(v) ? fmtNum(v, 3) : v)})), rows);
    host.appendChild(d);
  }
  const h = document.createElement('h2'); h.textContent = 'More detail'; host.appendChild(h);
  const usd = v => fmtUSD(v);
  if (D.drawdown) section('Drawdown agent: learned policy on the last day', D.drawdown.policy);
  section('Sensitivity: one setting changed at a time', D.sensitivity,
    {'validation final $':usd, 'test_2023_2024 final $':usd, 'test final $':usd});
  section('Gate tuning grid (train 2000–2012 only)', D.tuning);
  section('Forecast metrics, every split', D.metrics);
  section('Settings used', D.config, {value: v => v});
  section('Runtime (seconds)', D.runtime);
  $('#foot').textContent = 'Generated from results/ by src/dashboard.py. Past results do not predict future returns.';
})();
})();
</script></body></html>
"""


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(build_dashboard(os.path.join(here, "results"), os.path.join(here, "dashboard.html")))
