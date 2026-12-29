"""The RL agent: a contextual bandit (one-step reinforcement learning).

STATE  (54 states) = MACD (bullish / bearish)
                   x RSI(14) zone (oversold < 30 / neutral / overbought > 70)
                   x 20-day momentum in σ units (up > +1 / flat / down < -1)
                   x memory-model signal (up / down / none)
ACTION = long / cash / short, held for h = 5 trading days
REWARD = long: y - c,  short: -y - c,  cash: 0
         y = 5-day forward log return / (σ · √5),  c = 0.02 (cost in σ units)
VALUE  = per state, a decayed Bayesian mean of y with a prior of 0 worth 20 pseudo-days
POLICY = long if m - z·se > c, short if -m - z·se > c, else cash (z = 1 ≈ 84% confident)

Because all three rewards follow from the same observed y, the agent learns from every day,
not only from days it traded (counterfactual learning). An outcome is used only once it is
observable (s + h <= t), so there is no look-ahead.

cfg.rl_reward = "drawdown" switches to run_drawdown_agent, which uses the reward in reward.py.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import Config
from .features import ewma_vol, technical_indicators, valid_rows
from .regime import market_regime
from .price_action import big_downtrend, buy_signal, near_high, price_action_labels, price_action_signals
from .reward import trade_rewards


def rl_states(feat: pd.DataFrame, memory_run: pd.DataFrame, cfg: Config,
              ohlc: pd.DataFrame | None = None) -> pd.DataFrame:
    """The agent's view of each day, all known at the close. With ohlc (real daily candles) it also gets the
    columns price_action, short_rule, buy_signal, big_downtrend, small_long, near_high and regime, which only
    the drawdown agent uses."""
    close = feat["close"]
    ind = technical_indicators(close, cfg)
    macd = np.where(ind["macd_hist"] > 0, "MACD bullish", "MACD bearish")
    rsi = np.select([ind["rsi"] < 30, ind["rsi"] > 70], ["RSI oversold", "RSI overbought"], "RSI neutral")
    sig = ewma_vol(close, cfg.lam_fast)
    mom = np.log(close / close.shift(20)) / (sig * math.sqrt(20))
    momc = np.select([mom > 1, mom < -1], ["momentum up", "momentum down"], "momentum flat")
    acc = memory_run["accepted"].reindex(feat.index).fillna(False).to_numpy(bool)
    sgn = memory_run["pred_sign"].reindex(feat.index).fillna(0).to_numpy()
    model = np.where(acc & (sgn > 0), "model up", np.where(acc & (sgn < 0), "model down", "model none"))
    st = pd.DataFrame({"macd": macd, "rsi": rsi, "mom": momc, "model": model}, index=feat.index)
    st["state"] = st["macd"] + " · " + st["rsi"] + " · " + st["mom"] + " · " + st["model"]
    if ohlc is not None and not ohlc.index.equals(feat.index):
        raise ValueError("candles and features must have the same dates")
    if ohlc is not None:
        falling = price_action_signals(ohlc, cfg)["structure"] < 0
        st["short_rule"] = falling & (momc == "momentum down") & (feat["vol_pct"] > cfg.rw_short_vol)
        st["buy_signal"] = buy_signal(ohlc, cfg)
        st["big_downtrend"] = big_downtrend(close, cfg)
        st["small_long"] = st["big_downtrend"] & (close < close.rolling(cfg.rk_bear_ma).mean())
        st["near_high"] = near_high(close, cfg)
        st["regime"] = market_regime(close, cfg)
    if ohlc is not None and cfg.pa_readings:
        st["price_action"] = price_action_labels(ohlc, cfg)[list(cfg.pa_readings)].agg(" · ".join, axis=1)
    return st


def run_rl_agent(feat: pd.DataFrame, states: pd.DataFrame, cfg: Config,
                 snapshot_date=None, traded: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk forward day by day. Returns (daily decisions, learned policy at snapshot_date).
    traded: only for the drawdown reward, see reward.trade_rewards.

    With cfg.rl_pa price action does two things. The value of (state, price action) starts from the state's own
    value, counted as pa_prior_days days, and learns from the same h-day outcomes. And the output gets the columns
    close_long and close_short: days on which price action has turned against an open trade that has no new signal.
    The learned policy still lists the states' own values."""
    if cfg.rl_reward == "drawdown":
        return run_drawdown_agent(feat, states, cfg, snapshot_date, traded)
    if cfg.rl_reward != "simple":
        raise ValueError(f"unknown rl_reward: {cfg.rl_reward!r}")
    valid = valid_rows(feat)
    y = feat["y"].to_numpy()
    codes, names = pd.factorize(states["state"])
    k = len(names)
    w = np.zeros(k); sy = np.zeros(k); syy = np.zeros(k)       # decayed count, sum y, sum y^2 per state
    if cfg.rl_pa and "price_action" not in states:
        raise ValueError("price action needs candles: call rl_states with ohlc")
    reading = states["price_action"] if cfg.rl_pa else pd.Series("", index=states.index)
    sub, sub_names = pd.factorize(pd.Series(list(zip(codes, reading))))       # (state, price action)
    pw = np.zeros(len(sub_names)); py = np.zeros(len(sub_names))
    d, n0, z, c = cfg.rl_decay, cfg.rl_prior_n, cfg.rl_confidence_z, cfg.rl_cost
    n = len(feat)
    action = np.zeros(n); mean_out = np.full(n, np.nan); se_out = np.full(n, np.nan); lcb = np.full(n, np.nan)
    pending = deque()
    snap = None
    snap_ts = pd.Timestamp(snapshot_date) if snapshot_date is not None else None

    def stats(j, i=None):
        m = sy[j] / (w[j] + n0)                                  # shrunk toward 0
        var = (syy[j] + n0 * 1.0) / (w[j] + n0) - m * m          # prior variance 1 (σ units)
        se = math.sqrt(max(var, 1e-6) / (w[j] + n0))
        if cfg.rl_pa and i is not None:
            g = cfg.pa_prior_days / (pw[i] + cfg.pa_prior_days)  # weight of the state's own value
            m = g * m + (1 - g) * py[i] / max(pw[i], 1e-9)
            se = math.sqrt((g * se) ** 2 + (1 - g) ** 2 * max(var, 1e-6) / max(pw[i], 1.0))
        return m, se

    for t in range(n):
        # learn: add every reward whose 5-day outcome is now known
        while pending and pending[0] + cfg.h <= t:
            s_ = pending.popleft()
            if not np.isnan(y[s_]):
                j = codes[s_]
                w[j] = d * w[j] + 1; sy[j] = d * sy[j] + y[s_]; syy[j] = d * syy[j] + y[s_] ** 2
                pw[sub[s_]] = d * pw[sub[s_]] + 1; py[sub[s_]] = d * py[sub[s_]] + y[s_]
        if snap_ts is not None and snap is None and feat.index[t] > snap_ts:
            snap = (w.copy(), sy.copy(), syy.copy())
        if not valid[t]:
            continue
        # act: look up the state's value and confirm a trade only with enough confidence
        j = codes[t]
        m, se = stats(j, sub[t])
        mean_out[t], se_out[t] = m, se
        if m - z * se > c:
            action[t] = 1.0; lcb[t] = m - z * se
        elif -m - z * se > c:
            action[t] = -1.0; lcb[t] = -m - z * se
        pending.append(t)
    if snap is not None:
        w, sy, syy = snap
    pol = []
    for j, nm in enumerate(names):
        m, se = stats(j)
        act = "long" if m - z * se > c else ("short" if -m - z * se > c else "cash")
        pol.append({"state": nm, "experience (days)": int(round(float(w[j]))), "avg 5-day move (σ)": m,
                    "confidence low (m - se)": m - z * se, "confidence high (m + se)": m + z * se,
                    "action": act})
    policy = pd.DataFrame(pol).sort_values("experience (days)", ascending=False)
    out = pd.DataFrame({"state": states["state"].to_numpy(), "pred_mean": mean_out, "se": se_out,
                        "lcb": lcb}, index=feat.index)
    out["action"] = np.select([action > 0, action < 0], ["long", "short"], "cash")
    out["pred_sign"] = np.where(action != 0, action, np.where(mean_out > 0, 1.0, -1.0))
    out["predicted"] = valid
    out["valid"] = valid
    out["accepted"] = valid & (action != 0)
    if cfg.rl_pa:
        out["close_long"] = reading.str.contains("downtrend").to_numpy() & (action <= 0)
        out["close_short"] = ((reading.str.contains("uptrend").to_numpy() | states["buy_signal"].to_numpy(bool))
                              & (action >= 0))
    out["y"] = y
    out["fwd_ret"] = feat["fwd_ret"].to_numpy()
    out["vol_pct"] = feat["vol_pct"].to_numpy()
    return out, policy


def run_drawdown_agent(feat: pd.DataFrame, states: pd.DataFrame, cfg: Config,
                       snapshot_date=None, traded: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same bandit as run_rl_agent, learning the drawdown reward in reward.py. Long and short each have
    their own value, because drawdown, TP and SL make the two rewards more than mirror images.
    The output gives the direction; risk_policy.py turns it into a position size.

    Price action does not split the states, which would leave each with too few days to learn from.
    It adjusts them: the value of (state, price action) starts from the state's own value, counted as
    pa_prior_days days of experience, and moves away from it as outcomes with that reading come in.
    Those outcomes are measured after pa_h days and rescaled to the state's own number of days.

    Market regimes (rg_split) work the same way: the value of (state, regime) starts from the state's own value,
    counted as rg_prior_days days, and learns from the days in that regime.

    Shorts: with cfg.rw_short_rule the agent shorts when states["short_rule"] is true and it sees no good
    long. In a big downtrend (rw_bear_short) the rule comes first, even if it sees a good long. A buy signal
    blocks a new short and closes an open one (rw_short_exit). Without the rule, a short is learned like a
    long but needs rw_short_z confidence.

    Big uptrend (rw_trend): near the 1-year high, and price action not a downtrend, the agent goes long on
    days it would otherwise hold cash. The column "decided_by" says which part made each decision."""
    valid = valid_rows(feat)
    sigma = ewma_vol(feat["close"], cfg.lam_fast).to_numpy()
    rewards = trade_rewards(feat["close"].to_numpy(float), sigma, cfg, traded)
    rule = np.zeros(len(feat), bool)
    if cfg.rw_short and cfg.rw_short_rule:
        if "short_rule" not in states:
            raise ValueError("the short rule needs candles: call rl_states with ohlc")
        rule = states["short_rule"].to_numpy(bool)
        if cfg.rw_short_exit:
            rule = rule & ~states["buy_signal"].to_numpy(bool)
    first = np.zeros(len(feat), bool)
    if cfg.rw_bear_short and rule.any():
        first = rule & states["big_downtrend"].to_numpy(bool)
    use_pa = bool(cfg.pa_readings) and "price_action" in states
    trend = np.zeros(len(feat), bool)
    if cfg.rw_trend and "near_high" in states:
        trend = states["near_high"].to_numpy(bool)
        if use_pa:
            trend = trend & ~states["price_action"].str.contains("downtrend").to_numpy(bool)
    hold = (cfg.h, cfg.rw_short_h)                                # days until each side's reward is known
    pa_hold, pa_rewards = hold, rewards
    if use_pa and cfg.pa_h != cfg.h:
        pa_hold = (cfg.pa_h, cfg.pa_h)
        pa_rewards = trade_rewards(feat["close"].to_numpy(float), sigma,
                                   replace(cfg, h=cfg.pa_h, rw_short_h=cfg.pa_h), traded)
    stretch = np.sqrt([cfg.h / pa_hold[0], cfg.rw_short_h / pa_hold[1]])      # a value over pa_h days, on the state's scale
    sides = 2 if cfg.rw_short and not cfg.rw_short_rule else 1    # learned actions: column 0 = long, column 1 = short
    need = np.array([cfg.rl_confidence_z, cfg.rw_short_z])        # confidence each side needs to beat cash
    codes, names = pd.factorize(states["state"])
    reading = states["price_action"] if use_pa else pd.Series("", index=states.index)
    sub, sub_names = pd.factorize(pd.Series(list(zip(codes, reading))))       # (state, price action)
    use_rg = cfg.rg_split and "regime" in states
    regime = states["regime"] if use_rg else pd.Series("", index=states.index)
    part, part_names = pd.factorize(pd.Series(list(zip(codes, regime))))      # (state, market regime)
    qw = np.zeros((len(part_names), 2)); qr = np.zeros((len(part_names), 2))  # days and rewards per regime
    k, n = len(names), len(feat)
    w = np.zeros((k, 2)); sr = np.zeros((k, 2)); srr = np.zeros((k, 2))
    pw = np.zeros((len(sub_names), 2)); pr = np.zeros((len(sub_names), 2))    # the same, per price action
    d, n0 = cfg.rl_decay, cfg.rl_prior_n
    action = np.zeros(n); decided = np.full(n, "", dtype=object); learned = np.zeros(n, bool)
    mean_out = np.full(n, np.nan); se_out = np.full(n, np.nan); lcb = np.full(n, np.nan)
    snap = None
    snap_ts = pd.Timestamp(snapshot_date) if snapshot_date is not None else None

    def stats(j, i, q=None):
        m = sr[j] / (w[j] + n0)
        var = np.maximum((srr[j] + n0) / (w[j] + n0) - m * m, 1e-6)
        se = np.sqrt(var / (w[j] + n0))
        if use_rg and q is not None:                # the state's value within this regime
            g = (cfg.rg_prior_days + n0) / (qw[q] + cfg.rg_prior_days + n0)
            m = g * m + (1 - g) * qr[q] / np.maximum(qw[q], 1e-9)
            se = np.sqrt((g * se) ** 2 + (1 - g) ** 2 * var / np.maximum(qw[q], 1.0))
        if use_pa:
            g = cfg.pa_prior_days / (pw[i] + cfg.pa_prior_days)               # weight of the state's own value
            own = stretch * pr[i] / np.maximum(pw[i], 1e-9)
            m = g * m + (1 - g) * own
            se = np.sqrt((g * se) ** 2 + (1 - g) ** 2 * stretch ** 2 * var / np.maximum(pw[i], 1.0))
        return m, se

    for t in range(n):
        if snap_ts is not None and snap is None and feat.index[t] > snap_ts:
            snap = (w.copy(), sr.copy(), srr.copy(), pw.copy(), pr.copy())
        # learn: a long opened h days ago and a short opened rw_short_h days ago now have a known reward
        for i in (0, 1):
            s_ = t - hold[i]
            if s_ >= 0 and valid[s_] and not np.isnan(rewards[s_, i]):
                j, r = codes[s_], rewards[s_, i]
                w[j, i] = d * w[j, i] + 1; sr[j, i] = d * sr[j, i] + r; srr[j, i] = d * srr[j, i] + r ** 2
                q = part[s_]
                qw[q, i] = d * qw[q, i] + 1; qr[q, i] = d * qr[q, i] + r
            s_ = t - pa_hold[i]
            if s_ >= 0 and valid[s_] and not np.isnan(pa_rewards[s_, i]):
                p = sub[s_]
                pw[p, i] = d * pw[p, i] + 1; pr[p, i] = d * pr[p, i] + pa_rewards[s_, i]
        # act: the better direction must beat cash (0) after uncertainty
        if valid[t]:
            m, se = stats(codes[t], sub[t], part[t])
            low = m - need * se
            a = int(np.argmax(low[:sides]))
            mean_out[t], se_out[t] = m[a], se[a]
            learned[t] = low[a] > 0 and a == 0
            if low[a] > 0 and not first[t]:
                action[t], lcb[t], decided[t] = (1.0, -1.0)[a], low[a], "learned signal"
            elif rule[t]:
                action[t], mean_out[t], se_out[t], lcb[t] = -1.0, m[1], se[1], low[1]
                decided[t] = "short rule"
            elif trend[t]:
                action[t], mean_out[t], se_out[t], lcb[t] = 1.0, m[0], se[0], low[0]
                decided[t] = "big uptrend"

    if snap is not None:
        w, sr, srr, pw, pr = snap
    pol = []
    for i, (j, label) in enumerate(sub_names):
        m, se = stats(j, i)
        low = m - need * se
        a = int(np.argmax(low[:sides]))
        seen = pw[i, 0] if use_pa else w[j, 0]
        act = ("long", "short")[a] if low[a] > 0 else "cash"
        if act == "cash" and cfg.rw_short and cfg.rw_short_rule and "momentum down" in names[j] and "downtrend" in label:
            act = "short if volatility is high, else cash"
        elif act == "long" and first.any() and "momentum down" in names[j] and "downtrend" in label:
            act = "long, but short in a big downtrend if volatility is high"
        if act == "cash" and trend.any() and "downtrend" not in label:
            act = "long in a big uptrend, else cash"
        pol.append({"state": names[j], **({"price action": label} if use_pa else {}),
                    "experience (days)": int(round(float(seen))), "avg reward long": m[0], "avg reward short": m[1],
                    "confidence low long": low[0], "confidence low short": low[1],
                    "action": act})
    policy = pd.DataFrame(pol).sort_values("experience (days)", ascending=False)
    out = pd.DataFrame({"state": states["state"].to_numpy(), "pred_mean": mean_out, "se": se_out,
                        "lcb": lcb}, index=feat.index)
    out["action"] = np.select([action > 0, action < 0], ["long", "short"], "cash")
    out["short_rule"] = rule
    if "buy_signal" in states:
        out["buy_signal"] = states["buy_signal"].to_numpy(bool)
        out["big_downtrend"] = states["big_downtrend"].to_numpy(bool)
        out["small_long"] = states["small_long"].to_numpy(bool)
    out["big_uptrend"], out["learned_long"], out["decided_by"] = trend, learned, decided
    out["confidence"] = np.where(decided == "learned signal", mean_out / se_out, np.nan)
    out["high_confidence"] = out["confidence"] >= cfg.rw_high_z
    if use_pa:
        out["price_action"] = reading.to_numpy()
    out["pred_sign"] = action
    out["predicted"] = valid
    out["valid"] = valid
    out["accepted"] = action != 0
    out["sigma"] = sigma
    for col in ("y", "fwd_ret", "vol_pct"):
        out[col] = feat[col].to_numpy()
    return out, policy
