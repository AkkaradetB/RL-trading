"""All settings in one place. Values are the ones used for the reported results."""
from __future__ import annotations

from dataclasses import dataclass

# Chronological splits. The model is walk-forward: it reads every day in order and keeps learning,
# but each split has one job.
SPLITS = {
    "train": ("2000-01-01", "2012-12-31"),           # tune the memory model's gate (grid search)
    "validation": ("2013-01-01", "2017-12-31"),      # check the model on unseen years, no retuning
    "online_learning": ("2018-01-01", "2023-12-31"),  # not scored: the agent keeps learning day by day
    "test": ("2024-01-01", "2025-12-31"),            # final out-of-sample test and $10k backtest
}
# Extra test window, scored and backtested the same way (overlaps the main test in 2024).
# Nothing is tuned on it: settings come from 2000-2012 only.
SPLITS["test_2023_2024"] = ("2023-01-01", "2024-12-31")


@dataclass(frozen=True)
class Config:
    h: int = 5                      # decision horizon: each trade is held for 5 trading days

    # ---- features (all causal: row t uses closes up to t)
    window: int = 20                # 20-day price-shape window ...
    n_seg: int = 5                  # ... summarised as 5 segments of 4 days
    trend_window: int = 60          # 60-day trend
    lam_fast: float = 0.94          # EWMA decay, fast volatility (σ used to scale everything)
    lam_slow: float = 0.99          # EWMA decay, slow volatility
    vol_rank_window: int = 756      # ~3 years for the volatility-level percentile
    std_min_periods: int = 252      # causal standardisation warm-up
    vol_targeting: bool = True      # normalise returns by EWMA volatility
    vol_features: bool = True       # include vol ratio / vol level
    context_weight: float = 0.4     # distance weight of trend / vol features vs the price shape
    indicators: bool = True         # MACD, RSI, Stochastic features in the memory model
    indicator_weight: float = 0.5
    mean_reversion: bool = True     # stretch-from-average features
    mr_weight: float = 0.5
    mr_window: int = 20
    mr_long_window: int = 50
    cross_assets: bool = True       # previous-day moves of gold, US bonds, T-bill yield
    cross_weight: float = 0.4
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_period: int = 14
    stoch_period: int = 14
    stoch_smooth: int = 3

    # ---- price action for the drawdown agent (src/price_action.py). Chosen on 2003-2017.
    pa_readings: tuple = ("structure",)  # any of "structure", "breakout", "candle"; () = off
    pa_prior_days: float = 200.0    # price action adjusts what the state has learned, which counts as 200 days
    pa_h: int = 3                   # price action learns from the result after 3 days (1 to 5 did about the same)
    pa_swing: int = 3               # a swing high/low must stand out from 3 days on each side
    pa_range: int = 20              # breakout = close outside the previous 20-day high-low range
    pa_memory: int = 5              # a breakout counts for 5 days
    pa_candle_days: int = 3         # a reversal candle counts for 3 days

    # ---- memory model (online clustering)
    r_new: float = 0.55             # join nearest cluster if closer than this, else create a new one
    centroid_alpha: float = 0.05
    outcome_decay: float = 0.99
    shadow_decay: float = 0.98
    shadow_min_n: float = 3.0
    var_prior_n: float = 3.0

    # ---- memory model gate (r_gate and t_min are re-picked by tuning on the train split)
    gating: bool = True
    vol_gate: bool = True
    util_gate: bool = True
    r_gate: float = 0.45            # similarity radius (shrinks in high volatility)
    vol_shrink: float = 0.5
    n_min: float = 8.0
    t_min: float = 2.0              # minimum |t-stat| of the cluster's mean outcome
    util_min_obs: float = 4.0
    util_prob: float = 0.6          # require P(hit rate > 0.5 | track record) >= this

    # ---- memory retraction
    retract_remove: bool = True
    retract_merge: bool = True
    retract_age: bool = True
    retract_every: int = 20
    retract_min_obs: float = 8.0
    retract_prob: float = 0.2
    merge_util_prob: float = 0.35
    cusum_delta: float = 0.05
    cusum_h: float = 3.0
    merge_radius: float = 0.2
    max_age: int = 1000
    max_clusters: int = 600

    # ---- RL agent (contextual bandit)
    rl_prior_n: float = 20.0        # pseudo-days of "no edge" per state (shrinks early estimates to 0)
    rl_decay: float = 0.999         # forgetting per update (~4-year memory)
    rl_confidence_z: float = 1.0    # trade only if mean - z·se > cost (z=1 ≈ 84% confident)
    rl_cost: float = 0.02           # trading cost per decision, in σ units
    rl_pa: bool = False             # simple reward only: price action adjusts the learned values and closes trades early

    # ---- more shorts for the original agent + price action (src/short_signals.py), chosen on 2003-2017
    sh_entries: bool = False        # replace its learned shorts by price-action entries; needs rl_pa
    sh_window: int = 1              # days a short lasts; 2 or 3 days earned less
    sh_long_hold: tuple = (20, 12, 5)  # days a long lasts after a signal in a calm / normal / wild market (lowest,
                                    # middle, highest third of vol_pct); () = always h days, which earned less
    sh_average: int = 50            # a rally counts as one in a downtrend below this average ...
    sh_slope: int = 10              # ... while the average is lower than this many days ago
    sh_z: float = 1.0               # an entry's record is clearly bad when mean + sh_z x uncertainty is below 0 ...
    sh_weak_size: float = 0.5       # ... and its shorts are then this share of the full size

    # ---- trend following (src/trend_following.py), chosen on 2003-2017, and fast trading (src/fast_trading.py)
    tf_average: int = 0             # 200 = always long while the price is above its 200-day average; needs rl_pa; 0 = off
    ft_days: int = 14               # fast trading: days in the normal range for each hour
    ft_width: float = 1.0           # ... and how many times that range the price must leave

    # ---- drawdown reward (src/reward.py), in σ·√h units. Weights chosen on 2000-2012.
    rl_reward: str = "simple"       # "simple" = y - c, "drawdown" = the reward below
    rw_account: float = 1.0         # reward for the account's own gain over the trade (0 = off)
    rw_short: bool = True           # actions: long, cash, short; False = long or cash only
    rw_short_rule: bool = True      # short only when price action is a downtrend, momentum is down and volatility
                                    # is high, and no long is good enough (chosen on 2003-2017); False = learned shorts
    rg_split: bool = False          # train per market regime (regime.py): each state learns separately in each regime,
    rg_prior_days: float = 300.0    # starting from the state's shared value, counted as this many days (0 = full split)
    rg_ma: int = 50                 # days of the average that separates small up, sideways and small down
    rg_slope: int = 10              # days over which that average must rise or fall
    rw_trend: bool = True           # big-trend policy: in a big uptrend stay long instead of cash (chosen on 2003-2017)
    rw_trend_near: float = 0.05     # big uptrend = within 5% of the 1-year high, and price action is not a downtrend
    rw_bear_short: bool = True      # in a big downtrend the short rule comes before a long (chosen on 2003-2017)
    rk_bear_long: float = 0.5       # share of the normal size for a long in a big downtrend, while the price is
    rk_bear_ma: int = 50            # also below its rk_bear_ma-day average (chosen on 2003-2017); 1.0 = normal size
    rw_bear_drop: float = 0.15      # big downtrend = at least 15% below the 1-year high ...
    rw_bear_days: int = 40          # ... and that high is at least 40 trading days old, so quick dips do not count
    rw_short_vol: float = 0.5       # "high" = volatility above this share of the last ~3 years
    rw_short_exit: bool = True      # close a short, and open no new one, on a buy signal from price action
    rw_short_z: float = 2.0         # learned shorts only: confidence needed; a long needs rl_confidence_z = 1
    rw_long_h: int = 3              # days a long is held after its last signal (it is still learned from h = 5 day results)
    rw_confidence_hold: bool = False # hold by confidence, and add to a smaller big-trend position (chosen on 2003-2017)
    rw_high_z: float = 2.5          # high confidence = learned value at least this many standard errors above 0 ...
    rw_high_h: int = 10             # ... and such a long is held this many days; other learned longs rw_long_h days
    rw_trend_h: int = 2             # days a long is kept after the big uptrend ends
    rk_trend_size: float = 0.5      # share of the normal size while only the big uptrend says long
    rw_short_h: int = 2             # days a short is held, kept below rw_long_h; shorts are rare, so it matters little
    rw_drawdown: float = 0.5        # punishment per unit of position drawdown above normal
    rw_drawdown_normal: float = 0.7  # drawdown of an ordinary 5-day trade
    rw_tp: float = 1.0              # take-profit level
    rw_sl: float = 1.0              # stop-loss level
    rw_tp_bonus: float = 0.2        # extra reward when TP is reached
    rw_sl_penalty: float = 0.1      # small punishment when SL is reached

    # ---- portfolio drawdown -> position size (src/risk_policy.py)
    rk_portfolio: bool = True       # shrink positions as the account falls below its peak
    rk_max_drawdown: float = 0.25   # drawdown at which the size reaches zero (0.20 = smaller positions, less drawdown)
    rk_fraction: float = 0.05       # an ordinary trade's drawdown may use 5% of what is left (1% of equity at the peak), times rk_leverage
    rk_leverage: float = 2.0        # multiplies every position (chosen on 2003-2017 together with rw_long_h)
    rk_max_size: float = 1.0        # largest position, in x equity; 1 = never borrow, which did better than 1.5 or 2
    rk_score_sizing: bool = False   # bigger positions for high-scoring signals (risk_policy.score_multiplier)
    rk_score_low: float = 0.5       # size multiplier of the weakest signal so far ...
    rk_score_high: float = 1.5      # ... and of the strongest
    rk_borrow_spread: float = 0.015  # yearly interest above the T-bill rate on money borrowed for long positions
    rw_peak_window: int = 252       # the peak is the highest equity of the last year
    rk_resize_band: float = 0.10    # ignore size changes up to 10%
    rk_lot: float = 0.10            # lot policy: positions are whole lots of this share of the account, and change only
                                    # when the number of lots changes; 0 = exact size with rk_resize_band
    pb_positions: int = 0           # multi-position model (position_book.py): the full size is split over this many
                                    # positions, one per daily signal; 0 = one position, see multi_position()
    pb_early_exit: bool = True      # close positions early when price action turns against them

    # ---- signal-selection model (src/signal_selector.py), chosen on 2003-2017, see signal_selection()
    sg_select: bool = False         # simple algorithms make the signals; the agent selects one and sets its size
    sg_pa_days: float = 200.0       # an algorithm's record is adjusted by its results under today's price action and
                                    # momentum; the general record counts as this many days (0 = no adjustment)
    sg_momentum: bool = True        # False = price action without momentum
    sg_memory_days: float = 100.0   # then the same by what the memory model says today: up, down or nothing (0 = off)
    sg_risk: float = 0.3            # punishment for the drawdown that usually follows the signal: higher = smaller sizes
    sg_short_size: float = 0.5      # size of the short rule's positions; dropped when its record is clearly bad

    # ---- non-AI baselines
    trend_ma: int = 200             # trend rule: long above the 200-day average, else cash
    mr_entry_z: float = 1.0         # mean-reversion rule: trade when |Bollinger z20| >= this
    grid_center: int = 20           # grid trading: grid centred on the 20-day average ...
    grid_step_sigma: float = 1.0    # ... one level = 1 daily σ of price ...
    grid_levels: int = 4            # ... full position after 4 levels

    @property
    def retraction(self) -> bool:
        return self.retract_remove or self.retract_merge or self.retract_age


# $10,000 account trading Micro E-mini Nasdaq-100 futures (MNQ): $2 per index point
FUTURES_SPEC = {"contract": "Micro E-mini Nasdaq-100 (MNQ, $2 x index)", "mult": 2.0, "tick": 0.25}
# One real QQQ share. $0.03 per share per side covers commission and slippage (an estimate).
QQQ_SPEC = {"contract": "QQQ share", "mult": 1.0, "tick": 0.0, "commission": 0.03}
START_CAPITAL = 10_000.0
MARGIN_RATE = 0.06           # initial margin ≈ 6% of contract value
MAX_SINGLE_LEVERAGE = 5.0    # one contract allowed only if its value ≤ 5 × equity
COMMISSION_PER_SIDE = 1.25   # $ per contract per side
SLIPPAGE_TICKS = 1           # ticks lost per contract per side
