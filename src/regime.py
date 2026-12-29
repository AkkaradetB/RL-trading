"""Market regime of each day, from closing prices known at that close:
big up, small up, sideways, small down or big down."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .price_action import big_downtrend, near_high

REGIMES = ("big up", "small up", "sideways", "small down", "big down")


def market_regime(close: pd.Series, cfg: Config) -> np.ndarray:
    """big down: big_downtrend() (far below an old 1-year high). big up: near the 1-year high with a rising
    average. Otherwise the rg_ma-day average decides: price above it and rising = small up, price below it and
    falling = small down, anything else = sideways."""
    ma = close.rolling(cfg.rg_ma).mean()
    rising = (ma > ma.shift(cfg.rg_slope)).to_numpy()
    above = (close > ma).to_numpy()
    return np.select([big_downtrend(close, cfg), near_high(close, cfg) & rising, above & rising, ~above & ~rising],
                     ["big down", "big up", "small up", "small down"], "sideways")
