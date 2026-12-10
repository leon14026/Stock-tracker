"""Fake price data for tests and the offline demo.

Two worlds:
  signal=0   pure random walk. NO model should beat the baseline here. If one
             does, the code is leaking future data.
  signal>0   we plant a pattern: stocks that fell today tend to rise tomorrow
             (mean reversion). A working model should find it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_bars(n_tickers: int = 12, n_days: int = 900, signal: float = 0.0,
              seed: int = 0) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    mkt = rng.normal(0.0003, 0.008, n_days)
    bars = {}
    for i in range(n_tickers):
        vol = rng.uniform(0.01, 0.025)
        gap = rng.normal(0, vol * 0.3, n_days)
        oc = np.empty(n_days)
        oc[0] = rng.normal(0, vol)
        for t in range(1, n_days):
            # planted edge: tomorrow's open-to-close leans against today's move
            oc[t] = 0.6 * mkt[t] + rng.normal(0, vol) - signal * oc[t - 1]
        close = np.empty(n_days)
        open_ = np.empty(n_days)
        prev = 50.0 + 10 * i
        for t in range(n_days):
            open_[t] = prev * (1 + gap[t])
            close[t] = open_[t] * (1 + oc[t])
            prev = close[t]
        wiggle = np.abs(rng.normal(0, vol * 0.5, n_days))
        high = np.maximum(open_, close) * (1 + wiggle)
        low = np.minimum(open_, close) * (1 - wiggle)
        volume = rng.lognormal(13, 0.4, n_days).round()
        bars[f"SYN{i:02d}.TO"] = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
            index=pd.Index(dates, name="Date"))
    m_close = 30 * np.cumprod(1 + mkt)
    market = pd.DataFrame({"Open": m_close, "High": m_close, "Low": m_close,
                           "Close": m_close, "Volume": 1e6}, index=pd.Index(dates, name="Date"))
    return bars, market
