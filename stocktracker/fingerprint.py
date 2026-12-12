"""Short fingerprints (hashes) of what a run actually computed.

Two runs of the same code on the same data should give identical numbers. When
they don't, these tell us where the difference starts: the price data, the
features built from it, or a model's predictions. A hash is a short code that
changes completely if any input value changes at all. Compare the fingerprints
in reports/leaderboard.json from two runs to see where they first differ.
"""

from __future__ import annotations

import hashlib
import os
import platform
import sys

import numpy as np
import pandas as pd


def _md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()[:10]


def frame(df: pd.DataFrame, decimals: int | None = None) -> str:
    """Hash of every value (and the index). `decimals` rounds first, so tiny
    float noise (say 1e-9) is ignored."""
    v = df.copy()
    if decimals is not None:
        v = v.round(decimals)
    return _md5(pd.util.hash_pandas_object(v, index=True).to_numpy().tobytes())


def preds(p: pd.DataFrame) -> str:
    return frame(p[["prob"]], decimals=9)


def env() -> dict:
    out = {"python": sys.version.split()[0], "machine": platform.machine(),
           "cpus": os.cpu_count(), "omp_threads": os.environ.get("OMP_NUM_THREADS")}
    for mod in ("numpy", "pandas", "sklearn", "yfinance"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


# Used by `compare`; the result lands in reports/leaderboard.json under fingerprint.tickers.
def tickers(bars: dict, market: pd.DataFrame, before: pd.Timestamp) -> dict:
    """Per stock, over the dates before the locked holdout: how many rows, and
    hashes of the prices at different roundings. If the cent-rounded closes
    agree but the 6-decimal ones don't, only adjustment arithmetic moved; if
    the cent-rounded ones differ, Yahoo changed a price. `ret8` hashes daily
    returns (unaffected by a uniform rescale); `vol` hashes volumes."""
    out = {}
    for t, df in {"XIU.TO": market, **bars}.items():
        d = df[df.index < before]
        out[t] = {"rows": int(len(d)), "first": str(d.index[0].date()), "last": str(d.index[-1].date()),
                  "close2": frame(d[["Close"]], 2), "close6": frame(d[["Close"]], 6),
                  "ohlc6": frame(d[["Open", "High", "Low", "Close"]], 6),
                  "ret8": frame(d[["Close"]].pct_change(), 8), "vol": frame(d[["Volume"]])}
    return out
