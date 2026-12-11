"""Open-source PRETRAINED forecasting models, used as-is ("zero-shot").

Unlike gbm/rf/logreg, nobody trains these on our TSX data. Their authors
trained them on huge public datasets and published the weights; we download
them and ask for a forecast from each stock's own recent price history.

  kronos   Kronos-small (NeoQuasar / Tsinghua, MIT licence). A "foundation
           model for the language of financial markets", pretrained on
           candlesticks from 45 exchanges. github.com/shiyu-coder/Kronos
  chronos  Chronos-Bolt-small (Amazon, Apache 2.0). A general time-series
           forecaster, not finance-specific. github.com/amazon-science/chronos-forecasting

Each forecast becomes a 0-1 score for "this trade beats its costs" and is
cached in reports/forecasts/<model>.csv.gz, so every (day, stock) is only
forecast once. The heavy work runs on GitHub Actions (it needs PyTorch and
the model downloads); everything else just reads the cache.

CONTAMINATION WARNING: these models were pretrained on public data that may
include the very years we backtest. Their backtest numbers can be flattered.
Only their live paper trades are a clean test.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import ROOT

CACHE_DIR = ROOT / "reports" / "forecasts"
VENDOR = ROOT / "vendor"
LOOKBACK = 256          # trading days of history given to each model
LOOKBACKS = {"kronos": 128}   # Kronos is autoregressive and slow on CPU: shorter history
HORIZON = 5             # forecast 5 days ahead (covers hold 1 and hold 5)
COST = 0.001

DESCRIPTIONS = {
    "kronos": "Kronos-small: open-source finance foundation model",
    "chronos": "Chronos-Bolt-small: Amazon's open-source forecaster",
}


# --------------------------------------------------------------------------
# Cache

def cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.csv.gz"


def load_cache(name: str) -> pd.DataFrame:
    """Index (Date, ticker); columns p1, p5 = scores for hold 1 / hold 5."""
    p = cache_path(name)
    if not p.exists():
        return pd.DataFrame(columns=["p1", "p5"],
                            index=pd.MultiIndex.from_tuples([], names=["Date", "ticker"]))
    df = pd.read_csv(p, parse_dates=["Date"])
    return df.set_index(["Date", "ticker"]).sort_index()


def save_cache(name: str, df: pd.DataFrame):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.round(4).reset_index().to_csv(cache_path(name), index=False)


class CachedForecast:
    """Looks like a scikit-learn classifier, but reads the forecast cache.
    'Training' does nothing: these models never see our labels."""

    def __init__(self, name: str, hold_days: int):
        self.name, self.col = name, f"p{hold_days}"
        self.cache = load_cache(name)

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        from .model import require_date_index
        require_date_index(X.index, f"{self.name} forecasts")
        # no forecast for a row = 0, i.e. never picked (sits out), not "strong down"
        s = self.cache[self.col].reindex(X.index).fillna(0.0).to_numpy(dtype=float)
        return np.column_stack([1 - s, s])

    def covered(self, index: pd.Index) -> np.ndarray:
        from .model import require_date_index
        require_date_index(index, f"{self.name} forecasts")
        return index.isin(self.cache.index)


# --------------------------------------------------------------------------
# Turning forecasts into 0-1 scores

def prob_from_quantiles(levels, values, threshold) -> float:
    """P(price > threshold) from a forecast's quantiles (e.g. the 10th, 20th
    ... 90th percentile prices). Linear between quantiles, capped 0.05-0.95."""
    v = np.maximum.accumulate(np.asarray(values, dtype=float))
    lv = np.asarray(levels, dtype=float)
    if threshold <= v[0]:
        return 0.95
    if threshold >= v[-1]:
        return 0.05
    i = int(np.searchsorted(v, threshold)) - 1
    span = v[i + 1] - v[i]
    level = lv[i] + (lv[i + 1] - lv[i]) * ((threshold - v[i]) / span if span > 0 else 0.5)
    return float(np.clip(1 - level, 0.05, 0.95))


def prob_from_expected(exp_ret: float, daily_vol: float, h: int) -> float:
    """Score from a single expected return: how many 'typical moves' above
    costs it is, squashed into 0-1 (0.5 = expected to just cover costs)."""
    scale = max(daily_vol, 1e-4) * math.sqrt(h)
    return float(1 / (1 + math.exp(-3 * (exp_ret - COST) / scale)))


# --------------------------------------------------------------------------
# The models

def _chronos() -> Callable:
    import torch
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu")
    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def run(hist: dict[str, pd.DataFrame]) -> dict[str, tuple[float, float]]:
        names = list(hist)
        ctx = [torch.tensor(hist[t]["Close"].to_numpy(), dtype=torch.float32) for t in names]
        q, _ = pipe.predict_quantiles(ctx, prediction_length=HORIZON, quantile_levels=levels)
        q = q.numpy()
        out = {}
        for i, t in enumerate(names):
            last = float(hist[t]["Close"].iloc[-1])
            thr = last * (1 + COST)
            out[t] = (prob_from_quantiles(levels, q[i, 0], thr),
                      prob_from_quantiles(levels, q[i, HORIZON - 1], thr))
        return out

    return run


def _kronos() -> Callable:
    sys.path.insert(0, str(VENDOR / "Kronos"))
    from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore

    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    mdl = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    predictor = KronosPredictor(mdl, tok, device="cpu", max_context=512)

    def run(hist: dict[str, pd.DataFrame]) -> dict[str, tuple[float, float]]:
        names = list(hist)
        dfs = [hist[t][["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower)
               .reset_index(drop=True) for t in names]
        xts = [pd.Series(hist[t].index) for t in names]
        yts = [pd.Series(pd.bdate_range(hist[t].index[-1] + pd.offsets.BDay(1), periods=HORIZON))
               for t in names]
        preds = predictor.predict_batch(dfs, xts, yts, pred_len=HORIZON, T=1.0, top_p=0.9,
                                        sample_count=1, verbose=False)
        out = {}
        for t, p in zip(names, preds):
            close = hist[t]["Close"]
            last = float(close.iloc[-1])
            vol = float(close.pct_change().tail(20).std())
            c = p["close"].to_numpy()
            out[t] = (prob_from_expected(c[0] / last - 1, vol, 1),
                      prob_from_expected(c[HORIZON - 1] / last - 1, vol, HORIZON))
        return out

    return run


LOADERS = {"kronos": _kronos, "chronos": _chronos}


# --------------------------------------------------------------------------
# Running forecasts incrementally

def priority(dates: pd.DatetimeIndex, done: set) -> list[pd.Timestamp]:
    """Order missing dates: the latest 10 days first (live paper trading),
    then every week's last trading day (weekly styles), newest first, then
    all remaining days, newest first."""
    from .backtest import weekly_signal_dates

    todo = [d for d in dates if d not in done]
    latest = sorted(todo, reverse=True)[:10]
    weekly = set(weekly_signal_dates(dates))
    rest = sorted(set(todo) - set(latest), reverse=True)
    return latest + [d for d in rest if d in weekly] + [d for d in rest if d not in weekly]


def update(name: str, bars: dict[str, pd.DataFrame], start: pd.Timestamp,
           budget_s: float = 1500, runner: Callable | None = None, log=print) -> int:
    """Forecast every (date >= start, stock) not yet cached, until the time
    budget runs out. Returns the number of dates added. Safe to rerun."""
    cache = load_cache(name)
    done = set(cache.index.get_level_values("Date").unique())
    all_dates = sorted(set().union(*[set(b.index) for b in bars.values()]))
    dates = pd.DatetimeIndex([d for d in all_dates if d >= start])
    todo = priority(dates, done)
    if not todo:
        log(f"{name}: cache complete ({len(done)} days)")
        return 0
    runner = runner or LOADERS[name]()
    lookback = LOOKBACKS.get(name, LOOKBACK)
    t0, rows, n = time.time(), [], 0
    for d in todo:
        hist = {}
        for t, b in bars.items():
            h = b.loc[:d].tail(lookback)
            if len(h) == lookback and h.index[-1] == d and not h.isna().any().any():
                hist[t] = h
        if hist:
            for t, (p1, p5) in runner(hist).items():
                rows.append({"Date": d, "ticker": t, "p1": p1, "p5": p5})
        n += 1
        if time.time() - t0 > budget_s:
            break
        if n % 50 == 0:
            log(f"{name}: {n}/{len(todo)} days forecast")
    if rows:
        new = pd.DataFrame(rows).set_index(["Date", "ticker"])
        save_cache(name, pd.concat([cache, new]) if len(cache) else new)
    log(f"{name}: added {n} days ({len(todo) - n} still to backfill)")
    return n
