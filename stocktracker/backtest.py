"""Backtest: replay history as if you had followed the model.

Each signal day: take the model's top N stocks (above a minimum probability),
buy each at the next open with equal money, sell at the close hold_days
trading days later, pay costs. Then compare with a dumb baseline: buy EVERY
stock in the universe the same way. If the model can't beat the baseline
after costs, it has no edge, however clever it looks.

weekly=True  only trade once a week: decide after the last close of each
             week (usually Friday), enter at the next open (usually Monday).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import TARGET_RET


def weekly_signal_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar week (Friday, or Thursday if Friday
    is a holiday, and so on)."""
    s = pd.Series(dates, index=dates)
    return pd.DatetimeIndex(s.groupby(dates.to_period("W-FRI")).max().values)


def _stats(period: pd.Series, trades: pd.Series, cost: float, per_year: int) -> dict:
    equity = (1 + period).cumprod()
    dd = equity / equity.cummax() - 1
    sd = period.std()
    return {
        "periods": int(len(period)),
        "periods_traded": int((period != 0).sum()),
        "trades": int(len(trades)),
        "win_rate": float((trades > cost).mean()) if len(trades) else float("nan"),
        "avg_net_per_trade_%": float((trades - cost).mean() * 100) if len(trades) else float("nan"),
        "total_return_%": float((equity.iloc[-1] - 1) * 100) if len(equity) else 0.0,
        "sharpe": float(period.mean() / sd * np.sqrt(per_year)) if sd and sd > 0 else float("nan"),
        "max_drawdown_%": float(dd.min() * 100) if len(dd) else 0.0,
    }


def run(preds: pd.DataFrame, top_n: int = 3, min_prob: float | None = 0.5,
        cost: float = 0.001, weekly: bool = False,
        cap: bool = False) -> tuple[dict, dict, pd.DataFrame]:
    """Returns (model_stats, baseline_stats, per_period_returns_table).

    cost is charged per round trip (buy + sell) on every position.
    min_prob=None: no bar, always take the top N (the ECHO "selection" test).
    cap=True: every position is at most 1/top_n of the money, so a short list
    leaves the rest in cash instead of piling into fewer stocks.
    """
    p = preds.dropna(subset=[TARGET_RET])
    dates = p.index.get_level_values("Date")
    if weekly:
        p = p[dates.isin(weekly_signal_dates(dates.unique()))]
    per_year = 52 if weekly else 252

    model_ret, base_ret, picked, base_trades = {}, {}, [], []
    for date, day in p.groupby(level="Date"):
        base_ret[date] = day[TARGET_RET].mean() - cost
        base_trades.append(day[TARGET_RET])
        top = (day if min_prob is None else day[day["prob"] >= min_prob]).nlargest(top_n, "prob")
        if len(top):
            weight = 1 / top_n if cap else 1 / len(top)
            model_ret[date] = (top[TARGET_RET] - cost).sum() * weight
            picked.append(top[TARGET_RET])
        else:
            model_ret[date] = 0.0  # sit in cash
    dm, db = pd.Series(model_ret).sort_index(), pd.Series(base_ret).sort_index()
    trades = pd.concat(picked) if picked else pd.Series(dtype=float)
    table = pd.DataFrame({"model": dm, "baseline_all": db})
    return (_stats(dm, trades, cost, per_year),
            _stats(db, pd.concat(base_trades), cost, per_year), table)


def buy_and_hold(market: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """Equity curve of simply holding the XIU index fund (the TSX 60
    'tracker') over the same dates. Starts at 1.0."""
    close = market["Close"].reindex(dates, method="ffill")
    return close / close.iloc[0]


def format_report(model_stats: dict, base_stats: dict, auc_value: float) -> str:
    rows = [f"{'metric':<22}{'model':>12}{'buy-all':>12}"]
    for k in model_stats:
        a, b = model_stats[k], base_stats[k]
        fmt = (lambda x: f"{x:>12.0f}") if isinstance(a, int) else (lambda x: f"{x:>12.3f}")
        rows.append(f"{k:<22}{fmt(a)}{fmt(b)}")
    rows.append(f"{'AUC (0.5 = coin flip)':<22}{auc_value:>12.4f}")
    return "\n".join(rows)
