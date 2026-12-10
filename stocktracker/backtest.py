"""Backtest: replay history as if you had followed the model every day.

Each day: take the model's top N stocks (above a minimum probability), buy
each at the next open with equal money, sell at that day's close, pay costs.
Then compare with a dumb baseline: buy EVERY stock in the universe at the open
and sell at the close. If the model can't beat the baseline after costs, it
has no edge, however clever it looks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import TARGET_RET


def _stats(daily: pd.Series, trades: pd.Series, cost: float) -> dict:
    equity = (1 + daily).cumprod()
    dd = equity / equity.cummax() - 1
    sd = daily.std()
    return {
        "days": int(len(daily)),
        "days_traded": int((daily != 0).sum()),
        "trades": int(len(trades)),
        "win_rate": float((trades > cost).mean()) if len(trades) else float("nan"),
        "avg_net_per_trade_%": float((trades - cost).mean() * 100) if len(trades) else float("nan"),
        "total_return_%": float((equity.iloc[-1] - 1) * 100) if len(equity) else 0.0,
        "sharpe": float(daily.mean() / sd * np.sqrt(252)) if sd and sd > 0 else float("nan"),
        "max_drawdown_%": float(dd.min() * 100) if len(dd) else 0.0,
    }


def run(preds: pd.DataFrame, top_n: int = 3, min_prob: float = 0.5,
        cost: float = 0.001) -> tuple[dict, dict, pd.DataFrame]:
    """Returns (model_stats, baseline_stats, daily_returns_table).

    cost is charged per round trip (buy + sell) on every position.
    """
    p = preds.dropna(subset=[TARGET_RET])
    daily_model, daily_base, picked = {}, {}, []
    for date, day in p.groupby(level="Date"):
        daily_base[date] = day[TARGET_RET].mean() - cost
        top = day[day["prob"] >= min_prob].nlargest(top_n, "prob")
        if len(top):
            daily_model[date] = top[TARGET_RET].mean() - cost
            picked.append(top[TARGET_RET])
        else:
            daily_model[date] = 0.0  # sit in cash
    dm, db = pd.Series(daily_model).sort_index(), pd.Series(daily_base).sort_index()
    trades = pd.concat(picked) if picked else pd.Series(dtype=float)
    base_trades = p[TARGET_RET]
    table = pd.DataFrame({"model": dm, "baseline_all": db})
    return _stats(dm, trades, cost), _stats(db, base_trades, cost), table


def format_report(model_stats: dict, base_stats: dict, auc_value: float) -> str:
    rows = [f"{'metric':<22}{'model':>12}{'buy-all':>12}"]
    for k in model_stats:
        a, b = model_stats[k], base_stats[k]
        fmt = (lambda x: f"{x:>12.0f}") if isinstance(a, int) else (lambda x: f"{x:>12.3f}")
        rows.append(f"{k:<22}{fmt(a)}{fmt(b)}")
    rows.append(f"{'AUC (0.5 = coin flip)':<22}{auc_value:>12.4f}")
    return "\n".join(rows)
