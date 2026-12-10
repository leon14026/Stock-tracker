"""Leaderboard: every model x every trading style, tested the same way.

Predictions depend only on the model and the holding period, so each pair is
trained once and then replayed under each style that shares its holding
period. Results go to reports/leaderboard.json (dev period) or
reports/final_test.json (the locked holdout, run once).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

from . import backtest, model, models
from .config import ROOT

REPORTS = ROOT / "reports"


def _r(x, n=4):
    return None if x is None or pd.isna(x) else round(float(x), n)


def leaderboard(dataset_for: Callable[[int], pd.DataFrame], market: pd.DataFrame,
                settings: dict, start_date: pd.Timestamp | None = None,
                step_days: int | None = None, progress: bool = True) -> dict:
    styles = settings["styles"]
    step = step_days or settings["leaderboard_step_days"]
    preds: dict[tuple[str, int], pd.DataFrame] = {}
    for hold in sorted({s.hold_days for s in styles.values()}):
        ds = dataset_for(hold)
        for name in settings["models"]:
            if progress:
                print(f"  walk-forward: {name:<9} hold {hold}d")
            preds[(name, hold)] = model.walk_forward(
                ds, min_train_days=settings["min_train_days"], step_days=step,
                hold_days=hold, model_name=name, start_date=start_date)

    rows, baselines, curves = [], {}, {}
    for style in styles.values():
        series = {}
        for name in settings["models"]:
            p = preds[(name, style.hold_days)]
            ms, bs, table = backtest.run(p, top_n=style.top_n, min_prob=settings["min_prob"],
                                         cost=settings["cost"], weekly=style.weekly)
            rows.append({"style": style.name, "model": name,
                         "description": models.DESCRIPTIONS[name],
                         "trades": ms["trades"], "win_rate": _r(ms["win_rate"]),
                         "avg_net_pct": _r(ms["avg_net_per_trade_%"]),
                         "total_pct": _r(ms["total_return_%"], 2),
                         "sharpe": _r(ms["sharpe"], 2),
                         "max_dd_pct": _r(ms["max_drawdown_%"], 2),
                         "auc": _r(model.auc(p)),
                         "edge_vs_buy_all": _r(ms["avg_net_per_trade_%"] - bs["avg_net_per_trade_%"])})
            series[name] = (1 + table["model"]).cumprod()
            base_stats, base_curve = bs, (1 + table["baseline_all"]).cumprod()
        dates = base_curve.index
        xiu = backtest.buy_and_hold(market, dates)
        baselines[style.name] = {
            "description": style.describe(),
            "start": str(dates[0].date()), "end": str(dates[-1].date()),
            "buy_all_avg_net_pct": _r(base_stats["avg_net_per_trade_%"]),
            "buy_all_total_pct": _r(base_stats["total_return_%"], 2),
            "xiu_total_pct": _r((xiu.iloc[-1] - 1) * 100, 2),
        }
        curves[style.name] = {
            "dates": [str(x.date()) for x in dates],
            "series": {**{k: [_r(v) for v in s.reindex(dates).ffill()] for k, s in series.items()},
                       "buy-all": [_r(v) for v in base_curve],
                       "XIU (hold)": [_r(v) for v in xiu]},
        }
    return {"generated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
            "cost_pct": settings["cost"] * 100, "rows": rows,
            "baselines": baselines, "curves": curves}


def save(result: dict, name: str):
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / name
    path.write_text(json.dumps(result))
    return path


def print_table(result: dict):
    df = pd.DataFrame(result["rows"])
    for style, base in result["baselines"].items():
        sub = df[df["style"] == style].set_index("model")[
            ["trades", "win_rate", "avg_net_pct", "edge_vs_buy_all", "total_pct", "max_dd_pct", "auc"]]
        print(f"\n== {style}: {base['description']}  ({base['start']} to {base['end']})")
        print(sub.sort_values("avg_net_pct", ascending=False).to_string())
        print(f"   buy-all: {base['buy_all_avg_net_pct']}%/trade, total {base['buy_all_total_pct']}%"
              f"  |  just holding XIU: {base['xiu_total_pct']}%")
