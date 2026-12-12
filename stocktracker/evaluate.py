"""Leaderboard: every model x every trading style, tested the same way.

Predictions depend only on the model and the holding period, so each pair is
trained once and then replayed under each style that shares its holding
period. Results go to reports/leaderboard.json (dev period) or
reports/final_test.json (the locked holdout, run once).

Pretrained open-source models (kronos, chronos) are scored only on the days
their forecasts have been computed so far ("coverage"), against buying every
stock on those same days.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

from . import backtest, fingerprint, foundation, model, models, trackers
from .config import ROOT

REPORTS = ROOT / "reports"


def _r(x, n=4):
    return None if x is None or pd.isna(x) else round(float(x), n)


def model_names(settings: dict) -> list[str]:
    return (list(settings["models"]) + list(settings.get("foundation_models", []))
            + list(settings.get("news_models", [])))


def runs_in(name: str, style) -> bool:
    """News models refresh weekly, so they only trade the weekly styles."""
    return name not in models.NEWS_MODELS or style.weekly


def _covered(name: str, index: pd.Index, hold: int):
    if name in models.FOUNDATION_MODELS:
        return index.isin(foundation.load_cache(name).index)
    return models.make(name, hold_days=hold).covered(index)


def leaderboard(dataset_for: Callable[[int], pd.DataFrame], market: pd.DataFrame,
                settings: dict, start_date: pd.Timestamp | None = None,
                step_days: int | None = None, progress: bool = True) -> dict:
    styles = settings["styles"]
    step = step_days or settings["leaderboard_step_days"]
    preds: dict[tuple[str, int], pd.DataFrame] = {}
    coverage: dict[tuple[str, int], float] = {}
    twins: dict[tuple[str, int], pd.DataFrame] = {}
    prints: dict = {"env": fingerprint.env(), "market": fingerprint.frame(market),
                    "market_rounded": fingerprint.frame(market, 6), "dataset": {}, "preds": {}}
    for hold in sorted({s.hold_days for s in styles.values()}):
        ds = dataset_for(hold)
        prints["dataset"][str(hold)] = {"exact": fingerprint.frame(ds), "rounded6": fingerprint.frame(ds, 6)}
        for name in model_names(settings):
            if progress:
                print(f"  walk-forward: {name:<9} hold {hold}d")
            p = model.walk_forward(ds, min_train_days=settings["min_train_days"], step_days=step,
                                   hold_days=hold, model_name=name, start_date=start_date)
            if name in models.COVERAGE_MODELS:
                full = len(p)
                p = p[_covered(name, p.index, hold)]
                if p.empty:
                    continue
                coverage[(name, hold)] = len(p) / full
            preds[(name, hold)] = p
            prints["preds"][f"{name}|{hold}"] = fingerprint.preds(p)
            if name in models.NEWS_MODELS:
                # Same base model, same training rows, no news.
                tw = model.walk_forward(ds, min_train_days=settings["min_train_days"], step_days=step,
                                        hold_days=hold, model_name=f"{name}_twin", start_date=start_date)
                twins[(name, hold)] = tw[tw.index.isin(p.index)]

    names = [n for n in model_names(settings) if any(k[0] == n for k in preds)]
    rows, baselines, curves = [], {}, {}
    for style in styles.values():
        series, base_stats, base_curve = {}, None, None
        for name in names:
            key = (name, style.hold_days)
            if key not in preds or not runs_in(name, style):
                continue
            ms, bs, table = backtest.run(preds[key], top_n=style.top_n, min_prob=settings["min_prob"],
                                         cost=settings["cost"], weekly=style.weekly)
            rows.append({"style": style.name, "model": name,
                         "description": models.DESCRIPTIONS[name],
                         "coverage": _r(coverage.get(key, 1.0), 3),
                         "trades": ms["trades"], "win_rate": _r(ms["win_rate"]),
                         "avg_net_pct": _r(ms["avg_net_per_trade_%"]),
                         "total_pct": _r(ms["total_return_%"], 2),
                         "sharpe": _r(ms["sharpe"], 2),
                         "max_dd_pct": _r(ms["max_drawdown_%"], 2),
                         "auc": _r(model.auc(preds[key])),
                         "edge_vs_buy_all": _r(ms["avg_net_per_trade_%"] - bs["avg_net_per_trade_%"])})
            if name in models.NEWS_MODELS:
                rows[-1].update(_no_news_twin(twins, name, key, style, settings))
            series[name] = (1 + table["model"]).cumprod()
            if base_stats is None and name not in models.COVERAGE_MODELS:
                base_stats, base_curve = bs, (1 + table["baseline_all"]).cumprod()
        dates = base_curve.index
        xiu = backtest.buy_and_hold(market, dates)
        extra = {}
        tracker_totals = {}
        for ticker in settings.get("trackers", {}):
            c = trackers.curve(ticker, dates)
            if c is not None:
                extra[f"{ticker} (hold)"] = c
                tracker_totals[ticker] = _r((c.dropna().iloc[-1] - 1) * 100, 2)
        baselines[style.name] = {
            "description": style.describe(),
            "start": str(dates[0].date()), "end": str(dates[-1].date()),
            "buy_all_avg_net_pct": _r(base_stats["avg_net_per_trade_%"]),
            "buy_all_total_pct": _r(base_stats["total_return_%"], 2),
            "xiu_total_pct": _r((xiu.iloc[-1] - 1) * 100, 2),
            "trackers_total_pct": tracker_totals,
        }
        curves[style.name] = {
            "dates": [str(x.date()) for x in dates],
            "series": {**{k: [_r(v) for v in s.reindex(dates).ffill()] for k, s in series.items()},
                       "buy-all": [_r(v) for v in base_curve],
                       "XIU (hold)": [_r(v) for v in xiu],
                       **{k: [_r(v) for v in c] for k, c in extra.items()}},
        }
    return {"generated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
            "cost_pct": settings["cost"] * 100, "rows": rows,
            "baselines": baselines, "curves": curves, "fingerprint": prints}


def _no_news_twin(twins, name, key, style, settings) -> dict:
    """The key HN test: the same base model WITHOUT news, trained on the very
    same rows and scored on the very same days. If HN doesn't beat its twin,
    the news adds nothing."""
    from .news import base_model
    tp = twins.get(key)
    if tp is None or tp.empty:
        return {}
    ms, _, _ = backtest.run(tp, top_n=style.top_n, min_prob=settings["min_prob"],
                            cost=settings["cost"], weekly=style.weekly)
    return {"twin": base_model(), "twin_avg_net_pct": _r(ms["avg_net_per_trade_%"]),
            "twin_total_pct": _r(ms["total_return_%"], 2), "twin_auc": _r(model.auc(tp))}


def save(result: dict, name: str):
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / name
    path.write_text(json.dumps(result))
    return path


def print_table(result: dict):
    df = pd.DataFrame(result["rows"])
    for style, base in result["baselines"].items():
        sub = df[df["style"] == style].set_index("model")[
            ["coverage", "trades", "win_rate", "avg_net_pct", "edge_vs_buy_all", "total_pct",
             "max_dd_pct", "auc"]]
        print(f"\n== {style}: {base['description']}  ({base['start']} to {base['end']})")
        print(sub.sort_values("avg_net_pct", ascending=False).to_string())
        extra = "".join(f" | {k}: {v}%" for k, v in base.get("trackers_total_pct", {}).items())
        print(f"   buy-all: {base['buy_all_avg_net_pct']}%/trade, total {base['buy_all_total_pct']}%"
              f"  |  just holding XIU: {base['xiu_total_pct']}%{extra}")
