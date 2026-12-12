"""The ECHO experiment: does predicting a return (or a rank) instead of yes/no
help, and do industry-peer features help? The rules are written in PLAN.md
BEFORE any result was seen; this file just applies them.

Five models (see models.py): gbm is the control, the other four are the
variants. Two tracks, because "pick better" and "trade smarter" differ:

  selection  every model picks exactly top_n stocks every period, equal
             money, never skips. The main test.
  trading    a model may skip when nothing clears its bar; each position is
             capped at 1/top_n of the money and the rest stays in cash.

Four comparisons are decided in advance (COMPARISONS). Each is judged by the
average per-period return difference with a paired moving-block bootstrap
interval (see block_bootstrap_ci), widened for four comparisons. Only the
primary style (weekly-swing) gets a verdict; the others are exploratory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd

from . import backtest, model, models
from .features import TARGET_RET

EXPERIMENT = ("gbm", "gbm_r", "gbm_rank", "gbm_r_peer", "gbm_rank_peer")
COMPARISONS = (
    ("gbm_r", "gbm", "Does predicting the size of the return help?"),
    ("gbm_rank", "gbm", "Does predicting the rank help?"),
    ("gbm_r_peer", "gbm_r", "Do peer features help the return model?"),
    ("gbm_rank_peer", "gbm_rank", "Do peer features help the rank model?"),
)
PRIMARY_STYLE = "weekly-swing"
BLOCK = 4            # periods per resampled block (a month of weeks)
N_BOOT = 5000
ALPHA = 0.05 / len(COMPARISONS)   # Bonferroni: 4 comparisons share one 5% risk
PER_YEAR = {True: 52, False: 252}


def gate(name: str, settings: dict) -> float | None:
    """The bar a model must clear to trade (trading track). None = no natural bar."""
    if name == "gbm":
        return settings["min_prob"]          # predicted chance of beating cost
    if name in ("gbm_r", "gbm_r_peer"):
        return settings["cost"]              # predicted return must beat the cost
    return None                              # rank models have no such bar


def block_bootstrap_ci(diff, block: int = BLOCK, n_boot: int = N_BOOT,
                       alpha: float = ALPHA, seed: int = 0) -> tuple[float, float]:
    """Interval for the MEAN of a series of paired differences.

    Returns drift one at a time are not independent (a good month tends to be
    followed by more of the same), so we resample runs of `block` periods
    instead of single periods, which keeps that clumping. Resample many times;
    the middle (1 - alpha) of the resulting means is the interval.
    """
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2 * block:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def verdict(diff) -> str:
    """The pre-declared rule. PASS: the whole interval is above 0 AND the
    average difference is positive in both halves of the test period.
    WORSE: the whole interval is below 0. Otherwise: can't tell."""
    d = pd.Series(diff).dropna().to_numpy()
    lo, hi = block_bootstrap_ci(d)
    if np.isnan(lo):
        return "can't tell"
    half = len(d) // 2
    if lo > 0 and d[:half].mean() > 0 and d[half:].mean() > 0:
        return "pass"
    if hi < 0:
        return "worse"
    return "can't tell"


def turnover(preds: pd.DataFrame, top_n: int, bar: float | None, weekly: bool) -> float:
    """Average share of the top_n slots replaced from one period to the next."""
    p = preds.dropna(subset=[TARGET_RET])
    dates = p.index.get_level_values("Date")
    if weekly:
        p = p[dates.isin(backtest.weekly_signal_dates(dates.unique()))]
    prev, changed = None, []
    for _, day in p.groupby(level="Date"):
        pool = day if bar is None else day[day["prob"] >= bar]
        cur = set(pool.nlargest(top_n, "prob").index.get_level_values("ticker"))
        if prev is not None:
            changed.append(len(cur - prev) / top_n)
        prev = cur
    return float(np.mean(changed)) if changed else float("nan")


def _r(x, n=4):
    return None if x is None or pd.isna(x) else round(float(x), n)


def _track(preds, style, settings, bar) -> tuple[dict, pd.Series, pd.Series]:
    ms, bs, table = backtest.run(preds, top_n=style.top_n, min_prob=bar, cost=settings["cost"],
                                 weekly=style.weekly, cap=True)
    period = table["model"]
    stats = {"mean_period_pct": _r(period.mean() * 100, 4), "total_pct": _r(ms["total_return_%"], 2),
             "trades": ms["trades"], "win_rate": _r(ms["win_rate"], 4),
             "avg_net_pct": _r(ms["avg_net_per_trade_%"], 4),
             "sharpe": _r(ms["sharpe"], 2), "max_dd_pct": _r(ms["max_drawdown_%"], 2),
             "turnover": _r(turnover(preds, style.top_n, bar, style.weekly), 3),
             "periods": int(len(period)), "periods_traded": ms["periods_traded"],
             "auc": _r(model.auc(preds))}
    return stats, period, table["baseline_all"]


def run(dataset_for: Callable[[int], pd.DataFrame], settings: dict,
        start_date: pd.Timestamp | None = None, step_days: int | None = None,
        progress: bool = True) -> dict:
    styles = settings["styles"]
    step = step_days or settings["leaderboard_step_days"]
    preds = {}
    for hold in sorted({s.hold_days for s in styles.values()}):
        ds = dataset_for(hold)
        for name in EXPERIMENT:
            if progress:
                print(f"  walk-forward: {name:<14} hold {hold}d")
            preds[(name, hold)] = model.walk_forward(
                ds, min_train_days=settings["min_train_days"], step_days=step,
                hold_days=hold, model_name=name, start_date=start_date)

    out_styles = {}
    for style in styles.values():
        selection, trading, series = {}, {}, {}
        base = None
        for name in EXPERIMENT:
            p = preds[(name, style.hold_days)]
            stats, period, buy_all = _track(p, style, settings, None)
            selection[name], series[name] = stats, period
            if base is None:   # buying every stock equally, same days: the "no skill" yardstick
                base = {"mean_period_pct": _r(buy_all.mean() * 100, 4),
                        "total_pct": _r(((1 + buy_all).prod() - 1) * 100, 2)}
            bar = gate(name, settings)
            if bar is not None:
                trading[name] = _track(p, style, settings, bar)[0]
                trading[name]["bar"] = _r(bar, 4)
        comps = []
        for a, b, question in COMPARISONS:
            diff = (series[a] - series[b]).dropna()
            lo, hi = block_bootstrap_ci(diff)
            half = len(diff) // 2
            c = {"a": a, "b": b, "question": question, "periods": int(len(diff)),
                 "mean_diff_pct": _r(diff.mean() * 100, 4),
                 "ci_lo_pct": _r(lo * 100, 4), "ci_hi_pct": _r(hi * 100, 4),
                 "first_half_pct": _r(diff.iloc[:half].mean() * 100, 4),
                 "second_half_pct": _r(diff.iloc[half:].mean() * 100, 4)}
            c["verdict"] = verdict(diff) if style.name == PRIMARY_STYLE else "exploratory"
            comps.append(c)
        dates = series["gbm"].index
        # Growth of $1 on the selection track, for the site's main chart. Drawing
        # only; no rule or verdict depends on it.
        curves = {"dates": [str(x.date()) for x in dates],
                  "series": {n: [_r(v) for v in (1 + series[n]).cumprod().reindex(dates).ffill()]
                             for n in EXPERIMENT}}
        out_styles[style.name] = {
            "description": style.describe(), "primary": style.name == PRIMARY_STYLE,
            "start": str(dates[0].date()), "end": str(dates[-1].date()),
            "buy_all": base, "selection": selection, "trading": trading, "comparisons": comps,
            "curves": curves}
    return {"generated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
            "primary_style": PRIMARY_STYLE, "ci_level_pct": round((1 - ALPHA) * 100, 2),
            "block_periods": BLOCK, "cost_pct": settings["cost"] * 100,
            "models": {n: models.DESCRIPTIONS.get(n, "Gradient-boosted trees (control)") for n in EXPERIMENT},
            "comparisons": [{"a": a, "b": b, "question": q} for a, b, q in COMPARISONS],
            "styles": out_styles}


def print_table(result: dict):
    for style, st in result["styles"].items():
        tag = "PRIMARY" if st["primary"] else "exploratory"
        print(f"\n== {style} ({tag}): {st['description']}  ({st['start']} to {st['end']})")
        print(f"   buy-all baseline: {st['buy_all']['mean_period_pct']}% per period")
        sel = pd.DataFrame(st["selection"]).T[["mean_period_pct", "total_pct", "sharpe", "max_dd_pct", "turnover", "auc"]]
        print("   Selection track (always top picks, equal weight):")
        print(sel.to_string())
        if st["trading"]:
            tr = pd.DataFrame(st["trading"]).T[["bar", "periods_traded", "mean_period_pct", "total_pct", "sharpe", "max_dd_pct"]]
            print("   Trading track (may skip, 20% cap, rest cash):")
            print(tr.to_string())
        for c in st["comparisons"]:
            print(f"   {c['a']} vs {c['b']}: {c['mean_diff_pct']:+.4f}%/period "
                  f"[{c['ci_lo_pct']:+.4f}, {c['ci_hi_pct']:+.4f}]  -> {c['verdict']}")
