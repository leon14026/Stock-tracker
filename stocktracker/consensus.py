"""ECHO Consensus v1: one predefined combination. Experimental, not a promotion.

The rule was fixed before this account was measured:

  * ECHO-R seed 0, ECHO-Rank seed 0, and the reversal rule.
  * On each day, keep only names scored by all three.
  * Turn each model's score into a percentile rank within that day's names.
  * Average the three percentiles with equal weight. No other weights are tried.
  * Buy the top five. A tie goes to the earlier ticker. There is no score gate.
  * Same funded account as the other comparisons: skip an overlapping entry,
    charge one round trip on the entry notional, leave empty slots in cash.

It reads scores that were already saved. It does not train, and it does not
open the locked holdout.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import replay, study
from .features import TARGET, TARGET_RET

COMPONENTS = ("gbm_r", "gbm_rank", "reversal")
WEIGHT = 1.0 / len(COMPONENTS)
TOP_N = 5
COSTS = (0.001, 0.002, 0.003)
PRIMARY_COST = 0.001
OUT = study.OUT.parent / "consensus"


def percentile_ranks(frame: pd.DataFrame) -> pd.Series:
    """High score, high rank. 1 is the best name that day."""
    return frame.groupby(level="Date")["prob"].rank(pct=True, method="average")


def combine(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Equal-weight average of the three percentile ranks on the shared names."""
    missing = [name for name in COMPONENTS if name not in frames]
    if missing:
        raise replay.ReplayError(f"consensus needs {missing}")
    common = frames[COMPONENTS[0]].index
    for name in COMPONENTS[1:]:
        common = common.intersection(frames[name].index)
    if len(common) == 0:
        raise replay.ReplayError("the three models share no scored rows")
    base = frames["gbm_r"].loc[common, [TARGET, TARGET_RET]].copy()
    ranks = [percentile_ranks(frames[name].loc[common]) for name in COMPONENTS]
    base["prob"] = sum(ranks) / len(ranks)
    return base.sort_index()


def component_picks(frame: pd.DataFrame, dates, top_n: int = TOP_N) -> dict:
    out = {}
    for date in dates:
        if date not in frame.index.get_level_values("Date"):
            continue
        day = frame.xs(date, level="Date")
        if isinstance(day.index, pd.MultiIndex):
            day = day.reset_index(level="Date", drop=True)
        out[pd.Timestamp(date)] = set(replay.select(day, top_n))
    return out


def overlap(consensus_ledger: pd.DataFrame, component_frames: dict[str, pd.DataFrame]) -> dict:
    baskets = replay_picks(consensus_ledger)
    dates = list(baskets)
    report = {}
    for name, frame in component_frames.items():
        theirs = component_picks(frame.loc[frame.index.intersection(component_frames["gbm_r"].index)], dates)
        # Rank the component on the same shared universe the consensus used.
        report[name] = round(study.mean_jaccard(baskets, theirs), 6)
    return report


def replay_picks(ledger: pd.DataFrame) -> dict:
    return study.picks(ledger)


def xiu_daily(market: pd.DataFrame, entry, exit_, capital: float, cost: float) -> pd.DataFrame:
    """One XIU holding: buy the entry open, mark at each close, sell the exit close.
    One round trip is charged at entry. Same convention as the funded accounts."""
    days = market.index[(market.index >= entry) & (market.index <= exit_)]
    entry_open = float(market.at[entry, "Open"])
    shares = (capital / (1.0 + cost)) / entry_open
    equity = [shares * float(market.at[day, "Close"]) for day in days]
    return pd.DataFrame({"equity": equity}, index=pd.DatetimeIndex(days))


def evaluate(settings, bars, market, directory: Path | None = None) -> dict:
    study.require_frozen(settings)
    directory = directory or study.PREDS
    frames = {name: study.validate_prediction_file(directory / f"{name}-s0.csv.gz")
              for name in COMPONENTS}
    scores = combine(frames)
    style = settings["styles"]["weekly-swing"]
    account = study._replay_one(scores, bars, market, settings, PRIMARY_COST)
    reversal = study._replay_one(frames["reversal"], bars, market, settings, PRIMARY_COST)
    last_mark = max(account["daily"].index.max(), reversal["daily"].index.max())
    first = min(frame.index.get_level_values("Date").min() for frame in frames.values())
    calendar = study.development_weeks(market, first, last_mark, settings["holdout_start"])
    study.assert_calendar_covers_marks(calendar, {"consensus": account, "reversal": reversal},
                                       settings["holdout_start"])
    account["week_returns"] = study.weeks_from_equity(account["daily"], account["stats"]["capital"], calendar)
    reversal["week_returns"] = study.weeks_from_equity(reversal["daily"], reversal["stats"]["capital"], calendar)
    study.assert_reconciles("consensus", account, account["week_returns"])
    study.assert_reconciles("reversal", reversal, reversal["week_returns"])
    xiu = account.get("xiu") or {}
    xiu_weeks = pd.Series(dtype=float)
    if xiu:
        xiu_curve = xiu_daily(market, xiu["entry"], xiu["exit"], account["stats"]["capital"], PRIMARY_COST)
        xiu_weeks = study.weeks_from_equity(xiu_curve, account["stats"]["capital"], calendar)
    versus_reversal = study.paired_weeks(account["week_returns"], reversal["week_returns"], calendar)
    versus_xiu = study.paired_weeks(account["week_returns"], xiu_weeks, calendar) if len(xiu_weeks) else {}
    costs = {}
    for cost in COSTS:
        if cost == PRIMARY_COST:
            costs[str(cost)] = round(account["stats"]["total_return"], 6)
        else:
            stressed = study._replay_one(scores, bars, market, settings, cost)
            costs[str(cost)] = round(stressed["stats"]["total_return"], 6)
    component_frames = {name: frames[name].loc[scores.index] for name in COMPONENTS}
    stats = account["stats"]
    report = {
        "experimental": True,
        "promoted": False,
        "configuration": {
            "components": list(COMPONENTS),
            "weight_each": WEIGHT,
            "top_n": TOP_N,
            "score_gate": None,
            "tie_break": "ticker ascending",
            "weights_searched": False,
        },
        "stats": {
            "total_return": round(stats["total_return"], 6),
            "cagr": round(stats["cagr"], 6),
            "sharpe_daily": None if stats["sharpe_daily"] != stats["sharpe_daily"] else round(stats["sharpe_daily"], 6),
            "max_drawdown": round(stats["max_drawdown"], 6),
            "filled": stats["filled"],
            "accepted": stats["accepted"],
            "rejected": stats["rejected"],
        },
        "xiu_net_return": None if not xiu else round(xiu["net_return"], 6),
        "ahead_of_xiu": None if not xiu else bool(stats["total_return"] > xiu["net_return"]),
        "costs": costs,
        "overlap_vs_component": overlap(account["ledger"], component_frames),
        "versus_reversal": {k: (round(v, 6) if isinstance(v, float) else v)
                            for k, v in versus_reversal.items()},
        "versus_xiu_weekly": {k: (round(v, 6) if isinstance(v, float) else v)
                              for k, v in versus_xiu.items()},
        "week_calendar": [str(pd.Timestamp(d).date()) for d in calendar],
        "prediction_files": {name: study.prediction_record(directory / f"{name}-s0.csv.gz",
                                                           {"model": name, "seed": 0})
                             for name in COMPONENTS},
        "rows_shared": int(len(scores)),
    }
    report["_account"] = account
    return report


def save(report: dict, directory: Path | None = None) -> Path:
    directory = directory or OUT
    directory.mkdir(parents=True, exist_ok=True)
    account = report.pop("_account", None)
    path = directory / "comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    if account:
        account["daily"].to_csv(directory / "daily.csv")
        account["ledger"].to_csv(directory / "ledger.csv", index=False)
    return path
