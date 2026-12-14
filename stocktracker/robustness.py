"""Is the funded comparison sturdy enough to shadow-trade?

Read after the comparison in study.py, not instead of it. A nomination is
not a promotion: this module never edits settings, paper logs, or the model
the live runner uses, and it never opens the locked holdout.

A model is a candidate for prospective shadow trading only when every item
below is true. The items are the rule. They are not adjusted after the
numbers are seen.

  1. The primary interval for ECHO-R minus reversal lies entirely above zero,
     and both halves of that difference are positive.
  2. The same difference stays positive at block lengths 2, 4 and 8 weeks,
     and after the five weeks that helped ECHO-R most are removed.
  3. ECHO-R's funded return beats matched XIU at the primary cost, and beats
     reversal at 30 basis points as well as at 10.
  4. Every seed of ECHO-R finishes ahead of reversal.
  5. Dropping the one-day return and its rank does not put ECHO-R at or
     below reversal. If it does, the model was leaning on the reversal signal.
  6. No single industry group is more than half of ECHO-R's filled names.

The frozen universe has no delisted names. That bias is stated on every
recommendation and is one reason a nomination stays on paper.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import echo, features, replay, study
from .config import ROOT

OUT = ROOT / "reports" / "replay" / "robustness"
BLOCK_LENGTHS = (2, 4, 8)
DROP_BEST_WEEKS = 5
SECTOR_CAP = 0.5


def _diff(a: pd.Series, b: pd.Series) -> pd.Series:
    both = pd.concat({"a": a, "b": b}, axis=1).dropna()
    return both["a"] - both["b"]


def regimes(weeks: pd.Series, market: pd.DataFrame) -> dict:
    """First half against second half, and weeks that follow a falling XIU."""
    s = weeks.dropna()
    half = len(s) // 2
    close = market["Close"].sort_index()
    prior = close.pct_change(20)
    down, up = [], []
    for day, value in s.items():
        known = prior.loc[:day].dropna()
        if known.empty:
            continue
        (down if known.iloc[-1] < 0 else up).append(float(value))
    return {
        "weeks": int(len(s)),
        "first_half_mean": float(s.iloc[:half].mean()) if half else None,
        "second_half_mean": float(s.iloc[half:].mean()) if half else None,
        "after_xiu_down": {"weeks": len(down), "mean": float(np.mean(down)) if down else None},
        "after_xiu_up": {"weeks": len(up), "mean": float(np.mean(up)) if up else None},
    }


def sector_exposure(ledger: pd.DataFrame, groups: dict[str, str]) -> dict:
    if ledger is None or ledger.empty:
        return {"fills": 0, "shares": {}, "largest_share": None, "herfindahl": None}
    filled = ledger[ledger["status"] == "filled"]
    if filled.empty:
        return {"fills": 0, "shares": {}, "largest_share": None, "herfindahl": None}
    labels = filled["ticker"].map(lambda t: groups.get(t, "unknown"))
    counts = labels.value_counts()
    shares = (counts / counts.sum()).sort_values(ascending=False)
    return {"fills": int(len(filled)),
            "shares": {k: round(float(v), 4) for k, v in shares.items()},
            "largest_share": float(shares.iloc[0]),
            "herfindahl": float((shares ** 2).sum())}


def survivorship(tickers: list[str]) -> dict:
    """The research files are the names still listed. A name that left the
    TSX has no file here, so the sample is tilted toward survivors."""
    return {"names": len(tickers),
            "delisted_names_in_the_frozen_set": 0,
            "bias": ("The frozen prices are today's universe, cut before the holdout. "
                     "Companies that left the index are absent, so a backtest on this "
                     "set is tilted toward survivors. That is not corrected here.")}


def _ci(values) -> tuple[float | None, float | None]:
    lo, hi = echo.block_bootstrap_ci(np.asarray(values, dtype=float), block=study.BLOCK,
                                     n_boot=study.N_BOOT, alpha=study.ALPHA, seed=study.BOOT_SEED)
    return (None if np.isnan(lo) else float(lo), None if np.isnan(hi) else float(hi))


def half_intervals(diff: pd.Series) -> dict:
    """A separate 95% moving-block interval for each chronological half."""
    d = diff.dropna()
    half = len(d) // 2
    out = {}
    for label, part in (("first_half", d.iloc[:half]), ("second_half", d.iloc[half:])):
        lo, hi = _ci(part.to_numpy()) if len(part) else (None, None)
        out[label] = {"weeks": int(len(part)),
                      "mean": None if len(part) == 0 else float(part.mean()),
                      "ci_lo": lo, "ci_hi": hi}
    return out


def uncertainty(diff: pd.Series) -> dict:
    d = diff.dropna()
    blocks = {}
    for block in BLOCK_LENGTHS:
        lo, hi = echo.block_bootstrap_ci(d.to_numpy(), block=block, n_boot=study.N_BOOT,
                                         alpha=study.ALPHA, seed=study.BOOT_SEED)
        blocks[str(block)] = {"ci_lo": None if np.isnan(lo) else float(lo),
                              "ci_hi": None if np.isnan(hi) else float(hi)}
    if len(d) > DROP_BEST_WEEKS:
        kept = d.drop(d.nlargest(DROP_BEST_WEEKS).index)
        trimmed = float(kept.mean())
    else:
        trimmed = None
    return {"blocks": blocks,
            "mean_without_best_weeks": trimmed,
            "best_weeks_removed": DROP_BEST_WEEKS if trimmed is not None else 0}


def recommend(report: dict, weeks_diff: pd.Series, ledger: pd.DataFrame,
              groups: dict[str, str], tickers: list[str]) -> dict:
    """Apply the rule. `promoted` is false even when a candidate is named."""
    reasons = []
    primary = report.get("primary") or {}
    accounts = report.get("accounts") or {}
    echo_r = accounts.get("gbm_r") or {}
    costs = (report.get("costs") or {}).get("gbm_r") or {}
    rev_costs = (report.get("costs") or {}).get("reversal") or {}
    seeds = (report.get("seeds") or {}).get("gbm_r") or []
    rev_total = (accounts.get("reversal") or {}).get("total_return")
    ablation = (report.get("ablation") or {}).get("gbm_r") or {}

    def fail(text):
        reasons.append(text)

    lo = primary.get("ci_lo")
    if lo is None or lo <= 0:
        fail("The primary interval for ECHO-R minus reversal includes zero or worse.")
    halves = half_intervals(weeks_diff)
    for label, part in halves.items():
        if part["ci_lo"] is None or part["ci_lo"] <= 0:
            fail(f"The {label.replace('_', ' ')} interval is not entirely above zero.")

    band = uncertainty(weeks_diff)
    for block, ci in band["blocks"].items():
        if ci["ci_lo"] is None or ci["ci_lo"] <= 0:
            fail(f"The interval is not entirely above zero at block length {block}.")
    if band["mean_without_best_weeks"] is None or band["mean_without_best_weeks"] <= 0:
        fail(f"Removing the {DROP_BEST_WEEKS} weeks that helped ECHO-R most wipes out the average gap.")

    if not echo_r.get("ahead_of_xiu"):
        fail("ECHO-R does not beat XIU over the same entry and exit.")
    hi_cost = costs.get("0.003")
    rev_hi = rev_costs.get("0.003")
    if hi_cost is None or rev_hi is None or hi_cost <= rev_hi:
        fail("ECHO-R is not ahead of reversal at 30 basis points.")

    seed_stability = "evaluated" if len(seeds) >= 2 else "not_evaluated"
    if seed_stability == "not_evaluated":
        fail("ECHO-R seed stability was not evaluated. A single seed is not robustness evidence.")
    elif rev_total is None or any(row.get("total_return") is None or row["total_return"] <= rev_total
                                  for row in seeds):
        fail("At least one ECHO-R seed does not finish ahead of reversal.")

    ablated = ablation.get("total_return")
    if ablated is None or rev_total is None or ablated <= rev_total:
        fail("Without the one-day return and its rank, ECHO-R is not ahead of reversal.")

    exposure = sector_exposure(ledger, groups)
    if exposure["largest_share"] is None or exposure["largest_share"] > SECTOR_CAP:
        fail("One industry group is more than half of ECHO-R's filled names.")

    survival = survivorship(tickers)
    candidate = None if reasons else "gbm_r"
    only_missing_seeds = reasons == [
        "ECHO-R seed stability was not evaluated. A single seed is not robustness evidence."]
    if candidate:
        decision = ("ECHO-R meets the pre-set bar for prospective shadow trading. "
                    "It is not promoted into the live runner. Record picks before entry, "
                    "and treat the survivor bias below as still open.")
    elif only_missing_seeds:
        decision = ("No nomination. This grid did not evaluate ECHO seed stability, "
                    "so the result is provisional. The primary comparison is still reported. "
                    "Nothing is promoted.")
    else:
        decision = ("No model is nominated. Keep reversal and the other baselines. "
                    "Do not promote anything into paper trading from this study.")
    return {
        "promoted": False,
        "candidate": candidate,
        "nomination": "withheld" if candidate is None else "provisional_shadow",
        "provisional": candidate is None,
        "seed_stability": seed_stability,
        "half_intervals": halves,
        "decision": decision,
        "reasons": reasons,
        "sector": exposure,
        "survivorship": survival,
        "uncertainty": band,
        "sector_cap": SECTOR_CAP,
    }


def assess(report: dict, echo_weeks: pd.Series, reversal_weeks: pd.Series,
           ledger: pd.DataFrame, market: pd.DataFrame, groups: dict[str, str],
           tickers: list[str]) -> dict:
    diff = _diff(echo_weeks, reversal_weeks)
    out = recommend(report, diff, ledger, groups, tickers)
    out["regimes"] = {"paired_difference": regimes(diff, market),
                      "echo_r": regimes(echo_weeks, market),
                      "reversal": regimes(reversal_weeks, market)}
    out["primary_weeks"] = int(diff.dropna().shape[0])
    return out


def from_saved(settings, bars, market, report: dict | None = None) -> dict:
    """Judge the comparison from the same score files that produced it."""
    study.require_frozen(settings)
    if report is None:
        path = study.OUT / "comparison.json"
        report = json.loads(path.read_text())
    for name, rec in (report.get("prediction_files") or {}).items():
        path = study.PREDS / name
        if not path.exists() or study._sha256(path) != rec.get("sha256"):
            raise replay.ReplayError(f"{name} is not the file named in comparison.json")
    accounts = {}
    for name in ("gbm_r", "reversal"):
        preds = study._load_preds(study.PREDS / f"{name}-s0.csv.gz")
        accounts[name] = study._replay_one(preds, bars, market, settings, study.PRIMARY_COST)
    groups = features.load_peers()
    if report.get("week_calendar") and report.get("week_returns"):
        idx = pd.to_datetime(report["week_calendar"])
        echo_w = pd.Series(report["week_returns"]["gbm_r"], index=idx, dtype=float)
        rev_w = pd.Series(report["week_returns"]["reversal"], index=idx, dtype=float)
    else:
        echo_w = accounts["gbm_r"]["week_returns"]
        rev_w = accounts["reversal"]["week_returns"]
    judged = assess(report, echo_w, rev_w, accounts["gbm_r"]["ledger"], market, groups, list(bars))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recommendation.json").write_text(json.dumps(judged, indent=2, default=_json) + "\n")
    return judged


def _json(value):
    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    raise TypeError(type(value))


def save_does_not_touch_trading(path: Path = OUT) -> None:
    """The recommendation file lives under reports/replay, not in config or paper."""
    if "config" in path.parts or "paper" in path.parts:
        raise replay.ReplayError("refusing to write a recommendation into trading config")
