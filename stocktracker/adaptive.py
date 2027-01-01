"""ECHO Adaptive 2Y. Experimental. Not a promotion.

The training window is the only change from ECHO Consensus v1. The rule was
written in PLAN.md before this module was run on the frozen tape.

Historical evaluation refits ECHO-R and ECHO-Rank every 63 labelled sessions
on the previous 504. Reversal and the expanding-window scores are read, not
rewritten. The locked holdout is refused.

The prospective account is a separate paper book. It fits once, on the latest
504 frozen development sessions. It does not roll forward: that would conflict
with the freeze policy, so the rolling proposal stays in PLAN.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import consensus, echo, features, models, recommend, replay, study
from .config import ROOT
from .features import FEATURES, PEER_FEATURES, TARGET, TARGET_RET

VERSION = "echo-adaptive-2y"
WINDOW = 504
STEP = 63
HALF_LIFE = 252
SEED = 0
EVAL_THROUGH = "2025-11-28"
MODELS = ("gbm_r", "gbm_rank")
BLOCK = 4
N_BOOT = 5000
ALPHA = 0.05
BOOT_SEED = 0
COSTS = (0.001, 0.002, 0.003)
PRIMARY_COST = 0.001
OUT = ROOT / "reports" / "replay" / "adaptive"
REAL_DIR = ROOT / "recommendations" / "adaptive"
CACHE_DIR = REAL_DIR / "cache"
SHADOW_ACCOUNTS = ("adaptive", "XIU", "XIU_matched")
ROLES = {
    "adaptive": "ECHO Adaptive 2Y",
    "XIU": "XIU buy and hold",
    "XIU_matched": "XIU matched timing",
}
PROSPECTIVE_POLICY = (
    "Not implemented. The shadow account fits once on the latest 504 labelled "
    "frozen development sessions and does not roll forward. A later review can "
    "accept post-launch sessions only after their own exit close is in the live "
    "cache, only when the signal is on or after 2026-12-18, and never from the "
    "locked holdout. Every 63 such sessions the fit would move to the latest 504 "
    "sessions of that non-contiguous set. A refit must not rewrite a stored card. "
    "The gap between the frozen tail and those new sessions stays empty."
)


class AdaptiveError(ValueError):
    pass


def rolling_fold_plan(dates, window: int = WINDOW, step: int = STEP, hold_days: int = 5) -> list[dict]:
    """Test blocks of `step` labelled sessions. Training is the `window`
    sessions immediately before the existing embargo, not the whole past.

    The newest training trade exits on the first day of the test block. That
    is the same embargo walk_forward already uses.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).sort_values().unique()
    if window < 1 or step < 1 or hold_days < 1:
        raise AdaptiveError("window, step and hold must be positive")
    embargo = hold_days - 1
    first = window + embargo
    if first >= len(dates):
        raise AdaptiveError(
            f"need at least {first + 1} labelled sessions for one test day, found {len(dates)}")
    folds = []
    for start in range(first, len(dates), step):
        train_end = start - embargo
        last_train = train_end - 1
        exit_at = last_train + hold_days
        if dates[exit_at] != dates[start]:
            raise AdaptiveError("the embargo does not match the existing rule")
        folds.append({
            "train_start": dates[train_end - window],
            "expanding_start": dates[0],
            "expanding_dates": int(train_end),
            "train_before": dates[train_end],
            "last_train": dates[last_train],
            "label_exit": dates[exit_at],
            "block_start": dates[start],
            "block_end": dates[min(start + step, len(dates)) - 1],
            "window": int(window),
            "step": int(step),
            "hold_days": int(hold_days),
        })
    return folds


def _dates_of(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(frame.index.get_level_values("Date").unique()).sort_values()


def training_slice(labelled: pd.DataFrame, fold: dict) -> pd.DataFrame:
    dates = labelled.index.get_level_values("Date")
    return labelled[(dates >= fold["train_start"]) & (dates < fold["train_before"])]


def expanding_slice(labelled: pd.DataFrame, fold: dict) -> pd.DataFrame:
    """Every eligible session before the same embargo. Not the saved v1 file."""
    dates = labelled.index.get_level_values("Date")
    return labelled[dates < fold["train_before"]]


def assert_shared_block(fold: dict) -> None:
    """Adaptive and the expanding refit share the test block and the embargo."""
    if fold["label_exit"] != fold["block_start"]:
        raise AdaptiveError("the embargo does not land on the first test session")
    if not (pd.Timestamp(fold["last_train"]) < pd.Timestamp(fold["train_before"]) <= pd.Timestamp(fold["block_start"])):
        raise AdaptiveError("the latest training session is not the shared embargo")
    if pd.Timestamp(fold["expanding_start"]) > pd.Timestamp(fold["train_start"]):
        raise AdaptiveError("the expanding history starts after the adaptive window")


def assert_expanding(train: pd.DataFrame, fold: dict, holdout=None) -> None:
    got = _dates_of(train)
    if len(got) != int(fold["expanding_dates"]):
        raise AdaptiveError(f"expanding history has {len(got)} sessions, not {fold['expanding_dates']}")
    if got.min() != pd.Timestamp(fold["expanding_start"]) or got.max() != pd.Timestamp(fold["last_train"]):
        raise AdaptiveError("expanding history does not end on the shared embargo")
    if (got >= pd.Timestamp(fold["train_before"])).any() or (got >= pd.Timestamp(fold["block_start"])).any():
        raise AdaptiveError("expanding history includes the test block")
    if holdout is not None and (got >= pd.Timestamp(holdout)).any():
        raise AdaptiveError("training reached the locked holdout")


def sample_weights(train: pd.DataFrame, newest, half_life: int = HALF_LIFE) -> np.ndarray:
    """2 ** (-age / half_life). Age is counted in eligible sessions, and every
    name on a session shares it. The newest training session has age 0."""
    ordered = _dates_of(train)
    newest = pd.Timestamp(newest)
    if newest != ordered.max():
        raise AdaptiveError("weights must be measured from the newest training session")
    pos = {day: i for i, day in enumerate(ordered)}
    newest_i = pos[newest]
    age = np.array([newest_i - pos[pd.Timestamp(day)] for day in train.index.get_level_values("Date")], dtype=float)
    return np.power(2.0, -age / float(half_life))


def test_slice(labelled: pd.DataFrame, fold: dict) -> pd.DataFrame:
    dates = labelled.index.get_level_values("Date")
    return labelled[(dates >= fold["block_start"]) & (dates <= fold["block_end"])]


def assert_window(train: pd.DataFrame, fold: dict, holdout=None) -> None:
    """The fit sees exactly `window` sessions, all mature, none in the test."""
    got = _dates_of(train)
    if len(got) != int(fold["window"]):
        raise AdaptiveError(f"training window has {len(got)} sessions, not {fold['window']}")
    if got.min() != pd.Timestamp(fold["train_start"]) or got.max() != pd.Timestamp(fold["last_train"]):
        raise AdaptiveError("training window is not the planned block of sessions")
    if not (got < pd.Timestamp(fold["train_before"])).all():
        raise AdaptiveError("a training session is inside the embargo")
    if (got >= pd.Timestamp(fold["block_start"])).any():
        raise AdaptiveError("a test session leaked into training")
    if holdout is not None and (got >= pd.Timestamp(holdout)).any():
        raise AdaptiveError("training reached the locked holdout")
    if train.index.intersection(test_slice(train, fold).index).size:
        raise AdaptiveError("a training row is also a test row")


def frozen_window(labelled: pd.DataFrame, window: int, holdout) -> pd.DataFrame:
    """The latest `window` labelled sessions that finish before the holdout."""
    holdout = pd.Timestamp(holdout)
    dates = labelled.index.get_level_values("Date")
    if (dates >= holdout).any():
        raise AdaptiveError("the training frame includes the locked holdout")
    ordered = pd.DatetimeIndex(dates.unique()).sort_values()
    if len(ordered) < window:
        raise AdaptiveError(f"need {window} development sessions, found {len(ordered)}")
    keep = ordered[-window:]
    out = labelled[dates.isin(keep)]
    got = _dates_of(out)
    if len(got) != window or got.min() != keep.min() or got.max() >= holdout:
        raise AdaptiveError("the frozen window is not the latest eligible sessions")
    return out


def describe_gap(window_end, holdout_start, first_mature_prospective=None) -> dict:
    """The frozen tail and any later live label are not one continuous tape."""
    return {
        "frozen_window_end": str(pd.Timestamp(window_end).date()),
        "holdout_start": str(pd.Timestamp(holdout_start).date()),
        "first_mature_prospective": (
            None if first_mature_prospective is None
            else str(pd.Timestamp(first_mature_prospective).date())
        ),
        "contiguous": False,
        "locked_period_used": False,
        "retraining": "not implemented",
        "policy": PROSPECTIVE_POLICY,
        "reason": (
            "The fit uses the latest 504 labelled frozen development sessions. "
            "Everything from the locked holdout until a post-launch label has "
            "matured is absent. Those sessions are not filled in."
        ),
    }


def assert_prospective_label(signal, holdout_start) -> None:
    """A future rolling fit may not learn from the locked year or from before launch."""
    day = pd.Timestamp(signal)
    if pd.Timestamp(holdout_start) <= day < pd.Timestamp("2026-12-18"):
        raise AdaptiveError("the locked holdout cannot enter a prospective fit")
    if day < pd.Timestamp("2026-12-18"):
        raise AdaptiveError("a prospective training label must be signalled on or after 2026-12-18")


def _fit_predict(labelled: pd.DataFrame, fold: dict, model_name: str, seed: int, hold_days: int,
                 family: str = "adaptive") -> pd.DataFrame:
    if model_name not in MODELS:
        raise AdaptiveError(f"{model_name} is not an Adaptive training model")
    if family not in ("adaptive", "expanding", "decay"):
        raise AdaptiveError(f"unknown fit {family}")
    assert_shared_block(fold)
    train = training_slice(labelled, fold) if family == "adaptive" else expanding_slice(labelled, fold)
    if family == "adaptive":
        assert_window(train, fold)
    else:
        assert_expanding(train, fold)
    test = test_slice(labelled, fold)
    if test.empty:
        raise AdaptiveError("the test block has no labelled rows")
    if train.index.intersection(test.index).size:
        raise AdaptiveError("training and test rows overlap")
    estimator = models.make(model_name, seed=seed, hold_days=hold_days)
    cols = list(getattr(estimator, "features", FEATURES))
    if any(name in PEER_FEATURES for name in cols):
        raise AdaptiveError("peer features are not part of this experiment")
    target = TARGET_RET if getattr(estimator, "target", "label") == "return" else TARGET
    weights = sample_weights(train, fold["last_train"]) if family == "decay" else None
    estimator.fit(train[cols], train[target], sample_weight=weights)
    pred = test[[TARGET, TARGET_RET]].copy()
    pred["prob"] = estimator.predict_proba(test[cols])[:, 1]
    return pred


def _fold_stamp(fold: dict) -> str:
    return pd.Timestamp(fold["block_start"]).strftime("%Y%m%d")


def _expected_meta(fold: dict, model_name: str, seed: int, family: str = "adaptive") -> dict:
    expanding = family != "adaptive"
    meta = {
        "model": model_name,
        "seed": int(seed),
        "window": int(fold["window"]),
        "step": int(fold["step"]),
        "hold_days": int(fold["hold_days"]),
        "train_start": str(pd.Timestamp(fold["expanding_start" if expanding else "train_start"]).date()),
        "train_before": str(pd.Timestamp(fold["train_before"]).date()),
        "block_start": str(pd.Timestamp(fold["block_start"]).date()),
        "block_end": str(pd.Timestamp(fold["block_end"]).date()),
        "train_dates": int(fold["expanding_dates"] if expanding else fold["window"]),
        "features": list(FEATURES),
        "peers": False,
        "version": VERSION,
    }
    if expanding:
        meta["family"] = family
        meta["half_life"] = HALF_LIFE if family == "decay" else None
    return meta


def _checkpoint_ok(path: Path, meta_path: Path, fold: dict, model_name: str, seed: int,
                   family: str = "adaptive") -> bool:
    if not path.exists() or not meta_path.exists() or path.stat().st_size < 50:
        return False
    try:
        stored = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return False
    expected = _expected_meta(fold, model_name, seed, family)
    if any(stored.get(key) != value for key, value in expected.items()):
        return False
    frame = _read_scores(path)
    dates = _dates_of(frame)
    return len(dates) > 0 and dates.min() == pd.Timestamp(fold["block_start"]) and dates.max() == pd.Timestamp(fold["block_end"])


def _read_scores(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["Date"]).set_index(["Date", "ticker"]).sort_index()
    missing = {TARGET, TARGET_RET, "prob"} - set(frame.columns)
    if missing:
        raise AdaptiveError(f"{path.name} is missing {sorted(missing)}")
    return frame


def _write_checkpoint(path: Path, meta_path: Path, pred: pd.DataFrame, fold: dict,
                      model_name: str, seed: int, elapsed: float, family: str = "adaptive") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (path.name + ".tmp")
    pred.to_csv(temporary, compression="gzip")
    os.replace(temporary, path)
    meta = _expected_meta(fold, model_name, seed, family)
    meta["rows"] = int(len(pred))
    meta["elapsed_seconds"] = round(float(elapsed), 3)
    temporary_meta = meta_path.parent / (meta_path.name + ".tmp")
    temporary_meta.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(temporary_meta, meta_path)


def walk_rolling(labelled: pd.DataFrame, model_name: str, folds: list[dict], directory: Path, *,
                 seed: int = SEED, hold_days: int = 5, fitter=None,
                 family: str = "adaptive") -> tuple[pd.DataFrame, dict]:
    """Fit each block, or read it if a matching checkpoint is already there."""
    if not folds:
        raise AdaptiveError("there is no fold to fit")
    if fitter is None:
        fitter = lambda lab, fold, name, seed, hold: _fit_predict(lab, fold, name, seed, hold, family=family)
    directory = Path(directory)
    parts = []
    fitted = reused = 0
    elapsed = 0.0
    prefix = model_name if family == "adaptive" else f"{family}-{model_name}"
    for fold in folds:
        path = directory / f"{prefix}-{_fold_stamp(fold)}.csv.gz"
        meta_path = path.parent / (path.name + ".meta.json")
        if _checkpoint_ok(path, meta_path, fold, model_name, seed, family):
            parts.append(_read_scores(path))
            reused += 1
            continue
        started = time.perf_counter()
        pred = fitter(labelled, fold, model_name, seed, hold_days)
        spent = time.perf_counter() - started
        dates = _dates_of(pred)
        if dates.min() < pd.Timestamp(fold["block_start"]) or dates.max() > pd.Timestamp(fold["block_end"]):
            raise AdaptiveError("predictions escaped the test block")
        history = training_slice(labelled, fold) if family == "adaptive" else expanding_slice(labelled, fold)
        if set(_dates_of(history)).intersection(dates):
            raise AdaptiveError("a training session was scored as a test session")
        _write_checkpoint(path, meta_path, pred, fold, model_name, seed, spent, family)
        parts.append(pred)
        fitted += 1
        elapsed += spent
    out = pd.concat(parts).sort_index()
    if out.index.has_duplicates:
        raise AdaptiveError(f"{model_name} scored the same row in two folds")
    return out, {"fitted": fitted, "reused": reused, "elapsed_seconds": round(elapsed, 3)}


def on_dates(frame: pd.DataFrame, dates) -> pd.DataFrame:
    keep = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    mask = frame.index.get_level_values("Date").isin(keep)
    return frame.loc[mask]


def _account_view(account: dict, weeks: pd.Series) -> dict:
    stats = account["stats"]
    ledger = account.get("ledger")
    cost_paid = 0.0
    if ledger is not None and len(ledger) and "cost_paid" in ledger.columns:
        cost_paid = float(ledger["cost_paid"].fillna(0).sum())
    signal_ret = study.signal_returns(ledger, stats["capital"])
    half = len(weeks) // 2
    annual = _annual(account["daily"], stats["capital"])
    return {
        "total_return": _r(stats["total_return"]),
        "cagr": _r(stats["cagr"]),
        "max_drawdown": _r(stats["max_drawdown"]),
        "sharpe_daily": _r(stats["sharpe_daily"]),
        "win_rate": None if signal_ret.empty else _r(float((signal_ret > 0).mean())),
        "filled_baskets": int(signal_ret.shape[0]),
        "turnover": _r(stats.get("turnover")),
        "cost_paid": _r(cost_paid),
        "annual": annual,
        "first_half": _r(_compound(weeks.iloc[:half])) if half else None,
        "second_half": _r(_compound(weeks.iloc[half:])) if half else None,
        "filled": stats.get("filled"),
        "accepted": stats.get("accepted"),
        "rejected": stats.get("rejected"),
    }


def _annual(daily: pd.DataFrame, capital: float) -> dict:
    if daily is None or daily.empty:
        return {}
    equity = daily["equity"]
    prev = float(capital)
    out = {}
    for year in sorted(set(equity.index.year)):
        chunk = equity[equity.index.year == year]
        if chunk.empty:
            continue
        end = float(chunk.iloc[-1])
        out[str(year)] = _r(end / prev - 1.0)
        prev = end
    return out


def _compound(weeks: pd.Series) -> float:
    if weeks is None or len(weeks) == 0:
        return float("nan")
    return float((1.0 + weeks.fillna(0.0)).prod() - 1.0)


def _rolling_summary(weeks: pd.Series) -> dict:
    values = weeks.fillna(0.0).to_numpy()
    if len(values) < 52:
        return {"weeks": int(len(values)), "last": None, "min": None, "max": None}
    rolled = [(1.0 + values[i - 52:i]).prod() - 1.0 for i in range(52, len(values) + 1)]
    return {"weeks": int(len(values)), "windows": len(rolled),
            "last": _r(rolled[-1]), "min": _r(min(rolled)), "max": _r(max(rolled))}


def _r(value):
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return None
    return round(float(value), 6)


def _paired(left: pd.Series, right: pd.Series, calendar) -> dict:
    if calendar is not None and len(calendar):
        left = study.align_weeks(left, calendar)
        right = study.align_weeks(right, calendar)
    diff = left - right
    lo, hi = echo.block_bootstrap_ci(diff.to_numpy(), block=BLOCK, n_boot=N_BOOT, alpha=ALPHA, seed=BOOT_SEED)
    half = len(diff) // 2
    return {
        "weeks": int(len(diff)),
        "mean_diff": _r(float(diff.mean()) if len(diff) else float("nan")),
        "ci_lo": _r(lo),
        "ci_hi": _r(hi),
        "first_half_mean_diff": _r(float(diff.iloc[:half].mean()) if half else float("nan")),
        "second_half_mean_diff": _r(float(diff.iloc[half:].mean()) if half else float("nan")),
        "block_weeks": BLOCK,
        "resamples": N_BOOT,
        "alpha": ALPHA,
        "seed": BOOT_SEED,
        "bonferroni": False,
    }


def matched_xiu_frame(dates) -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp(day), "XIU.TO") for day in pd.DatetimeIndex(pd.to_datetime(list(dates))).unique()],
        names=["Date", "ticker"])
    return pd.DataFrame({TARGET: 0.0, TARGET_RET: 0.0, "prob": 1.0}, index=index).sort_index()


def _with_xiu(bars: dict, market: pd.DataFrame) -> dict:
    copy = dict(bars)
    copy["XIU.TO"] = market
    return copy


def _replay(scores, bars, market, settings, cost: float):
    return study._replay_one(scores, bars, market, settings, cost)


def _spans(account: dict) -> pd.DataFrame:
    signals = account["signals"]
    kept = signals.loc[signals["status"] == "accepted", ["signal", "entry", "planned_exit"]]
    return kept.sort_values("signal").reset_index(drop=True)


def replay_matched_xiu(scores, bars, market, settings, cost: float):
    """One fully funded XIU slot. top_n is 1, so the position is the whole account."""
    hold = settings["styles"]["weekly-swing"].hold_days
    return replay.replay(
        matched_xiu_frame(_dates_of(scores)), _with_xiu(bars, market), market,
        hold_days=hold, top_n=1, cost=cost, capital=100_000.0,
        holdout_start=settings["holdout_start"])


def assert_same_timing(strategy: dict, matched: dict) -> None:
    left, right = _spans(strategy), _spans(matched)
    if left.empty or not left.equals(right):
        raise AdaptiveError("matched XIU does not use the strategy's entry and exit dates")


def _evaluation_end(market: pd.DataFrame, last_mark, holdout):
    """Include every development week through 2025-11-28 when that session exists."""
    target = pd.Timestamp(EVAL_THROUGH)
    holdout = None if holdout is None else pd.Timestamp(holdout)
    end = pd.Timestamp(last_mark)
    if holdout is None or target < holdout:
        have = market.index[market.index <= target]
        if len(have):
            end = max(end, pd.Timestamp(have.max()))
    if holdout is not None and end >= holdout:
        raise AdaptiveError("evaluation reaches the locked holdout")
    return end


def evaluate_frames(adaptive: pd.DataFrame, expanding: pd.DataFrame, reversal_scores: pd.DataFrame,
                    bars: dict, market: pd.DataFrame, settings: dict, decay: pd.DataFrame | None = None) -> dict:
    """Funded accounts on identical evaluation rows. No refit."""
    holdout = settings["holdout_start"]
    learned = [("adaptive", adaptive), ("expanding", expanding)]
    if decay is not None:
        learned.append(("decay", decay))
    for name, frame in learned + [("reversal", reversal_scores)]:
        if (frame.index.get_level_values("Date") >= pd.Timestamp(holdout)).any():
            raise AdaptiveError(f"{name} scores include the locked holdout")
    if not adaptive.index.equals(expanding.index):
        raise AdaptiveError("adaptive and expanding evaluation rows differ")
    if decay is not None and not decay.index.equals(adaptive.index):
        raise AdaptiveError("decay evaluation rows differ")
    missing_dates = set(_dates_of(adaptive)) - set(_dates_of(reversal_scores))
    if missing_dates:
        raise AdaptiveError("reversal is missing evaluation dates")
    reversal_scores = reversal_scores.loc[adaptive.index.intersection(reversal_scores.index)]
    adaptive_account = _replay(adaptive, bars, market, settings, PRIMARY_COST)
    expanding_account = _replay(expanding, bars, market, settings, PRIMARY_COST)
    reversal_account = _replay(reversal_scores, bars, market, settings, PRIMARY_COST)
    xiu_book = replay_matched_xiu(adaptive, bars, market, settings, PRIMARY_COST)
    assert_same_timing(adaptive_account, xiu_book)
    if xiu_book["stats"].get("max_exposure", 0) < 0.99:
        raise AdaptiveError("matched XIU is not fully funded")
    books = [("adaptive", adaptive_account), ("expanding", expanding_account), ("reversal", reversal_account)]
    if decay is not None:
        books.append(("decay", _replay(decay, bars, market, settings, PRIMARY_COST)))
    books.append(("xiu_matched", xiu_book))
    last_mark = max(account["daily"].index.max() for _, account in books if len(account["daily"]))
    end = _evaluation_end(market, last_mark, holdout)
    calendar = study.development_weeks(market, _dates_of(adaptive).min(), end, holdout)
    if pd.Timestamp(EVAL_THROUGH) < pd.Timestamp(holdout) and pd.Timestamp(EVAL_THROUGH) in market.index:
        if pd.Timestamp(calendar.max()) < pd.Timestamp(EVAL_THROUGH):
            raise AdaptiveError("the week calendar stops before 2025-11-28")
    study.assert_calendar_covers_marks(calendar, {name: account for name, account in books}, holdout)
    bundles = {}
    week_map = {}
    for name, account in books:
        weeks = study.weeks_from_equity(account["daily"], account["stats"]["capital"], calendar)
        study.assert_reconciles(name, account, weeks)
        account["week_returns"] = weeks
        bundles[name] = _account_view(account, weeks)
        week_map[name] = weeks
    held = adaptive_account.get("xiu") or {}
    bundles["adaptive"]["xiu_buy_hold"] = None if not held else _r(held.get("net_return"))
    bundles["adaptive"]["xiu_matched"] = bundles["xiu_matched"]["total_return"]
    bundles["xiu_matched"]["fully_funded"] = True
    costs = {}
    for cost in COSTS:
        if cost == PRIMARY_COST:
            costs[str(cost)] = bundles["adaptive"]["total_return"]
        else:
            stressed = _replay(adaptive, bars, market, settings, cost)
            costs[str(cost)] = _r(stressed["stats"]["total_return"])
    bundles["adaptive"]["cost_stress"] = costs
    report = {
        "experimental": True,
        "promoted": False,
        "real_money": False,
        "model_version": VERSION,
        "comparison": "same blocks, same embargo, same evaluation rows",
        "holdout_opened": False,
        "leaderboard_modified": False,
        "consensus_v1_modified": False,
        "matched_xiu": "one fully funded slot on the strategy's entry and exit dates",
        "decay": None if decay is None else {"half_life": HALF_LIFE, "research_only": True, "promoted": False},
        "evaluation_dates": {
            "common": int(len(_dates_of(adaptive))),
            "rows": int(len(adaptive)),
            "first": str(_dates_of(adaptive).min().date()),
            "last": str(_dates_of(adaptive).max().date()),
            "calendar_end": str(pd.Timestamp(calendar.max()).date()) if len(calendar) else None,
        },
        "accounts": bundles,
        "paired": {
            "adaptive_minus_expanding": _paired(week_map["adaptive"], week_map["expanding"], calendar),
            "adaptive_minus_reversal": _paired(week_map["adaptive"], week_map["reversal"], calendar),
            "adaptive_minus_xiu_matched": _paired(week_map["adaptive"], week_map["xiu_matched"], calendar),
        },
        "rolling_52": {name: _rolling_summary(weeks) for name, weeks in week_map.items()},
        "week_calendar": [str(pd.Timestamp(day).date()) for day in calendar],
    }
    if decay is not None:
        report["paired"]["decay_minus_expanding"] = _paired(week_map["decay"], week_map["expanding"], calendar)
    report["_accounts"] = {name: account for name, account in books}
    return report


def _labelled_development(bars, market, settings) -> pd.DataFrame:
    hold = settings["styles"]["weekly-swing"].hold_days
    data = features.build_dataset(
        bars, market, cost=settings["cost"], hold_days=hold, peers=features.load_peers())
    labelled = recommend.training_frame(data, settings["holdout_start"], hold)
    if labelled.empty:
        raise AdaptiveError("no labelled development rows")
    if (labelled.index.get_level_values("Date") >= pd.Timestamp(settings["holdout_start"])).any():
        raise AdaptiveError("development labels reached the locked holdout")
    return labelled


def _load_reversal(directory: Path) -> pd.DataFrame:
    """Reversal does not train. Read the saved scores and do not rewrite them."""
    return study.validate_prediction_file(Path(directory) / "reversal-s0.csv.gz")


def _consensus_from(models_by_name: dict, reversal_scores: pd.DataFrame) -> pd.DataFrame:
    shared = models_by_name["gbm_r"].index.intersection(models_by_name["gbm_rank"].index)
    shared = shared.intersection(reversal_scores.index)
    parts = {name: models_by_name[name].loc[shared] for name in MODELS}
    parts["reversal"] = reversal_scores.loc[shared]
    return consensus.combine(parts)


def execute(settings, bars, market, *, pred_dir: Path | None = None, out_dir: Path | None = None,
            fitter=None) -> dict:
    """Walk the frozen development tape and write a new report beside it.

    Existing prediction files and the leaderboard are only read.
    """
    study.require_frozen(settings)
    pred_dir = pred_dir or study.PREDS
    out_dir = out_dir or OUT
    if Path(out_dir).resolve() == Path(pred_dir).resolve():
        raise AdaptiveError("Adaptive scores must not overwrite the saved predictions")
    started = time.perf_counter()
    labelled = _labelled_development(bars, market, settings)
    folds = rolling_fold_plan(_dates_of(labelled), WINDOW, STEP, recommend.HOLD_DAYS)
    for fold in folds:
        assert_shared_block(fold)
        train = training_slice(labelled, fold)
        assert_window(train, fold, settings["holdout_start"])
        history = expanding_slice(labelled, fold)
        assert_expanding(history, fold, settings["holdout_start"])
        if _dates_of(train).max() != _dates_of(history).max():
            raise AdaptiveError("the two fits do not share a latest training session")
        if fold == folds[0] and len(_dates_of(train)) != WINDOW:
            raise AdaptiveError("the first adaptive fold is not 504 sessions")
    checkpoint_dir = Path(out_dir) / "checkpoints"
    fitted_models = {}
    progress = {}
    for family in ("adaptive", "expanding", "decay"):
        fitted_models[family] = {}
        for name in MODELS:
            frame, info = walk_rolling(labelled, name, folds, checkpoint_dir, seed=SEED,
                                       hold_days=recommend.HOLD_DAYS, fitter=fitter, family=family)
            fitted_models[family][name] = frame
            progress[f"{family}-{name}"] = info
            print(f"  {family} {name}: fitted {info['fitted']}, reused {info['reused']}", flush=True)
    reversal_scores = _load_reversal(pred_dir)
    adaptive_scores = _consensus_from(fitted_models["adaptive"], reversal_scores)
    expanding_scores = _consensus_from(fitted_models["expanding"], reversal_scores)
    decay_scores = _consensus_from(fitted_models["decay"], reversal_scores)
    if not adaptive_scores.index.equals(expanding_scores.index) or not adaptive_scores.index.equals(decay_scores.index):
        raise AdaptiveError("the three fits did not score the same rows")
    report = evaluate_frames(adaptive_scores, expanding_scores, reversal_scores, bars, market, settings, decay_scores)
    report["folds"] = {
        "count": len(folds),
        "window": WINDOW,
        "step": STEP,
        "first_test": str(pd.Timestamp(folds[0]["block_start"]).date()),
        "last_test": str(pd.Timestamp(folds[-1]["block_end"]).date()),
        "progress": progress,
    }
    window_end = _dates_of(frozen_window(labelled, WINDOW, settings["holdout_start"])).max()
    report["gap"] = describe_gap(window_end, settings["holdout_start"])
    report["prospective_policy"] = PROSPECTIVE_POLICY
    report["computation"] = {"elapsed_seconds": round(time.perf_counter() - started, 3)}
    save_report(report, out_dir)
    return report


def save_report(report: dict, directory: Path | None = None) -> Path:
    directory = Path(directory or OUT)
    directory.mkdir(parents=True, exist_ok=True)
    accounts = report.pop("_accounts", None)
    path = directory / "comparison.json"
    temporary = directory / "comparison.json.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(temporary, path)
    if accounts:
        for name, account in accounts.items():
            daily = account["daily"].copy()
            daily.index.name = "date"
            daily.to_csv(directory / f"{name}_daily.csv")
    return path


def _shadow_accounts() -> dict:
    return {
        name: {"role": ROLES[name], "capital": recommend.CAPITAL, "cash": recommend.CAPITAL,
               "positions": [], "equity": recommend.CAPITAL, "drawdown": 0.0, "equity_curve": [],
               "entries_applied": [], "bought": False}
        for name in SHADOW_ACCOUNTS
    }


def _guard_directory(directory: Path) -> Path:
    directory = Path(directory)
    if directory.resolve() == recommend.REAL_DIR.resolve():
        raise AdaptiveError("Adaptive cannot write the consensus recommendation directory")
    return directory


def load_shadow(directory: Path) -> tuple[list, dict, list]:
    directory = _guard_directory(directory)
    history = recommend._read_json(directory / "recommendation_history.json", [])
    history = [row for row in history if not row.get("synthetic")]
    for row in history:
        if row.get("model_version") not in (None, VERSION):
            raise AdaptiveError("Adaptive history contains another model's card")
    portfolio = recommend._read_json(directory / "portfolio.json", None)
    if portfolio and portfolio.get("model_version") not in (None, VERSION):
        raise AdaptiveError("refusing to write into another model's book")
    if not portfolio or portfolio.get("synthetic"):
        portfolio = {"experimental": True, "promoted": False, "real_money": False,
                     "model_version": VERSION, "accounts": _shadow_accounts(), "settled_through": None}
    portfolio["model_version"] = VERSION
    portfolio.setdefault("settled_through", None)
    accounts = portfolio.setdefault("accounts", _shadow_accounts())
    if "consensus" in accounts:
        raise AdaptiveError("a consensus account does not belong in the Adaptive book")
    for name in SHADOW_ACCOUNTS:
        accounts.setdefault(name, _shadow_accounts()[name])
        recommend._ensure_account(accounts[name])
        accounts[name].setdefault("bought", False)
        accounts[name].setdefault("role", ROLES[name])
    transactions = recommend._read_json(directory / "transactions.json", [])
    if not isinstance(transactions, list) or (transactions and transactions[0].get("synthetic")):
        transactions = []
    return history, portfolio, transactions


def _stamp_card(record: dict, gap: dict | None) -> dict:
    record = dict(record)
    record["model_version"] = VERSION
    record["training_window_sessions"] = WINDOW
    record["contiguous_with_live_tape"] = False
    record["retraining"] = "not implemented"
    if gap:
        record["training_gap"] = gap
    record.pop("sha256", None)
    record["sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return record


def _performance(accounts: dict) -> dict:
    return {
        "experimental": True, "promoted": False, "real_money": False, "model_version": VERSION,
        "accounts": {
            name: {"role": account.get("role", ROLES.get(name, name)),
                   "capital": account["capital"], "cash": account["cash"], "equity": account["equity"],
                   "drawdown": account["drawdown"], "open_positions": len(account["positions"]),
                   "equity_curve": account["equity_curve"]}
            for name, account in accounts.items()
        },
    }


def save_shadow(directory: Path, history, portfolio, transactions, now: datetime, gap: dict | None = None) -> None:
    directory = _guard_directory(directory)
    recommend.write_json(directory, "recommendation_history.json", history)
    recommend.write_json(directory, "portfolio.json", portfolio)
    recommend.write_json(directory, "transactions.json", transactions)
    recommend.write_json(directory, "performance.json", _performance(portfolio["accounts"]))
    recommend.write_json(directory, "model_metadata.json", {
        "model_version": VERSION,
        "experimental": True,
        "promoted": False,
        "real_money": False,
        "capital": recommend.CAPITAL,
        "window_sessions": WINDOW,
        "refit_every_sessions": STEP,
        "retraining": "not implemented",
        "contiguous_with_live_tape": False,
        "training_gap": gap,
        "prospective_policy": PROSPECTIVE_POLICY,
        "separate_from": "echo-consensus-v1",
        "as_of": now.astimezone(recommend.TORONTO).isoformat(),
    })


def _enter_shadow(portfolio, transactions, history, bars, day) -> None:
    accounts = portfolio["accounts"]
    day = pd.Timestamp(day).normalize()
    for record in history:
        if record.get("synthetic") or pd.Timestamp(record["entry_date"]).normalize() != day:
            continue
        if record.get("model_version") != VERSION:
            raise AdaptiveError("refusing to fill a card from another model")
        signal = record["signal_date"]
        tickers = [row["ticker"] for row in record["recommended"]]
        recommend._deploy_account(accounts["adaptive"], "adaptive", tickers, record, signal, bars,
                                  transactions, exit_at=record["exit_date"])
        filled = any(position.get("signal") == signal for position in accounts["adaptive"]["positions"])
        matched = accounts["XIU_matched"]
        if signal not in matched["entries_applied"]:
            if filled:
                recommend._deploy_account(matched, "XIU_matched", ["XIU.TO"], record, signal, bars,
                                          transactions, slots=1, exit_at=record["exit_date"])
            else:
                matched["entries_applied"].append(signal)
                recommend._tx(transactions, "XIU_matched", "skipped", signal, entry=record["entry_date"])
        held = accounts["XIU"]
        if held.get("bought") or signal in held["entries_applied"] or not filled:
            continue
        result = recommend._deploy_account(held, "XIU", ["XIU.TO"], record, signal, bars, transactions,
                                           slots=1, exit_at=None)
        if result and result["deployment"] == "filled":
            held["bought"] = True


def _settle_shadow(portfolio, transactions, history, bars, now, directory: Path) -> None:
    local = now.astimezone(recommend.TORONTO)
    if portfolio.get("settled_through"):
        start = pd.Timestamp(portfolio["settled_through"]) + pd.Timedelta(days=1)
    else:
        entries = [pd.Timestamp(row["entry_date"]) for row in history if not row.get("synthetic")]
        if not entries:
            return
        start = min(entries)
    day = pd.Timestamp(start).normalize()
    last = pd.Timestamp(local.date())
    while day <= last:
        if recommend.is_trading_day(day):
            if local >= recommend.session_open(day):
                _enter_shadow(portfolio, transactions, history, bars, day)
            if local >= recommend.session_close(day):
                recommend._mark_session(portfolio, transactions, bars, day)
                portfolio["settled_through"] = str(day.date())
                save_shadow(directory, history, portfolio, transactions, now)
            else:
                save_shadow(directory, history, portfolio, transactions, now)
                return
        day += pd.Timedelta(days=1)


def publish_shadow(directory: Path, history: list, fitted: dict, bars: dict, market: pd.DataFrame,
                   signal, now: datetime, gap: dict | None = None) -> tuple[str, str]:
    signal_s = str(pd.Timestamp(signal).date())
    if any(row.get("signal_date") == signal_s for row in history):
        return "published", "already recorded"
    universe = [ticker for ticker in bars if ticker != "XIU.TO"]
    missing = recommend.missing_on(bars, signal, universe + ["XIU.TO"])
    if missing:
        return "stale", "incomplete session: " + ", ".join(missing)
    record = _stamp_card(recommend.score_signal(fitted, bars, market, signal, now), gap)
    recommend.append_history(history, record)
    recommend.write_json(directory, "latest_recommendations.json", record)
    return "published", ""


def fit_shadow(cache_dir: Path | None = None) -> tuple[dict, dict]:
    """One fit on the latest 504 frozen sessions. Live bars are not in this frame."""
    from . import freeze
    try:
        bars, market, manifest = freeze.load()
    except freeze.FreezeError as exc:
        raise AdaptiveError(str(exc)) from exc
    labelled = recommend.training_frame(
        features.build_dataset(bars, market, cost=recommend.COST, hold_days=recommend.HOLD_DAYS,
                               peers=features.load_peers()),
        manifest["holdout_start"], recommend.HOLD_DAYS)
    window = frozen_window(labelled, WINDOW, manifest["holdout_start"])
    gap = describe_gap(_dates_of(window).max(), manifest["holdout_start"])
    cache_dir = Path(cache_dir or CACHE_DIR)
    path = cache_dir / f"{VERSION}-{manifest['manifest_sha256'][:12]}-w{WINDOW}.joblib"
    if path.exists():
        import joblib
        blob = joblib.load(path)
        same_fit = (blob.get("version") == VERSION
                    and blob.get("manifest_sha") == manifest["manifest_sha256"]
                    and blob.get("window_end") == gap["frozen_window_end"])
        if same_fit:
            return blob["models"], gap
    fitted = {}
    for name in ("gbm_r", "gbm_rank", "reversal"):
        estimator = models.make(name, seed=SEED, hold_days=recommend.HOLD_DAYS)
        cols = list(getattr(estimator, "features", FEATURES))
        if any(col in PEER_FEATURES for col in cols):
            raise AdaptiveError("peer features are not part of the shadow fit")
        target = TARGET_RET if getattr(estimator, "target", "label") == "return" else TARGET
        estimator.fit(window[cols], window[target])
        fitted[name] = estimator
    path.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    temporary = path.parent / (path.name + ".tmp")
    joblib.dump({"version": VERSION, "manifest_sha": manifest["manifest_sha256"],
                 "window_end": gap["frozen_window_end"], "models": fitted,
                 "rows": int(len(window)), "sessions": WINDOW}, temporary)
    os.replace(temporary, path)
    return fitted, gap


def run_shadow(now: datetime | None = None, directory: Path | None = None, bars: dict | None = None,
               market: pd.DataFrame | None = None, fitted: dict | None = None,
               gap: dict | None = None) -> dict:
    """Score one close into the Adaptive directory. Consensus files are not opened."""
    now = now or datetime.now(recommend.TORONTO)
    if now.tzinfo is None:
        now = now.replace(tzinfo=recommend.TORONTO)
    directory = _guard_directory(directory or REAL_DIR)
    signal = recommend.next_signal(now)
    history, portfolio, transactions = load_shadow(directory)
    status, reason = recommend.readiness(now, None, signal)
    if (history or status != "waiting") and bars is None:
        bars, market = recommend.load_default_bars()
    if bars is not None:
        status, reason = recommend.readiness(now, recommend.prices_through(bars), signal)
    try:
        if status == "ready":
            if bars is None or market is None:
                status, reason = "stale", "no prices are available for this close"
            else:
                if fitted is None:
                    fitted, learned_gap = fit_shadow()
                    gap = gap or learned_gap
                status, reason = publish_shadow(directory, history, fitted, bars, market, signal, now, gap)
        if bars is not None and history:
            _settle_shadow(portfolio, transactions, history, bars, now, directory)
    except (AdaptiveError, recommend.RecommendError) as exc:
        status, reason = "error", str(exc)
    save_shadow(directory, history, portfolio, transactions, now, gap)
    recommend.write_json(directory, "status.json", {
        "model_version": VERSION, "experimental": True, "promoted": False, "real_money": False,
        "status": status, "signal": str(pd.Timestamp(signal).date()), "reason": reason,
        "as_of": now.astimezone(recommend.TORONTO).isoformat(),
        "separate_from": "echo-consensus-v1",
    })
    return {"status": status, "reason": reason, "signal": str(pd.Timestamp(signal).date()),
            "directory": str(directory)}
