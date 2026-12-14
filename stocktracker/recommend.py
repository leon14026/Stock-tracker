"""Prospective ECHO Consensus recommendations. Experimental. Not a promotion.

The selection rule is ECHO Consensus v1, already measured and not retuned:

  echo-consensus-v1
  ECHO-R seed 0, ECHO-Rank seed 0, reversal
  equal-weight percentile ranks, top five, ticker tie-break, no score gate
  five equal slots, one round-trip cost, no overlapping basket

Training uses only frozen development rows whose trades finish before the
locked holdout. A later close can be scored. It is never used to fit or to
choose the rule. Component scores are a predicted return, a predicted rank,
and a reversal rank. They are not probabilities.

Real records live in recommendations/. Synthetic examples live in
recommendations/examples/ and are never copied into the real history.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import model, models
from .config import ROOT
from .features import FEATURES, TARGET, TARGET_RET

VERSION = "echo-consensus-v1"
TORONTO = ZoneInfo("America/Toronto")
CLOSE_HOUR = 16
OPEN_MINUTES = 9 * 60 + 30
CAPITAL = 100_000.0
COST = 0.001
TOP_N = 5
HOLD_DAYS = 5
COMPONENTS = ("gbm_r", "gbm_rank", "reversal")
ACCOUNTS = ("consensus", "gbm_r", "gbm_rank", "reversal", "XIU")
# Full-day TSX closures. A date not listed here is treated as a normal weekday.
HOLIDAYS = {
    # 2025
    "2025-01-01", "2025-02-17", "2025-04-18", "2025-05-19", "2025-07-01",
    "2025-08-04", "2025-09-01", "2025-09-30", "2025-10-13", "2025-12-25", "2025-12-26",
    # 2026
    "2026-01-01", "2026-02-16", "2026-04-03", "2026-05-18", "2026-07-01",
    "2026-08-03", "2026-09-07", "2026-09-30", "2026-10-12", "2026-12-25", "2026-12-28",
    # 2027
    "2027-01-01", "2027-02-15", "2027-03-26", "2027-05-24", "2027-07-01",
    "2027-08-02", "2027-09-06", "2027-09-30", "2027-10-11", "2027-12-27", "2027-12-28",
}
REAL_DIR = ROOT / "recommendations"
EXAMPLE_DIR = REAL_DIR / "examples"
CACHE_DIR = REAL_DIR / "cache"


class RecommendError(ValueError):
    pass


def spec() -> dict:
    return {
        "model_version": VERSION,
        "experimental": True,
        "promoted": False,
        "real_money": False,
        "components": list(COMPONENTS),
        "seeds": {"gbm_r": 0, "gbm_rank": 0, "reversal": 0},
        "weight_each": 1.0 / len(COMPONENTS),
        "top_n": TOP_N,
        "slots": TOP_N,
        "score_gate": None,
        "tie_break": "ticker ascending",
        "weights_searched": False,
        "cost": COST,
        "capital": CAPITAL,
        "hold_days": HOLD_DAYS,
        "score_kind": {
            "gbm_r": "predicted return, not a probability",
            "gbm_rank": "predicted cross-sectional rank, not a probability",
            "reversal": "reversal rank, not a probability",
            "consensus_percentile": "average of three percentile ranks, not a probability",
        },
        "training_policy": (
            "Fit once on frozen development rows whose trades finish before the "
            "locked holdout. Bars after that are used only to score a close that "
            "has already happened."
        ),
    }


def is_trading_day(day) -> bool:
    day = pd.Timestamp(day).normalize()
    return int(day.day_of_week) < 5 and day.strftime("%Y-%m-%d") not in HOLIDAYS


def trading_sessions(start, count: int) -> list[pd.Timestamp]:
    """The next `count` TSX sessions strictly after `start`."""
    day = pd.Timestamp(start).normalize() + pd.Timedelta(days=1)
    out = []
    while len(out) < count:
        if is_trading_day(day):
            out.append(day)
        day += pd.Timedelta(days=1)
    return out


def week_signal(day) -> pd.Timestamp:
    """Last TSX session of the Monday-Friday week that contains `day`.
    Saturday and Sunday belong to the week that just ended."""
    day = pd.Timestamp(day).normalize()
    if int(day.day_of_week) >= 5:
        friday = day - pd.Timedelta(days=int(day.day_of_week) - 4)
    else:
        friday = day + pd.Timedelta(days=4 - int(day.day_of_week))
    while not is_trading_day(friday):
        friday -= pd.Timedelta(days=1)
    return friday


def next_signal(now: datetime) -> pd.Timestamp:
    """This week's signal close. Before 16:00 Toronto it is still ahead."""
    local = now.astimezone(TORONTO)
    return week_signal(pd.Timestamp(local.date()))


def entry_exit(signal) -> tuple[pd.Timestamp, pd.Timestamp]:
    sessions = trading_sessions(signal, HOLD_DAYS)
    return sessions[0], sessions[-1]


def _finite_table(scores: dict[str, pd.Series]) -> pd.DataFrame:
    frame = pd.DataFrame(scores)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    return frame


def rank_table(scores: dict[str, pd.Series]) -> pd.DataFrame:
    """Percentile-rank each finite component, then average. Empty if none qualify."""
    frame = _finite_table(scores)
    if frame.empty:
        return frame
    pct = frame.rank(pct=True, method="average")
    frame = frame.copy()
    for name in frame.columns:
        frame[f"{name}_percentile"] = pct[name]
    frame["consensus_percentile"] = pct.mean(axis=1)
    return frame.sort_values(["consensus_percentile"], ascending=False)


def top_five(table: pd.DataFrame) -> list[str]:
    if table.empty:
        return []
    order = table.reset_index()
    ticker_col = "ticker" if "ticker" in order.columns else order.columns[0]
    order = order.sort_values(["consensus_percentile", ticker_col], ascending=[False, True], kind="mergesort")
    return list(order[ticker_col].head(TOP_N))


def component_top(table: pd.DataFrame, name: str) -> list[str]:
    order = table.reset_index()
    ticker_col = "ticker" if "ticker" in order.columns else order.columns[0]
    order = order.sort_values([name, ticker_col], ascending=[False, True], kind="mergesort")
    return list(order[ticker_col].head(TOP_N))


def training_frame(dataset: pd.DataFrame, holdout, hold_days: int = HOLD_DAYS) -> pd.DataFrame:
    """Rows whose trades finish before the holdout. Outcomes on or after it are absent."""
    dev = model.dev_only(dataset, pd.Timestamp(holdout), hold_days)
    return dev.dropna(subset=[TARGET_RET])


def fit_components(labelled: pd.DataFrame) -> dict:
    fitted = {}
    for name in COMPONENTS:
        estimator = models.make(name, seed=0, hold_days=HOLD_DAYS)
        cols = list(getattr(estimator, "features", FEATURES))
        y = labelled[TARGET_RET] if getattr(estimator, "target", "label") == "return" else labelled[TARGET]
        estimator.fit(labelled[cols], y)
        fitted[name] = estimator
    return fitted


def cache_path(manifest_sha: str) -> Path:
    return CACHE_DIR / f"{VERSION}-{manifest_sha[:12]}.joblib"


def load_or_fit(labelled: pd.DataFrame, manifest_sha: str):
    path = cache_path(manifest_sha)
    if path.exists():
        import joblib
        blob = joblib.load(path)
        if blob.get("version") == VERSION and blob.get("manifest_sha") == manifest_sha:
            return blob["models"], False
    fitted = fit_components(labelled)
    path.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    temporary = path.parent / (path.name + ".tmp")
    joblib.dump({"version": VERSION, "manifest_sha": manifest_sha, "models": fitted,
                 "rows": int(len(labelled))}, temporary)
    os.replace(temporary, path)
    return fitted, True


def score_day(fitted: dict, day: pd.DataFrame) -> dict[str, pd.Series]:
    scores = {}
    for name, estimator in fitted.items():
        cols = list(getattr(estimator, "features", FEATURES))
        values = estimator.predict_proba(day[cols] if set(cols).issubset(day.columns) else day)[:, 1]
        scores[name] = pd.Series(values, index=day.index)
    return scores


def explain_row(ticker: str, table: pd.DataFrame, chosen: list[str], features_row: pd.Series, sector: str) -> dict:
    row = table.loc[ticker]
    tops = {name: set(component_top(table, name)) for name in COMPONENTS}
    agreement = sum(ticker in tops[name] for name in COMPONENTS)
    return {
        "ticker": ticker,
        "selected": ticker in chosen,
        "consensus_percentile": round(float(row["consensus_percentile"]), 6),
        "component_scores": {name: None if pd.isna(row[name]) else round(float(row[name]), 6) for name in COMPONENTS},
        "component_percentiles": {name: round(float(row[f"{name}_percentile"]), 6) for name in COMPONENTS},
        "top_five_agreement": int(agreement),
        "volatility_20d": _num(features_row.get("vol_20d")),
        "return_5d": _num(features_row.get("ret_5d")),
        "sector": sector,
        "rationale": (
            "Selected by the equal-weight average of the three percentile ranks."
            if ticker in chosen else
            "Scored, and ranked below the fifth name."
        ) + " The numbers are a predicted return, a predicted rank, and a reversal rank, not probabilities.",
    }


def _num(value):
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return round(float(value), 6)


def build_recommendation(signal, table: pd.DataFrame, features_on_day: pd.DataFrame,
                         sectors: dict[str, str], recorded_at: datetime, universe_size: int) -> dict:
    chosen = top_five(table)
    entry, exit_ = entry_exit(signal)
    names = list(table.index)
    ranking = [explain_row(ticker, table, chosen, features_on_day.loc[ticker], sectors.get(ticker, "unknown"))
               for ticker in table.sort_values(["consensus_percentile"], ascending=False).index]
    # Stable ticker order for the published ranking when percentiles tie.
    ranking.sort(key=lambda row: (-row["consensus_percentile"], row["ticker"]))
    incomplete = len(table) < universe_size or len(chosen) < TOP_N
    record = {
        "model_version": VERSION,
        "experimental": True,
        "promoted": False,
        "real_money": False,
        "synthetic": False,
        "signal_date": pd.Timestamp(signal).strftime("%Y-%m-%d"),
        "recorded_at": recorded_at.astimezone(TORONTO).isoformat(),
        "entry_date": entry.strftime("%Y-%m-%d"),
        "exit_date": exit_.strftime("%Y-%m-%d"),
        "entry_session": "open",
        "exit_session": "close",
        "eligible": int(len(table)),
        "universe": int(universe_size),
        "incomplete": bool(incomplete),
        "deployment": "withheld_incomplete" if incomplete else "scheduled",
        "recommended": [row for row in ranking if row["selected"]],
        "ranking": ranking,
        "score_note": spec()["score_kind"],
    }
    record["sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return record


def assert_before_open(record: dict) -> None:
    recorded = datetime.fromisoformat(record["recorded_at"])
    if recorded.tzinfo is None:
        recorded = recorded.replace(tzinfo=TORONTO)
    entry = pd.Timestamp(record["entry_date"])
    opens = datetime(entry.year, entry.month, entry.day, 9, 30, tzinfo=TORONTO)
    if recorded >= opens:
        raise RecommendError("a recommendation must be recorded before the entry open")


def append_history(history: list, record: dict) -> list:
    assert_before_open(record)
    if any(row["signal_date"] == record["signal_date"] for row in history):
        raise RecommendError(f"a recommendation for {record['signal_date']} is already recorded")
    history.append(record)
    return history


def empty_accounts() -> dict:
    return {name: {"capital": CAPITAL, "cash": CAPITAL, "positions": [], "equity": CAPITAL,
                   "drawdown": 0.0, "equity_curve": []} for name in ACCOUNTS}


def deployable(account: dict, entry) -> bool:
    entry = pd.Timestamp(entry)
    for position in account["positions"]:
        if pd.Timestamp(position["exit"]) >= entry:
            return False
    return True


def schedule_buys(account: dict, tickers: list[str], entry, exit_, opens: dict[str, float]) -> dict:
    """Buy equal slots from cash already free. Missing prices fail before any cash moves."""
    if not tickers:
        return {"deployment": "unfilled", "filled": [], "unresolved": []}
    if not deployable(account, entry):
        return {"deployment": "skipped_overlap", "filled": [], "unresolved": []}
    missing = [ticker for ticker in tickers
               if opens.get(ticker) is None or not np.isfinite(opens.get(ticker)) or opens[ticker] <= 0]
    if missing:
        raise RecommendError("no entry price for " + ", ".join(missing))
    slot_cash = account["cash"] / TOP_N
    filled = []
    for ticker in tickers:
        px = opens[ticker]
        notional = slot_cash / (1.0 + COST)
        account["cash"] -= notional + notional * COST
        account["positions"].append({
            "ticker": ticker, "entry": str(pd.Timestamp(entry).date()),
            "exit": str(pd.Timestamp(exit_).date()), "entry_px": px,
            "shares": notional / px, "notional": notional, "cost": notional * COST,
        })
        filled.append(ticker)
    return {"deployment": "filled", "filled": filled, "unresolved": []}


def mark_equity(account: dict, date, closes: dict[str, float]) -> None:
    still = []
    for position in list(account["positions"]):
        if pd.Timestamp(date) >= pd.Timestamp(position["exit"]):
            px = closes.get(position["ticker"])
            if px is None or not np.isfinite(px):
                raise RecommendError(f"{position['ticker']} has no exit close")
            account["cash"] += position["shares"] * px
            continue
        still.append(position)
    market_value = 0.0
    for position in still:
        px = closes.get(position["ticker"])
        if px is None or not np.isfinite(px):
            raise RecommendError(f"{position['ticker']} has no mark")
        market_value += position["shares"] * px
    account["positions"] = still
    account["equity"] = account["cash"] + market_value
    peak = max([account["capital"]] + [point["equity"] for point in account["equity_curve"]] + [account["equity"]])
    account["drawdown"] = account["equity"] / peak - 1.0
    account["equity_curve"].append({"date": str(pd.Timestamp(date).date()), "equity": account["equity"],
                                               "drawdown": account["drawdown"]})


def readiness(now: datetime, prices_last, signal) -> tuple[str, str]:
    local = now.astimezone(TORONTO)
    signal = pd.Timestamp(signal)
    close = datetime(signal.year, signal.month, signal.day, CLOSE_HOUR, tzinfo=TORONTO)
    if local < close:
        return "waiting", f"the {signal.date()} close has not happened"
    if prices_last is None or pd.Timestamp(prices_last) < signal:
        return "stale", f"prices do not include the {signal.date()} close"
    return "ready", ""


def metadata(holdout: str) -> dict:
    body = spec()
    body["holdout_start"] = holdout
    body["next_scheduled_signal"] = "2026-12-18"
    return body


def synthetic_example() -> dict:
    """A fake card for the website. It is not a market recommendation."""
    return {
        "model_version": VERSION,
        "experimental": True,
        "synthetic": True,
        "promoted": False,
        "real_money": False,
        "signal_date": "2099-01-02",
        "recorded_at": "2099-01-02T16:05:00-05:00",
        "entry_date": "2099-01-05",
        "exit_date": "2099-01-09",
        "recommended": [{
            "ticker": "EXAMPLE.TO",
            "selected": True,
            "consensus_percentile": 0.95,
            "component_scores": {"gbm_r": 0.01, "gbm_rank": 0.9, "reversal": 0.8},
            "component_percentiles": {"gbm_r": 0.9, "gbm_rank": 0.95, "reversal": 1.0},
            "top_five_agreement": 3,
            "volatility_20d": 0.02,
            "return_5d": -0.01,
            "sector": "example",
            "rationale": "Synthetic example only. Not a recommendation. Scores are not probabilities.",
        }],
        "ranking": [],
        "note": "Synthetic example for the website. Not part of the real history.",
    }


def write_json(directory: Path, name: str, body) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    temporary = directory / (name + ".tmp")
    temporary.write_text(json.dumps(body, indent=2) + "\n")
    os.replace(temporary, path)


def write_examples(directory: Path | None = None) -> Path:
    directory = directory or EXAMPLE_DIR
    example = synthetic_example()
    write_json(directory, "latest_recommendations.json", example)
    write_json(directory, "recommendation_history.json", [example])
    write_json(directory, "portfolio.json", {"synthetic": True, "experimental": True, "accounts": empty_accounts()})
    write_json(directory, "performance.json", {"synthetic": True, "experimental": True, "accounts": empty_accounts()})
    write_json(directory, "model_metadata.json", {**spec(), "synthetic": True})
    return directory


def publish_waiting(directory: Path, now: datetime, reason: str) -> None:
    write_json(directory, "latest_recommendations.json", {
        "model_version": VERSION, "experimental": True, "promoted": False, "real_money": False,
        "synthetic": False, "status": "waiting", "reason": reason,
        "as_of": now.astimezone(TORONTO).isoformat(),
    })
    history_path = directory / "recommendation_history.json"
    if not history_path.exists():
        write_json(directory, "recommendation_history.json", [])
    if not (directory / "portfolio.json").exists():
        accounts = empty_accounts()
        write_json(directory, "portfolio.json", {"experimental": True, "promoted": False, "accounts": accounts})
        write_json(directory, "performance.json", {"experimental": True, "promoted": False, "accounts": accounts})
    write_json(directory, "model_metadata.json", metadata("2025-12-01"))


def run(now: datetime | None = None, directory: Path | None = None) -> dict:
    """Write the website files. A real record is added only after the weekly close,
    with that close's prices in hand. December 18, 2026 is the next such close."""
    now = now or datetime.now(TORONTO)
    directory = directory or REAL_DIR
    signal = next_signal(now)
    status, reason = readiness(now, None, signal)
    # Prices are checked by the caller when a live cache exists. This default
    # refuses until a close and a price file are both supplied via `record`.
    publish_waiting(directory, now, reason or f"next weekly close is {signal.date()}")
    write_examples(directory / "examples")
    return {"status": status, "signal": str(signal.date()), "reason": reason}
