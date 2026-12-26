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
from pathlib import Path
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
# TSX notice 1201: Christmas Eve 2026 closes at 13:00 Toronto, not 16:00.
EARLY_CLOSES = {"2026-12-24": (13, 0)}
CAPITAL = 100_000.0
COST = 0.001
TOP_N = 5
HOLD_DAYS = 5
COMPONENTS = ("gbm_r", "gbm_rank", "reversal")
# XIU is the primary benchmark: buy once and hold. XIU_matched enters and exits
# with each consensus basket, so it is a different strategy.
ACCOUNTS = ("consensus", "gbm_r", "gbm_rank", "reversal", "XIU", "XIU_matched")
ROLES = {
    "consensus": "ECHO consensus",
    "gbm_r": "ECHO-R",
    "gbm_rank": "ECHO-Rank",
    "reversal": "reversal",
    "XIU": "XIU buy and hold",
    "XIU_matched": "XIU matched timing",
}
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
    """This week's signal close. Before that session's close it is still ahead."""
    local = now.astimezone(TORONTO)
    return week_signal(pd.Timestamp(local.date()))


def session_close(day) -> datetime:
    """When the TSX session ends. 16:00 Toronto, except listed early closes."""
    day = pd.Timestamp(day).normalize()
    hour, minute = EARLY_CLOSES.get(day.strftime("%Y-%m-%d"), (CLOSE_HOUR, 0))
    return datetime(int(day.year), int(day.month), int(day.day), hour, minute, tzinfo=TORONTO)


def session_open(day) -> datetime:
    day = pd.Timestamp(day).normalize()
    return datetime(int(day.year), int(day.month), int(day.day), 9, 30, tzinfo=TORONTO)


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


def cache_path(manifest_sha: str, cache_dir: Path | None = None) -> Path:
    return (cache_dir or CACHE_DIR) / f"{VERSION}-{manifest_sha[:12]}.joblib"


def load_or_fit(labelled: pd.DataFrame, manifest_sha: str, cache_dir: Path | None = None):
    path = cache_path(manifest_sha, cache_dir)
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


class ScriptedScores:
    """A stand-in scorer for tests. Scores are fixed by date and ticker.

    The live command fits ECHO-R, ECHO-Rank and reversal instead. This object
    only exists so a test can drive the same command without a multi-minute fit.
    """

    def __init__(self, by_date: dict):
        self.by_date = {str(day): {ticker: float(score) for ticker, score in names.items()}
                        for day, names in by_date.items()}
        self.features = list(FEATURES)
        self.target = "return"

    def predict_proba(self, X):
        dates = X.index.get_level_values("Date") if isinstance(X.index, pd.MultiIndex) else [None] * len(X)
        tickers = X.index.get_level_values("ticker") if isinstance(X.index, pd.MultiIndex) else X.index
        scores = []
        for day, ticker in zip(dates, tickers):
            key = pd.Timestamp(day).strftime("%Y-%m-%d") if day is not None else ""
            scores.append(self.by_date.get(key, {}).get(ticker, 0.0))
        column = np.asarray(scores, dtype=float)
        return np.column_stack([np.zeros(len(column)), column])


def score_day(fitted: dict, day: pd.DataFrame) -> dict[str, pd.Series]:
    scores = {}
    index = day.index.get_level_values("ticker") if isinstance(day.index, pd.MultiIndex) else day.index
    for name, estimator in fitted.items():
        values = estimator.predict_proba(day)[:, 1]
        scores[name] = pd.Series(values, index=index)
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
    ranking = [explain_row(ticker, table, chosen, features_on_day.loc[ticker], sectors.get(ticker, "unknown"))
               for ticker in table.sort_values(["consensus_percentile"], ascending=False).index]
    # Stable ticker order for the published ranking when percentiles tie.
    ranking.sort(key=lambda row: (-row["consensus_percentile"], row["ticker"]))
    incomplete = len(table) < universe_size or len(chosen) < TOP_N
    component_picks = {name: component_top(table, name) if not table.empty else [] for name in COMPONENTS}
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
        "component_picks": component_picks,
        "ranking": ranking,
        "score_note": spec()["score_kind"],
    }
    record["sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return record


def assert_before_open(record: dict) -> None:
    recorded = datetime.fromisoformat(record["recorded_at"])
    if recorded.tzinfo is None:
        recorded = recorded.replace(tzinfo=TORONTO)
    if recorded >= session_open(record["entry_date"]):
        raise RecommendError("a recommendation must be recorded before the entry open")


def append_history(history: list, record: dict) -> list:
    assert_before_open(record)
    if any(row["signal_date"] == record["signal_date"] for row in history):
        raise RecommendError(f"a recommendation for {record['signal_date']} is already recorded")
    history.append(record)
    return history


def empty_accounts() -> dict:
    return {name: {"role": ROLES[name], "capital": CAPITAL, "cash": CAPITAL, "positions": [],
                   "equity": CAPITAL, "drawdown": 0.0, "equity_curve": [], "entries_applied": [],
                   "bought": False} for name in ACCOUNTS}


def deployable(account: dict, entry) -> bool:
    entry = pd.Timestamp(entry)
    for position in account["positions"]:
        exit_at = position.get("exit")
        if exit_at is None or pd.Timestamp(exit_at) >= entry:
            return False
    return True


def _finite_price(opens: dict, ticker: str):
    px = opens.get(ticker)
    if px is None:
        return None
    try:
        px = float(px)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(px) or px <= 0:
        return None
    return px


def schedule_buys(account: dict, tickers: list[str], entry, exit_, opens: dict, slots: int | None = None,
                  signal: str | None = None) -> dict:
    """Buy equal slots. A name with no open leaves only that slot in cash."""
    if not tickers:
        return {"deployment": "unfilled", "filled": [], "unfilled": []}
    if not deployable(account, entry):
        return {"deployment": "skipped_overlap", "filled": [], "unfilled": []}
    slot_count = TOP_N if slots is None else slots
    slot_cash = account["cash"] / slot_count if slot_count else 0.0
    filled, unfilled = [], []
    for ticker in tickers:
        px = _finite_price(opens, ticker)
        if px is None:
            unfilled.append(ticker)
            continue
        notional = slot_cash / (1.0 + COST)
        account["cash"] -= notional + notional * COST
        account["positions"].append({
            "ticker": ticker, "signal": signal, "entry": str(pd.Timestamp(entry).date()),
            "exit": None if exit_ is None else str(pd.Timestamp(exit_).date()),
            "entry_px": px, "shares": notional / px, "notional": notional, "cost": notional * COST,
        })
        filled.append(ticker)
    _refresh_equity(account)
    if not filled:
        return {"deployment": "unfilled", "filled": [], "unfilled": unfilled}
    return {"deployment": "filled", "filled": filled, "unfilled": unfilled}


def _refresh_equity(account: dict) -> None:
    market_value = sum(position["shares"] * position["entry_px"] for position in account["positions"])
    account["equity"] = account["cash"] + market_value
    peak = max([account["capital"]] + [point["equity"] for point in account["equity_curve"]] + [account["equity"]])
    account["drawdown"] = account["equity"] / peak - 1.0


def mark_equity(account: dict, date, closes: dict) -> None:
    """Mark one session. Every price is checked before any cash moves.

    A second call for the same date does nothing, so a retry cannot sell twice.
    """
    date_s = str(pd.Timestamp(date).date())
    if any(point["date"] == date_s for point in account["equity_curve"]):
        return
    plan = []
    for position in account["positions"]:
        # A position opened later in the catch-up must not be marked on an earlier session.
        if pd.Timestamp(position["entry"]) > pd.Timestamp(date).normalize():
            plan.append((position, None, False, True))
            continue
        exit_at = position.get("exit")
        exiting = exit_at is not None and pd.Timestamp(date) >= pd.Timestamp(exit_at)
        px = _finite_price(closes, position["ticker"])
        if px is None:
            kind = "exit close" if exiting else "mark"
            raise RecommendError(f"{position['ticker']} has no {kind}")
        plan.append((position, px, exiting, False))
    still = []
    market_value = 0.0
    for position, px, exiting, future in plan:
        if future:
            still.append(position)
            continue
        if exiting:
            account["cash"] += position["shares"] * px
            continue
        market_value += position["shares"] * px
        still.append(position)
    account["positions"] = still
    account["equity"] = account["cash"] + market_value
    peak = max([account["capital"]] + [point["equity"] for point in account["equity_curve"]] + [account["equity"]])
    account["drawdown"] = account["equity"] / peak - 1.0
    account["equity_curve"].append({"date": date_s, "equity": account["equity"], "drawdown": account["drawdown"]})


def readiness(now: datetime, prices_last, signal) -> tuple[str, str]:
    local = now.astimezone(TORONTO)
    signal = pd.Timestamp(signal)
    close = session_close(signal)
    if local < close:
        return "waiting", f"the {signal.date()} close has not happened"
    if prices_last is None or pd.Timestamp(prices_last).normalize() < signal.normalize():
        return "stale", f"prices do not include the {signal.date()} close"
    return "ready", ""


def metadata(holdout: str, now: datetime | None = None) -> dict:
    body = spec()
    body["holdout_start"] = holdout
    body["session_open"] = "09:30 America/Toronto"
    body["session_close"] = "16:00 America/Toronto; 13:00 on 2026-12-24"
    if now is not None:
        body["next_scheduled_signal"] = str(next_signal(now).date())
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


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer,)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return str(value)
    return value


def write_json(directory: Path, name: str, body) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    temporary = directory / (name + ".tmp")
    temporary.write_text(json.dumps(_plain(body), indent=2) + "\n")
    os.replace(temporary, path)


def _read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def _bar(df: pd.DataFrame, day):
    if df is None or df.empty:
        return None
    day = pd.Timestamp(day).normalize()
    index = pd.DatetimeIndex(pd.to_datetime(df.index)).tz_localize(None).normalize()
    hits = np.flatnonzero(index == day)
    if len(hits) == 0:
        return None
    return df.iloc[int(hits[-1])]


def _field(df: pd.DataFrame, day, column: str):
    row = _bar(df, day)
    if row is None or column not in row.index:
        return None
    return row[column]


def prices_through(bars: dict | None):
    if not bars:
        return None
    last = None
    for frame in bars.values():
        if frame is None or len(frame) == 0:
            continue
        stamp = pd.Timestamp(frame.index.max()).tz_localize(None).normalize()
        last = stamp if last is None or stamp > last else last
    return last


def missing_on(bars: dict, day, tickers: list[str]) -> list[str]:
    missing = []
    for ticker in tickers:
        close = _field(bars.get(ticker), day, "Close")
        if _finite_price({ticker: close}, ticker) is None:
            missing.append(ticker)
    return missing


def ticker_of(stem: str) -> str:
    if "." in stem:
        return stem
    if stem.endswith("_TO"):
        return stem[:-3] + ".TO"
    return stem


def load_price_dir(path: Path) -> tuple[dict, pd.DataFrame]:
    bars = {}
    market = None
    for csv in sorted(Path(path).glob("*.csv")):
        frame = pd.read_csv(csv, index_col="Date", parse_dates=True)
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index)).tz_localize(None)
        frame.index.name = "Date"
        ticker = ticker_of(csv.stem)
        bars[ticker] = frame
        if ticker == "XIU.TO":
            market = frame
    if market is None:
        raise RecommendError("prices are missing XIU.TO")
    return bars, market


def load_default_bars():
    """Live cache when it exists, otherwise the frozen research tape."""
    from . import data, freeze
    try:
        bars, market = data.load_cached(data.load_universe())
        bars = dict(bars)
        if market is not None:
            bars["XIU.TO"] = market
        return bars, market
    except FileNotFoundError:
        pass
    try:
        bars, market, _manifest = freeze.load()
        bars = dict(bars)
        if market is not None:
            bars["XIU.TO"] = market
        return bars, market
    except Exception:
        return None, None


def fit_frozen(manifest_sha: str | None = None) -> dict:
    """Fit on development rows only. Live bars are never part of this frame."""
    from . import features, freeze
    try:
        bars, market, manifest = freeze.load()
    except freeze.FreezeError as exc:
        raise RecommendError(str(exc)) from exc
    labelled = training_frame(
        features.build_dataset(bars, market, cost=COST, hold_days=HOLD_DAYS, peers=features.load_peers()),
        manifest["holdout_start"], HOLD_DAYS)
    if labelled.empty:
        raise RecommendError("no development rows are available to fit")
    fitted, _trained = load_or_fit(labelled, manifest_sha or manifest["manifest_sha256"])
    return fitted


def _ensure_account(account: dict) -> dict:
    account.setdefault("entries_applied", [])
    account.setdefault("equity_curve", [])
    account.setdefault("positions", [])
    return account


def load_state(directory: Path) -> tuple[list, dict, list]:
    history = _read_json(directory / "recommendation_history.json", [])
    history = [row for row in history if not row.get("synthetic")]
    portfolio = _read_json(directory / "portfolio.json", None)
    if not portfolio or portfolio.get("synthetic"):
        portfolio = {"experimental": True, "promoted": False, "real_money": False,
                     "model_version": VERSION, "accounts": empty_accounts()}
    portfolio.setdefault("settled_through", None)
    accounts = portfolio.setdefault("accounts", empty_accounts())
    for name in ACCOUNTS:
        accounts.setdefault(name, empty_accounts()[name])
        account = _ensure_account(accounts[name])
        account.setdefault("bought", False)
        account.setdefault("role", ROLES[name])
    transactions = _read_json(directory / "transactions.json", [])
    if not isinstance(transactions, list) or (transactions and transactions[0].get("synthetic")):
        transactions = []
    return history, portfolio, transactions


def write_status(directory: Path, now: datetime, status: str, signal, reason: str) -> None:
    write_json(directory, "status.json", {
        "model_version": VERSION, "experimental": True, "promoted": False, "real_money": False,
        "status": status, "signal": None if signal is None else str(pd.Timestamp(signal).date()),
        "reason": reason, "as_of": now.astimezone(TORONTO).isoformat(),
    })


def performance_view(accounts: dict) -> dict:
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


def save_state(directory: Path, history, portfolio, transactions, now: datetime) -> None:
    write_json(directory, "recommendation_history.json", history)
    write_json(directory, "portfolio.json", portfolio)
    write_json(directory, "transactions.json", transactions)
    write_json(directory, "performance.json", performance_view(portfolio["accounts"]))
    from . import config as cfg
    write_json(directory, "model_metadata.json", metadata(str(cfg.load()["holdout_start"].date()), now))


def _tx(transactions: list, account: str, kind: str, signal: str, **extra) -> None:
    row = {"account": account, "kind": kind, "signal": signal, **extra}
    row["id"] = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()[:16]
    if any(item["id"] == row["id"] for item in transactions):
        return
    transactions.append(row)


def _deploy_account(account: dict, name: str, tickers: list[str], record: dict, signal: str,
                    bars: dict, transactions: list, slots: int | None = None, exit_at=None) -> dict | None:
    if signal in account["entries_applied"]:
        return None
    if record.get("deployment") == "withheld_incomplete":
        account["entries_applied"].append(signal)
        _tx(transactions, name, "withheld", signal, entry=record["entry_date"])
        return {"deployment": "withheld", "filled": [], "unfilled": []}
    opens = {ticker: _field(bars.get(ticker), record["entry_date"], "Open") for ticker in tickers}
    result = schedule_buys(account, tickers, record["entry_date"], exit_at, opens, slots=slots, signal=signal)
    account["entries_applied"].append(signal)
    _tx(transactions, name, result["deployment"], signal, entry=record["entry_date"],
        filled=result["filled"], unfilled=result["unfilled"])
    return result


def _enter_session(portfolio: dict, transactions: list, history: list, bars: dict, day) -> None:
    """Open the baskets whose entry date is this session. Nothing later, and no closes."""
    accounts = portfolio["accounts"]
    day = pd.Timestamp(day).normalize()
    for record in history:
        if record.get("synthetic") or pd.Timestamp(record["entry_date"]).normalize() != day:
            continue
        signal = record["signal_date"]
        for name in ("consensus", "gbm_r", "gbm_rank", "reversal"):
            tickers = ([row["ticker"] for row in record["recommended"]] if name == "consensus"
                        else list(record.get("component_picks", {}).get(name, [])))
            _deploy_account(accounts[name], name, tickers, record, signal, bars, transactions,
                            exit_at=record["exit_date"])
        filled = any(position.get("signal") == signal for position in accounts["consensus"]["positions"])
        matched = accounts["XIU_matched"]
        if signal not in matched["entries_applied"]:
            if filled:
                _deploy_account(matched, "XIU_matched", ["XIU.TO"], record, signal, bars, transactions,
                                slots=1, exit_at=record["exit_date"])
            else:
                matched["entries_applied"].append(signal)
                _tx(transactions, "XIU_matched", "skipped", signal, entry=record["entry_date"])
        held = accounts["XIU"]
        if held.get("bought") or signal in held["entries_applied"] or not filled:
            continue
        result = _deploy_account(held, "XIU", ["XIU.TO"], record, signal, bars, transactions, slots=1, exit_at=None)
        if result and result["deployment"] == "filled":
            held["bought"] = True


def _mark_session(portfolio: dict, transactions: list, bars: dict, day) -> None:
    """Mark every account that has already started. Prices are checked inside mark_equity."""
    for name, account in portfolio["accounts"].items():
        if not account["positions"] and not account["equity_curve"]:
            continue
        closes = {position["ticker"]: _field(bars.get(position["ticker"]), day, "Close")
                  for position in account["positions"] if pd.Timestamp(position["entry"]) <= pd.Timestamp(day)}
        mark_equity(account, day, closes)
        _tx(transactions, name, "mark", str(pd.Timestamp(day).date()), date=str(pd.Timestamp(day).date()),
            equity=account["equity"], cash=account["cash"])


def settle(portfolio: dict, transactions: list, history: list, bars: dict, now: datetime,
           directory: Path | None = None) -> None:
    """Walk missed sessions in order. Each session's open is applied before its close.

    Progress is saved after every completed close, so a retry does not size a new
    basket with cash that Friday's sale has not yet returned.
    """
    local = now.astimezone(TORONTO)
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
        if is_trading_day(day):
            if local >= session_open(day):
                _enter_session(portfolio, transactions, history, bars, day)
            if local >= session_close(day):
                _mark_session(portfolio, transactions, bars, day)
                portfolio["settled_through"] = str(day.date())
                if directory is not None:
                    save_state(directory, history, portfolio, transactions, now)
            else:
                if directory is not None:
                    save_state(directory, history, portfolio, transactions, now)
                return
        day += pd.Timedelta(days=1)


def score_signal(fitted: dict, bars: dict, market: pd.DataFrame, signal, recorded_at: datetime) -> dict:
    from . import features, model
    stocks = {ticker: frame for ticker, frame in bars.items() if ticker != "XIU.TO"}
    data = features.build_dataset(stocks, market, cost=COST, hold_days=HOLD_DAYS, peers=features.load_peers())
    day = model.day_rows(data, pd.Timestamp(signal).normalize())
    if day.empty:
        raise RecommendError(f"no feature rows on {pd.Timestamp(signal).date()}")
    table = rank_table(score_day(fitted, day))
    features_on_day = day.copy()
    features_on_day.index = features_on_day.index.droplevel("Date")
    sectors = features.load_peers()
    return build_recommendation(signal, table, features_on_day, sectors, recorded_at, len(stocks))


def publish_card(directory: Path, history: list, fitted, bars, market, signal, now: datetime) -> tuple[str, str]:
    """Append one card. A second call for the same close keeps the first record."""
    signal_s = str(pd.Timestamp(signal).date())
    if any(row.get("signal_date") == signal_s for row in history):
        return "published", "already recorded"
    universe = [ticker for ticker in bars if ticker != "XIU.TO"]
    missing = missing_on(bars, signal, universe + ["XIU.TO"])
    if missing:
        return "stale", "incomplete session: " + ", ".join(missing)
    models_for = fitted if fitted is not None else fit_frozen()
    record = score_signal(models_for, bars, market, signal, now)
    append_history(history, record)
    write_json(directory, "latest_recommendations.json", record)
    return "published", ""


def write_examples(directory: Path | None = None) -> Path:
    directory = directory or EXAMPLE_DIR
    example = synthetic_example()
    write_json(directory, "latest_recommendations.json", example)
    write_json(directory, "recommendation_history.json", [example])
    write_json(directory, "portfolio.json", {"synthetic": True, "experimental": True, "accounts": empty_accounts()})
    write_json(directory, "performance.json", {"synthetic": True, "experimental": True, "accounts": empty_accounts()})
    write_json(directory, "model_metadata.json", {**spec(), "synthetic": True})
    return directory


def run(now: datetime | None = None, directory: Path | None = None, bars: dict | None = None,
        market: pd.DataFrame | None = None, fitted: dict | None = None) -> dict:
    """Score the week's close once it has happened, then fill and mark the book.

    Readiness is written to status.json. latest_recommendations.json is only
    the last real card, so a later waiting run cannot replace it.
    """
    now = now or datetime.now(TORONTO)
    if now.tzinfo is None:
        now = now.replace(tzinfo=TORONTO)
    directory = directory or REAL_DIR
    signal = next_signal(now)
    history, portfolio, transactions = load_state(directory)
    status, reason = readiness(now, None, signal)
    need_prices = bool(history) or status != "waiting"
    if need_prices and bars is None:
        bars, market = load_default_bars()
    if bars is not None:
        status, reason = readiness(now, prices_through(bars), signal)
    error = None
    try:
        if status == "ready":
            if bars is None or market is None:
                status, reason = "stale", "no prices are available for this close"
            else:
                status, reason = publish_card(directory, history, fitted, bars, market, signal, now)
        if bars is not None and history:
            settle(portfolio, transactions, history, bars, now, directory)
    except RecommendError as exc:
        error = str(exc)
        status, reason = "error", error
    save_state(directory, history, portfolio, transactions, now)
    write_status(directory, now, status, signal, reason)
    write_examples(directory / "examples")
    return {"status": status, "signal": str(signal.date()), "reason": reason,
            "error": error}
