"""One funded account, replayed from timestamped scores and adjusted bars.

`backtest.run` is unchanged. It still treats every weekly signal as its own
pile of money, so two baskets that are open on the same day are both counted
in full. The leaderboard and the ECHO report stay on that method so older
numbers can be compared. This module is the other question: what one account
could have earned.

Rules, fixed before any new result is read:
  * Keep the weekly signal calendar (last session of each week).
  * Buy at the next open, sell at the close `hold_days` sessions later,
    on the XIU calendar.
  * Skip a signal whose entry is on or before the previous basket's planned
    exit. A sale at that day's close cannot pay for a buy at that day's open.
  * Five equal slots (or however many `top_n` says). A name that has no open
    stays in cash. Do not replace it with the next name on the list.
  * Higher score wins. A tie goes to the ticker that sorts first.
  * Charge the round-trip cost once, on the entry notional. Cash earns nothing.
  * No leverage. Cash is never negative.
  * Development only. A score dated on or after the holdout, or a trade that
    would exit then, is refused.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import audit, backtest, fingerprint
from .config import ROOT

XIU_CONVENTION = (
    "XIU is bought at the first filled entry's open and sold at the last "
    "filled exit's close. One round trip of the same cost is charged on the "
    "entry notional. Cash earns nothing. The leaderboard instead measures XIU "
    "from the first signal close to the last signal close."
)

DISCREPANCY = [
    "Fills use the actual open and close, not ratios of a rounded wealth curve.",
    "A week whose entry falls on or before the prior planned exit is skipped and recorded.",
    "The round-trip cost is charged once on each filled notional.",
    "A slot with no open stays in cash; the next name on the list is not substituted.",
    "Equity is marked every session from the first entry through the last exit, including days with no trade.",
    "XIU uses that same entry open and exit close, not the signal-close window.",
]


class ReplayError(ValueError):
    pass


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _px(bars: dict, ticker: str, date, field: str):
    df = bars.get(ticker)
    if df is None or date not in df.index:
        return None
    value = df.at[date, field]
    if pd.isna(value) or value <= 0:
        return None
    return float(value)


def select(day: pd.DataFrame, top_n: int, score: str = "prob") -> list[str]:
    """Highest score first. Equal scores break toward the earlier ticker.
    Names with no score are not eligible."""
    if day.empty or score not in day.columns:
        return []
    df = day.reset_index()
    if "ticker" not in df.columns:
        df = df.rename(columns={df.columns[0]: "ticker"})
    df = df[df[score].notna()]
    df = df.sort_values([score, "ticker"], ascending=[False, True], kind="mergesort")
    return list(df["ticker"].head(top_n))


def _signals(preds: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(preds.index.get_level_values("Date").unique())
    dates = dates[dates.isin(calendar)]
    if len(dates) == 0:
        return pd.DatetimeIndex([])
    return backtest.weekly_signal_dates(dates.sort_values())


def plan(preds: pd.DataFrame, calendar: pd.DatetimeIndex, hold_days: int, top_n: int,
         holdout_start: pd.Timestamp | None, score: str = "prob") -> tuple[list[dict], list[dict]]:
    """Accepted and rejected signals. Acceptance uses the calendar only, so
    every model that shares the calendar gets the same weeks."""
    if holdout_start is not None:
        dated = preds.index.get_level_values("Date")
        if (dated >= holdout_start).any():
            raise ReplayError("scores include the locked holdout; replay stays on the development period")
    accepted, rejected = [], []
    last_exit = None
    for sig in _signals(preds, calendar):
        entry, exit_ = audit.trade_dates(calendar, pd.Timestamp(sig), hold_days)
        if entry is None or exit_ is None:
            rejected.append({"signal": pd.Timestamp(sig), "entry": None, "planned_exit": None,
                             "status": "rejected", "reason": "calendar ends before the hold finishes",
                             "picks": ""})
            continue
        if holdout_start is not None and (entry >= holdout_start or exit_ >= holdout_start):
            raise ReplayError("this trade would exit inside the locked holdout")
        if last_exit is not None and entry <= last_exit:
            reason = ("entry open is the same day as the prior exit close; that sale cannot fund this buy"
                      if entry == last_exit else
                      "prior basket still open at the entry open")
            rejected.append({"signal": pd.Timestamp(sig), "entry": entry, "planned_exit": exit_,
                             "status": "rejected", "reason": reason, "picks": ""})
            continue
        day = preds.xs(sig, level="Date", drop_level=False)
        # xs keeps a one-level index when the date is present; normalise to tickers.
        if isinstance(day.index, pd.MultiIndex):
            day = day.reset_index(level="Date", drop=True)
        picks = select(day, top_n, score)
        accepted.append({"signal": pd.Timestamp(sig), "entry": entry, "planned_exit": exit_,
                         "status": "accepted", "reason": "", "picks": picks})
        last_exit = exit_
    return accepted, rejected


def _resolve(picks: list[str], signal, entry, planned_exit, bars, calendar,
            holdout_start=None) -> list[dict]:
    rows = []
    for rank, ticker in enumerate(picks, start=1):
        entry_px = _px(bars, ticker, entry, "Open")
        base = {"signal": signal, "ticker": ticker, "rank": rank, "entry": entry,
                "planned_exit": planned_exit, "exit": None, "entry_px": entry_px,
                "exit_px": None, "shares": 0.0, "notional": 0.0, "cost_paid": 0.0,
                "status": "unfilled", "note": ""}
        if entry_px is None:
            base["note"] = "missing entry open"
            rows.append(base)
            continue
        exit_date, exit_px = None, None
        i0 = int(calendar.searchsorted(planned_exit))
        for day in calendar[i0:]:
            if holdout_start is not None and day >= holdout_start:
                break
            px = _px(bars, ticker, day, "Close")
            if px is not None:
                exit_date, exit_px = day, px
                break
        if exit_date is None:
            # The open was real. Do not relabel that name as if it was never entered.
            base["status"] = "unresolved_exit"
            base["note"] = ("no exit close before the locked holdout"
                            if holdout_start is not None else
                            "no exit close on or after the planned exit")
            rows.append(base)
            continue
        base.update(exit=exit_date, exit_px=exit_px, status="pending")
        if exit_date != planned_exit:
            base["note"] = "exit delayed; the planned close was missing"
        rows.append(base)
    return rows


def _mark_book(fills: list[dict], calendar: pd.DatetimeIndex, capital: float, cost: float,
               slots_for) -> pd.DataFrame:
    """Walk sessions. Buy at the open from cash already in hand. Sell at the close."""
    pending = [f for f in fills if f["status"] == "pending"]
    if not pending:
        return pd.DataFrame(columns=["cash", "position_value", "equity", "exposure", "idle_cash", "drawdown"])
    start = min(f["entry"] for f in pending)
    end = max(f["exit"] for f in pending)
    days = calendar[(calendar >= start) & (calendar <= end)]
    cash = float(capital)
    held: list[dict] = []
    rows = []
    for day in days:
        opening = [f for f in pending if f["entry"] == day and f["status"] == "pending"]
        if opening:
            n_slots = slots_for(opening[0]["signal"])
            slot = cash / n_slots if n_slots else 0.0
            for f in opening:
                budget = slot / (1 + cost) if cost > -1 else 0.0
                if budget <= 1e-9:
                    f["status"] = "unfilled"
                    f["note"] = (f["note"] + "; " if f["note"] else "") + "no free cash at the open"
                    continue
                f["notional"] = budget
                f["cost_paid"] = budget * cost
                f["shares"] = budget / f["entry_px"]
                f["status"] = "filled"
                f["last_px"] = f["entry_px"]
                cash -= budget + f["cost_paid"]
                held.append(f)
        still = []
        position_value = 0.0
        for f in held:
            if day >= f["exit"]:
                cash += f["shares"] * f["exit_px"]
                continue
            px = _px(f["_bars"], f["ticker"], day, "Close")
            if px is None:
                px = f["last_px"]
            else:
                f["last_px"] = px
            position_value += f["shares"] * px
            still.append(f)
        held = still
        equity = cash + position_value
        if cash < -1e-6:
            raise ReplayError(f"cash went negative on {day.date()}")
        if position_value > equity + 1e-4:
            raise ReplayError(f"exposure exceeded equity on {day.date()}")
        rows.append({"date": day, "cash": cash, "position_value": position_value, "equity": equity})
    daily = pd.DataFrame(rows).set_index("date")
    # The account starts at `capital`, so a loss on the first session is a
    # drawdown from that cash, not from a peak that begins after the loss.
    peak = daily["equity"].cummax().clip(lower=float(capital))
    daily["drawdown"] = daily["equity"] / peak - 1
    daily["exposure"] = daily["position_value"] / daily["equity"]
    daily["idle_cash"] = daily["cash"] / daily["equity"]
    return daily


def _book(accepted, bars, calendar, capital, cost, picks_of, holdout_start=None):
    """picks_of(signal_row) -> (list of tickers, slot count)."""
    fills = []
    for sig in accepted:
        names, _slots = picks_of(sig)
        resolved = _resolve(names, sig["signal"], sig["entry"], sig["planned_exit"], bars, calendar,
                            holdout_start)
        for row in resolved:
            row["_bars"] = bars
            row["_slots"] = _slots
        fills.extend(resolved)
    daily = _mark_book(fills, calendar, capital, cost, slots_for=lambda signal: next(
        f["_slots"] for f in fills if f["signal"] == signal))
    for row in fills:
        row.pop("_bars", None)
        row.pop("_slots", None)
        row.pop("last_px", None)
    return fills, daily


def _stats(daily: pd.DataFrame, capital: float, fills: list[dict], accepted: list[dict]) -> dict:
    if daily.empty:
        return {"capital": capital, "total_return": 0.0, "cagr": 0.0, "max_drawdown": 0.0,
                "sharpe_daily": float("nan"), "elapsed_calendar_days": 0, "ending_equity": capital,
                "min_cash": capital, "max_exposure": 0.0, "filled": 0, "turnover": float("nan")}
    equity = daily["equity"]
    change = equity.pct_change()
    change.iloc[0] = equity.iloc[0] / capital - 1
    span = max(int((equity.index[-1] - equity.index[0]).days), 1)
    growth = equity.iloc[-1] / capital
    sd = float(change.std())
    filled = [f for f in fills if f["status"] == "filled"]
    names = []
    for sig in accepted:
        got = {f["ticker"] for f in filled if f["signal"] == sig["signal"]}
        names.append(got)
    turned = [1 - len(a & b) / len(a | b) if a | b else 0.0 for a, b in zip(names, names[1:])]
    return {
        "capital": capital,
        "total_return": float(growth - 1),
        "cagr": float(growth ** (365.25 / span) - 1),
        "max_drawdown": float(daily["drawdown"].min()),
        "sharpe_daily": float(change.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
        "elapsed_calendar_days": span,
        "ending_equity": float(equity.iloc[-1]),
        "min_cash": float(daily["cash"].min()),
        "max_exposure": float(daily["exposure"].max()),
        "filled": len(filled),
        "turnover": float(np.mean(turned)) if turned else float("nan"),
    }


def _xiu(market: pd.DataFrame, fills: list[dict], cost: float) -> dict | None:
    filled = [f for f in fills if f["status"] == "filled"]
    if not filled:
        return None
    entry = min(f["entry"] for f in filled)
    exit_ = max(f["exit"] for f in filled)
    entry_open = float(market.at[entry, "Open"])
    exit_close = float(market.at[exit_, "Close"])
    gross = exit_close / entry_open - 1
    net = (exit_close / entry_open) / (1 + cost) - 1
    return {"convention": XIU_CONVENTION, "entry": entry, "exit": exit_,
            "entry_open": entry_open, "exit_close": exit_close,
            "gross_return": float(gross), "net_return": float(net)}


def week_returns(daily: pd.DataFrame, capital: float) -> pd.Series:
    """One return per week inside the marked window, including weeks that were all cash.
    The week ends on the last marked session of that week. Not annualised."""
    if daily.empty:
        return pd.Series(dtype=float)
    ends = backtest.weekly_signal_dates(pd.DatetimeIndex(daily.index))
    equity = daily["equity"]
    prev = float(capital)
    out = {}
    for day in ends:
        have = equity.index[equity.index <= day]
        if len(have) == 0:
            continue
        value = float(equity.loc[have[-1]])
        out[have[-1]] = value / prev - 1
        prev = value
    return pd.Series(out, dtype=float)


def replay(preds: pd.DataFrame, bars: dict, market: pd.DataFrame, *,
           hold_days: int = 5, top_n: int = 5, cost: float = 0.001,
           capital: float = 100_000.0, holdout_start: pd.Timestamp | None = None,
           score: str = "prob") -> dict:
    """Replay one account. Also replay an equal-weight book of every eligible
    name on the same accepted weeks, as the no-skill control."""
    if not isinstance(preds.index, pd.MultiIndex) or list(preds.index.names) != ["Date", "ticker"]:
        raise ReplayError("predictions must be indexed by (Date, ticker)")
    preds = preds.copy()
    preds.index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(preds.index.get_level_values("Date")),
         preds.index.get_level_values("ticker")],
        names=["Date", "ticker"])
    calendar = pd.DatetimeIndex(pd.to_datetime(market.index)).sort_values()
    accepted, rejected = plan(preds, calendar, hold_days, top_n, holdout_start, score)

    def model_picks(sig):
        return sig["picks"], top_n

    def universe_picks(sig):
        day = preds.xs(sig["signal"], level="Date")
        if isinstance(day.index, pd.MultiIndex):
            day = day.reset_index(level="Date", drop=True)
        names = select(day, len(day), score)
        return names, max(len(names), 1)

    fills, daily = _book(accepted, bars, calendar, capital, cost, model_picks, holdout_start)
    u_fills, u_daily = _book(accepted, bars, calendar, capital, cost, universe_picks, holdout_start)
    stats = _stats(daily, capital, fills, accepted)
    stats.update({"cost": cost, "hold_days": hold_days, "top_n": top_n,
                  "signals": len(accepted) + len(rejected), "accepted": len(accepted),
                  "rejected": len(rejected),
                  "unfilled": sum(1 for f in fills if f["status"] == "unfilled"),
                  "unresolved_exits": sum(1 for f in fills if f["status"] == "unresolved_exit")})
    ledger = pd.DataFrame(fills)
    signals = pd.DataFrame([{**s, "picks": ",".join(s["picks"]) if isinstance(s["picks"], list) else s["picks"]}
                            for s in accepted + rejected])
    if len(signals):
        signals = signals.sort_values("signal")
    manifest = {
        "protocol": "funded-replay-v1",
        "holdout_locked": holdout_start is not None,
        "holdout_start": None if holdout_start is None else str(pd.Timestamp(holdout_start).date()),
        "revision": _git_rev(),
        "env": fingerprint.env(),
        "preds_hash": fingerprint.frame(preds[[score]].rename(columns={score: "prob"}), decimals=9),
        "cost": cost, "hold_days": hold_days, "top_n": top_n, "capital": capital,
        "xiu_cost_convention": XIU_CONVENTION,
        "why_this_differs_from_the_rounded_curve_approximation": DISCREPANCY,
    }
    return {"stats": stats, "xiu": _xiu(market, fills, cost),
            "universe_stats": _stats(u_daily, capital, u_fills, accepted),
            "daily": daily, "universe_daily": u_daily,
            "ledger": ledger, "signals": signals,
            "week_returns": week_returns(daily, capital),
            "manifest": manifest}


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(value).date())
    if isinstance(value, (np.floating, float)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def save_run(result: dict, directory: Path) -> Path:
    """Write the ledger next to the historical reports, without replacing them."""
    directory = Path(directory)
    forbidden = {"leaderboard.json", "echo_experiment.json", "final_test.json", "reproducibility.json"}
    if directory.name in forbidden or any(p.name in forbidden for p in directory.parents):
        raise ReplayError(f"refusing to write a funded replay over {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"stats": result["stats"], "xiu": result["xiu"],
               "universe_stats": result["universe_stats"], "manifest": result["manifest"]}
    (directory / "summary.json").write_text(json.dumps(_jsonable(payload), indent=2) + "\n")
    for name in ("ledger", "signals", "daily", "universe_daily"):
        frame = result[name]
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(directory / f"{name}.csv")
    result["week_returns"].to_csv(directory / "week_returns.csv", header=["return"])
    return directory
