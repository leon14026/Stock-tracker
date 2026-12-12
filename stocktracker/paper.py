"""Paper trading: fake-money trades, logged every day, scored against what
really happened. One log per trading style (paper/<style>.csv), with a row per
(signal date, model, stock), so every model is tracked live side by side.

This is the truest test there is: none of these days existed when the model
was built.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from . import features, model, models, trackers
from .config import ROOT

PAPER_DIR = ROOT / "paper"
COLUMNS = ["signal_date", "model", "ticker", "prob", "hold_days", "entry_date",
           "entry_open", "exit_date", "exit_close", "ret_pct"]


def all_models(settings: dict) -> list[str]:
    return (list(settings["models"]) + list(settings.get("foundation_models", []))
            + list(settings.get("news_models", [])))


def log_path(style_name: str):
    return PAPER_DIR / f"{style_name}.csv"


def load_log(style_name: str) -> pd.DataFrame:
    p = log_path(style_name)
    if p.exists():
        return pd.read_csv(p, dtype={"signal_date": str, "entry_date": str, "exit_date": str})
    return pd.DataFrame(columns=COLUMNS)


def update(bars: dict[str, pd.DataFrame], settings: dict) -> int:
    """Fill in prices and returns for trades whose exit day has closed."""
    filled = 0
    for style in settings["styles"].values():
        log = load_log(style.name)
        if log.empty:
            continue
        for i, r in log[log["ret_pct"].isna()].iterrows():
            b = bars.get(r["ticker"])
            if b is None:
                continue
            nxt = b[b.index > pd.Timestamp(r["signal_date"])]
            hold = int(r["hold_days"])
            if len(nxt) < hold:
                continue  # trade not finished yet
            entry, exit_ = nxt["Open"].iloc[0], nxt["Close"].iloc[hold - 1]
            log.loc[i, "entry_date"] = str(nxt.index[0].date())
            log.loc[i, "exit_date"] = str(nxt.index[hold - 1].date())
            log.loc[i, "entry_open"] = round(float(entry), 4)
            log.loc[i, "exit_close"] = round(float(exit_), 4)
            log.loc[i, "ret_pct"] = round((exit_ / entry - 1) * 100 - settings["cost"] * 100, 4)
            filled += 1
        log.to_csv(log_path(style.name), index=False)
    return filled


def can_still_enter(last: pd.Timestamp, now: pd.Timestamp | None = None) -> bool:
    """Picks made from the close of `last` must be logged BEFORE the next open
    (9:30 Toronto time). Logging later would let the log 'know' the entry
    price, which is cheating, even with fake money."""
    now = now or pd.Timestamp.now(tz="America/Toronto")
    now = now.tz_localize(None) if now.tzinfo else now
    next_open = (last + pd.offsets.BDay(1)).normalize() + pd.Timedelta(hours=9, minutes=30)
    return now < next_open


def hn_ready(last: pd.Timestamp, now: pd.Timestamp | None = None) -> bool:
    """hn_sun decides as late as possible: for a Friday signal, from Sunday noon
    (its news window closes then, see news.trading_date). Earlier runs leave
    it out; the Sunday-evening run logs it, still before Monday's open.
    (hn, the Friday-close variant, picks right after Friday's close.)"""
    if last.dayofweek != 4:
        return True
    now = now or pd.Timestamp.now(tz="America/Toronto")
    now = now.tz_localize(None) if now.tzinfo else now
    from .news import WEEKEND_CUTOFF_HOUR
    return now >= last.normalize() + pd.Timedelta(days=2, hours=WEEKEND_CUTOFF_HOUR)


def new_signals(dataset_for: Callable[[int], pd.DataFrame], settings: dict,
                force_weekly: bool = False, now: pd.Timestamp | None = None) -> dict[str, int]:
    """Log today's picks for every style that trades today, from every model.

    Daily styles trade every day. Weekly styles decide after Friday's close
    (or any day with force_weekly, e.g. when Friday was a holiday).
    """
    PAPER_DIR.mkdir(exist_ok=True)
    datasets, fitted, added = {}, {}, {}
    for style in settings["styles"].values():
        ds = datasets.setdefault(style.hold_days, dataset_for(style.hold_days))
        last = ds.index.get_level_values("Date").max()
        if not can_still_enter(last, now):
            continue  # market already opened after this close
        if style.weekly and last.dayofweek != 4 and not force_weekly:
            continue
        log = load_log(style.name)
        # Only models with no picks logged for this date yet: a model added
        # later (or a forecast that finished late) can still join the day,
        # but nothing already logged is ever rewritten.
        done = set(log.loc[log["signal_date"] == str(last.date()), "model"])
        todo = [m for m in all_models(settings) if m not in done
                and not (m in models.NEWS_MODELS and not (style.weekly and (m != "hn_sun" or hn_ready(last, now))))]
        if not todo:
            continue
        today = model.day_rows(ds, last)
        rows = []
        for name in todo:
            key = (name, style.hold_days)
            if key not in fitted:
                fitted[key] = model.fit_full(ds, name, style.hold_days)
            prob = pd.Series(fitted[key].predict_proba(today[features.FEATURES])[:, 1],
                             index=today.index.get_level_values("ticker"))
            picks = prob[prob >= settings["min_prob"]].nlargest(style.top_n)
            for ticker, pr in picks.items():
                rows.append({"signal_date": str(last.date()), "model": name, "ticker": ticker,
                             "prob": round(float(pr), 4), "hold_days": style.hold_days})
        new = pd.DataFrame(rows, columns=COLUMNS)
        log = new if log.empty else pd.concat([log, new], ignore_index=True)
        log.to_csv(log_path(style.name), index=False)
        added[style.name] = len(rows)
    return added


def _window_return(bars: pd.DataFrame | None, entry, exit_) -> float | None:
    """Return in % from the open on the entry day to the close on the exit day
    (or the last close before it, if that fund was shut that day). None if the
    fund has no bar for the entry day, so we never guess."""
    if bars is None or bars.empty:
        return None
    entry, exit_ = pd.Timestamp(entry), pd.Timestamp(exit_)
    if entry not in bars.index:
        return None
    upto = bars.loc[:exit_]
    if upto.index[-1] < entry:
        return None
    return float((upto["Close"].iloc[-1] / bars.loc[entry, "Open"] - 1) * 100)


def benchmark_returns(done: pd.DataFrame, market: pd.DataFrame, settings: dict) -> dict:
    """XIU and each AI fund, bought and sold on the same days as the models'
    trades (one return per signal date, in %, no trading costs). Funds without
    a price file are left out; windows a fund can't cover are None."""
    wins = done[["signal_date", "entry_date", "exit_date"]].drop_duplicates("signal_date")
    sources = {"XIU": market}
    for t in settings.get("trackers", {}):
        sources[t] = trackers.load(t)
    out = {}
    for name, bars in sources.items():
        if bars is None:
            continue
        out[name] = {r.signal_date: _window_return(bars, r.entry_date, r.exit_date)
                     for r in wins.itertuples()}
    return out


def summary(settings: dict, market: pd.DataFrame) -> dict:
    """Per style: each model's live record, equity curve, and XIU over the
    same window; plus the featured model's latest picks."""
    out = {}
    for style in settings["styles"].values():
        log = load_log(style.name)
        if log.empty:
            continue
        done = log.dropna(subset=["ret_pct"])
        latest_date = log["signal_date"].max()
        latest = log[(log["signal_date"] == latest_date) &
                     (log["model"] == settings["featured_model"])]
        entry = {"description": style.describe(), "latest_signal": latest_date,
                 "latest_picks": latest[["ticker", "prob"]].to_dict("records"),
                 "open_trades": int(log["ret_pct"].isna().sum()), "models": {}}
        if not done.empty:
            per_date = done.groupby(["model", "signal_date"])["ret_pct"].mean() / 100
            dates = sorted(done["signal_date"].unique())
            for name in all_models(settings):
                t = done[done["model"] == name]["ret_pct"]
                if name not in per_date.index.get_level_values(0):
                    continue
                eq = (1 + per_date.loc[name].reindex(dates).fillna(0)).cumprod()
                entry["models"][name] = {
                    "trades": int(len(t)),
                    "win_rate": round(float((t > 0).mean()), 4),
                    "avg_net_pct": round(float(t.mean()), 4),
                    "total_pct": round(float((eq.iloc[-1] - 1) * 100), 2),
                    "equity": [round(float(v), 4) for v in eq]}
            first_entry = pd.Timestamp(done["entry_date"].min())
            last_exit = pd.Timestamp(done["exit_date"].max())
            m = market["Close"]
            before = m[m.index < first_entry]
            window = m[(m.index >= first_entry) & (m.index <= last_exit)]
            entry["dates"] = dates
            entry["start"], entry["end"] = str(first_entry.date()), str(last_exit.date())
            if len(window):
                base = before.iloc[-1] if len(before) else window.iloc[0]
                entry["xiu_total_pct"] = round(float((window.iloc[-1] / base - 1) * 100), 2)
            bench = benchmark_returns(done, market, settings)
            entry["benchmarks"] = {}
            for bname, rets in bench.items():
                r = pd.Series(rets).reindex(dates) / 100
                eq = (1 + r.fillna(0)).cumprod()  # a window the fund can't cover = cash
                entry["benchmarks"][bname] = {
                    "total_pct": round(float((eq.iloc[-1] - 1) * 100), 2),
                    "missing": int(r.isna().sum()),
                    "equity": [round(float(v), 4) for v in eq]}
            wins = done.drop_duplicates("signal_date").set_index("signal_date")
            entry["recent"] = [
                {"signal": d, "entry": wins.loc[d, "entry_date"], "exit": wins.loc[d, "exit_date"],
                 "models": {m: round(float(per_date.loc[m][d]) * 100, 3)
                            for m in per_date.index.get_level_values(0).unique()
                            if d in per_date.loc[m].index},
                 "bench": {b: (None if bench[b][d] is None else round(bench[b][d], 3))
                           for b in bench}}
                for d in dates[-6:]]
        out[style.name] = entry
    return out
