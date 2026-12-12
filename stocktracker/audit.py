"""Timing audit: do the trades we test really enter and exit when we say, and
does training ever see an answer it could not have known yet?

Every number the backtest reports rests on three promises. This checks each
one against the actual dates in the data, not against how the code is meant to
behave:

1. LABEL TIMING   A row dated t is a trade that enters at the open of the next
                  trading day and exits at the close `hold_days` trading days
                  after t. The label is built by shifting each stock's own rows,
                  so a missing row in one stock silently moves its entry or exit
                  by a day. We compare each stock's actual dates with the
                  XIU trading calendar and count mismatches.
2. EMBARGO        When the model is retrained for a test block, every training
                  trade must already be finished by the close of the block's
                  first day. We take the folds the walk-forward really uses
                  (model.fold_plan), look up each training row's actual exit
                  date, and check the latest one. We also count how many rows
                  would have leaked with no embargo, to show it does something.
3. HOLDOUT        No trade in the development data exits on or after the locked
                  holdout date.

It also reports OVERLAPPING WEEKLY POSITIONS: a weekly trade bought on one
signal date and still open at the next signal date's entry. In normal weeks the
old position closes Friday and the new one opens Monday, so they never overlap.
In a week with a market holiday the 5-trading-day hold covers six weekdays and
ends on the next Monday, the same day the next batch is bought. The backtest
compounds each week as if it were separate money and does not know about that.

Finally it checks the live paper-trading logs against git history: every pick
must have been committed after the signal day's close and before the entry open.
"""

from __future__ import annotations

import subprocess
from io import StringIO

import numpy as np
import pandas as pd

from . import backtest, features, model
from .config import ROOT
from .features import TARGET


def trade_dates(calendar: pd.DatetimeIndex, signal: pd.Timestamp, hold: int):
    """(entry date, exit date) the rules imply for a signal at `signal`'s close."""
    i = calendar.searchsorted(signal, side="right")
    if i + hold - 1 >= len(calendar):
        return None, None
    return calendar[i], calendar[i + hold - 1]


def actual_dates(bars: dict[str, pd.DataFrame], hold: int) -> pd.DataFrame:
    """For every (Date, ticker): the dates its label really uses, taken from
    that stock's own rows (this is what features.stock_features does)."""
    parts = []
    for t, df in bars.items():
        idx = pd.Series(df.index, index=df.index)
        parts.append(pd.DataFrame({"entry": idx.shift(-1), "exit": idx.shift(-hold)})
                     .assign(ticker=t).rename_axis("Date").reset_index())
    return pd.concat(parts).set_index(["Date", "ticker"]).sort_index()


def label_timing(bars: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex, hold: int,
                 holdout_start: pd.Timestamp) -> dict:
    """Stocks whose own rows put an entry or exit on a different day than the
    trading calendar says. Only labels that finish before the holdout count."""
    checked = bad_total = 0
    by_ticker = {}
    for t, df in bars.items():
        idx = df.index
        pos = calendar.get_indexer(idx)
        n = len(idx)
        if n <= hold:
            continue
        k = np.arange(n - hold)
        live = idx[k + hold] < holdout_start
        k = k[live]
        bad = ((pos[k] < 0) | (pos[k + 1] < 0) | (pos[k + hold] < 0)
               | (pos[k + 1] - pos[k] != 1) | (pos[k + hold] - pos[k] != hold))
        checked += len(k)
        if bad.any():
            bad_total += int(bad.sum())
            first = k[bad][0]
            by_ticker[t] = {"mismatched": int(bad.sum()), "first_signal_date": str(idx[first].date())}
    return {"hold_days": hold, "labels_checked": int(checked), "mismatched": int(bad_total),
            "by_ticker": by_ticker}


def fold_audit(dev: pd.DataFrame, bars: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex,
               hold: int, min_train_days: int, step_days: int, holdout_start: pd.Timestamp) -> dict:
    """The embargo and holdout promises, folded exactly as walk_forward folds."""
    labelled = dev.dropna(subset=[TARGET])
    d = labelled.index.get_level_values("Date")
    dates = d.unique().sort_values()
    first = model.first_test_index(dates, min_train_days, None)
    folds = model.fold_plan(dates, first, step_days, hold)

    act = actual_dates(bars, hold).reindex(labelled.index)
    exit_ = act["exit"]
    out, violations, leaked_without = [], 0, 0
    for f in folds:
        train = d < f["train_before"]
        latest_exit = exit_[train].max()
        ok = bool(latest_exit <= f["block_start"])
        violations += (not ok)
        slack = int(calendar.searchsorted(f["block_start"]) - calendar.searchsorted(latest_exit))
        naive = d < f["block_start"]                 # what training would use with no embargo
        leaked = int((exit_[naive] > f["block_start"]).sum())
        leaked_without += leaked
        test = (d >= f["block_start"]) & (d <= f["block_end"])
        out.append({"block_start": str(f["block_start"].date()), "block_end": str(f["block_end"].date()),
                    "train_rows": int(train.sum()), "test_rows": int(test.sum()),
                    "latest_training_signal": str(d[train].max().date()),
                    "latest_training_exit": str(latest_exit.date()),
                    "ok": ok, "slack_trading_days": slack, "rows_that_would_leak_without_embargo": leaked})
    starts = [pd.Timestamp(o["block_start"]) for o in out]
    ends = [pd.Timestamp(o["block_end"]) for o in out]
    disjoint = all(ends[i] < starts[i + 1] for i in range(len(out) - 1))

    entry, ex = act["entry"], act["exit"]
    bad_order = int(((entry <= labelled.index.get_level_values("Date")) | (ex < entry)).sum())
    past = ex[ex.notna()]
    holdout_hits = int((past >= holdout_start).sum())
    return {"hold_days": hold, "folds": len(out), "embargo_violations": int(violations),
            "tightest_slack_trading_days": min((o["slack_trading_days"] for o in out), default=None),
            "rows_that_would_leak_without_embargo_total": int(leaked_without),
            "test_blocks_disjoint": bool(disjoint),
            "entry_not_after_signal_or_exit_before_entry": bad_order,
            "labelled_rows_exiting_in_holdout": holdout_hits,
            "first_test_day": str(dates[first].date()), "last_labelled_day": str(dates[-1].date()),
            "detail": out}


def weekly_overlaps(calendar: pd.DatetimeIndex, test_dates: pd.DatetimeIndex, hold: int) -> dict:
    """Consecutive weekly signal dates whose positions are open at the same time."""
    sig = backtest.weekly_signal_dates(test_dates)
    legs = [(s, *trade_dates(calendar, s, hold)) for s in sig]
    legs = [x for x in legs if x[1] is not None]
    overlaps, idle = [], []
    for (s1, e1, x1), (s2, e2, x2) in zip(legs, legs[1:]):
        if e2 <= x1:
            overlaps.append({"signal_dates": [str(s1.date()), str(s2.date())],
                             "first_exit": str(x1.date()), "second_entry": str(e2.date()),
                             "days_both_open": int(calendar.searchsorted(x1) - calendar.searchsorted(e2) + 1)})
        else:
            idle.append(int(calendar.searchsorted(e2) - calendar.searchsorted(x1) - 1))
    not_friday = [str(s.date()) for s in sig if s.dayofweek != 4]
    week_last = {s: calendar[calendar.to_period("W-FRI") == s.to_period("W-FRI")].max() for s in sig}
    # The final test week can be cut short where development data stops (the last days are
    # unlabelled because their trades finish inside the holdout); that is not a mistake.
    cut = [s for s in sig if s != week_last[s] and s == test_dates[-1]]
    week_end_ok = all(s == week_last[s] for s in sig if s not in cut)
    return {"hold_days": hold, "signal_dates": len(sig), "overlapping_pairs": len(overlaps),
            "share_of_weeks_overlapping": round(len(overlaps) / max(len(legs) - 1, 1), 4),
            "idle_trading_days_between_trades": {str(k): int(v) for k, v in
                                                 pd.Series(idle).value_counts().sort_index().items()} if idle else {},
            "non_friday_signal_dates": not_friday, "signal_dates_are_last_trading_day_of_week": bool(week_end_ok),
            "final_week_cut_short_by_holdout": [str(x.date()) for x in cut],
            "overlaps": overlaps}


def same_ticker_overlaps(preds: pd.DataFrame, calendar: pd.DatetimeIndex, hold: int, top_n: int,
                         min_prob: float | None) -> dict:
    """Of the overlapping weekly pairs, how often is the SAME stock held in both
    legs (so one stock is double-sized for a day) under the backtest's pick rule."""
    sig = backtest.weekly_signal_dates(preds.index.get_level_values("Date").unique())
    day = preds[preds.index.get_level_values("Date").isin(sig)]
    picks = {}
    for date, rows in day.groupby(level="Date"):
        top = rows if min_prob is None else rows[rows["prob"] >= min_prob]
        picks[date] = set(top.nlargest(top_n, "prob").index.get_level_values("ticker"))
    legs = [(s, *trade_dates(calendar, s, hold)) for s in sig]
    pairs = shared = 0
    for (s1, e1, x1), (s2, e2, x2) in zip(legs, legs[1:]):
        if x1 is not None and e2 is not None and e2 <= x1:
            pairs += 1
            shared += bool(picks.get(s1, set()) & picks.get(s2, set()))
    return {"overlapping_pairs": pairs, "pairs_with_the_same_stock_in_both": shared}


# ---- live paper logs ------------------------------------------------------------------------

def _git(args, cwd) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
        return r.stdout
    except Exception:
        return None


def first_committed(path: str, cwd=ROOT) -> dict | str:
    """(signal_date, model, ticker) -> time of the first commit that contained it.
    Returns a string explaining why it could not be done."""
    if _git(["rev-parse", "--git-dir"], cwd) is None:
        return "not a git checkout"
    if (_git(["rev-parse", "--is-shallow-repository"], cwd) or "").strip() == "true":
        return "shallow clone: no history to read"
    log = _git(["log", "--reverse", "--format=%H %cI", "--", path], cwd) or ""
    seen = {}
    for line in log.splitlines():
        h, when = line.split(" ", 1)
        txt = _git(["show", f"{h}:{path}"], cwd)
        if not txt:
            continue
        df = pd.read_csv(StringIO(txt), dtype=str)
        for key in zip(df["signal_date"], df["model"], df["ticker"]):
            seen.setdefault(key, when)
    return seen


def paper_audit(calendar: pd.DatetimeIndex, paper_dir=None, cwd=ROOT) -> dict:
    paper_dir = paper_dir or ROOT / "paper"
    tz = "America/Toronto"
    out = {"styles": {}}
    for p in sorted(paper_dir.glob("*.csv")):
        log = pd.read_csv(p, dtype=str)
        rec = {"rows": int(len(log)), "entry_exit_checked": 0, "entry_mismatch": [], "exit_mismatch": [],
               "committed_after_entry_open": [], "committed_before_signal_close": [], "same_stock_overlaps": []}
        for _, r in log.iterrows():
            s, hold = pd.Timestamp(r["signal_date"]), int(r["hold_days"])
            e, x = trade_dates(calendar, s, hold)
            if isinstance(r.get("entry_date"), str) and e is not None:
                rec["entry_exit_checked"] += 1
                if r["entry_date"] != str(e.date()):
                    rec["entry_mismatch"].append([r["signal_date"], r["model"], r["ticker"], r["entry_date"], str(e.date())])
                if isinstance(r.get("exit_date"), str) and r["exit_date"] != str(x.date()):
                    rec["exit_mismatch"].append([r["signal_date"], r["model"], r["ticker"], r["exit_date"], str(x.date())])
        # same stock held twice at once, within one model
        done = log[log["entry_date"].notna()].copy()
        for (m, t), g in done.groupby(["model", "ticker"]):
            g = g.sort_values("signal_date")
            for (_, a), (_, b) in zip(g.iterrows(), g.iloc[1:].iterrows()):
                if b["entry_date"] <= a["exit_date"]:
                    rec["same_stock_overlaps"].append([m, t, a["signal_date"], b["signal_date"]])

        seen = first_committed(f"paper/{p.name}", cwd)
        if isinstance(seen, str):
            rec["commit_timing"] = f"skipped: {seen}"
        else:
            rec["commit_timing"] = "checked"
            for _, r in log.iterrows():
                key = (r["signal_date"], r["model"], r["ticker"])
                when = seen.get(key)
                if when is None:
                    continue
                when = pd.Timestamp(when).tz_convert(tz)
                s = pd.Timestamp(r["signal_date"])
                e, _ = trade_dates(calendar, s, int(r["hold_days"]))
                close = s.tz_localize(tz) + pd.Timedelta(hours=16)
                if e is not None and when >= e.tz_localize(tz) + pd.Timedelta(hours=9, minutes=30):
                    rec["committed_after_entry_open"].append([*key, str(when)])
                if when < close:
                    rec["committed_before_signal_close"].append([*key, str(when)])
        rec["ok"] = not (rec["entry_mismatch"] or rec["exit_mismatch"] or rec["committed_after_entry_open"]
                         or rec["committed_before_signal_close"])
        out["styles"][p.stem] = rec
    out["ok"] = all(r["ok"] for r in out["styles"].values())
    return out


# ---- everything ------------------------------------------------------------------------------

def run(proj, settings: dict, step_days: int | None = None, with_paper: bool = True) -> dict:
    """Audit the data and folds the leaderboard uses. `proj` is a cli.Project."""
    calendar = proj.market.index
    holdout = settings["holdout_start"]
    step = step_days or settings["leaderboard_step_days"]
    res = {"holdout_start": str(holdout.date()), "step_days": step, "min_train_days": settings["min_train_days"],
           "labels": {}, "folds": {}, "weekly": {}}
    for hold in sorted({s.hold_days for s in settings["styles"].values()}):
        res["labels"][str(hold)] = label_timing(proj.bars, calendar, hold, holdout)
        dev = proj.dev(hold)
        res["folds"][str(hold)] = fold_audit(dev, proj.bars, calendar, hold, settings["min_train_days"],
                                             step, holdout)
    for style in settings["styles"].values():
        if style.weekly:
            f = res["folds"][str(style.hold_days)]
            test_dates = calendar[(calendar >= pd.Timestamp(f["first_test_day"]))
                                  & (calendar <= pd.Timestamp(f["last_labelled_day"]))]
            res["weekly"][style.name] = weekly_overlaps(calendar, test_dates, style.hold_days)
    if with_paper:
        res["paper"] = paper_audit(calendar)

    problems = []
    for hold, lab in res["labels"].items():
        if lab["mismatched"]:
            problems.append(f"hold {hold}: {lab['mismatched']} labels have an entry or exit on the wrong day "
                            f"({len(lab['by_ticker'])} stocks)")
    for hold, f in res["folds"].items():
        if f["embargo_violations"]:
            problems.append(f"hold {hold}: {f['embargo_violations']} folds train on a trade that is still open")
        if not f["test_blocks_disjoint"]:
            problems.append(f"hold {hold}: test blocks overlap")
        if f["entry_not_after_signal_or_exit_before_entry"]:
            problems.append(f"hold {hold}: {f['entry_not_after_signal_or_exit_before_entry']} labels enter before the signal or exit before entry")
        if f["labelled_rows_exiting_in_holdout"]:
            problems.append(f"hold {hold}: {f['labelled_rows_exiting_in_holdout']} labelled trades exit inside the holdout")
    if with_paper and not res["paper"]["ok"]:
        problems.append("paper logs: see reports/audit.json (paper)")
    findings = [f"{name}: {w['overlapping_pairs']} of {w['signal_dates'] - 1} weekly pairs overlap "
                f"({w['share_of_weeks_overlapping']:.1%})" for name, w in res["weekly"].items() if w["overlapping_pairs"]]
    res.update(ok=not problems, problems=problems, findings=findings)
    return res


def print_report(r: dict):
    print(f"Timing audit: {'OK' if r['ok'] else 'PROBLEMS FOUND'} (holdout {r['holdout_start']}, "
          f"folds every {r['step_days']} days)")
    for hold, lab in r["labels"].items():
        f = r["folds"][hold]
        print(f"  hold {hold}d: labels checked {lab['labels_checked']:,}, wrong-day {lab['mismatched']} | "
              f"folds {f['folds']}, embargo violations {f['embargo_violations']}, "
              f"tightest slack {f['tightest_slack_trading_days']} trading days, "
              f"rows that would leak with no embargo {f['rows_that_would_leak_without_embargo_total']:,} | "
              f"exits in holdout {f['labelled_rows_exiting_in_holdout']}")
    for name, w in r["weekly"].items():
        print(f"  {name}: {w['signal_dates']} signal dates, overlapping pairs {w['overlapping_pairs']} "
              f"({w['share_of_weeks_overlapping']:.1%}), idle days between trades {w['idle_trading_days_between_trades']}")
        for o in w["overlaps"][:8]:
            print(f"      {o['signal_dates'][0]} -> {o['signal_dates'][1]}: first exit {o['first_exit']}, "
                  f"second entry {o['second_entry']}")
    if "paper" in r:
        for name, p in r["paper"]["styles"].items():
            print(f"  paper/{name}: {p['rows']} rows, entry/exit checked {p['entry_exit_checked']}, "
                  f"commit timing {p['commit_timing']}, late {len(p['committed_after_entry_open'])}, "
                  f"early {len(p['committed_before_signal_close'])}, same-stock overlaps {len(p['same_stock_overlaps'])}")
    for m in r["problems"]:
        print(f"  PROBLEM {m}")
