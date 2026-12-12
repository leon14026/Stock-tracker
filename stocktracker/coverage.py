"""Price coverage audit: is the history we are about to research complete?

WHY THIS EXISTS
    On 2026-12-12 we found that the Market Call step was re-downloading 2 years
    of prices into the same files as the 8-year research history, so 11 of the
    47 stocks had only ~1 year of rows before the holdout. Nothing failed and
    nothing warned. This check would have caught it: it looks at both price
    caches and fails loudly when a stock is short, has holes, or looks wrong.

WHAT IT CHECKS (thresholds in config/coverage.json)
    shared cache  data/<T>.csv           the research history (47 stocks + XIU)
    market call   data/market_call/<T>.csv   short histories for BNN's picks
    per file: duplicate or unordered dates, empty/negative prices, a start date
    later than expected (truncated), missing market days (holes) against the
    XIU trading calendar, one-day jumps big enough to be an unadjusted split,
    odd Open/High/Low/Close relationships, stale last date.
    across caches: do the two downloads agree where they overlap?

Hard failures stop the research steps (leaderboard, ECHO, freeze). Warnings are
reported but do not stop anything.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import data
from .config import ROOT

CONFIG_FILE = ROOT / "config" / "coverage.json"

DEFAULTS = {
    "late_listings": {},            # ticker -> first date it can exist (real new listings)
    "start_tolerance_days": 7,      # first row may be this many days after the expected start
    "max_missing_pct": 1.0,         # holes: market days with no row, % of the stock's own span
    "max_gap_days": 3,              # longest run of consecutive missing market days
    "max_stale_days": 6,            # last row older than this many calendar days = stale
    "warn_return": 0.40,            # one-day move worth a look
    "fail_return": 0.60,            # one-day move this big is almost surely an unadjusted split
    "ohlc_tolerance": 0.001,        # 0.1% slack when checking Low <= Open/Close <= High
    "cross_cache_warn": 0.001,      # shared vs market_call closes differing by more than 0.1%
}


def load_config(path=None) -> dict:
    path = path or CONFIG_FILE
    cfg = dict(DEFAULTS)
    if path.exists():
        cfg.update({k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")})
    return cfg


def _read(path):
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def check_bars(df: pd.DataFrame, calendar: pd.DatetimeIndex, expected_first: pd.Timestamp,
               today: pd.Timestamp, cfg: dict, market_days: bool = True) -> dict:
    """Facts about one price table, plus which of them are failures/warnings."""
    fail, warn = [], []
    n = len(df)
    rec = {"rows": n}
    if n == 0:
        return {**rec, "fail": ["empty file"], "warn": []}

    idx = df.index
    rec.update(first=str(idx[0].date()), last=str(idx[-1].date()))
    dup = int(idx.duplicated().sum())
    unordered = int((idx[1:] < idx[:-1]).sum())
    rec.update(duplicate_dates=dup, out_of_order=unordered)
    if dup:
        fail.append(f"{dup} duplicate dates")
    if unordered:
        fail.append(f"{unordered} dates out of order")

    px = df[["Open", "High", "Low", "Close"]]
    nan_cells = int(df[data.COLUMNS].isna().sum().sum())
    nonpos = int((px <= 0).sum().sum())
    rec.update(nan_cells=nan_cells, nonpositive_prices=nonpos)
    if nan_cells:
        fail.append(f"{nan_cells} empty cells")
    if nonpos:
        fail.append(f"{nonpos} zero or negative prices")

    tol = cfg["ohlc_tolerance"]
    bad_ohlc = int(((px["High"] < px["Low"] * (1 - tol))
                    | (px["Close"] > px["High"] * (1 + tol)) | (px["Close"] < px["Low"] * (1 - tol))
                    | (px["Open"] > px["High"] * (1 + tol)) | (px["Open"] < px["Low"] * (1 - tol))).sum())
    zero_vol = int((df["Volume"] <= 0).sum())
    rec.update(ohlc_inconsistent=bad_ohlc, zero_volume_days=zero_vol)
    if bad_ohlc:
        warn.append(f"{bad_ohlc} days where Open/High/Low/Close disagree")
    if zero_vol:
        warn.append(f"{zero_vol} zero-volume days")

    # Start date: a stock that begins late (and is not a known new listing) was truncated.
    late = (idx[0] - expected_first).days
    rec.update(expected_first=str(expected_first.date()), start_gap_days=int(late))
    if late > cfg["start_tolerance_days"]:
        fail.append(f"history starts {late} days after the expected {expected_first.date()} "
                    f"({n} rows): truncated")

    if market_days:
        # Holes: market days (XIU trades) inside this stock's own span with no row.
        span = calendar[(calendar >= idx[0]) & (calendar <= idx[-1])]
        missing = span.difference(idx)
        extra = idx.difference(calendar)
        pct = 100 * len(missing) / max(len(span), 1)
        longest = run = 0
        pos = {d: i for i, d in enumerate(span)}
        prev = None
        for d in missing:
            i = pos[d]
            run = run + 1 if prev is not None and i == prev + 1 else 1
            longest, prev = max(longest, run), i
        rec.update(missing_days=int(len(missing)), missing_pct=round(pct, 3), longest_gap=int(longest),
                   extra_days=int(len(extra)))
        if pct > cfg["max_missing_pct"]:
            fail.append(f"{len(missing)} market days missing ({pct:.2f}% of its span)")
        elif len(missing):
            warn.append(f"{len(missing)} market days missing (first {missing[0].date()})")
        if longest > cfg["max_gap_days"]:
            fail.append(f"{longest} market days missing in a row")
        if len(extra):
            warn.append(f"{len(extra)} dates the market calendar does not have")

    ret = df["Close"].pct_change().abs()
    if len(ret.dropna()):
        top = ret.idxmax()
        rec.update(max_abs_return=round(float(ret.max()), 4), max_abs_return_date=str(top.date()))
        if ret.max() > cfg["fail_return"]:
            fail.append(f"one-day move of {ret.max():.0%} on {top.date()} (unadjusted split?)")
        elif ret.max() > cfg["warn_return"]:
            warn.append(f"one-day move of {ret.max():.0%} on {top.date()}")

    stale = (today.normalize() - idx[-1].normalize()).days
    rec["stale_days"] = int(stale)
    if stale > cfg["max_stale_days"]:
        fail.append(f"last row is {stale} days old ({idx[-1].date()})")
    return {**rec, "fail": fail, "warn": warn}


def cross_cache(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Do two downloads of the same stock agree on the days they share?"""
    both = a.index.intersection(b.index)
    if not len(both):
        return {"overlap_days": 0, "max_rel_diff": None}
    d = ((a.loc[both, "Close"] - b.loc[both, "Close"]).abs() / a.loc[both, "Close"].abs())
    return {"overlap_days": int(len(both)), "max_rel_diff": float(d.max()),
            "median_rel_diff": float(d.median())}


def run(settings: dict, today: pd.Timestamp | None = None, cfg: dict | None = None,
        universe: list[str] | None = None, picks: list[str] | None = None) -> dict:
    cfg = cfg or load_config()
    today = today or pd.Timestamp.now(tz="America/Toronto").tz_localize(None)
    universe = universe if universe is not None else data.load_universe()
    funds = list(settings.get("trackers", {}))
    failures, warnings = [], []
    report = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "holdout_start": str(settings["holdout_start"].date()), "thresholds": cfg}

    mpath = data._cache_path(data.MARKET_TICKER)
    if not mpath.exists():
        failures.append(f"{data.MARKET_TICKER}: market proxy file is missing")
        return {**report, "ok": False, "failures": failures, "warnings": warnings, "shared": {},
                "market_call": {}, "cross_cache": {}, "summary": {}}
    market = _read(mpath)
    calendar = market.index
    first_market = calendar[0]

    shared, shared_bars = {}, {}
    for t in [data.MARKET_TICKER, *universe]:
        p = data._cache_path(t)
        if not p.exists():
            failures.append(f"{t}: file missing from the research cache")
            shared[t] = {"rows": 0, "fail": ["file missing"], "warn": []}
            continue
        df = _read(p)
        shared_bars[t] = df
        expected = max(first_market, pd.Timestamp(cfg["late_listings"].get(t, first_market)))
        rec = check_bars(df, calendar, expected, today, cfg, market_days=t != data.MARKET_TICKER)
        shared[t] = rec
        failures += [f"{t}: {m}" for m in rec["fail"]]
        warnings += [f"{t}: {m}" for m in rec["warn"]]
    # AI funds are tracked for comparison only: problems are warnings, never stops.
    for t in funds:
        p = data._cache_path(t)
        if p.exists():
            rec = check_bars(_read(p), calendar, pd.Timestamp(_read(p).index[0]), today, cfg)
            shared[t] = rec
            warnings += [f"{t} (fund): {m}" for m in rec["fail"] + rec["warn"]]
        else:
            warnings.append(f"{t} (fund): no price file")

    known = {data._cache_path(t).name for t in [data.MARKET_TICKER, *universe, *funds]}
    stray = sorted(p.name for p in data.DATA_DIR.glob("*.csv") if p.name not in known)
    if stray:
        warnings.append(f"files in the research cache that are not in the universe: {', '.join(stray)}")

    mc, mc_dir = {}, data.market_call_path("X.TO").parent
    wanted = picks if picks is not None else []
    no_file = []
    for t in wanted:
        p = data.market_call_path(t)
        if not p.exists():
            no_file.append(t)
            continue
        df = _read(p)
        rec = check_bars(df, calendar, pd.Timestamp(df.index[0]), today, cfg, market_days=False)
        mc[t] = rec
        warnings += [f"{t} (market call): {m}" for m in rec["fail"] + rec["warn"]]
    if no_file:
        warnings.append(f"market call: {len(no_file)} of {len(wanted)} picked tickers have no price file "
                        f"({', '.join(no_file[:8])}{', ...' if len(no_file) > 8 else ''})")
    if mc_dir.exists():
        for p in sorted(mc_dir.glob("*.csv")):
            if p.name not in {data.market_call_path(t).name for t in wanted}:
                warnings.append(f"{p.name}: in market_call/ but not in the picks list")

    both = {}
    for t, df in shared_bars.items():
        p = data.market_call_path(t)
        if p.exists():
            both[t] = cross_cache(df, _read(p))
            if (both[t]["max_rel_diff"] or 0) > cfg["cross_cache_warn"]:
                warnings.append(f"{t}: research and market-call closes differ by up to "
                                f"{both[t]['max_rel_diff']:.4%} on {both[t]['overlap_days']} shared days")

    rows = pd.Series({t: r["rows"] for t, r in shared.items() if t in [data.MARKET_TICKER, *universe]})
    report.update(
        ok=not failures, failures=failures, warnings=warnings, shared=shared, market_call=mc,
        cross_cache=both,
        summary={"universe": len(universe), "calendar_rows": int(len(calendar)),
                 "calendar_first": str(calendar[0].date()), "calendar_last": str(calendar[-1].date()),
                 "rows_histogram": {str(k): int(v) for k, v in rows.value_counts().sort_index().items()},
                 "files_failing": sorted({f.split(":")[0] for f in failures}),
                 "market_call_files": len(mc)})
    return report


def print_report(r: dict):
    s = r["summary"]
    print(f"Coverage: {'OK' if r['ok'] else 'FAILED'} | {s.get('universe')} stocks + {data.MARKET_TICKER} | "
          f"calendar {s.get('calendar_first')} to {s.get('calendar_last')} ({s.get('calendar_rows')} days)")
    print(f"  rows per file (rows: how many files): {s.get('rows_histogram')}")
    print(f"  market-call files: {s.get('market_call_files')}")
    for m in r["failures"]:
        print(f"  FAIL  {m}")
    for m in r["warnings"][:40]:
        print(f"  warn  {m}")
    if len(r["warnings"]) > 40:
        print(f"  ... and {len(r['warnings']) - 40} more warnings (see reports/coverage.json)")


def markdown(r: dict) -> str:
    """A short summary for the GitHub run page."""
    s = r["summary"]
    lines = [f"### Price coverage: {'OK' if r['ok'] else 'FAILED'}",
             f"{s.get('universe')} stocks + {data.MARKET_TICKER}, {s.get('calendar_first')} to "
             f"{s.get('calendar_last')}. Rows per file (rows: files): `{s.get('rows_histogram')}`"]
    lines += [f"- **FAIL** {m}" for m in r["failures"]]
    lines += [f"- warn {m}" for m in r["warnings"][:15]]
    return "\n".join(lines) + "\n"
