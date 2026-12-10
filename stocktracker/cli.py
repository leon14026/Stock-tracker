"""Command line entry point.

Default plan: trade ONCE A WEEK, at most 5 stocks. Decide after Friday's
close, buy at Monday's open, sell at the close --hold-days trading days later
(5 = Friday close, 1 = same day).

    python -m stocktracker fetch          download / refresh TSX data
    python -m stocktracker compare        test the 3 trading styles side by side
    python -m stocktracker backtest       honest walk-forward test vs buy-all
    python -m stocktracker watchlist      this week's picks (+ paper log)
    python -m stocktracker paper-update   fill in results of paper trades
    python -m stocktracker paper-report   how your paper trades are doing
    python -m stocktracker demo           offline demo on fake data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import backtest, data, features, model, synthetic

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
PAPER_LOG = ROOT / "paper_trades.csv"

DISCLAIMER = ("Educational paper-trading output, not financial advice. "
              "Past backtests do not predict future results.")

STYLES = [  # (label, weekly, hold_days, top_n)
    ("daily", False, 1, 3),         # every day, top 3, sell same day
    ("weekly-1day", True, 1, 5),    # Monday only, top 5, sell Monday close
    ("weekly-swing", True, 5, 5),   # Monday open -> Friday close, top 5
]
STYLE_HELP = ("daily        = trade every day, top 3, sell same day\n"
              "weekly-1day  = Monday only, top 5, buy open, sell Monday close\n"
              "weekly-swing = Monday only, top 5, buy open, sell Friday close")


def _check(a):
    if a.hold_days > 1 and not a.weekly:
        raise SystemExit("--hold-days above 1 only works with weekly trading "
                         "(otherwise trades would overlap).")
    if not 1 <= a.hold_days <= 5:
        raise SystemExit("--hold-days must be 1 to 5.")


def _plan(a) -> str:
    when = "once a week (after the week's last close)" if a.weekly else "every day"
    exit_ = "same day's close" if a.hold_days == 1 else f"close {a.hold_days} trading days later"
    return f"trade {when}, top {a.top_n}, buy next open, sell at {exit_}"


def _dataset(cost: float, hold_days: int) -> pd.DataFrame:
    bars, market = data.load_cached(data.load_universe())
    if not bars:
        raise SystemExit("No cached tickers. Run:  python -m stocktracker fetch")
    return features.build_dataset(bars, market, cost=cost, hold_days=hold_days)


def cmd_fetch(a):
    tickers = data.load_universe()
    print(f"Downloading {len(tickers)} TSX tickers + market ETF ({a.years}y daily)...")
    failed = data.fetch(tickers, years=a.years)
    if failed:
        print(f"\nFailed: {', '.join(failed)}  (fix or remove them in config/universe.txt)")


def _report(ds: pd.DataFrame, a, quiet: bool = False):
    preds = model.walk_forward(ds, min_train_days=a.min_train_days,
                               step_days=a.step_days, hold_days=a.hold_days)
    ms, bs, table = backtest.run(preds, top_n=a.top_n, min_prob=a.min_prob,
                                 cost=a.cost, weekly=a.weekly)
    auc = model.auc(preds)
    if quiet:
        return ms, bs, auc
    first, last = table.index[[0, -1]]
    print(f"\nPlan: {_plan(a)}; cost {a.cost*100:.2f}% per round trip")
    print(f"Out-of-sample test: {first.date()} to {last.date()}\n")
    print(backtest.format_report(ms, bs, auc))
    edge = ms["avg_net_per_trade_%"] - bs["avg_net_per_trade_%"]
    print(f"\nModel edge per trade vs buy-all: {edge:+.3f}%")
    if ms["total_return_%"] <= 0 or edge <= 0:
        print("Verdict: NO reliable edge after costs. Do not trade this with real money.")
    else:
        print("Verdict: some edge in this test. Paper-trade it for months before trusting it;\n"
              "         backtests are usually better than live results.")
    if a.weekly and ms["trades"] < 250:
        print(f"Note: {ms['trades']} trades is a small sample; luck can look like skill.")
    return table


def cmd_backtest(a):
    _check(a)
    ds = _dataset(a.cost, a.hold_days)
    table = _report(ds, a)
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "backtest_returns.csv"
    table.to_csv(out)
    print(f"\nPer-period returns saved to {out.relative_to(ROOT)}")
    if a.importance:
        imp = model.feature_importance(model.fit_full(ds), ds)
        print("\nWhat the model leans on most (permutation importance, in-sample):")
        print(imp.head(10).round(5).to_string())


def _compare(a, ds_for):
    rows = []
    for label, weekly, hold, top in STYLES:
        a.weekly, a.hold_days, a.top_n = weekly, hold, top
        ms, bs, auc = _report(ds_for(hold), a, quiet=True)
        rows.append({"style": label, "trades": str(ms["trades"]),
                     "win_rate": round(ms["win_rate"], 3),
                     "model_%/trade": round(ms["avg_net_per_trade_%"], 3),
                     "buyall_%/trade": round(bs["avg_net_per_trade_%"], 3),
                     "model_total_%": round(ms["total_return_%"], 1),
                     "buyall_total_%": round(bs["total_return_%"], 1),
                     "max_dd_%": round(ms["max_drawdown_%"], 1),
                     "AUC": round(auc, 4)})
    out = pd.DataFrame(rows).set_index("style").T.astype(object)
    print(f"\nCost {a.cost*100:.2f}% per round trip. All numbers out-of-sample, after costs.")
    print(STYLE_HELP + "\n")
    print(out.to_string())
    print("\nRead it like this: a style is only interesting if model_%/trade beats "
          "buyall_%/trade AND model_total_% is positive.")


def cmd_compare(a):
    _compare(a, lambda hold: _dataset(a.cost, hold))


def cmd_watchlist(a):
    _check(a)
    ds = _dataset(a.cost, a.hold_days)
    m = model.fit_full(ds)
    last = ds.index.get_level_values("Date").max()
    if a.weekly and last.dayofweek != 4:
        print(f"Heads-up: latest data is a {last.day_name()}. The weekly plan decides "
              "after the week's last close (normally Friday).")
    today = ds.xs(last, level="Date").copy()
    today["prob"] = m.predict_proba(today[features.FEATURES])[:, 1]
    picks = today[today["prob"] >= a.min_prob].nlargest(a.top_n, "prob")

    bars, _ = data.load_cached(list(picks.index))
    rows = []
    for t, r in picks.iterrows():
        rows.append({"ticker": t, "prob_up": round(r["prob"], 3),
                     "last_close": round(bars[t]["Close"].iloc[-1], 2),
                     "typical_daily_swing_%": round(r["atr_pct_14"] * 100, 2),
                     "rsi_14": round(r["rsi_14"], 1)})
    out = pd.DataFrame(rows)
    print(f"\nPicks from data up to close of {last.date()}. Plan: {_plan(a)}\n")
    print(out.to_string(index=False) if len(out) else "No stock cleared the probability bar. "
          "Sitting out is a valid trade.")
    print(f"\n{DISCLAIMER}")

    if len(out):
        REPORTS.mkdir(exist_ok=True)
        out.to_csv(REPORTS / f"watchlist_{last.date()}.csv", index=False)
        log = out[["ticker", "prob_up"]].assign(signal_date=str(last.date()),
                                               hold_days=a.hold_days, entry_open=None,
                                               exit_close=None, ret_pct=None)
        if PAPER_LOG.exists():
            old = pd.read_csv(PAPER_LOG)
            if "hold_days" not in old:
                old["hold_days"] = 1
            if (old["signal_date"].astype(str) == str(last.date())).any():
                print("(Paper log already has picks for this date; not adding again.)")
                return
            log = pd.concat([old, log], ignore_index=True)
        log.to_csv(PAPER_LOG, index=False)
        print(f"Logged {len(out)} paper trades to {PAPER_LOG.name}. "
              "After the exit day's close: fetch, then paper-update.")


def cmd_paper_update(a):
    if not PAPER_LOG.exists():
        raise SystemExit("No paper trades yet. Run watchlist first.")
    log = pd.read_csv(PAPER_LOG)
    if "hold_days" not in log:
        log["hold_days"] = 1
    bars, _ = data.load_cached(list(log["ticker"].unique()))
    filled = 0
    for i, r in log[log["ret_pct"].isna()].iterrows():
        b = bars.get(r["ticker"])
        hold = int(r["hold_days"])
        if b is None:
            continue
        nxt = b[b.index > pd.Timestamp(r["signal_date"])]
        if len(nxt) < hold:
            continue  # trade not finished yet
        entry, exit_ = nxt["Open"].iloc[0], nxt["Close"].iloc[hold - 1]
        log.loc[i, ["entry_open", "exit_close"]] = [round(entry, 4), round(exit_, 4)]
        log.loc[i, "ret_pct"] = round((exit_ / entry - 1) * 100 - a.cost * 100, 3)
        filled += 1
    log.to_csv(PAPER_LOG, index=False)
    print(f"Filled {filled} paper trades.")
    cmd_paper_report(a)


def cmd_paper_report(a):
    if not PAPER_LOG.exists():
        raise SystemExit("No paper trades yet.")
    log = pd.read_csv(PAPER_LOG).dropna(subset=["ret_pct"])
    if log.empty:
        print("No completed paper trades yet.")
        return
    print(f"\nCompleted paper trades: {len(log)}")
    print(f"Win rate (after costs): {(log['ret_pct'] > 0).mean()*100:.1f}%")
    print(f"Average net return per trade: {log['ret_pct'].mean():+.3f}%")
    print(f"Best / worst trade: {log['ret_pct'].max():+.2f}% / {log['ret_pct'].min():+.2f}%")
    if len(log) < 100:
        print("Fewer than ~100 trades: too few to tell skill from luck yet.")


def cmd_demo(a):
    for label, sig in (("PURE NOISE (no pattern exists)", 0.0),
                       ("PLANTED PATTERN (1-day mean reversion)", 0.3)):
        print("\n" + "=" * 70 + f"\nDemo world: {label}\n" + "=" * 70)
        bars, market = synthetic.make_bars(signal=sig, seed=1)
        _compare(a, lambda hold: features.build_dataset(bars, market, cost=a.cost,
                                                        hold_days=hold))
    print("\nLessons: on noise nothing wins. The planted pattern lasts ONE day, so "
          "styles that hold longer or trade less often catch less of it. "
          "Real markets are mostly noise.")


def main(argv=None):
    p = argparse.ArgumentParser(prog="stocktracker", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--cost", type=float, default=0.001,
                        help="round-trip cost per trade as a fraction (default 0.001 = 0.10%%)")
        sp.add_argument("--top-n", type=int, default=5, help="max stocks per trade (default 5)")
        sp.add_argument("--hold-days", type=int, default=5,
                        help="1 = sell same day, 5 = sell Friday (default 5)")
        sp.add_argument("--daily", dest="weekly", action="store_false",
                        help="trade every day instead of once a week")
        sp.add_argument("--min-prob", type=float, default=0.5)
        sp.add_argument("--min-train-days", type=int, default=500)
        sp.add_argument("--step-days", type=int, default=21)

    f = sub.add_parser("fetch"); f.add_argument("--years", type=int, default=6)
    f.set_defaults(fn=cmd_fetch)
    b = sub.add_parser("backtest"); common(b)
    b.add_argument("--importance", action="store_true", help="also show feature importance")
    b.set_defaults(fn=cmd_backtest)
    c = sub.add_parser("compare"); common(c); c.set_defaults(fn=cmd_compare)
    w = sub.add_parser("watchlist"); common(w); w.set_defaults(fn=cmd_watchlist)
    u = sub.add_parser("paper-update"); common(u); u.set_defaults(fn=cmd_paper_update)
    r = sub.add_parser("paper-report"); common(r); r.set_defaults(fn=cmd_paper_report)
    d = sub.add_parser("demo"); common(d); d.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
