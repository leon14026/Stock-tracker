"""Command line entry point.

    python -m stocktracker fetch          download / refresh TSX data
    python -m stocktracker backtest       honest walk-forward test vs buy-all
    python -m stocktracker watchlist      tomorrow's top picks (+ paper log)
    python -m stocktracker paper-update   fill in results of paper trades
    python -m stocktracker paper-report   how your paper trades are doing
    python -m stocktracker demo           offline demo on fake data
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from . import backtest, data, features, model, synthetic

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
PAPER_LOG = ROOT / "paper_trades.csv"

DISCLAIMER = ("Educational paper-trading output, not financial advice. "
              "Past backtests do not predict future results.")


def _dataset(cost: float) -> pd.DataFrame:
    bars, market = data.load_cached(data.load_universe())
    if not bars:
        raise SystemExit("No cached tickers. Run:  python -m stocktracker fetch")
    return features.build_dataset(bars, market, cost=cost)


def cmd_fetch(a):
    tickers = data.load_universe()
    print(f"Downloading {len(tickers)} TSX tickers + market ETF ({a.years}y daily)...")
    failed = data.fetch(tickers, years=a.years)
    if failed:
        print(f"\nFailed: {', '.join(failed)}  (fix or remove them in config/universe.txt)")


def _report(ds: pd.DataFrame, a) -> pd.DataFrame:
    preds = model.walk_forward(ds, min_train_days=a.min_train_days, step_days=a.step_days)
    ms, bs, table = backtest.run(preds, top_n=a.top_n, min_prob=a.min_prob, cost=a.cost)
    first, last = preds.index.get_level_values("Date")[[0, -1]]
    print(f"\nOut-of-sample test: {first.date()} to {last.date()}  "
          f"(top {a.top_n}/day, min prob {a.min_prob}, cost {a.cost*100:.2f}%/trade)\n")
    print(backtest.format_report(ms, bs, model.auc(preds)))
    edge = ms["avg_net_per_trade_%"] - bs["avg_net_per_trade_%"]
    print(f"\nModel edge per trade vs buy-all: {edge:+.3f}%")
    if ms["total_return_%"] <= 0 or edge <= 0:
        print("Verdict: NO reliable edge after costs. Do not trade this with real money.")
    else:
        print("Verdict: some edge in this test. Paper-trade it for months before trusting it;\n"
              "         backtests are usually better than live results.")
    return table


def cmd_backtest(a):
    ds = _dataset(a.cost)
    table = _report(ds, a)
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "backtest_daily.csv"
    table.to_csv(out)
    print(f"\nDaily returns saved to {out.relative_to(ROOT)}")
    if a.importance:
        imp = model.feature_importance(model.fit_full(ds), ds)
        print("\nWhat the model leans on most (permutation importance):")
        print(imp.head(10).round(5).to_string())


def cmd_watchlist(a):
    ds = _dataset(a.cost)
    m = model.fit_full(ds)
    last = ds.index.get_level_values("Date").max()
    today = ds.xs(last, level="Date").copy()
    today["prob"] = m.predict_proba(today[features.FEATURES])[:, 1]
    picks = today[today["prob"] >= a.min_prob].nlargest(a.top_n, "prob")

    bars, _ = data.load_cached(list(picks.index))
    rows = []
    for t, r in picks.iterrows():
        close = bars[t]["Close"].iloc[-1]
        rows.append({"ticker": t, "prob_up": round(r["prob"], 3), "last_close": round(close, 2),
                     "typical_daily_swing_%": round(r["atr_pct_14"] * 100, 2),
                     "rsi_14": round(r["rsi_14"], 1)})
    out = pd.DataFrame(rows)
    print(f"\nWatchlist from data up to close of {last.date()} "
          f"(for the NEXT trading day, buy at open / sell at close)\n")
    print(out.to_string(index=False) if len(out) else "No stock cleared the probability bar. "
          "Sitting out is a valid trade.")
    print(f"\n{DISCLAIMER}")

    if len(out):
        REPORTS.mkdir(exist_ok=True)
        out.to_csv(REPORTS / f"watchlist_{last.date()}.csv", index=False)
        log = out[["ticker", "prob_up"]].assign(signal_date=last.date(), entry_open=None,
                                               exit_close=None, ret_pct=None)
        if PAPER_LOG.exists():
            old = pd.read_csv(PAPER_LOG)
            if (old["signal_date"] == str(last.date())).any():
                print("(Paper log already has picks for this date; not adding again.)")
                return
            log = pd.concat([old, log], ignore_index=True)
        log.to_csv(PAPER_LOG, index=False)
        print(f"Logged {len(out)} paper trades to {PAPER_LOG.name}. "
              "After the next close: fetch, then paper-update.")


def cmd_paper_update(a):
    if not PAPER_LOG.exists():
        raise SystemExit("No paper trades yet. Run watchlist first.")
    log = pd.read_csv(PAPER_LOG)
    bars, _ = data.load_cached(list(log["ticker"].unique()))
    filled = 0
    for i, r in log[log["ret_pct"].isna()].iterrows():
        b = bars.get(r["ticker"])
        if b is None:
            continue
        nxt = b[b.index > pd.Timestamp(r["signal_date"])]
        if nxt.empty:
            continue
        day = nxt.iloc[0]
        log.loc[i, ["entry_open", "exit_close"]] = [round(day["Open"], 4), round(day["Close"], 4)]
        log.loc[i, "ret_pct"] = round((day["Close"] / day["Open"] - 1) * 100 - a.cost * 100, 3)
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
                       ("PLANTED PATTERN (mean reversion)", 0.3)):
        print("\n" + "=" * 64 + f"\nDemo world: {label}\n" + "=" * 64)
        bars, market = synthetic.make_bars(signal=sig, seed=1)
        ds = features.build_dataset(bars, market, cost=a.cost)
        _report(ds, a)
    print("\nLesson: on noise the model can't win; on a real pattern it can. "
          "Real markets are mostly noise.")


def main(argv=None):
    p = argparse.ArgumentParser(prog="stocktracker", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--cost", type=float, default=0.001,
                        help="round-trip cost per trade as a fraction (default 0.001 = 0.10%%)")
        sp.add_argument("--top-n", type=int, default=3)
        sp.add_argument("--min-prob", type=float, default=0.5)
        sp.add_argument("--min-train-days", type=int, default=500)
        sp.add_argument("--step-days", type=int, default=21)

    f = sub.add_parser("fetch"); f.add_argument("--years", type=int, default=6)
    f.set_defaults(fn=cmd_fetch)
    b = sub.add_parser("backtest"); common(b)
    b.add_argument("--importance", action="store_true", help="also show feature importance")
    b.set_defaults(fn=cmd_backtest)
    w = sub.add_parser("watchlist"); common(w); w.set_defaults(fn=cmd_watchlist)
    u = sub.add_parser("paper-update"); common(u); u.set_defaults(fn=cmd_paper_update)
    r = sub.add_parser("paper-report"); common(r); r.set_defaults(fn=cmd_paper_report)
    d = sub.add_parser("demo"); common(d); d.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
