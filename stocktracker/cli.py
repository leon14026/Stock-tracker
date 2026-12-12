"""Command line entry point.

    python -m stocktracker fetch          download / refresh TSX data
    python -m stocktracker compare        every model x every style, dev period only
    python -m stocktracker echo           ECHO experiment (peer features, return/rank targets)
    python -m stocktracker backtest       one model + one style in detail
    python -m stocktracker watchlist      what a model would pick right now
    python -m stocktracker paper-run      update paper trades + log today's picks
    python -m stocktracker paper-report   live paper-trading scoreboard
    python -m stocktracker final-test     the locked holdout year, ONCE
    python -m stocktracker forecast       run Kronos + Chronos (pretrained, needs torch)
    python -m stocktracker market-call    collect + score BNN Market Call picks
    python -m stocktracker news           press-release sitemaps (polite) + stored headlines
    python -m stocktracker gdelt-history  one-off GDELT daily-file backfill (not the search API)
    python -m stocktracker build-site     write the static site to site/
    python -m stocktracker demo           offline demo on fake data

Styles and models live in config/settings.json.
"""

from __future__ import annotations

import argparse

import pandas as pd

from . import backtest, data, echo, evaluate, features, fingerprint, foundation, gdelt, marketcall, model, news, paper, site, synthetic
from . import config as cfg

DISCLAIMER = ("Educational paper-trading output, not financial advice. "
              "Past backtests do not predict future results.")


class Project:
    """Loads cached data once and builds datasets per holding period."""

    def __init__(self, settings: dict, bars=None, market=None):
        self.settings = settings
        if bars is None:
            bars, market = data.load_cached(data.load_universe())
            if not bars:
                raise SystemExit("No cached tickers. Run:  python -m stocktracker fetch")
        self.bars, self.market, self._ds = bars, market, {}

    def dataset(self, hold: int) -> pd.DataFrame:
        if hold not in self._ds:
            self._ds[hold] = features.build_dataset(self.bars, self.market,
                                                    cost=self.settings["cost"], hold_days=hold,
                                                    peers=features.load_peers())
        return self._ds[hold]

    def dev(self, hold: int) -> pd.DataFrame:
        return model.dev_only(self.dataset(hold), self.settings["holdout_start"], hold)


def _style(settings, name):
    try:
        return settings["styles"][name]
    except KeyError:
        raise SystemExit(f"Unknown style {name!r}. Options: {', '.join(settings['styles'])}")


def cmd_fetch(a):
    tickers = data.load_universe()
    trackers = list(cfg.load().get("trackers", {}))
    print(f"Downloading {len(tickers)} TSX tickers + market ETF + {len(trackers)} AI funds "
          f"({a.years}y daily)...")
    failed = data.fetch(tickers + trackers, years=a.years)
    if failed:
        print(f"\nFailed: {', '.join(failed)}  (fix or remove them in config/universe.txt)")


def cmd_compare(a, proj=None):
    s = cfg.load()
    proj = proj or Project(s)
    print(f"Dev period only (before the locked holdout, {s['holdout_start'].date()}).")
    result = evaluate.leaderboard(proj.dev, proj.market, s, step_days=a.step_days)
    result["fingerprint"]["tickers"] = fingerprint.tickers(proj.bars, proj.market, s["holdout_start"])
    evaluate.print_table(result)
    path = evaluate.save(result, "leaderboard.json")
    print(f"\nSaved {path.relative_to(cfg.ROOT)}. A model is only interesting if its "
          "edge_vs_buy_all is positive AND it beats 'random'.")


def cmd_echo(a, proj=None):
    """The ECHO experiment (rules in PLAN.md). Development period only."""
    s = cfg.load()
    proj = proj or Project(s)
    print(f"ECHO experiment, dev period only (before the locked holdout, {s['holdout_start'].date()}).")
    result = echo.run(proj.dev, s, step_days=a.step_days)
    echo.print_table(result)
    path = evaluate.save(result, "echo_experiment.json")
    print(f"\nSaved {path.relative_to(cfg.ROOT)}. Only weekly-swing gets a verdict; the rest is exploratory.")


def cmd_backtest(a):
    s = cfg.load()
    style = _style(s, a.style)
    proj = Project(s)
    ds = proj.dev(style.hold_days)
    preds = model.walk_forward(ds, min_train_days=s["min_train_days"], step_days=a.step_days,
                               hold_days=style.hold_days, model_name=a.model)
    ms, bs, table = backtest.run(preds, top_n=style.top_n, min_prob=s["min_prob"],
                                 cost=s["cost"], weekly=style.weekly)
    print(f"\n{a.model} | {style.name}: {style.describe()} | dev {table.index[0].date()} "
          f"to {table.index[-1].date()}\n")
    print(backtest.format_report(ms, bs, model.auc(preds)))
    if a.importance and a.model in ("gbm", "rf", "logreg"):
        imp = model.feature_importance(model.fit_full(ds, a.model, style.hold_days), ds)
        print("\nWhat the model leans on most (permutation importance, in-sample):")
        print(imp.head(10).round(5).to_string())


def cmd_watchlist(a):
    s = cfg.load()
    style = _style(s, a.style)
    proj = Project(s)
    ds = proj.dataset(style.hold_days)
    m = model.fit_full(ds, a.model, style.hold_days)
    last = ds.index.get_level_values("Date").max()
    today = model.day_rows(ds, last).copy()
    today["prob"] = m.predict_proba(today[features.FEATURES])[:, 1]
    today.index = today.index.get_level_values("ticker")
    picks = today[today["prob"] >= s["min_prob"]].nlargest(style.top_n, "prob")
    print(f"\n{a.model} | {style.name}: {style.describe()} | data to {last.date()}\n")
    if picks.empty:
        print("Nothing cleared the bar. Sitting out is a valid trade.")
    else:
        print(pd.DataFrame({"prob_up": picks["prob"].round(3),
                            "typical_daily_swing_%": (picks["atr_pct_14"] * 100).round(2),
                            "rsi_14": picks["rsi_14"].round(1)}).to_string())
    print(f"\n{DISCLAIMER}")


def cmd_paper_run(a, proj=None):
    s = cfg.load()
    proj = proj or Project(s)
    filled = paper.update(proj.bars, s)
    added = paper.new_signals(proj.dataset, s, force_weekly=a.force_weekly)
    print(f"Paper trades filled: {filled}. New picks logged: "
          + (", ".join(f"{k} {v}" for k, v in added.items())
             or "none (already logged or not a trade day)"))


def cmd_paper_report(a, proj=None):
    s = cfg.load()
    proj = proj or Project(s)
    summ = paper.summary(s, proj.market)
    if not summ:
        print("No paper trades yet. Run paper-run.")
    for name, st in summ.items():
        print(f"\n== {name}: {st['description']}  (open trades: {st['open_trades']})")
        if st["models"]:
            df = pd.DataFrame(st["models"]).T.drop(columns="equity")
            print(df.sort_values("avg_net_pct", ascending=False).to_string())
            print(f"   XIU over {st['start']} to {st['end']}: {st.get('xiu_total_pct')}%")
        else:
            print("   No finished trades yet.")


def cmd_final_test(a):
    s = cfg.load()
    lock = evaluate.REPORTS / "final_test.json"
    if lock.exists() and not a.force:
        print("The final test has already been run. Its whole value is that you look ONCE:\n"
              "tune, re-test, tune again and the holdout becomes just more training data.\n"
              f"Results: {lock.relative_to(cfg.ROOT)}  (use --force only if you accept that)")
        return
    proj = Project(s)
    print(f"Final test on the locked holdout from {s['holdout_start'].date()}...")
    result = evaluate.leaderboard(proj.dataset, proj.market, s, start_date=s["holdout_start"],
                                  step_days=a.step_days)
    result["holdout_start"] = str(s["holdout_start"].date())
    evaluate.print_table(result)
    evaluate.save(result, "final_test.json")


def cmd_forecast(a):
    s = cfg.load()
    proj = Project(s)
    start = pd.Timestamp(a.start) if a.start else None
    if start is None:
        # forecast from where walk-forward testing starts
        dates = proj.dataset(1).index.get_level_values("Date").unique().sort_values()
        start = dates[min(s["min_train_days"], len(dates) - 1)]
    names = a.models or s.get("foundation_models", [])
    import time
    total = (a.minutes or s.get("forecast_budget_minutes", 25)) * 60
    t0 = time.time()
    for i, name in enumerate(names):
        # split what's left of the budget over the models still to run, so a
        # model with nothing to backfill hands its time to the next one
        budget = (total - (time.time() - t0)) / (len(names) - i)
        try:
            foundation.update(name, proj.bars, start, budget_s=max(budget, 60))
        except Exception as e:  # missing torch, download failure...
            print(f"{name}: skipped ({type(e).__name__}: {e})")


def cmd_market_call(a):
    if not a.no_collect:
        marketcall.collect()
    marketcall.resolve_tickers()
    tickers = marketcall.pick_tickers()
    if tickers:
        print(f"Downloading prices for {len(tickers)} picked tickers...")
        missing = data.fetch_batch(tickers, years=2)
        if missing:
            print(f"No price data for: {', '.join(missing)} (fix their tickers in "
                  f"{marketcall.PICKS_FILE.name})")
    summ = marketcall.score()["summary"]
    print(f"Market Call scoreboard: {summ}")


def cmd_news(a):
    """Harbinger Northwire: collect headlines politely (time-boxed)."""
    s = cfg.load()
    if not a.no_collect:
        news.collect()
    st = news.load_state()
    heads = news.load_headlines()
    print(f"Stored headlines: {len(heads)} | status: {st.get('status')}")
    if len(heads):
        w = news.load_words()
        sample = heads.sort_values("seendate").tail(5)
        for _, r in sample.iterrows():
            sc, earn = news.score_title(r["title"], w)
            print(f"  {r['seendate'][:8]} {r['ticker']:<10} {sc:+.2f}{' E' if earn else '  '} {r['title'][:90]}")


def cmd_gdelt_history(a):
    """Backfill from GDELT's published daily files. Not the search API.
    The weekday job passes --max-days 5; a full history is a one-off."""
    gdelt.backfill(start=a.start, end=a.end, max_days=a.max_days)


def cmd_build_site(a, proj=None):
    s = cfg.load()
    proj = proj or Project(s)
    path = site.build(s, paper.summary(s, proj.market))
    print(f"Site written to {path.relative_to(cfg.ROOT)}")


def cmd_demo(a):
    s = cfg.load()
    for label, sig in (("PURE NOISE (no pattern exists)", 0.0),
                       ("PLANTED PATTERN (1-day mean reversion)", 0.3)):
        print("\n" + "=" * 70 + f"\nDemo world: {label}\n" + "=" * 70)
        bars, market = synthetic.make_bars(signal=sig, seed=1)
        proj = Project(s, bars, market)
        result = evaluate.leaderboard(proj.dataset, market, s, step_days=63, progress=False)
        evaluate.print_table(result)
    print("\nLessons: on noise nothing reliably wins (and 'random' is a fair opponent). "
          "On the planted pattern, the ML models and the 'reversal' rule find it.")


def main(argv=None):
    p = argparse.ArgumentParser(prog="stocktracker", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch")
    f.add_argument("--years", type=int, default=8)
    f.set_defaults(fn=cmd_fetch)

    c = sub.add_parser("compare")
    c.add_argument("--step-days", type=int, default=None, help="retrain every N days")
    c.set_defaults(fn=cmd_compare)

    e = sub.add_parser("echo", help="ECHO experiment: return/rank targets and peer features vs gbm")
    e.add_argument("--step-days", type=int, default=None, help="retrain every N days")
    e.set_defaults(fn=cmd_echo)

    b = sub.add_parser("backtest")
    b.add_argument("--style", default="weekly-swing")
    b.add_argument("--model", default="gbm")
    b.add_argument("--step-days", type=int, default=21)
    b.add_argument("--importance", action="store_true")
    b.set_defaults(fn=cmd_backtest)

    w = sub.add_parser("watchlist")
    w.add_argument("--style", default="weekly-swing")
    w.add_argument("--model", default="gbm")
    w.set_defaults(fn=cmd_watchlist)

    r = sub.add_parser("paper-run")
    r.add_argument("--force-weekly", action="store_true",
                   help="log weekly picks even if today isn't Friday (holiday weeks)")
    r.set_defaults(fn=cmd_paper_run)
    sub.add_parser("paper-report").set_defaults(fn=cmd_paper_report)

    t = sub.add_parser("final-test")
    t.add_argument("--force", action="store_true")
    t.add_argument("--step-days", type=int, default=None)
    t.set_defaults(fn=cmd_final_test)

    fc = sub.add_parser("forecast", help="run the pretrained open-source models (needs torch)")
    fc.add_argument("--models", nargs="*", default=None)
    fc.add_argument("--minutes", type=float, default=None, help="total time budget")
    fc.add_argument("--start", default=None, help="first date to forecast (YYYY-MM-DD)")
    fc.set_defaults(fn=cmd_forecast)

    mc = sub.add_parser("market-call", help="collect + score BNN Market Call picks")
    mc.add_argument("--no-collect", action="store_true", help="only use the picks file")
    mc.set_defaults(fn=cmd_market_call)

    nw = sub.add_parser("news", help="Harbinger Northwire: read press-release sitemaps (polite) + show stored headlines")
    nw.add_argument("--no-collect", action="store_true", help="only show what is stored")
    nw.set_defaults(fn=cmd_news)

    gh = sub.add_parser("gdelt-history",
                        help="GDELT daily-file backfill (not the search API; weekdays use --max-days 5)")
    gh.add_argument("--start", default=gdelt.HISTORY_START)
    gh.add_argument("--end", default=None, help="YYYY-MM-DD, default yesterday UTC")
    gh.add_argument("--max-days", type=int, default=None, help="stop after this many new days")
    gh.set_defaults(fn=cmd_gdelt_history)

    sub.add_parser("build-site").set_defaults(fn=cmd_build_site)
    sub.add_parser("demo").set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
