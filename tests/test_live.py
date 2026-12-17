"""Live paper-trading plumbing: models that look things up by date (Kronos,
Chronos, HN) must work on the live picking day, and a day can gain a model
that was missing, but only before the next open and without duplicates."""

import numpy as np
import pandas as pd
import pytest

from stocktracker import config as cfg
from stocktracker import features, foundation, model, models, news, paper, synthetic


@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.setattr(foundation, "CACHE_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(paper, "PAPER_DIR", tmp_path / "paper")
    bars, mkt = synthetic.make_bars(n_tickers=8, n_days=320, seed=5)
    ds = {h: features.build_dataset(bars, mkt, hold_days=h) for h in (1, 5)}
    s = cfg.load()
    s.update(models=["gbm"], foundation_models=["kronos"], news_models=[],
             styles={"daily": cfg.Style("daily", weekly=False, hold_days=1, top_n=3)})
    last = ds[1].index.get_level_values("Date").max()
    news.set_table(None)
    yield s, ds, last
    news.set_table(None)


def _cache_for(ds, last, p_by_ticker):
    idx = model.day_rows(ds[1], last).index
    df = pd.DataFrame({"p1": [p_by_ticker.get(t, 0.1) for t in idx.get_level_values("ticker")]},
                      index=idx)
    df["p5"] = df["p1"]
    foundation.save_cache("kronos", df)


def test_cached_models_refuse_ticker_only_rows(live):
    s, ds, last = live
    _cache_for(ds, last, {})
    m = models.make("kronos", hold_days=1)
    with pytest.raises(ValueError, match="day_rows"):
        m.predict_proba(ds[1].xs(last, level="Date")[features.FEATURES])
    hn = news.NewsModel(1)
    with pytest.raises(ValueError, match="day_rows"):
        hn.covered(ds[1].xs(last, level="Date").index)


def test_paper_run_logs_kronos_picks_from_the_cache(live):
    s, ds, last = live
    _cache_for(ds, last, {"SYN03.TO": 0.9, "SYN05.TO": 0.8})
    before_open = last + pd.Timedelta(hours=18)
    paper.new_signals(lambda h: ds[h], s, now=before_open)
    log = paper.load_log("daily")
    k = log[log["model"] == "kronos"]
    assert list(k["ticker"]) == ["SYN03.TO", "SYN05.TO"]
    assert list(k["prob"]) == [0.9, 0.8]


def test_a_day_can_gain_a_missing_model_without_duplicates(live):
    s, ds, last = live
    evening, night = last + pd.Timedelta(hours=18), last + pd.Timedelta(hours=23)
    after_open = (last + pd.offsets.BDay(1)).normalize() + pd.Timedelta(hours=9, minutes=31)
    # first run: kronos had no forecast for this date yet -> no kronos picks
    paper.new_signals(lambda h: ds[h], s, now=evening)
    log1 = paper.load_log("daily")
    assert "kronos" not in set(log1["model"])
    n_gbm = (log1["model"] == "gbm").sum()
    # forecast finishes later the same night: kronos joins, gbm is untouched
    _cache_for(ds, last, {"SYN01.TO": 0.95})
    paper.new_signals(lambda h: ds[h], s, now=night)
    log2 = paper.load_log("daily")
    assert (log2["model"] == "gbm").sum() == n_gbm
    assert list(log2.loc[log2["model"] == "kronos", "ticker"]) == ["SYN01.TO"]
    pd.testing.assert_frame_equal(log2.iloc[:len(log1)].reset_index(drop=True),
                                  log1.reset_index(drop=True), check_dtype=False)
    # after the next open nothing may be added (that would peek at the entry)
    foundation.save_cache("chronos", foundation.load_cache("kronos"))   # would pick SYN01
    s2 = dict(s, foundation_models=["kronos", "chronos"])
    paper.new_signals(lambda h: ds[h], s2, now=after_open)
    assert len(paper.load_log("daily")) == len(log2)
    paper.new_signals(lambda h: ds[h], s2, now=night)                    # control: before open it would
    assert "chronos" in set(paper.load_log("daily")["model"])


def test_hn_live_rows_use_the_news(live):
    """HN on the live day must see that day's news features (not NaN)."""
    s, ds, last = live
    data = ds[1]
    cal = data.index.get_level_values("Date").unique()
    tickers = list(data.index.get_level_values("ticker").unique())
    state = {"first_day": str(cal[0].date()), "last_day": str(cal[-1].date()), "days": {}}
    heads = pd.DataFrame([{"seendate": (last + pd.Timedelta(hours=15)).strftime("%Y%m%dT%H%M%SZ"),
                           "ticker": "SYN02.TO", "title": "SYN02 shares surge", "source": "x", "url": "u"}])
    news.set_table(news.build_features(heads, pd.DatetimeIndex(cal), tickers, state))
    hn = news.NewsModel(1)
    today = model.day_rows(data, last)
    joined = hn._join(today[features.FEATURES])
    assert joined["hn_sent"].notna().all()
    assert joined.loc[(last, "SYN02.TO"), "hn_sent"] == 1.0


def test_hn_waits_for_sunday_noon_then_logs_before_monday_open(live):
    s, ds, last = live
    friday = last.normalize()
    while friday.dayofweek != 4:          # pretend the last bar is a Friday
        friday -= pd.Timedelta(days=1)
    assert not paper.hn_ready(friday, friday + pd.Timedelta(hours=18))                   # Fri evening
    assert not paper.hn_ready(friday, friday + pd.Timedelta(days=2, hours=11, minutes=59))
    assert paper.hn_ready(friday, friday + pd.Timedelta(days=2, hours=12))               # Sun noon
    assert paper.hn_ready(friday, friday + pd.Timedelta(days=2, hours=18))               # Sun evening run
    assert paper.can_still_enter(friday, friday + pd.Timedelta(days=2, hours=18))        # still before Mon 9:30
    thursday = friday - pd.Timedelta(days=1)                                             # Friday was a holiday
    assert paper.hn_ready(thursday, thursday + pd.Timedelta(hours=18))


def test_friday_hn_picks_right_away_and_sunday_hn_waits_for_sunday(live):
    s, ds, _ = live
    dates = ds[5].index.get_level_values("Date")
    friday = max(d for d in dates.unique() if d.dayofweek == 4)
    cut = {h: d[d.index.get_level_values("Date") <= friday] for h, d in ds.items()}
    cal = pd.DatetimeIndex(sorted(dates.unique()))
    tickers = sorted(ds[1].index.get_level_values("ticker").unique())
    state = {"days": {}, "first_day": str((cal[0] - pd.Timedelta(days=60)).date()), "last_day": str(cal[-1].date())}
    heads = pd.DataFrame(columns=news.COLUMNS)
    news.set_table(news.build_features(heads, cal, tickers, state), "fri")
    news.set_table(news.build_features(heads, cal, tickers, state, sunday=True), "sun")
    s.update(models=["gbm"], foundation_models=[], news_models=["hn", "hn_sun"],
             styles={"weekly-swing": cfg.Style("weekly-swing", weekly=True, hold_days=5, top_n=3)},
             min_prob=0.0)
    evening = friday + pd.Timedelta(hours=18)
    sunday = friday + pd.Timedelta(days=2, hours=18)
    paper.new_signals(lambda h: cut[h], s, now=evening)
    got = set(paper.load_log("weekly-swing")["model"])
    assert "hn" in got and "gbm" in got and "hn_sun" not in got
    paper.new_signals(lambda h: cut[h], s, now=sunday)
    log = paper.load_log("weekly-swing")
    assert "hn_sun" in set(log["model"])
    assert (log["model"] == "hn").sum() == (log["model"] == "hn").sum() > 0     # untouched
    mon_open = friday + pd.Timedelta(days=3, hours=9, minutes=31)
    n = len(log)
    paper.new_signals(lambda h: cut[h], dict(s, news_models=["hn", "hn_sun"]), now=mon_open)
    assert len(paper.load_log("weekly-swing")) == n                          # nothing after the open


def _scored_log(s, rows):
    """Write a paper log of finished daily trades: (signal, entry, exit, model, ret)."""
    paper.PAPER_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{"signal_date": sg, "model": m, "ticker": "A.TO", "prob": 0.6, "hold_days": 1,
                        "entry_date": en, "entry_open": 10.0, "exit_date": ex, "exit_close": 10.0,
                        "ret_pct": r} for sg, en, ex, m, r in rows], columns=paper.COLUMNS)
    df.to_csv(paper.log_path("daily"), index=False)


def _bars(days, opens, closes):
    return pd.DataFrame({"Open": opens, "High": 1.0, "Low": 1.0, "Close": closes, "Volume": 1},
                        index=pd.to_datetime(days))


def test_live_summary_puts_the_index_and_ai_funds_on_the_models_own_days(live, monkeypatch):
    s, ds, last = live
    s["trackers"] = {"FUNDA": "has every day", "FUNDB": "shut on the second buy day"}
    _scored_log(s, [("2026-12-09", "2026-12-10", "2026-12-10", "gbm", -2.0),
                    ("2026-12-10", "2026-12-11", "2026-12-11", "gbm", 1.0)])
    market = _bars(["2026-12-10", "2026-12-11"], [100, 100], [99, 101])
    funds = {"FUNDA": _bars(["2026-12-10", "2026-12-11"], [50, 50], [50.5, 49]),
             "FUNDB": _bars(["2026-12-10"], [20], [21])}
    monkeypatch.setattr(paper.trackers, "load", lambda t: funds.get(t))
    d = paper.summary(s, market)["daily"]
    b = d["benchmarks"]
    assert [round(v, 3) for v in (b["XIU"]["total_pct"],)] == [round(((0.99) * 1.01 - 1) * 100, 3)]
    assert b["FUNDA"]["equity"] == [1.01, round(1.01 * 0.98, 4)]
    assert b["FUNDB"]["missing"] == 1              # shut that day: counted as cash, not guessed
    assert b["FUNDB"]["equity"] == [1.05, 1.05]
    last_day = d["recent"][-1]
    assert last_day["entry"] == "2026-12-11" and last_day["models"] == {"gbm": 1.0}
    assert last_day["bench"] == {"XIU": 1.0, "FUNDA": -2.0, "FUNDB": None}


def test_the_site_renders_the_live_benchmark_table(live, monkeypatch, tmp_path):
    s, ds, last = live
    s["trackers"] = {"FUNDA": "x"}
    _scored_log(s, [("2026-12-10", "2026-12-11", "2026-12-11", "gbm", 1.0)])
    monkeypatch.setattr(paper.trackers, "load",
                        lambda t: _bars(["2026-12-11"], [50], [51]))
    summ = paper.summary(s, _bars(["2026-12-11"], [100], [101]))
    from stocktracker import site
    site.build(s, summ, out_dir=tmp_path / "site")
    html = (tmp_path / "site" / "lab.html").read_text()
    assert "function dayTable" in html and "(same days)" in html
    assert '"benchmarks"' in html and '"FUNDA"' in html
