"""Tests for the pretrained-model cache, AI fund trackers and Market Call."""

import io
import urllib.error

import numpy as np
import pandas as pd
import pytest

from stocktracker import data, evaluate, features, foundation, marketcall, model, synthetic, trackers
from stocktracker import config as cfg


@pytest.fixture
def tmp_project(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA_DIR", tmp_path / "data")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(foundation, "CACHE_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(marketcall, "PICKS_FILE", tmp_path / "picks.csv")
    monkeypatch.setattr(marketcall, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(evaluate, "REPORTS", tmp_path / "reports")
    return tmp_path


# ---- pretrained models --------------------------------------------------------

def test_prob_from_quantiles():
    levels = [0.1, 0.5, 0.9]
    assert foundation.prob_from_quantiles(levels, [90, 100, 110], 100) == pytest.approx(0.5)
    assert foundation.prob_from_quantiles(levels, [90, 100, 110], 80) == 0.95
    assert foundation.prob_from_quantiles(levels, [90, 100, 110], 120) == 0.05
    assert foundation.prob_from_quantiles(levels, [90, 100, 110], 105) < 0.5


def test_prob_from_expected_is_monotonic():
    ps = [foundation.prob_from_expected(r, 0.015, 5) for r in (-0.02, 0.0, 0.001, 0.02)]
    assert ps == sorted(ps)
    assert ps[2] == pytest.approx(0.5)


def test_forecast_cache_and_leaderboard(tmp_project, monkeypatch):
    bars, mkt = synthetic.make_bars(n_tickers=5, n_days=400, signal=0.3, seed=2)
    start = bars["SYN00.TO"].index[300]

    def fake_runner(hist):  # "forecast" = reversal rule, to check the plumbing
        return {t: (float(h["Close"].iloc[-1] < h["Open"].iloc[-1]),) * 2 for t, h in hist.items()}

    monkeypatch.setattr(foundation, "LOOKBACK", 50)
    n = foundation.update("kronos", bars, start, budget_s=1e9, runner=fake_runner, log=lambda *_: None)
    assert n == 100
    assert foundation.update("kronos", bars, start, runner=fake_runner, log=lambda *_: None) == 0

    s = cfg.load()
    s.update(models=["gbm"], foundation_models=["kronos", "chronos"], min_train_days=250,
             trackers={})
    ds = {h: features.build_dataset(bars, mkt, hold_days=h) for h in (1, 5)}
    res = evaluate.leaderboard(lambda h: ds[h], mkt, s, step_days=63, progress=False)
    rows = {(r["style"], r["model"]): r for r in res["rows"]}
    assert ("daily", "kronos") in rows and ("daily", "chronos") not in rows   # no cache, skipped
    assert 0 < rows[("daily", "kronos")]["coverage"] < 1


def test_priority_puts_latest_then_fridays_first():
    dates = pd.bdate_range("2026-01-05", periods=40)
    order = foundation.priority(dates, done=set())
    assert order[:10] == sorted(dates[-10:], reverse=True)
    assert all(d.dayofweek == 4 for d in order[10:16])


# ---- AI funds ------------------------------------------------------------------

def test_tracker_curve_starts_when_fund_exists(tmp_project):
    dates = pd.bdate_range("2024-01-01", periods=30)
    fund = pd.DataFrame({"Open": 10.0, "High": 10, "Low": 10, "Close": np.linspace(10, 12, 20),
                         "Volume": 1}, index=pd.Index(dates[10:], name="Date"))
    fund.to_csv(data._cache_path("ARTI.TO"))
    c = trackers.curve("ARTI.TO", dates)
    assert c.iloc[:10].isna().all() and c.iloc[10] == 1.0 and c.iloc[-1] == pytest.approx(1.2)


# ---- Market Call ---------------------------------------------------------------

DAY_XML = """<?xml version="1.0"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"
        xmlns:video="http://www.google.com/schemas/sitemap-video/1.1">
 <url><loc>https://www.bnnbloomberg.ca/video/shows/market-call/2026/12/08/x/</loc>
  <video:video><video:title>Ivana Delevska's Top Picks: Astera Labs, Zscaler &amp; Ciena</video:title></video:video>
  <lastmod>2026-12-08T18:13:14Z</lastmod></url>
 <url><loc>https://www.bnnbloomberg.ca/video/shows/the-close/2026/12/08/y/</loc>
  <video:video><video:title>Nvidia falls as chip smuggling charges emerge</video:title></video:video>
  <lastmod>2026-12-08T21:52:43Z</lastmod></url>
</urlset>"""
INDEX_XML = """<?xml version="1.0"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
 <sitemap><loc>https://www.bnnbloomberg.ca/arc/outboundfeeds/sitemap/latest/</loc></sitemap>
 <sitemap><loc>https://www.bnnbloomberg.ca/arc/outboundfeeds/sitemap-video-by-day/2026-12-08/</loc></sitemap>
</sitemapindex>"""
ROBOTS = "User-agent: *\nAllow: /\nDisallow: /captcha/\n\nUser-agent: GPTBot\nDisallow: /\n"


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def opener_for(pages, seen):
    def open_(req, timeout=None):
        url = req.full_url
        seen.append((url, req.get_header("User-agent")))
        if url not in pages:
            raise AssertionError(f"unexpected fetch {url}")
        body = pages[url]
        if isinstance(body, int):
            raise urllib.error.HTTPError(url, body, "nope", {}, None)
        return FakeResp(body.encode())
    return open_


def test_parse_titles():
    assert marketcall.parse_title("Bruce Campbell's Past Picks: A, B & C") is None
    assert marketcall.parse_title("Jamie Murrays’ Top Picks: STMicroelectronics, Linamar, Capital Power") == \
        ("Jamie Murrays", ["STMicroelectronics", "Linamar", "Capital Power"])


def test_collect_polite_and_honest(tmp_project):
    seen = []
    pages = {f"{marketcall.SITE}/robots.txt": ROBOTS, marketcall.INDEX_URL: INDEX_XML,
             f"{marketcall.SITE}/arc/outboundfeeds/sitemap-video-by-day/2026-12-08/": DAY_XML}
    client = marketcall.PoliteClient(delay_s=0, opener=opener_for(pages, seen))
    added = marketcall.collect(client, log=lambda *_: None)
    assert added == 3
    picks = marketcall.load_picks()
    assert list(picks["company"]) == ["Astera Labs", "Ciena", "Zscaler"]
    assert all("Stock-tracker" in ua for _, ua in seen)          # honest User-Agent
    assert not any("/video/shows/" in u for u, _ in seen)       # sitemaps only, no pages
    assert marketcall.load_state()["status"] == "ok"


def test_collect_stops_when_blocked(tmp_project):
    pages = {f"{marketcall.SITE}/robots.txt": ROBOTS, marketcall.INDEX_URL: 403}
    seen = []
    client = marketcall.PoliteClient(delay_s=0, opener=opener_for(pages, seen))
    pd.DataFrame([{"date": "2026-12-01", "expert": "Me", "company": "Royal Bank", "ticker": "RY.TO",
                   "source": "manual", "url": ""}]).to_csv(marketcall.PICKS_FILE, index=False)
    assert marketcall.collect(client, log=lambda *_: None) == 0
    state = marketcall.load_state()
    assert state["status"] == "blocked" and "by hand" in state["message"]
    assert len(seen) == 2                                        # stopped after the refusal
    assert marketcall.load_picks()["ticker"].tolist() == ["RY.TO"]   # manual row kept


def test_bot_check_page_counts_as_blocked(tmp_project):
    pages = {f"{marketcall.SITE}/robots.txt": ROBOTS,
             marketcall.INDEX_URL: "<html>Are you a robot?</html>"}
    client = marketcall.PoliteClient(delay_s=0, opener=opener_for(pages, []))
    marketcall.collect(client, log=lambda *_: None)
    assert marketcall.load_state()["status"] == "blocked"


def test_resolve_prefers_toronto_and_keeps_manual(tmp_project):
    pd.DataFrame([
        {"date": "2026-12-01", "expert": "A", "company": "Telus", "ticker": "", "source": "auto", "url": ""},
        {"date": "2026-12-01", "expert": "A", "company": "Mystery Co", "ticker": "", "source": "auto", "url": ""},
        {"date": "2026-12-01", "expert": "A", "company": "Fixed Co", "ticker": "FIX.TO", "source": "manual", "url": ""},
    ]).to_csv(marketcall.PICKS_FILE, index=False)
    results = {"Telus": [{"symbol": "TU", "quoteType": "EQUITY"}, {"symbol": "T.TO", "quoteType": "EQUITY"}],
               "Mystery Co": []}
    marketcall.resolve_tickers(search=lambda q: results[q], log=lambda *_: None)
    got = dict(zip(marketcall.load_picks()["company"], marketcall.load_picks()["ticker"]))
    assert got == {"Telus": "T.TO", "Mystery Co": "?", "Fixed Co": "FIX.TO"}


def test_score_against_xiu(tmp_project):
    dates = pd.bdate_range("2026-01-05", periods=10)
    def bars(o, c):
        return pd.DataFrame({"Open": o, "High": max(o, c), "Low": min(o, c), "Close": np.linspace(o, c, 10),
                             "Volume": 1}, index=pd.Index(dates, name="Date"))
    (data.DATA_DIR / "market_call").mkdir(parents=True, exist_ok=True)
    bars(100, 110).to_csv(data.market_call_path("PICK.TO"))   # picks live in their own cache
    bars(50, 51).to_csv(data._cache_path(data.MARKET_TICKER))
    pd.DataFrame([{"date": "2026-01-05", "expert": "A", "company": "Pick", "ticker": "PICK.TO",
                   "source": "manual", "url": ""}]).to_csv(marketcall.PICKS_FILE, index=False)
    res = marketcall.score()
    sm = res["summary"]
    assert sm["picks"] == 1 and sm["avg_pick_pct"] > sm["avg_xiu_pct"]
    assert sm["avg_inverse_pct"] == -sm["avg_pick_pct"]
