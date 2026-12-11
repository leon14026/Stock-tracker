"""Tests for Harbinger Northwire: scoring, timing (no look-ahead), coverage,
polite collecting, and the HN model finding a planted news pattern."""

import io
import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

from stocktracker import features, model, news, synthetic


@pytest.fixture
def news_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "NEWS_DIR", tmp_path / "news")
    monkeypatch.setattr(news, "STATE_FILE", tmp_path / "reports" / "news_state.json")
    news.set_table(None)
    yield tmp_path
    news.set_table(None)


WORDS = news.load_words()


# ---- our own scoring ---------------------------------------------------------

def test_score_title():
    assert news.score_title("Shopify shares surge after earnings beat", WORDS) == (1.0, True)
    assert news.score_title("Suncor stock plunges on weak outlook", WORDS)[0] == -1.0
    assert news.score_title("Bank is not profitable", WORDS)[0] == -1.0     # negation flips
    assert news.score_title("Telus to hold annual meeting", WORDS) == (0.0, False)
    assert news.score_title("Loblaw's profit rises", WORDS)[0] == 1.0       # possessive stripped


def test_queries_cover_the_universe():
    from stocktracker import data
    q = news.load_queries()
    assert set(data.load_universe()) <= set(q)
    assert q["TD.TO"] == '("Toronto-Dominion" OR "TD Bank") sourcelang:english'


# ---- timing: no peeking at news after the close --------------------------------

def test_trading_date_respects_the_close():
    cal = pd.bdate_range("2026-01-05", "2026-01-16")            # Mon 5 .. Fri 16
    seen = pd.Series([
        "20260109T205900Z",   # Fri 15:59 Toronto  -> Fri
        "20260109T210000Z",   # Fri 16:00 Toronto  -> next Mon
        "20260110T150000Z",   # Saturday           -> Mon
        "20260106T040000Z",   # Mon 23:00 Toronto  -> Tue
    ])
    got = news.trading_date(seen, cal)
    assert [d.strftime("%a %d") for d in got] == ["Fri 09", "Mon 12", "Mon 12", "Tue 06"]


def _state_all(tickers, start="2025-01", end="2026-12"):
    months = [str(m) for m in pd.period_range(start, end, freq="M")]
    return {"months": {t: {m: {"final": True} for m in months} for t in tickers}}


def test_after_close_headline_does_not_leak_into_that_day():
    cal = pd.bdate_range("2026-03-02", "2026-03-20")
    state = _state_all(["AAA.TO"])
    heads = pd.DataFrame([{"seendate": "20260306T220000Z", "ticker": "AAA.TO",   # Fri 17:00
                           "title": "AAA shares surge", "domain": "x.com"}])
    f = news.build_features(heads, cal, ["AAA.TO"], state, WORDS)
    assert f.loc[(pd.Timestamp("2026-03-06"), "AAA.TO"), "hn_sent"] == 0.0
    assert f.loc[(pd.Timestamp("2026-03-09"), "AAA.TO"), "hn_sent"] == 1.0
    assert f.loc[(pd.Timestamp("2026-03-09"), "AAA.TO"), "hn_count"] == pytest.approx(np.log(2))


def test_features_are_nan_until_history_is_covered():
    cal = pd.bdate_range("2026-01-05", "2026-06-30")
    state = {"months": {"AAA.TO": {m: {} for m in ["2026-01", "2026-02", "2026-03", "2026-04"]}}}
    f = news.build_features(news.pd.DataFrame(columns=news.COLUMNS), cal, ["AAA.TO"], state, WORDS)
    assert f.loc[pd.Timestamp("2026-03-31")].isna().all(axis=None)   # needs Dec..Mar
    assert f.loc[pd.Timestamp("2026-04-15")].notna().all(axis=None)  # Jan..Apr fetched
    assert f.loc[pd.Timestamp("2026-05-04")].isna().all(axis=None)   # May not fetched


# ---- polite client ---------------------------------------------------------------

class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def opener(script, seen):
    """script: list of (url substring or None, response). Responses are text,
    or an int HTTP error code."""
    def _open(req, timeout=0):
        url = req.full_url
        seen.append((url, req.headers.get("User-agent")))
        if url.endswith("robots.txt"):
            raise urllib.error.HTTPError(url, 404, "nf", {}, None)
        resp = script.pop(0)
        if isinstance(resp, int):
            raise urllib.error.HTTPError(url, resp, "err", {}, None)
        return FakeResp(resp.encode())
    return _open


def arts(n, day="20260105"):
    return json.dumps({"articles": [{"title": f"Story {i} rises", "seendate": f"{day}T120000Z",
                                     "domain": "x.com", "url": "u"} for i in range(n)]})


def test_client_backs_off_then_stops_politely():
    seen, slept = [], []
    c = news.GdeltClient(delay_s=0, opener=opener(
        ["Please limit requests to one every 5 seconds", arts(2)], seen), sleep=slept.append)
    out = c.articles('"X"', pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-31"))
    assert len(out) == 2 and 60 in slept
    assert all("Stock-tracker-HN" in ua for _, ua in seen)          # honest user agent

    c = news.GdeltClient(delay_s=0, opener=opener(
        ["Please limit requests to one every 5 seconds"] * 2, []), sleep=lambda s: None)
    with pytest.raises(news.Blocked):
        c.articles('"X"', pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-31"))
    c = news.GdeltClient(delay_s=0, opener=opener([403], []), sleep=lambda s: None)
    with pytest.raises(news.Blocked):
        c.articles('"X"', pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-31"))


def test_client_waits_between_requests():
    slept = []
    c = news.GdeltClient(delay_s=6, opener=opener([arts(1), arts(1)], []), sleep=slept.append)
    for _ in range(2):
        c.articles('"X"', pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-31"))
    assert sum(slept) > 5      # the second (and robots) call had to wait


def test_capped_month_is_split_into_weeks():
    seen = []
    script = [arts(250)] + [arts(3, day=f"202602{d:02d}") for d in (2, 9, 16, 23)]
    c = news.GdeltClient(delay_s=0, opener=opener(script, seen), sleep=lambda s: None)
    rows, capped = news.fetch_month(c, "AAA.TO", '"A"', pd.Period("2026-02"), pd.Timestamp("2026-12-01"))
    assert not capped and c.requests == 5 + 1      # month, 4 weeks, robots
    assert len(rows) == 3 * 4


def test_collect_saves_progress_and_stops_when_blocked(news_dirs):
    script = [arts(4, day="20261201"), arts(2, day="20261105"), 403]
    c = news.GdeltClient(delay_s=0, opener=opener(script, []), sleep=lambda s: None)
    st = news.collect(budget_s=60, client=c, now=pd.Timestamp("2026-12-10 22:00", tz="UTC"),
                      queries={"AAA.TO": '"A"'})
    assert st["status"].startswith("stopped politely")
    assert set(st["months"]["AAA.TO"]) == {"2026-12", "2026-11"}   # newest first
    assert not st["months"]["AAA.TO"]["2026-12"]["final"]
    assert st["months"]["AAA.TO"]["2026-11"]["final"]
    assert len(news.load_headlines()) == 6
    assert (news_dirs / "news" / "2026-12.csv.gz").exists()


# ---- the HN model ----------------------------------------------------------------

def test_hn_finds_a_planted_news_pattern_and_twin_does_not():
    """Plant headlines that hint at each stock's next trade. HN must pick
    that up (its AUC beats the no-news twin clearly); if the timing plumbing
    were off by a day, it couldn't."""
    bars, market = synthetic.make_bars(n_tickers=10, n_days=700, signal=0.0, seed=3)
    ds = features.build_dataset(bars, market, cost=0.001, hold_days=1)
    cal = market.index
    rng = np.random.default_rng(0)
    rows = []
    for (d, t), r in ds["trade_ret"].dropna().items():
        if rng.random() < 0.6:     # news on 60% of days, before the close
            word = "surges" if r > 0.001 else "plunges"
            rows.append({"seendate": (d + pd.Timedelta(hours=19)).strftime("%Y%m%dT%H%M%SZ"),
                         "ticker": t, "title": f"{t} {word}", "domain": "x.com"})
    heads = pd.DataFrame(rows)
    state = _state_all(list(bars), start=str((cal[0] - pd.DateOffset(months=4)).to_period("M")),
                       end=str(cal[-1].to_period("M")))
    news.set_table(news.build_features(heads, cal, list(bars), state, WORDS))
    try:
        hn = model.walk_forward(ds, min_train_days=300, step_days=100, model_name="hn")
        twin = model.walk_forward(ds, min_train_days=300, step_days=100, model_name="logreg")
    finally:
        news.set_table(None)
    assert model.auc(hn) > 0.7
    assert model.auc(twin) < 0.56
