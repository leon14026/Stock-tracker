"""Tests for Harbinger Northwire: scoring, timing (no look-ahead), coverage,
polite collecting, and the HN model finding a planted news pattern."""

import io
import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

from stocktracker import features, model, models, news, synthetic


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


def test_names_cover_the_universe_and_matching():
    from stocktracker import data
    names = news.load_names()
    assert set(data.load_universe()) <= set(names)
    assert news.ticker_from_symbol("Toronto:CP") == "CP.TO"
    assert news.ticker_from_symbol("TSX:TECK.B") == "TECK-B.TO"
    assert news.ticker_from_symbol("NYSE:CP") is None
    assert news.match("CPKC announces C$1.8 billion debt offering", ["Toronto:CP", "NYSE:CP"], names) == ["CP.TO"]
    assert news.match("tfi international declares increased quarterly dividend", [], names) == ["TFII.TO"]
    assert news.match("Telus to hold annual meeting", ["NASDAQ:XYZ"], names) == ["T.TO"]
    assert news.match("Small miner signs deal", ["TSXV:ABC"], names) == []
    assert news.match("Shoppers love Shopify", [], names) == ["SHOP.TO"]
    assert news.match("Rbcx launches", [], names) == []          # whole words only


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


def test_sunday_timing_moves_weekend_news_to_fridays_row():
    cal = pd.bdate_range("2026-01-05", "2026-01-16")
    seen = pd.Series([
        "20260109T205900Z",   # Fri 15:59 Toronto  -> Fri
        "20260109T210000Z",   # Fri 16:00 Toronto  -> still Fri (HN decides Sunday evening)
        "20260110T150000Z",   # Saturday           -> Fri
        "20260111T165900Z",   # Sun 11:59 Toronto  -> Fri
        "20260111T170000Z",   # Sun 12:00 Toronto  -> Mon (too late for the Sunday decision)
        "20260106T040000Z",   # Mon 23:00 Toronto  -> Tue (weekdays unchanged)
    ])
    got = news.trading_date(seen, cal, sunday=True)
    assert [d.strftime("%a %d") for d in got] == ["Fri 09", "Fri 09", "Fri 09", "Fri 09", "Mon 12", "Tue 06"]


def _state_all(first="2025-01-01", last="2026-12-31"):
    return {"days": {}, "first_day": first, "last_day": last}


def test_after_close_headline_does_not_leak_into_that_day():
    cal = pd.bdate_range("2026-03-02", "2026-03-20")
    state = _state_all()
    heads = pd.DataFrame([{"seendate": "20260306T220000Z", "ticker": "AAA.TO",   # Fri 17:00
                           "title": "AAA shares surge", "source": "x", "url": "u"}])
    f = news.build_features(heads, cal, ["AAA.TO"], state, WORDS)
    assert f.loc[(pd.Timestamp("2026-03-06"), "AAA.TO"), "hn_sent"] == 0.0
    assert f.loc[(pd.Timestamp("2026-03-09"), "AAA.TO"), "hn_sent"] == 1.0
    assert f.loc[(pd.Timestamp("2026-03-09"), "AAA.TO"), "hn_count"] == pytest.approx(np.log(2))


def test_sunday_timing_features_hold_weekend_news_only_up_to_sunday_noon():
    cal = pd.bdate_range("2026-03-02", "2026-03-20")
    heads = pd.DataFrame([
        {"seendate": "20260307T150000Z", "ticker": "AAA.TO", "title": "AAA shares surge",      # Sat 10:00
         "source": "x", "url": "u1"},
        {"seendate": "20260308T190000Z", "ticker": "AAA.TO", "title": "AAA shares plunges",    # Sun 15:00
         "source": "x", "url": "u2"}])
    f = news.build_features(heads, cal, ["AAA.TO"], _state_all(), WORDS, sunday=True)
    fri, mon = pd.Timestamp("2026-03-06"), pd.Timestamp("2026-03-09")
    assert f.loc[(fri, "AAA.TO"), "hn_sent"] == 1.0      # only Saturday's headline, known before Monday's open
    assert f.loc[(mon, "AAA.TO"), "hn_sent"] == 0.0      # Monday's 5-day average now also holds Sunday's (+1, -1)


def test_features_are_nan_until_four_weeks_collected():
    cal = pd.bdate_range("2026-01-05", "2026-06-30")
    state = _state_all(first="2026-02-02", last="2026-05-29")
    f = news.build_features(pd.DataFrame(columns=news.COLUMNS), cal, ["AAA.TO"], state, WORDS)
    assert f.loc[pd.Timestamp("2026-02-27")].isna().all(axis=None)   # < 4 weeks in
    assert f.loc[pd.Timestamp("2026-03-02")].notna().all(axis=None)
    assert f.loc[pd.Timestamp("2026-06-01")].isna().all(axis=None)   # after last collection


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


NEWSWIRE_INDEX = """<?xml version="1.0"?><sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<sitemap><loc>https://www.newswire.ca/sitemap-news.xml?page=1</loc></sitemap></sitemapindex>"""
NEWSWIRE_PAGE = """<?xml version="1.0"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:news="http://www.google.com/schemas/sitemap-news/0.9">
<url><loc>https://www.newswire.ca/news-releases/cpkc-1.html</loc><news:news>
 <news:publication_date>2026-12-10T08:00:00-05:00</news:publication_date>
 <news:title>CPKC announces record quarterly results</news:title>
 <news:stock_tickers>Toronto:CP, NYSE:CP</news:stock_tickers></news:news></url>
<url><loc>https://www.newswire.ca/news-releases/x-2.html</loc><news:news>
 <news:publication_date>2026-12-10T17:30:00-05:00</news:publication_date>
 <news:title>Unrelated company files report</news:title></news:news></url>
</urlset>"""
GLOBE = """<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<url><loc>https://www.globenewswire.com/news-release/2026/12/10/3419620/0/en/tfi-international-declares-increased-quarterly-dividend.html</loc></url>
<url><loc>https://www.globenewswire.com/news-release/2026/12/10/3419621/0/en/some-other-firm-news.html</loc></url>
</urlset>"""


def test_parse_wires_and_timing():
    nw = news.parse_newswire(NEWSWIRE_PAGE)
    assert nw[0]["seendate"] == "20261210T130000Z" and nw[0]["symbols"] == ["Toronto:CP", " NYSE:CP"]
    g = news.parse_globe(GLOBE)
    assert g[0]["title"] == "tfi international declares increased quarterly dividend"
    cal = pd.bdate_range("2026-12-07", "2026-12-18")
    days = news.trading_date(pd.Series([nw[0]["seendate"], nw[1]["seendate"], g[0]["seendate"]]), cal)
    assert [d.strftime("%d") for d in days] == ["10", "11", "11"]   # after close / no time -> next day


def test_client_stops_politely_and_never_retries():
    seen, slept = [], []
    c = news.PoliteClient(delay_s=0, opener=opener([429], seen), sleep=slept.append)
    with pytest.raises(news.Blocked):
        c.get_sitemap("https://www.newswire.ca/sitemap-news.xml")
    assert len([u for u, _ in seen if not u.endswith("robots.txt")]) == 1   # one try only
    c = news.PoliteClient(delay_s=0, opener=opener(["<html>Are you a robot?</html>"], []))
    with pytest.raises(news.Blocked):
        c.get_sitemap("https://www.newswire.ca/sitemap-news.xml")
    assert all("Stock-tracker-HN" in ua for _, ua in seen)


def test_client_waits_between_requests():
    slept = []
    c = news.PoliteClient(delay_s=3, opener=opener([GLOBE, GLOBE], []), sleep=slept.append)
    for _ in range(2):
        c.get_sitemap(news.GLOBE_LATEST)
    assert sum(slept) > 2


def test_collect_one_site_blocked_other_still_read(news_dirs):
    script = [403, GLOBE]       # newswire refuses, globenewswire answers
    c = news.PoliteClient(delay_s=0, opener=opener(script, []), sleep=lambda s: None)
    st = news.collect(client=c, now=pd.Timestamp("2026-12-10 23:00", tz="UTC"))
    day = st["days"]["2026-12-10"]
    assert day["sources"]["newswire"].startswith("stopped politely") and day["ok"]
    assert st["first_day"] == "2026-12-10"
    h = news.load_headlines()
    assert list(h["ticker"]) == ["TFII.TO"]
    # same releases read again tomorrow: nothing duplicated
    c = news.PoliteClient(delay_s=0, opener=opener([NEWSWIRE_INDEX, NEWSWIRE_PAGE, GLOBE], []),
                          sleep=lambda s: None)
    st = news.collect(client=c, now=pd.Timestamp("2026-12-11 23:00", tz="UTC"))
    assert st["status"] == "ok"
    assert sorted(news.load_headlines()["ticker"]) == ["CP.TO", "TFII.TO"]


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
                         "ticker": t, "title": f"{t} {word}", "source": "x", "url": "u"})
    heads = pd.DataFrame(rows)
    state = _state_all(first=str((cal[0] - pd.Timedelta(days=40)).date()), last=str(cal[-1].date()))
    news.set_table(news.build_features(heads, cal, list(bars), state, WORDS))
    try:
        hn = model.walk_forward(ds, min_train_days=300, step_days=100, model_name="hn")
        twin = model.walk_forward(ds, min_train_days=300, step_days=100, model_name="logreg")
    finally:
        news.set_table(None)
    assert model.auc(hn) > 0.7
    assert model.auc(twin) < 0.56


def test_headline_is_about_the_company_not_the_broker_or_the_fund():
    names = news.load_names()
    m = lambda title, syms=(): news.match(title, list(syms), names)
    # brokers writing notes about someone else
    assert m("bmo capital cuts pt biontech") == []
    assert m("royal bank of canada raises price target on cheniere energy") == []
    assert m("scotiabank forecasts strong price appreciation for the dollar") == []
    assert m("geron stock downgraded scotiabank") == []
    # ...but the bank as the subject, or the company a broker writes about, still count
    assert m("royal bank of canada raises dividend") == ["RY.TO"]
    assert m("price target raised by royal bank of canada for suncor") == ["SU.TO"]
    assert m("cormark raises national bank of canada tsena price target") == ["NA.TO"]
    # funds that hold shares: the stock counts, the holder does not
    assert m("national bank of canada fi reduces stock position in alamo group nysealg") == []
    assert m("sun life financial inc nyseslf shares sold by bank of nova scotia") == ["SLF.TO"]
    assert m("central trust co raises stake in canadian pacific kansas city tsecp") == ["CP.TO"]
    # look-alikes
    assert m("rbc bearings nyserbc sets new year high") == []
    assert m("national thermal power corporation") == []
    assert m("power corporation of canada q3 income declines") == ["POW.TO"]
    # a TSX-tagged release is about its tags only (banks are underwriters in other releases)
    assert m("Acme announces bought deal led by RBC Dominion Securities", ["Toronto:ACME"]) == []
    assert m("Acme and Royal Bank of Canada partner", ["Toronto:RY"]) == ["RY.TO"]


def test_twin_trains_on_the_same_rows_as_hn():
    """The twin never sees the news, but it must learn from exactly the rows
    HN learns from (days whose news is complete), or the comparison is unfair."""
    bars, market = synthetic.make_bars(n_tickers=10, n_days=600, signal=0.0, seed=4)
    ds = features.build_dataset(bars, market, cost=0.001, hold_days=1).dropna(subset=[model.TARGET])
    cal = market.index
    # news only covers the second half of the history
    state = _state_all(first=str(cal[250].date()), last=str(cal[-1].date()))
    news.set_table(news.build_features(pd.DataFrame(columns=news.COLUMNS), cal, list(bars), state, WORDS))
    try:
        seen = {}
        for name in ("hn", "hn_twin"):
            m = models.make(name, hold_days=1)
            orig = m.model.fit
            m.model.fit = lambda X, y, _o=orig, _n=name: (seen.__setitem__(_n, (len(X), list(X.columns))), _o(X, y))[1]
            m.fit(ds[model.FEATURES], ds[model.TARGET])
    finally:
        news.set_table(None)
    assert seen["hn"][0] == seen["hn_twin"][0] < len(ds)          # same rows, fewer than all
    assert len(seen["hn"][1]) == len(seen["hn_twin"][1]) + len(news.NEWS_FEATURES)   # only HN sees news


def test_collect_records_the_day_even_if_storing_fails(news_dirs, monkeypatch):
    c = news.PoliteClient(delay_s=0, opener=opener([NEWSWIRE_INDEX, NEWSWIRE_PAGE, GLOBE], []),
                          sleep=lambda s: None)
    monkeypatch.setattr(news, "store", lambda rows: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        news.collect(client=c, now=pd.Timestamp("2026-12-10 23:00", tz="UTC"))
    st = news.load_state()
    assert "2026-12-10" in st["days"] and st["days"]["2026-12-10"]["sources"]


def test_old_state_file_is_treated_as_never_run(news_dirs):
    news.STATE_FILE.parent.mkdir(exist_ok=True)
    news.STATE_FILE.write_text('{"status": "ok", "queries": {"a": 1}}')   # the old GDELT-search schema
    assert news.load_state() == {"days": {}, "status": "never run"}


def test_friday_timing_is_unchanged_by_the_sunday_variant():
    cal = pd.bdate_range("2026-03-02", "2026-03-20")
    heads = pd.DataFrame([{"seendate": "20260307T150000Z", "ticker": "AAA.TO",   # Saturday
                           "title": "AAA shares surge", "source": "x", "url": "u1"}])
    fri = news.build_features(heads, cal, ["AAA.TO"], _state_all(), WORDS)
    sun = news.build_features(heads, cal, ["AAA.TO"], _state_all(), WORDS, sunday=True)
    d = pd.Timestamp("2026-03-06")
    assert fri.loc[(d, "AAA.TO"), "hn_sent"] == 0.0 and sun.loc[(d, "AAA.TO"), "hn_sent"] == 1.0
    assert models.make("hn_sun", hold_days=1).table is not models.make("hn", hold_days=1).table
