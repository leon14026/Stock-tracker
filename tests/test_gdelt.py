"""GDELT daily-file history: parsing, no look-ahead stamp, polite stop."""

import io
import zipfile

import pandas as pd
import pytest
import urllib.error

from stocktracker import gdelt, news


NAMES = {
    "SU.TO": ["Suncor"],
    "RY.TO": ["Royal Bank of Canada", "RBC"],
    "BAM.TO": ["Brookfield Asset Management"],
}


def _zip(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("day.gkg.csv", text)
    return buf.getvalue()


HEADER = "DATE\tNUMARTS\tCOUNTS\tTHEMES\tLOCATIONS\tPERSONS\tORGANIZATIONS\tTONE\tCAMEO\tSOURCES\tSOURCEURLS\n"


def _row(orgs, url, num=1):
    return f"20261209\t{num}\t\t\t\t\t{orgs}\t0\t\texample.com\t{url}\n"


def test_slug_and_match_keep_one_row_per_story():
    url = "https://www.example.com/press-releases/suncor-energy-reports-record-results.html"
    copy = "https://other.example.com/news/suncor-energy-reports-record-results/"
    blob = _zip(HEADER + _row("suncor energy", f"{url}<UDIV>{copy}"))
    rows = gdelt.rows_from_gkg(blob, "20261209", NAMES)
    assert rows == [{
        "seendate": "20261209T235900Z", "ticker": "SU.TO",
        "title": "suncor energy reports record results",
        "source": "gdelt", "url": url,
    }]
    # 23:59 UTC is after the Toronto close, so the next session owns it.
    cal = pd.bdate_range("2026-12-07", "2026-12-18")
    got = news.trading_date(pd.Series([rows[0]["seendate"]]), cal)
    assert got.iloc[0].strftime("%Y-%m-%d") == "2026-12-10"


def test_org_list_alone_does_not_assign_the_ticker():
    pizza = _row("royal bank", "https://example.com/rudys-pizza-recruiting-new-norwich-staff/")
    bam = _row("brookfield asset management", "https://example.com/a/b/")
    assert gdelt.rows_from_gkg(_zip(HEADER + pizza + bam), "20261209", NAMES) == []


def test_broker_note_does_not_count_as_the_bank():
    names = {"BMO.TO": ["Bank of Montreal", "BMO"], "RY.TO": ["Royal Bank of Canada", "RBC"]}
    note = _row("bmo", "https://example.com/bmo-capital-cuts-pt-biontech.html")
    own = _row("bmo", "https://example.com/bmo-reports-quarterly-profit-rise.html")
    rows = gdelt.rows_from_gkg(_zip(HEADER + note + own), "20261209", names)
    assert [r["title"] for r in rows] == ["bmo reports quarterly profit rise"]


def test_missing_file_is_unknown_not_zero_news():
    cal = pd.bdate_range("2025-06-02", "2025-08-29")
    state = {"history": {"first_day": "2025-01-01", "last_day": "2025-12-31",
                         "missing": ["20250616"]}}
    f = news.build_features(pd.DataFrame(columns=news.COLUMNS), cal, ["SU.TO"], state, news.load_words())
    gap = pd.Timestamp("2025-06-17")   # 23:59 UTC on the 16th counts the next session
    assert f.loc[(gap, "SU.TO"), "hn_count"] != f.loc[(gap, "SU.TO"), "hn_count"]
    later = gap + pd.tseries.offsets.BDay(19)
    assert pd.isna(f.loc[(later, "SU.TO"), "hn_count"])
    after = gap + pd.tseries.offsets.BDay(20)
    assert f.loc[(after, "SU.TO"), "hn_count"] == 0.0


def test_history_window_opens_coverage_before_sitemap_collection():
    cal = pd.bdate_range("2018-09-03", "2018-12-31")
    state = {"days": {}, "history": {"first_day": "2018-09-01", "last_day": "2018-12-31"}}
    f = news.build_features(pd.DataFrame(columns=news.COLUMNS), cal, ["SU.TO"], state, news.load_words())
    assert f.loc[pd.Timestamp("2018-09-28"), "SU.TO"].isna().all()
    assert f.loc[pd.Timestamp("2018-10-01"), "SU.TO"].notna().all()


def test_span_does_not_cover_a_gap_before_a_later_finished_day():
    done = {"20180901", "20180902", "20261208"}
    assert gdelt._span(done, set(), "2018-09-01", "2026-12-10") == ("2018-09-01", "2018-09-02")


def test_backfill_stops_on_429_and_keeps_earlier_days(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "NEWS_DIR", tmp_path / "news")
    monkeypatch.setattr(news, "STATE_FILE", tmp_path / "news_state.json")
    monkeypatch.setattr(gdelt, "STATE_FILE", tmp_path / "gdelt_state.json")
    good = _zip(HEADER + _row("suncor", "https://example.com/suncor-raises-dividend-again-today.html"))

    def opener(url):
        if url.endswith("20180901.gkg.csv.zip"):
            return good
        raise urllib.error.HTTPError(url, 429, "slow down", {}, None)

    state = gdelt.backfill(start="2018-09-01", end="2018-09-03", names=NAMES,
                           opener=opener, sleep=lambda s: None, log=lambda *_: None)
    assert state["done"] == ["20180901"]
    assert state["status"].startswith("stopped politely")
    assert list(news.load_headlines()["ticker"]) == ["SU.TO"]
    # resume does not re-download the finished day
    seen = []

    def opener2(url):
        seen.append(url)
        raise urllib.error.HTTPError(url, 404, "nope", {}, None)

    gdelt.backfill(start="2018-09-01", end="2018-09-01", names=NAMES,
                   opener=opener2, sleep=lambda s: None, log=lambda *_: None)
    assert seen == []
