"""Harbinger Northwire (HN): news-aware stock picks, built entirely by us.

THE IDEA
  Read the news headlines about each TSX company every week, turn them into
  numbers with our own word list, add those numbers to the 23 price features,
  and let our own model (logistic regression by default) learn whether news
  helps. HN is always compared with the very same model WITHOUT news, so the
  site shows whether reading the news actually adds anything.

WHERE THE NEWS COMES FROM (politely, never scraping news sites)
  GDELT (gdeltproject.org) is a free public database of world news that
  offers an API built for programs. We ask it for headlines that mention each
  company (config/hn_queries.csv).
  * At most one request every 6 seconds (GDELT asks for no more than one
    every 5). One worker, never in parallel.
  * Honest User-Agent naming this project; robots.txt checked first.
  * If GDELT says "slow down" (or HTTP 429), wait a minute and try once more;
    if it says it again, or refuses (403), STOP and resume next run.
  * Time-boxed each run; history is backfilled a little every weekday.
  * Only headlines, outlet domains and timestamps are kept, never articles.

STORAGE
  news/YYYY-MM.csv.gz      headlines per month (only the current month changes)
  reports/news_state.json  which (company, month) windows have been fetched

LEAK-FREE TIMING
  A headline GDELT saw after 4:00 pm Toronto time counts for the NEXT trading
  day, so a Friday-evening pick only uses news from before Friday's close.
  (GDELT's timestamp is when it first saw the article, which is at or after
  publication, so this errs on the safe side.)
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import ROOT

NEWS_DIR = ROOT / "news"
STATE_FILE = ROOT / "reports" / "news_state.json"
QUERIES_FILE = ROOT / "config" / "hn_queries.csv"
WORDS_FILE = ROOT / "config" / "hn_words.json"

API = "https://api.gdeltproject.org/api/v2/doc/doc"
ROBOTS = "https://api.gdeltproject.org/robots.txt"
USER_AGENT = ("Stock-tracker-HN/0.1 (student research project; weekly headline counts, "
              "1 request per 6 s; +https://github.com/leon14026/Stock-tracker)")
DELAY_S = 6.0
MAX_RECORDS = 250
HISTORY_START = pd.Timestamp("2018-09-01")   # GDELT DOC search starts 2017; we need 2018-09+
FINAL_AFTER_DAYS = 3                          # a month is final once refetched 3+ days after it ends
COVER_MONTHS = 3                              # a day needs this many earlier months fetched
TZ = "America/Toronto"
CLOSE_HOUR = 16
COLUMNS = ["seendate", "ticker", "title", "domain"]

NEWS_FEATURES = ["hn_count", "hn_attention", "hn_attention_rank", "hn_sent",
                 "hn_sent_chg", "hn_earn", "hn_mkt_sent"]
DEFAULT_BASE = "logreg"


class Blocked(Exception):
    """GDELT refused or asked us to slow down twice: stop for this run."""


# --------------------------------------------------------------------------
# Our own headline scoring

_TOKEN = re.compile(r"[a-z0-9][a-z0-9'\-]*")


def load_words(path=None) -> dict[str, set[str]]:
    w = json.loads((path or WORDS_FILE).read_text())
    return {k: set(map(str.lower, v)) for k, v in w.items() if isinstance(v, list)}


def tokens(title: str) -> list[str]:
    return [t[:-2] if t.endswith("'s") else t for t in _TOKEN.findall(str(title).lower())]


def score_title(title: str, words: dict[str, set[str]]) -> tuple[float, bool]:
    """(sentiment from -1 to +1, mentions earnings?) for one headline."""
    toks = tokens(title)
    pos = neg = 0.0
    for i, t in enumerate(toks):
        w = 0.0
        if t in words["positive"]:
            w = 1.0
        elif t in words["strong_positive"]:
            w = 2.0
        elif t in words["negative"]:
            w = -1.0
        elif t in words["strong_negative"]:
            w = -2.0
        if w and any(x in words["negators"] for x in toks[max(0, i - 2):i]):
            w = -w
        if w > 0:
            pos += w
        elif w < 0:
            neg -= w
    s = (pos - neg) / (pos + neg) if pos + neg else 0.0
    return s, any(t in words["earnings"] for t in toks)


# --------------------------------------------------------------------------
# Queries

def load_queries(path=None) -> dict[str, str]:
    q = pd.read_csv(path or QUERIES_FILE, dtype=str, keep_default_na=False)
    out = {}
    for t, names in zip(q["ticker"], q["names"]):
        parts = [f'"{n.strip()}"' for n in names.split("|") if n.strip()]
        terms = parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"
        out[t] = f"{terms} sourcelang:english"
    return out


# --------------------------------------------------------------------------
# Polite GDELT client

class GdeltClient:
    def __init__(self, delay_s: float = DELAY_S, opener=None, sleep=time.sleep):
        self.delay_s, self._last, self.sleep = delay_s, 0.0, sleep
        self.opener = opener or urllib.request.urlopen
        self.robots = urllib.robotparser.RobotFileParser(ROBOTS)
        self._robots_ok: bool | None = None
        self.requests = 0

    def _wait(self):
        gap = time.time() - self._last
        if gap < self.delay_s:
            self.sleep(self.delay_s - gap)
        self._last = time.time()

    def _open(self, url: str, accept: str) -> str:
        self._wait()
        self.requests += 1
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
        with self.opener(req, timeout=60) as r:
            return r.read().decode("utf-8", "replace")

    def allowed(self, url: str) -> bool:
        if self._robots_ok is None:
            try:
                self.robots.parse(self._open(ROBOTS, "text/plain").splitlines())
                self._robots_ok = True
            except urllib.error.HTTPError as e:
                if e.code in (404, 410):        # no robots.txt = no restrictions
                    self.robots.parse([])
                    self._robots_ok = True
                else:
                    raise Blocked(f"robots.txt returned HTTP {e.code}")
        return self.robots.can_fetch(USER_AGENT, url)

    def articles(self, query: str, start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
        params = {"query": query, "mode": "artlist", "format": "json", "sort": "datedesc",
                  "maxrecords": str(MAX_RECORDS),
                  "startdatetime": start.strftime("%Y%m%d%H%M%S"),
                  "enddatetime": end.strftime("%Y%m%d%H%M%S")}
        url = f"{API}?{urllib.parse.urlencode(params)}"
        if not self.allowed(url):
            raise Blocked("robots.txt disallows the GDELT API")
        for attempt in (1, 2):
            try:
                text = self._open(url, "application/json")
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt == 1:
                    self.sleep(60)
                    continue
                if e.code in (403, 429):
                    raise Blocked(f"GDELT returned HTTP {e.code}")
                if e.code >= 500 and attempt == 1:
                    self.sleep(20)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError):
                if attempt == 1:
                    self.sleep(20)
                    continue
                raise
            body = text.strip()
            if not body or body == "{}":
                return []
            if body.startswith("{"):
                return json.loads(body, strict=False).get("articles", []) or []
            if "limit requests" in body.lower():
                if attempt == 1:
                    self.sleep(60)
                    continue
                raise Blocked("GDELT asked us to slow down twice")
            raise ValueError(f"GDELT said: {body[:160]}")
        return []


# --------------------------------------------------------------------------
# Storage

def _month_path(month: pd.Period):
    return NEWS_DIR / f"{month}.csv.gz"


def _read_month(month: pd.Period) -> pd.DataFrame:
    p = _month_path(month)
    if p.exists():
        return pd.read_csv(p, dtype=str, keep_default_na=False)
    return pd.DataFrame(columns=COLUMNS)


def _write_month(month: pd.Period, df: pd.DataFrame):
    NEWS_DIR.mkdir(exist_ok=True)
    df = df.sort_values(["ticker", "seendate", "title"])[COLUMNS]
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    # mtime=0 so an unchanged month gives a byte-identical file (no git noise)
    with gzip.GzipFile(_month_path(month), "wb", mtime=0) as f:
        f.write(buf.getvalue().encode())


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"months": {}, "status": "never run"}


def save_state(state: dict):
    STATE_FILE.parent.mkdir(exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=0, sort_keys=True))


def load_headlines() -> pd.DataFrame:
    files = sorted(NEWS_DIR.glob("*.csv.gz")) if NEWS_DIR.exists() else []
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files],
                     ignore_index=True)


# --------------------------------------------------------------------------
# Collecting

def _rows(arts: list[dict], ticker: str) -> list[dict]:
    out = []
    for a in arts:
        title = " ".join(str(a.get("title", "")).split())
        seen = str(a.get("seendate", ""))
        if title and re.fullmatch(r"\d{8}T\d{6}Z", seen):
            out.append({"seendate": seen, "ticker": ticker, "title": title,
                        "domain": str(a.get("domain", ""))})
    return out


def fetch_month(client: GdeltClient, ticker: str, query: str, month: pd.Period,
                now: pd.Timestamp) -> tuple[list[dict], bool]:
    """All headlines for one company-month. If the month hits GDELT's 250
    cap, re-ask week by week; a week still at the cap is kept as is (marked
    'capped': attention was huge that week either way)."""
    start = month.start_time
    end = min(month.end_time.floor("s"), now)
    arts = client.articles(query, start, end)
    capped = False
    if len(arts) >= MAX_RECORDS:
        arts, s = [], start
        while s < end:
            e = min(s + pd.Timedelta(days=7) - pd.Timedelta(seconds=1), end)
            week = client.articles(query, s, e)
            capped |= len(week) >= MAX_RECORDS
            arts += week
            s = e + pd.Timedelta(seconds=1)
    rows = _rows(arts, ticker)
    seen, unique = set(), []
    for r in rows:                         # same story syndicated: keep once per day
        key = (r["title"].lower(), r["seendate"][:8])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique, capped


def _todo(state: dict, tickers: list[str], now: pd.Timestamp, refresh_recent: bool):
    """Windows to fetch: recent unfinished months first (when refreshing or
    never fetched), then history, newest month first."""
    this = now.to_period("M")
    months = pd.period_range(HISTORY_START.to_period("M"), this, freq="M")
    recent, backfill = [], []
    for m in reversed(months):
        for t in tickers:
            info = state["months"].get(t, {}).get(str(m))
            if info is None:
                (recent if m >= this - 1 else backfill).append((t, m))
            elif not info.get("final") and refresh_recent:
                recent.append((t, m))
    return recent + backfill


def collect(budget_s: float = 20 * 60, refresh_recent: bool | None = None,
            client: GdeltClient | None = None, now: pd.Timestamp | None = None,
            queries: dict[str, str] | None = None) -> dict:
    """Fetch what's missing, politely, until the time budget runs out.
    Recent months are re-read on Fridays (or when asked), history every run."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    if refresh_recent is None:
        refresh_recent = now.tz_convert(TZ).dayofweek == 4   # Friday in Toronto
    now = now.tz_convert("UTC").tz_localize(None)            # GDELT works in UTC
    queries = queries or load_queries()
    client = client or GdeltClient()
    state = load_state()
    todo = _todo(state, list(queries), now, refresh_recent)
    t0, done, errors, status = time.time(), 0, 0, "ok"
    cache: dict[pd.Period, pd.DataFrame] = {}
    for ticker, month in todo:
        if time.time() - t0 > budget_s:
            status = "time budget used; continues next run"
            break
        try:
            rows, capped = fetch_month(client, ticker, queries[ticker], month, now)
        except Blocked as e:
            status = f"stopped politely: {e}"
            break
        except Exception as e:  # bad query, network hiccup: skip this window for now
            errors += 1
            print(f"  {ticker} {month}: skipped ({type(e).__name__}: {str(e)[:120]})")
            if errors >= 10:
                status = "too many errors; stopping until next run"
                break
            continue
        df = cache.get(month)
        if df is None:
            df = _read_month(month)
        df = pd.concat([df[df["ticker"] != ticker], pd.DataFrame(rows, columns=COLUMNS)],
                       ignore_index=True)
        cache[month] = df
        _write_month(month, df)
        final = now >= month.end_time + pd.Timedelta(days=FINAL_AFTER_DAYS)
        state["months"].setdefault(ticker, {})[str(month)] = {
            "n": len(rows), "capped": bool(capped), "final": bool(final),
            "fetched": now.strftime("%Y-%m-%dT%H:%M")}
        done += 1
        if done == 1:
            print(f"  first window: {ticker} {month} -> {len(rows)} headlines")
        if done % 25 == 0:
            save_state(state)
    total = len(queries) * len(pd.period_range(HISTORY_START.to_period("M"),
                                               now.to_period("M"), freq="M"))
    have = sum(len(v) for v in state["months"].values())
    state.update(status=status, last_run=now.strftime("%Y-%m-%dT%H:%M"),
                 windows_fetched=have, windows_total=total, requests_last_run=client.requests)
    save_state(state)
    print(f"News: {done} company-months fetched this run with {client.requests} requests "
          f"({errors} skipped). History {have}/{total} ({have / max(total, 1):.0%}). {status}")
    return state


# --------------------------------------------------------------------------
# Features

def trading_date(seendate: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """The trading day whose close a headline is available for: seen before
    4 pm Toronto -> that day (or the next trading day if a weekend/holiday);
    seen at/after 4 pm -> the next trading day."""
    ts = pd.to_datetime(seendate, format="%Y%m%dT%H%M%SZ", utc=True).dt.tz_convert(TZ)
    day = ts.dt.tz_localize(None).dt.normalize()
    day = day + pd.to_timedelta((ts.dt.hour >= CLOSE_HOUR).astype(int), unit="D")
    pos = calendar.searchsorted(day.to_numpy())
    out = pd.Series(pd.NaT, index=seendate.index, dtype="datetime64[ns]")
    ok = pos < len(calendar)
    out[ok] = calendar[pos[ok]]
    return out


def coverage_mask(state: dict, calendar: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """True where that company's news for the day and the COVER_MONTHS before
    it has been fetched, so rolling news numbers are complete."""
    months = calendar.to_period("M")
    mask = {}
    for t in tickers:
        got = set(state["months"].get(t, {}))
        ok_month = {}
        for m in months.unique():
            ok_month[m] = all(str(m - k) in got for k in range(COVER_MONTHS + 1))
        mask[t] = [ok_month[m] for m in months]
    return pd.DataFrame(mask, index=calendar)


def build_features(heads: pd.DataFrame, calendar: pd.DatetimeIndex, tickers: list[str],
                   state: dict, words=None) -> pd.DataFrame:
    """One row per (Date, ticker) with the HN news features (NaN where the
    news history isn't complete yet)."""
    calendar = pd.DatetimeIndex(sorted(calendar))
    words = words or load_words()
    zeros = pd.DataFrame(0.0, index=calendar, columns=tickers)
    N, S, E = zeros.copy(), zeros.copy(), zeros.copy()
    if len(heads):
        h = heads[heads["ticker"].isin(tickers)].copy()
        h["Date"] = trading_date(h["seendate"], calendar)
        h = h.dropna(subset=["Date"])
        scored = [score_title(t, words) for t in h["title"]]
        h["s"] = [s for s, _ in scored]
        h["e"] = [float(e) for _, e in scored]
        g = h.groupby(["Date", "ticker"]).agg(n=("s", "size"), s=("s", "sum"), e=("e", "max"))
        N = g["n"].unstack().reindex(index=calendar, columns=tickers).fillna(0.0)
        S = g["s"].unstack().reindex(index=calendar, columns=tickers).fillna(0.0)
        E = g["e"].unstack().reindex(index=calendar, columns=tickers).fillna(0.0)

    def roll(df, n):
        return df.rolling(n, min_periods=1).sum()

    n5, n20, n60 = roll(N, 5), roll(N, 20), roll(N, 60)
    s5, s20 = roll(S, 5), roll(S, 20)
    sent5 = (s5 / n5.where(n5 > 0)).fillna(0.0)
    sent20 = (s20 / n20.where(n20 > 0)).fillna(0.0)
    attention = np.log((n5 + 1) / (n60 * 5 / 60 + 1))
    mask = coverage_mask(state, calendar, tickers)
    mkt = (s5.where(mask).sum(axis=1) / n5.where(mask).sum(axis=1).replace(0, np.nan)).fillna(0.0)
    feats = {
        "hn_count": np.log1p(n5),
        "hn_attention": attention,
        "hn_attention_rank": attention.where(mask).rank(axis=1, pct=True),
        "hn_sent": sent5,
        "hn_sent_chg": sent5 - sent20,
        "hn_earn": (roll(E, 5) > 0).astype(float),
        "hn_mkt_sent": pd.DataFrame({t: mkt for t in tickers}),
    }
    idx = pd.MultiIndex.from_product([calendar, tickers], names=["Date", "ticker"])
    return pd.DataFrame({k: v.where(mask).to_numpy(dtype=float).ravel() for k, v in feats.items()},
                        index=idx)


_TABLE: pd.DataFrame | None = None


def set_table(table: pd.DataFrame | None):
    global _TABLE
    _TABLE = table


def feature_table() -> pd.DataFrame:
    """News features for every cached trading day, computed once per run."""
    global _TABLE
    if _TABLE is None:
        from . import data
        mkt_path = data._cache_path(data.MARKET_TICKER)
        if not mkt_path.exists():
            _TABLE = pd.DataFrame(columns=NEWS_FEATURES,
                                  index=pd.MultiIndex.from_arrays([[], []], names=["Date", "ticker"]))
            return _TABLE
        _, market = data.load_cached([])
        tickers = list(load_queries())
        _TABLE = build_features(load_headlines(), market.index, tickers, load_state())
    return _TABLE


# --------------------------------------------------------------------------
# The HN model

def base_model() -> str:
    from . import config
    return config.load().get("hn", {}).get("base_model", DEFAULT_BASE)


class NewsModel:
    """Our own model (default: logistic regression) trained on the 23 price
    features PLUS the HN news features. Looks like a scikit-learn classifier."""

    MIN_ROWS = 1000

    def __init__(self, hold_days: int = 1, base: str | None = None, seed: int = 0):
        from . import models
        self.base = base or base_model()
        self.model = models.make(self.base, seed=seed, hold_days=hold_days)
        self.table = feature_table()

    def _join(self, X: pd.DataFrame) -> pd.DataFrame:
        F = self.table.reindex(X.index)
        F.columns = NEWS_FEATURES
        return pd.concat([X, F], axis=1)

    def covered(self, index: pd.Index) -> np.ndarray:
        return self.table.reindex(index).notna().all(axis=1).to_numpy()

    def fit(self, X, y):
        cov = self.covered(X.index)
        self.use_news = cov.sum() >= self.MIN_ROWS
        if self.use_news:          # learn only from days whose news is complete
            self.model.fit(self._join(X)[cov], y[cov])
        else:                      # not enough news yet: behave like the twin
            self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._join(X) if self.use_news else X)


def status() -> dict:
    s = load_state()
    return {k: s.get(k) for k in ("status", "last_run", "windows_fetched", "windows_total")}
