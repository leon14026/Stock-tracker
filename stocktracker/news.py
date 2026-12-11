"""Harbinger Northwire (HN): news-aware stock picks, built entirely by us.

THE IDEA
  Read the news about each TSX company, turn the headlines into numbers with
  our own word list, add those numbers to the 23 price features, and let our
  own model (logistic regression by default) learn whether news helps. HN is
  always compared with the very same model WITHOUT news, so the site shows
  whether reading the news actually adds anything.

WHERE THE NEWS COMES FROM (for now: company press releases)
  Canadian companies publish their announcements (earnings, dividends,
  deals) through newswires. Both wires below publish a "news sitemap": a
  list of recent releases made for search engines and crawlers, allowed by
  their robots.txt. We read only those lists, never the release pages.
    * Newswire.ca (Cision): headline, exact time, and stock tickers
      ("Toronto:CP"). Covers about the last day or two.
    * GlobeNewswire: links only; the date and headline are read from the
      link itself (".../2026/12/10/.../tfi-international-declares-...").
  These lists only cover the last couple of days, so we read them every
  weekday and keep what we find.

  HISTORY: GDELT's daily raw files (stocktracker/gdelt.py), not the search
  API. The API limits requests per internet address and refused GitHub's
  shared runners. A company counts only when its name is in the headline.
  Days with no file are unknown, not zero news. The weekday job fetches
  the last few of those same files, so live scoring stays on this series.

HOW WE STAY POLITE
  * robots.txt checked for each site; honest User-Agent naming this project.
  * One request every 3 seconds, about 9 requests per weekday in total.
  * If a site refuses (403/429/captcha/not a sitemap), we stop reading THAT
    site for the day, never retry, and keep the rest of the pipeline going.

STORAGE
  news/YYYY-MM.csv.gz      matched headlines per month
  reports/news_state.json  which days were read, and how each site answered

LEAK-FREE TIMING
  A release published after 4:00 pm Toronto time counts for the NEXT trading
  day. GlobeNewswire gives no time of day, so its releases are treated as
  published after the close (the safe side).
"""

from __future__ import annotations

import gzip
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .config import ROOT

NEWS_DIR = ROOT / "news"
STATE_FILE = ROOT / "reports" / "news_state.json"
NAMES_FILE = ROOT / "config" / "hn_names.csv"
WORDS_FILE = ROOT / "config" / "hn_words.json"

USER_AGENT = ("Stock-tracker-HN/0.2 (student research project; reads news sitemaps once per "
              "weekday; +https://github.com/leon14026/Stock-tracker)")
DELAY_S = 3.0
NEWSWIRE_INDEX = "https://www.newswire.ca/sitemap-news.xml"
NEWSWIRE_MAX_PAGES = 5
GLOBE_LATEST = "https://sitemaps.globenewswire.com/news/en/latest.xml"
SOURCES = ("newswire", "globenewswire")
TZ = "America/Toronto"
CLOSE_HOUR = 16
WEEKEND_CUTOFF_HOUR = 12      # Sunday noon: HN decides on Sunday evening
COVER_DAYS = 28            # a day is usable once we've collected for 4 weeks before it
COLUMNS = ["seendate", "ticker", "title", "source", "url"]
NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9",
      "news": "http://www.google.com/schemas/sitemap-news/0.9"}
GLOBE_PATH = re.compile(r"/news-release/(\d{4})/(\d{2})/(\d{2})/\d+/\d+/en/([^/?#]+?)(?:\.html)?$")

NEWS_FEATURES = ["hn_count", "hn_attention", "hn_attention_rank", "hn_sent",
                 "hn_sent_chg", "hn_earn", "hn_mkt_sent"]
DEFAULT_BASE = "logreg"


class Blocked(Exception):
    """A site refused or answered with something that isn't a sitemap."""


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
# Which company is a release about?

def _norm(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip() + " "


def load_names(path=None) -> dict[str, list[str]]:
    """{ticker: [company names as they appear in headlines]}."""
    q = pd.read_csv(path or NAMES_FILE, dtype=str, keep_default_na=False)
    return {t: [n.strip() for n in names.split("|") if n.strip()]
            for t, names in zip(q["ticker"], q["names"])}


def ticker_from_symbol(sym: str) -> str | None:
    """'Toronto:CP' / 'TSX:TECK.B' -> 'CP.TO' / 'TECK-B.TO'; other exchanges -> None."""
    exch, _, code = sym.strip().partition(":")
    if exch.strip().lower() not in ("toronto", "tsx") or not code.strip():
        return None
    return code.strip().upper().replace(".", "-") + ".TO"


# Words that show a company name in a headline is NOT the subject of the story.
BROKER_NEXT = {"capital", "securities", "cowen", "nesbitt", "dominion"}   # "BMO Capital cuts ..."
OTHER_COMPANY_NEXT = {"bearings"}                                           # "RBC Bearings" is not RBC
ANALYST_PREV = {"downgraded", "upgraded", "initiated", "reiterated", "rated"}  # "stock downgraded Scotiabank"
ANALYST_VERBS = {"upgrades", "downgrades", "initiates", "reiterates", "forecasts", "forecast",
                 "predicts", "maintains", "rates", "covers"}               # a broker, always
ANALYST_VERBS_IF_NOTE = {"raises", "lowers", "cuts", "boosts", "lifts", "trims", "sets",
                         "estimates", "issues", "assumes", "resumes"}      # a broker, only in a rating note
ANALYST_NOTE = re.compile(r" (?:price target|pt|target|targets|estimates?|ratings?|coverage|"
                          r"recommendation|upgrade|downgrade|consensus|appreciation|outlook) ")
# Auto-written stock notes carry an exchange tag: "(NYSE:SLF)" becomes "nyseslf".
EXCHANGE_TAG = re.compile(r" (?:nysearca|nysemkt|nyseamerican|nyse|nasdaq|tsxv|tsx|tse|otc)[a-z]{1,6}(?: [a-z])? ")
_HOLD_VERB = (r"(?:reduces|trims|cuts|lowers|decreases|raises|boosts|lifts|increases|grows|adds|buys|"
              r"bought|sells|sold|acquires|acquired|purchases|purchased|takes|opens|has|holds|dumps|"
              r"upped|lifted|trimmed|raised|reduced|boosted|cut|lowered|increased|decreased|grown)")
HOLDER_ACTIVE = re.compile(rf" {_HOLD_VERB} (?:[a-z0-9]+ ){{0,3}}?(?:stake|position|positions|holdings|shares|stock) ")
HOLDER_PASSIVE = re.compile(rf" (?:shares|stock|position|stake)(?: [a-z]+)? {_HOLD_VERB} by ")


def _spans(text: str, alias: str) -> list[tuple[int, int]]:
    a = _norm(alias).strip()
    return [(m.start(), m.end()) for m in re.finditer(rf"(?<= ){re.escape(a)}(?= )", text)] if a else []


def _is_subject(text: str, start: int, end: int, note: bool, holder_end: int, holder_from: int) -> bool:
    """Is the company named at text[start:end] what the headline is about?"""
    after = text[end:].split()[:1]
    nxt = after[0] if after else ""
    if nxt in BROKER_NEXT or nxt in OTHER_COMPANY_NEXT:
        return False                                   # "BMO Capital cuts pt on Biontech"
    prev = text[:start].split()[-1:]
    if prev and prev[0] in ANALYST_PREV:
        return False                                   # "Geron downgraded (by) Scotiabank"
    if nxt in ANALYST_VERBS or (note and nxt in ANALYST_VERBS_IF_NOTE):
        return False                                   # a broker writing about someone else
    if note and text[:start].endswith(" by "):
        return False                                   # "price target raised by RBC"
    if start < holder_end or start >= holder_from > 0:
        return False                                   # the fund that holds the shares, not the stock
    return True


def match(title: str, symbols: list[str], names: dict[str, list[str]]) -> list[str]:
    """Our tickers a headline is about.

    A release tagged with TSX stock tags is about those companies, nothing
    else (banks are named as underwriters in other companies' releases).
    Otherwise: any of our company names in the headline, unless the name is a
    broker writing a note, or a fund whose share holdings an auto-written
    stock note reports."""
    tags = {t for t in (ticker_from_symbol(s) for s in symbols) if t}
    if tags:
        return sorted(t for t in tags if t in names)
    text = _norm(title)
    note = ANALYST_NOTE.search(text) is not None
    holder_end, holder_from = 0, 0
    if EXCHANGE_TAG.search(text):
        m = HOLDER_ACTIVE.search(text)
        if m:
            holder_end = m.start()            # names before the verb hold the shares
        m = HOLDER_PASSIVE.search(text)
        if m:
            holder_from = m.end()             # names after "by" hold the shares
    found = set()
    for t, ns in names.items():
        for n in ns:
            if any(_is_subject(text, a, b, note, holder_end, holder_from) for a, b in _spans(text, n)):
                found.add(t)
                break
    return sorted(found)


# --------------------------------------------------------------------------
# Parsing the two wires' sitemaps

def _utc_stamp(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")


def parse_newswire_index(xml_text: str) -> list[str]:
    root = ET.fromstring(xml_text)
    return [s.findtext("sm:loc", default="", namespaces=NS) for s in root.findall("sm:sitemap", NS)]


def parse_newswire(xml_text: str) -> list[dict]:
    """News-sitemap entries -> [{seendate, title, symbols, url}]."""
    root = ET.fromstring(xml_text)
    out = []
    for u in root.findall("sm:url", NS):
        n = u.find("news:news", NS)
        if n is None:
            continue
        title = " ".join((n.findtext("news:title", default="", namespaces=NS) or "").split())
        date = n.findtext("news:publication_date", default="", namespaces=NS)
        try:
            ts = pd.Timestamp(date)
            ts = ts.tz_localize(TZ) if ts.tzinfo is None else ts
        except (ValueError, TypeError):
            continue
        syms = (n.findtext("news:stock_tickers", default="", namespaces=NS) or "").split(",")
        if title:
            out.append({"seendate": _utc_stamp(ts), "title": title,
                        "symbols": [s for s in syms if s.strip()],
                        "url": u.findtext("sm:loc", default="", namespaces=NS)})
    return out


def parse_globe(xml_text: str) -> list[dict]:
    """Link-only sitemap -> [{seendate, title, symbols, url}]. The headline
    comes from the link's words; with no time given, it's stamped 23:59
    Toronto time so it always counts for the next trading day."""
    root = ET.fromstring(xml_text)
    out = []
    for u in root.findall("sm:url", NS):
        url = u.findtext("sm:loc", default="", namespaces=NS)
        m = GLOBE_PATH.search(urllib.parse.urlparse(url).path)
        if not m:
            continue
        y, mo, d, slug = m.groups()
        ts = pd.Timestamp(f"{y}-{mo}-{d} 23:59", tz=TZ)
        out.append({"seendate": _utc_stamp(ts), "title": slug.replace("-", " "),
                    "symbols": [], "url": url})
    return out


# --------------------------------------------------------------------------
# Polite fetching

class PoliteClient:
    def __init__(self, delay_s: float = DELAY_S, opener=None, sleep=time.sleep):
        self.delay_s, self._last, self.sleep = delay_s, 0.0, sleep
        self.opener = opener or urllib.request.urlopen
        self._robots: dict[str, urllib.robotparser.RobotFileParser] = {}
        self.requests = 0

    def _open(self, url: str) -> str:
        gap = time.time() - self._last
        if gap < self.delay_s:
            self.sleep(self.delay_s - gap)
        self._last = time.time()
        self.requests += 1
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Accept": "application/xml,text/xml,text/plain"})
        with self.opener(req, timeout=30) as r:
            return r.read().decode("utf-8", "replace")

    def allowed(self, url: str) -> bool:
        p = urllib.parse.urlparse(url)
        host = f"{p.scheme}://{p.netloc}"
        if host not in self._robots:
            rp = urllib.robotparser.RobotFileParser(f"{host}/robots.txt")
            try:
                rp.parse(self._open(f"{host}/robots.txt").splitlines())
            except urllib.error.HTTPError as e:
                if e.code in (404, 410):
                    rp.parse([])            # no robots.txt = no restrictions
                else:
                    raise Blocked(f"robots.txt returned HTTP {e.code}")
            self._robots[host] = rp
        return self._robots[host].can_fetch(USER_AGENT, url)

    def get_sitemap(self, url: str) -> str:
        if not self.allowed(url):
            raise Blocked(f"robots.txt disallows {url}")
        try:
            text = self._open(url)
        except urllib.error.HTTPError as e:
            raise Blocked(f"HTTP {e.code}")
        if "<urlset" not in text and "<sitemapindex" not in text:
            raise Blocked("answer was not a sitemap (maybe a bot check)")
        return text


def fetch_source(client: PoliteClient, source: str) -> list[dict]:
    if source == "newswire":
        pages = parse_newswire_index(client.get_sitemap(NEWSWIRE_INDEX))[:NEWSWIRE_MAX_PAGES]
        items = []
        for p in pages or [NEWSWIRE_INDEX]:
            items += parse_newswire(client.get_sitemap(p))
        return items
    if source == "globenewswire":
        return parse_globe(client.get_sitemap(GLOBE_LATEST))
    raise ValueError(source)


# --------------------------------------------------------------------------
# Storage

def _month_path(month: str):
    return NEWS_DIR / f"{month}.csv.gz"


def _read_month(month: str) -> pd.DataFrame:
    p = _month_path(month)
    if p.exists():
        return pd.read_csv(p, dtype=str, keep_default_na=False)
    return pd.DataFrame(columns=COLUMNS)


def _write_month(month: str, df: pd.DataFrame):
    NEWS_DIR.mkdir(exist_ok=True)
    df = df.sort_values(["seendate", "ticker", "title"])[COLUMNS]
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    # mtime=0 so an unchanged month gives a byte-identical file (no git noise)
    with gzip.GzipFile(_month_path(month), "wb", mtime=0) as f:
        f.write(buf.getvalue().encode())


def load_state() -> dict:
    if STATE_FILE.exists():
        s = json.loads(STATE_FILE.read_text())
        if "days" in s:
            return s
    return {"days": {}, "status": "never run"}


def save_state(state: dict):
    STATE_FILE.parent.mkdir(exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=0, sort_keys=True))


def load_headlines() -> pd.DataFrame:
    files = sorted(NEWS_DIR.glob("*.csv.gz")) if NEWS_DIR.exists() else []
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files],
                     ignore_index=True)


def store(rows: list[dict]) -> int:
    """Add matched releases to the month files; returns how many were new."""
    if not rows:
        return 0
    new = pd.DataFrame(rows, columns=COLUMNS)
    added = 0
    for month, part in new.groupby(new["seendate"].str[:6]):
        month = f"{month[:4]}-{month[4:]}"
        old = _read_month(month)
        both = pd.concat([old, part], ignore_index=True).drop_duplicates(["ticker", "url", "title"])
        added += len(both) - len(old)
        if len(both) != len(old):
            _write_month(month, both)
    return added


# --------------------------------------------------------------------------
# Collecting (once per weekday)

def collect(client: PoliteClient | None = None, now: pd.Timestamp | None = None,
            names: dict[str, list[str]] | None = None, sources=SOURCES) -> dict:
    client = client or PoliteClient()
    names = names or load_names()
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    day = str(now.tz_convert(TZ).date())
    state = load_state()
    results, rows, added = {}, [], 0
    try:
        for src in sources:
            try:
                items = fetch_source(client, src)
                results[src] = f"ok: {len(items)} releases"
            except Blocked as e:
                results[src] = f"stopped politely: {e}"
                print(f"  {src}: {results[src]} (not retrying today)")
                continue
            except Exception as e:  # network hiccup or a format change
                results[src] = f"error: {type(e).__name__}: {str(e)[:100]}"
                print(f"  {src}: {results[src]}")
                continue
            hits = 0
            for it in items:
                for t in match(it["title"], it["symbols"], names):
                    rows.append({"seendate": it["seendate"], "ticker": t, "title": it["title"],
                                 "source": src, "url": it["url"]})
                    hits += 1
            print(f"  {src}: {len(items)} releases read, {hits} about our companies")
        added = store(rows)
    finally:
        # Whatever happened, record what each site said today, so a failure
        # in storing or parsing is visible and the next run knows where it is.
        ok = any(r.startswith("ok") for r in results.values())
        state["days"][day] = {"sources": results, "new": added, "ok": ok}
        ok_days = sorted(d for d, v in state["days"].items() if v.get("ok"))
        state.update(first_day=ok_days[0] if ok_days else None,
                     last_day=ok_days[-1] if ok_days else None,
                     status=("ok" if results and all(r.startswith("ok") for r in results.values())
                             else "; ".join(f"{k} {v}" for k, v in results.items()) or "failed before reading"),
                     last_run=now.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M"),
                     requests_last_run=client.requests)
        save_state(state)
    print(f"News: {added} new releases about our companies stored "
          f"({client.requests} requests). Status: {state['status']}")
    return state


# --------------------------------------------------------------------------
# Features

def trading_date(seendate: pd.Series, calendar: pd.DatetimeIndex, sunday: bool = False) -> pd.Series:
    """The trading day whose row a headline belongs to.

    Seen before 4 pm Toronto -> that day (or the next trading day if a
    weekend/holiday); seen at/after 4 pm -> the next trading day.

    sunday=True is the "Sunday timing" variant (hn_sun): HN decides on Sunday
    evening, so from Friday 4 pm until Sunday noon headlines belong to FRIDAY's
    row. The weekly trade is entered at Monday's open, so a Saturday headline
    is known in time. (Sunday noon, not later: GDELT's Sunday file isn't out by
    Sunday evening.) The default is the original Friday-close timing (hn).
    """
    ts = pd.to_datetime(seendate, format="%Y%m%dT%H%M%SZ", utc=True).dt.tz_convert(TZ)
    dow, hour = ts.dt.dayofweek, ts.dt.hour
    day = ts.dt.tz_localize(None).dt.normalize()
    weekend = pd.Series(False, index=ts.index)
    if sunday:
        weekend = ((dow == 4) & (hour >= CLOSE_HOUR)) | (dow == 5) | ((dow == 6) & (hour < WEEKEND_CUTOFF_HOUR))
        day = day.where(~weekend, day - pd.to_timedelta(dow - 4, unit="D"))
    day = day + pd.to_timedelta(((hour >= CLOSE_HOUR) & ~weekend).astype(int), unit="D")
    pos = calendar.searchsorted(day.to_numpy())
    out = pd.Series(pd.NaT, index=seendate.index, dtype="datetime64[ns]")
    ok = pos < len(calendar)
    out[ok] = calendar[pos[ok]]
    return out


def _windows(state: dict) -> list[tuple[str, str]]:
    """Sitemap collection, plus the GDELT history span when it is present."""
    out = []
    if state.get("first_day") and state.get("last_day"):
        out.append((state["first_day"], state["last_day"]))
    hist = state.get("history") or {}
    if hist.get("first_day") and hist.get("last_day"):
        out.append((hist["first_day"], hist["last_day"]))
    return out


def coverage_state() -> dict:
    """Sitemap state, with the GDELT history span attached when we have one."""
    state = load_state()
    from .gdelt import load_history
    hist = load_history()
    if hist.get("first_day") and hist.get("last_day"):
        state["history"] = {"first_day": hist["first_day"], "last_day": hist["last_day"],
                            "days": len(hist.get("done", [])),
                            "missing": list(hist.get("missing") or [])}
    return state


def coverage_mask(state: dict, calendar: pd.DatetimeIndex, tickers: list[str],
                  sunday: bool = False) -> pd.DataFrame:
    """True on days whose news we have fully: from COVER_DAYS after a window
    starts (so the rolling 4-week numbers are complete) through its last day.
    The sitemap window and the GDELT history window are combined."""
    ok = np.zeros(len(calendar), dtype=bool)
    for first, last in _windows(state):
        ok |= (calendar >= pd.Timestamp(first) + pd.Timedelta(days=COVER_DAYS)) & \
              (calendar <= pd.Timestamp(last))
    # A missing file is unknown. So is any later day whose 20-trading-day
    # window would have counted that gap as zero headlines.
    unknown = unknown_trading_days(state, calendar, sunday)
    if len(unknown):
        bad = pd.Series(calendar.isin(unknown), index=calendar)
        bad = bad.rolling(20, min_periods=1).max().fillna(0).astype(bool)
        ok &= ~bad.to_numpy()
    return pd.DataFrame({t: ok for t in tickers}, index=calendar)


def unknown_trading_days(state: dict, calendar: pd.DatetimeIndex, sunday: bool = False) -> pd.DatetimeIndex:
    """Trading days whose news file was missing. A missing day is unknown,
    not a day with zero headlines. The file date is stamped 23:59 UTC, so
    the unknown session is the next one, same as a stored headline."""
    missing = (state.get("history") or {}).get("missing") or []
    stamps = []
    for day in missing:
        s = str(day).replace("-", "")
        if len(s) == 8 and s.isdigit():
            stamps.append(f"{s}T235900Z")
    if not stamps or len(calendar) == 0:
        return pd.DatetimeIndex([])
    mapped = trading_date(pd.Series(stamps), pd.DatetimeIndex(calendar), sunday)
    return pd.DatetimeIndex(mapped.dropna().unique())


def build_features(heads: pd.DataFrame, calendar: pd.DatetimeIndex, tickers: list[str],
                   state: dict, words=None, sunday: bool = False) -> pd.DataFrame:
    """One row per (Date, ticker) with the HN news features (NaN where the
    news history isn't complete yet)."""
    calendar = pd.DatetimeIndex(sorted(calendar))
    words = words or load_words()
    zeros = pd.DataFrame(0.0, index=calendar, columns=tickers)
    N, S, E = zeros.copy(), zeros.copy(), zeros.copy()
    if len(heads):
        h = heads[heads["ticker"].isin(tickers)].copy()
        h["Date"] = trading_date(h["seendate"], calendar, sunday)
        h = h.dropna(subset=["Date"])
        scored = [score_title(t, words) for t in h["title"]]
        h["s"] = [s for s, _ in scored]
        h["e"] = [float(e) for _, e in scored]
        g = h.groupby(["Date", "ticker"]).agg(n=("s", "size"), s=("s", "sum"), e=("e", "max"))
        N = g["n"].unstack().reindex(index=calendar, columns=tickers).fillna(0.0)
        S = g["s"].unstack().reindex(index=calendar, columns=tickers).fillna(0.0)
        E = g["e"].unstack().reindex(index=calendar, columns=tickers).fillna(0.0)

    # A missing file is unknown. Leave it blank, and blank any later day
    # whose 5- or 20-day window would have treated that gap as zero news.
    unknown = unknown_trading_days(state, calendar, sunday)
    if len(unknown):
        N.loc[N.index.isin(unknown)] = np.nan
        S.loc[S.index.isin(unknown)] = np.nan
        E.loc[E.index.isin(unknown)] = np.nan

    def roll(df, n):
        filled = df.fillna(0).rolling(n, min_periods=1).sum()
        if not df.isna().to_numpy().any():
            return filled
        bad = df.isna().rolling(n, min_periods=1).max().fillna(0)
        return filled.where(bad == 0)

    n5, n20 = roll(N, 5), roll(N, 20)   # 20 trading days ~ the 4 weeks we require
    s5, s20 = roll(S, 5), roll(S, 20)
    sent5 = (s5 / n5.where(n5 > 0)).fillna(0.0)
    sent20 = (s20 / n20.where(n20 > 0)).fillna(0.0)
    attention = np.log((n5 + 1) / (n20 * 5 / 20 + 1))
    mask = coverage_mask(state, calendar, tickers, sunday)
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


_TABLES: dict[str, pd.DataFrame] = {}


def set_table(table: pd.DataFrame | None, variant: str = "fri"):
    """Tests: plant a feature table for one timing variant ("fri" or "sun");
    None clears them all."""
    if table is None:
        _TABLES.clear()
    else:
        _TABLES[variant] = table


def feature_table(variant: str = "fri") -> pd.DataFrame:
    """News features for every cached trading day, computed once per run.
    variant "fri": news up to Friday's close (hn). "sun": weekend news counts
    for Friday's row, picks made Sunday evening (hn_sun)."""
    if variant not in _TABLES:
        from . import data
        mkt_path = data._cache_path(data.MARKET_TICKER)
        if not mkt_path.exists():
            return pd.DataFrame(columns=NEWS_FEATURES,
                                index=pd.MultiIndex.from_arrays([[], []], names=["Date", "ticker"]))
        _, market = data.load_cached([])
        tickers = list(load_names())
        _TABLES[variant] = build_features(load_headlines(), market.index, tickers, coverage_state(),
                                          sunday=(variant == "sun"))
    return _TABLES[variant]


# --------------------------------------------------------------------------
# The HN model

def base_model() -> str:
    from . import config
    return config.load().get("hn", {}).get("base_model", DEFAULT_BASE)


class NewsModel:
    """Our own model (default: logistic regression) trained on the 23 price
    features PLUS the HN news features. Looks like a scikit-learn classifier."""

    MIN_ROWS = 1000

    def __init__(self, hold_days: int = 1, base: str | None = None, seed: int = 0,
                 news: bool = True, variant: str = "fri"):
        """news=False builds the "twin": the same base model, trained on exactly
        the same rows, but never shown the news. HN's fair comparison."""
        from . import models
        self.want_news = news
        self.base = base or base_model()
        self.model = models.make(self.base, seed=seed, hold_days=hold_days)
        self.table = feature_table(variant)

    def _join(self, X: pd.DataFrame) -> pd.DataFrame:
        from .model import require_date_index
        require_date_index(X.index, "HN news features")
        F = self.table.reindex(X.index)
        F.columns = NEWS_FEATURES
        return pd.concat([X, F], axis=1)

    def covered(self, index: pd.Index) -> np.ndarray:
        from .model import require_date_index
        require_date_index(index, "HN news features")
        return self.table.reindex(index).notna().all(axis=1).to_numpy()

    def fit(self, X, y):
        cov = self.covered(X.index)
        enough = bool(cov.sum() >= self.MIN_ROWS)
        # Both HN and its twin learn only from days whose news is complete, so
        # any difference between them is the news, not a different amount of data.
        rows = cov if enough else np.ones(len(X), dtype=bool)
        self.use_news = self.want_news and enough
        X_in = self._join(X) if self.use_news else X
        self.model.fit(X_in[rows], y[rows])
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._join(X) if self.use_news else X)


def status() -> dict:
    s = coverage_state()
    days = s.get("days", {})
    hist = s.get("history") or {}
    out = {"status": s.get("status"), "last_run": s.get("last_run"),
           "first_day": s.get("first_day"),
           "days_collected": sum(1 for v in days.values() if v.get("ok")),
           "cover_days": COVER_DAYS}
    if hist.get("first_day"):
        out["history_first"] = hist["first_day"]
        out["history_last"] = hist["last_day"]
        if not out["first_day"]:
            out["first_day"] = hist["first_day"]
            out["days_collected"] = hist.get("days", 0)
            out["status"] = "history from GDELT daily files"
    return out
