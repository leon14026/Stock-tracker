"""BNN Bloomberg "Market Call" tracker: Canada's closest thing to Jim Cramer.

Every weekday on BNN Bloomberg's Market Call, a portfolio manager names their
"Top Picks". We record each pick, then score it: buy at the next open, hold
up to a year, compare with holding XIU over the same days. The "inverse"
strategy does the opposite: it bets against every pick (like the old
Inverse Cramer ETF).

HOW PICKS ARE COLLECTED (politely)
  * Reads only the video sitemap BNN publishes for crawlers (listed in its
    robots.txt), never article pages, and checks robots.txt before each read.
  * Identifies itself honestly (User-Agent names this project and its URL).
  * At most one request every 3 seconds, once a day, only days not yet read.
  * If BNN refuses (403/429/captcha/unexpected page), it stops at once,
    records that it was blocked, and the tracker keeps working from the
    picks file, which you can edit by hand.

THE PICKS FILE: config/market_call_picks.csv
  date, expert, company, ticker, source, url
  Add a row by hand any time (source = manual). If a ticker was guessed
  wrong, just fix it; manual edits are never overwritten.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import pandas as pd

from . import data
from .config import ROOT

PICKS_FILE = ROOT / "config" / "market_call_picks.csv"
STATE_FILE = ROOT / "reports" / "market_call_state.json"
SITE = "https://www.bnnbloomberg.ca"
INDEX_URL = f"{SITE}/arc/outboundfeeds/sitemap-video-index/"
USER_AGENT = ("Stock-tracker/0.4 (student research project; once-daily sitemap read; "
              "+https://github.com/leon14026/Stock-tracker)")
DELAY_S = 3.0
COLUMNS = ["date", "expert", "company", "ticker", "source", "url"]
NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9",
      "video": "http://www.google.com/schemas/sitemap-video/1.1"}
TITLE_RE = re.compile(r"^\s*(?P<expert>.+?)['’]s?\s+Top Picks\s*:\s*(?P<picks>.+?)\s*$", re.I)


class Blocked(Exception):
    pass


# --------------------------------------------------------------------------
# Parsing

def parse_title(title: str) -> tuple[str, list[str]] | None:
    """"Ivana Delevska's Top Picks: Astera Labs, Zscaler & Ciena"
    -> ("Ivana Delevska", ["Astera Labs", "Zscaler", "Ciena"]). Ignores
    'Past Picks' (those are reviews of old picks, not new ones)."""
    m = TITLE_RE.match(title or "")
    if not m:
        return None
    text = m["picks"]
    head, sep, last = text.rpartition(" & ")
    if not sep:
        head, sep, last = text.rpartition(" and ")
    parts = (head.split(",") + [last]) if sep else text.split(",")
    picks = [p.strip(" .;") for p in parts if p.strip(" .;")]
    return m["expert"].strip(), picks


def parse_day_sitemap(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for url in root.findall("sm:url", NS):
        loc = url.findtext("sm:loc", default="", namespaces=NS)
        title = url.findtext("video:video/video:title", default="", namespaces=NS)
        lastmod = url.findtext("sm:lastmod", default="", namespaces=NS)
        parsed = parse_title(title)
        if parsed:
            expert, picks = parsed
            date = (lastmod or "")[:10]
            for company in picks:
                out.append({"date": date, "expert": expert, "company": company,
                            "ticker": "", "source": "auto", "url": loc})
    return out


def parse_index(xml_text: str) -> list[str]:
    root = ET.fromstring(xml_text)
    return [s.findtext("sm:loc", default="", namespaces=NS) for s in root.findall("sm:sitemap", NS)]


# --------------------------------------------------------------------------
# Polite fetching

class PoliteClient:
    def __init__(self, delay_s: float = DELAY_S, opener=None):
        self.delay_s, self._last = delay_s, 0.0
        self.opener = opener or urllib.request.urlopen
        self.robots = urllib.robotparser.RobotFileParser(f"{SITE}/robots.txt")
        self._robots_loaded = False

    def _wait(self):
        gap = time.time() - self._last
        if gap < self.delay_s:
            time.sleep(self.delay_s - gap)
        self._last = time.time()

    def allowed(self, url: str) -> bool:
        if not self._robots_loaded:
            self._wait()
            req = urllib.request.Request(f"{SITE}/robots.txt", headers={"User-Agent": USER_AGENT})
            try:
                with self.opener(req, timeout=20) as r:
                    self.robots.parse(r.read().decode("utf-8", "replace").splitlines())
            except urllib.error.HTTPError as e:
                raise Blocked(f"robots.txt returned HTTP {e.code}")
            self._robots_loaded = True
        return self.robots.can_fetch(USER_AGENT, url)

    def get(self, url: str) -> str:
        if not self.allowed(url):
            raise Blocked(f"robots.txt disallows {url}")
        self._wait()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Accept": "application/xml,text/xml"})
        try:
            with self.opener(req, timeout=30) as r:
                text = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            raise Blocked(f"HTTP {e.code} for {url}")
        if "<urlset" not in text and "<sitemapindex" not in text:
            raise Blocked(f"unexpected response for {url} (not a sitemap; maybe a bot check)")
        return text


# --------------------------------------------------------------------------
# Picks file + state

def load_picks() -> pd.DataFrame:
    if PICKS_FILE.exists():
        return pd.read_csv(PICKS_FILE, dtype=str, keep_default_na=False)
    return pd.DataFrame(columns=COLUMNS)


def save_picks(df: pd.DataFrame):
    PICKS_FILE.parent.mkdir(exist_ok=True)
    df = df.drop_duplicates(subset=["date", "expert", "company"], keep="first")
    df.sort_values(["date", "expert", "company"]).to_csv(PICKS_FILE, index=False)


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"days_read": [], "status": "never run"}


def save_state(state: dict):
    STATE_FILE.parent.mkdir(exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1))


def collect(client: PoliteClient | None = None, max_days: int = 60, log=print) -> int:
    """Read day-sitemaps not yet read (always re-reading the newest two days,
    which may still be growing). Returns new picks added."""
    client = client or PoliteClient()
    state = load_state()
    picks = load_picks()
    before = len(picks)
    now = datetime.now(timezone.utc).isoformat(timespec="minutes")
    try:
        days = [u for u in parse_index(client.get(INDEX_URL)) if "sitemap-video-by-day/" in u]
        days = days[:max_days]
        recent = set(days[:2])
        for url in days:
            if url in state["days_read"] and url not in recent:
                continue
            found = pd.DataFrame(parse_day_sitemap(client.get(url)), columns=COLUMNS)
            if len(found):
                picks = pd.concat([picks, found], ignore_index=True)
            if url not in state["days_read"]:
                state["days_read"].append(url)
        state.update(status="ok", last_ok=now, message="")
    except Blocked as e:
        state.update(status="blocked", last_blocked=now,
                     message=f"{e}. Collection paused; add picks by hand in {PICKS_FILE.name}.")
        log(f"Market Call: stopped politely ({e})")
    except Exception as e:  # network trouble, malformed XML
        state.update(status="error", last_error=now, message=str(e)[:200])
        log(f"Market Call: error ({e})")
    save_picks(picks)
    picks = load_picks()
    save_state(state)
    added = len(picks) - before
    log(f"Market Call: {added} new picks ({len(picks)} total). Status: {state['status']}")
    return added


# --------------------------------------------------------------------------
# Company name -> ticker

def resolve_tickers(search=None, log=print) -> int:
    """Fill empty tickers using Yahoo Finance search. Rows you've edited
    (non-empty ticker) are left alone. Unknown names are marked '?' so they
    aren't searched again every day; replace '?' by hand to fix one."""
    picks = load_picks()
    todo = picks["ticker"] == ""
    if not todo.any():
        return 0
    if search is None:
        import yfinance as yf

        def search(q):
            return yf.Search(q, max_results=6).quotes

    resolved, cache = 0, {}
    for i in picks.index[todo]:
        name = picks.at[i, "company"]
        if name not in cache:
            ticker = "?"
            try:
                cands = [q["symbol"] for q in (search(name) or [])
                         if q.get("quoteType") in ("EQUITY", "ETF") and q.get("symbol")]
                tsx = [c for c in cands if c.endswith(".TO")]
                if cands:
                    ticker = (tsx or cands)[0]   # prefer the Toronto listing
            except Exception as e:
                log(f"  search failed for {name!r}: {e}")
            cache[name] = ticker
            time.sleep(0.5)
        picks.at[i, "ticker"] = cache[name]
        resolved += cache[name] != "?"
    save_picks(picks)
    log(f"Market Call: resolved {resolved} tickers")
    return resolved


def pick_tickers() -> list[str]:
    p = load_picks()
    return sorted({t for t in p["ticker"] if t and t != "?"})


# --------------------------------------------------------------------------
# Scoring

def score(max_hold_days: int = 365) -> dict:
    """Each pick: buy at the first open after the show, sell at the latest
    close or after max_hold_days. Same window for XIU. Inverse = bet against."""
    picks = load_picks()
    xiu_path = data._cache_path(data.MARKET_TICKER)
    if picks.empty or not xiu_path.exists():
        return {"picks": [], "summary": None, "state": load_state()}
    xiu = pd.read_csv(xiu_path, index_col="Date", parse_dates=True)
    rows = []
    for _, p in picks.iterrows():
        row = {k: p[k] for k in ("date", "expert", "company", "ticker", "source")}
        path = data.market_call_path(p["ticker"]) if p["ticker"] not in ("", "?") else None
        if path is None or not path.exists():
            rows.append(row)
            continue
        px = pd.read_csv(path, index_col="Date", parse_dates=True)
        after = px[px.index > pd.Timestamp(p["date"])]
        if after.empty:
            rows.append(row)
            continue
        entry_day = after.index[0]
        window = after[after.index <= entry_day + pd.Timedelta(days=max_hold_days)]
        exit_day = window.index[-1]
        ret = window["Close"].iloc[-1] / window["Open"].iloc[0] - 1
        xw = xiu[(xiu.index >= entry_day) & (xiu.index <= exit_day)]
        xret = xw["Close"].iloc[-1] / xw["Open"].iloc[0] - 1 if len(xw) else float("nan")
        row.update(entry=str(entry_day.date()), exit=str(exit_day.date()),
                   days=int((exit_day - entry_day).days),
                   ret_pct=round(ret * 100, 2), xiu_pct=round(xret * 100, 2),
                   beat_xiu=bool(ret > xret))
        rows.append(row)
    df = pd.DataFrame(rows)
    scored = df.dropna(subset=["ret_pct"]) if "ret_pct" in df else df.iloc[0:0]
    summary = None
    if len(scored):
        summary = {
            "picks": int(len(scored)), "unscored": int(len(df) - len(scored)),
            "experts": int(scored["expert"].nunique()),
            "first": str(scored["date"].min()), "last": str(scored["date"].max()),
            "avg_pick_pct": round(float(scored["ret_pct"].mean()), 2),
            "avg_xiu_pct": round(float(scored["xiu_pct"].mean()), 2),
            "avg_inverse_pct": round(float(-scored["ret_pct"].mean()), 2),
            "beat_xiu_rate": round(float(scored["beat_xiu"].mean()), 3),
            "avg_days_held": round(float(scored["days"].mean()), 1),
        }
    recent = df.sort_values("date", ascending=False).head(40)
    return {"picks": json.loads(recent.to_json(orient="records")), "summary": summary,
            "state": load_state()}
