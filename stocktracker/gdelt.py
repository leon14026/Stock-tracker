"""Historical headlines from GDELT's raw daily files (not the search API).

WHY NOT THE SEARCH API
  api.gdeltproject.org limits requests per internet address and answered
  GitHub's shared runners with HTTP 429 on the first request. Raw files on
  data.gdeltproject.org are ordinary downloads of files GDELT already
  publishes. The eight-year backfill is a long job (tens of gigabytes
  downloaded and thrown away). Run it once, on a machine that is not a
  shared CI address, then commit the matched headlines. The weekday
  workflow only fetches the last few days, one published file at a time.

WHICH FILES
  Daily GKG 1.0: https://data.gdeltproject.org/gkg/YYYYMMDD.gkg.csv.zip
  About 3–32 MB per day (recently ~30 MB). From 2018-09 through 2026-12
  that is on the order of 60–90 GB downloaded and thrown away; we keep
  only rows about our companies.

  The 15-minute GKG 2.1 files do carry a page title (since Sept 2019, inside
  the Extras XML), but one slot is already ~6 MB and a day is ~0.5 GB, so
  eight years is well over a terabyte. Too big for this project. The daily
  file has no title. It has the outlet, a list of organization names, and
  the article URL. The headline we score is the words in the URL (the same
  idea as GlobeNewswire links). Several outlets often carry one story; we
  keep one row per company per headline per day.

TIMING
  The daily file has a date and no time of day, so each row is stamped
  23:59 UTC. That is after the 4 pm Toronto close, so the headline counts
  for the next trading day (the safe side, same as GlobeNewswire).

MATCHING
  A company counts only when its name is in the headline (the URL words).
  GDELT's organization list is a hint used to skip irrelevant lines, not
  a reason to store the row. A short alias followed by "capital" is the
  broker (BMO Capital, RBC Capital) writing about someone else.

  Days GDELT never published are missing, not quiet. They stay out of
  the coverage window, and so does any later day whose rolling window
  would have counted that gap as zero headlines.

THIS IS NOT THE SAME AS THE LIVE SITEMAPS
  Live collection reads Newswire.ca and GlobeNewswire press releases.
  These files are any article whose headline names one of our companies.
  The weekday job also fetches recent daily files, so the live series
  stays on the same source as this history. Same storage columns.
"""

from __future__ import annotations

import io
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import pandas as pd

from . import news
from .config import ROOT

STATE_FILE = ROOT / "reports" / "gdelt_state.json"
GKG_BASE = "https://data.gdeltproject.org/gkg"
USER_AGENT = ("Stock-tracker-HN/0.3 (student research; downloads published GDELT daily "
              "GKG files once, not the search API; +https://github.com/leon14026/Stock-tracker)")
HISTORY_START = "2018-09-01"   # lines up with the 8 years of prices
SOURCE = "gdelt"
WORKERS = 3          # published daily files, not the rate-limited search API

_EXT = re.compile(r"\.(html?|php|aspx|cms)$", re.I)
_UDIV = "<UDIV>"


class Missing(Exception):
    """That day's file is not on the server."""


def load_history() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"done": [], "missing": [], "status": "never run"}


def save_history(state: dict):
    STATE_FILE.parent.mkdir(exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=0, sort_keys=True))


def _needles(names: dict[str, list[str]]) -> re.Pattern:
    bits = sorted({n.strip().lower() for ns in names.values() for n in ns if len(n.strip()) >= 3},
                  key=len, reverse=True)
    return re.compile("|".join(re.escape(b) for b in bits))


def split_urls(field: str) -> list[str]:
    return [u.strip() for u in str(field).split(_UDIV) if u.strip().startswith("http")]


def slug_title(url: str) -> str:
    """Headline taken from the URL path, the way GlobeNewswire links work.
    Short or id-like tails ('article_2e1e.html') are not headlines."""
    path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
    seg = _EXT.sub("", path.rstrip("/").rsplit("/", 1)[-1])
    seg = re.sub(r"\s+", " ", seg.replace("_", " ").replace("-", " ")).strip().lower()
    words = [w for w in seg.split() if not w.isdigit()]
    if len(words) < 3:
        return ""
    letters = sum(c.isalpha() for c in seg)
    if letters < 8:
        return ""
    return " ".join(words)


def headline_tickers(title: str, names: dict[str, list[str]]) -> list[str]:
    """Tickers whose name is in the headline.

    A short alias (RBC, BMO) counts only when it is the subject. Followed by
    "capital" it is the broker writing about someone else, so it does not count.
    A longer name ("Bank of Montreal") still counts.
    """
    text = news._norm(title)
    found = []
    for ticker, aliases in names.items():
        hits = [a for a in aliases if news._norm(a) in text]
        if not hits:
            continue
        if any(len(a.strip()) > 4 for a in hits):
            found.append(ticker)
            continue
        if all(f"{news._norm(a).strip()} capital" in text for a in hits):
            continue
        found.append(ticker)
    return found


def rows_from_gkg(blob: bytes, day: str, names: dict[str, list[str]]) -> list[dict]:
    """Matched headlines in one daily file. `day` is YYYYMMDD."""
    needle = _needles(names)
    seendate = f"{day}T235900Z"
    found: dict[tuple[str, str], dict] = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        with zf.open(zf.namelist()[0]) as raw:
            first = True
            for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace"):
                if first:
                    first = False
                    if line.startswith("DATE\t"):
                        continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 11:
                    continue
                # Themes and locations are long and are not who the article is about.
                if needle.search((parts[6] + " " + parts[10]).lower()) is None:
                    continue
                urls = split_urls(parts[10])
                title, url = "", urls[0] if urls else ""
                for u in urls:
                    t = slug_title(u)
                    if len(t) > len(title):
                        title, url = t, u
                # The organization list is only a hint that a line might matter.
                # The company is whoever the headline itself names. "bmo capital
                # cuts pt biontech" is a note about BioNTech, not Bank of Montreal.
                tickers = headline_tickers(title, names) if title else []
                if not tickers or not url:
                    continue
                for ticker in tickers:
                    found.setdefault((ticker, title), {
                        "seendate": seendate, "ticker": ticker, "title": title,
                        "source": SOURCE, "url": url})
    return list(found.values())


def refit_stored(names: dict[str, list[str]] | None = None) -> tuple[int, int]:
    """Reassign stored gdelt rows from the headline. Press-release rows stay.
    Returns (gdelt rows kept, gdelt rows removed)."""
    names = names or news.load_names()
    before = after = 0
    if not news.NEWS_DIR.exists():
        return 0, 0
    for path in sorted(news.NEWS_DIR.glob("*.csv.gz")):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "source" not in df.columns or df.empty:
            continue
        other = df[df["source"] != SOURCE]
        gd = df[df["source"] == SOURCE]
        before += len(gd)
        rows = []
        seen = set()
        for rec in gd.to_dict("records"):
            key = (rec["seendate"], rec["title"], rec["url"])
            if key in seen:
                continue
            seen.add(key)
            for ticker in headline_tickers(rec["title"], names):
                rows.append({"seendate": rec["seendate"], "ticker": ticker,
                             "title": rec["title"], "source": SOURCE, "url": rec["url"]})
        after += len(rows)
        both = pd.concat([other, pd.DataFrame(rows, columns=news.COLUMNS)], ignore_index=True)
        both = both.drop_duplicates(["ticker", "url", "title"])
        month = path.name[:7]  # YYYY-MM
        news._write_month(month, both)
    return after, before - after


def _default_open(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def fetch_day(day: str, opener=_default_open, sleep=time.sleep) -> bytes | None:
    """Download one daily zip. None if GDELT has no file that day.
    Raises news.Blocked on 403/429 (stop the run; do not hop around it)."""
    url = f"{GKG_BASE}/{day}.gkg.csv.zip"
    for attempt in (1, 2):
        try:
            return opener(url)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (403, 429):
                raise news.Blocked(f"GDELT raw files returned HTTP {e.code} for {day}")
            if attempt == 1 and e.code >= 500:
                sleep(15)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 1:
                sleep(15)
                continue
            raise
    return None


def _iso(day: str) -> str:
    return day if "-" in day else f"{day[:4]}-{day[4:6]}-{day[6:]}"


def _span(done: set[str], missing: set[str], start: str, end: str) -> tuple[str | None, str | None]:
    """Coverage runs from `start` through the first day we have not handled.

    A later day that was read on an earlier run must not make the gap in
    between look covered.
    """
    first = last = None
    for d in pd.date_range(start, end, freq="D"):
        key = d.strftime("%Y%m%d")
        if key not in done and key not in missing:
            break
        if first is None:
            first = key
        last = key
    if first is None:
        return None, None
    return _iso(first), _iso(last)


def _process_day(day: str):
    """Download and match one day. Top-level so a process pool can call it."""
    try:
        blob = fetch_day(day)
    except news.Blocked as e:
        return "blocked", day, str(e)
    except Exception as e:
        return "error", day, f"{type(e).__name__}: {e}"
    if blob is None:
        return "missing", day, None
    return "rows", day, rows_from_gkg(blob, day, news.load_names())


def backfill(start: str = HISTORY_START, end: str | None = None, max_days: int | None = None,
             names: dict[str, list[str]] | None = None, opener=_default_open,
             sleep=time.sleep, log=print) -> dict:
    """Download each missing day, keep rows about our companies, resume later.

    Days are walked oldest first. A day is marked done only after its rows
    are stored. 403/429 stops the run with that day unmarked.
    """
    names = names or news.load_names()
    end = end or str((pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)).date())
    state = load_history()
    done, missing = set(state.get("done", [])), set(state.get("missing", []))
    days = [d.strftime("%Y%m%d") for d in pd.date_range(start, end, freq="D")]
    todo = [d for d in days if d not in done and d not in missing]
    if max_days is not None:
        todo = todo[:max_days]
    added = int(state.get("rows_stored", 0))
    new_rows = 0
    stopped = None
    stop = threading.Event()
    log(f"GDELT daily files: {len(todo)} days to read ({start} to {end}), "
        f"{len(done)} already done")

    def work(day: str):
        if stop.is_set():
            return "skip", day, None
        try:
            blob = fetch_day(day, opener=opener, sleep=sleep)
        except news.Blocked as e:
            stop.set()
            return "blocked", day, str(e)
        except Exception as e:
            stop.set()
            return "error", day, f"{type(e).__name__}: {e}"
        if blob is None:
            return "missing", day, None
        return "rows", day, rows_from_gkg(blob, day, names)

    finished = 0
    if todo:
        # Threads when a test supplies its own opener (a process can't see it).
        # Processes for the real download, so matching isn't stuck on one core.
        pool = (ThreadPoolExecutor if opener is not _default_open else ProcessPoolExecutor)
        jobs = work if opener is not _default_open else _process_day
        with pool(max_workers=WORKERS) as ex:
            futs = [ex.submit(jobs, d) for d in todo]
            try:
                for fut in as_completed(futs):
                    kind, day, payload = fut.result()
                    if kind == "skip":
                        continue
                    if kind == "blocked":
                        stopped = f"stopped politely: {payload}"
                        stop.set()
                        log(f"GDELT history: {stopped}")
                        continue
                    if kind == "error":
                        stopped = f"stopped: {day} {payload}"
                        stop.set()
                        log(f"GDELT history: {stopped}")
                        continue
                    if kind == "missing":
                        missing.add(day)
                        log(f"  {day}: no file")
                    else:
                        rows = payload
                        new_rows += news.store(rows)
                        added += len(rows)
                        done.add(day)
                    finished += 1
                    ordered = sorted(done)
                    first, last = _span(done, missing, start, end)
                    state.update(done=ordered, missing=sorted(missing), rows_stored=added,
                                 first_day=first, last_day=last, start=start, end=end,
                                 status="running",
                                 last_run=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M"))
                    save_history(state)
                    if finished % 25 == 0 or finished == 1:
                        n_rows = len(payload) if kind == "rows" else 0
                        log(f"  {day}: {n_rows} headlines ({finished} days this run)")
            finally:
                for fut in futs:
                    fut.cancel()
    ordered = sorted(done)
    first, last = _span(done, missing, start, end)
    if stopped:
        status = stopped
    else:
        pending = [d for d in days if d not in done and d not in missing]
        status = "ok" if not pending else f"partial: {len(pending)} days left"
    state.update(done=ordered, missing=sorted(missing), rows_stored=added,
                 first_day=first, last_day=last, start=start, end=end, status=status,
                 rows_added_this_run=new_rows,
                 last_run=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M"))
    save_history(state)
    added = new_rows
    log(f"GDELT history: {added} new headlines stored. "
        f"{len(done)} days read, {len(missing)} missing. Status: {state['status']}")
    return state
