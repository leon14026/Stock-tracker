"""Freeze the research prices, so every experiment reads the same numbers.

THE PROBLEM
    Yahoo re-computes "adjusted" prices (for dividends and splits) every time we
    download them, and the last digits change a little. gbm and rf are sensitive
    enough to those last digits that the same code gave different totals on
    different days. Research results are only comparable if the data underneath
    them stands still.

WHAT FREEZING DOES
    research/prices/<T>.csv   one file per stock (+ the XIU market proxy), cut at
                              the holdout date, so the locked holdout is not in
                              these files at all
    research/MANIFEST.json    for every file a SHA-256 checksum (a fingerprint of
                              the file's exact bytes: change one digit and the
                              checksum changes completely), row count and first/
                              last date, plus a checksum of the whole set

    Research commands (compare, echo, audit, repro) read the frozen files and
    verify every checksum first. If anything was edited, added or removed they
    stop with an error instead of quietly using different data. Live paper
    trading keeps using fresh downloads: it needs today's prices.

    Freezing is refused if the price coverage check fails, and refused if a
    manifest already exists. To re-freeze, delete research/MANIFEST.json in a
    visible commit and say why.

WHERE THE FILES ARE
    Only the manifest is in this public repo. The prices are Yahoo's, and Yahoo
    does not allow passing them on, so git ignores research/prices/ and the files
    are kept in a private repo (README, "The frozen prices"). The checksums prove
    that the files put there are the ones the results came from.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

import pandas as pd

from . import coverage, data
from .config import ROOT

PRICES_DIR = ROOT / "research" / "prices"
MANIFEST = ROOT / "research" / "MANIFEST.json"
REQUESTS = ROOT / "config" / "requests.json"
NOT_HERE = ("The frozen research prices are not in research/prices. They are Yahoo data, so this public "
            "repo holds only their checksums. README, \"The frozen prices\", says where they go, "
            "and how to use your own download instead.")


class FreezeError(RuntimeError):
    pass


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_hash(files: dict, holdout: str, universe_sha: str) -> str:
    """One checksum for the whole set: names, file checksums, holdout date, universe."""
    lines = [f"{name} {files[name]['sha256']}" for name in sorted(files)]
    lines += [f"holdout {holdout}", f"universe {universe_sha}"]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def exists() -> bool:
    return MANIFEST.exists()


def _universe_sha() -> str:
    return sha256_file(data.UNIVERSE_FILE)


def _code_commit() -> str | None:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def freeze(settings: dict, today: pd.Timestamp | None = None, cov: dict | None = None) -> dict:
    """Write research/prices + MANIFEST.json from the live research cache."""
    if MANIFEST.exists():
        raise FreezeError("research/MANIFEST.json already exists, so the research prices are "
                          "already frozen. To re-freeze, delete it in a visible commit and say why.")
    cov = cov or coverage.run(settings, today=today)
    if not cov["ok"]:
        raise FreezeError("Price coverage failed, so nothing was frozen:\n  " + "\n  ".join(cov["failures"][:10]))

    holdout = settings["holdout_start"]
    universe = data.load_universe()
    PRICES_DIR.mkdir(parents=True, exist_ok=True)
    files = {}
    for t in [data.MARKET_TICKER, *universe]:
        df = pd.read_csv(data._cache_path(t), index_col="Date", parse_dates=True)
        df = df[df.index < holdout]
        out = PRICES_DIR / data._cache_path(t).name
        df.to_csv(out, lineterminator="\n")
        files[out.name] = {"ticker": t, "sha256": sha256_file(out), "rows": int(len(df)),
                           "first": str(df.index[0].date()), "last": str(df.index[-1].date())}
    usha = _universe_sha()
    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "what": "Yahoo Finance daily bars (yfinance, auto_adjust=True), cut before the locked holdout",
        "holdout_start": str(holdout.date()),
        "last_date_included": max(f["last"] for f in files.values()),
        "universe_sha256": usha,
        "code_commit": _code_commit(),
        "yfinance": getattr(__import__("yfinance"), "__version__", None) if _has("yfinance") else None,
        "pandas": pd.__version__,
        "coverage_summary": cov["summary"],
        "coverage_warnings": len(cov["warnings"]),
        "files": files,
        "manifest_sha256": set_hash(files, str(holdout.date()), usha),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _has(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def verify(settings: dict | None = None) -> dict:
    """Recompute every checksum. Returns the manifest, or raises FreezeError."""
    if not MANIFEST.exists():
        raise FreezeError("No research/MANIFEST.json: the research prices are not frozen yet.")
    m = json.loads(MANIFEST.read_text())
    files = m["files"]
    on_disk = {p.name for p in PRICES_DIR.glob("*.csv")} if PRICES_DIR.exists() else set()
    if not on_disk:
        raise FreezeError(NOT_HERE)
    problems = []
    if set_hash(files, m["holdout_start"], m["universe_sha256"]) != m["manifest_sha256"]:
        problems.append("the manifest itself was edited (its set checksum does not match)")
    for name in sorted(on_disk - set(files)):
        problems.append(f"{name}: not in the manifest (added after the freeze)")
    for name, rec in files.items():
        p = PRICES_DIR / name
        if not p.exists():
            problems.append(f"{name}: missing")
            continue
        if sha256_file(p) != rec["sha256"]:
            problems.append(f"{name}: checksum differs (the file was changed)")
            continue
        df = pd.read_csv(p, index_col="Date", parse_dates=True)
        if len(df) != rec["rows"] or str(df.index[0].date()) != rec["first"] or str(df.index[-1].date()) != rec["last"]:
            problems.append(f"{name}: rows or dates differ from the manifest")
        if (df.index >= pd.Timestamp(m["holdout_start"])).any():
            problems.append(f"{name}: contains rows from the locked holdout")
    if _universe_sha() != m["universe_sha256"]:
        problems.append("config/universe.txt changed since the freeze")
    if settings is not None and str(settings["holdout_start"].date()) != m["holdout_start"]:
        problems.append(f"holdout_start is now {settings['holdout_start'].date()}, frozen at {m['holdout_start']}")
    if problems:
        raise FreezeError("The frozen research prices do not verify:\n  " + "\n  ".join(problems))
    return m


def load(settings: dict | None = None) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict]:
    """Verified frozen prices, in the same shape data.load_cached returns."""
    m = verify(settings)
    bars, market = {}, None
    for name, rec in m["files"].items():
        df = pd.read_csv(PRICES_DIR / name, index_col="Date", parse_dates=True)
        if rec["ticker"] == data.MARKET_TICKER:
            market = df
        else:
            bars[rec["ticker"]] = df
    return bars, market, m


# ---- one-time requests (config/requests.json) -----------------------------------------

def request_state(name: str) -> str:
    try:
        return json.loads(REQUESTS.read_text()).get(name, "not_requested")
    except FileNotFoundError:
        return "not_requested"


def mark_done(name: str, note: str = ""):
    r = json.loads(REQUESTS.read_text())
    r[name] = f"done {datetime.now(timezone.utc).strftime('%Y-%m-%d')}" + (f" ({note})" if note else "")
    REQUESTS.write_text(json.dumps(r, indent=2) + "\n")
