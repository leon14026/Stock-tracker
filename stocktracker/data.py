"""Download and cache daily price data (OHLCV) from Yahoo Finance.

OHLCV = Open, High, Low, Close, Volume: the five numbers that describe one
trading day for one stock.
  Open   - price of the first trade after the 9:30 a.m. ET bell
  High   - highest price traded that day
  Low    - lowest price traded that day
  Close  - price at the 4:00 p.m. ET close
  Volume - number of shares that changed hands

We cache each ticker to data/<TICKER>.csv so you don't re-download every run.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UNIVERSE_FILE = Path(__file__).resolve().parent.parent / "config" / "universe.txt"

# iShares S&P/TSX 60 ETF. One share tracks the 60 biggest TSX companies, so we
# use it as "the market" to compare every stock against.
MARKET_TICKER = "XIU.TO"

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def load_universe(path: Path | None = None) -> list[str]:
    tickers = []
    for line in (path or UNIVERSE_FILE).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            tickers.append(line.upper())
    return tickers


def _cache_path(ticker: str) -> Path:
    return DATA_DIR / f"{ticker.replace('.', '_')}.csv"


def drop_unfinished_day(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """During market hours Yahoo returns today's bar so far. Its 'close' is
    just the latest price, so using it would poison features and targets.
    Drop today's bar until 16:30 Toronto time."""
    now = now or pd.Timestamp.now(tz="America/Toronto")
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 30):
        return df.iloc[:-1]
    return df


def fetch(tickers: list[str], years: int = 8) -> list[str]:
    """Download daily bars for each ticker (plus the market ETF) and cache them.

    Returns the tickers that failed so you can fix the universe file.
    """
    import yfinance as yf  # imported here so tests don't need it

    DATA_DIR.mkdir(exist_ok=True)
    failed = []
    for ticker in [MARKET_TICKER, *tickers]:
        try:
            df = yf.download(
                ticker,
                period=f"{years}y",
                interval="1d",
                auto_adjust=True,  # adjusts for splits and dividends
                progress=False,
                multi_level_index=False,
            )
        except Exception as exc:  # network errors, delisted tickers
            print(f"  ! {ticker}: {exc}")
            failed.append(ticker)
            continue
        if df is None or df.empty:
            print(f"  ! {ticker}: no data returned")
            failed.append(ticker)
            continue
        df = df[COLUMNS].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        df = drop_unfinished_day(df)
        df.to_csv(_cache_path(ticker))
        print(f"  {ticker}: {len(df)} days, last {df.index[-1].date()}")
    return failed


def market_call_path(ticker: str) -> Path:
    """Short Market Call downloads must never replace research history."""
    return DATA_DIR / "market_call" / _cache_path(ticker).name


def fetch_batch(tickers: list[str], years: int = 2) -> list[str]:
    """Download many tickers in one request (used for Market Call picks).
    Returns tickers with no data."""
    import yfinance as yf

    (DATA_DIR / "market_call").mkdir(parents=True, exist_ok=True)
    if not tickers:
        return []
    raw = yf.download(tickers, period=f"{years}y", interval="1d", auto_adjust=True,
                      progress=False, group_by="ticker", threads=True)
    missing = []
    for t in tickers:
        try:
            df = raw[t] if len(tickers) > 1 else raw
            df = df[COLUMNS].dropna()
        except Exception:
            df = None
        if df is None or df.empty:
            missing.append(t)
            continue
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        drop_unfinished_day(df).to_csv(market_call_path(t))
    return missing


def load_cached(tickers: list[str]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Read cached CSVs. Returns ({ticker: bars}, market_bars)."""
    market_path = _cache_path(MARKET_TICKER)
    if not market_path.exists():
        raise FileNotFoundError("No cached data. Run:  python -m stocktracker fetch")
    market = pd.read_csv(market_path, index_col="Date", parse_dates=True)
    bars = {}
    for t in tickers:
        p = _cache_path(t)
        if p.exists():
            bars[t] = pd.read_csv(p, index_col="Date", parse_dates=True)
    return bars, market
