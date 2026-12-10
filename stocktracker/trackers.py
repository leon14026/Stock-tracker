"""Real-world AI funds, tracked from their public prices.

These are actual exchange-traded funds whose stock picking is run by AI.
Their prices are the honest scoreboard of how "AI picks stocks" has done
with real money, so we put them on the same charts as our models.

Also remembered here: famous trackers that no longer exist, because the
graveyard is part of the lesson.
"""

from __future__ import annotations

import pandas as pd

from . import data

GRAVEYARD = [
    {"name": "Inverse Cramer Tracker ETF (SJIM)",
     "what": "Bet against Jim Cramer's TV stock picks.",
     "fate": "Closed Feb 2024 after losing about 15% since its March 2023 launch.",
     "source": "https://www.wealthmanagement.com/etfs/jim-cramer-etfs-are-history-closure-struggling-short-fund"},
    {"name": "Long Cramer Tracker ETF (LJIM)",
     "what": "Bought Jim Cramer's TV stock picks.",
     "fate": "Closed in 2023, five months before its inverse sibling.",
     "source": "https://www.investmentnews.com/etfs/second-etf-inspired-by-jim-cramer-closing/248532"},
    {"name": "Horizons Active A.I. Global Equity ETF (MIND)",
     "what": "Canada's first ETF run entirely by AI (launched Nov 2017).",
     "fate": "Terminated May 2022.",
     "source": "https://www.globalx.ca/news/press-releases/horizons-etfs-announces-march-2022-etf-closures"},
]


def load(ticker: str) -> pd.DataFrame | None:
    path = data._cache_path(ticker)
    return pd.read_csv(path, index_col="Date", parse_dates=True) if path.exists() else None


def curve(ticker: str, dates: pd.DatetimeIndex) -> pd.Series | None:
    """Growth of $1 held from the first of `dates` it existed on (NaN before)."""
    df = load(ticker)
    if df is None:
        return None
    close = df["Close"].reindex(dates, method="ffill")
    close[dates < df.index[0]] = float("nan")
    first = close.first_valid_index()
    if first is None:
        return None
    return close / close[first]


def total_pct(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
    df = load(ticker)
    if df is None:
        return None
    c = df["Close"]
    before, window = c[c.index < start], c[(c.index >= start) & (c.index <= end)]
    if window.empty:
        return None
    base = before.iloc[-1] if len(before) else window.iloc[0]
    return round(float((window.iloc[-1] / base - 1) * 100), 2)


def summary(settings: dict) -> list[dict]:
    """Trailing returns for each AI fund next to XIU over the same window."""
    out = []
    xiu = load(data.MARKET_TICKER)
    if xiu is None:
        return out
    end = xiu.index[-1]
    for ticker, desc in settings.get("trackers", {}).items():
        df = load(ticker)
        if df is None:
            continue
        row = {"ticker": ticker, "description": desc, "since": str(df.index[0].date()),
               "as_of": str(df.index[-1].date()), "periods": {}}
        for label, days in (("1 year", 365), ("3 years", 365 * 3)):
            start = end - pd.Timedelta(days=days)
            if df.index[0] <= start:
                row["periods"][label] = {"fund": total_pct(ticker, start, end),
                                         "xiu": total_pct(data.MARKET_TICKER, start, end)}
        start = df.index[0]
        row["periods"]["since launch"] = {"fund": total_pct(ticker, start, end),
                                          "xiu": total_pct(data.MARKET_TICKER, start, end)}
        out.append(row)
    return out
