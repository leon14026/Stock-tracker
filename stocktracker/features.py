"""Turn raw price bars into features (inputs) and a target (what we predict).

THE QUESTION THE MODEL ANSWERS
    "Using only what I know at today's close, if I buy at the NEXT open and
     sell at the close HOLD_DAYS trading days later, will I beat my costs?"

    hold_days=1  buy and sell the same day (day trading, no overnight risk)
    hold_days=5  buy Monday open, sell Friday close (weekly swing trade)

THE GOLDEN RULE: NO PEEKING INTO THE FUTURE ("look-ahead bias")
    Every feature for date t uses data from date t or earlier. The target uses
    dates after t. If a feature accidentally used future data, the backtest
    would look amazing and the model would fail with real money.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_1d", "ret_5d", "ret_10d", "ret_20d",
    "oc_ret_1d", "gap_1d", "range_1d",
    "vol_10d", "vol_20d", "atr_pct_14",
    "rsi_14", "dist_sma20", "dist_sma50",
    "vol_ratio_20", "dollar_vol_20",
    "mkt_ret_1d", "mkt_ret_5d", "rel_ret_5d",
    "dow",
    # cross-sectional ranks: how a stock compares with the others that day
    "rank_ret_1d", "rank_ret_5d", "rank_vol_ratio_20", "rank_rsi_14",
]

# Peer features (the ECHO experiment): how the OTHER stocks in the same industry
# group moved, today and on earlier days. A stock that lags its peers may still
# be catching up. See config/sectors.csv for the groups.
PEER_FEATURES = [
    "peer_ret_1d", "peer_ret_lag1", "peer_ret_lag2_3", "peer_ret_lag4_5",
    "peer_ret_5d", "peer_gap_1d", "peer_gap_5d", "peer_agree", "peer_vol_surprise",
]

TARGET_RET = "trade_ret"     # next open -> close hold_days later
TARGET = "target_up"         # 1 if that return beats our trading cost


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Relative Strength Index, 0-100. Above 70 = 'overbought' (has risen a lot
    lately), below 30 = 'oversold'. Traders watch it for snap-backs."""
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def stock_features(df: pd.DataFrame, market: pd.DataFrame, hold_days: int = 1) -> pd.DataFrame:
    o, h, l, c, v = (df[k] for k in ["Open", "High", "Low", "Close", "Volume"])
    out = pd.DataFrame(index=df.index)

    # Returns: % change in price over the last N days ("momentum")
    for n in (1, 5, 10, 20):
        out[f"ret_{n}d"] = c.pct_change(n)

    out["oc_ret_1d"] = c / o - 1                 # today's open-to-close move
    out["gap_1d"] = o / c.shift(1) - 1           # today's open vs yesterday's close
    out["range_1d"] = (h - l) / c                # how wide today's swing was

    # Volatility: how much the price jumps around. Day traders need movement,
    # but more movement also means more risk.
    daily = c.pct_change()
    out["vol_10d"] = daily.rolling(10).std()
    out["vol_20d"] = daily.rolling(20).std()

    # ATR (Average True Range) as % of price: typical daily swing size.
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    out["atr_pct_14"] = tr.rolling(14).mean() / c

    out["rsi_14"] = rsi(c, 14)

    # Distance from moving averages: is the price stretched above/below trend?
    out["dist_sma20"] = c / c.rolling(20).mean() - 1
    out["dist_sma50"] = c / c.rolling(50).mean() - 1

    # Volume: unusual volume often means news or big players moving.
    out["vol_ratio_20"] = v / v.rolling(20).mean()
    # Liquidity: average dollars traded per day (log scale).
    out["dollar_vol_20"] = np.log1p((c * v).rolling(20).mean())

    # Market context (the TSX 60 ETF)
    mc = market["Close"].reindex(df.index).ffill()
    out["mkt_ret_1d"] = mc.pct_change()
    out["mkt_ret_5d"] = mc.pct_change(5)
    out["rel_ret_5d"] = out["ret_5d"] - out["mkt_ret_5d"]   # beating the market?

    out["dow"] = df.index.dayofweek  # 0=Mon .. 4=Fri

    # Target: buy at tomorrow's open, sell at the close hold_days trading days
    # later. shift(-k) looks k days ahead; this column is ONLY the answer key,
    # never an input.
    out[TARGET_RET] = c.shift(-hold_days) / o.shift(-1) - 1
    return out


def load_peers(path=None) -> dict[str, str]:
    """ticker -> industry group, from config/sectors.csv (lines starting with # are notes)."""
    from .config import ROOT
    path = path or ROOT / "config" / "sectors.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, comment="#")
    return dict(zip(df["ticker"], df["group"]))


def _peer_mean(wide: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """For every stock and date: the average of the OTHER stocks in its group
    (never itself). NaN if it has no peers that day."""
    out = pd.DataFrame(np.nan, index=wide.index, columns=wide.columns)
    for g in sorted(set(groups.values())):
        cols = [t for t in wide.columns if groups.get(t) == g]
        if len(cols) < 2:
            continue
        sub = wide[cols]
        total, count = sub.sum(axis=1), sub.notna().sum(axis=1)
        for t in cols:
            n = count - sub[t].notna().astype(int)
            out[t] = (total - sub[t].fillna(0)) / n.where(n > 0)
    return out


def peer_features(data: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """The PEER_FEATURES for a (Date, ticker) table that has ret_1d, ret_5d and
    vol_ratio_20. Every value for date t uses only dates t and earlier."""
    wide = lambda col: data[col].unstack("ticker")
    r1, r5 = wide("ret_1d"), wide("ret_5d")
    up = (r1 > 0).astype(float).where(r1.notna())
    p1 = _peer_mean(r1, groups)
    p5 = _peer_mean(r5, groups)
    cols = {
        "peer_ret_1d": p1,
        "peer_ret_lag1": p1.shift(1),
        "peer_ret_lag2_3": p1.shift(2).rolling(2).mean(),
        "peer_ret_lag4_5": p1.shift(4).rolling(2).mean(),
        "peer_ret_5d": p5,
        "peer_gap_1d": r1 - p1,
        "peer_gap_5d": r5 - p5,
        "peer_agree": _peer_mean(up, groups),
        "peer_vol_surprise": _peer_mean(wide("vol_ratio_20"), groups),
    }
    out = pd.concat({k: v.stack(future_stack=True) for k, v in cols.items()}, axis=1)
    out.index = out.index.set_names(["Date", "ticker"])
    return out.reindex(data.index)[PEER_FEATURES]


def build_dataset(bars: dict[str, pd.DataFrame], market: pd.DataFrame,
                  cost: float = 0.001, hold_days: int = 1,
                  peers: dict[str, str] | None = None) -> pd.DataFrame:
    """Stack every ticker into one long table indexed by (Date, ticker).

    cost: round-trip trading cost as a fraction (0.001 = 0.10%). A trade only
    counts as a 'win' if it beats this, because fees and the bid-ask spread
    come out of every trade.
    """
    frames = []
    for t, df in bars.items():
        f = stock_features(df, market, hold_days)
        f["ticker"] = t
        frames.append(f)
    data = pd.concat(frames).reset_index().set_index(["Date", "ticker"]).sort_index()

    for col in ("ret_1d", "ret_5d", "vol_ratio_20", "rsi_14"):
        data[f"rank_{col}"] = data.groupby(level="Date")[col].rank(pct=True)

    if peers:
        data = data.join(peer_features(data, peers))

    data = data.replace([np.inf, -np.inf], np.nan)
    data[TARGET] = (data[TARGET_RET] > cost).astype(float)
    data.loc[data[TARGET_RET].isna(), TARGET] = np.nan
    return data
