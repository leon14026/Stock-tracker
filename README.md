# Stock-tracker

A learning project: a machine-learning **day-trading watchlist for the Toronto
Stock Exchange (TSX)**, built to be tested honestly and **paper-traded** (fake
money) before anyone trusts it.

**The plan: trade once a week, at most 5 stocks.** After Friday's close it
scores ~45 large TSX stocks and answers:

> "Using only what we know now, how likely is this stock to rise between
> Monday's open and the exit, by more than trading costs?"

The exit is Friday's close by default (a weekly swing trade), or Monday's
close with `--hold-days 1` (one day-trade session a week). `--daily` switches
to classic every-day day trading, for comparison.

New to stocks? Read **[LEARN.md](LEARN.md)** first. It explains every idea the
code uses, in order.

> **Not financial advice.** This is an educational tool. Most day traders lose
> money, and a good backtest does not mean future profit.

## Setup

```bash
git clone https://github.com/leon14026/Stock-tracker.git
cd Stock-tracker
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Use

```bash
python -m stocktracker demo          # offline: see the model on fake data first
python -m stocktracker fetch         # download ~6 years of daily TSX prices
python -m stocktracker compare       # daily vs weekly-1day vs weekly-swing, side by side
python -m stocktracker backtest      # detailed test of the weekly plan vs "buy everything"
python -m stocktracker backtest --importance   # + which features matter

# Every Friday evening (or weekend):
python -m stocktracker fetch
python -m stocktracker watchlist     # this week's top 5, logged as paper trades
# The following Friday evening:
python -m stocktracker fetch
python -m stocktracker paper-update  # fill in how last week's picks did
```

Useful options: `--hold-days 1` (sell Monday close), `--top-n 3`,
`--min-prob 0.55`, `--cost 0.002` (0.20% per round trip), `--daily`.
Edit `config/universe.txt` to change the stocks.

Run the tests: `python -m pytest -q`

## How it works

| Step | File | What happens |
|---|---|---|
| Data | `stocktracker/data.py` | Daily Open/High/Low/Close/Volume from Yahoo Finance, cached in `data/` |
| Features | `stocktracker/features.py` | 23 inputs: momentum, gaps, volatility, RSI, volume spikes, market context, ranks vs other stocks |
| Model | `stocktracker/model.py` | Gradient-boosted trees, tested walk-forward (train on the past, test on the next month, repeat) |
| Backtest | `stocktracker/backtest.py` | Top-N picks per signal day (weekly by default), buy at next open, sell at the exit close, minus costs, vs buying every stock |
| Paper trading | `stocktracker/cli.py` | Logs each watchlist to `paper_trades.csv` and scores it against what really happened |

The tests check that the code never peeks at future prices, that it finds
**no** edge in pure random data, and that it **does** find a pattern planted in
fake data.

## Can an international student use this?

Building and paper-trading it: yes, no restrictions. Trading real money: read
the "Rules for you" section at the end of [LEARN.md](LEARN.md) first.

## Roadmap ideas

- Intraday (5-minute) bars for entries and exits inside the day
- News/earnings-date features (avoid trading the day of earnings)
- Position sizing and a stop-loss rule in the backtest
- A small dashboard for the paper-trading record
