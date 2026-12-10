# Stock-tracker

A learning project: a machine-learning **day-trading watchlist for the Toronto
Stock Exchange (TSX)**, built to be tested honestly and **paper-traded** (fake
money) before anyone trusts it.

Every evening it answers one question for ~45 large TSX stocks:

> "Using only what we know at today's close, how likely is this stock to rise
> between tomorrow's open and tomorrow's close, by more than trading costs?"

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
python -m stocktracker backtest      # honest walk-forward test vs "buy everything"
python -m stocktracker backtest --importance   # + which features matter
python -m stocktracker watchlist     # tomorrow's top 3, logged as paper trades
# ...next evening, after the 4 p.m. ET close:
python -m stocktracker fetch
python -m stocktracker paper-update  # fill in how yesterday's picks did
python -m stocktracker paper-report
```

Useful options: `--top-n 5`, `--min-prob 0.55`, `--cost 0.002` (0.20% per
round trip). Edit `config/universe.txt` to change the stocks.

Run the tests: `python -m pytest -q`

## How it works

| Step | File | What happens |
|---|---|---|
| Data | `stocktracker/data.py` | Daily Open/High/Low/Close/Volume from Yahoo Finance, cached in `data/` |
| Features | `stocktracker/features.py` | 23 inputs: momentum, gaps, volatility, RSI, volume spikes, market context, ranks vs other stocks |
| Model | `stocktracker/model.py` | Gradient-boosted trees, tested walk-forward (train on the past, test on the next month, repeat) |
| Backtest | `stocktracker/backtest.py` | Top-N picks per day, buy at open, sell at close, minus costs, vs buying every stock |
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
