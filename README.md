# Stock-tracker · TSX Model Lab

**Can machine learning beat the Toronto Stock Exchange?** This project runs
three common ML models and three simple rules against each other, under the
same rules and the same costs, and scores them against two baselines: buying
every stock, and just holding the TSX 60 index fund (XIU).

**Live scoreboard:** https://leon14026.github.io/Stock-tracker/
(rebuilt automatically after every TSX close by GitHub Actions)

New to stocks? Read **[LEARN.md](LEARN.md)**. It explains every idea the code
uses, in order.

> **Not financial advice.** Paper trading only. Most active traders lose
> money, and a good backtest does not mean future profit.

## What gets compared

| | Strategy | Idea |
|---|---|---|
| ML | `gbm` gradient-boosted trees | many small trees, each fixing the last one's errors |
| ML | `rf` random forest | many trees on random slices of data, averaged |
| ML | `logreg` logistic regression | weighted sum of features; the simple reality check |
| Rule | `momentum` | buy last week's winners |
| Rule | `reversal` | buy yesterday's losers |
| Rule | `random` | random picks: anything that can't beat this has no skill |

Each under three trading styles (`config/settings.json`):

| Style | When | Picks | Exit |
|---|---|---|---|
| `daily` | every day | top 3 | same-day close |
| `weekly-1day` | after Friday's close | top 5 | Monday close |
| `weekly-swing` | after Friday's close | top 5 | Friday close |

## How it stays honest

- **No look-ahead.** Features only use data up to the decision day (tested).
- **Walk-forward testing.** Train on the past, test on the next block, retrain, repeat. Never shuffled k-fold.
- **Embargo.** Multi-day trades that haven't finished yet are kept out of training.
- **Costs on every trade.** 0.10% round trip by default.
- **Locked holdout.** Everything from **2025-12-01** is hidden from tuning and tested exactly once (`final-test`).
- **Live paper trading.** Every model's picks are logged before the next open and scored afterwards, in `paper/<style>.csv`.
- **Sanity tests.** On pure random data nothing wins; on data with a planted pattern the models find it.

## Run it yourself

```bash
git clone https://github.com/leon14026/Stock-tracker.git
cd Stock-tracker
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m stocktracker demo          # offline, on fake data
python -m stocktracker fetch         # 8 years of daily TSX prices
python -m stocktracker compare       # leaderboard: every model x style, before the holdout
python -m stocktracker backtest --style daily --model rf --importance
python -m stocktracker watchlist --style weekly-swing --model gbm
python -m stocktracker paper-run     # fill finished paper trades, log new picks
python -m stocktracker paper-report
python -m stocktracker build-site    # writes site/index.html
python -m stocktracker final-test    # the locked holdout. Once. Seriously.
python -m pytest -q
```

## Layout

| File | Role |
|---|---|
| `stocktracker/data.py` | Yahoo Finance download + cache (drops today's unfinished bar) |
| `stocktracker/features.py` | 23 features + the target (next open to exit close) |
| `stocktracker/models.py` | The model zoo |
| `stocktracker/model.py` | Walk-forward, embargo, holdout cut |
| `stocktracker/backtest.py` | Trade replay, costs, stats, XIU benchmark |
| `stocktracker/evaluate.py` | Leaderboard across models and styles |
| `stocktracker/paper.py` | Live paper-trading logs |
| `stocktracker/site.py` | Static scoreboard site |
| `.github/workflows/update.yml` | Daily automation + GitHub Pages deploy |

## Automation

`.github/workflows/update.yml` runs Mon-Fri at 22:30 UTC (after the 4 p.m.
ET close): fetch prices, update paper trades, rebuild the leaderboard on
Fridays, commit the logs, deploy the site. It can also be run from the
Actions tab ("Run workflow"). Needs Settings > Pages > Source:
**GitHub Actions**.

## Ideas to try next

- More models: a small neural net, XGBoost/LightGBM, an ensemble of the three
- Intraday (5-minute) bars for daily entries and exits
- Earnings-date features (skip stocks reporting that week)
- Position sizing and a stop-loss rule
