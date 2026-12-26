# Stock-tracker · TSX Model Lab

**Can machine learning beat the Toronto Stock Exchange?** This project runs
three ML models trained here, two open-source AI models downloaded as-is,
and three simple rules against each other, under the same rules and the same
costs. They're scored against buying every stock, holding the TSX 60 index
fund (XIU), real AI-run ETFs, and the experts' picks on BNN Bloomberg's
Market Call.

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
| Pretrained | `kronos` | [Kronos-small](https://github.com/shiyu-coder/Kronos), open-source finance foundation model (MIT), used zero-shot |
| Ours + news | `hn` | **Harbinger Northwire**: our logistic regression on the price features plus news features (release volume, mood, change in mood, earnings mentions) from Canadian press releases scored with our own word list (`config/hn_words.json`). Always compared with the same model without news. Weekly styles only. |
| Pretrained | `chronos` | [Chronos-Bolt-small](https://github.com/amazon-science/chronos-forecasting), Amazon's open-source forecaster (Apache 2.0), used zero-shot |

Pretrained models may have seen the backtest years during their own training,
so their backtests can be flattered; their live paper trades are the clean
test.

**Outside scorekeepers**

- **Real AI-run ETFs:** AIEQ (US, IBM Watson-based) and ARTI (TSX, generative AI), from their market prices.
- **BNN Bloomberg Market Call:** every expert "Top Pick" is recorded and scored against XIU over the same days, plus an "inverse" version that bets against them (Canada's answer to the old Inverse Cramer ETF). Picks are read once a day from the video sitemap BNN publishes for crawlers, with an honest User-Agent, robots.txt checks and 3-second gaps. If BNN ever refuses, collection pauses and `config/market_call_picks.csv` can be edited by hand.
- **Graveyard:** the Cramer ETFs (SJIM, LJIM) and Canada's first AI-run ETF (MIND), all closed.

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
- **ECHO experiment.** Does predicting a trade's return (or rank) instead of yes/no help, and do industry-peer features help? Four comparisons against the plain `gbm`, rules fixed in `PLAN.md` before any result; run with `python -m stocktracker echo`. Research only: no live trading unless one passes. The backtest chart can show the ECHO models too (tick box above it); their lines come from the always-pick-the-top test, so compare them with `gbm (never skips)`.
- **Frozen research prices.** Yahoo's adjusted prices change slightly on every download, which moved backtest totals between identical runs. Research reads one fixed copy instead, with a SHA-256 checksum per file in `research/MANIFEST.json` ([where the copy is](#the-frozen-prices)); the holdout is not in those files. `coverage` checks both price caches for truncated or broken history, `audit` checks every entry, exit and embargo date, and `repro` measures how much seeds and tiny price changes move the results. Rules in `PLAN.md`.
- **Live paper trading.** Every model's picks are logged before the next open and scored afterwards, in `paper/<style>.csv`. The site shows each day's result next to XIU and the AI funds (AIEQ, ARTI.TO) bought and sold at the same times ("same days", no costs).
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
python -m stocktracker market-call   # collect + score BNN Market Call picks
python -m stocktracker news          # Harbinger Northwire: read press-release sitemaps (polite) + show stored headlines
python -m stocktracker forecast      # Kronos + Chronos (needs requirements-models.txt + torch)
python -m stocktracker build-site    # writes site/index.html
python -m stocktracker final-test    # the locked holdout. Once. Seriously.
python -m pytest -q
```

`compare` and the other research commands need the frozen prices. See the next section.

## The frozen prices

The research runs on 48 files of daily prices from Yahoo Finance. Yahoo doesn't allow passing its data on, so they are not in this repo. `research/MANIFEST.json` is: it lists every file with its checksum, so anyone who has the files can prove they are the same ones.

**Without the files**, use your own download: delete `research/MANIFEST.json` in your copy, then run `fetch` and `compare`. Your totals will differ a little from the published ones, because Yahoo's adjusted prices change slightly on every download.

**Setup for the daily job** (once, by the owner):

1. Make a **private** repo called `Stock-tracker-data`, and upload the 48 CSV files to its top level.
2. Make a [fine-grained access token](https://github.com/settings/personal-access-tokens/new) for that one repo, with **Contents: Read-only**.
3. In this repo, open Settings > Secrets and variables > Actions, and save the token as `RESEARCH_PRICES_TOKEN`.

If the token is missing or has expired, the run says so and skips the leaderboard, ECHO, audit and experiments. No new recommendation card or ECHO Adaptive pick can be made either, and on a day when a card is due the run fails and the site isn't updated. The daily paper trading carries on and its logs are saved.

**On your own computer**, put the 48 files in `research/prices/` (git ignores that folder) and check them with `python -m stocktracker freeze --check`.

**To freeze again**, delete `research/MANIFEST.json` in a visible commit that says why. Then run `fetch`, `coverage` and `freeze` on your own computer, copy the new files to the private repo, and commit the new manifest.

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
| `stocktracker/foundation.py` | Kronos / Chronos forecasts, cached in `reports/forecasts/` |
| `stocktracker/trackers.py` | Real AI-run ETFs + the graveyard |
| `stocktracker/news.py` | Harbinger Northwire: polite press-release collector, our word-list scoring, news features, HN model |
| `config/hn_names.csv`, `config/hn_words.json` | Company names to match in headlines, and our sentiment word list (edit freely) |
| `news/` | Collected headlines, one file per month |
| `stocktracker/marketcall.py` | Polite BNN Market Call collector + scoring |
| `stocktracker/site.py` | Static scoreboard site |
| `.github/workflows/update.yml` | Daily automation + GitHub Pages deploy |

## Harbinger Northwire: news sources and plan

Full step-by-step plan: [PLAN.md](PLAN.md).

**Now:** Canadian press releases, read once per weekday from the news
sitemaps that Newswire.ca and GlobeNewswire publish for crawlers (allowed by
their robots.txt; about 9 requests a day, one every 3 seconds; a site that
refuses is left alone until the next day). These lists only cover the last
day or two, so HN's news history starts on the day collection started. It
needs 4 weeks before its first test and months before the result means much.

**History:** GDELT's published daily files, not the search API (that API
limits requests per internet address and refused GitHub's shared runners).
The 15-minute files have real page titles but are far too big (~0.5 GB a
day). The daily files are ~30 MB and have no title, so the headline is the words
in the article URL, and a company counts only when its name is in that
headline. The eight-year backfill is a one-off, on a machine that is not a
shared CI address. Weekdays only catch up the last few days:

```bash
python -m stocktracker gdelt-history              # resumes the full history
python -m stocktracker gdelt-history --max-days 5 # what the weekday job runs
```

**Two HN timings, side by side:** `hn` uses news up to Friday's close and picks
right after it. `hn_sun` also counts weekend headlines (Friday 4 pm to Sunday
noon, in the backtest too) and picks Sunday evening, still before Monday's
open. Both are tested against a no-news twin so we can choose by evidence.

## Automation

`.github/workflows/update.yml` runs Mon-Fri at 22:30 UTC (after the 4 p.m.
ET close): fetch prices, update paper trades, rebuild the leaderboard on
Fridays, commit the logs, deploy the site. It can also be run from the
Actions tab ("Run workflow"). Needs Settings > Pages > Source:
**GitHub Actions**.

## Ideas to try next

- More models: TimesFM, a small neural net, an ensemble
- Intraday (5-minute) bars for daily entries and exits
- Earnings-date features (skip stocks reporting that week)
- Position sizing and a stop-loss rule
