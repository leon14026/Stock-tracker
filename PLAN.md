# Plan

What's done, what's next, and what's waiting on something. Steps are tied to
conditions, not dates.

## Harbinger Northwire (HN): our own news model

**Done**
- HN model: logistic regression on the 23 price features plus news features
  (release volume, mood, change in mood, earnings mentions), scored with our
  own word list (`config/hn_words.json`).
- Always compared with the same model without news, on the same days.
- Tracked in the backtest leaderboard, the weekly paper-trading logs, and its
  own site section. Weekly styles only.

**Now: news from Canadian press releases (option 3)**
- Read once per weekday from the news sitemaps of Newswire.ca and
  GlobeNewswire (allowed by their robots.txt, ~9 requests, 3 s apart).
- No history before collection started.

**Two HN timings run side by side** so we can choose by evidence:
- `hn`: news up to Friday's close, picks right after Friday's close (the
  original; keeps running unchanged).
- `hn_sun`: headlines from Friday 4 pm to Sunday noon count for Friday's row
  (`news.trading_date(..., sunday=True)`, the same rule in backtest and live),
  and it picks in the Sunday 6:40 pm (Toronto, winter) run, with slack if
  GitHub delays a run. If that run slips past Monday's 9:30 open it skips the
  week; nothing is logged late.
Each has its own no-news twin and appears on the site. Decide which to keep
after a few months of both live and in the backtest.

**Next, in order**
1. Check the first GitHub run: did Newswire.ca and GlobeNewswire accept
   GitHub's servers? If a site refuses, research why before changing anything.
   No retries.
2. Spot-check matches again after a few weeks of live GDELT days
   (`python -m stocktracker news --no-collect`).
3. Done from Cursor's review (`CODE_REVIEW.md`, PR #1): F1-F3 (live picks),
   F4 (news status is saved even if a run fails part-way), F5 (the no-news
   twin trains on exactly the rows HN trains on), F6 (a company counts only
   when the headline is about it: broker notes like "BMO Capital cuts price
   target on X", analyst actions, and funds reported as holding shares no
   longer count; TSX-tagged press releases use their tags only). The
   remaining items in that file are low priority.
   **Adding a company name is not possible without re-downloading the
   history** (stored rows only exist for names we searched for). Removing or
   tightening names is fine: `gdelt.refit_stored()` re-filters stored rows.
   Plain "CGI" is kept (it was already in); plain "Brookfield" is not added
   (it would also match every Brookfield fund) and "TFI" was removed (Tollywood).
4. After 4 weeks of collected releases: first HN vs no-news comparison.
5. After a few months: judge whether news helps. Until then any difference is
   likely luck.

**History from GDELT raw daily files (option 2)**
- The search API is not used. It limits requests per internet address and
  refused GitHub's shared runners on the first request.
- 15-minute GKG 2.1 files do carry a page title (since Sept 2019, in the
  Extras field) but one file is ~6 MB and a day is ~0.5 GB, so 2018–2026 is
  over a terabyte. Not usable here or on Actions.
- Daily GKG 1.0 files (`data.gdeltproject.org/gkg/YYYYMMDD.gkg.csv.zip`) are
  ~3–32 MB each. No page title: the headline is the words in the URL. A
  company counts only when its name is in that headline. GDELT's organization
  list only decides which lines are worth reading. A short alias followed by
  "capital" (BMO Capital, RBC Capital) is the broker, not the subject.
  The file has a date and no time, so each row is stamped 23:59 UTC (after
  the Toronto close).
- `python -m stocktracker gdelt-history` stops if a download is refused
  (403/429). Matched rows go to `news/YYYY-MM.csv.gz` with source `gdelt`.
  The weekday workflow runs it with `--max-days 5` so live collection stays
  on the same daily files as this history (one published file, not the
  search API). Press-release sitemaps still run alongside it.
- `reports/gdelt_state.json` records which days are done so a stopped run
  can continue. HN treats that span as covered (after the usual 4 weeks).
  Days with no file are unknown, not zero headlines, and so is any later
  session whose 20-day window includes one of those days.
- Done for 2018-09-01 through 2026-12-10: 3,003 days, 165,436 headlines
  kept after headline matching. 20 days have no file on GDELT, including
  2025-06-14 through 2025-07-01. The ticker is GIB-A.TO (CGI Inc / CGI),
  not CGI.TO. Slugs are often a real headline and sometimes just a roundup title.

## ECHO experiment: does peer information, or a better target, help?

Written 2026-12-11, BEFORE any result was looked at. The rules below are the
test. Changing them after seeing numbers is not allowed; a new idea gets a new
section and a new set of rules.

Origin: a proposal (ECHO, "Equity Correlation & Hierarchical Opportunity
Network") reviewed by two AIs and trimmed by us. The full graph neural network
and mixture of experts are shelved: 47 stocks and about 2,000 trading days
(about 260 weekly test dates after the first 500 training days) is far too little to train them, and the
stock-days are not independent (energy stocks move together).

Two questions, from two blind spots in the current models:
1. Our models predict yes/no ("will this trade beat its 0.10% cost?") and rank
   by that probability. That throws away how BIG the win or loss is.
2. Our features compare a stock with the whole market, never with its own
   industry peers (other banks, other gold miners).

The five models (same settings, same walk-forward, same embargo):

| Model | Predicts | Features |
|---|---|---|
| `gbm` (control, already live) | yes/no, will it beat cost | the existing 23 |
| `gbm_r` | the trade's return | the existing 23 |
| `gbm_rank` | the trade return's rank among that day's stocks (0 to 1) | the existing 23 |
| `gbm_r_peer` | the trade's return | 23 + 9 peer features |
| `gbm_rank_peer` | the rank | 23 + 9 peer features |

All five are the same gradient-boosted trees with the same regularisation.
`gbm_r` clips the training returns at their 1st and 99th percentiles so a few
extreme days don't dominate. Learning-to-rank (LambdaMART) is NOT included: with
equal weights the order inside the top 5 is irrelevant, so the right score is
the average return of the five picks. It joins only if rank regression helps.

Peers: static, hand-labelled groups in `config/sectors.csv` (11 groups). Peer
features use only data up to that day's close:
`peer_ret_1d`, `peer_ret_lag1`, `peer_ret_lag2_3`, `peer_ret_lag4_5` (peers'
daily return today, 1 day ago, 2-3 days ago, 4-5 days ago; the model learns
which delays matter), `peer_ret_5d`, `peer_gap_1d` and `peer_gap_5d` (the
stock's return minus its peers', the part of the move not yet "caught up"),
`peer_agree` (share of peers up today) and `peer_vol_surprise` (peers' volume
vs normal).

Two separate tracks, because "pick better" and "trade smarter" are different:
- **Selection track (the main test).** Every model picks exactly 5 stocks every
  week, equally weighted (20% each), never skips. Isolates stock selection.
- **Trading track (secondary).** Models may skip a week when nothing clears a
  bar set in advance (`gbm`: probability at least 0.5; return models: predicted
  return above the 0.10% cost). Each position is capped at 20%, unused money
  stays in cash. Rank models have no natural bar, so they sit this track out.
  The existing backtest (a short list means bigger positions) stays as is for
  the main leaderboard.

Primary test: **weekly-swing** (Friday signal, buy Monday open, sell the next
Friday close), selection track, development period only.
- Primary metric: mean weekly net portfolio return (after the 0.10% cost).
- Secondary: Sharpe ratio, maximum drawdown, turnover (share of the five picks
  replaced each week), cumulative return.
- Exploratory only (no pass/fail): the daily and weekly-1day styles.

Four comparisons, decided in advance:
1. `gbm_r` vs `gbm`: does predicting size help?
2. `gbm_rank` vs `gbm`: does predicting rank help?
3. `gbm_r_peer` vs `gbm_r`: do peers help the return model?
4. `gbm_rank_peer` vs `gbm_rank`: do peers help the rank model?

Statistics: the weekly return difference between the two models in each
comparison, with a paired moving-block bootstrap (blocks of 4 weeks, 5,000
resamples). Four comparisons means a stricter interval: Bonferroni, so a 98.75%
interval instead of 95%.

A comparison PASSES only if the whole interval is above 0 AND the average
difference is positive in both halves of the test period. WORSE if the whole
interval is below 0. Anything else is "can't tell", which is a perfectly
acceptable and likely outcome: with about 260 weeks, differences smaller than
roughly 0.1% a week (about 5% a year) are probably undetectable.

Rules of the road:
- The locked holdout (from 2025-12-01) stays untouched. `final-test` still runs once.
- The five models are research only: no live paper trading and no site
  leaderboard rows until one passes.
- No new variants get added to this experiment after results are seen
  (every extra variant raises the chance one looks good by luck).

Postponed, in this order, only if a comparison passes: macro features (oil,
gold, copper, USD/CAD, VIX), dynamic peers from rolling correlations
(static against dynamic as a head-to-head), news propagation to peers,
per-stock response curves, graph networks.

Run: `python -m stocktracker echo` (writes `reports/echo_experiment.json`; the
Friday workflow run does it after the leaderboard).

Notes added after the first results (the rules above are unchanged):

- 2026-12-12, reproducibility. Five runs of identical code gave different
  numbers (gbm_r total +322% to +464%, gbm +174% to +224%). So far the cause is
  the price data: Yahoo's adjusted prices differ slightly between downloads
  (dates, row counts and volumes identical; adjusted closes differ for 47 of 48
  tickers at six decimals), and the gbm family reacts strongly to tiny input
  changes. Verdicts: no PASS in any run; "can't tell" on all four comparisons in
  four runs, and "peers help the return model" came out WORSE in one run. The
  runs share the same history, so they are not five independent tests; the
  bootstrap interval stays the measure of uncertainty. Run-to-run noise (about
  70 points of total return) is as large as most gaps between the models.
  Fix pending Leon's decision (freeze the research prices; average over seeds).
- 2026-12-12, display. At Leon's request the five models are drawn on the
  backtest chart and listed in a separate, labelled ECHO block of the backtest
  table, for comparison only. They are not leaderboard contenders and still do
  not paper-trade.

## Rest of the tracker

- Weekly paper picks start after each Friday close. Watch the first few.
- Kronos forecast backfill finishes on its own over the coming runs.
- Fix the 10 unresolved "?" tickers in `config/market_call_picks.csv`.
- Optional: phone-friendly cards instead of the wide tables on the site.
- Final locked holdout test (`final-test`): only after several weeks of paper
  trading, and only once.
