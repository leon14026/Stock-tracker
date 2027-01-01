# Plan

What's done, what's next, and what's waiting on something. Steps are tied to
conditions, not dates.

## MVP backend (frozen for v1.0)

The funded-account work is on `main`. Merged with merge commits on 14 December
2026:

- PR #5 funded replay, `294393a`
- PR #6 ECHO comparison, `2e56a2b`
- PR #8 robustness, `24c5b61`
- PR #9 ECHO Consensus v1, `613afcf`
- PR #10 recommendation engine, `3bfc61e`

The backend scope stops here. No further historical fits, no weight search,
and no holdout evaluation. `final-test` has not been run. The locked holdout
still starts on 2025-12-01. Nothing is promoted, and nothing here places a
real-money order. The historical leaderboard and the paper logs were not
replaced by the funded-account results.

What remains for the product is the website (Phase 4). The first slice is the
ECHO overview: identity, navigation, the waiting dashboard, and the live
recommendation files. The other product pages and the research redesign follow
after that direction is reviewed. The first experimental card can be written after the 18 December 2026
TSX close, and only if that session's prices are in the live cache. Until
then `recommendations/status.json` says waiting and
`recommendations/recommendation_history.json` is empty. Synthetic examples
stay in `recommendations/examples/`. Fitted models are cached under
`recommendations/cache/`, which is gitignored; the weekday job stores that
cache by the freeze manifest and commits the portfolio files. The job runs at
22:30 UTC (17:30 Toronto in December), after the 16:00 close and after the
13:00 close on 24 December.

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

## Research data integrity (2026-12-12): coverage, freeze, audit, reproducibility

Why: results moved between identical runs, and the cause turned out to be two
separate problems in the data. Both are checked before any new model is added.
No new models, and no rule changes in the ECHO experiment, until all of this is done.

**Finding 1, truncated history (fixed by PR #3).** The Market Call step downloaded
2 years of prices into the same files as the 8-year research history. 11 of the
47 stocks (BN, ENB, SU, PPL, AEM, WPM, FNV, CP, TFII, CSU, EMA) had only about a
year of rows before the holdout (243 instead of 1749) in every backtest, ECHO run
and live training set until now. (BAM.TO, 752 rows, is a genuine December 2022
listing.) Market Call now writes to `data/market_call/`. Every earlier
leaderboard and ECHO number came from that truncated history, so they will be
recomputed on the corrected, frozen data with the same rules.

**What the first corrected run showed (live prices, before the freeze).** Coverage
passed: 47 stocks plus XIU, 2009 market days from 2018-12-11, no holes, every
stock 1749 rows before the holdout (BAM.TO 752). The audit found no wrong-day
labels in about 81,000 per holding period, no embargo violations in any of the 20
folds (the embargo is exactly tight: the latest training trade exits on the
first test day), and no labelled trade exiting in the holdout; without the
embargo 3,728 five-day training rows would have leaked. It also found that 45 of
258 weekly-swing signal pairs (17.4%) overlap by one or two days: any week with
a market holiday stretches the 5-trading-day hold into the next Monday, when the
next batch is bought. The backtest and the paper log both do this. It is
recorded, not fixed here; fixing it would change every weekly-swing label.
The Market Call and research downloads of the same stock agreed to within 4e-7
(relative), which is the size of Yahoo's drift between downloads.

**The freeze (2026-12-12, checksum 2532a416b9f6).** 48 files, 7.4 MB, last date
2025-11-28, verified after the round trip through git. The leaderboard, ECHO and
audit were rebuilt on it. Same code, prices differing from the previous run's
download by about 1e-7: weekly-swing gbm moved from +168.8% to +226.1%, rf from
+191.8% to +171.0%, logreg from +160.8% to +161.2%; every price-only rule and
the cached pretrained forecasts did not move. That is the sensitivity the
experiments below put a size on.

**Where the frozen files are (2026-12-26).** They were in this public repo until
now. Yahoo doesn't allow passing its data on, so they moved to a private repo that
the daily job reads. The manifest and its checksums stay here and did not change,
so every result still points at the same prices. Setup: README, "The frozen prices".

**Finding 2, price drift (handled by the freeze).** Yahoo re-computes adjusted
prices on every download and the last digits change. Frozen prices stop that for
research. Live paper trading keeps using fresh prices.

Steps, in order (each stops the next one if it fails):

1. **Coverage** (`python -m stocktracker coverage`, every run, both caches,
   thresholds in `config/coverage.json`, report in `reports/coverage.json`).
   Hard failures: empty file, duplicate or unordered dates, empty or
   non-positive prices, a start later than expected (truncated; real new
   listings are listed in the config), more than 1% of market days missing or
   more than 3 in a row (against the XIU trading calendar), a one-day move over
   60% (unadjusted split), a last row older than 6 days. Failures skip
   leaderboard, ECHO and the experiments; paper trading carries on.
2. **Freeze** (`python -m stocktracker freeze`, by hand since 2026-12-26). Writes
   `research/prices/<T>.csv` cut before 2025-12-01 (the holdout is not in the
   files) and `research/MANIFEST.json` with a SHA-256 checksum per file, row
   counts, first and last dates, the universe checksum and one checksum for the
   set. Every research command (compare, echo, audit, repro) verifies all of it
   before reading and stops on any difference. It refuses to run if coverage
   fails or a manifest already exists; re-freezing means deleting the manifest in
   a visible commit.
3. **Audit** (`python -m stocktracker audit`, reports/audit.json), on the
   frozen prices and the exact folds `model.walk_forward` uses:
   - label timing: each stock's own entry and exit dates against the trading
     calendar (a missing row moves a trade by a day);
   - embargo: for every fold, the latest actual exit date among training rows
     must be on or before the first test day's close (zero violations), plus
     how many rows would leak with no embargo;
   - no labelled trade exits inside the holdout; test blocks do not overlap;
   - overlapping weekly positions: consecutive weekly signals where the older
     trade is still open at the newer one's entry (counted, not fixed: the
     backtest's accounting is unchanged, because changing it would change every
     headline number; whether to change it is Leon's decision);
   - live paper logs against git history: each pick committed after the signal
     day's close and before the entry open; entry and exit dates match the
     calendar; no stock held twice at once by one model.
4. **Reproducibility experiments** (`config/requests.json`: repro = "requested";
   settings in `config/repro.json`). Existing models only (gbm, rf, logreg),
   weekly-swing, frozen prices, holdout untouched. Everything is compared with
   one reference run (same data, seed 0):
   - identical: same data and seed, run again (2 runs per model);
   - seeds 1 to 4 (gbm and rf; logreg has no seed);
   - noise: every day's prices times (1 + e*z), e = 1e-8, 1e-6, 1e-4, 2 replicates;
   - step: at 4 random dates per stock all earlier prices times (1 + e*z), e = 1e-6
     and 1e-4, 2 replicates (what a dividend re-adjustment does).
   Measured per run: total return (as backtested, and with positions capped at
   1/5 of the money), average net return per trade, number of trades, AUC, and
   against the reference the largest probability difference, the Spearman rank
   correlation of the scores, and the mean and minimum over weeks of the overlap
   of the five picks (Jaccard: shared stocks divided by all stocks picked).
   Rules, fixed now:
   - The only pass/fail is determinism: "same data, same seed" counts as
     deterministic if the largest probability difference is at most 1e-9 and the
     picks are identical every week. (The tolerance is not zero because rf is
     known to differ by about 3e-16 between identical runs: its trees are added
     up by threads in varying order.)
   - Everything else is reported as a spread, not judged. The noise floor of a
     model is the largest move in its weekly-swing total from the reference
     under any one source. Later comparisons (the ECHO verdicts) are read
     against it: a gap smaller than the noise floor of the models involved is
     "within noise" whatever the interval says.
   - A run that runs out of time is saved as incomplete and said so.

**Reproducibility results (2026-12-12, frozen prices 2532a416b9f6, 1620 s, complete).**
Weekly-swing totals over 259 weeks; buy-all is +137.7%.

- Determinism passed for all three: identical data and seed gave identical
  scores (gbm and logreg exactly; rf within 4e-16, the picks identical).
  So the code is not the source of the run-to-run differences.
- Seeds alone (same data): gbm +126.6% to +226.1% across seeds 0 to 4 (mean
  +175.1%; the reference seed 0 is the highest), rf +139.5% to +171.0% (mean
  +148.0%). Weekly pick overlap with the reference fell to 45% (gbm) and 62% (rf)
  in the worst run.
- Tiny price changes: noise of one part in 100 million (1e-8, below Yahoo's real
  drift of about 3e-7 measured between the two caches) moved gbm by up to 22
  points, rf 15, logreg 9. At 1e-6: gbm 89, rf 39, logreg 15. Re-adjustment-style
  steps at 1e-4: gbm 45, rf 10, logreg 5. Positions capped at 1/5 behave the same
  way, so the equal-weight-among-passers rule is not the cause.
- Across the reference and all non-identical variants (15 runs; logreg 11, it has no seeds): gbm total mean +189% (sd 37), rf +162%
  (sd 20), logreg +171% (sd 13); average net per trade gbm 0.436% (sd 0.052), rf
  0.397% (sd 0.030), logreg 0.415% (sd 0.018) against buy-all 0.348%. Four of the
  gbm variants and one of the rf variants fall below buy-all.
- Noise floor (largest move in total return from the reference): gbm 99 points,
  rf 39, logreg 37. Gaps between these models, and between any of them and
  buy-all, in a single run are inside it. This measures implementation noise
  (seeds, rounding), not market luck, so it does not by itself say whether an
  edge over buy-all exists; it says a single run cannot show one.
- Not measured: the ECHO models (gbm_r, gbm_rank and the peer versions) were
  outside the pre-registered list. Their gaps to gbm on the frozen prices are
  +0.21, +0.17, -0.23 and -0.08 %/week, all "can't tell". The gbm per-trade
  spread above (0.14 points between its lowest and highest variant) is the same
  size as these gaps, so under the noise-floor rule they are within noise.

Open decisions for Leon (nothing changed yet): average each model over several
seeds before comparing; measure the ECHO models' noise the same way; change how
a holiday week's overlap is handled (the 45 overlapping weekly-swing pairs hold
the same stock in both legs in 37 (gbm), 41 (rf) and 42 (logreg) of them).

**Re-running ECHO and the leaderboard.** The first run after the freeze rebuilds
both on the frozen prices. Rules, models, thresholds and the 98.75% intervals
are unchanged; the numbers will differ because 11 stocks now have their full
history.

**The locked holdout stays locked.** Frozen files stop at 2025-11-28. `final-test`
is not run. Before it ever is, one design question has to be settled: adjusted
prices are rescaled whenever a later dividend is paid, so frozen pre-holdout
prices and holdout prices downloaded later sit on slightly different bases at the
seam (returns across that one day would be off by about a dividend yield).

## Funded replay (separate from the saved leaderboard)

The leaderboard and the ECHO report still compound every weekly signal as its
own pile of money, including the weeks whose baskets overlap. Those files stay
as the historical comparison. `stocktracker/replay.py` answers a different
question: one account, cash that cannot be spent twice, and XIU bought at the
first real entry open and sold at the last real exit close.

A signal is skipped when its entry is on or before the previous basket's
planned exit, because that day's close cannot pay for that morning's open.
Unfilled slots stay in cash. The locked holdout is refused. Nothing here
changes paper-trading defaults or runs `final-test`.

## Funded comparison: does ECHO beat reversal?

Decided before reading the new results. Development period only. The locked
holdout is not opened, and a result does not change paper trading.

- Same funded account for ECHO-R (`gbm_r`), ECHO-Rank (`gbm_rank`), the plain
  boosted classifier (`gbm`) and the reversal rule. No score gate. Five equal
  slots. Primary cost 10 basis points, with 20 and 30 as stress.
- Primary question: ECHO-R minus reversal on paired weekly funded returns,
  cash weeks included. One moving-block interval, blocks of 4 weeks, 95%,
  seed 0. Beating XIU over the same entry open and exit close is reported
  separately.
- GBM keeps seeds 0–4, because those fits were already saved or running.
  ECHO-R and ECHO-Rank use seed 0 only, plus one ablation each (the fit
  without `ret_1d` and `rank_ret_1d`). The extra seeds and the price nudges
  were dropped on 2026-12-13, before any ECHO score had been read, because
  each extra fit takes about two hours. Reversal has no seed.
- `promoted` stays false. Prospective paper trading is a later, separate decision.

## Robustness, after the funded comparison

A nomination for prospective shadow trading requires all of: the primary
interval above zero; a separate 95% moving-block interval above zero in each
chronological half; the same at block lengths 2, 4 and 8; the gap surviving
without its five best weeks; ECHO-R ahead of matched XIU and ahead of reversal
at 30 basis points; every evaluated ECHO-R seed ahead of reversal; the
ablation without the one-day return still ahead of reversal; no industry
group above half of the fills. The reduced grid has one ECHO-R seed, so seed
stability is not evaluated and the nomination is withheld. The primary
comparison is still reported. The frozen universe has no delisted names, and
that bias is stated on the recommendation. `promoted` stays false either way.
`final-test` is not run.

## ECHO Consensus v1 (experimental)

One configuration, chosen before it was measured. ECHO-R seed 0, ECHO-Rank
seed 0, and the reversal rule. Each score becomes a percentile rank among the
names all three scored that day. The three percentiles are averaged with equal
weight. The account buys the top five, breaking ties by ticker, with no score
gate, on the same funded rules and the same 10 / 20 / 30 basis-point costs.
No other weights are tried. It is not a promotion and it does not open the
holdout. The historical leaderboard is unchanged.

## Prospective recommendations (experimental)

`echo-consensus-v1` is the only live card. It is the same equal-weight rule as
the consensus account: ECHO-R seed 0, ECHO-Rank seed 0, reversal, percentile
ranks, top five, ticker tie-break, no score gate, five slots, one round trip.
The fit uses frozen development rows whose trades finish before 2025-12-01.
A later close is scored only after that session's TSX close (16:00 Toronto,
13:00 on 2026-12-24) on the last session of the week, and only when every
name has that session's bar. The first such close is 2026-12-18.
`status.json` carries readiness. `latest_recommendations.json` is only the
last real card, so a later waiting run does not replace it. Records are
append-only and must be written before the next open. Fills and marks are stored on the accounts and in `transactions.json`.
The primary XIU series is buy-and-hold from the first consensus fill, with one
round-trip cost, and it is marked through idle weeks. `XIU_matched` enters and
exits with each basket. A missed session is caught up in date order, open
before that session's close, so a later basket is not sized before the missed
sale is credited. A retry does not buy or sell twice. A name with no open
leaves that slot in cash. Synthetic cards
live in `recommendations/examples/` and are not part of the real history.
Nothing here is a promotion, and the historical leaderboard and paper logs stay put.

## ECHO Adaptive (experimental)

Written 2026-12-17, before any Adaptive result was looked at. The rules below
are the test. A number from the run does not change them. A different window,
a different weight, or a promotion is a new section, not an edit of this one.

Hypothesis: a model that forgets development sessions older than two years
fits the later years of the development tape better than the expanding-window
consensus, which keeps every mature session back to the start. This can also
fail. An unsuccessful result is still reported. Nothing here is promoted.

The only experimental variable is the training window. Everything else stays
on the consensus v1 rule:

- ECHO-R seed 0, ECHO-Rank seed 0, and reversal. No other seed.
- No peer features. The 23 price features and the existing tree settings stay.
- Equal-weight percentile ranks, top five, ticker tie-break, no score gate.
- One funded account, five slots, one round trip, skip an overlapping entry.
- Primary cost 10 basis points. 20 and 30 are stress reports, not a search.
- The existing embargo: the newest training trade exits on the first test day,
  and training stops strictly before that embargo date.
- Development rows only. The locked holdout from 2025-12-01 is not opened.
  `final-test` is not run. The leaderboard and the consensus v1 files are
  not rewritten.

Adaptive 2Y, the only variant in this run:

- Each fit uses 504 distinct labelled development sessions, not every session
  since the start.
- The fit is repeated every 63 labelled sessions.
- Reversal does not train, so its saved scores are reused on the same rows.
- The expanding comparison is refit on this same schedule. It is not the saved
  v1 score file. Those files stay untouched. Each block has the same start,
  the same end, the same embargo and the same latest training session.
  Adaptive uses the 504 sessions before that embargo. The expanding refit uses
  every eligible session before that same embargo. The scored rows match.
- A checkpoint is reused only when its block, embargo and training span match
  this plan. A mismatch is refit.

What is reported, for Adaptive, the aligned expanding refit, and reversal, on
that shared date set: total and annualized return, return by calendar year,
maximum drawdown, daily Sharpe, win rate of filled baskets, turnover, and
transaction cost paid. First-half and second-half compounded results.
Paired weekly differences with a moving-block bootstrap, blocks of 4 weeks,
5,000 resamples, 95%, seed 0. These intervals are not a pass/fail rule and
they are not Bonferroni-adjusted. Cumulative equity is saved beside the report.
Rolling 52-week compounded returns are summarised by their latest, worst and
best value. Weekly compounding has to match each account's ending equity
through 2025-11-28. `promoted` stays false.

XIU buy-and-hold is one round trip from the first fill to the last exit.
Matched XIU is a separate fully funded account: one slot, the whole account,
the same accepted entry and exit dates, the same cost, and cash between
baskets. It is not one name inside a five-slot book.

One more research comparison, fixed before it is measured. Exponential decay
uses the same blocks and the same expanding history as the aligned baseline.
Both learned components get sample weight `2 ** (-age / 252)`, where age is
the number of eligible sessions before the newest training session in that
fold. Every name on a session shares that weight. The half-life is 252
sessions. Reversal, seed 0, features, targets, rank aggregation, costs and
trading rules stay put. It is reported beside the others. It is not a
candidate and it does not choose a model.

The weekday job does not run this historical refit.

Prospective book, separate from the historical report:

`echo-adaptive-2y` is a second paper account. It has its own cache, its own
recommendation history, its own transactions and its own 100,000 CAD. It uses
the same weekly clock as consensus v1. It never writes a card for a close
that has not happened, and it never rewrites a card it has already stored.
The consensus files are a different directory. An Adaptive failure is not
allowed to fail the consensus step.

The prospective fit, until a later review says otherwise, is one frozen fit
on the latest 504 labelled development sessions. It does not roll forward.
That is deliberate. The live consensus policy is still "fit once on frozen
development rows." A rolling prospective fit would conflict with that policy,
so it is not wired in.

The gap is explicit. Those 504 sessions end before 2025-12-01. The locked
holdout, and every later session until a post-launch trade has finished and
its label is mature, are not in the fit. The first such label cannot exist
before the exit of a basket signalled on or after 2026-12-18. The frozen
sessions and any later accepted sessions are not one continuous window, and
the metadata must say so.

Proposed for review, not implemented: after launch, a session may join the
window only when its own exit close is in the live cache, its signal is on
or after 2026-12-18, and the date is outside the locked holdout. Every 63
such matured sessions, refit on the latest 504 sessions from the frozen tail
plus those new rows, still leaving the gap unfilled. A refit must not change
a recommendation already recorded. Until that proposal is accepted, the
shadow account keeps the single frozen fit.

Still not in this run: a 252-session window and a 756-session window. The
exponential weights above are the one extra comparison, with the half-life
fixed at 252 before the rerun. No rule in this file picks a winner or
replaces consensus v1.

### Result, corrected after the alignment

The first pass compared Adaptive with the saved v1 scores, whose refit dates
sit eight sessions away, and it funded matched XIU as one name in five slots.
Those expanding totals and the +7.4% matched-XIU figure are withdrawn. The
numbers below were measured after the shared schedule and the fully funded
XIU slot were in place. The rules were not changed to chase them.
`reports/replay/adaptive/comparison.json` is that rerun. 1,236 sessions,
57,603 rows, 259 weeks, 2020-12-18 through 2025-11-21. The week calendar
runs through 2025-11-28. Twenty folds. `promoted` is false. The holdout was
not opened. The saved v1 score files were not rewritten.

Adaptive returned +268.4% (30.2% annualized). The aligned expanding refit
returned +201.6% (25.1%). Reversal returned +194.5% (24.5%). The decay
comparison, half-life 252, returned +268.6% (30.3%). Maximum drawdown was
-25.0%, -27.1%, -19.6% and -19.2%. Daily Sharpe was 1.32, 1.12, 1.10 and
1.31. Filled-basket win rate was 57.3%, 54.6%, 54.1% and 58.3%. Turnover was
0.86, 0.84, 0.91 and 0.87. Costs charged were 45,740 CAD, 38,232 CAD,
36,127 CAD and 44,306 CAD. At 20 and 30 basis points Adaptive's total return
was +196.3% and +138.4%.

Adaptive's calendar years, then the aligned expanding refit: 2020 +1.9% and
+1.9% (the first fold is the same 504 sessions), 2021 +42.2% and +30.3%,
2022 +25.2% and +23.8%, 2023 +26.2% and +12.0%, 2024 +22.5% and +15.0%,
2025 +31.3% and +42.4%. Compounded halves: Adaptive +109.5% then +75.9%;
expanding +75.7% then +71.7%. Adaptive's lead is larger in the first half
than in the second.

Adaptive minus the aligned expanding refit averaged +0.073% a week. The 95%
moving-block interval, 4-week blocks, 5,000 resamples, seed 0, runs from
-0.108% to +0.257% and includes zero. The half means are +0.135% and +0.012%
a week. Against reversal the mean is +0.087% a week and that interval also
includes zero. Decay minus the same expanding refit averages +0.074% a week,
and its interval also includes zero. Decay is reported, not selected.

Buy-and-hold XIU returned +106.6%. Fully funded matched XIU, one slot on the
same entry and exit dates, returned +39.4%. Adaptive minus that book averages
+0.403% a week, and the interval runs from +0.167% to +0.664%. Weekly
compounding matches ending equity for every account, including matched XIU.
Adaptive's rolling 52-week results end at +22.0%, worst +3.5%, best +64.8%.

The rerun took 92 seconds. Adaptive's 40 checkpoints were reused. The
expanding refit and the decay fit were new. One frozen shadow fit remains
the only fit the weekday job runs.

The interval against the aligned expanding model still includes zero, so
this is not a promotion. The frozen universe has no delisted names. The
prospective account is the single frozen 2Y fit, not these rolling fits, and
it has not traded yet.

## Rest of the tracker

- Weekly paper picks start after each Friday close. Watch the first few.
- Kronos forecast backfill finishes on its own over the coming runs.
- Fix the 10 unresolved "?" tickers in `config/market_call_picks.csv`.
- Optional: phone-friendly cards instead of the wide tables on the site.
- Final locked holdout test (`final-test`): only after several weeks of paper
  trading, and only once.
