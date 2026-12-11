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

**Next, in order**
1. Check the first GitHub run: did Newswire.ca and GlobeNewswire accept
   GitHub's servers? If a site refuses, research why before changing anything.
   No retries.
2. Check that releases are matched to the right companies (spot-check
   `news/` against `config/hn_names.csv`; add missing names).
3. After 4 weeks of collected releases: first HN vs no-news comparison.
4. After a few months: judge whether news helps. Until then any difference is
   likely luck.

**Planned: history from GDELT raw data files (option 2)**
- Why: GDELT's search API limits requests per IP address and refused GitHub's
  shared servers immediately, so it can't be used from GitHub Actions.
- Raw files are plain downloads, not the search API. GKG 2.1 covers 2015
  onward and lists organizations mentioned.
- Research before building:
  - How big is each 15-minute file, and the total for the years we need?
  - Do the files carry headlines (page titles), or only links and tone?
  - Any download limits on data.gdeltproject.org?
  - Can it run within GitHub Actions time and disk limits, or does it need a
    one-off run elsewhere?
- If it works: backfill history, so HN can be tested on past years too.
  Keep the source consistent between history and live data.

## Rest of the tracker

- Weekly paper picks start after each Friday close. Watch the first few.
- Kronos forecast backfill finishes on its own over the coming runs.
- Fix the 10 unresolved "?" tickers in `config/market_call_picks.csv`.
- Optional: phone-friendly cards instead of the wide tables on the site.
- Final locked holdout test (`final-test`): only after several weeks of paper
  trading, and only once.
