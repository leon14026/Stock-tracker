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
3. Before HN starts using news (4 weeks in), from Cursor's review
   (`CODE_REVIEW.md` on branch `cursor/code-review-recommendations-95d0`):
   - F6: tighten company matching (short names like RBC/BMO can match
     underwriter mentions; add plain "CGI" and "Brookfield").
   - F5: train the no-news twin on the same rows HN trains on.
   - F4: keep the news status readable if a run is cut short.
   (F1-F3, live picks for Kronos/Chronos/HN, are fixed.)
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

## Rest of the tracker

- Weekly paper picks start after each Friday close. Watch the first few.
- Kronos forecast backfill finishes on its own over the coming runs.
- Fix the 10 unresolved "?" tickers in `config/market_call_picks.csv`.
- Optional: phone-friendly cards instead of the wide tables on the site.
- Final locked holdout test (`final-test`): only after several weeks of paper
  trading, and only once.
