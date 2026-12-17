# Code review recommendations

Review of `main` at `c0a2d65` (11 Dec 2026). Findings first, then what to change. No patches in this branch — recommendations only.

The live paper log is **not** currently testing Kronos or Chronos. That is the highest-priority fix: the README treats those live trades as the honest test of the pretrained models.

---

## High

### F1. Make forecast lookups work after `xs(date)`

`paper.new_signals` and `cmd_watchlist` pass a frame whose index is **tickers only**. `CachedForecast.predict_proba` reindexes `reports/forecasts/<model>.csv.gz`, which is a `(Date, ticker)` MultiIndex. Every score becomes `NaN`, then `fillna(0.0)`, then nothing clears `min_prob`.

**Evidence (2026-12-10):** Kronos cache has 47 rows, `p1` max 0.9999 (20 would clear 0.5). `paper/daily.csv` has gbm / rf / logreg / rules only.

**Do this**

- In `CachedForecast.predict_proba` / `covered`, align on ticker for the signal date (e.g. `cache.xs(date, level="Date").reindex(tickers)` when `X` has no `Date` level; keep MultiIndex alignment for walk-forward).
- Do **not** treat a missing cache row as probability 0 if that date was never forecast; sit out or skip the model so “no forecast” is not the same as “strong down”.

**Test:** `paper.new_signals` (or a small helper) with a `(Date, ticker)` cache and a ticker-only `today` frame must write Kronos/Chronos rows. `walk_forward` must still match the cache.

### F2. Same alignment for HN news features

`NewsModel._join` and `covered` reindex a `(Date, ticker)` table the same way. Until `MIN_ROWS`, HN falls back to logreg. Once news is used, paper/watchlist will ignore headlines.

**Do this:** share one “join extras onto `X`” helper with F1 (Date+ticker vs ticker-only). Cover both in the paper-run test.

### F3. Allow a day to gain missing models

`new_signals` skips the whole style if **any** row exists for `signal_date`. After F1 is fixed, 2026-12-10 still will not grow Kronos/Chronos rows. Same trap if `forecast` times out before `paper-run`, or when a new model is added.

**Do this**

- Skip only `(signal_date, model)` pairs that already exist; append the rest while `can_still_enter` is true.
- After the next-open cutoff, do not rewrite probs (that would peek at the entry).
- Optionally: one-off backfill of 2026-12-10 Kronos/Chronos picks from the cache **only if** those trades have not yet entered; otherwise leave the historical log honest.

**Test:** first run logs gbm only; second run the same day adds kronos without duplicating gbm.

---

## Medium

### F4. Migrate news state; save it even when a source fails

`load_state()` requires a `days` key. Committed `reports/news_state.json` is still the GDELT schema (`GDELT returned HTTP 429`). Load returns “never run”, so the site HN section hides the real status. `collect()` only writes state after every source finishes; a 5-minute workflow kill leaves the stale file.

**Do this**

- If `days` is missing, treat the file as empty **or** map old fields into `status` so the site does not say “never run”.
- `save_state` after each source (or in `finally`) so a timeout still records “newswire hung / not retried”.
- Confirm the next weekday Actions run actually stores `news/*.csv.gz` and a `days`-based state file.

**Test:** `load_state()` on the current GDELT JSON must not report `never run`.

### F5. Train the no-news twin on the same rows as HN

HN fits only on days with complete news (once ≥1000 covered rows). The twin is walk-forward logreg on **full** history, then sliced to HN dates at score time. Same days, not the same train set.

**Do this:** fit the twin on `NewsModel.covered` rows without news columns. Keep scoring on those dates. The site copy (“same days”) should mention “same training rows” once that is true.

**Test:** planted-pattern test (or a unit test on `fit`) asserts the twin’s training mask equals HN’s coverage mask.

### F6. Tighten company matching

Aliases `RBC` and `BMO` fire on underwriter boilerplate (“RBC Capital Markets acts as lead…”, “The company and BMO announce a bought deal”), which inflates `hn_count` / `hn_sent` for the banks. Bare `CGI` and `Brookfield` miss real headlines.

**Do this**

- Prefer Newswire `stock_tickers` when present; use names as fallback.
- Drop ultra-short aliases (`BMO`, `RBC`) or require them as the subject (start of title / before “announces”).
- Add missing names that appear in GlobeNewswire slugs (`CGI`, `Brookfield`).
- Spot-check stored releases against `config/hn_names.csv` after the first successful collect (already on `PLAN.md`).

**Test:** banker-mention titles must not match RY/BMO; `CGI wins contract` / `Brookfield announces` should match once names are added.

---

## Low

- Pin `RandomForestClassifier(n_jobs=1)` (or a small number) in GitHub Actions so the runner is not oversubscribed.
- Stop forward-filling coverage-model equity onto days they did not trade; leave gaps (`spanGaps: false` is already set on the site).
- Holiday weeks: if the last bar is not Friday, treat it as the week’s signal (or document that `--force-weekly` must be used).
- Skip HN `walk_forward` for `hold_days` that no weekly style uses, to save Friday CI time.
- Parse sitemaps with a size/depth cap if you want to harden against hostile XML.

`can_still_enter` with tz-aware `now` is OK on pandas 2.1 (`tz_localize(None)` keeps Toronto wall time). Still worth a test with `America/Toronto` so that does not regress.

---

## Missing tests (priority)

| Gap | Catches |
|---|---|
| `paper.new_signals` + `(Date, ticker)` forecast cache | F1 |
| Second paper-run the same day for a new model | F3 |
| `load_state()` on committed GDELT JSON | F4 |
| `match()` on RBC/BMO underwriter lines | F6 |
| Twin logreg fit only on `covered` rows | F5 |

---

## Leave as-is

- Price-feature leak tests, walk-forward, embargo, locked holdout.
- News timing (after 16:00 Toronto → next session; GlobeNewswire 23:59).
- Polite sitemap clients (robots.txt, User-Agent, 3s delay, stop on 403/429/HTML).
- Workflow not running on fork PRs; site JSON escaped for `</script>`.
- HN omitted from `leaderboard.json` until four weeks of news exist — that skip is correct.

---

## Suggested order of work

1. F1 + paper/watchlist test (unblocks the pretrained live test).
2. F3 so the next Actions run can add Kronos/Chronos without waiting for a new calendar day — and so 2026-12-10 can be filled only if still pre-entry.
3. F2 in the same join helper.
4. F4 so the next news collect is visible on the site even if a wire refuses.
5. F6 before HN `use_news` flips on (otherwise bank features are noisy).
6. F5 before treating HN vs twin as a real result (PLAN.md already waits months).
