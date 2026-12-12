# Does machine learning add value beyond short-term reversal on the TSX?

[Download the HTML working paper](working-paper.html) · [Original experiment plan](../../PLAN.md) · [Frozen study snapshot](https://github.com/leon14026/Stock-tracker/tree/98b835312ea1e875c12e3a945b007446f05d4317)

Open the HTML file in a browser after downloading it from GitHub. The paper contains its own figures and data. It runs offline with JavaScript enabled. The references link to external sources.

## What the evidence supports

The December 2026 development study compares three targets for gradient boosting and two additions of peer information. In 259 weekly decisions, the return model beat the classifier by an estimated **0.2058 percentage points per week**. The adjusted 98.75% interval ran from −0.2168 to +0.6039. All four planned intervals include zero. The study has not established a winner.

The strongest engineering finding is the difference between reproducibility and robustness. With identical inputs and seeds, the three tested baselines reproduced their picks. Changing only the seed moved the baseline boosted classifier’s cumulative return by up to 99.5 percentage points. The four ECHO regressors still need their own sensitivity tests.

The historical curves compound weekly portfolios despite 45 overlapping pairs. They do not establish what a single funded account could earn. The final holdout remains closed.

## Exploratory follow-up

A diagnostic on rounded development curves motivates the next question. It was chosen after seeing results. It is outside the four original tests.

| Series | Approximate cumulative return |
| --- | ---: |
| ECHO return regression, selection track | +201.67% |
| One-day reversal rule, leaderboard track | +196.25% |
| ECHO percentile regression, selection track | +188.34% |
| Continuous XIU buy-and-hold, matched endpoints | +103.15% |

To reproduce the approximation, use the frozen snapshot above. Match the 259 weekly-swing signal dates in the ECHO and leaderboard reports. Divide each rounded wealth observation by its predecessor, starting with wealth 1. On the XIU trading calendar, enter one session after the signal and exit at the fifth session’s close. Starting with the first signal, skip a new basket if its entry is on or before the previous accepted exit. Compound the retained factors and assume zero cash interest. For XIU, divide the adjusted close on 28 November 2025 by the adjusted open on 14 December 2020 and subtract one. This differs from the leaderboard’s signal-close benchmark.

ECHO-R beat reversal in 110 of 219 retained periods. Its arithmetic mean advantage was about 2.65 basis points per retained period. The two tracks use different eligibility rules and the reconstruction cannot verify individual fills. Even a small difference in implementation costs could matter. Validate this observation from trades before drawing an inference.

## Implementation brief for the next two pull requests

These are proposed follow-up decisions. Preserve the original reports, holdout lock and paper-trading defaults. Use a fresh branch from main for each change. Do not overwrite the previous protocol or select settings using final-test data.

### 1. Replay one funded account

- Build a separate development replay from timestamped predictions and frozen adjusted bars. Keep the original weekly signal calendar. Enter at the next open, exit at the fifth session close and skip signals while the prior basket is still open at the proposed entry. Record rejected signals and reasons. Never fund a morning entry with that evening’s sale.
- Compare GBM, ECHO-R, ECHO-Rank and reversal with the same point-in-time eligible names, deterministic ticker tie breaks and five equal slots. Reversal buys the lowest prior one-session returns. Remove score gates for all four in this selection comparison. Keep unfilled slots in cash. Use only information known at decision time. Log unavailable fills instead of silently reranking on future data.
- Start each account at the same capital. Charge 10 basis points round trip once per filled position and show 20 and 30 basis point stress cases. Track daily marked equity, exposure, idle cash, turnover, skipped weeks and net returns. Align passive XIU from the first entry open through the last exit close. Report its cost convention explicitly. Keep an equal-weight eligible-universe trading control on the same dates.
- Add offline tests for holiday overlap, same-day open versus close, missing bars, delayed exits, transaction costs, benchmark endpoints and training-label embargoes. Reconcile the ledger with equity. Assert nonnegative cash and no leverage. Explain discrepancies from the 219-period approximation rather than forcing agreement.
- Save a versioned ledger, daily curves and a run manifest with input hashes, code revision, dependency versions and seeds. Report total return, calendar CAGR, daily drawdown and risk-adjusted results over the full elapsed period, including cash days. Do not annualize 219 irregular trades as 52 trades per year.

### 2. Test incremental value and stability

- Before generating new results, commit the follow-up protocol. Suggested primary comparison is ECHO-R versus reversal on paired calendar-week net returns, including cash weeks. Compare with holding XIU separately as the economic hurdle. Keep ECHO-Rank secondary. Declare the inference method, costs and decision thresholds up front. Treat this development analysis as exploratory.
- Use the same planned seed list for every stochastic model. As a starting proposal, reuse seeds 0–4 from the sensitivity report. Average stock forecasts before selection for one prespecified ensemble. Publish the single-seed dispersion too. Repeat the existing price perturbations for ECHO and measure weekly Jaccard similarity.
- Report pick overlap, sector exposure and returns on discordant picks. Run a paired feature ablation excluding the one-day return and its cross-sectional rank. Record remaining proxies. A change in performance alone cannot identify a causal mechanism.
- Estimate uncertainty on aligned weekly differences with a paired block bootstrap. Keep weeks together across models, document block length and test sensitivity. Report subperiods, worst drawdowns and the influence of unusually profitable weeks. Document survivorship bias and reconcile the adjusted-price seam before any future holdout decision.

## Two separate decisions

**Research contribution.** Publish the comparison and failure modes even if reversal wins. A null result with an auditable data trail is a valid outcome. Archive the original, reconstructed and trade-level results separately.

**Portfolio candidate.** Advance a candidate only to prospective shadow trading if its improvement over reversal and matched XIU survives realistic costs, stability checks and a risk limit set before evaluation. If evidence remains inconclusive, retain the simple baselines and make no promotion. Record time-stamped picks before entry. A live-capital decision is outside this study.
