# Learn the stock market by building this project

Read in order. Each lesson points to the code that uses the idea.

---

## 1. What a stock is

A **share** (stock) is a tiny piece of ownership in a company. If Royal Bank
of Canada is split into ~1.4 billion shares and you own one, you own a
1.4-billionth of RBC. Prices move because buyers and sellers keep changing
what they think that slice is worth.

**Where Canadian stocks trade**

- **TSX** (Toronto Stock Exchange): big, established companies. This project uses it.
- **TSX Venture (TSXV)**: small, early-stage companies. Riskier and thinly traded. Avoid for day trading.

**Tickers** are short codes. RBC is `RY`. On Yahoo Finance, TSX stocks get a
`.TO` suffix: `RY.TO`. Two share classes are written with a dash: `TECK-B.TO`.
See `config/universe.txt`.

**Hours**: the TSX trades 9:30 a.m. to 4:00 p.m. Eastern, Monday to Friday,
closed on Canadian market holidays.

## 2. Reading price data (OHLCV)

Each trading day for each stock gives five numbers: **Open, High, Low, Close,
Volume**. A **candlestick** chart draws these as a box (open to close) with
thin lines (high and low). Green = closed above open, red = closed below.

Code: `stocktracker/data.py`.

## 3. Investing vs trading vs day trading

| | Holds for | Goal |
|---|---|---|
| Investing | years | own good businesses, collect growth + dividends |
| Swing trading | days to weeks | catch medium price moves |
| **Day trading** | minutes to hours, never overnight | catch moves inside one day |

This project does the simplest day trade: **buy at the open, sell at the
close, same day.** No overnight risk (bad news while the market is shut).

## 4. How trades actually happen (and what they cost)

- **Bid** = highest price someone will pay right now. **Ask** = lowest price
  someone will sell at. The gap is the **spread**. Buy at the ask, sell at the
  bid, and you lose the spread instantly.
- **Market order**: "fill me now at whatever price." Fast, but you might pay more than you saw.
- **Limit order**: "only fill at $X or better." Controls price, might not fill.
- **Slippage**: the difference between the price you expected and the one you got.
- **Commission**: broker fee per trade (some Canadian brokers charge $0 on Canadian stocks; check yours).

The code charges every trade a **round-trip cost** (`--cost`, default 0.10%)
to cover spread + slippage + fees. That sounds tiny. It isn't: if your whole
account goes in and out of the market every day, you pay 0.10% about 250 times
a year, and costs alone shrink the account by roughly 22% a year
(0.999^250 ≈ 0.78). Trade once a week and it's 52 times: about 5% a year
(0.999^52 ≈ 0.95). Trading less often is the cheapest edge there is.

## 5. Why most day traders lose

Day trading is close to a **zero-sum game before costs**: your gain is
someone else's loss, and many of those "someones" are professional firms with
faster computers and better data. **After costs it's negative-sum** for the
average player. A model has to be better than most participants just to break
even.

That's why this project is built around **proving** an edge before using it,
not assuming one.

## 6. What the model looks at (features)

Code: `stocktracker/features.py`.

- **Momentum** (`ret_1d` ... `ret_20d`): has it been rising? Trends sometimes continue.
- **Mean reversion** (`oc_ret_1d`, `dist_sma20`): a stock that jumped too far, too fast sometimes snaps back.
- **Gap** (`gap_1d`): opened far above/below yesterday's close, often because of overnight news.
- **Volatility / ATR** (`vol_10d`, `atr_pct_14`): typical daily swing size. Day traders need movement; movement is also risk.
- **RSI** (`rsi_14`): 0-100 gauge of recent up vs down moves. >70 "overbought", <30 "oversold".
- **Volume spike** (`vol_ratio_20`): today's volume vs normal. Spikes mean something is happening.
- **Liquidity** (`dollar_vol_20`): dollars traded per day. Higher = tighter spreads.
- **Market context** (`mkt_ret_*`, `rel_ret_5d`): what the whole TSX (via the XIU ETF) is doing, and whether this stock is beating it.
- **Ranks** (`rank_*`): how a stock compares with the others on the same day.

## 7. How to tell if the model is any good

Code: `stocktracker/model.py`, `stocktracker/backtest.py`.

**Traps that make bad models look great**

1. **Look-ahead bias**: using information you wouldn't have had yet. The test `test_no_lookahead` guards against it.
2. **Overfitting**: memorizing noise. Market data is mostly noise, so the model is deliberately kept simple.
3. **Random train/test splits**: in time series, shuffle and the model "sees the future." We use **walk-forward**: train on the past, test on the next month, slide forward, repeat.
4. **Ignoring costs**: lots of strategies win before costs and lose after.

**Reading the backtest table**

- **AUC**: 0.5 = coin flip. Daily stock prediction above ~0.52, steadily, is already unusual.
- **win_rate**: share of trades that beat costs. Can be under 50% and still profitable if wins are bigger than losses.
- **avg_net_per_trade_%**: the money line. Must beat the buy-all baseline.
- **sharpe**: return per unit of bumpiness, yearly. Above 1 is good; above 2 in a backtest is suspicious.
- **max_drawdown_%**: worst peak-to-bottom fall. Could you stomach it with real money?

**Try the demo** (`python -m stocktracker demo`): on pure random data the
model loses like everyone else; on data with a planted pattern it finds it.
That's the whole game: is there a real pattern, and is it bigger than costs?

## 8. The weekly plan: trade once a week, max 5 stocks

Two ways to do it (`python -m stocktracker compare` tests both, plus daily):

| | weekly-1day | weekly-swing (default) |
|---|---|---|
| Buy | Monday open | Monday open |
| Sell | Monday close | Friday close |
| Overnight risk | none | 4 nights |
| Cost drag per year | ~5% | ~5% |
| Type | day trading | swing trading |

**Overnight risk**: holding through the night means news can move the price
before you can react, and the stock opens with a **gap**. Biggest cause:
**earnings reports** (companies post quarterly results, usually before the open
or after the close). A stock can jump or drop 5-10% overnight on earnings.
Check each pick's next earnings date before (paper) buying it.

**Why 5 stocks and not 1**: **diversification**. One bad stock (a surprise
earnings miss) hurts a 5-stock week far less than a 1-stock week. Equal money
in each.

**The catch: small samples.** 5 trades a week is ~250 trades a year, but
they're all decided on the same day, so they move together. Effectively you
get ~52 independent "bets" a year. A model can look great for months by luck
(the demo's pure-noise world sometimes shows this). You need **years** of
weekly results, backtest plus paper, before the numbers mean much.

**How to place the trades without watching the screen** (you're at work on
Monday): orders can be set the night before.
- Buy: a **market-on-open** order, or a **limit order** entered before 9:30, takes part in the opening auction.
- Sell: a **market-on-close** order, or a sell order placed Friday afternoon (a 5-minute break at work).
- Not every broker offers on-open/on-close orders for TSX stocks; check yours. Never use a plain market order on a thin stock.

## 9. Paper trading: the step people skip

A backtest is a story about the past. **Paper trading** tests the future.
The GitHub Action does it for you after every close: every model's picks for
every style go into `paper/<style>.csv` *before* the next open, and get scored
once the trade finishes. (Locally: `paper-run`, then `paper-report`.)

The daily style gives ~60 trades a month, so a month tells you something about
it. The weekly styles give ~20, so give them at least 6 months. If paper
results are clearly worse than the backtest, the backtest was lying.

## 10. Different ML ideas, and how to compare them fairly

Code: `stocktracker/models.py`, `stocktracker/evaluate.py`.

- **Logistic regression**: adds up the features with learned weights and squashes the total into a 0-1 probability. Can only learn straight-line relationships ("higher RSI = a bit less likely to rise").
- **Random forest**: hundreds of decision trees ("if RSI > 70 and volume spiked, then..."), each trained on a random slice of the data, then averaged. Catches if/then patterns; averaging tames noise.
- **Gradient boosting**: trees built one after another, each correcting the previous ones' mistakes. Usually the strongest on tables of numbers, and the easiest to overfit.
- **Rules (momentum, reversal, random)**: no learning. They're the bar. If an ML model can't beat a one-line rule or random picks, its "intelligence" is noise.

A fair comparison means the **same stocks, same days, same costs, same
walk-forward schedule** for everyone. That's what `compare` does.

**Overfitting, in one picture**: try enough models and settings on the same
history and one will look brilliant by luck. That's why the most recent
year (from 2025-12-01) is **locked**. Tune only on the older data with
`compare`; when you're done, run `final-test` once. The site's "Did the
backtest winners hold up?" table shows whether the backtest ranking survived.
In the fake-data demo, the backtest's #1 model fell to last place on the
holdout. That is overfitting, and it happens to professionals too.

## 11. Pretrained models, experts and AI funds

**Trained here vs pretrained elsewhere.** gbm, rf and logreg are recipes from
scikit-learn that *we* train on TSX data. Kronos and Chronos were trained by
other teams on huge public datasets; we download them and use them as-is
("zero-shot"). That's convenient, but there's a catch: their training data
may include the very years we backtest on, so they may have "seen the
answers". It's called **data contamination**. Their live paper trades are
the only clean test.

**Experts are a strategy too.** BNN's Market Call experts make 12-month
calls. Tracking every pick against XIU over the same days asks the same
question as everything else here: does picking beat holding the index?

**The graveyard.** Funds built to follow Jim Cramer, bet against him, or let
AI pick stocks have mostly closed. Survivorship bias works on strategies too:
you mostly hear about the ones still alive.

## 11b. Reading the news: Harbinger Northwire

**The question.** Does knowing the week's headlines help pick stocks, beyond
what prices already show? HN answers it the fair way: the same model,
trained the same way, with and without news, on the same days.

**From words to numbers.** A model can't read. So each headline gets a
score from our own word list: "surge", "beats", "upgrade" push it up;
"plunge", "misses", "lawsuit" push it down; "not" flips the next word. Per
company per week we keep: how many headlines (attention), the average score
(mood), how the mood changed vs the last month, and whether earnings came up.

**Why it might not work.** Professionals trade on news within seconds. By
Friday evening most of the week's news is already in the price, so what's
left is small. Research finds news mood has a weak, short-lived effect; the
best-known exception is that stocks tend to keep drifting after a surprise
earnings result. "News added nothing" is a perfectly good result.

**Timing is everything.** A headline seen after 4 pm counts for the next
day. Using even one headline from after the close would be peeking at the
future, and the backtest would look brilliant for no real reason.

**Where the news comes from.** For now: company press releases (earnings,
dividends, deals), read every weekday from the lists the newswires publish
for search engines. Only about 9 requests a day, honest name, and if a site
says no we leave it alone. These lists only reach back a day or two, so HN
builds its own history from the day it started; give it months.

**A lesson from trying.** The first plan used GDELT's news search, which
refused GitHub's servers immediately: it limits requests per internet
address, and GitHub's addresses are shared with thousands of other
projects. Retrying wouldn't fix that, and dodging the limit by hopping
addresses is exactly what "don't get bot-flagged" rules out. Find out WHY
something fails before trying again.

## 12. Rules for you (international student in Canada)

*General information, not legal or tax advice. Confirm with a professional.*

- **Buying and holding stocks is fine.** Owning investments is passive and isn't treated as work.
- **Frequent day trading is a grey area for study-permit holders.** The CRA can treat frequent trading as a business (business income instead of capital gains). Self-employment counts as work under your study permit's conditions, and hours count toward the off-campus work limit. Breaking permit conditions can hurt your status and future applications (PGWP, PR).
- **TFSA**: you can open one if you're a Canadian tax resident with a SIN and 18+. But the CRA has taxed frequent day traders' TFSA gains as business income, so a TFSA doesn't make day trading tax-free.
- **Taxes**: you file a Canadian return. All trading gains/losses go on it.
- **Before trading real money**: ask an international student advisor at your school, or a regulated Canadian immigration consultant / lawyer, about your specific permit conditions. Your study permit's printed conditions are what count.

- **Once a week with up to 5 stocks is much lower risk than daily day trading.** The CRA looks at things like how often you trade, how long you hold, how much time you spend, and whether you borrow (margin). Few trades, week-long holds, little time and no margin all point toward personal investing rather than a business. It's still a judgement call, not a guarantee.

Safe path while you study: **build + paper-trade this freely**. Before using
real money, even weekly, get a quick answer from an advisor, keep it small,
use no margin, and keep records of every trade for your tax return.


## 13. Glossary (grows as we go)

Plain-language meanings of the machine learning terms used in this project.
New terms get added here when they first come up.

**The basics**
- **Feature**: one input signal the model looks at, such as the last 5 days' return. We use 23 price features (plus 7 news ones for HN).
- **Target (label)**: the thing we want to predict. Here: did this stock's trade beat the 0.10% cost?
- **Training**: letting a model look at past examples and adjust itself until its predictions fit them.
- **Weights (parameters)**: the numbers a model learns during training. Logistic regression has one per feature. Deep networks have millions.
- **Hyperparameters**: settings *we* choose before training, not learned: logreg's `C` (how hard it's pushed to keep weights small), how deep a forest's trees may grow, how many trees to build.
- **Probability / score**: how likely the model thinks a trade will win (0 to 1). We only pick stocks at 50% or higher.

**The models**
- **Logistic regression (logreg)**: gives each feature a weight, adds them up, and turns the total into a probability. Simple and hard to overfit.
- **Decision tree**: a flowchart of yes/no questions about the features ("was yesterday's return below -2%?") ending in a prediction.
- **Random forest (rf)**: many shallow trees trained on random slices of the data, then averaged.
- **Gradient boosting (gbm)**: trees built one after another, each one fixing the previous ones' mistakes.
- **Rule model**: no learning at all, just a fixed rule (momentum, reversal, random). The baselines to beat.
- **Pretrained (foundation) model**: a big model someone else already trained on huge amounts of data (Kronos, Chronos). We only run it, we don't train it.
- **Deep learning**: neural networks with many layers and millions of weights. Powerful with huge datasets, easy to fool with small noisy ones.
- **Fine-tuning**: continuing to train a pretrained model on your own data. Needs a GPU.
- **GPU vs CPU**: a CPU is a general chip. A GPU does thousands of simple maths operations at once, which is what neural networks need. GitHub's runners only have CPUs; Google Colab can give you a GPU.

**Testing fairly**
- **Overfitting**: memorising noise in the training data instead of real patterns. It looks brilliant in testing and fails live. The main danger in stock models.
- **Walk-forward validation**: train on the past only, predict the next block (about 3 months), slide forward, repeat. Like an exam on questions the model hasn't seen.
- **Embargo**: skipping a few days between training and testing so a trade that's still open can't leak the answer.
- **Leakage**: any way the model gets to peek at information it wouldn't have had at the time. Also called look-ahead. Being scored on its own training data is leakage too.
- **In-sample vs out-of-sample**: in-sample is the data a model trained on (flattering). Out-of-sample is data it hasn't seen (honest).
- **Holdout**: a slice of history (here from 1 Dec 2025) locked away and tested exactly once at the end.
- **AUC**: how well the model ranks winners above losers. 0.5 is a coin flip; steadily above about 0.52 is already unusual in stocks.
- **Survivorship bias**: testing only on companies that are big today, which flatters every result, because failures aren't in the list.
- **Baseline**: something simple to beat (buy everything, hold XIU, random picks). A model that can't beat these isn't useful.

**Combining models**
- **Ensemble (blend)**: averaging several models' scores into one.
- **Stacking**: feeding one model's predictions into another model as inputs. The predictions must be walk-forward ones, or it leaks.
- **Residual**: what a model got wrong (actual minus predicted). A second model can be trained to predict it.
- **Twin**: HN's no-news copy: the same model trained on the same rows without the news numbers. Any gap between them is the news.

**The data pipeline**
- **Sitemap**: a list of a site's pages that the site publishes for crawlers.
- **robots.txt**: a file where a site says what automated programs may and may not read. We always check it first.
- **Scraping, politely**: reading a site slowly, with an honest name, and stopping if it says no.
- **GDELT**: a free archive of news articles from around the world, published as daily files.
- **Cron**: a schedule written in a compact format (`30 22 * * 1-5` means 22:30 UTC, Monday to Friday).
- **Idempotent**: safe to run twice. Our paper-trading step is: picks already logged are never changed.

**The ECHO experiment (peers and better targets)**
- **Classification vs regression**: classification predicts a category (will this trade beat its cost, yes or no); regression predicts a number (what will the return be). A regression keeps how big the win or loss is; yes/no throws that away.
- **Rank target**: predicting where a stock's return will sit among that day's stocks (0 = worst, 1 = best), instead of the return itself. Only the order inside a day matters when you pick the top 5.
- **Clipping (winsorizing)**: pulling the most extreme training values in to a limit (here the 1st and 99th percentile) so a few wild days don't dominate.
- **Peers**: the other stocks in the same industry group (other banks, other gold miners). Our groups are labelled by hand in `config/sectors.csv`.
- **Lag**: a value from an earlier day. "Peer return 2 days ago" is a lag. Giving the model several lags lets it learn how long peers take to pass a move on (a distributed-lag model).
- **Learning to rank (LTR)**: training a model to put the best items at the top of a list, the way a search engine orders results. With equal weights the order inside our top 5 doesn't matter, so we start without it.
- **Selection track vs trading track**: selection = always take the top 5, equal money, never skip (tests picking). Trading = may skip a week and keep a 20% cap per stock (tests market timing). Keeping them apart shows which one helped.
- **Control**: the unchanged version you compare a new idea against (`gbm`). Without it you can't tell what caused a gain.
- **Bootstrap**: resampling your own results many times to see how much the average could move by luck alone. A moving-block bootstrap resamples runs of weeks, because good weeks come in clumps.
- **Confidence interval**: the range the true average plausibly sits in. If the whole range is above zero, the gain probably isn't luck.
- **Multiple comparisons (Bonferroni)**: the more things you test, the likelier one looks good by pure chance. Bonferroni widens each interval to pay for the number of tests (4 comparisons: 98.75% instead of 95%).
- **Pre-registration**: writing the test and the pass/fail rule down before seeing results, so you can't pick the story afterwards.

**Data integrity and reproducibility**
- **Truncated history**: a stock's price file that is shorter than it should be (here: 1 year instead of 8). Everything built on it quietly learns from less data.
- **Coverage check**: a test that every price file starts when expected, has no missing market days, no empty or negative prices and no absurd one-day jumps.
- **Checksum (SHA-256)**: a fingerprint of a file's exact bytes. Change a single digit and the fingerprint changes completely, so two files with the same checksum are certainly the same.
- **Freeze / manifest**: saving the research prices once, with a list (the manifest) of every file's checksum, so later runs can prove they used exactly the same numbers.
- **Adjusted price**: a past price rescaled for later splits and dividends so returns line up. Yahoo recalculates it on every download, so the last digits drift.
- **Determinism**: same inputs, same outputs, every time. Random forests are *almost* deterministic: threads add up the trees in a varying order, which changes the last digit.
- **Random seed**: the number that starts a model's random choices. Same seed, same choices.
- **Perturbation test**: nudge the input by a tiny, known amount and see whether the output moves. A robust result barely does.
- **Noise floor**: how much a result moves for reasons unrelated to markets (seeds, rounding, data drift). A gain smaller than the noise floor tells you nothing.
- **Overlapping positions**: a trade still open when the next batch is bought, so the same money is counted twice for a day. Our weekly 5-day trades do this in any week with a market holiday.
- **Jaccard overlap**: shared items divided by all items in two lists. 1.0 = the same five stocks, 0 = nothing in common.
