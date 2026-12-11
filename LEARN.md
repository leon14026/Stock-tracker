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
