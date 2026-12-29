<style>
@page { size: A4; margin: 17mm 18mm 18mm; @bottom-left {content:"NTU    /    MACHINE LEARNING                                     FALL 2026";font:8pt DejaVu Sans;color:#517084} @bottom-right {content:counter(page) "   /   7";font:9pt DejaVu Sans;color:#517084} }
img { width: 100%; height: auto; }
@media print {
  body { font: 10.5pt/1.29 "DejaVu Sans", sans-serif; color: #15293c; margin: 0; }
  h1, h2, h3 { line-height: 1.15; color: #123d5c; margin: 10pt 0 6pt; }
  h1 { font-size: 21pt; } h2 { font-size: 17pt; } h3 { font-size: 12pt; }
  p { margin: 0 0 7pt; } table { width: 100%; border-collapse: collapse; font-size: 10pt; margin: 7pt 0; }
  td, th { padding: 3pt; border-bottom: 0.5pt solid #bdcdd7; }
  tr, table, h3 { break-inside: avoid; } a { color: #075c65; } code { font-size: 9.5pt; }
}
</style>

# Calling Taiwan stocks before the open

**台政胞交流會**   ·   NTU Machine Learning   ·   Final project survey   ·   December 2026

**We recommend A + Plain for the contest objective.** It earned +0.237131 in replay, with 19 positive days out of 29. A estimates the share of stocks likely to rise. Plain ranks individual stocks by their probability of rising. Calling every stock down earned +0.187366. That bearish backdrop makes the source of our gains as important as the total.

## 1. Problem and data

Our main replay covers 50 stocks on 29 trading days from November 16 to December 24 [1]. We compare shorter runs only on common dates. The contest sums daily averages. Our team changed methods during the contest. Its internal log reports approximately +0.0300, pending verification against the official export. The +0.237131 figure assumes A + Plain every day.

For adjusted open o and close c, let r = (c − o) / o. A binary call y earns (2y − 1) × r. We report cumulative scores in decimal units. One basis point (bp) equals 0.0001. A 5% move therefore counts as much as ten 0.5% moves.



### What we knew before the open

We combined the organizer’s historical and daily archives by date and stock ID. The data start on January 2, 2020 and contain 100 stock series and a global market file [1]. We kept the 50 assigned IDs in template order. Each day required 50 binary predictions by 09:00 Taipei time.

We rejected duplicate keys and excluded rows with missing or nonpositive adjusted open, high, low or close prices, including placeholder rows. A flat return counted as down for accuracy and contributed zero to the score. All 1,450 contest outcomes were available.


### Three tests with different histories

**Breadth models.** We fitted on the previous 504 eligible sessions. Historical tests refitted monthly. Contest parameters stayed frozen after November 13, while each new day’s features used only earlier dates. We excluded later price rows from evaluation. Training-only scaling and clipping prevented future values from setting the feature ranges. Revised historical snapshots can still differ from what was available before an actual deadline.

**Linear and tree benchmarks.** We fitted on January 2, 2020 through August 12, 2026, then used August 13–November 13 (62 sessions) for selection and scaling. The short-window tree refitted daily. The pooled pipeline moved to weekly updates from November 30. We excluded holiday placeholders (−1), rebuilt adjusted prices from consecutive close ratios and recalculated indicators across file boundaries. Taiwan inputs ended at the previous close. US inputs used the latest completed session before the deadline.

**Sequence and relative-strength tests.** These used daily refits for short replays. Their results help explain failure modes. Different training dates and update schedules prevent a controlled comparison across all three studies.



**Scope.** We compare the team’s documented pipelines. The recommendation covers the finalists we analyzed for market exposure and stock selection. We excluded exploratory runs without comparable diagnostics.

<div style="break-before:page;page-break-before:always"></div>

## 2. Machine learning approaches

### Can a model pick stocks without forecasting the whole market?

**Quantile logistic regression (M11).** A baseline trained on standardized price and index levels with L2 logistic regression (C = 0.01) almost stopped predicting rises as indices moved beyond their training range. We mapped each input to a normal distribution using 1,000 training quantiles and fitted a new logistic model (C = 0.001) to predict returns above the daily median. A probability above 0.5 triggered an up call. This restored roughly 26 up calls per day, although beating peers can still mean losing money.

**Rolling XGBoost (M08).** To adapt quickly, we fitted 60 depth-two trees to returns minus the daily mean over the previous 20 sessions. We used 19 lagged stock features, a ten-session weight half-life, learning rate 0.05, minimum child weight 30 and L2 penalty 10. A positive forecast meant up. Shared market variables can identify individual dates in such a small sample. Removing them raised the reported daily score from −4.68 to +16.34 bp.

### Can a longer history capture reversals?

**Pooled trees (M12).** We predicted returns under squared loss from 32 inputs covering prices, volume, flows, technical indicators and global markets. Indicators included RSI and ATR (14), SMA (30), Bollinger bands (5, two standard deviations) and MACD (12, 26, 9). We scaled model outputs using validation dispersion and combined LightGBM, CatBoost and XGBoost with weights 0.45, 0.35 and 0.20. LightGBM averaged uniform and 504-session half-life fits.

Each branch averaged seeds 42, 101, 202, 303 and 404. LightGBM used 200 rounds, 15 leaves and 50 minimum observations per leaf. CatBoost used 400 rounds, depth 5 and L2 of 10. Both used learning rate 0.03. XGBoost used the ten highest-gain features, 210 rounds, depth 6 and learning rate 0.0583. We standardized predictions across stocks and subtracted 0.35 times a reversal signal based on normalized ATR, upper wick and prior return. Positive scores triggered up calls.

**Overnight extension (M16).** A futures move is common to all names. We multiplied the overnight Taiwan index futures return by each stock’s trailing 60-day market beta, clipped to [−1, 3]. We added this interaction, overnight returns, standardized prior shocks and relative returns. Reversal weights were 0.5, 0.3 and 0.2 respectively for volatility, wick and prior return. We compared squared loss with binary log loss weighted by absolute return clipped to [0.0001, 0.10].


### Why we excluded the regime selector

The selector switched to M19 when volatility rose, futures weakened and M19 called at most 15 stocks up. This could limit losses during persistent declines. We found two disputed totals. The regime selector’s daily entries sum to +0.1952 against +0.1896 reported. The panic model M19 sums to −0.0066 against +0.0030. Both gaps exceed the rounding allowance of 0.0015. Original prediction files would resolve them.


### Linear and rolling benchmarks

| Pipeline | Aug 13–Nov 13 | Nov 16–Dec 24 | Interpretation |
|---|---:|---:|---|
| Raw logistic (M01) | −0.0373 | +0.1902 | Just 0.1 up calls per day in contest |
| Quantile logistic (M11) | +0.1070 | +0.0265 | Stable exposure, weak timing |
| Rolling trees (M08) | +0.0491 | +0.0474 | Fast adaptation, little history |

<div style="break-before:page;page-break-before:always"></div>

## 2. Machine learning approaches continued

### Can recent sequences improve timing?

We trained an LSTM on ten-session sequences and tested a hybrid with a three-state filtered hidden Markov model. The hybrid earned 99.25 bp per day on November 9–13. Across October 1–November 13 it earned only 9.42 bp, behind the rolling stock mean at 21.79 bp. It then lost 107.88 bp per day on November 16–20. All 29 October–November practice fits hit the HMM iteration limit. This weakens the case for reliable state estimates.

### Can we separate relative strength from market exposure?

CatBoost XS and other classifiers learned to beat the daily median, weighting recent observations and larger deviations more heavily. We standardized stock logits across names each day and added 0.40 times a clipped logistic market forecast. We subtracted 0.30 times the mean standardized upper shadow, prior close-to-close return and ATR, then called positive scores up.

A nine-setting search on the second half of 2024 through 2025 raised the ensemble from 9.95 bp per day for stock ranking alone to 11.35 with the market term and 11.41 with both terms. The reversal adjustment added just 0.06 bp. In a separate CatBoost check, depths 3, 4 and 5 earned 10.27, 11.26 and 10.53 bp respectively (seed 2026).

### Inputs for the six breadth and ranking combinations



**Stock features.** We asked how each stock compared with its peers. From the previous five completed sessions, we calculated seven measures and ranked each across eligible stocks.

| Signal | Calculation |
| --- | --- |
| Recent returns | Last intraday return and five-day mean intraday return, ranked separately |
| Daily range | Previous high minus low, divided by open |
| Volume surprise | Log of last volume divided by mean positive volume over the prior four sessions |
| Foreign flow | Foreign net shares divided by trading volume |
| Upper wick | High minus the larger of open and close, divided by open |
| Wick after a gain | Upper wick times the positive part of the last intraday return |

For rank *j* among *n* eligible names from the 100-stock universe, we used (j − 0.5) / n − 0.5 and averaged ties. Missing volume or flow inputs mapped to zero. A stock lacking a complete price history received no individual adjustment. The return ridge used all eligible names. The two logistic stock classifiers trained on assigned names only.




For the assigned stocks, we use the latest mean intraday return, its 3-, 10- and 30-day averages, five-day declining share, 20-day mean absolute market return floored at 0.4%, latest median opening gap, its five-day mean and five-day mean median upper wick. Individual gaps are clipped to ±15% before aggregation.

We add TAIEX log returns over 1, 5 and 20 sessions and log drawdown from its 20-day peak, KOSPI log returns over 1 and 5 sessions, one-period log changes in Nasdaq, S&P 500 and VIX, and log VIX relative to its 60-reading median. We use positive index levels strictly before the target date. Each market feature is clipped at its training 1st and 99th percentiles.

<div style="break-before:page;page-break-before:always"></div>

## 2. How we turn a forecast into 50 calls

**Two market models.** Production uses ridge regression to forecast breadth, the fraction of assigned stocks closing above their opening prices. A predicts the class of the day’s average return. A selloff is at most −1%, a rally at least +1%, and a neutral day lies within ±0.25%. The two gaps between those ranges are moderate declines and advances. Multiply each class probability by the average rising share observed in that class during training. Adding the five products gives expected breadth *b*.

**Three stock rankings.** Plain ranks by estimated probability of a rise. B weights training observations by absolute return divided by its training mean to emphasize costly errors.

Production fits a ridge model to each stock’s return minus its day’s pooled mean. We center its predictions across available assigned stocks and scale their spread to match a parallel ridge fitted to demeaned binary outcomes. Plain and B assign those same adjustment values in their preferred order. Their highest-ranked stock gets the largest adjustment. Thus only the stock identities change when we switch rankers.

### One decision rule for all six combinations

**Call up if b − τ + stock adjustment > 0.** Otherwise call down. The cutoff τ is halfway between 50% and training mean breadth. It was 47.10% in the contest. There is no quota. Even a small shift can move many stocks across zero when their individual adjustments are small.

### December 18 in practice

| Approach | Estimated breadth | Up calls | Correct / 50 | Score |
| --- | ---: | ---: | ---: | ---: |
| Production | 48.83% | 44 | 17 | −0.008533 |
| A | 45.83% | 10 | 39 | +0.019456 |
| A + Plain | 45.83% | 10 | 41 | +0.023033 |

Only 11 stocks rose. Production started each stock 1.73 percentage points above the cutoff. A started each stock 1.27 points below it. That three-point swing reduced up calls from 44 to ten. Plain then chose a different set of ten and increased the number of correctly identified risers from five to six.


### Training and computation

All six configurations use standardized linear models [2]. Ridge penalties equal 0.25 times the training row count. The stock scaling factor is the ratio of the binary and return models’ within-day root mean square deviations. A uses multinomial logistic regression. Plain and B use binary logistic regression on the assigned stocks. These logistic fits use L2 regularization, C = 0.01 and up to 500 iterations. B weights each example by |r| divided by training mean |r|.

The direct model is easiest to audit. A adds five class probabilities and Plain adds one stock classifier. With *n* stocks, scoring grows linearly and sorting takes O(n log n). We would track rally recall, selloff losses and the effect of manual decisions separately before expanding use.

### When to review the allocation

Keeping production’s forecasts and ranks fixed, we rounded 50 times expected breadth to set the up count. On 12 wrong-direction days this earned +0.015990 versus −0.094435. Across all days it earned only +0.050171 versus +0.170253. Limiting exposure sacrificed gains when the forecast was right.

<div style="break-before:page;page-break-before:always"></div>

## 3. Results and model selection

**A + Plain led the six configurations in the contest replay.** Production led the earlier test. Each row below pairs one market forecast with one stock ranking.

![Comparison of six approaches on pre-contest and contest scores](report_figures/experiments.svg)

**Figure 1.** Cumulative scores on 208 pre-contest days in 2026 and 29 contest days. The lower three rows replace direct breadth regression with A. That change helped every stock ranker during the contest.

### How the six configurations differ

| Configuration | Score | Wins / 29 | Accuracy | Drawdown | Top-five hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production | +0.170253 | 15 | 55.86% | 0.036500 | 79/145 |
| Plain | +0.155580 | 15 | 54.90% | 0.034435 | 82/145 |
| B | +0.165972 | 15 | 56.28% | 0.034393 | 76/145 |
| A | +0.227666 | 17 | 60.97% | 0.020763 | 86/145 |
| **A + Plain** | **+0.237131** | **19** | 60.55% | 0.020763 | 88/145 |
| A + B | +0.232783 | 16 | **61.24%** | 0.020763 | **89/145** |

Wins are positive days. Accuracy covers all 1,450 calls. Drawdown is the largest drop from a running peak of cumulative score, starting at zero. We identified each day’s five largest absolute moves after scoring and counted correct calls on those stocks.


### What changed the outcome?

Switching from production to A added 0.057413 of the 0.066878 improvement. Plain then added 0.009465. With direct breadth regression, Plain instead cost 0.014673. The market forecast determines where the cutoff falls and which ranking mistakes matter.

A + B got more calls and more large moves right. It earned less because the size of each mistake matters.

| Market forecast | Return ridge | Logistic | Weighted logistic |
|---|---|---|---|
| Direct breadth | Production | Plain | B |
| Five return classes | A | A + Plain | A + B |

<div style="break-before:page;page-break-before:always"></div>

## 3. How the team’s models compare

### Matched replay · November 16 to December 4

CatBoost XS ends on December 4. We restricted the methods below to the same 15 dates and 750 calls. The first two score columns show cumulative contributions. Daily means use all 15 dates. We classified sessions after the close using the 50 stocks’ mean return.

| Pipeline | Selloffs (7) | Rallies (3) | Mean bp/day | Wins / 15 |
|---|---:|---:|---:|---:|
| M12 | +0.0556 | +0.0146 | 52.07 | 9 |
| M16-MSE | +0.0786 | +0.0143 | 60.73 | 11 |
| M16-WLL | +0.0759 | +0.0076 | 58.07 | 10 |
| CatBoost XS | +0.0816 | +0.0036 | 62.87 | 11 |
| Production | +0.1089 | +0.0142 | 78.31 | 9 |
| A + Plain | +0.1516 | -0.0081 | 92.86 | 10 |
| Always down | +0.2054 | -0.0631 | 94.84 | 9 |

CatBoost XS and M16-MSE each won one more day than A + Plain. A + Plain earned 29.99 bp more per day than CatBoost XS. Its selloff advantage (+0.0700) covered the rally shortfall (−0.0117). Always down beat both on average. This window rewards sustained bearish exposure and gives us only three rallies to evaluate recovery.

### Full replay · November 16 to December 24

| Pipeline | Selloffs (13) | Rallies (7) | Total | Wins / 29 | Drawdown |
|---|---:|---:|---:|---:|---:|
| M12 | +0.0670 | +0.0140 | +0.0968 | 16 | 0.0159 |
| M16-MSE | +0.0906 | +0.0108 | +0.1023 | 17 | 0.0166 |
| M16-WLL | +0.0702 | +0.0065 | +0.0884 | 15 | 0.0126 |
| Production | +0.1401 | +0.0541 | +0.1703 | 15 | 0.0365 |
| A + Plain | +0.2615 | -0.0111 | +0.2371 | 19 | 0.0208 |
| Always down | +0.3187 | -0.1361 | +0.1874 | 17 | 0.0438 |

Totals include nine other days. In the shorter window five other days enter the mean. M12 and M16 use daily logs rounded to 0.01 percentage point. Summing these yields +0.1023 and +0.0884 for M16 versus +0.1024 and +0.0885 in the original summaries. Training schedules differ across pipelines.

**Why the choice depends on the objective.** M16-MSE earned a positive score in both extremes and M16-WLL had the smallest drawdown. Weighted loss led squared loss in August–November validation (+0.2106 versus +0.1969), then fell behind. We favor A + Plain for cumulative score. Its selloff gains outweighed its rally losses.

The lead over production was +0.066878. A paired circular bootstrap gave a descriptive 95% interval of −0.0122 to +0.1513 (five-day blocks, 20,000 draws, seed 20261228). The interval includes zero and cannot account for model selection.

<div style="break-before:page;page-break-before:always"></div>

## 4. Final recommendation and limits

**Choose A + Plain for cumulative score among the surveyed finalists.** M16 offered smaller drawdowns and CatBoost XS won more often on shared dates. A + Plain earned more per day than either on those dates.

![Cumulative scores for A + Plain, production, M16-MSE and always down](report_figures/trajectory.svg)

**Figure 2.** Cumulative scores from November 16 through December 24.

A + Plain beat always down by 0.049765, largely by limiting rebound losses. Giving rally and selloff daily means equal weight leaves A + Plain at 92.68 bp versus 92.57 for production. The bearish mix explains much of the lead.


A + Plain called 384 stocks up versus production’s 742. Market exposure earned +0.243387 and stock selection cost 0.006256. For k up calls and daily mean return m, exposure contributes (2k/50 − 1)m. Selection is the remainder. Plain reduced A’s selection loss from 0.015721.

Production led on 67 earlier volatile bearish days (+0.166629 versus +0.153381). We saw 28 outcomes before selection. On the one remaining day A + Plain lost 0.005519.

**Next test.** Before 09:00, flag extreme allocations from near-neutral forecasts. Record any manual change and score both versions on fresh days.

## 5. Team workload and references

| Member | Responsibilities | Share |
|---|---|---|
| 莊竣堯 | Market breadth, ranking and allocation (Production, A + Plain, A + B) | 25% |
| 高煜皓 | Sequence and relative-strength models (LSTM, HMM–LSTM, CatBoost XS), matched comparisons | 25% |
| 田哲宇 | Data alignment, tree ensembles and automation (M12, M16-MSE, M16-WLL) | 25% |
| 趙晉廷 | Data preprocessing, baseline selection and report writing | 25% |

[1] H.-T. Lin, NTU ML (2026), Final Project, pp. 1–4. [Data](https://final.html2026.csie.org/) and [TAIFEX](https://www.taifex.com.tw/). [2] Pedregosa et al., [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html), JMLR 2011 (1.8.0), [NumPy](https://numpy.org/) 2.4.4 and [SciPy](https://scipy.org/) 1.17.1.

Chen & Guestrin, [XGBoost](https://doi.org/10.1145/2939672.2939785), 2016. Ke et al., [LightGBM](https://lightgbm.readthedocs.io/), 2017. Prokhorenkova et al., [CatBoost](https://catboost.ai/), 2018. Hochreiter & Schmidhuber, LSTM, Neural Computation 9 (1997). Rabiner, HMM tutorial, Proc. IEEE 77 (1989).
