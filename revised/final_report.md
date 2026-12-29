<style>
@page { size: A4; margin: 17mm 18mm 18mm; @bottom-left {content:"NTU    /    MACHINE LEARNING                                     FALL 2026";font:8pt DejaVu Sans;color:#517084} @bottom-right {content:counter(page) "   /   7";font:9pt DejaVu Sans;color:#517084} }
img { width: 100%; height: auto; }
@media print {
  th { background:#153e59; color:white; } td,th {vertical-align:middle}
  tr:nth-child(even) td {background:#f1f5f7}
  tr:has(td:first-child strong) td {background:#d6efeb;color:#07534f}
  h2 {border-bottom:1pt solid #26897f;padding-bottom:4pt}
  body { font: 10.5pt/1.29 "DejaVu Sans", sans-serif; color: #15293c; margin: 0; }
  h1, h2, h3 { line-height: 1.15; color: #123d5c; margin: 10pt 0 6pt; }
  h1 { font-size: 21pt; } h2 { font-size: 17pt; } h3 { font-size: 12pt; }
  p { margin: 0 0 7pt; } table { width: 100%; border-collapse: collapse; font-size: 10pt; margin: 7pt 0; }
  td, th { padding: 3pt; border-bottom: 0.5pt solid #bdcdd7; }
  tr, table, h3 { break-inside: avoid; } a { color: #075c65; } code { font-size: 9.5pt; }
}
</style>

# Predicting Taiwan stocks before the open

**台胞政交流會**   ·   NTU Machine Learning   ·   Final project survey   ·   December 2026

**Official Phase 2 result — +0.031513 (64th among active teams; 90th overall including forced all-down entries).** Losses on November 19 and 20 erased our first three days of gains. As selloffs continued, we revised how we translated forecasts into up calls. Our official score reflects those changing strategies.

**Our recommendation is A + Plain, selected retrospectively after reviewing 28 contest sessions.** Replayed from day one, it scored +0.237131 and won 19 of 29 days, losing 0.005519 on the remaining session. Calling every stock down earned +0.187366. That raised our central question: how much came from picking stocks, and how much from anticipating a broad decline?

## 1. Scoring and evaluation design

The contest sums daily averages for 50 stocks from November 16 to December 24 [1]. We compare shorter runs only on common dates.

For adjusted open o and close c, let r = (c − o) / o. A binary call y earns (2y − 1) × r. We report cumulative scores in decimal units. One basis point (bp) equals 0.0001. A 5% move therefore counts as much as ten 0.5% moves.

### What we knew before the open

We combined the organizer’s historical and daily archives by date and stock ID. The data start on January 2, 2020 and contain 100 stock series and a global market file [1]. We kept the 50 assigned IDs in template order. Each day required 50 binary predictions by 09:00 Taipei time.

We rejected duplicate keys and excluded rows with missing or nonpositive adjusted open, high, low or close prices, including placeholder rows. A flat return counted as down for accuracy and contributed zero to the score. All 1,450 contest outcomes were available.

### How we kept training and evaluation in time order

**Linear and tree benchmarks.** We fitted on January 2, 2020 through August 12, 2026 (160,344 rows), then used August 13–November 13 (62 sessions) for selection and scaling. The short-window tree refitted daily; the pooled pipeline updated weekly from November 30. Daily updates came from TWSE/TPEx closes and institutional flows, Yahoo Finance US series (`^SOX`, `TSM`, `TWD=X`) and TAIFEX futures (including the 15:00–05:00 night session). We excluded holiday placeholders (−1), rebuilt adjusted prices from close ratios and recalculated indicators across file boundaries. Taiwan and Asian inputs ended at the previous close; US and night-session inputs used the latest session completed by 05:00 Taipei time without double-lagging.

**Sequence and relative-strength tests.** These used daily refits for short replays. Their results help explain failure modes. Different training dates and update schedules prevent a controlled comparison across all three studies.

**Breadth models.** Historical tests used 504 sessions and monthly refits. We trained A + Plain on the 504 eligible sessions through November 13, excluding all contest days. Model parameters, scaling and clipping limits stayed fixed. Daily inputs used earlier dates only. Revised archives may differ from original releases.

**Comparison plan.** We first test whether a stock model can handle broad market moves. We then separate the daily number of up calls from the choice of stocks. We compare documented finalists on common dates and exclude exploratory runs without comparable diagnostics.

<div style="break-before:page;page-break-before:always"></div>

## 2. Stock forecasts and their limits

A model can score well by calling almost every stock down. We started with a linear baseline to see how easily a change in market conditions could produce that result.

### Price drift and short training windows

**Quantile logistic regression (M11).** Our baseline (M01) trained on standardized price and index levels with L2 logistic regression (C = 0.01) almost stopped predicting rises as indices moved beyond their training range. We mapped each input to a normal distribution using 1,000 training quantiles and fitted a new logistic model (C = 0.001) to predict returns above the daily median. A probability above 0.5 triggered an up call. This restored roughly 26 up calls per day, although beating peers can still mean losing money.

**Rolling XGBoost (M08).** To adapt quickly, we fitted 60 depth-two trees to returns minus the daily mean over the previous 20 sessions. We used 19 lagged stock features, a ten-session weight half-life, learning rate 0.05, minimum child weight 30 and L2 penalty 10. A positive forecast meant up. Shared market variables can identify individual dates in such a small sample. Removing them raised the reported daily score from −4.68 to +16.34 bp.

### Longer histories and overnight information

**Pooled trees (M12).** We predicted returns under squared loss from 32 inputs covering prices, volume, flows, technical indicators and global markets. Indicators included RSI and ATR (14), SMA (30), Bollinger bands (5, two standard deviations) and MACD (12, 26, 9). We scaled model outputs using validation dispersion and combined LightGBM, CatBoost and XGBoost with weights 0.45, 0.35 and 0.20. LightGBM averaged uniform and 504-session half-life fits.

Each branch averaged seeds 42, 101, 202, 303 and 404. LightGBM used 200 rounds, 15 leaves and 50 minimum observations per leaf. CatBoost used 400 rounds, depth 5 and L2 of 10. Both used learning rate 0.03. XGBoost used the ten highest-gain features, 210 rounds, depth 6 and learning rate 0.0583. We standardized predictions across stocks and subtracted 0.35 times a reversal signal based on normalized ATR, upper wick and prior return. Positive scores triggered up calls.

**Overnight extension (M16).** A futures move is common to all names. We multiplied the overnight Taiwan index futures return by each stock’s trailing 60-day market beta, clipped to [−1, 3]. We added this interaction, overnight returns, standardized prior shocks and relative returns. Reversal weights were 0.5, 0.3 and 0.2 respectively for volatility, wick and prior return. We compared squared loss (M16-MSE) with binary log loss (M16-WLL) weighted by absolute return clipped to [0.0001, 0.10].

### Can we switch models during a selloff?

We also tested a panic-regime rule switching to M19—a 29-feature classifier with bidirectional monotone constraints (blocking VIX dip-buying) and a 60-session rolling-median cutoff allowing 0–50 up calls—when VIX spiked, night futures weakened and M19 called at most 15 stocks up. Because its summary table mixed offline replays with late-stage live logs (printed two-decimal daily sums of +0.1952 and −0.0066 differed from unrounded totals of +0.1896 and +0.0030 beyond the 0.0015 rounding bound), we excluded both from finalist selection.

### What the baseline revealed

M01 averaged just 0.1 up calls per day in the contest. It scored −0.0373 in validation and +0.1902 in replay. M11 scored +0.1070 and +0.0265, while M08 scored +0.0491 and +0.0474. The apparent winner depended on the period. Could a model learn when to change direction?

<div style="break-before:page;page-break-before:always"></div>

## 3. Separating market timing from stock selection

### Can recent sequences improve timing?

We tested ten-session LSTM sequences with and without a three-state filtered hidden Markov model. The hybrid earned 99.25 bp/day on November 9–13, but only 9.42 over October 1–November 13 versus 21.79 for a rolling stock mean. All 29 HMM fits hit the iteration cap. The hybrid then lost 107.88 bp/day on November 16–20.

### Was the error in timing or stock selection?

Did the hybrid miss a market move or pick the wrong stocks? To isolate stock selection, we trained CatBoost (depth 4, three-seed mean over 2026–2028), LSTM and HMM–LSTM to predict returns above the daily median, weighting examples by clipped absolute excess return with a 730-day recency half-life. Daily standardized logits measured relative strength (XS); revised HMM fits converged with matrix warnings.

We called a stock up when XS + 0.40 × clipped market logit − 0.30 × reversal score exceeded zero. Logistic regression supplied the market logit. Reversal averaged standardized upper shadow, prior close-to-close return and ATR.

We tested nine weight pairs across three expanding half-year folds (July 2024–December 2025; 18,389 selection and 4,750 January–May 2026 holdout stock-days). A linear, CatBoost, histogram boosting and HMM–LSTM ensemble earned 9.95 bp/day with XS alone, 11.35 with the market term and 11.41 with both. We applied the same weights to each model.

### Inputs for a controlled comparison

Market timing added 1.40 bp/day versus 0.06 for reversal. We next varied each forecast separately.

**Stock inputs.** We ranked seven signals across eligible stocks using five completed sessions.

| Signal | Calculation |
| --- | --- |
| Recent returns | Last intraday return and five-day mean intraday return, ranked separately |
| Daily range | Previous high minus low, divided by open |
| Volume surprise | Log of last volume divided by mean positive volume over the prior four sessions |
| Foreign flow | Foreign net shares divided by trading volume |
| Upper wick | High minus the larger of open and close, divided by open |
| Wick after a gain | Upper wick times the positive part of the last intraday return |

For rank *j* among *n* eligible names from the 100-stock universe, we used (j − 0.5) / n − 0.5 and averaged ties. Missing volume or flow inputs mapped to zero. A stock lacking a complete price history received no individual adjustment. The return ridge used all eligible names. The two logistic stock classifiers trained on assigned names only.

**Market inputs.** For the 50 stocks we use mean intraday returns over 1, 3, 10 and 30 days, five-day declining share, 20-day mean absolute market return (floor 0.4%), median gap (individual gaps capped at ±15%) and five-day averages of median gap and median upper wick.

From prior positive levels we compute log returns for TAIEX (1/5/20 days), KOSPI (1/5), Nasdaq, S&P 500 and VIX (1), TAIEX log drawdown from its 20-day peak and log VIX relative to its 60-reading median. We clip market inputs at training percentiles 1 and 99.

<div style="break-before:page;page-break-before:always"></div>

## 4. Turning two forecasts into 50 calls

**Two market models.** Production uses ridge regression to forecast breadth, the fraction of assigned stocks closing above their opening prices. A predicts the class of the day’s average return. A selloff is at most −1%, a rally at least +1%, and a neutral day lies within ±0.25%. The two gaps between those ranges are moderate declines and advances. Multiply each class probability by the average rising share observed in that class during training. Adding the five products gives expected breadth *b*.

**Three stock rankings.** Plain ranks by estimated probability of a rise. B gives larger moves more weight.

Production fits a ridge model to each stock’s return minus its day’s pooled mean. We center its predictions across available assigned stocks and scale their spread to match a parallel ridge fitted to demeaned binary outcomes. Plain and B reorder these same adjustments, assigning the largest to their top stock. Changing rankers preserves the number of up calls.

### One decision rule for all six combinations

**Call up if b − τ + stock adjustment > 0.** Otherwise call down. The cutoff τ is halfway between 50% and training mean breadth. It was 47.10% in the contest. There is no quota. Even a small shift can move many stocks across zero when their individual adjustments are small.

### December 18 shows why both decisions matter

| Approach | Estimated breadth | Up calls | Correct / 50 | Score |
| --- | ---: | ---: | ---: | ---: |
| Production | 48.83% | 44 | 17 | −0.008533 |
| A | 45.83% | 10 | 39 | +0.019456 |
| A + Plain | 45.83% | 10 | 41 | +0.023033 |

Only 11 stocks rose. Production started each stock 1.73 percentage points above the cutoff. A started each stock 1.27 points below it. That three-point swing reduced up calls from 44 to ten. Plain then chose a different set of ten and increased the number of correctly identified risers from five to six.

### Training and computation

All six configurations use standardized linear models [2]. Ridge penalties equal 0.25 times the training row count. The stock scaling factor is the ratio of the binary and return models’ within-day root mean square deviations. A uses multinomial logistic regression. Plain and B use binary logistic regression on the assigned stocks. These logistic fits use L2 regularization, C = 0.01 and up to 500 iterations. B weights each example by |r| divided by training mean |r|.

Direct regression is easiest to audit; A adds five class probabilities and Plain adds one classifier. Across families, linear breadth-and-ranking pipelines fit in ~1–2 s and infer in <2 ms/day, scaling in O(n log n) for n stocks. Rolling 20-session XGBoost (M08) refits daily in 64 ms. Pooled 20-tree ensembles (M12, M16) train in ~25 s weekly and infer in ~3.5 ms from cached weights with a fixed model count—avoiding the O(n) maintenance and small-sample selection bias of per-stock routers—whereas daily refitted LSTM and HMM–LSTM incur the highest compute cost and convergence risk.

### The cost of limiting exposure

Keeping production’s forecasts and ranks fixed, we rounded 50 times expected breadth to set the up count. On 12 wrong-direction days this earned +0.015990 versus −0.094435. Across all days it earned only +0.050171 versus +0.170253. Limiting exposure sacrificed gains when the forecast was right.

<div style="break-before:page;page-break-before:always"></div>

## 5. Which decision improved the score?

December 18 illustrates a single day. Across the contest, we held the cutoff fixed and changed one component at a time. Read down each column to test market timing and across each row to test stock selection.

| Market forecast | Return ridge | Logistic | Weighted logistic |
|---|---|---|---|
| Direct breadth | Production | Plain | B |
| Five return classes | A | A + Plain | A + B |

![Comparison of six approaches on pre-contest and contest scores](report_figures/experiments.svg)

**Figure 1.** Production led over 208 pre-contest sessions in 2026, whereas A + Plain led the 29-day contest replay (selected retrospectively after 28 sessions); switching to A improved every stock ranker during the selloff.

### Contest results across the six combinations

| Configuration | Score | Wins / 29 | Accuracy | Drawdown | Top-five hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production | +0.170253 | 15 | 55.86% | 0.036500 | 79/145 |
| Plain | +0.155580 | 15 | 54.90% | 0.034435 | 82/145 |
| B | +0.165972 | 15 | 56.28% | 0.034393 | 76/145 |
| A | +0.227666 | 17 | 60.97% | 0.020763 | 86/145 |
| **A + Plain** | **+0.237131** | **19** | 60.55% | 0.020763 | 88/145 |
| A + B | +0.232783 | 16 | **61.24%** | 0.020763 | **89/145** |

Wins are positive days. Accuracy covers all 1,450 calls. Drawdown is the largest drop from a running peak of cumulative score, starting at zero. We identified each day’s five largest absolute moves after scoring and counted correct calls on those stocks.

### Market timing explained most of the gain

Switching from production to A added 0.057413 of the 0.066878 improvement. Plain then added 0.009465. With direct breadth regression, Plain instead cost 0.014673. The market forecast determines where the cutoff falls and which ranking mistakes matter.

A + B led on accuracy and large moves, yet A + Plain earned more because mistakes vary in cost. How did A + Plain compare with the tree and sequence models?

<div style="break-before:page;page-break-before:always"></div>

## 6. Performance across models and markets

### Fifteen shared sessions · November 16 to December 4

The relative-strength models (XS) end on December 4. We compare 750 calls each. Selloff and rally columns sum scores on days when the mean return was at most −1% or at least +1%. Means include five other days.

| Pipeline | Selloffs (7) | Rallies (3) | Mean bp/day | Wins / 15 |
|---|---:|---:|---:|---:|
| M12 | +0.0556 | +0.0146 | 52.07 | 9 |
| M16-MSE | +0.0786 | +0.0143 | 60.73 | 11 |
| M16-WLL | +0.0759 | +0.0076 | 58.07 | 10 |
| LSTM XS | +0.0635 | -0.0113 | 32.85 | 7 |
| HMM–LSTM XS | +0.0518 | -0.0112 | 29.95 | 8 |
| CatBoost XS | +0.0816 | +0.0036 | 62.87 | 11 |
| Production | +0.1089 | +0.0142 | 78.31 | 9 |
| **A + Plain** | +0.1516 | -0.0081 | 92.86 | 10 |
| Always down | +0.2054 | -0.0631 | 94.84 | 9 |

CatBoost XS and M16-MSE each won one more day than A + Plain, which earned 29.99 bp/day more than CatBoost XS. Always down led. In selection, CatBoost averaged three seed probabilities (11.17 bp/day). Depths 3, 4 and 5 earned 10.27, 11.26 and 10.53 bp/day with seed 2026.

### All 29 sessions · November 16 to December 24

| Pipeline | Selloffs (13) | Rallies (7) | Total | Wins / 29 | Drawdown |
|---|---:|---:|---:|---:|---:|
| M01 | — | — | +0.1902 | — | — |
| M11 | — | — | +0.0265 | — | — |
| M08 | — | — | +0.0474 | — | 0.0307 |
| M12 | +0.0670 | +0.0140 | +0.0968 | 16 | 0.0159 |
| M16-MSE | +0.0906 | +0.0108 | +0.1023 | 17 | 0.0166 |
| M16-WLL | +0.0702 | +0.0065 | +0.0884 | 15 | 0.0126 |
| Production | +0.1401 | +0.0541 | +0.1703 | 15 | 0.0365 |
| **A + Plain** | +0.2615 | -0.0111 | +0.2371 | 19 | 0.0208 |
| Always down | +0.3187 | -0.1361 | +0.1874 | 17 | 0.0438 |

Totals include nine other days. Dashes mark unavailable breakdowns. Training schedules differ. M12 and M16 daily logs round to 0.01 percentage point, so M16 totals differ from the original +0.1024 and +0.0885 by 0.0001.

**The trade-off.** M16-MSE gained in both extremes. M16-WLL had the smallest reported drawdown and led M16-MSE in validation (+0.2106 versus +0.1969). A + Plain lost on rallies, but its selloff gains carried it past both.

The A + Plain lead over production was +0.066878. A paired circular bootstrap gave a descriptive 95% interval of −0.0122 to +0.1513 (five-day blocks, 20,000 draws, seed 20261228). The interval includes zero and cannot account for model selection.

<div style="break-before:page;page-break-before:always"></div>

## 7. Recommendation and limits

**Choose A + Plain for cumulative score among the finalists.** It earned more per day on shared dates than CatBoost XS or M16. CatBoost XS won more often and M16 limited drawdowns.

![Cumulative scores for A + Plain, production, M16-MSE and always down](report_figures/trajectory.svg)

**Figure 2.** Cumulative replay scores, November 16 to December 24.

**One rally accounted for 89% of the lead over always down.** On December 16, A + Plain called 41 stocks up and earned +0.014957 versus −0.029358 for always down. Removing that day cuts the 29-day advantage from +0.049765 to +0.005450.

Giving rallies and selloffs equal weight also narrows the gap with production. Their daily means are 92.68 bp for A + Plain and 92.57 for production.

A + Plain called 384 stocks up versus production’s 742. Market exposure earned +0.243387 and stock selection cost 0.006256. For k up calls and daily mean return m, exposure contributes (2k/50 − 1)m. Selection is the remainder. Plain reduced A’s selection loss from 0.015721.

Production led on 67 earlier volatile bearish days (+0.166629 versus +0.153381), and A + Plain lost money on contest rallies (−0.0111). If markets shift back to rising or two-way regimes, pairing breadth forecasts with M16-MSE or low-drawdown M16-WLL (0.0126, positive in both extremes) offers safer exposure.

**Next test.** Review extreme pre-09:00 allocations, log original and adjusted calls, and validate on fresh sessions.

### Team contributions and references

| Member | Responsibilities | Share |
|---|---|---|
| 莊竣堯 | Market breadth, ranking and allocation (Production, A + Plain, A + B) | 25% |
| 高煜皓 | Sequence and relative-strength models (LSTM, HMM–LSTM, CatBoost XS), matched comparisons | 25% |
| 田哲宇 | Data alignment, tree ensembles and automation (M12, M16-MSE, M16-WLL) | 25% |
| 趙晉廷 | Data preprocessing, baseline selection and report writing | 25% |

[1] H.-T. Lin, NTU ML (2026), Final Project, pp. 1–4. [Contest data](https://final.html2026.csie.org/), [TWSE](https://www.twse.com.tw/)/[TPEx](https://www.tpex.org.tw/), [TAIFEX](https://www.taifex.com.tw/) and [Yahoo Finance](https://finance.yahoo.com/). [2] Pedregosa et al., [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html), JMLR 2011 (1.8.0), [NumPy](https://numpy.org/) 2.4.4, [SciPy](https://scipy.org/) 1.17.1, [pandas](https://pandas.pydata.org/) 3.0.6.

Chen & Guestrin, [XGBoost](https://doi.org/10.1145/2939672.2939785) (3.2.0), KDD 2016. Ke et al., [LightGBM](https://lightgbm.readthedocs.io/) (4.7.0), NeurIPS 2017. Prokhorenkova et al., [CatBoost](https://catboost.ai/) (1.2.10), NeurIPS 2018. Hochreiter & Schmidhuber, LSTM, Neural Comp. 9 (1997). Rabiner, HMM, Proc. IEEE 77 (1989).
