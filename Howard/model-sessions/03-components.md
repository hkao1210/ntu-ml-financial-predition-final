# Separating stock ranking from market direction

**The strongest method changed with the window.** LSTM led the development folds, the CatBoost and histogram boosting blend led the January–May holdout, and CatBoost led the learned methods during November 16–December 4. Always predicting down beat them all in that last window. The evidence supports separating relative stock strength from market direction, with limited evidence for a separate reversal adjustment.

## What changed

In `decomposed_backtest.py`, the stock model predicts whether a stock will beat the day's median intraday return. It weights training examples by absolute excess return and recency. Standardizing the resulting logits across stocks each day yields the relative signal (XS). A logistic model estimates overall market direction. The final rule predicts up when `XS + 0.40 × clipped market logit − 0.30 × reversal score > 0`. The reversal score averages standardized upper shadow, prior close-to-close return and average true range.

The nine combinations in `artifacts/decomposed_cv/postproc_grid.csv` used the ensemble's 2024 H2 through 2025 H2 predictions. The selected pair gave 11.41 basis points (bps) against 9.95 for XS alone and 11.35 with only the market tilt. The same pair was applied to every learned method. The ensemble combines linear, CatBoost, histogram boosting and HMM–LSTM scores. The GBDT blend uses the two tree models.

## Results across windows

Mean signed intraday return per stock-day in bps, before costs. Each up prediction earns the actual return and each down prediction earns its negative. Selection and holdout use expanding training histories with a fixed fit per block. The November and December runs refit daily. All dates after selection are in 2026.

| Method | Selection | Jan–May holdout | Nov 16–Dec 1 | Dec 2–4 | Nov 16–Dec 4 |
|---|---:|---:|---:|---:|---:|
| Stock-days per method | 18,389 | 4,750 | 600 | 150 | 750 |
| LSTM | 12.58 | 15.56 | 26.78 | 57.13 | 32.85 |
| HMM–LSTM | 11.79 | 16.73 | 23.18 | 57.06 | 29.95 |
| Ensemble | 11.41 | 19.89 | 40.01 | 38.80 | 39.77 |
| CatBoost | 11.17 | 20.40 | 66.99 | 46.41 | 62.87 |
| GBDT blend | 10.91 | 21.73 | 49.34 | 39.49 | 47.37 |
| Linear | 9.88 | 14.96 | 21.72 | 48.21 | 27.02 |
| Histogram boosting | 9.13 | 19.92 | 52.13 | 44.88 | 50.68 |
| Rolling stock mean | 5.78 | 11.13 | −9.60 | 59.75 | 4.27 |
| August 31 stock mean | — | — | −13.10 | 51.63 | −0.15 |
| Always down | 3.47 | 15.50 | 86.65 | 127.61 | 94.84 |
| Always up | −3.47 | −15.50 | −86.65 | −127.61 | −94.84 |

The final column pools the previous two windows. CatBoost had 11 positive days out of 15 with 51.47% direction accuracy. Always down had nine positive days with 64.67% accuracy. The size of the wins and losses matters. CatBoost scored +202.67, −191.24 and +127.81 bps on December 2–4. Three sessions give little evidence about persistence.

Sources are the `summary.csv` files under `artifacts/decomposed_cv/`, `artifacts/decomposed_nov16_dec1_backtest/`, `artifacts/decomposed_dec2_4_backtest/` and `artifacts/decomposed_phase2_through_dec4/`. The combined directory also contains `daily_results.csv` and `report.md`.

## CatBoost component audit

I recalculated the following bps from `artifacts/decomposed_cv/predictions.csv.gz` and `artifacts/decomposed_phase2_through_dec4/predictions.csv` using the four sign rules in `catboost_audit.py`. The direct model learns intraday direction with return weights, thresholds the mean probability at 0.5 and skips cross-sectional standardization and both adjustments. Its results come from `direct_probability` in `artifacts/catboost_component_audit/*_raw.csv`.

| Period | Direct | XS | XS + market | XS + reversal | Both adjustments |
|---|---:|---:|---:|---:|---:|
| 2024 H2 | 10.20 | 10.60 | 12.61 | 10.40 | 12.69 |
| 2025 H1 | 10.79 | 10.76 | 14.35 | 9.51 | 14.44 |
| 2025 H2 | 4.04 | 7.12 | 6.75 | 5.73 | 6.68 |
| Selection pooled | 8.26 | 9.45 | 11.14 | 8.51 | 11.17 |
| Jan–May holdout | — | 20.08 | 21.42 | 19.47 | 20.40 |
| Nov 16–Dec 4 | — | 64.16 | 66.24 | 66.04 | 62.87 |

The market tilt accounts for nearly all the pooled improvement over XS. Adding reversal to the market tilt gained just 0.03 bps on selection and lost 1.02 bps on holdout. The direct comparison changes both training and scoring, so it cannot isolate the effect of the label alone.

For the full rule, pooled individual seed scores ranged from 9.99 to 11.67 bps (2026–2030). The three-seed average probability gave 11.17. With seed 2026, depth 3 and 5 scored 10.27 and 10.53, versus 11.26 at depth 4. Restricting history to 730 and 1,095 days yielded 9.32 and 10.93. These are retrospective sensitivity checks using daily standardized logits from the saved raw probabilities.

**Incomplete audit.** The audit log and `diagnostics.json` confirm reproduction for three selection blocks only. No 2026 direct audit output or frozen recipe was present. `audit_phase2_direct.py` defines a daily comparator but `artifacts/catboost_phase2_direct_run.log` was empty. Dashes denote unavailable results. The original decomposed holdout predictions were available for the XS calculations.

## Forecast files and replay differences

I joined the six saved `artifacts/phase2/2026-12-02/submission_*.csv` files by stock ID to the December 2 returns from the combined backtest. Only CatBoost matched every replayed pick. Use the saved column when describing predictions prepared on that date. The reason for the differences is unresolved.

| Method | Matching picks out of 50 | Saved bps | Saved accuracy | Replay bps |
|---|---:|---:|---:|---:|
| CatBoost | 50 | 202.67 | 54% | 202.67 |
| Ensemble | 49 | 180.63 | 52% | 175.43 |
| GBDT blend | 48 | 203.77 | 56% | 176.52 |
| Histogram boosting | 49 | 186.29 | 56% | 179.86 |
| HMM–LSTM | 47 | 205.72 | 58% | 202.67 |
| Linear | 47 | 185.94 | 52% | 172.75 |

The December 7 summary recommends CatBoost based on November 16–December 1. It records 28 up predictions using labels through December 4 and a template adapted from December 2. No December 7 outcomes appear in this local backtest. Both dates' `artifacts/phase2/YYYY-MM-DD/summary.json` files record `uploaded=false`.

## Limits on paper claims

The January–May holdout was excluded from the nine-point grid search. Subsequent inspection limits its use for fresh model selection. November influenced the choice of CatBoost. The 750 observations share just 15 trading dates, so uncertainty estimates should account for common daily shocks. These are retrospective, uncompounded scores.

I verified the signed score formula and earlier stock source and training dates across the CV and combined prediction files. Same-date US indicators rely on archive alignment. Vendor release times and adjustment revisions remain unverified. The CV report records HMM convergence on all four folds alongside numerical warnings in matrix operations. Preserve those diagnostics when reporting reproducibility.
