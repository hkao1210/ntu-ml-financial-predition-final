# Daily refits and global features

**The best short-window result depended heavily on one trading day.** Weighted CatBoost beat always-down by 23.53 basis points per day over Nov 16–27. On Nov 23 it called every stock up, gaining 505.03 points relative to always-down. Excluding that day as a sensitivity check reverses the ranking to 121.25 versus 151.23. The same model made identical directional calls across all 50 stocks on 11 of the 12 dates through Dec 1. Its strong average offers limited evidence of stock selection skill.

All scores below are mean signed returns in basis points, computed as `10,000 × (2 × prediction − 1) × actual_return` per stock-day. Large moves carry more weight than small ones. Scores are retrospective unless specifically attributed to the team. Dates refer to evaluation periods, not development dates.

## Local features and daily retraining

`practice_backtest.py` refit on earlier labels and previous-session features with fixed settings. The rolling baseline updated each stock’s historical mean. The frozen baseline used means through Aug 31. The recurrent models used ten-session sequences, with a three-state filtered HMM in the hybrid.

| 2026 dates | Sessions | Rolling | Frozen | Logistic | CatBoost return | LSTM | HMM + LSTM | Always up | Always down |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oct 1–Nov 13 | 29 | 21.79 | 20.31 | −3.23 | 6.05 | −16.71 | 9.42 | 4.60 | −4.60 |
| Nov 9–13 subset | 5 | 36.42 | 36.21 | −16.06 | −17.28 | −10.98 | 99.25 | 39.11 | −39.11 |
| Nov 16–20 | 5 | 53.98 | 32.61 | −24.27 | 67.84 | −80.99 | −107.88 | −263.27 | 263.27 |
| Nov 23–27 | 5 | −68.31 | −59.52 | −42.38 | −58.59 | 3.03 | 33.91 | 41.56 | −41.56 |

The hybrid scored −9.29 before the practice week and 99.25 during it. Over all 29 dates its difference against rolling averaged −12.37, with an approximate paired 95% interval of [−43.63, 20.63]. The five-session circular block bootstrap used 5,000 resamples without a multiple-comparison correction. All 29 HMM fits hit the iteration cap before meeting tolerance. The subsequent weekly direction reversals further weaken any claim of a consistent winner. On Nov 23–27, always-up led despite only 45.6% accuracy.

**Overlap.** All 1,500 rows of `artifacts/practice_backtest/predictions.csv` agree on calls and returns with `artifacts/latest_week_backtest/predictions.csv`. The latter adds two constant baselines. All 2,000 rows match the corresponding subset in `artifacts/monthly_backtest/predictions.csv`. Count these five dates once. See the monthly directory’s `period_comparison.csv`, `uncertainty.csv`, `report.md` and `numerical_probe.json`, plus `artifacts/nov16_20_backtest/summary.csv` and `artifacts/nov23_27_backtest/summary.csv`.

## Global features and weighted classification

`global_backtest.py` allowed same-date US rows under the course’s prior-close shift convention. Asian features used strictly earlier dates. The pipeline also changed weighting to clipped absolute return with a 730-day recency half-life, revised HMM fitting and combined multiple recurrent seeds. These simultaneous changes prevent attributing the score difference to global features alone.

| Method | 2024 H2–2025 H2 selection | Jan–May 2026 holdout | Nov 16–27 | Nov 30–Dec 1 |
|---|---:|---:|---:|---:|
| Stock-days per method | 18,389 | 4,750 | 500 | 100 |
| Blend | 12.47 | 16.68 | 45.45 | −34.37 |
| Weighted HMM + LSTM | 12.31 | 16.25 | −10.84 | −15.38 |
| Weighted logistic | 11.29 | 13.14 | −56.46 | −22.82 |
| Weighted LSTM | 8.59 | 12.80 | −22.46 | −34.37 |
| Weighted CatBoost | 7.50 | 17.37 | 134.38 | −34.37 |
| Rolling | 5.78 | 11.13 | −7.16 | −21.80 |
| Always down | 3.47 | 15.50 | 110.85 | −34.37 |
| Always up | −3.47 | −15.50 | −110.85 | 34.37 |

The blend led pooled selection but fell to 1.48 in 2025 H2 against rolling’s 9.44. CatBoost led the designated holdout by 0.69 over the blend. Choosing it using that result would reuse the holdout for selection. The revised HMM converged in all four historical folds and all ten Nov 16–27 fits. Numerical warnings persisted.

On the same Nov 16–27 targets, local CatBoost regression averaged 4.63 versus weighted classification’s 134.38. On the next two dates CatBoost, the blend and weighted LSTM all predicted down throughout and missed the rebound. Across the seven shared dates Nov 23–Dec 1, the saved team comparison reports 44.69 per day for the teammate, 32.64 for simulated weighted CatBoost and 39.51 for always-up. Verify the teammate figures against original submission records before publication.

**Evidence.** See `artifacts/global_cv/{summary.csv,fold_metrics.csv,report.md}` and `artifacts/global_nov16_27_backtest/` and `artifacts/global_nov30_dec1_backtest/` for daily results, diagnostics and reports. The sensitivity check uses unrounded daily scores. Across all eight directories I recomputed summary scores from the final prediction files, checked unique date/stock/method keys within each run, and checked recorded source and training dates. The recorded dates cannot establish actual vendor publication times or rule out historical price adjustments. Partial files were excluded.
