# What changed when recent prices were unavailable?

With prior-session inputs, weighted logistic regression led the initial validation. With a 77-calendar-day delay, the sign of each stock’s historical mean return led the new comparison. The experiments also changed training cutoffs and feature sets, so the difference cannot be attributed solely to delay.

Both experiments pooled stock-date rows across 2024 H2, 2025 H1 and 2025 H2 for selection. Scores below are mean signed open-to-close returns in basis points (bps). Each up prediction earns the adjusted intraday return and each down prediction earns its negative. A large move counts more than a small one. Results are local and exclude trading costs.

## Phase 1 · Prior-session features

| Model | Selection bps | Accuracy |
|---|---:|---:|
| Logistic, weighted by absolute return | 10.744 | 51.16% |
| Ridge | 9.976 | 52.09% |
| Extra Trees | 8.811 | 51.24% |
| Histogram gradient boosting | 8.569 | 51.17% |
| Stock mean | 5.776 | 51.43% |
| Always down | 3.475 | 56.02% |
| Always up | −3.475 | 43.98% |

Always down won on accuracy. Logistic won on return despite getting fewer directions right. Its fold scores were 12.927, 15.953 and 3.828 bps. In the last fold the stock mean reached 9.437 bps. The advantage varied substantially over time.

Logistic scored **13.377 bps** over 4,750 January–May 2026 holdout rows. After refitting through May 29 and freezing parameters, the June–August diagnostic fell to **−5.054 bps** over 3,200 rows. This protocol assumes access to evolving prior-session features. The original archive ended August 31, so September 1 still had inputs. For the next 19 dates all 950 cells used stock means, leaving 3,250 logistic predictions in the 4,200-cell template. The diagnostic omits September. The file labeled `optimal` is byte-identical to the main Phase 1 CSV.

Evidence from the local project root — `phase1.py`, `artifacts/phase1/{report.md,backtest_folds.csv,model_ranking.csv,prediction_provenance.csv}`.

## November 16 contingency · 77-day delay

August 31 was 77 days before the target. To simulate that gap, training examples used the same delay as test examples. Models and priors froze 77 days before each block start. Each target could use observations through its own delayed cutoff.

| Method | Selection bps | Jan–Aug 2026 bps |
|---|---:|---:|
| Stock mean | 5.478 | 9.462 |
| Recency-weighted, shrunk mean | 5.190 | 12.978 |
| Weighted logistic | 4.473 | 11.865 |
| CatBoost | 4.200 | 14.020 |
| LSTM | 3.730 | 11.810 |
| Three-state HMM + LSTM | 3.729 | 10.470 |
| Always down | 3.475 | 7.055 |
| Always up | −3.475 | −7.055 |

The selected stock mean’s approximate 95% interval on 7,950 holdout rows spanned −0.48 to 19.40 bps under independent daily averages. CatBoost led retrospectively. Picking it on that evidence would reuse the holdout. Adding filtered regime probabilities to the ten-session LSTM barely changed validation performance.

A search over 12 CatBoost settings and four logistic penalties left the stock mean ahead. Best CatBoost (depth 7, 100 trees, learning rate 0.04) scored 4.864 bps. Logistic with C = 0.01 scored 4.661. The daily paired CatBoost advantage was −0.605 bps with a five-session block bootstrap interval of [−4.52, 3.30] bps. This interval uses selection dates and omits search uncertainty. Tuned logistic and CatBoost reached 12.065 and 9.683 bps on the already inspected 2026 period, respectively.

Evidence — `stale_backtest.py`, `tune_stale.py`, `artifacts/stale_backtest/{selection_ranking.csv,fold_metrics.csv,metadata.json}`, `artifacts/stale_tuning/{report.md,selection_ranking.csv,exploratory_2026.csv}`.

## Phase 2 · Offline candidate preparation

| Target in 2026 | Last training label | Saved outcome |
|---|---|---|
| Nov 16 | Aug 31 | All 50 used the stock mean because Nov 13 was missing. The fallback and selected delayed candidate are byte-identical (23 up). The tuned alternative changed 17 calls (12 up). |
| Dec 2 | Dec 1 | Six cross-sectional candidates. Market-up probability 32.4%. Ensemble predicted 26 up and CatBoost 25. |
| Dec 7 | Dec 4 | Six candidates. Market-up probability 59.7%. Ensemble predicted 30 up and CatBoost 28. The saved recommendation favored CatBoost based on Nov 16–Dec 1. |

Both December runs used market weight 0.4 and reversal weight 0.3. The December 7 template reused December 2’s stock order with a new date. The archive lacked later overnight US inputs. Daily summaries record no upload. Counts describe candidate behavior and provide no evidence of acceptance or realized performance. Publication times and historical revisions remain unverified.

Evidence — `phase2.py` (November), `decomposed_backtest.py` (December), `artifacts/phase2/<YYYY-MM-DD>/summary.json`, `artifacts/stale_backtest/monday_selected_candidate.csv`, `artifacts/stale_tuning/report.md`.
