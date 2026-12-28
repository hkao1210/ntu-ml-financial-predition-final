# Comparing the two sets of experiments

The December 26 [dossier](../../REPORT_MASTER_DOSSIER.md) and [paper draft](../../REPORT_MODULAR_DRAFT.md) came with three plots at commit `af97f27`. The checkout contains no teammate training scripts, submission CSVs or unrounded score logs. The figures below check what the documents say. They cannot establish which files reached the competition site.

## Where the experiments connect

| Question | Howard’s evidence | Team evidence to pair with it |
|---|---|---|
| Why can high accuracy lose? | Always-down won Phase 1 selection accuracy, weighted logistic won on signed return. | Dossier §1, questions 1–2. M01’s low long rate and M11’s distribution transform illustrate exposure drift. M16 compares squared loss with weighted log loss. |
| Did the model rank stocks? | Global weighted CatBoost frequently called the whole market one way. The later XS models estimated relative strength separately. | Questions 3–5. Compare pooled and per-stock fits, then examine fixed long quotas versus a score threshold. |
| Did feature changes generalize? | Global data depended on publication timing. The reversal adjustment added only 0.06 bps to ensemble selection after the market term. | Questions 6–9. Check US data alignment, M13 tuning, M17 pruning and M18 market bias. These experiments used different features and dates. |
| Did switching models help? | The leading method changed across selection, holdout and daily replay. | Question 10. M19 and the selector address regime changes. The selector needs a verified daily record before claiming an advantage. |

## Same dates, different evidence

On November 16–December 4, the 15 matched days averaged **62.87 bps** for local CatBoost XS, **94.84** for local always-down and approximately **12.13** for the team's reported uploads. Local CatBoost had 11 positive days versus 9 for always-down. The sizes of losing and winning moves explain why positive-day count can favor a lower-scoring method. Team uploads changed methods over time. Local results are retrospective simulations. The local files stop short of the full 29-day comparison.

## Resolve before citing

[Daily arithmetic](tables/team_checks.csv) sums the printed percentages in §4. Rounding each day and the total to two decimal places permits a gap of at most 0.005 × (days + 1) percentage points.

| Series through Dec 24 | Dossier total | Daily sum | Gap in percentage points |
|---|---:|---:|---:|
| M19 from Nov 16 | +0.30% | −0.66% | −0.96 |
| Selector from Nov 16 | +18.96% | +19.52% | +0.56 |
| Selector from Nov 30 | +5.88% | +6.43% | +0.55 |
| Actual uploads from Nov 16 | +3.00% | +3.02% | +0.02 |

The first three gaps exceed rounding bounds. The upload total is consistent with rounding. The dossier describes a mix of reconstructed and archived model outputs. Its selector column differs from the actual uploads. On December 2 the starred selector value of +1.54% also differs from all four printed expert scores. Check the daily routing log, the starred value and unrounded totals before using the selector curve or derived performance statistics.

For November 23, `artifacts/global_nov30_dec1_backtest/report.md` records 163.38 bps for a teammate while the dossier lists 148 bps for the team. Confirm whether these were the same submission using the platform export. Keep the historical seven-day comparison separate until then.
