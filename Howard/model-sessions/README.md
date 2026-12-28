# Howard’s model experiments

**How much of a good score came from picking stocks, and how much came from calling the whole market?** On November 16–27, weighted CatBoost beat always-down by 23.53 basis points per day. Removing November 23 reverses that ranking. On that one day it predicted all 50 stocks up. This is why we checked exposure alongside score and later modeled relative strength separately.

## Findings by project session

The four entries below correspond to prior local project threads, identified by their start date. A thread could span weeks. The experiment files supply the numbers. The dates in the score tables are trading dates.

| Thread opened in 2026 | Question and result | Evidence |
|---|---|---|
| Nov 7 | Could a weighted classifier beat the simple rules? Logistic led selection at 10.74 bps but fell to −5.05 in June–August. The template needed 950 fallback predictions. | [Phase 1](01-early.md) |
| Nov 14, main | Would a delayed input, more tuning or a sequence model help? None of 16 delayed configurations beat the stock mean. With fresh inputs HMM–LSTM scored 99.25 bps in practice week but only 9.42 over the wider window, behind rolling mean at 21.79. | [Tuning](01-early.md) · [Daily refits](02-practice.md) |
| Nov 14, delayed-data run | How should we handle a 77-day gap? The stock mean led selection at 5.48 bps. CatBoost led the later diagnostic. This thread produced the same delayed experiment discussed in the main thread. Count it once. | [Delayed comparison](01-early.md) |
| Nov 20, continued into December | Did the hybrid survive the next week? It fell to −107.88 bps. The later CatBoost candidate predicted 28 up for December 7. November results influenced that choice, limiting the evidence for generalization. | [Weekly swings](02-practice.md) · [December candidates](03-components.md) |

The saved runs also cover global features, a nine-setting adjustment grid, tree and neural blends, and CatBoost ablations. [Component results](03-components.md) explain which changes helped and which outputs are missing. The [team comparison](04-team.md) connects these experiments to the December 26 upload. No shared development order is assumed.

## Working with the tables

- [Local daily scores](tables/local_daily.csv) contains 19,258 method-date rows across 14 runs. Filter by run before averaging. The same dates recur in practice, monthly, weekly and combined reports. Blank fields were unavailable in the daily source. To reproduce a pooled score when counts vary, weight daily means by stock count.
- [Aggregate tables](tables/) retain the original run and filename separated by two underscores. Phase 1 has fold results, Phase 2 has prepared files, and the component audit has partial raw outputs. Those three directories have no separate daily score series here.
- [Team models](tables/team_models.csv) preserves the original Chinese descriptions, both Model 10 variants, the selector and the submission row. [Team daily scores](tables/team_daily_pct.csv) use percent. [Matched days](tables/matched_days_bps.csv) use basis points. One percentage point equals 100 bps. Sum daily percentages for the dossier convention. Use daily means for comparisons across unequal windows.
- [Source inventory](tables/artifacts.csv) indexes 152 original files by project-relative path, bytes and SHA-256. Paths beginning with `artifacts/` and local training scripts refer to the directory containing the clone. Raw market files, individual predictions, weights, private conversations and account details stay out of this folder.

Run `python3 build.py` from this directory in the original layout to rebuild the CSVs using Python 3.10+ and the standard library. The script expects the dossier format at commit `af97f27`. It reads existing results and does not retrain models. The narrative reviews are maintained separately.
