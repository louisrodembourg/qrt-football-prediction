# A tabular foundation model (TabICL)

Script: `scripts/benchmark_tabular_fm.py`. Log of the October 2026 run: `experiments/logs/tabfm_full.log`.

## Why a tabular model and not a time-series one

Time-series foundation models (Chronos-2, TimesFM...) extend an ordered history. Here each match is a snapshot of
aggregated statistics, with neither date nor team name in the test set: there is no series to extend.
The equivalent for such data is a **tabular foundation model**. [TabICL](https://github.com/soda-inria/tabicl) is a
transformer pre-trained on synthetic tables. It takes the train set as context and predicts in one pass (*in-context
learning*), with no training and no tuning.

## Protocol

Same features, same goal-difference feature, same 5 folds and same in-fold LightGBM ranking for both models.
CatBoost gets the 250 best features, TabICL the 100 best of the same ranking (its memory grows with rows x columns).

## Results (October 2026, 5 folds)

| Model | Accuracy | Log-loss |
|---|---|---|
| CatBoost | 0.4935 | 1.0167 |
| TabICL | **0.4952** | 1.0165 |
| 50/50 blend | 0.4947 | **1.0149** |

These scores predate the leak-free goal-difference feature, for both models alike; the script now computes it in each
fold, and the table has not been run again since.

- **Without any tuning, TabICL matches CatBoost.** The gap of 0.0017 is a third of the standard error of one accuracy
  on 12,303 matches (0.0045).
- **The blend adds little to the accuracy.** Its log-loss is the best of the three, by 0.0016.

The 50/50 blend scored **0.4880** online.

## Practical notes (Mac M-series, 18 GB)

- On MPS, TabICL overestimates the free memory, shared with the system: swap or out-of-memory errors. CPU inference
  takes about 3 minutes per fold with a peak of about 10 GB.
- `torch` must be imported before LightGBM and CatBoost, otherwise their two OpenMP runtimes deadlock on macOS.
- The 25,368 test matches are predicted in chunks of 2,500 rows. It took 8.3 hours on CPU, against 6 seconds for
  CatBoost (`experiments/logs/tabfm_submit.log`): this is the real cost of the method.
