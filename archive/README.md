# Archive

Exploration scripts from December 2025 to February 2026, kept as they were for reference and not maintained: they
need `uv sync --extra archive` and pandas 2 (`Series.replace` no longer converts text to integers in pandas 3). Each
carries its own copy of the data preparation, with the leaks fixed since in `src/`: do not trust the scores they print.

| Script | What it was for | Outcome |
|---|---|---|
| `optimize_hyperparameters.py` | Optuna search per booster | gave the "submitted" configuration of `src/models.py` |
| `optimize_feature_count.py` | number of features kept by the selector | 1350, in the submitted configuration |
| `optimize_features.py` | tuning the selector itself | dropped: it overfitted |
| `optimize_thresholds.py` | class weights to predict more draws | dropped: tuned and scored on the same predictions |
| `diagnose_learning_curve.py` | bias / variance diagnosis | used with the "regularised" configuration |
| `player_clustering_analysis.py` | player roles from k-means | dropped after the online score |
| `train_transformer.py` | small transformer from scratch | dropped after the online score |
| `delta_tree_eval.py`, `feature_lab.py`, `feature_test.py` | A/B tests of home-minus-away features | import a `football.py` that is not in the repository: they do not run |
| `mlp.py`, `pytorch_mlp.py`, `test_max_mlp.py` | neural networks | below the boosted trees, dropped; same missing import |

`img/`: plots of `diagnose_learning_curve.py` and `optimize_feature_count.py`.
