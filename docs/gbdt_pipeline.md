# The gradient boosting pipeline

Features: `src/features.py`. Models: `src/models.py`. Command: `scripts/run_pipeline.py`.

## Data

One row is one match. Team and player statistics come already aggregated (season and last 5 matches; sum, average,
standard deviation) and rescaled, with no date and, in the test set, no team name. The number of players varies from
match to match: they have to be summarised into a fixed number of columns.

## 1. Features

- **Players by position:** mean and sum of each statistic for the goalkeeper, defenders, midfielders and attackers.
- **Home minus away** for every team statistic, and the home / away ratio of the main ones.
- **Efficiencies:** conversion (goals / shots), shot accuracy, share of dangerous attacks... They separate quality
  from volume.
- **Momentum:** average of the last 5 matches minus average of the season.

2,790 columns remain on the train set after removing those correlated above 0.95 with an earlier one.

### What the first version silently missed

Three gaps were found while writing the tests. They are why `--features` has several values:

| Gap | Cause | Feature set that fills it |
|---|---|---|
| 60 efficiency columns over the season never existed | the loop met `TEAM_SUCCESSFUL_PASSES_PERCENTAGE`, looked for a `TEAM_PASSES_PERCENTAGE` that does not exist, and a bare `except: pass` hid the error and skipped every remaining scope | `fixed` |
| The attackers-versus-goalkeeper duels, and any home-minus-away for players, never existed | the code looked for the position `FORWARD` (the files say `attacker`) and for column names ending in `_HOME` (player columns start with `P_HOME`) | `matchups` |
| 18 % of the player rows were ignored | they have statistics but no position, and `groupby` drops missing keys | `everyone` |

The published scores were obtained without these columns. `submitted` still reproduces them exactly, and the new sets
are compared with it below rather than assumed to be better.

Measured with one LightGBM on the same five folds ([paired table](../experiments/README.md#features)): filling the first
gap changes nothing (+0.0002), adding the duels gives +0.0020 of accuracy, p = 0.27. Neither gain is established.
`everyone` and `missing` (absent statistics kept as missing) are implemented and tested, not measured.

## 2. Selection inside the fold

A small LightGBM ranks the features by gain and the best ones are kept. The ranking looks at the results, so it is
refitted on the train rows of each fold. Until January it was done once on the whole train set, which inflated the
cross-validation score.

## 3. Goal-difference feature

The challenge also gives the goal difference of the train matches. A CatBoost regressor predicts it and the prediction,
`PRED_GOAL_DIFF`, becomes a feature. It is a target in disguise, so `GoalDiffFeature` handles it as one: out-of-fold
predictions for the rows it is fitted on, a separate fit for new rows, everything inside the cross-validation fold.
`tests/test_leakage.py` scrambles the goal differences of the validation rows and checks that no feature moves.

## 4. Models

`stack` combines LightGBM, XGBoost and CatBoost with a logistic regression. Two configurations are kept:

- **`submitted`**: 1,350 features and the hyperparameters found with Optuna. This is the pipeline of the 0.4913 online
  score (commit `4eebc09`).
- **`regularised`**: 250 features, shallower trees and stronger penalties, used by the October 2026 benchmarks.
