# Validation and robustness

Scripts: `scripts/compare_models.py`, `scripts/ensemble_search.py`, `scripts/adversarial_validation.py`,
`scripts/compare_submissions.py`. Statistics: `src/evaluation.py`.

## 1. Leaks

Two leaks inflated the cross-validation (CV) scores of the first versions. Both came from a step fitted on the results
of the validation rows:

| Leak | Fixed | Effect |
|---|---|---|
| Feature selection done once on the whole train set | 30 January 2026 | not measured on its own |
| `PRED_GOAL_DIFF` computed before the split: the regressor behind the feature of a train row had seen the goal difference of validation rows | in the final pipeline since December 2026 (in the ensemble since October) | about 0.002 of accuracy (CatBoost: 0.4935 with the leak, 0.4918 without) |

Everything fitted now lives in one scikit-learn `Pipeline`, refitted in each fold. `tests/test_leakage.py` scrambles the
goal differences of the validation rows and checks that no feature of the fold moves.

Targets were also matched to features by row position. They are now joined on the match ID, which changes nothing on
the current files and fails loudly on a reordered one.

## 2. How precise is a score?

- **One score.** On *n* matches, an accuracy *a* has a standard error of √(a(1−a)/n): **0.0031** on the 25,368 test
  matches and **0.0045** on the 12,303 train matches.
- **Two scores on the same matches.** The error of the gap is smaller, because matches predicted alike cancel out. It
  depends on how often the two models disagree. The best and the worst online scores (0.4913 and 0.4873) differ
  significantly if they disagree on fewer than 10.6 % of the matches. The first version of this page called all the
  submissions "statistically indistinguishable" from the ±0.003 alone, which does not follow.
  `python scripts/compare_submissions.py A.csv=0.4913 B.csv=0.4873` settles it from the submission files, which are not
  versioned.
- **Two models in CV.** `compare_models.py` compares them fold by fold on the same splits, with the correction of
  Nadeau & Bengio (2003): the folds share train rows, so a plain t-test is over-confident.

## 3. Something simple to beat

BASELINES

## 4. Ensemble chosen by nested cross-validation

A library of 16 models (CatBoost, LightGBM and XGBoost with 100 to 1,350 features and several seeds, logistic
regressions, an ordinal model of the goal difference, TabICL) is combined by greedy selection (Caruana et al.) on the
log-loss. Choosing the weights on the data that scores them overstates the gain, so they are chosen on 4 folds and
scored on the fifth:

| Leak-free, nested CV (October 2026) | Accuracy |
|---|---|
| CatBoost, 250 features | 0.4918 |
| Greedy ensemble | 0.4945 (+0.0027, better on 4 folds out of 5) |

Online: 0.4873. The gain does not transfer.

## 5. Train and test differ

A LightGBM trained to tell train matches from test matches reaches an **AUC of 0.98** (0.5 would mean the same
distribution). Half of the features have a Kolmogorov-Smirnov distance above 0.10 between the two sets. The most shifted
are player statistics, for instance the punches of goalkeepers (0.36).
ADVERSARIAL

So a proxy validation set was built with the 25 % of train matches that look most like the test set:

| Features (October 2026) | Accuracy on the proxy |
|---|---|
| All (top 250) | 0.4945 |
| All but the most shifted (KS < 0.10, top 250) | 0.4971 |
| Teams only (top 250) | 0.4990 |

The standard error is 0.009 on these 3,076 matches: **the proxy cannot rank these variants**, and the online scores did
not follow it (teams only: 0.4888, full stack: 0.4913).

## Conclusion

- CV does not predict the online score, because train and test differ. The proxy is too small to replace it.
- At this level a variant has to be judged by a paired test, not by the third decimal of a score.
- The stack stays the submission because it has the best online score, not because it is shown to be better. Sending more
  variants would only fit the leaderboard.
