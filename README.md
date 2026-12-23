# Football Match Prediction

[![tests](https://github.com/louisrodembourg/qrt-football-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/louisrodembourg/qrt-football-prediction/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11+-blue)

Predicting the outcome of a football match (`HOME_WINS` / `DRAW` / `AWAY_WINS`) from aggregated team and player
statistics, for the **QRT data challenge** "Football: who will win?". Metric: accuracy.

**What this project shows: how to know whether a model is really better.** 25,368 matches to predict, three outcomes,
a lot of luck: two good models differ by less than one point. The work went into leak-free validation, honest baselines
and paired tests.

<img src="docs/presentation.webp" alt="30-second presentation: the home-win baseline, a logistic regression against 2,790 features, four online scores with their error bars and the validation work" width="960">

<sub>The project in 30 seconds. Every number is in the tables below.</sub>

## Results

| Leak-free cross-validation, 12,303 matches | Accuracy | Log-loss |
|---|---|---|
| Always "home win" | 0.4353 | 1.0742 |
| Logistic regression, team features | **0.4936** | 1.0190 |
| CatBoost pipeline, team features | 0.4932 | 1.0187 |
| LightGBM, all 2,790 features | 0.4952 | 1.0151 |

<sub>Accuracy standard error: 0.0045. First two rows: 3 x 5 folds; last two: 1 x 5, compared on the same folds in
[experiments](experiments/README.md#pipeline).</sub>

- **Always predicting a home win already scores 43.5 %.** Read every score below against it.
- **A logistic regression on the team statistics reaches 49.4 % in cross-validation**, next to a tuned CatBoost on the
  same matches (paired gap −0.07 point, p = 0.75) and to the historical scores of the full stack (49.4 to 49.6 %, other
  runs). Most of the signal is simple.
- **The best online score is 0.4913** (± 0.0031, one standard error), with a stack of LightGBM, XGBoost and CatBoost.
  The last submission is 0.0040 below. Whether that gap is real needs a paired test on the submission files
  ([why](docs/validation.md#2-how-precise-is-a-score)).

| Submission | Local score | Online score |
|---|---|---|
| **Stack of three boosted trees, about 2,800 features** (final) | 0.4935 – 0.4956 ¹ | **0.4913** |
| CatBoost, team features only | 0.4990 ² | 0.4888 |
| 50 % TabICL + 50 % CatBoost | 0.4947 ¹ | 0.4880 |
| Greedy ensemble (CatBoost + TabICL + logistic regression) | 0.4957 (nested CV) | 0.4873 |

<sub>¹ Slightly optimistic: a feature was still computed before the split ([details](docs/validation.md#1-leaks)).
² Proxy set of the 3,076 train matches closest to the test set, standard error 0.009.
Online scores are those shown by the challenge website; submissions are not versioned.</sub>

## What I learned

1. **A leak hides in the feature, not in the model.** Two steps were fitted before the cross-validation split. Everything
   fitted now sits in one pipeline, and a test scrambles the validation targets to prove nothing moves.
2. **Local scores do not carry over to the test set.** A classifier tells train matches from test matches with an AUC of
   0.98: the two sets do not follow the same distribution.
3. **A pre-trained model with no tuning (TabICL) matches tuned boosted trees**, at 189 s per fold instead of 6 s.
4. **Silent errors cost features.** A bare `except: pass` had hidden 60 columns that were never created, and the
   attacker-versus-goalkeeper duels looked for a position that does not exist in the files. Fixed, tested, then measured:
   no significant gain
   ([+0.2 point at best, p = 0.27](experiments/README.md#features)).

Details: [pipeline](docs/gbdt_pipeline.md) · [validation](docs/validation.md) ·
[TabICL](docs/tabular_foundation_model.md) · [every experiment](experiments/README.md)

## Usage

```bash
uv sync                     # Python 3.11+; add --extra tabicl for the foundation model
uv run pytest               # synthetic data, no download

uv run python scripts/compare_models.py --name baselines --models logreg@team   # against "home win"
uv run python scripts/compare_models.py --name pipeline --repeats 1 --reference logreg@team --models cat@team
uv run python scripts/run_pipeline.py --model stack --config submitted --submit              # final pipeline
uv run python scripts/benchmark_tabular_fm.py --device cpu                                   # TabICL vs CatBoost
uv run python scripts/ensemble_search.py --submit                                            # nested-CV ensemble
uv run python scripts/adversarial_validation.py                                              # train/test shift
```

The QRT files go in `data/` (not versioned, not redistributed). On a machine that is already busy, `N_JOBS=1` is much
faster than the default.

## Structure

```
src/          data.py (loading, joins) · features.py · models.py (leak-free pipelines) · evaluation.py (paired tests)
scripts/      run_pipeline · compare_models · ensemble_search · adversarial_validation · benchmark_tabular_fm
tests/        leakage, features, statistics, end-to-end runs on synthetic data
experiments/  comparisons, logs and one JSON per run, with a generated table
docs/         one page per topic
archive/      earlier exploration, not maintained
```
