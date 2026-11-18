# Football Match Prediction

Predicting the outcome of a football match (`HOME_WINS` / `DRAW` / `AWAY_WINS`) from
aggregated team and player statistics, for the **QRT Data Challenge** "Football: who will
win?".

The approach is **data-centric**: the effort goes into features and validation rigour,
not model complexity.

## Results

| Method | Validation | Online score |
|---|---|---|
| **Stacking LightGBM + XGBoost + CatBoost** (final submission) | 0.4935 – 0.4956 (CV) | **0.4913** |
| CatBoost on team features only (robust to the shift) | 0.4990 (proxy validation) | 0.4888 |
| 50 % TabICL + 50 % CatBoost blend | 0.4947 (CV) | 0.4880 |
| Greedy ensemble (CatBoost + TabICL + LogReg) | 0.4957 (nested CV) | 0.4873 |
| TabICL alone (tabular foundation model) | 0.4952 (CV) | — |

Metric: accuracy. The problem is very noisy: 0.49–0.50 is the top of the leaderboard.

**Conclusion.** All online scores fall within 0.004, which is the size of the leaderboard's
own uncertainty (±0.003 on 25,000 matches). The variants are statistically equivalent. I
kept the stacking as the final submission and stopped optimising against the leaderboard
so as not to overfit it.

## Methods

1. **GBDT pipeline:** domain feature engineering (about 2,800 variables), feature selection
   inside each fold, an auxiliary "predicted goal difference" feature, and a stack of
   boosters.
   → [docs/methodology_fr.md](docs/methodology_fr.md)
2. **Tabular foundation model (TabICL):** a pre-trained transformer that predicts through
   in-context learning, with no training or tuning, compared with the GBDT on the same folds.
   → [docs/tabular_foundation_model.md](docs/tabular_foundation_model.md)
3. **Validation and robustness:** a leak found and fixed, an ensemble validated with nested
   CV, and a diagnosis of the train/test shift.
   → [docs/validation_robustesse.md](docs/validation_robustesse.md)

*The detailed write-ups in `docs/` are in French.*

**Key findings**
- A pre-trained model with no tuning matches the optimised pipeline, and the two agree on
  92 % of predictions: the ceiling comes from the data, not the model.
- Train and test follow different distributions: a classifier tells them apart with an AUC
  of 0.98. This is why cross-validation gains do not carry over to the online score.

## Usage

```bash
pip install -r requirements.txt

python scripts/run_pipeline.py --model stack               # GBDT pipeline -> submission/
python scripts/test_tabular_fm.py --device cpu             # TabICL vs CatBoost benchmark (CV)
python scripts/ensemble_search.py --leakfree --submit      # greedy ensemble, nested CV
python scripts/adversarial_validation.py                   # train/test shift + proxy validation
```

The QRT data goes in `data/` (not versioned).

## Structure

```
src/          data.py (loading) · features.py (feature engineering) · utils.py (run logging)
scripts/      run_pipeline.py · test_tabular_fm.py · ensemble_search.py · adversarial_validation.py
              optimize_*.py (Optuna: features, hyperparameters, thresholds)
docs/         one write-up per method
experiments/  JSON config, score and logs for every run
```
