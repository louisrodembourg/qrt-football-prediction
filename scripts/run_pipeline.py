"""Cross-validate one model, then fit it on the full train set and write a submission.

    python scripts/run_pipeline.py --model stack                       # CV score only
    python scripts/run_pipeline.py --model stack --config submitted --submit
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import DATA_DIR, load_data, prepare_matrices
from src.evaluation import accuracy_se, cross_validate
from src.features import FEATURE_SETS
from src.models import CONFIGS, MODELS, build_model
from src.utils import make_submission, save_experiment


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="stack")
    parser.add_argument("--config", choices=CONFIGS, default="regularised",
                        help="'submitted' = hyperparameters and feature count of the 0.4913 submission")
    parser.add_argument("--features", choices=FEATURE_SETS, default="submitted")
    parser.add_argument("--team-only", action="store_true", help="ignore the player files")
    parser.add_argument("--submit", action="store_true", help="fit on the full train set and predict the test set")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    X, y, goal_diff, X_test, test_ids = prepare_matrices(
        load_data(args.data, players=not args.team_only, test=args.submit), args.features)
    print(f"{X.shape[0]} matches, {X.shape[1]} features")

    model = build_model(args.model, goal_diff, args.config)
    start = time.time()
    folds = cross_validate(model, X, y, on_fold=lambda r: print(
        f"  fold {r['fold'] + 1}: accuracy {r['accuracy']:.4f}  log-loss {r['log_loss']:.4f}", flush=True))
    score = folds["accuracy"].mean()
    print(f"{args.model} ({args.config}): accuracy {score:.4f} (standard error {accuracy_se(score, len(y)):.4f}), "
          f"log-loss {folds['log_loss'].mean():.4f}, {time.time() - start:.0f}s")

    submission = make_submission(test_ids, model.fit(X, y).predict_proba(X_test)) if args.submit else None
    params = {"model": args.model, "config": args.config, "features": args.features, "team_only": args.team_only,
              "folds": folds["accuracy"].tolist(),
              "log_loss": folds["log_loss"].mean(), **CONFIGS[args.config]}
    save_experiment(score, params, f"{args.model}, {args.config}, leak-free CV", submission)


if __name__ == "__main__":
    main()
