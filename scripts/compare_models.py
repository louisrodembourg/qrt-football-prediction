"""Compare models against a reference on the same repeated folds, with a test that knows the folds overlap.

    python scripts/compare_models.py --name baselines --models logreg@team cat@team
    python scripts/compare_models.py --name features --reference screen@fixed --models screen@matchups

A model is NAME[:CONFIG][@FEATURES], e.g. `stack`, `cat:submitted`, `screen@matchups`; `@team` ignores the
player files. The scores of every fold go to experiments/comparisons/<name>.json. Running the same name again
adds the missing models and reprints the table.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import DATA_DIR, ROOT, load_data, prepare_matrices
from src.evaluation import corrected_paired_test, cross_validate
from src.models import build_model


def load_matrices(features, data_dir):
    raw = load_data(data_dir, players=features != "team", test=False)
    return prepare_matrices(raw, "fixed" if features == "team" else features)[:3]


def _p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def table(record):
    """Markdown table of the mean scores and of the paired gaps against the reference model."""
    reference = record["reference"]
    results = {spec: pd.DataFrame(folds) for spec, folds in record["results"].items()}
    lines = [f"{record['n_matches']} matches, {record['repeats']} x {record['folds']}-fold cross-validation, "
             f"gaps against `{reference}`", "",
             "| Model | Accuracy | Log-loss | Accuracy gap ± SE | p | Log-loss gap ± SE | p |",
             "|---|---|---|---|---|---|---|"]
    for spec, folds in results.items():
        cells = []
        for metric in ("accuracy", "log_loss"):
            gap, se, p = corrected_paired_test(folds[metric] - results[reference][metric], 1 / record["folds"])
            cells += ["—", "—"] if spec == reference else [f"{gap:+.4f} ± {se:.4f}", _p(p)]
        lines.append(f"| {spec} | {folds['accuracy'].mean():.4f} | {folds['log_loss'].mean():.4f} "
                     f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def save(record, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument("--reference", default="majority@team")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "comparisons")
    args = parser.parse_args()

    path = args.output / f"{args.name}.json"
    record = {"folds": args.folds, "repeats": args.repeats, "n_matches": None, "results": {}}
    if path.exists():
        record = json.loads(path.read_text())
        if (record["folds"], record["repeats"]) != (args.folds, args.repeats):
            sys.exit(f"{path} holds {record['repeats']} x {record['folds']} folds: use another --name")

    record["reference"] = args.reference
    # Grouped by feature set: only one matrix in memory at a time
    todo = [s for s in dict.fromkeys([args.reference, *args.models]) if s not in record["results"]]
    for features in dict.fromkeys(s.partition("@")[2] or "submitted" for s in todo):
        X, y, goal_diff = load_matrices(features, args.data)
        for spec in [s for s in todo if (s.partition("@")[2] or "submitted") == features]:
            name, _, config = spec.partition("@")[0].partition(":")
            model = build_model(name, goal_diff, config or "regularised")
            folds = cross_validate(model, X, y, args.folds, args.repeats,
                                   on_fold=lambda r, spec=spec: print(f"  {spec} {r}", flush=True))
            record["results"][spec] = folds.to_dict("records")
            record["n_matches"] = len(y)
            save(record, path)
    save(record, path)
    print(table(record))


if __name__ == "__main__":
    main()
