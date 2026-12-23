"""How different are two submissions, and is their online gap larger than chance?

    python scripts/compare_submissions.py A.csv=0.4913 B.csv=0.4888

Both files are scored on the same matches, so the error of the gap depends on how often they disagree,
not on the ±0.003 of each score. The z printed is a lower bound (see src/evaluation.py).
"""

import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import CLASSES
from src.evaluation import accuracy_se, paired_gap_se


def main(arguments):
    predictions, scores = {}, {}
    for argument in arguments:
        path, _, score = argument.rpartition("=")
        predictions[path] = pd.read_csv(path).set_index("ID")[CLASSES].idxmax(axis=1)
        scores[path] = float(score)
    for path, score in scores.items():
        print(f"{path}: {score:.4f} ± {accuracy_se(score, len(predictions[path])):.4f}")
    for a, b in itertools.combinations(predictions, 2):
        disagreement = (predictions[a] != predictions[b].reindex(predictions[a].index)).mean()
        gap = scores[a] - scores[b]
        se = paired_gap_se(disagreement, gap, len(predictions[a]))
        z = f"{abs(gap) / se:.2f}" if se else "undefined (identical files)"
        print(f"{Path(a).name} vs {Path(b).name}: "
              f"disagree on {disagreement:.1%}, gap {gap:+.4f} ± {se:.4f}, |z| >= {z}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or any("=" not in a for a in sys.argv[1:]):
        sys.exit(__doc__)
    main(sys.argv[1:])
