"""Part A: what is recoverable when the classes are known.

The recovery criterion is fixed here, before any result is seen, and is not
moved afterwards:

    recovered  <=>  ARI >= 0.50  AND  balanced accuracy >= 0.70

Both are lenient. A configuration that fails them has not been classified
imprecisely; its categories have not been recovered.

Three questions, one sweep:

1. How much separation does a Bayes rule need before it reaches its floor,
   and how much does estimating the covariance from a small class cost?
2. Does unsupervised k-means find the same structure the supervised rule
   does, at the same separation?
3. What does the Gaussian assumption cost when it is wrong? The same
   configuration is drawn from a multivariate t and nothing else changes.

Writes results/recovery_raw.csv and results/recovery_verdicts.csv.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pattern.classify import GaussianBayes  # noqa: E402
from pattern.cluster import kmeans  # noqa: E402
from pattern.simulate import (  # noqa: E402
    bayes_error_two_class,
    draw_planted,
    heavy_tailed_planted,
)
from pattern.validate import adjusted_rand_index, balanced_accuracy  # noqa: E402

# ----------------------------------------------------------------------
# Pre-declared criterion. Do not move.
# ----------------------------------------------------------------------
ARI_THRESHOLD = 0.50
BALANCED_ACCURACY_THRESHOLD = 0.70

SEPARATIONS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
DIMENSIONS = (2, 5, 10, 20)
CLASS_SIZES = (10, 25, 50, 200)
N_CLASSES = 3
N_REPLICATIONS = 100
N_TEST = 2000
KMEANS_INIT = 8


def _one_replication(sep: float, p: int, n: int, rep: int, heavy: bool) -> dict:
    seed = abs(hash((round(sep, 3), p, n, rep, heavy))) % (2**31)

    draw = heavy_tailed_planted if heavy else draw_planted

    # Train and test must come from the SAME configuration. The seed sets the
    # class means, the covariance and the rotation as well as the noise, so
    # two calls with different seeds are two different problems. Draw once
    # with enough points for both and split per class.
    n_test = max(N_TEST // N_CLASSES, 2)
    pooled = draw(n + n_test, k=N_CLASSES, p=p, separation=sep, seed=seed)

    tr_mask = np.zeros(pooled.y.size, dtype=bool)
    for c in range(N_CLASSES):
        idx = np.flatnonzero(pooled.y == c)
        tr_mask[idx[:n]] = True

    train_X, train_y = pooled.X[tr_mask], pooled.y[tr_mask]
    test_X, test_y = pooled.X[~tr_mask], pooled.y[~tr_mask]

    row: dict[str, float | int | str | bool] = {
        "separation": sep,
        "p": p,
        "n_per_class": n,
        "replication": rep,
        "distribution": "t4" if heavy else "gaussian",
    }

    for tag, shared in (("qda", False), ("lda", True)):
        try:
            model = GaussianBayes(shared_covariance=shared, shrinkage=0.10)
            model.fit(train_X, train_y)
            pred = model.predict(test_X)
            row[f"{tag}_balanced"] = balanced_accuracy(test_y, pred)
            row[f"{tag}_error"] = float((pred != test_y).mean())
        except np.linalg.LinAlgError:
            row[f"{tag}_balanced"] = np.nan
            row[f"{tag}_error"] = np.nan

    km = kmeans(train_X, N_CLASSES, seed=seed, n_init=KMEANS_INIT)
    row["kmeans_ari"] = adjusted_rand_index(km.labels, train_y)
    row["kmeans_dispersion"] = km.dispersion
    row["bayes_floor_2class"] = bayes_error_two_class(sep)
    return row


def main() -> None:
    rows: list[dict] = []
    grid = list(product(SEPARATIONS, DIMENSIONS, CLASS_SIZES))

    for i, (sep, p, n) in enumerate(grid, 1):
        if p < N_CLASSES - 1:
            continue
        for rep in range(N_REPLICATIONS):
            rows.append(_one_replication(sep, p, n, rep, heavy=False))
        print(f"  [{i}/{len(grid)}] gaussian sep={sep} p={p} n={n}", flush=True)

    # Heavy-tailed comparison on a focused slice: the dimension and class size
    # closest to the real-data problem.
    for sep in SEPARATIONS:
        for rep in range(N_REPLICATIONS):
            rows.append(_one_replication(sep, 10, 25, rep, heavy=True))
    print("  heavy-tailed slice done", flush=True)

    raw = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    raw.to_csv(out / "recovery_raw.csv", index=False)

    grouped = (
        raw.groupby(["distribution", "separation", "p", "n_per_class"], as_index=False)
        .agg(
            qda_balanced=("qda_balanced", "median"),
            lda_balanced=("lda_balanced", "median"),
            qda_error=("qda_error", "median"),
            lda_error=("lda_error", "median"),
            kmeans_ari=("kmeans_ari", "median"),
            bayes_floor=("bayes_floor_2class", "first"),
        )
    )
    grouped["bayes_recovered"] = grouped["lda_balanced"] >= BALANCED_ACCURACY_THRESHOLD
    grouped["kmeans_recovered"] = grouped["kmeans_ari"] >= ARI_THRESHOLD
    grouped.to_csv(out / "recovery_verdicts.csv", index=False)

    print(f"\nwrote {len(raw)} replications -> results/recovery_raw.csv")
    print(f"wrote {len(grouped)} cells      -> results/recovery_verdicts.csv")


if __name__ == "__main__":
    main()
