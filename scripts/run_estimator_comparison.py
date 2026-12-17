"""All six estimators on planted classes, where the answer is known.

``run_recovery.py`` sweeps the full grid with two estimators. This runs the
whole set on one slice of it -- ten features, 25 per class, the configuration
closest to the real-data problem -- so that the planted comparison and the
real-data comparison in ``run_robustness.py`` are like for like.

The question it settles: when unsupervised recovery fails, is that because
the classes are too close, or because Lloyd's algorithm assumes spherical
clusters of equal size? A Gaussian mixture with full covariances is free of
that assumption and a Ward hierarchy reaches a similar objective by another
route. If the mixture recovers structure k-means misses on planted data but
not on real data, the shape assumption was binding in one case and not the
other, and that is worth knowing before concluding anything about sectors.

Writes results/estimator_comparison.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pattern.classify import GaussianBayes, KNearestNeighbours  # noqa: E402
from pattern.cluster import gmm_clusters, kmeans, ward_clusters  # noqa: E402
from pattern.simulate import draw_planted  # noqa: E402
from pattern.validate import adjusted_rand_index, balanced_accuracy  # noqa: E402

SEPARATIONS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
P = 10
N_PER_CLASS = 25
N_CLASSES = 3
N_REPLICATIONS = 60
N_TEST = 900


def main() -> None:
    rows = []
    for sep in SEPARATIONS:
        for rep in range(N_REPLICATIONS):
            seed = abs(hash((round(sep, 3), rep))) % (2**31)
            n_test = N_TEST // N_CLASSES
            pooled = draw_planted(
                N_PER_CLASS + n_test, k=N_CLASSES, p=P, separation=sep, seed=seed
            )
            tr = np.zeros(pooled.y.size, dtype=bool)
            for c in range(N_CLASSES):
                tr[np.flatnonzero(pooled.y == c)[:N_PER_CLASS]] = True
            Xtr, ytr = pooled.X[tr], pooled.y[tr]
            Xte, yte = pooled.X[~tr], pooled.y[~tr]

            sup = {
                "bayes_pooled": GaussianBayes(shared_covariance=True, shrinkage=0.10),
                "bayes_per_class": GaussianBayes(shared_covariance=False, shrinkage=0.10),
                "knn5_euclidean": KNearestNeighbours(k=5, metric="euclidean"),
                "knn5_mahalanobis": KNearestNeighbours(k=5, metric="mahalanobis", shrinkage=0.10),
            }
            for tag, model in sup.items():
                pred = model.fit(Xtr, ytr).predict(Xte)
                rows.append({
                    "separation": sep, "replication": rep, "estimator": tag,
                    "kind": "supervised", "score": balanced_accuracy(yte, pred),
                })

            uns = {
                "kmeans": kmeans(Xtr, N_CLASSES, seed=seed, n_init=10).labels,
                "ward": ward_clusters(Xtr, N_CLASSES),
                "gmm_full": gmm_clusters(Xtr, N_CLASSES, seed=seed, n_init=10),
            }
            for tag, assign in uns.items():
                rows.append({
                    "separation": sep, "replication": rep, "estimator": tag,
                    "kind": "unsupervised", "score": adjusted_rand_index(assign, ytr),
                })
        print(f"  separation {sep} done", flush=True)

    raw = pd.DataFrame(rows)
    summary = (
        raw.groupby(["kind", "estimator", "separation"], as_index=False)
        .score.median()
    )
    summary.to_csv(ROOT / "results" / "estimator_comparison.csv", index=False)
    print(f"\nwrote {len(raw)} rows -> results/estimator_comparison.csv")


if __name__ == "__main__":
    main()
