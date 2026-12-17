"""Robustness: is the null result a property of the data, the labels, or the
estimators?

Three objections can be raised against the headline finding in
``run_sectors.py``, and each is answered by varying one thing.

**The labels.** The sector grouping is coarse and was not designed for this.
Mega-cap technology against semiconductors is the clearest problem: NVDA and
AVGO are semiconductor companies in a different bucket. And a three-member
"other" class cannot be learned, yet contributes a hard zero to one eighth of
a balanced accuracy. Three groupings are therefore reported: all eight classes,
the same without the three-member class, and mega-cap technology merged into
semiconductors.

**The estimators.** A Gaussian Bayes rule and Lloyd's algorithm are two
estimators, not a census. Four more are run. k-nearest neighbours assumes
nothing about the class densities, so it answers whether the false Gaussian
assumption was what stood in the way; running it under both Euclidean and
Mahalanobis geometry separates the distributional assumption from the metric.
A Gaussian mixture with full covariances allows elliptical components, which
k-means cannot; Ward linkage reaches a similar objective by a different route
and so controls for Lloyd's algorithm itself.

**The features.** Ten were chosen rather than derived. Leave-one-feature-out
says which carry the signal and whether any single choice is load-bearing.

Writes results/robustness.csv and results/feature_loo.csv.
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
from pattern.data import (  # noqa: E402
    FEATURE_NAMES,
    build_features,
    load_panel,
    remove_leading_component,
    sector_labels,
)
from pattern.validate import (  # noqa: E402
    adjusted_rand_index,
    leave_one_out_accuracy,
    permutation_null,
)

PANEL = ROOT / "data" / "close_wide.csv"
SHRINKAGE = 0.20
N_PERM_SUPERVISED = 200
N_PERM_UNSUPERVISED = 2000
SEED = 20261217


def standardise(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)


def regroup(labels: np.ndarray, names: tuple[str, ...], scheme: str):
    """Return (labels, label_names, keep_mask) under one grouping scheme."""
    keep = np.ones(labels.size, dtype=bool)
    mapped = [names[c] for c in labels]

    if scheme == "all8":
        pass
    elif scheme == "no_small":
        keep = np.array([n != "other" for n in mapped])
    elif scheme == "merged":
        mapped = ["semis" if n == "mega_tech" else n for n in mapped]
        keep = np.array([n != "other" for n in mapped])
    else:
        raise ValueError(scheme)

    kept = [n for n, k in zip(mapped, keep) if k]
    out_names = tuple(sorted(set(kept)))
    index = {n: i for i, n in enumerate(out_names)}
    return np.asarray([index[n] for n in kept], dtype=int), out_names, keep


SUPERVISED = {
    "bayes_pooled": lambda: GaussianBayes(shared_covariance=True, shrinkage=SHRINKAGE),
    "bayes_per_class": lambda: GaussianBayes(shared_covariance=False, shrinkage=SHRINKAGE),
    "knn5_euclidean": lambda: KNearestNeighbours(k=5, metric="euclidean"),
    "knn5_mahalanobis": lambda: KNearestNeighbours(k=5, metric="mahalanobis", shrinkage=SHRINKAGE),
}


def main() -> None:
    out = ROOT / "results"
    panel = load_panel(PANEL)
    rows, floo = [], []

    for variant, returns in (
        ("raw", panel.returns),
        ("residual", remove_leading_component(panel.returns)),
    ):
        X_all, names = build_features(returns)
        X_all = standardise(X_all)
        base_labels, base_names = sector_labels(names)

        for scheme in ("all8", "no_small", "merged"):
            y, label_names, keep = regroup(base_labels, base_names, scheme)
            X = X_all[keep]
            k = len(label_names)
            chance = 1.0 / k

            for tag, factory in SUPERVISED.items():
                bal, plain = leave_one_out_accuracy(factory, X, y)
                null = permutation_null(
                    lambda perm_y, f=factory: leave_one_out_accuracy(f, X, perm_y)[0],
                    y, n_draws=N_PERM_SUPERVISED, seed=SEED,
                )
                rows.append({
                    "variant": variant, "grouping": scheme, "classes": k,
                    "n": int(X.shape[0]), "estimator": tag, "kind": "supervised",
                    "score": bal, "plain_accuracy": plain, "chance": chance,
                    "null_mean": null.null_mean, "p_value": null.p_value, "z": null.z,
                })
                print(f"  {variant:8s} {scheme:9s} {tag:17s} bal={bal:.3f} "
                      f"(chance {chance:.3f}, null {null.null_mean:.3f}, p={null.p_value:.4f})",
                      flush=True)

            unsup = {
                "kmeans": kmeans(X, k, seed=SEED, n_init=50).labels,
                "ward": ward_clusters(X, k),
                "gmm_full": gmm_clusters(X, k, seed=SEED),
            }
            for tag, assign in unsup.items():
                ari = adjusted_rand_index(assign, y)
                null = permutation_null(
                    lambda perm_y, a=assign: adjusted_rand_index(a, perm_y),
                    y, n_draws=N_PERM_UNSUPERVISED, seed=SEED,
                )
                rows.append({
                    "variant": variant, "grouping": scheme, "classes": k,
                    "n": int(X.shape[0]), "estimator": tag, "kind": "unsupervised",
                    "score": ari, "plain_accuracy": np.nan, "chance": 0.0,
                    "null_mean": null.null_mean, "p_value": null.p_value, "z": null.z,
                })
                print(f"  {variant:8s} {scheme:9s} {tag:17s} ARI={ari:.3f} "
                      f"(null {null.null_mean:.3f}, p={null.p_value:.4f})", flush=True)

        # ---- feature sensitivity, on the baseline grouping ----
        y, label_names, keep = regroup(base_labels, base_names, "merged")
        X = X_all[keep]
        full, _ = leave_one_out_accuracy(SUPERVISED["bayes_pooled"], X, y)
        for j, fname in enumerate(FEATURE_NAMES):
            cols = [c for c in range(X.shape[1]) if c != j]
            dropped, _ = leave_one_out_accuracy(SUPERVISED["bayes_pooled"], X[:, cols], y)
            floo.append({
                "variant": variant, "dropped_feature": fname,
                "balanced_accuracy": dropped, "full": full, "delta": dropped - full,
            })

    pd.DataFrame(rows).to_csv(out / "robustness.csv", index=False)
    pd.DataFrame(floo).to_csv(out / "feature_loo.csv", index=False)
    print("\nwrote results/robustness.csv and results/feature_loo.csv")


if __name__ == "__main__":
    main()
