"""Unsupervised recovery of structure by minimising within-cluster dispersion.

    min_{m_k}  sum_k sum_{x in C_k}  ||x - m_k||^2

Lloyd's algorithm with k-means++ seeding, written out so the objective in the
paper is the objective in the code. The important property for this study is
the one that makes k-means dangerous rather than the one that makes it
useful: **it always returns k clusters**. Run on isotropic noise with no class
structure at all it will partition the noise, report a finite dispersion, and
give a silhouette that looks like a result.

Everything a cluster solution claims therefore has to be stated against a null
in which no clusters exist. :mod:`pattern.validate` builds those nulls; this
module only finds partitions and measures their dispersion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "KMeansResult", "kmeans", "within_cluster_dispersion", "gap_statistic",
    "ward_clusters", "gmm_clusters",
]


@dataclass(frozen=True)
class KMeansResult:
    labels: np.ndarray
    centres: np.ndarray
    dispersion: float
    n_iter: int
    converged: bool


def within_cluster_dispersion(X: np.ndarray, labels: np.ndarray) -> float:
    """W = sum over clusters of summed squared distance to the cluster mean."""
    total = 0.0
    for k in np.unique(labels):
        Xi = X[labels == k]
        if Xi.size:
            total += float(((Xi - Xi.mean(axis=0)) ** 2).sum())
    return total


def _kmeans_plus_plus(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centres = np.empty((k, X.shape[1]))
    centres[0] = X[rng.integers(n)]
    closest = ((X - centres[0]) ** 2).sum(axis=1)
    for i in range(1, k):
        total = closest.sum()
        if total <= 0:
            centres[i] = X[rng.integers(n)]
        else:
            centres[i] = X[rng.choice(n, p=closest / total)]
        closest = np.minimum(closest, ((X - centres[i]) ** 2).sum(axis=1))
    return centres


def kmeans(
    X: np.ndarray,
    k: int,
    *,
    seed: int = 0,
    n_init: int = 25,
    max_iter: int = 300,
    tol: float = 1e-10,
) -> KMeansResult:
    """Lloyd's algorithm, best of ``n_init`` k-means++ starts.

    A single start lands in a local minimum often enough that comparing one
    restart against another is comparing seeds, not structure. ``n_init``
    defaults high for that reason; the study keeps it fixed across the real
    data and every null draw so the comparison is like for like.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if not 1 <= k <= n:
        raise ValueError("k must lie between 1 and the number of observations")

    rng = np.random.default_rng(seed)
    best: KMeansResult | None = None

    for _ in range(n_init):
        centres = _kmeans_plus_plus(X, k, rng)
        labels = np.zeros(n, dtype=int)
        converged = False
        used = 0

        for it in range(max_iter):
            used = it + 1
            d2 = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
            new_labels = np.argmin(d2, axis=1)

            new_centres = centres.copy()
            for j in range(k):
                members = X[new_labels == j]
                if members.size:
                    new_centres[j] = members.mean(axis=0)
                else:
                    # An empty cluster is re-seeded at the worst-fit point
                    # rather than dropped, so the solution always has k parts.
                    worst = np.argmax(np.min(d2, axis=1))
                    new_centres[j] = X[worst]

            shift = float(((new_centres - centres) ** 2).sum())
            centres, labels = new_centres, new_labels
            if shift <= tol:
                converged = True
                break

        w = within_cluster_dispersion(X, labels)
        if best is None or w < best.dispersion:
            best = KMeansResult(labels, centres, w, used, converged)

    assert best is not None
    return best


def gap_statistic(
    X: np.ndarray,
    k: int,
    *,
    n_reference: int = 100,
    seed: int = 0,
    **kmeans_kwargs,
) -> tuple[float, float]:
    """Tibshirani's gap for one ``k``, against a uniform reference.

    The reference is drawn uniformly over the bounding box of the data, which
    is the standard choice and a conservative one: a uniform box has no
    cluster structure by construction, so a gap near zero says the partition
    found in the data is no tighter than one found in noise of the same
    extent.

    Returns the gap and the standard error that Tibshirani's one-standard-error
    rule uses.
    """
    rng = np.random.default_rng(seed)
    observed = np.log(kmeans(X, k, seed=seed, **kmeans_kwargs).dispersion)

    lo, hi = X.min(axis=0), X.max(axis=0)
    reference = np.empty(n_reference)
    for b in range(n_reference):
        Xb = rng.uniform(lo, hi, size=X.shape)
        reference[b] = np.log(kmeans(Xb, k, seed=int(rng.integers(1 << 31)), **kmeans_kwargs).dispersion)

    gap = float(reference.mean() - observed)
    sd = float(reference.std(ddof=1))
    se = sd * np.sqrt(1.0 + 1.0 / n_reference)
    return gap, se


def ward_clusters(X: np.ndarray, k: int) -> np.ndarray:
    """Agglomerative clustering with Ward linkage.

    A different objective reached a different way: Ward merges the pair of
    clusters whose union raises within-cluster variance least, building a
    hierarchy bottom-up instead of relocating centroids. It shares k-means'
    assumption that clusters are roughly spherical, so it is the right
    control for whether the k-means result is an artifact of Lloyd's
    algorithm rather than of the objective.
    """
    from sklearn.cluster import AgglomerativeClustering

    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(
        np.asarray(X, dtype=float)
    )


def gmm_clusters(X: np.ndarray, k: int, *, seed: int = 0, n_init: int = 20) -> np.ndarray:
    """Gaussian mixture with full covariances.

    The estimator k-means should be compared against. k-means minimises
    squared Euclidean distance, which assumes spherical clusters of equal
    size; a mixture with full covariances allows each component its own
    elliptical shape and so can, in principle, recover structure that
    k-means cannot see. Where the two agree, the shape assumption was not
    what was binding.
    """
    from sklearn.mixture import GaussianMixture

    return GaussianMixture(
        n_components=k, covariance_type="full", n_init=n_init,
        reg_covar=1e-4, random_state=seed,
    ).fit_predict(np.asarray(X, dtype=float))
