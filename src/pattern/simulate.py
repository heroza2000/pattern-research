"""Planted-class generator: the ground truth half of the study.

The real-data half cannot say whether a recovered category is real, because
nobody knows what the true categories are. Here they are known exactly. Data
is drawn from ``k`` Gaussian classes whose separation, measured in
Mahalanobis units under the shared covariance, is set by the caller. Recovery
is then measured rather than argued.

The parameter that matters is ``separation``: the Mahalanobis distance
between adjacent class means. It is the only scale on which "how far apart
are these classes" is invariant to how the features happen to be scaled, and
it is what the Bayes error depends on. For two classes with equal priors and
shared covariance the optimal error rate is exactly ``Phi(-separation / 2)``,
which :func:`bayes_error_two_class` returns -- so every recovery number in
the study can be read against the best any classifier could do.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = [
    "PlantedClasses",
    "draw_planted",
    "bayes_error_two_class",
    "heavy_tailed_planted",
]


@dataclass(frozen=True)
class PlantedClasses:
    X: np.ndarray
    y: np.ndarray
    means: np.ndarray
    cov: np.ndarray
    separation: float


def _unit_separation_means(k: int, p: int, rng: np.random.Generator) -> np.ndarray:
    """``k`` mean vectors in ``p`` dimensions, mutually unit-separated.

    Placed on a simplex in the first ``k-1`` coordinates so that every pair is
    the same distance apart. Equidistant classes keep the sweep interpretable:
    one number describes the whole configuration.
    """
    if k < 2:
        raise ValueError("need at least two classes")
    if p < k - 1:
        raise ValueError("need at least k-1 dimensions to separate k classes")

    raw = np.zeros((k, p))
    raw[: k - 1, : k - 1] = np.eye(k - 1)
    raw[k - 1, : k - 1] = (1 + np.sqrt(k)) / (k - 1)
    raw -= raw.mean(axis=0, keepdims=True)

    pair = np.linalg.norm(raw[0] - raw[1])
    raw /= pair

    # A random rotation, so no class difference lies along a feature axis.
    Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    return raw @ Q.T


def draw_planted(
    n_per_class: int,
    *,
    k: int = 3,
    p: int = 10,
    separation: float = 2.0,
    seed: int = 0,
    priors: np.ndarray | None = None,
    correlated: bool = True,
) -> PlantedClasses:
    """Draw ``k`` Gaussian classes separated by ``separation`` Mahalanobis units.

    ``correlated`` gives the shared covariance an off-diagonal structure, which
    is the case that distinguishes Mahalanobis from plain Euclidean distance.
    With an identity covariance the two coincide and the study would be unable
    to say anything about why the metric matters.
    """
    rng = np.random.default_rng(seed)

    if correlated:
        A = rng.standard_normal((p, p)) / np.sqrt(p)
        cov = A @ A.T + 0.5 * np.eye(p)
    else:
        cov = np.eye(p)

    # Scale unit-separated means so the Mahalanobis separation is as asked.
    directions = _unit_separation_means(k, p, rng)
    L = np.linalg.cholesky(cov)
    d = directions[0] - directions[1]
    unit_mahal = float(np.sqrt(d @ np.linalg.solve(cov, d)))
    means = directions * (separation / unit_mahal)

    if priors is None:
        counts = np.full(k, n_per_class, dtype=int)
    else:
        pr = np.asarray(priors, dtype=float)
        pr = pr / pr.sum()
        counts = np.maximum(1, np.round(pr * n_per_class * k).astype(int))

    Xs, ys = [], []
    for c in range(k):
        z = rng.standard_normal((counts[c], p))
        Xs.append(means[c] + z @ L.T)
        ys.append(np.full(counts[c], c, dtype=int))

    return PlantedClasses(
        X=np.vstack(Xs),
        y=np.concatenate(ys),
        means=means,
        cov=cov,
        separation=float(separation),
    )


def heavy_tailed_planted(
    n_per_class: int,
    *,
    k: int = 3,
    p: int = 10,
    separation: float = 2.0,
    df: float = 4.0,
    seed: int = 0,
) -> PlantedClasses:
    """The same configuration drawn from a multivariate t instead of a Gaussian.

    Equity return features are not Gaussian, and the Bayes rule implemented in
    :mod:`pattern.classify` assumes they are. This generator keeps the class
    means, the covariance and the separation identical and changes only the
    tail, so the cost of that assumption can be measured against a case where
    everything else is held fixed.

    ``df`` is the degrees of freedom; the covariance is rescaled by
    ``(df - 2) / df`` so the drawn data has the intended covariance rather than
    the t's inflated one, and the separation stays comparable.
    """
    if df <= 2:
        raise ValueError("df must exceed 2 for the covariance to exist")

    base = draw_planted(
        n_per_class, k=k, p=p, separation=separation, seed=seed, correlated=True
    )
    rng = np.random.default_rng(seed + 10_000)
    L = np.linalg.cholesky(base.cov * (df - 2.0) / df)

    Xs = []
    for c in range(k):
        n_c = int((base.y == c).sum())
        z = rng.standard_normal((n_c, p))
        g = rng.chisquare(df, size=(n_c, 1)) / df
        Xs.append(base.means[c] + (z / np.sqrt(g)) @ L.T)

    return PlantedClasses(
        X=np.vstack(Xs),
        y=base.y.copy(),
        means=base.means,
        cov=base.cov,
        separation=base.separation,
    )


def bayes_error_two_class(separation: float) -> float:
    """Optimal error rate for two equal-prior Gaussian classes.

        P(error) = Phi(-D_M / 2)

    The floor no classifier can beat. Reported beside every measured error so
    a reader can tell a hard problem from a bad estimator.
    """
    return float(stats.norm.cdf(-separation / 2.0))
