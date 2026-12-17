"""Bayesian classification and the discriminant geometry it reduces to.

An observation is assigned to the class with the highest posterior:

    w*(x) = argmax_i  p(x | w_i) P(w_i)

Under Gaussian class-conditionals the log of that quantity is, up to a
constant shared by every class,

    -0.5 * D_M(x, m_i)^2  -  0.5 * log|S_i|  +  log P(w_i)

so the decision boundary is a Mahalanobis distance corrected by two terms:
the volume of the class covariance, and the prior. Dropping the log-volume
term -- which is what pooling the covariance across classes does -- turns the
boundary from quadratic into linear. Both are implemented here because the
difference between them is one of the things the study measures.

The estimators are written out rather than imported so that every quantity in
the paper has a line of code behind it. ``scipy`` is used only for the
Cholesky solve and the normality tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg

__all__ = [
    "KNearestNeighbours",
    "GaussianBayes",
    "mahalanobis",
    "class_separation",
    "shrink_covariance",
]


def shrink_covariance(S: np.ndarray, gamma: float) -> np.ndarray:
    """Ledoit-Wolf style shrinkage toward a scaled identity.

    With p features and as few as five names in a class, the sample covariance
    is singular and the Mahalanobis distance is undefined. Shrinkage is not a
    refinement here; without it half the classes in the real-data study have
    no estimable covariance at all. ``gamma`` is reported with every result
    that depends on it.
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must lie in [0, 1]")
    p = S.shape[0]
    target = np.trace(S) / p * np.eye(p)
    return (1.0 - gamma) * S + gamma * target


def mahalanobis(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Mahalanobis distance from each row of ``X`` to ``mean``.

        D_M(x, m) = sqrt( (x - m)^T S^-1 (x - m) )

    Solved through a Cholesky factor rather than by inverting ``S``. The
    inverse of an ill-conditioned covariance is where this estimator quietly
    stops meaning anything, and a Cholesky failure is a signal worth getting
    as an exception instead of as a plausible-looking number.
    """
    delta = np.atleast_2d(X) - mean
    try:
        L = linalg.cholesky(cov, lower=True)
    except linalg.LinAlgError as exc:  # pragma: no cover - guarded by shrinkage
        raise np.linalg.LinAlgError(
            "class covariance is not positive definite; increase shrinkage"
        ) from exc
    z = linalg.solve_triangular(L, delta.T, lower=True)
    return np.sqrt(np.sum(z**2, axis=0))


def class_separation(mean_a: np.ndarray, mean_b: np.ndarray, cov: np.ndarray) -> float:
    """Mahalanobis separation between two class means under a shared covariance.

    This is the quantity the ground-truth study sweeps. It is the natural
    scale for "how far apart are these classes", because it is invariant to
    any linear rescaling of the features.
    """
    diff = (mean_a - mean_b).reshape(1, -1)
    return float(mahalanobis(diff, np.zeros_like(mean_a), cov)[0])


@dataclass
class GaussianBayes:
    """Bayes classifier with Gaussian class-conditional densities.

    Parameters
    ----------
    shared_covariance:
        Pool one covariance across all classes (linear boundary) rather than
        fitting one per class (quadratic boundary).
    shrinkage:
        Passed to :func:`shrink_covariance`. Applied to every class covariance
        and to the pooled one.
    priors:
        ``None`` estimates P(w_i) from class frequencies. Passing an array
        fixes them, which the study uses to separate the contribution of the
        prior from the contribution of the likelihood.
    """

    shared_covariance: bool = False
    shrinkage: float = 0.10
    priors: np.ndarray | None = None

    classes_: np.ndarray | None = None
    means_: np.ndarray | None = None
    covs_: list[np.ndarray] | None = None
    log_priors_: np.ndarray | None = None
    logdets_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianBayes":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        classes = np.unique(y)
        p = X.shape[1]

        means = np.zeros((classes.size, p))
        covs: list[np.ndarray] = []
        counts = np.zeros(classes.size, dtype=int)

        for k, c in enumerate(classes):
            Xi = X[y == c]
            counts[k] = Xi.shape[0]
            means[k] = Xi.mean(axis=0)
            if Xi.shape[0] > 1:
                Sk = np.cov(Xi, rowvar=False, ddof=1)
            else:
                Sk = np.zeros((p, p))
            covs.append(np.atleast_2d(Sk))

        if self.shared_covariance:
            total = max(int(counts.sum() - classes.size), 1)
            pooled = np.zeros((p, p))
            for k, c in enumerate(classes):
                if counts[k] > 1:
                    pooled += (counts[k] - 1) * covs[k]
            pooled /= total
            pooled = shrink_covariance(pooled, self.shrinkage)
            covs = [pooled.copy() for _ in classes]
        else:
            covs = [shrink_covariance(S, self.shrinkage) for S in covs]

        if self.priors is None:
            priors = counts / counts.sum()
        else:
            priors = np.asarray(self.priors, dtype=float)
            if priors.size != classes.size:
                raise ValueError("one prior per class")
            priors = priors / priors.sum()

        self.classes_ = classes
        self.means_ = means
        self.covs_ = covs
        self.log_priors_ = np.log(np.clip(priors, 1e-300, None))
        self.logdets_ = np.array([np.linalg.slogdet(S)[1] for S in covs])
        return self

    def log_posterior(self, X: np.ndarray) -> np.ndarray:
        """Log p(x | w_i) P(w_i), up to a constant shared across classes."""
        if self.classes_ is None:
            raise RuntimeError("fit first")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = np.zeros((X.shape[0], self.classes_.size))
        for k in range(self.classes_.size):
            d2 = mahalanobis(X, self.means_[k], self.covs_[k]) ** 2
            out[:, k] = -0.5 * d2 - 0.5 * self.logdets_[k] + self.log_priors_[k]
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.log_posterior(X), axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        lp = self.log_posterior(X)
        lp -= lp.max(axis=1, keepdims=True)
        p = np.exp(lp)
        return p / p.sum(axis=1, keepdims=True)


@dataclass
class KNearestNeighbours:
    """Non-parametric classifier, as the control on everything above.

    :class:`GaussianBayes` assumes Gaussian class-conditionals and Section VI
    shows that assumption is false on these features. k-NN assumes nothing
    about the densities, so if the sectors were recoverable and only the
    Gaussian assumption stood in the way, this estimator would find them.

    ``metric`` selects the geometry. ``"mahalanobis"`` uses the pooled
    covariance, which separates two questions that are otherwise confounded:
    whether the failure is the distributional assumption or the distance.
    """

    k: int = 5
    metric: str = "euclidean"
    shrinkage: float = 0.20

    X_: np.ndarray | None = None
    y_: np.ndarray | None = None
    cov_: np.ndarray | None = None
    classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNearestNeighbours":
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y, dtype=int)
        self.classes_ = np.unique(self.y_)
        if self.metric == "mahalanobis":
            S = np.cov(self.X_, rowvar=False, ddof=1)
            self.cov_ = shrink_covariance(np.atleast_2d(S), self.shrinkage)
        elif self.metric != "euclidean":
            raise ValueError("metric must be 'euclidean' or 'mahalanobis'")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.X_ is None:
            raise RuntimeError("fit first")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        k = min(self.k, self.X_.shape[0])
        out = np.empty(X.shape[0], dtype=int)

        for i, x in enumerate(X):
            if self.metric == "mahalanobis":
                d = mahalanobis(self.X_, x, self.cov_)
            else:
                d = np.linalg.norm(self.X_ - x, axis=1)
            nearest = self.y_[np.argsort(d, kind="stable")[:k]]
            counts = np.bincount(nearest, minlength=int(self.classes_.max()) + 1)
            # Ties go to the class whose nearest member is closest, not to
            # whichever label happens to sort first.
            best = np.flatnonzero(counts == counts.max())
            if best.size == 1:
                out[i] = best[0]
            else:
                out[i] = min(best, key=lambda c: d[self.y_ == c].min())
        return out
