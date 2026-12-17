"""Scoring a partition, and the nulls a score has to be read against.

Two families of thing live here.

**Agreement measures.** Adjusted Rand index and balanced accuracy, both
written out. The adjustment in the Rand index is the part that matters: the
unadjusted index between two random partitions of 78 points into 8 groups is
already around 0.78, so an unadjusted number cannot distinguish a result from
nothing happening.

**Nulls.** A clustering always returns clusters and a classifier fitted and
scored on the same 78 rows always does better than it should. Three
corrections are used, and the study states which applies to each number:

``permutation``
    labels shuffled, everything else held. Answers: could this agreement have
    arisen by chance given these class sizes?

``phase_randomised``
    each name's return series replaced by a surrogate with the same marginal
    distribution and the same autocorrelation but destroyed cross-sectional
    relationships. Answers: is the structure in the cross-section, or in each
    series separately?

``leave_one_out``
    the only honest in-sample accuracy available at n = 78.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "NullResult",
    "adjusted_rand_index",
    "balanced_accuracy",
    "confusion",
    "leave_one_out_accuracy",
    "permutation_null",
    "phase_randomise",
]


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    classes = np.unique(np.concatenate([y_true, y_pred]))
    index = {c: i for i, c in enumerate(classes)}
    M = np.zeros((classes.size, classes.size), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[index[t], index[p]] += 1
    return M


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """ARI between two labellings. 0 is chance agreement, 1 is identical.

    Negative values are possible and mean the two partitions agree less than
    two random partitions of the same shape would.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    n = a.size
    if n == 0:
        return 0.0

    ua, ub = np.unique(a), np.unique(b)
    table = np.zeros((ua.size, ub.size), dtype=np.int64)
    ia = {v: i for i, v in enumerate(ua)}
    ib = {v: i for i, v in enumerate(ub)}
    for x, y in zip(a, b):
        table[ia[x], ib[y]] += 1

    def choose2(x: np.ndarray | np.int64) -> np.ndarray | np.int64:
        return x * (x - 1) // 2

    sum_ij = choose2(table).sum()
    sum_i = choose2(table.sum(axis=1)).sum()
    sum_j = choose2(table.sum(axis=0)).sum()
    total = choose2(np.int64(n))

    expected = sum_i * sum_j / total if total else 0.0
    maximum = 0.5 * (sum_i + sum_j)
    denom = maximum - expected
    if denom == 0:
        return 0.0
    return float((sum_ij - expected) / denom)


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean per-class recall.

    Plain accuracy is the wrong measure when classes are as unequal as these
    sectors are: calling every name a semiconductor scores 32% on this
    universe while learning nothing.
    """
    recalls = []
    for c in np.unique(y_true):
        mask = y_true == c
        if mask.sum():
            recalls.append(float((y_pred[mask] == c).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def leave_one_out_accuracy(model_factory, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Refit without each row in turn and predict it. Returns (balanced, plain).

    ``model_factory`` is called fresh for every fold, so nothing leaks between
    folds through a fitted attribute. At n = 78 this is the only honest
    accuracy available; a train/test split would leave classes with one member.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    n = X.shape[0]
    pred = np.empty(n, dtype=int)

    for i in range(n):
        keep = np.ones(n, dtype=bool)
        keep[i] = False
        y_tr = y[keep]
        if np.unique(y_tr).size < 2:
            pred[i] = y_tr[0]
            continue
        model = model_factory().fit(X[keep], y_tr)
        pred[i] = int(model.predict(X[i : i + 1])[0])

    return balanced_accuracy(y, pred), float((pred == y).mean())


@dataclass(frozen=True)
class NullResult:
    observed: float
    null_mean: float
    null_sd: float
    p_value: float
    n_draws: int

    @property
    def z(self) -> float:
        return (self.observed - self.null_mean) / self.null_sd if self.null_sd > 0 else 0.0


def permutation_null(
    statistic, y: np.ndarray, *, n_draws: int = 2000, seed: int = 0
) -> NullResult:
    """Shuffle the labels ``n_draws`` times and recompute ``statistic``.

    The p-value is the one-sided proportion of draws at least as extreme as
    the observed value, with the usual (r + 1) / (B + 1) correction so it can
    never be reported as exactly zero.
    """
    rng = np.random.default_rng(seed)
    observed = float(statistic(y))
    draws = np.empty(n_draws)
    permuted = y.copy()
    for b in range(n_draws):
        rng.shuffle(permuted)
        draws[b] = float(statistic(permuted))
    at_least = int((draws >= observed).sum())
    return NullResult(
        observed=observed,
        null_mean=float(draws.mean()),
        null_sd=float(draws.std(ddof=1)),
        p_value=(at_least + 1) / (n_draws + 1),
        n_draws=n_draws,
    )


def phase_randomise(returns: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Surrogate series preserving each column's power spectrum, breaking the
    cross-section.

    Each column is Fourier transformed, its phases are replaced by independent
    uniform draws, and it is transformed back. The marginal variance and the
    full autocorrelation structure of each name survive; every relationship
    between names is destroyed. Structure that persists under this null is in
    the individual series, not in the cross-section.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(returns, dtype=float)
    n, m = X.shape
    out = np.empty_like(X)

    for j in range(m):
        spectrum = np.fft.rfft(X[:, j] - X[:, j].mean())
        magnitude = np.abs(spectrum)
        phases = rng.uniform(0, 2 * np.pi, size=magnitude.size)
        phases[0] = 0.0
        if n % 2 == 0:
            phases[-1] = 0.0
        out[:, j] = np.fft.irfft(magnitude * np.exp(1j * phases), n=n) + X[:, j].mean()

    return out
