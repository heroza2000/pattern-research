"""The alternative estimators, and what distinguishes them."""

from __future__ import annotations

import numpy as np

from pattern.classify import KNearestNeighbours
from pattern.cluster import gmm_clusters, ward_clusters
from pattern.simulate import draw_planted
from pattern.validate import adjusted_rand_index


def test_knn_recovers_well_separated_planted_classes():
    pooled = draw_planted(400, k=3, p=5, separation=4.0, seed=1)
    n = 200
    tr = np.zeros(pooled.y.size, dtype=bool)
    for c in range(3):
        tr[np.flatnonzero(pooled.y == c)[:n]] = True
    model = KNearestNeighbours(k=5).fit(pooled.X[tr], pooled.y[tr])
    acc = float((model.predict(pooled.X[~tr]) == pooled.y[~tr]).mean())
    assert acc > 0.80


def test_mahalanobis_knn_survives_a_rescaling_that_breaks_euclidean_knn():
    """The point of carrying both metrics. Multiplying one feature by 500
    should not change which class a point belongs to, and for the Euclidean
    version it does.

    Run at zero shrinkage, because shrinkage destroys the invariance: the
    target trace(S)/p * I is not equivariant under rescaling, so a feature
    inflated by 500 dominates the trace and drags the target with it. The
    study standardises every feature before classifying, which keeps the
    target sensible, but the exact property only holds unshrunk.
    """
    pooled = draw_planted(300, k=2, p=4, separation=3.0, seed=2)
    n = 150
    tr = np.zeros(pooled.y.size, dtype=bool)
    for c in (0, 1):
        tr[np.flatnonzero(pooled.y == c)[:n]] = True
    Xtr, ytr, Xte, yte = pooled.X[tr], pooled.y[tr], pooled.X[~tr], pooled.y[~tr]

    A = np.diag([500.0, 1.0, 1.0, 1.0])

    def acc(metric, X1, X2, gamma=0.0):
        m = KNearestNeighbours(k=5, metric=metric, shrinkage=gamma).fit(X1, ytr)
        return float((m.predict(X2) == yte).mean())

    euclid_before, euclid_after = acc("euclidean", Xtr, Xte), acc("euclidean", Xtr @ A, Xte @ A)
    mahal_before, mahal_after = acc("mahalanobis", Xtr, Xte), acc("mahalanobis", Xtr @ A, Xte @ A)

    assert abs(mahal_after - mahal_before) < 0.02
    assert abs(euclid_after - euclid_before) > abs(mahal_after - mahal_before)


def test_shrinkage_costs_the_invariance_it_buys_stability_with():
    """Documented rather than hidden: with shrinkage on, the Mahalanobis
    metric is no longer scale-invariant, because the shrinkage target moves
    with the trace. This is why the study standardises features first."""
    pooled = draw_planted(300, k=2, p=4, separation=3.0, seed=2)
    n = 150
    tr = np.zeros(pooled.y.size, dtype=bool)
    for c in (0, 1):
        tr[np.flatnonzero(pooled.y == c)[:n]] = True
    Xtr, ytr, Xte, yte = pooled.X[tr], pooled.y[tr], pooled.X[~tr], pooled.y[~tr]
    A = np.diag([500.0, 1.0, 1.0, 1.0])

    def acc(X1, X2, gamma):
        m = KNearestNeighbours(k=5, metric="mahalanobis", shrinkage=gamma).fit(X1, ytr)
        return float((m.predict(X2) == yte).mean())

    unshrunk = abs(acc(Xtr @ A, Xte @ A, 0.0) - acc(Xtr, Xte, 0.0))
    shrunk = abs(acc(Xtr @ A, Xte @ A, 0.20) - acc(Xtr, Xte, 0.20))
    assert unshrunk < 0.02
    assert shrunk > unshrunk


def test_knn_is_deterministic():
    pooled = draw_planted(80, k=3, p=4, separation=2.0, seed=3)
    m = KNearestNeighbours(k=5)
    a = m.fit(pooled.X, pooled.y).predict(pooled.X)
    b = m.fit(pooled.X, pooled.y).predict(pooled.X)
    np.testing.assert_array_equal(a, b)


def test_ward_and_gmm_return_k_groups_on_noise():
    """Same hazard as k-means: neither certifies that structure exists."""
    rng = np.random.default_rng(4)
    noise = rng.standard_normal((120, 4))
    assert len(np.unique(ward_clusters(noise, 3))) == 3
    assert len(np.unique(gmm_clusters(noise, 3, seed=0, n_init=3))) <= 3


def test_ward_and_gmm_recover_well_separated_planted_classes():
    pc = draw_planted(80, k=3, p=4, separation=5.0, seed=5)
    assert adjusted_rand_index(ward_clusters(pc.X, 3), pc.y) > 0.5
    assert adjusted_rand_index(gmm_clusters(pc.X, 3, seed=0, n_init=10), pc.y) > 0.5
