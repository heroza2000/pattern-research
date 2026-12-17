"""The decision rule and the geometry under it."""

from __future__ import annotations

import numpy as np
import pytest

from pattern.classify import (
    GaussianBayes,
    class_separation,
    mahalanobis,
    shrink_covariance,
)
from pattern.simulate import bayes_error_two_class, draw_planted


def test_mahalanobis_is_euclidean_under_an_identity_covariance():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 4))
    m = np.zeros(4)
    euclidean = np.linalg.norm(X, axis=1)
    np.testing.assert_allclose(mahalanobis(X, m, np.eye(4)), euclidean, rtol=1e-10)


def test_mahalanobis_is_invariant_to_rescaling_the_features():
    """The property the metric exists for: multiplying a feature by 1000
    must not change which class an observation is nearer to."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((40, 3))
    S = np.cov(X, rowvar=False, ddof=1)
    m = X.mean(axis=0)
    base = mahalanobis(X, m, S)

    A = np.diag([1000.0, 0.001, 1.0])
    scaled = mahalanobis(X @ A, m @ A, A @ S @ A)
    np.testing.assert_allclose(base, scaled, rtol=1e-8)


def test_shrinkage_makes_a_singular_covariance_usable():
    """Five observations in ten dimensions cannot produce an invertible
    covariance. Without shrinkage the distance is undefined, which is why it
    is on by default rather than offered as a refinement."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((5, 10))
    S = np.cov(X, rowvar=False, ddof=1)
    assert np.linalg.matrix_rank(S) < 10

    with pytest.raises(np.linalg.LinAlgError):
        mahalanobis(X, X.mean(axis=0), S)

    Sh = shrink_covariance(S, 0.2)
    d = mahalanobis(X, X.mean(axis=0), Sh)
    assert np.all(np.isfinite(d))


def test_shrinkage_endpoints():
    rng = np.random.default_rng(3)
    S = np.cov(rng.standard_normal((50, 4)), rowvar=False, ddof=1)
    np.testing.assert_allclose(shrink_covariance(S, 0.0), S)
    full = shrink_covariance(S, 1.0)
    assert np.allclose(full, np.diag(np.diag(full)))
    assert np.allclose(np.diag(full), np.trace(S) / 4)


def test_bayes_approaches_its_theoretical_floor():
    """With the separation known and plenty of data, measured error should
    land near Phi(-D/2). If this drifts, something in the decision rule or
    the generator has changed meaning."""
    for sep in (1.0, 2.0, 3.0):
        pooled = draw_planted(4000, k=2, p=4, separation=sep, seed=7)
        n = 2000
        tr = np.zeros(pooled.y.size, dtype=bool)
        for c in (0, 1):
            tr[np.flatnonzero(pooled.y == c)[:n]] = True

        model = GaussianBayes(shared_covariance=True, shrinkage=0.0)
        model.fit(pooled.X[tr], pooled.y[tr])
        err = float((model.predict(pooled.X[~tr]) != pooled.y[~tr]).mean())
        assert abs(err - bayes_error_two_class(sep)) < 0.03


def test_the_prior_moves_the_boundary():
    """P(w_i) is part of the rule, not decoration. Forcing a lopsided prior
    must pull assignments toward the favoured class."""
    pc = draw_planted(400, k=2, p=3, separation=1.0, seed=11)
    balanced = GaussianBayes(shared_covariance=True, priors=np.array([0.5, 0.5]))
    lopsided = GaussianBayes(shared_covariance=True, priors=np.array([0.95, 0.05]))
    n0_balanced = int((balanced.fit(pc.X, pc.y).predict(pc.X) == 0).sum())
    n0_lopsided = int((lopsided.fit(pc.X, pc.y).predict(pc.X) == 0).sum())
    assert n0_lopsided > n0_balanced


def test_posterior_probabilities_are_a_distribution():
    pc = draw_planted(100, k=3, p=4, separation=2.0, seed=5)
    p = GaussianBayes().fit(pc.X, pc.y).predict_proba(pc.X)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-10)
    assert np.all(p >= 0)


def test_class_separation_recovers_what_the_generator_planted():
    for sep in (0.5, 2.0, 4.0):
        pc = draw_planted(5000, k=2, p=5, separation=sep, seed=13)
        measured = class_separation(pc.means[0], pc.means[1], pc.cov)
        assert abs(measured - sep) < 1e-8
