"""Clustering, the nulls it has to be read against, and the data pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pattern.cluster import kmeans, within_cluster_dispersion
from pattern.data import build_features, remove_leading_component, sector_labels
from pattern.simulate import draw_planted, heavy_tailed_planted
from pattern.validate import (
    adjusted_rand_index,
    balanced_accuracy,
    phase_randomise,
)


def test_kmeans_returns_k_clusters_on_structureless_noise():
    """The property that makes the nulls necessary. There is no structure
    here, and k-means will still hand back three tidy groups and a finite
    dispersion. Any claim made from a partition alone is this."""
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((300, 5))
    res = kmeans(noise, 3, seed=0, n_init=5)
    assert len(np.unique(res.labels)) == 3
    assert np.isfinite(res.dispersion) and res.dispersion > 0


def test_ari_is_near_zero_for_unrelated_partitions():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 4, 500)
    b = rng.integers(0, 4, 500)
    assert abs(adjusted_rand_index(a, b)) < 0.05


def test_ari_is_one_for_identical_partitions_and_relabelling():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert adjusted_rand_index(a, a) == 1.0
    relabelled = np.array([2, 2, 0, 0, 1, 1])
    assert adjusted_rand_index(a, relabelled) == 1.0


def test_dispersion_falls_as_k_rises():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((200, 4))
    w = [kmeans(X, k, seed=0, n_init=5).dispersion for k in (2, 3, 4, 6)]
    assert all(w[i] >= w[i + 1] for i in range(len(w) - 1))


def test_a_seed_fully_determines_the_partition():
    pc = draw_planted(60, k=3, p=4, separation=2.5, seed=3)
    a = kmeans(pc.X, 3, seed=42, n_init=5)
    b = kmeans(pc.X, 3, seed=42, n_init=5)
    np.testing.assert_array_equal(a.labels, b.labels)
    assert a.dispersion == b.dispersion


def test_dispersion_matches_the_objective_being_minimised():
    pc = draw_planted(50, k=2, p=3, separation=3.0, seed=4)
    res = kmeans(pc.X, 2, seed=0, n_init=5)
    manual = sum(
        float(((pc.X[res.labels == k] - pc.X[res.labels == k].mean(axis=0)) ** 2).sum())
        for k in np.unique(res.labels)
    )
    assert abs(res.dispersion - manual) < 1e-9


def test_balanced_accuracy_punishes_predicting_the_majority():
    """Plain accuracy rewards it, which is why the study does not use plain
    accuracy as its criterion."""
    y = np.array([0] * 90 + [1] * 10)
    always_majority = np.zeros(100, dtype=int)
    assert float((always_majority == y).mean()) == 0.90
    assert balanced_accuracy(y, always_majority) == 0.5


def test_phase_randomisation_keeps_each_series_and_breaks_the_cross_section():
    rng = np.random.default_rng(5)
    common = rng.standard_normal((600, 1))
    X = common + 0.3 * rng.standard_normal((600, 6))

    before = np.corrcoef(X, rowvar=False)
    surrogate = phase_randomise(X, seed=0)
    after = np.corrcoef(surrogate, rowvar=False)

    np.testing.assert_allclose(surrogate.var(axis=0), X.var(axis=0), rtol=0.02)

    off = ~np.eye(6, dtype=bool)
    assert before[off].mean() > 0.8
    assert abs(after[off].mean()) < 0.2


def test_removing_the_leading_component_removes_it():
    rng = np.random.default_rng(6)
    common = rng.standard_normal((500, 1))
    frame = pd.DataFrame(common + 0.4 * rng.standard_normal((500, 8)))

    def leading_share(df):
        z = (df - df.mean()) / df.std(ddof=1)
        ev = np.linalg.eigvalsh(np.corrcoef(z.to_numpy(), rowvar=False))
        return ev.max() / ev.sum()

    assert leading_share(frame) > 0.6
    assert leading_share(remove_leading_component(frame)) < 0.35


def test_features_are_one_row_per_name_and_finite():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        rng.standard_normal((800, 5)) * 0.01,
        columns=list("ABCDE"),
        index=pd.date_range("2020-01-01", periods=800, freq="B"),
    )
    X, names = build_features(frame)
    assert X.shape == (5, 10)
    assert names == ("A", "B", "C", "D", "E")
    assert np.all(np.isfinite(X))


def test_sector_labels_cover_the_universe():
    labels, names = sector_labels(("AAPL", "JPM", "NVDA", "LLY"))
    assert labels.shape == (4,)
    assert "unlabelled" not in names


def test_heavy_tailed_draw_keeps_the_covariance_and_fattens_the_tail():
    g = draw_planted(4000, k=2, p=4, separation=2.0, seed=8)
    t = heavy_tailed_planted(4000, k=2, p=4, separation=2.0, df=4.0, seed=8)

    gk = float(pd.DataFrame(g.X - g.means[g.y]).kurt().mean())
    tk = float(pd.DataFrame(t.X - t.means[t.y]).kurt().mean())
    assert tk > gk + 1.0

    gv = (g.X - g.means[g.y]).var(axis=0)
    tv = (t.X - t.means[t.y]).var(axis=0)
    np.testing.assert_allclose(tv, gv, rtol=0.35)
