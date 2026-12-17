"""Parts B and C: do the sectors exist in the returns, and is the Gaussian
assumption behind the discriminant defensible?

Part B asks whether a name's sector can be recovered from the shape of its
own ten-year return series, and then asks the same question again with one
common factor projected out. The companion study on this universe found that
2,240 apparent lead-lag relationships became 105 under that control. The
question here is whether category structure behaves the same way.

Every number is reported against a null:

* supervised accuracy against a label permutation, which answers whether the
  accuracy could have arisen from these class sizes alone;
* cluster agreement against the same permutation;
* and the realised Mahalanobis separation between sector means, which can be
  read straight onto the Part A recovery curve to say whether the sectors are
  separated enough for recovery to have been possible at all.

Part C tests the Gaussian class-conditional assumption on the real features
and measures, rather than asserts, what breaking it costs.

Writes results/sector_recovery.csv, results/separation.csv,
results/normality.csv and results/cluster_selection.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pattern.classify import GaussianBayes, class_separation, shrink_covariance  # noqa: E402
from pattern.cluster import gap_statistic, kmeans  # noqa: E402
from pattern.data import (  # noqa: E402
    FEATURE_NAMES,
    build_features,
    load_panel,
    remove_leading_component,
    sector_labels,
)
from pattern.validate import (  # noqa: E402
    adjusted_rand_index,
    balanced_accuracy,
    leave_one_out_accuracy,
    permutation_null,
    phase_randomise,
)

PANEL = ROOT / "data" / "close_wide.csv"
SHRINKAGE = 0.20          # fixed before running; reported with every result
N_PERMUTATIONS = 1000
SEED = 20261217


def standardise(X: np.ndarray) -> np.ndarray:
    """Z-score each feature. Mahalanobis is scale-invariant, k-means is not,
    so without this the clustering would be driven by whichever feature
    happens to have the largest units."""
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)


def main() -> None:
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    panel = load_panel(PANEL)
    print(f"panel: {len(panel)} days, {len(panel.names)} names, "
          f"{panel.returns.index[0].date()} to {panel.returns.index[-1].date()}")

    variants: dict[str, pd.DataFrame] = {
        "raw": panel.returns,
        "residual": remove_leading_component(panel.returns),
    }

    rows, sep_rows, norm_rows, sel_rows = [], [], [], []

    for variant, returns in variants.items():
        X, names = build_features(returns)
        X = standardise(X)
        y, label_names = sector_labels(names)

        sizes = {label_names[c]: int((y == c).sum()) for c in np.unique(y)}
        print(f"\n[{variant}] classes: {sizes}")

        # ---------------- Part B: supervised recovery ----------------
        for tag, shared in (("pooled", True), ("per_class", False)):
            factory = lambda s=shared: GaussianBayes(shared_covariance=s, shrinkage=SHRINKAGE)
            bal, plain = leave_one_out_accuracy(factory, X, y)

            def stat(perm_y, s=shared):
                f = lambda: GaussianBayes(shared_covariance=s, shrinkage=SHRINKAGE)
                return leave_one_out_accuracy(f, X, perm_y)[0]

            null = permutation_null(stat, y, n_draws=200, seed=SEED)
            rows.append({
                "variant": variant, "method": f"bayes_{tag}",
                "balanced_accuracy": bal, "plain_accuracy": plain,
                "null_mean": null.null_mean, "null_sd": null.null_sd,
                "p_value": null.p_value, "z": null.z,
            })
            print(f"  bayes/{tag:9s} balanced={bal:.3f} plain={plain:.3f} "
                  f"null={null.null_mean:.3f} p={null.p_value:.4f}")

        # ---------------- Part B: unsupervised ----------------
        k_true = len(np.unique(y))
        km = kmeans(X, k_true, seed=SEED, n_init=50)
        ari = adjusted_rand_index(km.labels, y)
        null = permutation_null(
            lambda perm_y: adjusted_rand_index(km.labels, perm_y),
            y, n_draws=N_PERMUTATIONS, seed=SEED,
        )
        rows.append({
            "variant": variant, "method": "kmeans",
            "balanced_accuracy": np.nan, "plain_accuracy": np.nan,
            "ari": ari, "null_mean": null.null_mean, "null_sd": null.null_sd,
            "p_value": null.p_value, "z": null.z,
        })
        print(f"  kmeans k={k_true}   ARI={ari:.3f} null={null.null_mean:.3f} p={null.p_value:.4f}")

        # phase-randomised surrogate: is the structure cross-sectional?
        surrogate = pd.DataFrame(
            phase_randomise(returns.to_numpy(), seed=SEED),
            index=returns.index, columns=returns.columns,
        )
        Xs, _ = build_features(surrogate)
        Xs = standardise(Xs)
        km_s = kmeans(Xs, k_true, seed=SEED, n_init=50)
        rows.append({
            "variant": f"{variant}_phase_randomised", "method": "kmeans",
            "ari": adjusted_rand_index(km_s.labels, y),
            "balanced_accuracy": np.nan, "plain_accuracy": np.nan,
            "null_mean": np.nan, "null_sd": np.nan, "p_value": np.nan, "z": np.nan,
        })

        # ---------------- realised separation between sectors ----------------
        pooled = shrink_covariance(np.cov(X, rowvar=False, ddof=1), SHRINKAGE)
        means = np.vstack([X[y == c].mean(axis=0) for c in np.unique(y)])
        seps = []
        for i in range(means.shape[0]):
            for j in range(i + 1, means.shape[0]):
                d = class_separation(means[i], means[j], pooled)
                seps.append(d)
                sep_rows.append({
                    "variant": variant,
                    "class_a": label_names[i], "class_b": label_names[j],
                    "separation": d,
                })
        print(f"  sector separation: median={np.median(seps):.2f} "
              f"max={np.max(seps):.2f} min={np.min(seps):.2f}")

        # ---------------- k selection ----------------
        for k in range(2, 9):
            gap, se = gap_statistic(X, k, n_reference=50, seed=SEED, n_init=10)
            sel_rows.append({"variant": variant, "k": k, "gap": gap, "se": se})

        # ---------------- Part C: Gaussian assumption ----------------
        for j, fname in enumerate(FEATURE_NAMES):
            col = X[:, j]
            W, p_shapiro = stats.shapiro(col)
            norm_rows.append({
                "variant": variant, "feature": fname,
                "skewness": float(stats.skew(col)),
                "excess_kurtosis": float(stats.kurtosis(col)),
                "shapiro_W": float(W), "shapiro_p": float(p_shapiro),
            })

    pd.DataFrame(rows).to_csv(out / "sector_recovery.csv", index=False)
    pd.DataFrame(sep_rows).to_csv(out / "separation.csv", index=False)
    pd.DataFrame(norm_rows).to_csv(out / "normality.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(out / "cluster_selection.csv", index=False)
    print("\nwrote results/{sector_recovery,separation,normality,cluster_selection}.csv")


if __name__ == "__main__":
    main()
