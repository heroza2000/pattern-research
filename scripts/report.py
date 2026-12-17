"""Per-sector detail behind the headline accuracy, and the summary tables.

A balanced accuracy of 0.35 across eight classes can be one classifier doing
moderately well everywhere or one class carrying the whole number. This
script says which, by reporting leave-one-out recall per sector alongside the
class sizes, and writes the tables the paper quotes.

Writes results/per_sector.csv and prints FINDINGS-style summaries.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pattern.classify import GaussianBayes  # noqa: E402
from pattern.data import (  # noqa: E402
    build_features,
    load_panel,
    remove_leading_component,
    sector_labels,
)
from pattern.validate import confusion  # noqa: E402

SHRINKAGE = 0.20
PANEL = ROOT / "data" / "close_wide.csv"


def standardise(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)


def loo_predictions(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    pred = np.empty(n, dtype=int)
    for i in range(n):
        keep = np.ones(n, dtype=bool)
        keep[i] = False
        model = GaussianBayes(shared_covariance=True, shrinkage=SHRINKAGE)
        model.fit(X[keep], y[keep])
        pred[i] = int(model.predict(X[i : i + 1])[0])
    return pred


def main() -> None:
    panel = load_panel(PANEL)
    rows = []

    for variant, returns in (
        ("raw", panel.returns),
        ("residual", remove_leading_component(panel.returns)),
    ):
        X, names = build_features(returns)
        X = standardise(X)
        y, label_names = sector_labels(names)
        pred = loo_predictions(X, y)

        print(f"\n=== {variant} ===")
        print(f"{'sector':14s} {'n':>3s} {'recall':>7s} {'as_semis':>9s}")
        semis_idx = label_names.index("semis") if "semis" in label_names else -1

        for c in np.unique(y):
            mask = y == c
            recall = float((pred[mask] == c).mean())
            as_semis = float((pred[mask] == semis_idx).mean()) if semis_idx >= 0 else np.nan
            rows.append({
                "variant": variant, "sector": label_names[c],
                "n": int(mask.sum()), "recall": recall, "misread_as_semis": as_semis,
            })
            print(f"{label_names[c]:14s} {int(mask.sum()):3d} {recall:7.3f} {as_semis:9.3f}")

        M = confusion(y, pred)
        print("\nconfusion (rows true, cols predicted):")
        print(pd.DataFrame(M, index=label_names, columns=label_names).to_string())

    pd.DataFrame(rows).to_csv(ROOT / "results" / "per_sector.csv", index=False)
    print("\nwrote results/per_sector.csv")


if __name__ == "__main__":
    main()
