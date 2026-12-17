"""Loading the panel and turning it into the feature matrix the study classifies.

The panel is the same one used by the companion studies: daily closes for the
universe in :mod:`pattern.universe` over ten years. Nothing here fetches from
the network; the panel is read from disk so that a run is reproducible from
cached data.

Two feature matrices are built from the same returns, and the difference
between them is the whole point of the real-data half of the study:

``raw``
    features computed on daily log returns as they come.

``residual``
    features computed on returns after the leading principal component has
    been projected out, a single common factor removed from every name.

Any structure that appears in ``raw`` and not in ``residual`` was market
exposure wearing the costume of a category.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .universe import NON_SINGLE_NAME, SECTORS, UNRESOLVED

__all__ = [
    "FEATURE_NAMES",
    "Panel",
    "FeatureMatrix",
    "load_panel",
    "build_features",
    "remove_leading_component",
    "sector_labels",
]


#: Features computed per name from its ten-year return series. Each is a
#: single number summarising the whole series, so a name is one observation
#: in feature space, not one observation per day.
FEATURE_NAMES: tuple[str, ...] = (
    "mean_return",
    "volatility",
    "skewness",
    "excess_kurtosis",
    "autocorr_lag1",
    "vol_of_vol",
    "downside_share",
    "max_drawdown",
    "beta_to_mean",
    "idio_share",
)


@dataclass(frozen=True)
class Panel:
    """Daily closes and the log returns derived from them."""

    dates: pd.DatetimeIndex
    closes: pd.DataFrame
    returns: pd.DataFrame

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.returns.columns)

    def __len__(self) -> int:
        return len(self.returns)


@dataclass(frozen=True)
class FeatureMatrix:
    """One row per name, one column per feature, with labels alongside."""

    X: np.ndarray
    names: tuple[str, ...]
    feature_names: tuple[str, ...]
    labels: np.ndarray
    label_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.X.shape[0] != len(self.names):
            raise ValueError("one row per name")
        if self.X.shape[1] != len(self.feature_names):
            raise ValueError("one column per feature")
        if self.labels.shape[0] != len(self.names):
            raise ValueError("one label per name")

    @property
    def n_classes(self) -> int:
        return len(self.label_names)


def load_panel(
    path: str | Path,
    *,
    drop_non_single_names: bool = True,
    require_complete: bool = True,
) -> Panel:
    """Read the wide close panel and derive log returns.

    ``require_complete`` keeps only names with no missing close over the whole
    window. On this panel that is 78 of 84, and the six it drops are names that
    listed or were acquired partway through. Dropping them is a choice with a
    cost -- it removes exactly the names whose history is unusual -- and the
    study reports results on the complete set rather than imputing.
    """
    frame = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    dates = pd.DatetimeIndex(frame["date"])
    closes = frame.drop(columns=["date"])
    closes.index = dates

    drop: set[str] = set()
    if drop_non_single_names:
        drop |= set(NON_SINGLE_NAME) | set(UNRESOLVED)
    closes = closes.drop(columns=[c for c in drop if c in closes.columns])

    if require_complete:
        complete = [c for c in closes.columns if closes[c].notna().all()]
        closes = closes[complete]

    returns = np.log(closes).diff().iloc[1:]
    return Panel(dates=dates, closes=closes, returns=returns)


def remove_leading_component(returns: pd.DataFrame) -> pd.DataFrame:
    """Project the leading principal component out of every name's returns.

    The component is taken from the correlation matrix of the returns rather
    than the covariance matrix, so a single high-variance name cannot define
    it. Each series is standardised, the first eigenvector is removed, and the
    series is rescaled to its original standard deviation so that features
    measured in return units stay comparable with the raw case.
    """
    values = returns.to_numpy(dtype=float)
    mu = values.mean(axis=0, keepdims=True)
    sd = values.std(axis=0, ddof=1, keepdims=True)
    z = (values - mu) / sd

    # Leading eigenvector of the correlation matrix.
    corr = np.corrcoef(z, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(corr)
    leading = eigvecs[:, int(np.argmax(eigvals))]

    scores = z @ leading                      # one number per day
    residual_z = z - np.outer(scores, leading)
    residual = residual_z * sd + mu
    return pd.DataFrame(residual, index=returns.index, columns=returns.columns)


def _max_drawdown(log_returns: np.ndarray) -> float:
    equity = np.cumsum(log_returns)
    peak = np.maximum.accumulate(equity)
    return float(np.max(peak - equity))


def _features_for_one(series: np.ndarray, market: np.ndarray) -> list[float]:
    r = series
    n = r.size
    sd = float(r.std(ddof=1))
    centred = r - r.mean()

    skew = float((centred**3).mean() / sd**3) if sd > 0 else 0.0
    kurt = float((centred**4).mean() / sd**4 - 3.0) if sd > 0 else 0.0

    if n > 2 and sd > 0:
        ac1 = float(np.corrcoef(r[:-1], r[1:])[0, 1])
    else:
        ac1 = 0.0

    # Volatility of volatility, on non-overlapping 21-day blocks.
    usable = (n // 21) * 21
    if usable >= 63:
        blocks = r[:usable].reshape(-1, 21).std(axis=1, ddof=1)
        vov = float(blocks.std(ddof=1) / blocks.mean()) if blocks.mean() > 0 else 0.0
    else:
        vov = 0.0

    downside = float((r < 0).mean())

    # Market exposure and the share of variance it leaves unexplained.
    var_m = float(market.var(ddof=1))
    beta = float(np.cov(r, market, ddof=1)[0, 1] / var_m) if var_m > 0 else 0.0
    resid = r - beta * market
    idio = float(resid.var(ddof=1) / r.var(ddof=1)) if r.var(ddof=1) > 0 else 1.0

    return [
        float(r.mean()),
        sd,
        skew,
        kurt,
        ac1,
        vov,
        downside,
        _max_drawdown(r),
        beta,
        idio,
    ]


def build_features(returns: pd.DataFrame) -> tuple[np.ndarray, tuple[str, ...]]:
    """Summarise each name's return series into one row of features.

    The market proxy is the cross-sectional mean return per day, computed from
    the same frame, so the ``residual`` matrix uses a market built from
    residual returns rather than borrowing the raw one.
    """
    values = returns.to_numpy(dtype=float)
    market = values.mean(axis=1)
    rows = [_features_for_one(values[:, j], market) for j in range(values.shape[1])]
    return np.asarray(rows, dtype=float), tuple(returns.columns)


def sector_labels(names: tuple[str, ...]) -> tuple[np.ndarray, tuple[str, ...]]:
    """Map names onto the coarse sector grouping, as integer class labels.

    Sectors with fewer members than a covariance in this dimension can be
    estimated from are not merged or dropped here; that judgement belongs to
    the study, which reports how many names each class has.
    """
    lookup: dict[str, str] = {}
    for sector, members in SECTORS.items():
        for sym in members:
            lookup[sym] = sector

    present = [lookup.get(n, "unlabelled") for n in names]
    label_names = tuple(sorted(set(present)))
    index = {name: i for i, name in enumerate(label_names)}
    labels = np.asarray([index[p] for p in present], dtype=int)
    return labels, label_names
