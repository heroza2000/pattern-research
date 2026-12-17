"""Four figures. Each carries one claim the paper makes.

House style follows the companion repositories: one panel per claim, a
recessive grid, direct labels rather than legends where the series can be
named in place, and a blue/vermillion/grey palette that stays separable
under the common forms of colour vision deficiency and in print.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

R, FIGS = ROOT / "results", ROOT / "figures"

BLUE, VERM, GREEN, GREY = "#1f5fa8", "#c0471f", "#4a7a35", "#8a8a8a"
INK, GRID = "#222222", "#d9d9d9"

ARI_THRESHOLD = 0.50
BALANCED_THRESHOLD = 0.70

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name: str, dpi: int) -> None:
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}.png")


def fig1_gap(dpi: int) -> None:
    """Labels are worth about two Mahalanobis units."""
    v = pd.read_csv(R / "recovery_verdicts.csv")
    g = v[(v.distribution == "gaussian") & (v.p == 10)]

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.axhline(BALANCED_THRESHOLD, color=BLUE, lw=0.7, ls="--", alpha=0.7)
    ax.axhline(ARI_THRESHOLD, color=VERM, lw=0.7, ls="--", alpha=0.7)

    for n, style in ((25, "-"), (200, ":")):
        s = g[g.n_per_class == n].sort_values("separation")
        ax.plot(s.separation, s.lda_balanced, style, color=BLUE, lw=1.8,
                marker="o", ms=4, mec="white", mew=0.7)
        ax.plot(s.separation, s.kmeans_ari, style, color=VERM, lw=1.8,
                marker="s", ms=4, mec="white", mew=0.7)

    s25 = g[g.n_per_class == 25].sort_values("separation")
    ax.annotate("Bayes, balanced accuracy", (s25.separation.iloc[-1], s25.lda_balanced.iloc[-1]),
                xytext=(-6, 10), textcoords="offset points", ha="right",
                fontsize=8, color=BLUE)
    ax.annotate("k-means, adjusted Rand", (s25.separation.iloc[-1], s25.kmeans_ari.iloc[-1]),
                xytext=(-6, -16), textcoords="offset points", ha="right",
                fontsize=8, color=VERM)
    # Both threshold labels sit below their lines in the one band of the
    # panel no curve passes through.
    ax.text(2.45, BALANCED_THRESHOLD - 0.052, "recovery threshold, supervised",
            fontsize=6.5, color=BLUE)
    ax.text(2.45, ARI_THRESHOLD - 0.052, "recovery threshold, unsupervised",
            fontsize=6.5, color=VERM)
    ax.text(4.0, 0.06, "solid: 25 per class\ndotted: 200 per class",
            fontsize=6.5, color=GREY, ha="right")

    ax.set_xlabel("Mahalanobis separation between class means")
    ax.set_ylabel("recovery")
    ax.set_ylim(-0.05, 1.02)
    ax.set_xlim(0.3, 4.2)
    save(fig, "fig1_supervision_gap", dpi)


def fig2_covariance_cost(dpi: int) -> None:
    """Estimating one covariance per class costs more than the flexibility buys."""
    v = pd.read_csv(R / "recovery_verdicts.csv")
    g = v[(v.distribution == "gaussian") & (v.separation == 2.0)]

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for n, alpha in ((10, 1.0), (50, 0.55)):
        s = g[g.n_per_class == n].sort_values("p")
        ax.plot(s.p, s.lda_balanced, "-", color=BLUE, lw=1.8, alpha=alpha,
                marker="o", ms=4, mec="white", mew=0.7)
        ax.plot(s.p, s.qda_balanced, "-", color=VERM, lw=1.8, alpha=alpha,
                marker="s", ms=4, mec="white", mew=0.7)

    # Four lines across two encodings are past what direct labels on the
    # curves can carry, so the names go in the right margin instead.
    s10 = g[g.n_per_class == 10].sort_values("p")
    ax.annotate("pooled covariance\n(linear boundary)",
                (s10.p.iloc[-1], s10.lda_balanced.iloc[-1]),
                xytext=(10, 0), textcoords="offset points", ha="left", va="center",
                fontsize=8, color=BLUE)
    ax.annotate("one covariance per class\n(quadratic boundary)",
                (s10.p.iloc[-1], s10.qda_balanced.iloc[-1]),
                xytext=(10, 2), textcoords="offset points", ha="left", va="bottom",
                fontsize=8, color=VERM)
    ax.text(2.2, 0.465, "dark: 10 per class\nlight: 50 per class",
            fontsize=6.5, color=GREY)

    ax.set_xlabel("features (p)")
    ax.set_ylabel("balanced accuracy at separation 2.0")
    ax.set_xticks([2, 5, 10, 20])
    ax.set_xlim(1.4, 36)
    ax.set_ylim(0.43, 0.77)
    save(fig, "fig2_covariance_cost", dpi)


def fig3_sector_reshuffle(dpi: int) -> None:
    """The aggregate barely moves; the composition changes completely."""
    s = pd.read_csv(R / "per_sector.csv")
    raw = s[s.variant == "raw"].set_index("sector")
    res = s[s.variant == "residual"].set_index("sector")
    order = raw.sort_values("recall", ascending=True).index.tolist()

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ypos = np.arange(len(order))

    # Two sectors move not at all between the variants. Offsetting the pair
    # within its row keeps both points visible instead of one hiding the
    # other, which would read as a missing measurement.
    off = 0.15
    for i, sec in enumerate(order):
        a, b = raw.loc[sec, "recall"], res.loc[sec, "recall"]
        ax.plot([a, b], [i + off, i - off], "-", color=GREY, lw=1.2, zorder=1)
        ax.scatter(a, i + off, s=46, color=BLUE, zorder=3, edgecolors="white", linewidths=0.8)
        ax.scatter(b, i - off, s=46, color=VERM, zorder=3, edgecolors="white", linewidths=0.8)

    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{s}  (n={int(raw.loc[s, 'n'])})" for s in order], fontsize=8)
    ax.set_xlabel("leave-one-out recall")
    ax.set_xlim(-0.04, 1.0)
    ax.grid(axis="y", visible=False)

    # Anchor on the widest-moving sector, not the top row, where the two
    # points coincide and an arrowless label would point at nothing.
    spread = (raw["recall"] - res["recall"]).abs()
    anchor = order.index(spread.idxmax())
    ax.annotate("raw returns", (raw.loc[order[anchor], "recall"], anchor + off),
                xytext=(14, 12), textcoords="offset points", ha="left",
                fontsize=8, color=BLUE)
    ax.annotate("market factor removed", (res.loc[order[anchor], "recall"], anchor - off),
                xytext=(-10, -18), textcoords="offset points", ha="left",
                fontsize=8, color=VERM)
    ax.set_ylim(-0.7, len(order) - 0.3)
    save(fig, "fig3_sector_reshuffle", dpi)


def fig4_separation(dpi: int) -> None:
    """Where the real sectors sit on the recovery curve."""
    sep = pd.read_csv(R / "separation.csv")
    raw = sep[sep.variant == "raw"]
    v = pd.read_csv(R / "recovery_verdicts.csv")
    curve = v[(v.distribution == "gaussian") & (v.p == 10) &
              (v.n_per_class == 25)].sort_values("separation")

    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ax.plot(curve.separation, curve.lda_balanced, "-", color=BLUE, lw=1.8,
            marker="o", ms=4, mec="white", mew=0.7, zorder=3)
    ax.axhline(BALANCED_THRESHOLD, color=BLUE, lw=0.7, ls="--", alpha=0.6)

    ax2 = ax.twinx()
    ax2.hist(raw.separation, bins=np.arange(0.4, 3.2, 0.2), color=GREEN,
             alpha=0.30, zorder=1)
    ax2.set_ylabel("sector pairs", color=GREEN, fontsize=8)
    ax2.tick_params(axis="y", colors=GREEN, labelsize=8)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(GREEN)

    med = float(raw.separation.median())
    ax.axvline(med, color=GREEN, lw=1.0, ls="-")
    ax.annotate(f"median sector pair\nD = {med:.2f}", (med, 0.93),
                xytext=(6, 0), textcoords="offset points", fontsize=7.5, color=GREEN)
    ax.annotate("three equidistant planted classes,\n25 per class, 10 features",
                (4.15, 0.34), fontsize=7.5, color=BLUE, ha="right")

    ax.set_xlabel("Mahalanobis separation")
    ax.set_ylabel("balanced accuracy", color=BLUE)
    ax.set_xlim(0.3, 4.2)
    ax.set_ylim(0, 1.0)
    save(fig, "fig4_separation", dpi)


def fig5_estimator_agreement(dpi: int) -> None:
    """Six estimators, one answer. The result is not estimator-specific."""
    r = pd.read_csv(R / "robustness.csv")
    g = r[r.grouping == "merged"]
    order = ["bayes_pooled", "bayes_per_class", "knn5_mahalanobis", "knn5_euclidean",
             "gmm_full", "ward", "kmeans"]
    pretty = {"bayes_pooled": "Bayes, pooled", "bayes_per_class": "Bayes, per class",
              "knn5_mahalanobis": "5-NN, Mahalanobis", "knn5_euclidean": "5-NN, Euclidean",
              "gmm_full": "Gaussian mixture", "ward": "Ward linkage", "kmeans": "k-means"}

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    off = 0.15
    for i, est in enumerate(order):
        row_raw = g[(g.estimator == est) & (g.variant == "raw")].iloc[0]
        row_res = g[(g.estimator == est) & (g.variant == "residual")].iloc[0]
        ax.plot([row_raw.score, row_res.score], [i + off, i - off], "-", color=GREY, lw=1.2, zorder=1)
        ax.scatter(row_raw.score, i + off, s=46, color=BLUE, zorder=3,
                   edgecolors="white", linewidths=0.8)
        ax.scatter(row_res.score, i - off, s=46, color=VERM, zorder=3,
                   edgecolors="white", linewidths=0.8)
        if i == 0:
            ax.annotate("raw returns", (row_raw.score, i + off), xytext=(10, 8),
                        textcoords="offset points", fontsize=8, color=BLUE)
            ax.annotate("market factor removed", (row_res.score, i - off), xytext=(-10, -16),
                        textcoords="offset points", fontsize=8, color=VERM, ha="right")

    # Row 0 renders at the bottom, so the supervised block is the lower one.
    ax.axhline(3.5, color=INK, lw=0.6, ls=":")
    ax.text(0.40, 3.60, "unsupervised  (adjusted Rand)", fontsize=7, color=GREY)
    ax.text(0.02, 3.22, "supervised  (balanced accuracy)", fontsize=7, color=GREY)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([pretty[e] for e in order], fontsize=8)
    ax.set_xlabel("recovery of merged sector labels")
    ax.set_xlim(0, 0.62)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.grid(axis="y", visible=False)
    save(fig, "fig5_estimator_agreement", dpi)


def fig6_labels_and_factor(dpi: int) -> None:
    """How much of the earlier null result was the labels."""
    r = pd.read_csv(R / "robustness.csv")
    schemes = ["all8", "no_small", "merged"]
    names = {"all8": "all 8", "no_small": "drop n=3", "merged": "+ merge"}
    x = np.arange(len(schemes))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.4), sharex=True)
    for ax, est, lab in ((ax1, "bayes_pooled", "balanced accuracy"),
                         (ax2, "kmeans", "adjusted Rand index")):
        raw = [r[(r.grouping == s) & (r.estimator == est) & (r.variant == "raw")].score.iloc[0]
               for s in schemes]
        res = [r[(r.grouping == s) & (r.estimator == est) & (r.variant == "residual")].score.iloc[0]
               for s in schemes]
        ax.plot(x, raw, "-o", color=BLUE, lw=1.8, ms=5, mec="white", mew=0.8)
        ax.plot(x, res, "-s", color=VERM, lw=1.8, ms=5, mec="white", mew=0.8)
        for i in range(len(schemes)):
            ax.annotate("", xy=(i, res[i]), xytext=(i, raw[i]),
                        arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
        ax.set_xticks(x)
        ax.set_xticklabels([names[s] for s in schemes], fontsize=7.5)
        ax.set_xlabel("sector grouping", fontsize=8)
        ax.set_ylabel(lab, fontsize=8)
        ax.set_ylim(0, max(raw) * 1.35)
        ax.tick_params(labelsize=8)

    ax1.annotate("raw", (2, 0.489), xytext=(-4, 9), textcoords="offset points",
                 fontsize=8, color=BLUE, ha="right")
    ax1.annotate("factor removed", (2, 0.346), xytext=(-4, -18), textcoords="offset points",
                 fontsize=8, color=VERM, ha="right")
    fig.tight_layout()
    save(fig, "fig6_labels_and_factor", dpi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()
    print("writing figures")
    fig1_gap(args.dpi)
    fig2_covariance_cost(args.dpi)
    fig3_sector_reshuffle(args.dpi)
    fig4_separation(args.dpi)
    fig5_estimator_agreement(args.dpi)
    fig6_labels_and_factor(args.dpi)


if __name__ == "__main__":
    main()
