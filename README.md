# PATTERN

**Statistical decision theory for classifying equity return series into latent
categories.** Fifth in a series of studies on one shared universe of US
equities; the companions are
[causal-inference-research](https://github.com/heroza2000/causal-inference-research),
[masint-research](https://github.com/heroza2000/masint-research),
[finint-research](https://github.com/heroza2000/finint-research) and
[techint-research](https://github.com/heroza2000/techint-research).

---

## The question

An observation is assigned to the class with the highest posterior,
`w*(x) = argmax_i p(x|w_i) P(w_i)`. Under Gaussian class-conditionals that
rule reduces to a Mahalanobis distance corrected by the class prior. Where
the classes are unknown, structure is recovered instead by minimising
within-cluster dispersion.

What does that machinery actually recover, when the observations are equity
return series and the latent categories are sectors?

The study has two halves. In the first the classes are **planted** — known
means, known covariance, known Mahalanobis separation — so recovery is
measured rather than argued. In the second the same estimators are turned on
**78 real names over 2,513 trading days** and asked to recover sector
membership, first from raw returns and then with the leading principal
component projected out.

## Criteria, fixed before the study ran

```
supervised     recovered  <=>  balanced accuracy >= 0.70
unsupervised   recovered  <=>  adjusted Rand index >= 0.50
```

Both are lenient on purpose, and neither was moved afterwards. A
configuration that fails them has not been classified imprecisely; its
categories have not been recovered.

## What the study found

**Labels are worth about two Mahalanobis units.** The supervised rule
recovers planted classes from separation 2–3; k-means needs 4, and raising
the sample from 25 per class to 200 does not close the gap. More data does
not substitute for knowing what the classes are.

**The more flexible boundary is the worse estimator.** Pooling one covariance
across classes beats fitting one per class at every grid point tested — by
0.027 balanced accuracy at two features and ten per class, widening to 0.104
at twenty features, and still 0.060 at 200 per class.

**Heavy tails do not cost anything.** Drawn from a multivariate t with four
degrees of freedom at matched covariance and separation, the Gaussian-assuming
rule gets *better*, 0.691 to 0.760. This contradicted the expectation recorded
before the run. The assumption behind the discriminant is false on return data
and being wrong about it is not, by itself, expensive.

**Sector structure survives the factor control.** Balanced accuracy moves from
0.351 to 0.334 when the common market factor is removed. The companion
lead-lag study lost 95% of its structure to the identical control on the same
panel. This also contradicted the expectation recorded before the run.

**But the stable aggregate hides a complete reshuffle.** Healthcare falls from
0.625 recall to 0.125 and industrials from 0.500 to 0.000; financials and
software roughly double. Semiconductors sit at exactly 19 of 25 in both.

**And nothing is recovered.** Every real-data number beats its permutation
null decisively (z = 7.4, 4.9, 8.4, 6.6) and none reaches the criteria. Sector
membership is detectable in the shape of a return series and is not
recoverable from it. The reason is geometric: median separation between sector
means is 2.03, and 43% of pairs fall below 2.0.

Full detail in [`FINDINGS.txt`](FINDINGS.txt); the argument is in
[`paper/`](paper/).

## Layout

```
src/pattern/
    classify.py    Gaussian Bayes rule, Mahalanobis distance, shrinkage
    cluster.py     Lloyd's algorithm, within-cluster dispersion, gap statistic
    simulate.py    planted classes at controlled separation; heavy-tailed variant
    validate.py    ARI, balanced accuracy, permutation and phase-randomised nulls
    data.py        panel loading, features, leading-component removal
    universe.py    the symbol list, shared verbatim with the companion studies

scripts/
    run_recovery.py   Part A: the planted-class sweep
    run_sectors.py    Parts B and C: real data, nulls, normality
    report.py         per-sector recall and confusion matrices
    make_figures.py   the four figures

results/    every CSV the paper quotes
figures/    PNG and PDF
paper/      paper.html + ieee.css -> PDF
tests/      20 tests
```

## Running it

```bash
pip install -e ".[dev]"
python scripts/run_recovery.py     # ~4 min, 10,200 replications
python scripts/run_sectors.py      # ~3 min
python scripts/report.py
python scripts/make_figures.py
pytest -q
```

The panel is cached in `data/close_wide.csv`; nothing fetches from the
network.

## What the tests pin

Not that the code runs — that the estimators mean what the paper says they
mean. Measured Bayes error matches `Phi(-D/2)` to within 0.03 at three
separations. Mahalanobis distance is invariant to multiplying one feature by
1000 and another by 0.001. Shrinkage turns a singular five-observations-in-ten-
dimensions covariance into a usable one, and the unshrunk version raises
rather than silently returning a number. The prior moves the boundary. And
k-means partitions structureless noise into k groups with finite dispersion —
the property that makes every null in this study necessary.

## Limitations worth knowing before citing

One name is one observation, so the real sample size is 78, not 2,513. That is
the binding constraint on everything in Part B.

The sector grouping is coarse and was not designed for this. Mega-cap
technology is never once recovered and three of its eight names are classified
as semiconductors — that boundary is an artifact of the grouping, not a
distinction the returns support. The three-member "other" class cannot support
a covariance; it is reported rather than dropped so the class count stays
honest.

Requiring complete history drops six of 84 names, which is exactly the subset
whose history is unusual.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT. See [`LICENSE`](LICENSE).

© 2026 Hero Ozagho, Ozagho Innovations LLC
