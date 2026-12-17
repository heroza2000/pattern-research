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

**Added flexibility costs more than it buys — in both halves.** Pooling one
covariance beats fitting one per class at every grid point tested, by up to
0.104 balanced accuracy. The same holds unsupervised: a Gaussian mixture with
full covariances reaches ARI 0.390 at separation 4.0 where plain k-means
reaches 0.576, because three components in ten dimensions means 165
covariance parameters from 75 observations.

**Heavy tails do not cost anything.** Drawn from a multivariate t with four
degrees of freedom at matched covariance and separation, the Gaussian-assuming
rule gets *better*, 0.691 to 0.760. This contradicted the expectation recorded
before the run, and a non-parametric classifier confirms it on the real data
by matching the Gaussian rule to within 0.025.

**Nothing recovers the sectors, and it is not the estimator's fault.** Across
six estimators — parametric and non-parametric, supervised and unsupervised —
every result beats its permutation null decisively (z from 5.8 to 13.7) and
none reaches the criteria. The supervised four span 0.451–0.489; the
unsupervised three span 0.244–0.262. The limit is geometric: median separation
between sector means is 2.03, where this sample size needs about 3.0.

**One earlier conclusion of ours did not survive the robustness pass.** Under
the eight-class grouping as given, the market factor appeared to account for
almost none of the recoverable structure — 0.351 to 0.334. That was an
artifact of an unlearnable three-member class and a split that separates
semiconductor manufacturers from semiconductor manufacturers. Repaired, the
factor accounts for **29% of supervised recovery and 56% of cluster
agreement** — large, though still short of the 95% it accounted for in
lead-lag structure on the same panel.

Full detail in [`FINDINGS.txt`](FINDINGS.txt), including the correction; the
argument is in [`paper/`](paper/).

## Layout

```
src/pattern/
    classify.py    Gaussian Bayes rule, Mahalanobis distance, k-NN, shrinkage
    cluster.py     Lloyd's algorithm, Ward, Gaussian mixture, dispersion, gap
    simulate.py    planted classes at controlled separation; heavy-tailed variant
    validate.py    ARI, balanced accuracy, permutation and phase-randomised nulls
    data.py        panel loading, features, leading-component removal
    universe.py    the symbol list, shared verbatim with the companion studies

scripts/
    run_recovery.py             Part A: the planted-class sweep
    run_estimator_comparison.py all six estimators on planted classes
    run_sectors.py              Parts B and C: real data, nulls, normality
    run_robustness.py           labels, estimators, feature sensitivity
    report.py                   per-sector recall and confusion matrices
    make_figures.py             the six figures

results/    every CSV the paper quotes
figures/    PNG and PDF
paper/      paper.html + ieee.css -> PDF
tests/      26 tests
```

## Running it

```bash
pip install -e ".[dev]"
python scripts/run_recovery.py              # ~4 min, 10,200 replications
python scripts/run_estimator_comparison.py  # ~2 min
python scripts/run_sectors.py               # ~3 min
python scripts/run_robustness.py            # ~5 min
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
k-means, Ward and the mixture each partition structureless noise into k groups
with finite dispersion — the property that makes every null in this study
necessary. One test pins a trade-off rather than a property: the Mahalanobis
metric is scale-invariant, and shrinkage breaks that invariance, which is why
features are standardised before classification.

## Limitations worth knowing before citing

One name is one observation, so the real sample size is 78, not 2,513. That is
the binding constraint on everything in Part B.

The sector grouping is coarse and was not designed for this. The two worst
defects are repaired and reported both ways, but merging mega-cap technology
into semiconductors fixes the clearest incoherence rather than the general
problem that a hand-written grouping is not a standard classification. A
replication against GICS is the obvious next step and is not done here.

Requiring complete history drops six of 84 names, which is exactly the subset
whose history is unusual.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT. See [`LICENSE`](LICENSE).

© 2026 Hero Ozagho, Ozagho Innovations LLC
