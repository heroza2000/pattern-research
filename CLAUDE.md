# Working rules for this repository

## What this project is

A pattern-recognition study on the universe shared by the companion
repositories [SSRN 7822378, 7822998, 7823378, 7826598]. It asks what a
Bayes rule and a dispersion-minimising clustering actually recover, first
where the classes are planted and known, then where they are the sectors
of 78 real equities.

Like TECHINT and unlike the others, half of this study has ground truth.
Use it. Any claim about the real data that could instead be measured on
planted data should be measured on planted data first.

## The rule that matters most

**Declare the recovery criteria before running, and never move them.**

    supervised    recovered <=> balanced accuracy >= 0.70
    unsupervised  recovered <=> adjusted Rand index >= 0.50

The temptation after seeing a 0.351 is to decide that beating a
permutation null at z = 7.4 is what "recovered" should have meant. It is
not. Detectable and recoverable are different claims and the paper keeps
them apart.

## Non-negotiables

1. **No partition is evidence of itself.** k-means returns k clusters on
   isotropic noise, with a finite dispersion and a respectable
   silhouette. `tests/test_cluster_and_data.py` pins this. Every cluster
   number in this repository is reported against a null in which no
   clusters exist, and there are two different nulls because they answer
   different questions: permutation asks whether the class sizes alone
   could do it, phase randomisation asks whether the structure is in the
   cross-section or in each series separately.

2. **Report separation alongside any partition.** The Mahalanobis
   distance between class means is the one number that says whether
   recovery was geometrically available. Part B's headline result is
   explained by it: median sector separation 2.03, against the ~3.0 that
   Part A says this sample size needs. Without that number the result
   reads as an estimator failure.

3. **Balanced accuracy, never plain accuracy.** The classes run from 25
   members to 3. Calling every name a semiconductor scores 0.32 plain and
   learns nothing. `test_balanced_accuracy_punishes_predicting_the_majority`
   pins the distinction.

4. **Train and test must come from the same configuration.** The first
   version of `run_recovery.py` drew them with two seeds, which silently
   re-drew the class means and the covariance as well as the noise, and
   reported the Bayes rule pinned at chance for every separation. It
   looked like a finding about classifiers. Check that a harness change
   has not moved what is being compared before believing a flat result.

5. **Shrinkage is a precondition, not a refinement.** Classes with fewer
   members than features have no estimable covariance. `gamma = 0.20` is
   fixed in advance and reported with every result that depends on it.
   `mahalanobis` raises on a non-positive-definite covariance rather than
   returning a plausible number.

6. **An aggregate that does not move is not evidence that nothing
   happened.** Removing the market factor changed balanced accuracy by
   0.017 and changed which sectors are identifiable completely. Always
   look at the per-class breakdown before concluding a control did
   nothing.

## Expectations that were wrong

Two predictions were recorded before the runs and both failed:

- that heavy tails would degrade the Gaussian-assuming rule (they
  improved it);
- that sector structure would dissolve under the factor control the way
  lead-lag structure did (it did not move).

Both are in the paper as stated predictions that failed. Keep them there.
A study that only reports the predictions that held is not reporting
predictions.
