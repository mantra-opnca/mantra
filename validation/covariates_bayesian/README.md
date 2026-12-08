# Bayesian covariate search, and the group LASSO as an optimizer (issues #379, #368)

Does a grouped regularized horseshoe or a Bayesian group LASSO, as a prior on covariate
coefficients, keep weak effects, shrink null ones and predict held-out subjects better than the
conventional searches; and how much does PostRe's draw bank change the answer against a direct fit
of the records? The design follows Pourzanjani and Davis (doi 10.1002/psp4.70198): a
two-compartment infusion, four parameters by ten correlated covariates, sparsity and sample size
varied, every method read as a distribution against the truth. The same page holds the evidence
for `mantra fit --optimizer group-lasso` (issue #368).

The protocol (`protocol.json`) was frozen before the recorded run; the runner refuses to start
under another digest and the verify script checks it. This page's tables and figures are rendered
from `reports/` by `validation/scripts/render_covariates_bayesian.py`. The every-commit slice is
[`README.smoke.md`](README.smoke.md).

## 1. Design, arms and priors

Two grids, one protocol:

- **The paper's grid**: effects of 1, 0.5, 0.25 and 0.05 on the log scale. It is where the
  direct fits and the conventional comparators are read. The bank arms are attempted and their
  failures counted: at these sizes the covariate-free model leaves a log-scale variance near 5 on
  clearance, and its fit is rarely one a bank accepts (section 4).
- **The reduced grid**: every effect at 0.3 of its size, where every pilot base fit qualified. It
  is where the bank is compared with the direct fit.

The arms that do not read a bank (the direct fits, the full model, COSSAC, SCM+ on exact refits,
the exact LASSO, FREM) take their structure from the fit and the request alone (`postre export`
with no `--bank`), so a base fit the bank refuses costs only the bank arms.

<!-- design:start -->
<!-- design:end -->

## 2. Each method against the truth

Bias and mean-square error of the estimate over every relationship; Type 1 and Type 2 error of
the selection; Type S and Type M error of what was selected; the gain in held-out log predictive
density over the covariate-free model on the cell's test set (`mantra held-out-density`, one
estimator for posterior draws and for point estimates). An arm that failed in a replicate is
counted in "ran" and enters no average.

<!-- metrics:start -->
<!-- metrics:end -->

### Interval coverage by effect size

A selection arm's interval is conditional on its selection and is labelled so.

<!-- coverage:start -->
<!-- coverage:end -->

## 3. The bank against the direct fit

Each relationship's posterior mean on the bank, as a z-score against the direct fit's posterior
(the difference over the direct fit's standard deviation), the ratio of the standard deviations,
and whether the two select the same relationships. "Held as the bank" is the direct fit with the
nuisance coordinates a bank holds held at the base fit, which isolates the recycling from the
difference in what is sampled.

<!-- paired:start -->
<!-- paired:end -->

## 4. Where a bank exists

<!-- bank:start -->
<!-- bank:end -->

## 5. Samplers

Metropolis-within-Gibbs is the main sampler of both priors in every cell. NUTS (target acceptance
0.99; at the default 0.8 the horseshoe's funnel gave 14% divergent transitions in the calibration
pilot) is a cross-check on the smallest cells' first replicates.

<!-- samplers:start -->
<!-- samplers:end -->

## 6. The group LASSO as a catalog optimizer (issue #368)

`postre lasso --exact` chooses the penalty by cross-validation; `mantra fit --optimizer
group-lasso` at that penalty is then compared with the path's own solution. A penalty with no fit
on a training fold is counted.

<!-- lasso:start -->
<!-- lasso:end -->

## 7. Calibration of the samplers

Simulation-based calibration on a one-compartment model with two coefficient groups: prior draws
from `ShrinkagePrior::draw`, rank statistics of every population coordinate and hyperparameter,
and a control arm whose prior is deliberately wrong (the global scale a tenth of the declared
one), which the same test must catch.

<!-- sbc:start -->
<!-- sbc:end -->
