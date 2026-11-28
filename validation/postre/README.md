# Likelihood-surface covariate identification (issue #318)

**Maturity: research.** `docs/postre.md` is the decision record; `protocol.json` is the draft
preregistration (frozen at Gate 1). This page is the Layer B simulation: populations simulated by
NumPy alone (`score_study_common.simulate_population`, a closed-form one-compartment IV bolus with
log-normal clearance and volume and a combined error), the null model fitted by `mantra fit`, and
five methods run on one dictionary of five covariate–parameter pairs (CL by WT, AGE, BSA and SEX;
V by WT; each linear on its chart or by treatment contrasts):

- PostRe, arm G: `mantra postre bank|select|refit` with the Gaussian-MAP reference (scale 0.5) and
  Laplace draws;
- PostRe, arm H: the same with the grouped regularized horseshoe reference (`tau_0` 0.05, slab 1,
  four chains, 1000 warm-up) sampled by NUTS;
- stepwise covariate modelling by direct fitting: forward at chi-square 3.84 and backward at 6.63,
  every model fitted by `mantra fit` from the dictionary's own `add_covariate_term` operations;
- empirical-Bayes regression: each subject's conditional mode regressed on the same columns, forward
  OLS at p < 0.05 (NumPy);
- the covariate score screen (issue #85), Laplace expected information, alpha 0.05, no multiplicity
  adjustment.

The projection's adequacy rule is a 2-nat loss tolerance in 80% of the draws, plus a held-out
recycled score within `max(SE, 2)` nats of the best over five subject folds. BSA is built from WT
(`0.215 WT^0.5` times log-normal noise), so it is a correlated decoy of a WT effect. Every planned
replicate is in each method's denominator: a replicate whose stage failed counts as failed, with
its reason below. The full tier is `just on-demand postre-study`; the smoke tier
(`README.smoke.md`) runs in `just validation`.

## Figures

<!-- figures:start -->
![Pair recovery by scenario and method (95% Wilson intervals)](assets/recovery.png)

![Recycled against exact frozen-nuisance objective at every refitted structure](assets/fidelity.png)

![The CL~WT coefficient: recycled, frozen-nuisance fit and full refit, against the truth](assets/effect.png)

![Seconds per replicate by stage](assets/cost.png)
<!-- figures:end -->

## Pair recovery

<!-- selection:start -->
| scenario | method | planned | failed or no selection | TPR (pair) | FPR (pair) | exactly the truth |
|---|---|---:|---:|---:|---:|---:|
| `null` | PostRe, arm G (Gaussian MAP) | 20 | 0 |  | 0.460 | 0.000 |
| `null` | PostRe, arm H (horseshoe) | 20 | 0 |  | 0.000 | 1.000 |
| `null` | stepwise, direct fits | 20 | 0 |  | 0.000 | 1.000 |
| `null` | EBE regression | 20 | 0 |  | 0.000 | 1.000 |
| `null` | score screen (#85) | 20 | 0 |  | 0.000 | 1.000 |
| `null_sparse` | PostRe, arm G (Gaussian MAP) | 20 | 1 |  | 0.410 | 0.000 |
| `null_sparse` | PostRe, arm H (horseshoe) | 20 | 1 |  | 0.020 | 0.850 |
| `null_sparse` | stepwise, direct fits | 20 | 1 |  | 0.020 | 0.850 |
| `null_sparse` | EBE regression | 20 | 0 |  | 0.050 | 0.800 |
| `null_sparse` | score screen (#85) | 20 | 0 |  | 0.050 | 0.750 |
| `sex` | PostRe, arm G (Gaussian MAP) | 20 | 0 | 1.000 | 0.362 | 0.000 |
| `sex` | PostRe, arm H (horseshoe) | 20 | 0 | 0.900 | 0.025 | 0.800 |
| `sex` | stepwise, direct fits | 20 | 0 | 0.950 | 0.013 | 0.900 |
| `sex` | EBE regression | 20 | 0 | 1.000 | 0.037 | 0.900 |
| `sex` | score screen (#85) | 20 | 0 | 1.000 | 0.087 | 0.800 |
| `wt_power_025` | PostRe, arm G (Gaussian MAP) | 20 | 0 | 0.650 | 0.412 | 0.000 |
| `wt_power_025` | PostRe, arm H (horseshoe) | 20 | 0 | 0.200 | 0.050 | 0.200 |
| `wt_power_025` | stepwise, direct fits | 20 | 0 | 0.100 | 0.050 | 0.100 |
| `wt_power_025` | EBE regression | 20 | 0 | 0.250 | 0.050 | 0.200 |
| `wt_power_025` | score screen (#85) | 20 | 0 | 0.350 | 0.087 | 0.000 |
| `wt_power_075` | PostRe, arm G (Gaussian MAP) | 20 | 6 | 0.650 | 0.200 | 0.000 |
| `wt_power_075` | PostRe, arm H (horseshoe) | 20 | 0 | 0.700 | 0.087 | 0.700 |
| `wt_power_075` | stepwise, direct fits | 20 | 0 | 0.700 | 0.075 | 0.700 |
| `wt_power_075` | EBE regression | 20 | 0 | 0.750 | 0.087 | 0.700 |
| `wt_power_075` | score screen (#85) | 20 | 0 | 1.000 | 0.275 | 0.000 |
| `wt_power_075_sparse` | PostRe, arm G (Gaussian MAP) | 20 | 0 | 1.000 | 0.325 | 0.000 |
| `wt_power_075_sparse` | PostRe, arm H (horseshoe) | 20 | 0 | 0.750 | 0.062 | 0.700 |
| `wt_power_075_sparse` | stepwise, direct fits | 20 | 0 | 0.700 | 0.062 | 0.700 |
| `wt_power_075_sparse` | EBE regression | 20 | 0 | 0.750 | 0.087 | 0.650 |
| `wt_power_075_sparse` | score screen (#85) | 20 | 0 | 0.950 | 0.300 | 0.000 |
| `wt_step` | PostRe, arm G (Gaussian MAP) | 20 | 2 | 0.750 | 0.425 | 0.000 |
| `wt_step` | PostRe, arm H (horseshoe) | 20 | 0 | 0.550 | 0.050 | 0.550 |
| `wt_step` | stepwise, direct fits | 20 | 0 | 0.600 | 0.025 | 0.600 |
| `wt_step` | EBE regression | 20 | 0 | 0.750 | 0.037 | 0.700 |
| `wt_step` | score screen (#85) | 20 | 0 | 0.850 | 0.275 | 0.100 |
<!-- selection:end -->

## What the run shows

- **The surface is not the problem.** At every refitted structure's start, the recycled objective
  agrees with the exact frozen-nuisance objective (the candidate package evaluated by the
  production evaluator, Omega and Sigma held) to a fraction of a millinat.
- **The reference arm is.** Arm G (Gaussian prior, scale 0.5, Laplace draws) keeps noise pairs in
  about a third to almost half of the opportunities in every scenario. Its draws do not shrink a
  null coefficient, so dropping one costs about `1/2 chi-square_1` nats per draw, and the 2-nat
  rule cannot exclude several of them at once. Arm H shrinks the noise draws toward zero, and its
  pair recovery and false-positive rates sit beside stepwise direct fitting's in every scenario.
- **Arm H's chains are never qualified** by the declared rule (R-hat at most 1.01, bulk and tail
  ESS at least 100 for every coefficient), even though its selections are good. The rule, the
  warm-up and the global scale are Gate 1 questions.
- **Support decides some replicates.** Under the strong weight effect, arm G's Laplace draws sometimes
  all leave the design region (design inflation 4 about the base fit), and the selection is refused
  by name rather than extrapolated; augmentation is the declared way out.
- **Cost.** On this closed-form model a stepwise search's ten-odd fits take about two seconds, and
  PostRe is not cheaper. Whether recycling pays depends on what a fit costs; the full-cost
  break-even is part of the PMX-CovEval stage.
- **The score screen**, gated per candidate with no multiplicity adjustment, passes the correlated
  BSA decoy beside WT, so its exact-model rate is low under a WT effect by construction.

## Surface fidelity

<!-- fidelity:start -->
| refitted structures | median abs. error (nats) | max abs. error (nats) |
|---:|---:|---:|
| 4095 | 3.89e-05 | 2.19e-04 |
<!-- fidelity:end -->

## Cost

<!-- cost:start -->
| stage | replicates | median (s) | max (s) |
|---|---:|---:|---:|
| base fit | 140 | 0.14 | 0.45 |
| bank | 139 | 0.12 | 0.25 |
| select, arm G | 131 | 1.69 | 3.21 |
| select, arm H | 139 | 8.83 | 13.34 |
| refits, arm G | 131 | 5.06 | 7.62 |
| stepwise, direct fits | 139 | 1.95 | 4.30 |
| stepwise fits per replicate | 139 | 10 | 16 |
<!-- cost:end -->

## Named failures

<!-- failures:start -->
| scenario | replicate | stage | named failure |
|---|---|---:|---:|
| `null_sparse` | 17 | postre_G | validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its uncertainty rep |
| `null_sparse` | 17 | postre_H | read /Users/jprybylski/mantra/target/postre_evidence/full/null_sparse/r17/bank.json |
| `wt_power_075` | 1 | postre_G | validation error: the reference has no draws; a projection is stated over draws |
| `wt_power_075` | 2 | postre_G | validation error: the reference has no draws; a projection is stated over draws |
| `wt_power_075` | 3 | postre_G | validation error: the reference has no draws; a projection is stated over draws |
| `wt_power_075` | 5 | postre_G | validation error: the reference has no draws; a projection is stated over draws |
| `wt_power_075` | 12 | postre_G | validation error: the reference has no draws; a projection is stated over draws |
| `wt_power_075` | 15 | postre_G | validation error: the reference has no draws; a projection is stated over draws |
| `wt_step` | 8 | postre_G | validation error: the reference has no draws; a projection is stated over draws |
| `wt_step` | 13 | postre_G | validation error: the reference has no draws; a projection is stated over draws |
<!-- failures:end -->

<!-- evidence-tier: full -->
