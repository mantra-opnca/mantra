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
  four chains of 1000 retained draws after 1000 warm-up, 400 read by the projection) sampled by NUTS;
- stepwise covariate modelling by direct fitting: forward at chi-square 3.84 and backward at 6.63,
  every model fitted by `mantra fit` from the dictionary's own `add_covariate_term` operations;
- empirical-Bayes regression: each subject's conditional mode regressed on the same columns, forward
  OLS at p < 0.05 (NumPy);
- PostRe arm G with the chi-square-scaled projection tolerance (the Gate 1 rework);
- the posterior-summary method of Ooka et al. (Pharm Res 2026), as published
  (`validation/scripts/ooka_comparator.py`): random-walk Metropolis summaries of each subject's
  conditional posterior at the base fit, the variance-matching penalty with its lambda search, and
  stepwise LRT at 3.84/6.64 on the unpenalized score;
- the covariate score screen (issue #85), Laplace expected information, alpha 0.05, no multiplicity
  adjustment.

The projection's adequacy rule is a 2-nat loss tolerance in 80% of the draws, plus a held-out
recycled score within `max(SE, 2)` nats of the best over five subject folds. BSA is built from WT
(`0.215 WT^0.5` times log-normal noise), so it is a correlated decoy of a WT effect. Every planned
replicate is in each method's denominator: a replicate whose stage failed counts as failed, with
its reason below. Every PostRe arm runs the augmentation loop (`docs/postre.md`): up to three
rounds of 64 keyed Sobol' points where the reference's subject locations left support. The full tier is `just on-demand postre-study`; the smoke tier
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
| `null` | PostRe, arm G (Gaussian MAP) | 20 | 0 |  | 0.470 | 0.000 |
| `null` | PostRe, arm G, chi-square-scaled tolerance | 20 | 0 |  | 0.000 | 1.000 |
| `null` | PostRe, arm H (horseshoe) | 20 | 0 |  | 0.010 | 0.950 |
| `null` | stepwise, direct fits | 20 | 0 |  | 0.000 | 1.000 |
| `null` | EBE regression | 20 | 0 |  | 0.000 | 1.000 |
| `null` | Ooka et al. posterior summaries | 20 | 0 |  | 0.000 | 1.000 |
| `null` | score screen (#85) | 20 | 0 |  | 0.000 | 1.000 |
| `null_sparse` | PostRe, arm G (Gaussian MAP) | 20 | 1 |  | 0.430 | 0.000 |
| `null_sparse` | PostRe, arm G, chi-square-scaled tolerance | 20 | 1 |  | 0.020 | 0.850 |
| `null_sparse` | PostRe, arm H (horseshoe) | 20 | 1 |  | 0.030 | 0.800 |
| `null_sparse` | stepwise, direct fits | 20 | 1 |  | 0.020 | 0.850 |
| `null_sparse` | EBE regression | 20 | 0 |  | 0.050 | 0.800 |
| `null_sparse` | Ooka et al. posterior summaries | 20 | 0 |  | 0.010 | 0.950 |
| `null_sparse` | score screen (#85) | 20 | 0 |  | 0.050 | 0.750 |
| `sex` | PostRe, arm G (Gaussian MAP) | 20 | 0 | 1.000 | 0.412 | 0.000 |
| `sex` | PostRe, arm G, chi-square-scaled tolerance | 20 | 0 | 0.900 | 0.013 | 0.850 |
| `sex` | PostRe, arm H (horseshoe) | 20 | 0 | 0.950 | 0.037 | 0.850 |
| `sex` | stepwise, direct fits | 20 | 0 | 0.950 | 0.013 | 0.900 |
| `sex` | EBE regression | 20 | 0 | 1.000 | 0.037 | 0.900 |
| `sex` | Ooka et al. posterior summaries | 20 | 0 | 0.950 | 0.013 | 0.900 |
| `sex` | score screen (#85) | 20 | 0 | 1.000 | 0.087 | 0.800 |
| `wt_power_025` | PostRe, arm G (Gaussian MAP) | 20 | 0 | 0.750 | 0.412 | 0.000 |
| `wt_power_025` | PostRe, arm G, chi-square-scaled tolerance | 20 | 0 | 0.100 | 0.037 | 0.100 |
| `wt_power_025` | PostRe, arm H (horseshoe) | 20 | 0 | 0.200 | 0.037 | 0.200 |
| `wt_power_025` | stepwise, direct fits | 20 | 0 | 0.100 | 0.050 | 0.100 |
| `wt_power_025` | EBE regression | 20 | 0 | 0.250 | 0.050 | 0.200 |
| `wt_power_025` | Ooka et al. posterior summaries | 20 | 0 | 0.100 | 0.050 | 0.100 |
| `wt_power_025` | score screen (#85) | 20 | 0 | 0.350 | 0.087 | 0.000 |
| `wt_power_075` | PostRe, arm G (Gaussian MAP) | 20 | 0 | 1.000 | 0.362 | 0.000 |
| `wt_power_075` | PostRe, arm G, chi-square-scaled tolerance | 20 | 0 | 1.000 | 0.000 | 1.000 |
| `wt_power_075` | PostRe, arm H (horseshoe) | 20 | 0 | 0.950 | 0.037 | 0.850 |
| `wt_power_075` | stepwise, direct fits | 20 | 0 | 0.700 | 0.075 | 0.700 |
| `wt_power_075` | EBE regression | 20 | 0 | 0.750 | 0.087 | 0.700 |
| `wt_power_075` | Ooka et al. posterior summaries | 20 | 0 | 0.700 | 0.075 | 0.700 |
| `wt_power_075` | score screen (#85) | 20 | 0 | 1.000 | 0.275 | 0.000 |
| `wt_power_075_sparse` | PostRe, arm G (Gaussian MAP) | 20 | 0 | 1.000 | 0.350 | 0.000 |
| `wt_power_075_sparse` | PostRe, arm G, chi-square-scaled tolerance | 20 | 0 | 0.750 | 0.013 | 0.750 |
| `wt_power_075_sparse` | PostRe, arm H (horseshoe) | 20 | 0 | 0.750 | 0.087 | 0.650 |
| `wt_power_075_sparse` | stepwise, direct fits | 20 | 0 | 0.700 | 0.062 | 0.700 |
| `wt_power_075_sparse` | EBE regression | 20 | 0 | 0.750 | 0.087 | 0.650 |
| `wt_power_075_sparse` | Ooka et al. posterior summaries | 20 | 0 | 0.700 | 0.062 | 0.700 |
| `wt_power_075_sparse` | score screen (#85) | 20 | 0 | 0.950 | 0.300 | 0.000 |
| `wt_step` | PostRe, arm G (Gaussian MAP) | 20 | 0 | 0.900 | 0.463 | 0.000 |
| `wt_step` | PostRe, arm G, chi-square-scaled tolerance | 20 | 0 | 0.650 | 0.025 | 0.650 |
| `wt_step` | PostRe, arm H (horseshoe) | 20 | 0 | 0.650 | 0.037 | 0.650 |
| `wt_step` | stepwise, direct fits | 20 | 0 | 0.600 | 0.025 | 0.600 |
| `wt_step` | EBE regression | 20 | 0 | 0.750 | 0.037 | 0.700 |
| `wt_step` | Ooka et al. posterior summaries | 20 | 0 | 0.550 | 0.025 | 0.550 |
| `wt_step` | score screen (#85) | 20 | 0 | 0.850 | 0.275 | 0.100 |
<!-- selection:end -->

## What the run shows

- **The surface is not the problem.** At every refitted structure's start, the recycled objective
  agrees with the exact frozen-nuisance objective (the candidate package evaluated by the
  production evaluator, Omega and Sigma held) to a fraction of a millinat.
- **The plain Gaussian reference over-selects.** Arm G (Gaussian prior, scale 0.5, Laplace draws,
  the absolute 2-nat rule) keeps noise pairs in a third to almost half of the opportunities. Its
  draws do not shrink a null coefficient, so dropping one costs about `1/2 chi-square_1` nats per
  draw.
- **The Gate 1 rework fixes that.** Arm G with the chi-square-scaled tolerance (half the 95%
  chi-square quantile of what a structure drops, plus 2 nats) selects like stepwise direct
  fitting: an LRT-like rule read off the projection.
- **The horseshoe is close to the direct fits.** Arm H (the default reference) recovers pairs about
  as well as stepwise direct fitting and the Ooka et al. method. Its false-positive rate is a
  little higher under the strong weight effect, where WT and its correlated decoy BSA share the
  signal.
- **Arm H's chains are still not qualified, after the augmentation loop.** The declared rule
  (R-hat at most 1.01, bulk and tail ESS at least 100, no divergence after warm-up) holds in 8 of
  140 replicates.
  - Every replicate ran the loop (three rounds of 64 points each, in a box around the retained
    draws' subject locations widened by half its width).
  - The first round's support exits (200 to 7,000 per replicate) fall to about 100 to 200 and
    stay there through rounds 2 and 3, with about 50 divergences per replicate left.
  - What is left are leapfrog points in the horseshoe's tails, not retained draws. The loop
    extends the bank only where draws went, by design: a box built from divergent trajectories
    reaches far enough to break the anchor. So the loop cannot remove them.
  - The remedy being built is to certify support on the retained draws, which are what the
    projection reads, rather than on every trajectory point.
- **Arm G's reference qualifies where arm H's does not.** It qualifies in 139 of 140 replicates once
  the loop has run; the 140th has no qualified base fit. The loop's rounds are in the report. The
  chi-square-scaled arm's false-positive rate is the lowest of the PostRe arms in every scenario,
  tied with arm H's under the weak weight effect.
- **Support no longer decides arm G's replicates.** Before the loop, under the strong weight effect,
  arm G's Laplace draws sometimes all left the design region and the selection was refused by
  name. The loop now extends the bank there first: one exit remains over the 140 replicates.
- **Cost.** On this closed-form model a stepwise search's ten-odd fits take about two seconds;
  PostRe is not cheaper, and the horseshoe reference is its costliest step. Whether recycling pays
  depends on what a fit costs, and the full-cost break-even is part of the PMX-CovEval stage.
- **The score screen**, gated per candidate with no multiplicity adjustment, passes the correlated
  BSA decoy beside WT, so its exact-model rate is low under a WT effect by construction.

## Surface fidelity

<!-- fidelity:start -->
| refitted structures | median abs. error (nats) | max abs. error (nats) |
|---:|---:|---:|
| 4412 | 9.22e-06 | 2.03e-04 |
<!-- fidelity:end -->

## Cost

<!-- cost:start -->
| stage | replicates | median (s) | max (s) |
|---|---:|---:|---:|
| base fit | 140 | 0.12 | 1.08 |
| bank | 139 | 0.12 | 0.24 |
| select, arm G | 139 | 4.51 | 15.17 |
| select, arm G scaled | 139 | 4.52 | 14.89 |
| select, arm H | 139 | 89.30 | 161.74 |
| refits, arm G | 139 | 5.22 | 9.84 |
| stepwise, direct fits | 139 | 1.87 | 5.10 |
| Ooka et al. | 140 | 2.56 | 10.75 |
| stepwise fits per replicate | 139 | 10 | 16 |
<!-- cost:end -->

## Named failures

<!-- failures:start -->
| scenario | replicate | stage | named failure |
|---|---|---:|---:|
| `null_sparse` | 17 | postre_G | validation error: a bank needs a qualified base fit (docs/postre.md section 5): it did not converge; its uncertainty rep |
| `null_sparse` | 17 | postre_Gs | read target/postre_evidence/full/null_sparse/r17/bank.json |
| `null_sparse` | 17 | postre_H | read target/postre_evidence/full/null_sparse/r17/bank.json |
<!-- failures:end -->

<!-- evidence-tier: full -->
