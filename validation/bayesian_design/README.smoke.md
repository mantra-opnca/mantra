# Prior-aware design and posterior decisions (issue #383)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just on-demand bayesian-design`; a smoke run never writes it.

This layer is the evidence for issue #383's Milestones 1 and 2. It covers:
- a declared `analysis_prior` in `mantra design-sampling`, whose criterion is taken of
  `Q = I_L + P_A`;
- MAP replicates with `posterior_local` standard errors;
- posterior decisions, read from the local Gaussian or from a qualified sample by the declared
  `nuts` or `metropolis-gibbs`;
- the prior policies (`mantra prior policy`).

The contracts are in `docs/experimental-design.md` ("Under an analysis prior") and
`docs/population-priors.md` (sections 6, 12, 17 and the provider matrix in section 18). Milestone 3
(sampled design utilities, expected information gain as a search criterion, robust or dynamic
borrowing) is not here.

It reuses, and does not repeat:
- `validation/design_simest/` (simulation-estimation without a prior);
- `validation/design_worlds/` (Bayesian and robust worlds over the likelihood information);
- `validation/population_prior/` (the prior's densities against SciPy, and MAP fits);
- `validation/posterior_stan/` and `validation/posterior_sampling/` (MANTRA's samplers against
  Stan);
- `validation/model_discrimination/` (the likelihood statistics that `map_objective_difference`
  sits beside).

```sh
just bayesian-design-smoke          # every commit, in `just validation`: oracle, six cells, ranking, invariance
just on-demand bayesian-design      # the full tier: every cell at 1000 replicates, sampled cells at 100
just on-demand bayesian-design-stan # the nonlinear reference against Stan (needs MANTRA_STAN_ENV)
```

<!-- sizes:start -->
|  | value |
|---|---:|
| replicates per cell | 6 |
| replicates per sampled cell | 4 |
| nuts: chains x (warm-up + kept) transitions | 4 x (500 + 500) |
| metropolis-gibbs: chains x (warm-up + kept) transitions | 4 x (10000 + 10000) |
| cells run | 6 |
| cells planned (pediatric, rare disease, subpopulation) | 40, 18, 14 |
<!-- sizes:end -->

## 1. The independent Gaussian oracle

The oracle uses a linear model with a random slope: `y = dose + (THETA + BETA X + ETA) t + eps`.
Its first-order Gaussian law is its exact law, so the first-order Fisher-Rao information is the
exact Fisher information. `bayesian_design_oracle.py` computes that information in NumPy from the
design alone:
- the mean block `X' V^-1 X`;
- the covariance block `tr(V^-1 dV V^-1 dV) / 2` on the declared charts.

Each prior's curvature comes from its declared numbers. Nothing in the oracle is read from MANTRA's
own algorithm.

Every check below holds:

<!-- oracle:start -->
| check | holds |
|---|---|
| information is the exact Gaussian Fisher information | yes |
| Q = I_L + P | yes |
| criterion is ln det Q | yes |
| data-only criterion is ln det I_L | yes |
| the information share sums to tr(Q^-1 P) | yes |
| Ds(weak) is the Schur complement of Q | yes |
| Ds(weak) is not the data's Schur complement plus the prior's entry | yes |
| Ds(moderate) is the Schur complement of Q | yes |
| Ds(moderate) is not the data's Schur complement plus the prior's entry | yes |
| Ds(strong) is the Schur complement of Q | yes |
| Ds(strong) is not the data's Schur complement plus the prior's entry | yes |
| a stronger prior raises Ds, the data alone lowest | yes |
| zero data: the information's mean block is zero | yes |
| zero data: Q's mean block is the prior's precision | yes |
| zero data: the inverse-Wishart's chart curvature is 2 psi / omega | yes |
| zero data: Q's residual entry is the data's plus 1/sd^2 | yes |
| zero data: the posterior of (THETA, BETA) is the prior | yes |
| recentring: the derived prior is A m, A C A' | yes |
| recentring: Q' = A^-T Q A^-1 | yes |
| recentring: BETA's posterior variance is unchanged | yes |
| recentring: the typical value's variance is a C a' | yes |
| rank deficient: the data's mean block has rank one | yes |
| rank deficient: the data-only criterion is not evaluable | yes |
| rank deficient: Q is the data's plus the prior's, and evaluable | yes |
| rank deficient: the pair is reported as the prior's split | yes |
| rank deficient: one direction is the prior's alone (share 1) | yes |
| information gain: MANTRA's criterion gives the closed form | yes |
| information gain: the Monte Carlo estimate agrees within 4 MCSE | yes |
| MAP fit: the estimate is the GLS posterior mean at its own variances | yes |
| MAP fit: posterior_local's mean block is X' V^-1 X + P | yes |
| MAP fit: posterior_local is qualified | yes |
| MAP fit: the contrast's variance is its covariance's | yes |
<!-- oracle:end -->

The Schur order matters. The Ds criterion for `BETA` is the Schur complement of `Q`. Taking the
data's Schur complement and then adding the prior's `BETA` entry answers a different question, and
gives a different number at every prior strength. A stronger prior raises the criterion, and the
data alone give the lowest:

<!-- strength:start -->
| prior on (THETA, BETA) | Ds of Q, MANTRA | oracle | data Schur + prior entry | posterior SD of BETA |
|---|---:|---:|---:|---:|
| weak | 5.088132963 | 5.088132963 | 5.055095522 | 0.07855 |
| moderate | 5.647295887 | 5.647295887 | 5.613153688 | 0.05939 |
| strong | 6.525635025 | 6.525635025 | 6.610368951 | 0.03828 |
| none (data alone) | 4.768623258 |  |  |  |
<!-- strength:end -->

<!-- figure_oracle:start -->
![Ds of Q, the oracle and the wrong Schur order by prior strength](assets/oracle-schur-order-smoke.png)
<!-- figure_oracle:end -->

The two information-gain rows below show two things:
- The Gaussian information gain about `(THETA, BETA)` is what MANTRA's criterion gives, and a Monte
  Carlo estimate of `E[ln p(theta | y) - ln p(theta)]` agrees.
- A MAP fit's estimate is the GLS posterior mean at the fit's own variance estimates.

The last two rows show what `posterior_local`'s observed metric adds. It carries the variance
parameters' uncertainty into a contrast through its cross terms, and holding them at their
estimates gives the smaller SD.

<!-- gain:start -->
| quantity | value |
|---|---:|
| Gaussian information gain, closed form ln det(I + P F) / 2 | 1.327721963 |
| from MANTRA's Ds over (THETA, BETA) | 1.327721963 |
| Monte Carlo, 20000 draws (MCSE) | 1.32941 (0.0079) |
| MAP fit: THETA, BETA | 1.1096527, 0.49089917 |
| GLS posterior mean at the fit's variances | 1.1096527, 0.49089916 |
| SD of THETA + 2 BETA, posterior_local | 0.17171 |
| the same, variances held at their estimates | 0.17145 |
<!-- gain:end -->

When every subject has one `X`, the data identify only `THETA + BETA`. Then:
- the data-only criterion is not evaluable;
- `Q` is, because the prior rescues it;
- the pair is listed in `prior_split`;
- one direction of the information share is the prior's alone.

So precision that the prior supplies is never presented as the data's identification.

## 2. Design ranking against prior strength

The ranking criterion is the Ds criterion for the age effect, with every other coordinate a
nuisance. It is taken at the base pediatric designs and at a constructed pair:
- **growth curve**: age and weight rise together over a wide age range, which the weight exponent
  confounds;
- **decorrelated**: age and weight vary apart over a narrow range.

It is computed with the data alone and under vague, weak and strong priors. A rank in parentheses
is the design's place in its column.

<!-- ranking:start -->
| design | data_only (rank) | vague (rank) | weak (rank) | strong (rank) |
|---|---:|---:|---:|---:|
| rich_12_broad | 3.77 (3) | 3.784 (3) | 4.534 (3) | 6.593 (3) |
| rich_12_decorrelated | 3.175 (4) | 3.176 (4) | 3.256 (9) | 4.864 (9) |
| rich_12_growth_curve | 3.127 (5) | 3.147 (5) | 4.121 (4) | 6.227 (4) |
| rich_12_narrow | -0.3201 (8) | 0.4692 (8) | 3.454 (7) | 5.068 (7) |
| rich_36_broad | 4.868 (1) | 4.874 (1) | 5.211 (1) | 7.349 (1) |
| rich_36_narrow | 0.7785 (7) | 1.119 (7) | 4.034 (6) | 5.537 (6) |
| sparse_12_broad | 2.775 (6) | 2.813 (6) | 4.092 (5) | 5.972 (5) |
| sparse_12_narrow | -1.5 (10) | 0.04979 (10) | 2.582 (10) | 4.795 (10) |
| sparse_36_broad | 3.873 (2) | 3.888 (2) | 4.592 (2) | 6.719 (2) |
| sparse_36_narrow | -0.4013 (9) | 0.4261 (9) | 3.391 (8) | 5.038 (8) |
<!-- ranking:end -->

<!-- figure_ranking:start -->
![Design ranks against prior strength](assets/ranking-against-prior-smoke.png)
<!-- figure_ranking:end -->

The constructed pair changes order as the exponent's prior strengthens:
- with no prior (or a vague one), the decorrelated design gives more information on the age effect;
- once the exponent is known well enough, the growth curve's wider age range wins.

<!-- ranking_changes:start -->
| designs | between | difference, then |
|---|---|---|
| rich_12_decorrelated vs rich_12_growth_curve | data_only and weak | 0.0476, -0.865 |
| rich_12_decorrelated vs rich_12_growth_curve | data_only and strong | 0.0476, -1.36 |
| rich_12_decorrelated vs rich_12_growth_curve | vague and weak | 0.0295, -0.865 |
| rich_12_decorrelated vs rich_12_growth_curve | vague and strong | 0.0295, -1.36 |

20 ordered pairs change order between some two prior strengths in all.
<!-- ranking_changes:end -->

## 3. The pediatric, rare-disease and external-to-target matrices

The three fixtures run the same API: `design-sampling` with `analysis_prior`, a declared `truth`,
a `decision` and the same model family (`bayesian_design_matrices.py`). Only the pediatric fixture
carries age, weight and maturation.

The pediatric plan is a bounded factorial:
- a full 2 x 2 x 2 base (sampling, cohort, covariate support) at both age truths;
- every other factor departing from the rich, 12-subject, broad-support base one at a time.

Each design is judged on one target population: the six age and weight profiles of the broad
support, whatever the design's own support. Each stratum's typical clearance is reported on its own.
The first column is the youngest and lightest (0.1 years, 4 kg), never pooled away. For a narrow
design, that column is an extrapolation. Dosing loss is the mean `|CL_hat / CL - 1|`: the
relative error of a dose chosen for a target exposure.

No covariate can be missing. A missing genotype, age or weight is refused (`missingness:
forbidden`), never imputed.

<!-- plan:start -->
| fixture | factor | cells |
|---|---|---:|
| pediatric | base factorial: sampling x cohort x support | 2 |
| pediatric | reference exponent (prior 0.75, sd 0.1) beside a skeptical deviation (sd 0.1): the data identify their sum; the split is the prior's | 1 |
| rare_disease | recruitment limit x subgroup imbalance | 1 |
| subpopulation | policy x covariate overlap x shift | 2 |
<!-- plan:end -->

Every replicate stays in each decision's denominator. A rate is named by the truth: `power` where
the condition holds at the truth, `false_action_rate` where it does not. Its interval is
Clopper-Pearson at 95%. "Unresolved" means the probability's interval, widened by two Monte Carlo
errors, holds the threshold. "No posterior" means the fit did not converge, or `posterior_local`
is not qualified.

<!-- figure_decisions:start -->
![Decision rates with Clopper-Pearson intervals, a panel per fixture](assets/decision-rates-smoke.png)
<!-- figure_decisions:end -->

### Pediatric

The target is `AGE_CL`, the age effect on log CL per `log(AGE / 5)`, conditional on weight. The
decision acts where `P(|AGE_CL| > 0.05 | y) > 0.9`.

<!-- pediatric:start -->
| cell | converged | target bias | target RMSE | coverage | posterior SD | decision rate [95%] | unresolved / no posterior | first stratum: log-CL RMSE / dosing loss | prior split |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| ped_sparse_12_narrow_age0 | 6/6 | -0.0892 | 0.162 | 1 | 0.189 | false_action_rate 0/6 = 0.00 [0.00, 0.46] | 2/0 | 0.598 / 0.731 |  |
| ped_rich_12_broad_age0.2 | 6/6 | -0.0139 | 0.0476 | 1 | 0.0681 | power 5/6 = 0.83 [0.36, 1.00] | 1/0 | 0.176 / 0.168 |  |
| ped_weight_deviation_+0.15 | 6/6 | 0.0447 | 0.0693 | 0.83 | 0.0753 | false_action_rate 0/6 = 0.00 [0.00, 0.46] | 1/0 | 0.178 / 0.164 | EXP_CL+DEV_CL |
<!-- pediatric:end -->

<!-- figure_strata:start -->
![RMSE of the log typical CL by target stratum](assets/pediatric-strata-smoke.png)
<!-- figure_strata:end -->

### Rare disease

The target is `BETA_G`, the genotype effect on log CL. The decision acts where
`P(|BETA_G| > ln 1.25 | y) > 0.8`. The first stratum is the non-carriers.

<!-- rare_disease:start -->
| cell | converged | target bias | target RMSE | coverage | posterior SD | decision rate [95%] | unresolved / no posterior | first stratum: log-CL RMSE / dosing loss | prior split |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| rare_n12_balanced_beta0.405 | 6/6 | -0.0126 | 0.111 | 1 | 0.153 | power 3/6 = 0.50 [0.12, 0.88] | 1/0 | 0.0755 / 0.0629 |  |
<!-- rare_disease:end -->

### External-to-target subpopulation

Every subject is in the target population. With a deviation, the analysis estimates a shift on
`CL` that the data identify only with `CL` itself. The external prior on `CL` and the skeptical
prior on the shift split the two by declaration, which `prior_split` reports. Retained with no
deviation, the shift has nowhere to go but bias. The decision acts where
`P(|SHIFT| > ln 1.2 | y) > 0.8`.

<!-- subpopulation:start -->
| cell | converged | target bias | target RMSE | coverage | posterior SD | decision rate [95%] | unresolved / no posterior | first stratum: log-CL RMSE / dosing loss | prior split |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| sub_deviation_low_d0.336 | 6/6 | -0.0634 | 0.0774 | 1 | 0.111 | power 1/6 = 0.17 [0.00, 0.64] | 2/0 | 0.0556 / 0.0409 | CL+SHIFT |
| sub_no_deviation_high_d0.336 | 6/6 |  |  |  |  | no target |  | 0.127 / 0.116 |  |
<!-- subpopulation:end -->

## 4. Fixed-design posterior studies

Each sampled cell is run three times on the same replicates:
- once deciding from the local Gaussian at each MAP;
- once deciding from a `nuts` sample of `BayesianJointContinuous` started at that MAP;
- once deciding from a `metropolis-gibbs` sample of the same posterior from the same MAP.

A sample is scored only when it is qualified, under one qualification rule for both samplers.
Metropolis-Gibbs is given twenty times the transitions, because it mixes more slowly per
transition. On the pediatric cells, the coefficients of weight and age are correlated in the
posterior, and a coordinate-wise random walk does not qualify there even at that length. Those
replicates have no posterior, and the denominators show it. Each
study's own ledger counts qualified, not qualified and failed samples. Every reading keeps every
replicate in its denominator, and the qualifications are separate.

<!-- sampled:start -->
| cell | posterior read | act/no act/unresolved/no posterior | samples qualified/not/failed | divergences | median max R-hat | median min bulk ESS | wall s |
|---|---|---:|---:|---:|---:|---:|---:|
| rare_n12_balanced_beta0 | local Gaussian | 0/4/0/0 |  |  |  |  |  |
| rare_n12_balanced_beta0 | nuts | 0/3/0/1 | 3/1/0 | 0 | 1.007 | 657.5 | - |
| rare_n12_balanced_beta0 | metropolis-gibbs | 0/4/0/0 | 4/0/0 | 0 | 1.001 | 2511 | - |
<!-- sampled:end -->

<!-- figure_sampled:start -->
![Each sampled cell's replicates by reading](assets/sampled-readings-smoke.png)
<!-- figure_sampled:end -->

## 5. Reproducibility

Each run below is repeated at 1, 2 and 8 threads, and its report is compared once timings are
removed. The runs are:
- a cell near a variance boundary;
- a six-subject cell;
- a sampled cell under each sampler;
- a cell whose fits are capped at three iterations, so that every replicate stops short and its
  decision has no posterior.

All are equal bit for bit, the failures included.

<!-- invariance:start -->
| cell | max iterations | replicates | failed replicates | no posterior | 1 thread | 2 threads | 8 threads | equal |
|---|---:|---:|---:|---:|---|---|---|---|
| ped_variance_boundary_age0.2 | 200 | 8 | 0 | 0 | fb4d3441cb597081 | fb4d3441cb597081 | fb4d3441cb597081 | yes |
| rare_n6_imbalanced_beta0 | 200 | 8 | 0 | 0 | 8d881b5dafee1325 | 8d881b5dafee1325 | 8d881b5dafee1325 | yes |
| rare_n12_balanced_beta0.405 (nuts) | 200 | 3 | 0 | 1 | 554b457e15efb24e | 554b457e15efb24e | 554b457e15efb24e | yes |
| rare_n12_balanced_beta0.405 (metropolis-gibbs) | 200 | 3 | 0 | 0 | d51d2acc025f1d98 | d51d2acc025f1d98 | d51d2acc025f1d98 | yes |
| ped_rich_12_broad_age0.2 | 3 | 8 | 8 | 8 | 7e20ff21b54c51e8 | 7e20ff21b54c51e8 | 7e20ff21b54c51e8 | yes |
<!-- invariance:end -->

<!-- evidence-tier: smoke -->
