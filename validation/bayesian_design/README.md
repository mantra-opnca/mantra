# Prior-aware design and posterior decisions (issue #383)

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
| replicates per cell | 1000 |
| replicates per sampled cell | 100 |
| nuts: chains x (warm-up + kept) transitions | 4 x (500 + 500) |
| metropolis-gibbs: chains x (warm-up + kept) transitions | 4 x (10000 + 10000) |
| cells run | 72 |
| cells planned (pediatric, rare disease, subpopulation) | 40, 18, 14 |
| wall seconds, all cells | 309.1 |
| largest resident memory of a cell, MB | 77.32 |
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
![Ds of Q, the oracle and the wrong Schur order by prior strength](assets/oracle-schur-order.png)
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
![Design ranks against prior strength](assets/ranking-against-prior.png)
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
| pediatric | base factorial: sampling x cohort x support | 16 |
| pediatric | weak proper nuisance prior on CL and V | 2 |
| pediatric | strong proper nuisance prior on CL and V | 2 |
| pediatric | weak proper target prior on the age effect | 2 |
| pediatric | strong proper target prior on the age effect | 2 |
| pediatric | correlated historical prior on CL and V (0.5) | 2 |
| pediatric | conflicting CL prior (mean 1.5 x the truth) | 2 |
| pediatric | conflicting, confident weight-exponent prior (1.0, sd 0.05; truth 0.75) | 2 |
| pediatric | exponent held at 0.75 in the analysis model | 2 |
| pediatric | generating TM50 60 wk; the analysis declares 47.7 wk | 2 |
| pediatric | IIV of CL near zero (omega 0.0025) | 2 |
| pediatric | age prior centred at +0.1; the truth is -0.2 | 1 |
| pediatric | reference exponent (prior 0.75, sd 0.1) beside a skeptical deviation (sd 0.1): the data identify their sum; the split is the prior's | 3 |
| rare_disease | recruitment limit x subgroup imbalance | 12 |
| rare_disease | external prior weakened (sd 0.3) | 2 |
| rare_disease | skeptical target prior on the genotype effect (sd 0.2) | 2 |
| rare_disease | nuisance prior conflict (V mean 1.5 x the truth) | 2 |
| subpopulation | policy x covariate overlap x shift | 12 |
| subpopulation | a larger target study | 2 |
<!-- plan:end -->

Every replicate stays in each decision's denominator. A rate is named by the truth: `power` where
the condition holds at the truth, `false_action_rate` where it does not. Its interval is
Clopper-Pearson at 95%. "Unresolved" means the probability's interval, widened by two Monte Carlo
errors, holds the threshold. "No posterior" means the fit did not converge, or `posterior_local`
is not qualified.

<!-- figure_decisions:start -->
![Decision rates with Clopper-Pearson intervals, a panel per fixture](assets/decision-rates.png)
<!-- figure_decisions:end -->

### Pediatric

The target is `AGE_CL`, the age effect on log CL per `log(AGE / 5)`, conditional on weight. The
decision acts where `P(|AGE_CL| > 0.05 | y) > 0.9`.

<!-- pediatric:start -->
| cell | converged | target bias | target RMSE | coverage | posterior SD | decision rate [95%] | unresolved / no posterior | first stratum: log-CL RMSE / dosing loss | prior split |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| ped_sparse_12_narrow_age0 | 987/1000 | 0.000833 | 0.149 | 0.98 | 0.196 | false_action_rate 60/1000 = 0.06 [0.05, 0.08] | 194/13 | 0.56 / 0.497 |  |
| ped_sparse_12_narrow_age0.2 | 988/1000 | -0.0847 | 0.171 | 0.96 | 0.199 | power 141/1000 = 0.14 [0.12, 0.16] | 237/12 | 0.627 / 0.725 |  |
| ped_sparse_12_broad_age0 | 984/1000 | 0.00336 | 0.063 | 0.97 | 0.075 | false_action_rate 13/1000 = 0.01 [0.01, 0.02] | 22/16 | 0.217 / 0.171 |  |
| ped_sparse_12_broad_age0.2 | 984/1000 | -0.0113 | 0.0737 | 0.96 | 0.0859 | power 587/1000 = 0.59 [0.56, 0.62] | 163/16 | 0.278 / 0.226 |  |
| ped_sparse_36_narrow_age0 | 975/1000 | -0.0035 | 0.129 | 0.93 | 0.139 | false_action_rate 73/1000 = 0.07 [0.06, 0.09] | 96/25 | 0.468 / 0.403 |  |
| ped_sparse_36_narrow_age0.2 | 967/1000 | -0.0448 | 0.137 | 0.92 | 0.141 | power 258/1000 = 0.26 [0.23, 0.29] | 177/33 | 0.494 / 0.486 |  |
| ped_sparse_36_broad_age0 | 969/1000 | -0.000513 | 0.0407 | 0.96 | 0.0557 | false_action_rate 1/1000 = 0.00 [0.00, 0.01] | 7/31 | 0.13 / 0.103 |  |
| ped_sparse_36_broad_age0.2 | 966/1000 | -0.00711 | 0.0477 | 0.95 | 0.0634 | power 838/1000 = 0.84 [0.81, 0.86] | 81/34 | 0.169 / 0.134 |  |
| ped_rich_12_narrow_age0 | 1000/1000 | -0.00469 | 0.144 | 0.99 | 0.185 | false_action_rate 67/1000 = 0.07 [0.05, 0.08] | 155/0 | 0.535 / 0.477 |  |
| ped_rich_12_narrow_age0.2 | 1000/1000 | -0.0812 | 0.165 | 0.96 | 0.186 | power 146/1000 = 0.15 [0.12, 0.17] | 225/0 | 0.602 / 0.686 |  |
| ped_rich_12_broad_age0 | 1000/1000 | -0.000551 | 0.0528 | 0.99 | 0.0668 | false_action_rate 5/1000 = 0.01 [0.00, 0.01] | 16/0 | 0.176 / 0.14 |  |
| ped_rich_12_broad_age0.2 | 1000/1000 | -0.00973 | 0.057 | 0.99 | 0.0707 | power 768/1000 = 0.77 [0.74, 0.79] | 110/0 | 0.196 / 0.158 |  |
| ped_rich_36_narrow_age0 | 1000/1000 | -0.00556 | 0.115 | 0.97 | 0.129 | false_action_rate 56/1000 = 0.06 [0.04, 0.07] | 92/0 | 0.412 / 0.357 |  |
| ped_rich_36_narrow_age0.2 | 1000/1000 | -0.0428 | 0.122 | 0.96 | 0.129 | power 285/1000 = 0.28 [0.26, 0.31] | 181/0 | 0.435 / 0.422 |  |
| ped_rich_36_broad_age0 | 1000/1000 | -0.00153 | 0.0344 | 0.99 | 0.0513 | false_action_rate 0/1000 = 0.00 [0.00, 0.00] | 4/0 | 0.1 / 0.0821 |  |
| ped_rich_36_broad_age0.2 | 1000/1000 | -0.00682 | 0.0368 | 1 | 0.0536 | power 969/1000 = 0.97 [0.96, 0.98] | 21/0 | 0.112 / 0.0919 |  |
| ped_nuisance_weak_age0 | 1000/1000 | -0.000357 | 0.051 | 0.99 | 0.0677 | false_action_rate 4/1000 = 0.00 [0.00, 0.01] | 10/0 | 0.176 / 0.141 |  |
| ped_nuisance_strong_age0 | 1000/1000 | -0.000932 | 0.0574 | 0.97 | 0.0649 | false_action_rate 8/1000 = 0.01 [0.00, 0.02] | 36/0 | 0.176 / 0.141 |  |
| ped_target_weak_age0 | 1000/1000 | -0.000556 | 0.0553 | 0.98 | 0.0683 | false_action_rate 7/1000 = 0.01 [0.00, 0.01] | 19/0 | 0.18 / 0.143 |  |
| ped_target_strong_age0 | 1000/1000 | -0.000474 | 0.0377 | 1 | 0.0565 | false_action_rate 0/1000 = 0.00 [0.00, 0.00] | 3/0 | 0.155 / 0.123 |  |
| ped_correlated_age0 | 1000/1000 | -0.000718 | 0.0532 | 0.98 | 0.0665 | false_action_rate 5/1000 = 0.01 [0.00, 0.01] | 19/0 | 0.176 / 0.14 |  |
| ped_conflict_cl_age0 | 1000/1000 | -0.0209 | 0.0564 | 0.97 | 0.0671 | false_action_rate 9/1000 = 0.01 [0.00, 0.02] | 30/0 | 0.177 / 0.144 |  |
| ped_conflict_weight_age0 | 1000/1000 | -0.125 | 0.134 | 0.37 | 0.0548 | false_action_rate 486/1000 = 0.49 [0.45, 0.52] | 136/0 | 0.178 / 0.146 |  |
| ped_held_exponent_age0 | 1000/1000 | -0.000688 | 0.0486 | 0.94 | 0.0478 | false_action_rate 14/1000 = 0.01 [0.01, 0.02] | 26/0 | 0.176 / 0.141 |  |
| ped_maturation_misspecified_age0 | 1000/1000 | 0.0947 | 0.109 | 0.79 | 0.0687 | false_action_rate 143/1000 = 0.14 [0.12, 0.17] | 139/0 | 0.198 / 0.172 |  |
| ped_variance_boundary_age0 | 1000/1000 | 0.000246 | 0.0188 | 1 | 0.0601 | false_action_rate 0/1000 = 0.00 [0.00, 0.00] | 0/0 | 0.0631 / 0.05 |  |
| ped_nuisance_weak_age0.2 | 1000/1000 | -0.00973 | 0.0553 | 0.99 | 0.0718 | power 768/1000 = 0.77 [0.74, 0.79] | 114/0 | 0.197 / 0.158 |  |
| ped_nuisance_strong_age0.2 | 1000/1000 | -0.00982 | 0.0615 | 0.97 | 0.0686 | power 760/1000 = 0.76 [0.73, 0.79] | 101/0 | 0.196 / 0.158 |  |
| ped_target_weak_age0.2 | 1000/1000 | 0.000618 | 0.0596 | 0.98 | 0.0729 | power 795/1000 = 0.80 [0.77, 0.82] | 95/0 | 0.204 / 0.16 |  |
| ped_target_strong_age0.2 | 1000/1000 | -0.0685 | 0.0781 | 0.89 | 0.0587 | power 462/1000 = 0.46 [0.43, 0.49] | 218/0 | 0.206 / 0.189 |  |
| ped_correlated_age0.2 | 1000/1000 | -0.00988 | 0.0575 | 0.98 | 0.0704 | power 766/1000 = 0.77 [0.74, 0.79] | 109/0 | 0.196 / 0.158 |  |
| ped_conflict_cl_age0.2 | 1000/1000 | -0.0322 | 0.0641 | 0.96 | 0.0708 | power 626/1000 = 0.63 [0.60, 0.66] | 166/0 | 0.197 / 0.164 |  |
| ped_conflict_weight_age0.2 | 1000/1000 | -0.132 | 0.142 | 0.37 | 0.0591 | power 100/1000 = 0.10 [0.08, 0.12] | 81/0 | 0.2 / 0.166 |  |
| ped_held_exponent_age0.2 | 1000/1000 | -0.00493 | 0.053 | 0.94 | 0.0528 | power 910/1000 = 0.91 [0.89, 0.93] | 37/0 | 0.197 / 0.158 |  |
| ped_maturation_misspecified_age0.2 | 1000/1000 | 0.0745 | 0.0945 | 0.89 | 0.0747 | power 987/1000 = 0.99 [0.98, 0.99] | 10/0 | 0.248 / 0.228 |  |
| ped_variance_boundary_age0.2 | 1000/1000 | -0.00519 | 0.0283 | 1 | 0.0649 | power 964/1000 = 0.96 [0.95, 0.97] | 33/0 | 0.105 / 0.0831 |  |
| ped_age_wrong_sign | 1000/1000 | 0.0132 | 0.0541 | 0.98 | 0.0662 | power 792/1000 = 0.79 [0.77, 0.82] | 106/0 | 0.174 / 0.136 |  |
| ped_weight_deviation_+0 | 1000/1000 | -0.00048 | 0.0567 | 0.99 | 0.076 | false_action_rate 4/1000 = 0.00 [0.00, 0.01] | 21/0 | 0.176 / 0.14 | EXP_CL+DEV_CL |
| ped_weight_deviation_+0.15 | 1000/1000 | 0.0497 | 0.0767 | 0.95 | 0.0778 | false_action_rate 38/1000 = 0.04 [0.03, 0.05] | 42/0 | 0.187 / 0.146 | EXP_CL+DEV_CL |
| ped_weight_deviation_-0.15 | 1000/1000 | -0.0496 | 0.0748 | 0.96 | 0.0754 | false_action_rate 36/1000 = 0.04 [0.03, 0.05] | 47/0 | 0.172 / 0.14 | EXP_CL+DEV_CL |
<!-- pediatric:end -->

<!-- figure_strata:start -->
![RMSE of the log typical CL by target stratum](assets/pediatric-strata.png)
<!-- figure_strata:end -->

### Rare disease

The target is `BETA_G`, the genotype effect on log CL. The decision acts where
`P(|BETA_G| > ln 1.25 | y) > 0.8`. The first stratum is the non-carriers.

<!-- rare_disease:start -->
| cell | converged | target bias | target RMSE | coverage | posterior SD | decision rate [95%] | unresolved / no posterior | first stratum: log-CL RMSE / dosing loss | prior split |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| rare_n6_imbalanced_beta0 | 1000/1000 | -0.0186 | 0.312 | 0.96 | 0.32 | false_action_rate 92/1000 = 0.09 [0.07, 0.11] | 77/0 | 0.0759 / 0.0609 |  |
| rare_n6_imbalanced_beta0.405 | 1000/1000 | -0.0467 | 0.307 | 0.95 | 0.311 | power 301/1000 = 0.30 [0.27, 0.33] | 129/0 | 0.0762 / 0.0614 |  |
| rare_n6_balanced_beta0 | 1000/1000 | -0.000771 | 0.193 | 0.97 | 0.212 | false_action_rate 21/1000 = 0.02 [0.01, 0.03] | 34/0 | 0.0741 / 0.0599 |  |
| rare_n6_balanced_beta0.405 | 1000/1000 | -0.0152 | 0.187 | 0.97 | 0.209 | power 439/1000 = 0.44 [0.41, 0.47] | 122/0 | 0.0743 / 0.0604 |  |
| rare_n12_imbalanced_beta0 | 1000/1000 | -0.0127 | 0.232 | 0.95 | 0.233 | false_action_rate 52/1000 = 0.05 [0.04, 0.07] | 49/0 | 0.0682 / 0.0541 |  |
| rare_n12_imbalanced_beta0.405 | 1000/1000 | -0.0279 | 0.224 | 0.95 | 0.227 | power 378/1000 = 0.38 [0.35, 0.41] | 132/0 | 0.0684 / 0.0544 |  |
| rare_n12_balanced_beta0 | 1000/1000 | 0.004 | 0.153 | 0.96 | 0.16 | false_action_rate 16/1000 = 0.02 [0.01, 0.03] | 16/0 | 0.0749 / 0.0598 |  |
| rare_n12_balanced_beta0.405 | 1000/1000 | -0.00412 | 0.149 | 0.96 | 0.158 | power 563/1000 = 0.56 [0.53, 0.59] | 120/0 | 0.0751 / 0.0602 |  |
| rare_n24_imbalanced_beta0 | 1000/1000 | -0.00259 | 0.165 | 0.96 | 0.168 | false_action_rate 16/1000 = 0.02 [0.01, 0.03] | 14/0 | 0.0583 / 0.0469 |  |
| rare_n24_imbalanced_beta0.405 | 1000/1000 | -0.0126 | 0.161 | 0.96 | 0.164 | power 519/1000 = 0.52 [0.49, 0.55] | 105/0 | 0.0584 / 0.047 |  |
| rare_n24_balanced_beta0 | 1000/1000 | 0.000209 | 0.112 | 0.96 | 0.119 | false_action_rate 2/1000 = 0.00 [0.00, 0.01] | 5/0 | 0.0661 / 0.0528 |  |
| rare_n24_balanced_beta0.405 | 1000/1000 | -0.00506 | 0.111 | 0.96 | 0.118 | power 721/1000 = 0.72 [0.69, 0.75] | 84/0 | 0.0661 / 0.0529 |  |
| rare_weakened_beta0 | 1000/1000 | 0.00332 | 0.173 | 0.95 | 0.172 | false_action_rate 25/1000 = 0.03 [0.02, 0.04] | 24/0 | 0.11 / 0.0878 |  |
| rare_skeptical_beta0 | 1000/1000 | 0.00319 | 0.0941 | 0.99 | 0.126 | false_action_rate 0/1000 = 0.00 [0.00, 0.00] | 1/0 | 0.0663 / 0.0531 |  |
| rare_v_conflict_beta0 | 1000/1000 | 0.0075 | 0.157 | 0.95 | 0.162 | false_action_rate 18/1000 = 0.02 [0.01, 0.03] | 15/0 | 0.0757 / 0.0608 |  |
| rare_weakened_beta0.405 | 1000/1000 | -0.00634 | 0.169 | 0.95 | 0.17 | power 529/1000 = 0.53 [0.50, 0.56] | 101/0 | 0.11 / 0.0885 |  |
| rare_skeptical_beta0.405 | 1000/1000 | -0.158 | 0.182 | 0.83 | 0.128 | power 121/1000 = 0.12 [0.10, 0.14] | 110/0 | 0.0906 / 0.0786 |  |
| rare_v_conflict_beta0.405 | 1000/1000 | 0.00816 | 0.152 | 0.96 | 0.16 | power 590/1000 = 0.59 [0.56, 0.62] | 117/0 | 0.0762 / 0.0616 |  |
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
| sub_deviation_high_d0 | 1000/1000 | 0.000625 | 0.0624 | 1 | 0.112 | false_action_rate 0/1000 = 0.00 [0.00, 0.00] | 0/0 | 0.0779 / 0.0626 | CL+SHIFT |
| sub_deviation_high_d0.336 | 1000/1000 | -0.105 | 0.122 | 0.97 | 0.112 | power 156/1000 = 0.16 [0.13, 0.18] | 165/0 | 0.0901 / 0.0697 | CL+SHIFT |
| sub_deviation_low_d0 | 1000/1000 | 0.000609 | 0.0614 | 1 | 0.112 | false_action_rate 0/1000 = 0.00 [0.00, 0.00] | 0/0 | 0.0768 / 0.0615 | CL+SHIFT |
| sub_deviation_low_d0.336 | 1000/1000 | -0.106 | 0.122 | 0.97 | 0.112 | power 152/1000 = 0.15 [0.13, 0.18] | 163/0 | 0.0899 / 0.0695 | CL+SHIFT |
| sub_weakened_deviation_high_d0 | 1000/1000 | 0.000266 | 0.0413 | 1 | 0.148 | false_action_rate 0/1000 = 0.00 [0.00, 0.00] | 0/0 | 0.0825 / 0.0661 | CL+SHIFT |
| sub_weakened_deviation_high_d0.336 | 1000/1000 | -0.184 | 0.188 | 1 | 0.148 | power 0/1000 = 0.00 [0.00, 0.00] | 1/0 | 0.0869 / 0.0674 | CL+SHIFT |
| sub_weakened_deviation_low_d0 | 1000/1000 | 0.000324 | 0.0407 | 1 | 0.148 | false_action_rate 0/1000 = 0.00 [0.00, 0.00] | 0/0 | 0.0814 / 0.065 | CL+SHIFT |
| sub_weakened_deviation_low_d0.336 | 1000/1000 | -0.184 | 0.188 | 1 | 0.148 | power 0/1000 = 0.00 [0.00, 0.00] | 1/0 | 0.0869 / 0.0673 | CL+SHIFT |
| sub_no_deviation_high_d0 | 1000/1000 |  |  |  |  | no target |  | 0.0491 / 0.0395 |  |
| sub_no_deviation_high_d0.336 | 1000/1000 |  |  |  |  | no target |  | 0.168 / 0.148 |  |
| sub_no_deviation_low_d0 | 1000/1000 |  |  |  |  | no target |  | 0.0488 / 0.0391 |  |
| sub_no_deviation_low_d0.336 | 1000/1000 |  |  |  |  | no target |  | 0.167 / 0.148 |  |
| sub_deviation_n24_d0 | 1000/1000 | 0.00304 | 0.0498 | 1 | 0.103 | false_action_rate 0/1000 = 0.00 [0.00, 0.00] | 0/0 | 0.0622 / 0.0499 | CL+SHIFT |
| sub_deviation_n24_d0.336 | 1000/1000 | -0.0853 | 0.0983 | 0.99 | 0.102 | power 273/1000 = 0.27 [0.25, 0.30] | 225/0 | 0.0651 / 0.0499 | CL+SHIFT |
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
| rare_n12_balanced_beta0 | local Gaussian | 2/98/0/0 |  |  |  |  |  |
| rare_n12_balanced_beta0 | nuts | 0/88/2/10 | 90/10/0 | 0 | 1.006 | 622 | 120 |
| rare_n12_balanced_beta0 | metropolis-gibbs | 2/98/0/0 | 100/0/0 | 0 | 1.001 | 3232 | 232 |
| rare_n12_balanced_beta0.405 | local Gaussian | 60/27/13/0 |  |  |  |  |  |
| rare_n12_balanced_beta0.405 | nuts | 50/30/7/13 | 87/13/0 | 1 | 1.006 | 654.6 | 112 |
| rare_n12_balanced_beta0.405 | metropolis-gibbs | 60/39/1/0 | 100/0/0 | 0 | 1.001 | 3178 | 191 |
| ped_rich_12_broad_age0 | local Gaussian | 1/99/0/0 |  |  |  |  |  |
| ped_rich_12_broad_age0 | nuts | 0/92/0/8 | 92/8/0 | 0 | 1.006 | 751 | 196 |
| ped_rich_12_broad_age0 | metropolis-gibbs | 0/0/0/100 | 0/100/0 | 0 | 1.045 | 90.75 | 434 |
| ped_rich_12_broad_age0.2 | local Gaussian | 78/9/13/0 |  |  |  |  |  |
| ped_rich_12_broad_age0.2 | nuts | 73/11/12/4 | 96/4/0 | 0 | 1.006 | 749.9 | 151 |
| ped_rich_12_broad_age0.2 | metropolis-gibbs | 0/0/0/100 | 0/100/0 | 0 | 1.029 | 148.3 | 375 |
<!-- sampled:end -->

<!-- figure_sampled:start -->
![Each sampled cell's replicates by reading](assets/sampled-readings.png)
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
| ped_variance_boundary_age0.2 | 200 | 24 | 0 | 0 | 1ff1d182064268f6 | 1ff1d182064268f6 | 1ff1d182064268f6 | yes |
| rare_n6_imbalanced_beta0 | 200 | 24 | 0 | 0 | e2a3225cfa79c3f8 | e2a3225cfa79c3f8 | e2a3225cfa79c3f8 | yes |
| rare_n12_balanced_beta0.405 (nuts) | 200 | 3 | 0 | 1 | 151736ff8d2b2324 | 151736ff8d2b2324 | 151736ff8d2b2324 | yes |
| rare_n12_balanced_beta0.405 (metropolis-gibbs) | 200 | 3 | 0 | 0 | 42628e2c09a1da61 | 42628e2c09a1da61 | 42628e2c09a1da61 | yes |
| ped_rich_12_broad_age0.2 | 3 | 24 | 24 | 24 | 5d792854d071d72c | 5d792854d071d72c | 5d792854d071d72c | yes |
<!-- invariance:end -->

## 6. Nonlinear reference against Stan

`bayesian_design_stan.py` runs on demand. It uses the bounded one-compartment CL/V model of
`validation/posterior_sbc/` under its declared prior, at four scenarios:
- rich data;
- sparse data;
- a prior/likelihood conflict, with CL three prior SDs from the prior's centre;
- a minimal design of three subjects at one time.

It compares:
- the local Gaussian a decision reads;
- MANTRA's NUTS and MANTRA's Metropolis-Gibbs;
- Stan's NUTS on a separately written program.

The comparison is on natural contrasts: CL, V, the half-life, the AUC of the dose, and
`P(CL > 5)`. Each of MANTRA's samplers is held to Stan within four combined Monte Carlo errors. The local
Gaussian's error is reported in posterior SDs, and never gated: it is an approximation, and its
support is what the table shows.

Each sampler's own qualification, and the metric behind the local Gaussian:

<!-- nonlinear_qualification:start -->
| scenario | posterior_local metric | MANTRA NUTS | MANTRA Metropolis-Gibbs | Stan divergences |
|---|---|---|---|---:|
| rich | positive_definite | not qualified: bulk ESS of log_CL is 368.2, below 400 (100 per chain) | qualified | 0 |
| sparse | positive_definite | not qualified: 31 divergent transitions after warm-up, above 0 | qualified | 3 |
| conflict | positive_definite | qualified | qualified | 0 |
| minimal | regularized_indefinite | not qualified: 10 divergent transitions after warm-up, above 0 | qualified | 4 |
<!-- nonlinear_qualification:end -->

The samplers' moments agree with Stan wherever they ran, qualified or not; the qualification is
reported beside them, never used to drop a comparison. In the minimal scenario the local metric is
indefinite and its covariance is the ridge's: its SD is a small fraction of Stan's, and a design
decision refuses it, because a decision reads only a qualified `posterior_local`.

<!-- nonlinear:start -->
| scenario | contrast | Stan mean (SD) | MANTRA NUTS mean (SD) | MANTRA Metropolis-Gibbs mean (SD) | local Gaussian error (posterior SDs) | local SD / Stan SD |
|---|---|---:|---:|---:|---:|---:|
| rich | CL | 3.911 (0.241) | 3.909 (0.236) | 3.907 (0.244) | -0.0765 | 0.921 |
| rich | V | 20.43 (1.59) | 20.42 (1.52) | 20.5 (1.59) | -0.0331 | 0.907 |
| rich | half_life | 3.634 (0.355) | 3.634 (0.335) | 3.652 (0.363) | 0.0168 | 0.916 |
| rich | auc | 25.66 (1.58) | 25.68 (1.54) | 25.69 (1.6) | 0.0681 | 0.93 |
| rich | p_cl_exceeds | 0 (0) | 0.00025 (0.0158) | 0.000125 (0.0112) | n/a | n/a |
| sparse | CL | 4.18 (0.648) | 4.2 (0.638) | 4.209 (0.655) | -0.0501 | 0.856 |
| sparse | V | 18.25 (2.61) | 18.19 (2.56) | 18.25 (2.69) | -0.177 | 0.843 |
| sparse | half_life | 3.1 (0.672) | 3.072 (0.651) | 3.079 (0.67) | -0.112 | 0.816 |
| sparse | auc | 24.5 (3.84) | 24.36 (3.75) | 24.34 (3.81) | 0.0106 | 0.855 |
| sparse | p_cl_exceeds | 0.106 (0.308) | 0.1017 (0.302) | 0.1134 (0.317) | -0.118 | 0.827 |
| conflict | CL | 9.12 (0.833) | 9.088 (0.839) | 9.121 (0.827) | 0.135 | 0.867 |
| conflict | V | 20.27 (2.2) | 20.44 (2.16) | 20.35 (2.2) | -0.0309 | 0.858 |
| conflict | half_life | 1.552 (0.206) | 1.572 (0.219) | 1.558 (0.213) | -0.13 | 0.849 |
| conflict | auc | 11.06 (1.04) | 11.1 (1.06) | 11.06 (1.03) | -0.155 | 0.823 |
| conflict | p_cl_exceeds | 1 (0) | 1 (0) | 1 (0) | n/a | n/a |
| minimal | CL | 3.486 (0.853) | 3.449 (0.833) | 3.45 (0.824) | 0.0546 | 0.00853 |
| minimal | V | 17 (3.77) | 17.02 (3.75) | 17.16 (3.99) | -0.891 | 0.00551 |
| minimal | half_life | 3.636 (1.38) | 3.686 (1.42) | 3.701 (1.43) | -0.696 | 0.00569 |
| minimal | auc | 30.47 (7.71) | 30.76 (7.77) | 30.69 (7.56) | -0.28 | 0.00756 |
| minimal | p_cl_exceeds | 0.05275 (0.224) | 0.04075 (0.198) | 0.04244 (0.202) | -0.236 | 0 |
<!-- nonlinear:end -->
