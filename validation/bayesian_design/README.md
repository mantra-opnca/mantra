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
<!-- oracle:end -->

The Schur order matters. The Ds criterion for `BETA` is the Schur complement of `Q`. Taking the
data's Schur complement and then adding the prior's `BETA` entry answers a different question, and
gives a different number at every prior strength. A stronger prior raises the criterion, and the
data alone give the lowest:

<!-- strength:start -->
<!-- strength:end -->

The two information-gain rows below show two things:
- The Gaussian information gain about `(THETA, BETA)` is what MANTRA's criterion gives, and a Monte
  Carlo estimate of `E[ln p(theta | y) - ln p(theta)]` agrees.
- A MAP fit's estimate is the GLS posterior mean at the fit's own variance estimates.

The last two rows show what `posterior_local`'s observed metric adds. It carries the variance
parameters' uncertainty into a contrast through its cross terms, and holding them at their
estimates gives the smaller SD.

<!-- gain:start -->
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
<!-- ranking:end -->

The constructed pair changes order as the exponent's prior strengthens:
- with no prior (or a vague one), the decorrelated design gives more information on the age effect;
- once the exponent is known well enough, the growth curve's wider age range wins.

<!-- ranking_changes:start -->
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
<!-- plan:end -->

Every replicate stays in each decision's denominator. A rate is named by the truth: `power` where
the condition holds at the truth, `false_action_rate` where it does not. Its interval is
Clopper-Pearson at 95%. "Unresolved" means the probability's interval, widened by two Monte Carlo
errors, holds the threshold. "No posterior" means the fit did not converge, or `posterior_local`
is not qualified.

### Pediatric

The target is `AGE_CL`, the age effect on log CL per `log(AGE / 5)`, conditional on weight. The
decision acts where `P(|AGE_CL| > 0.05 | y) > 0.9`.

<!-- pediatric:start -->
<!-- pediatric:end -->

### Rare disease

The target is `BETA_G`, the genotype effect on log CL. The decision acts where
`P(|BETA_G| > ln 1.25 | y) > 0.8`. The first stratum is the non-carriers.

<!-- rare_disease:start -->
<!-- rare_disease:end -->

### External-to-target subpopulation

Every subject is in the target population. With a deviation, the analysis estimates a shift on
`CL` that the data identify only with `CL` itself. The external prior on `CL` and the skeptical
prior on the shift split the two by declaration, which `prior_split` reports. Retained with no
deviation, the shift has nowhere to go but bias. The decision acts where
`P(|SHIFT| > ln 1.2 | y) > 0.8`.

<!-- subpopulation:start -->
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
<!-- sampled:end -->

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

<!-- nonlinear:start -->
<!-- nonlinear:end -->
