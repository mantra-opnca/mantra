# Bayesian covariate search (issue #379, research)

Two grouped shrinkage priors over covariate coefficients, a regularized horseshoe and a Bayesian
group LASSO, usable three ways:

1. as a **population-prior factor** under a posterior sampler, on the original records
   (`BayesianJointContinuous`, `docs/posterior-sampling.md`);
2. as a **reference fit on PostRe's draw bank** (`postre projpred`, `docs/postre.md`), which
   recycles each subject's stored draws and never solves the model again;
3. as a **direct Bayesian refit** of a structure PostRe selected, written by `postre export`.

One implementation of each density serves all three (`mantra-fit`'s
`population_prior/shrinkage.rs`). The status is **research**: the promotion decision is section 10
and is asserted by `validation/covariates_bayesian`'s verify script.

The penalized group LASSO, a point estimate, is a different thing: `docs/group-lasso.md`.

## 1. The priors

Both are scale mixtures of normals over declared groups of coefficients. With `u_k` the
coefficient's unit (one unless declared) and `g(k)` its group:

```
beta_k = z_k * s_g(a) / u_k,     z_k ~ N(0, 1)
```

`a` are the factor's hyperparameters, carried on log scales with their Jacobians. A coefficient is
a free, real-domain fixed effect, whose chart coordinate is its value; it belongs to one group of
one factor.

### 1.1 Regularized horseshoe

```
s_g^2 = c^2 tau^2 lambda_g^2 / (c^2 + tau^2 lambda_g^2)
```

`tau` is the global scale, `lambda_g` the group's local scale and `c` the slab scale that bounds a
large coefficient (Piironen and Vehtari 2017). Each is declared, never defaulted:

```json
{"kind": "regularized_horseshoe",
 "groups": [{"id": "CL~WT", "parameters": ["BETA_CL_WT"]},
            {"id": "CL~RACE", "parameters": ["BETA_CL_RACE2", "BETA_CL_RACE3"]}],
 "units": {"BETA_CL_WT": 2.0},
 "global": {"kind": "half_cauchy", "scale": 0.032},
 "local": {"kind": "half_cauchy", "scale": 1.0},
 "slab": {"kind": "student_t", "df": 3.0, "scale": 0.5}}
```

- `slab`: `fixed {scale}` (the constant `c`) or `student_t {df, scale}`
  (`c^2 ~ InvGamma(df/2, df scale^2 / 2)`, sampled).
- The example is Pourzanjani and Davis's setting (`tau0 = 0.032`, `nu = 3`, `s = 0.5`).

### 1.2 Bayesian group LASSO

```
beta_g | tau_g^2 ~ N(0, tau_g^2 / u^2),    tau_g^2 ~ Gamma((m_g + 1)/2, (w_g lambda)^2 / 2)
```

whose marginal over `tau_g^2` is the normalized group prior proportional to
`exp(-w_g lambda ||u_g beta_g||)` (Park and Casella 2008; Kyung et al. 2010). `m_g` is the group's
size and `w_g` its weight, `sqrt(m_g)` unless declared.

```json
{"kind": "bayesian_group_lasso",
 "groups": [...],
 "rate": {"kind": "gamma", "shape": 1.0, "rate": 1.0}}
```

- `rate`: `fixed {value}` (the constant `lambda`), `gamma {shape, rate}` on `lambda^2` (the
  conjugate choice), or `prior {distribution}` for any declared law of `lambda` itself.

### 1.3 Declared laws

A scale's law (`global`, `local`, a `rate`'s `prior`) is one of:

| `kind` | Law |
| --- | --- |
| `half_cauchy {scale}` | `C+(0, scale)` |
| `half_student_t {df, scale}` | Student-t folded at zero |
| `half_normal {scale}` | `N(0, scale^2)` folded at zero |
| `exponential {rate}` | |
| `lognormal {mu, sigma}` | `ln x ~ N(mu, sigma^2)` |
| `gamma {shape, rate}` | |
| `inverse_gamma {shape, scale}` | |
| `fixed {value}` | a constant; no hyperparameter is sampled |

So the family is not tied to the half-Cauchy. A horseshoe with `local: fixed {value: 1}` under a
sampled `global` is a hierarchical ridge, and one with both fixed is a plain Gaussian prior. Priors
on the model's other parameters are the ordinary factors of the same document
(`docs/population-priors.md`), declared beside these.

### 1.4 What reads them

A factor with sampled hyperparameters is **hierarchical**. Only a posterior sampler reads one.
Every reader that reports a point (a MAP fit by any optimizer, the EM stages, `prior from-fit`, a
prior's value at a point) refuses it by name: a horseshoe's joint density has no proper mode, and
the marginal with the scales integrated out is not what those fitters differentiate. `prior check`
reports the declaration; `prior predictive` and `start: prior` draw from it exactly.

## 2. Under the posterior samplers

The sampled state gains the hyperparameters. A draw's `population` is still the chart coordinates
of the model's parameters (the coefficients mapped back from `z`), so `output_model`, posterior
predictive simulation and every reader of draws are unchanged; each draw also lists `auxiliary`,
the hyperparameters, named in the draws header. Both fields are absent for a prior with no
hierarchical factor, whose artifacts and digests do not move.

- **NUTS** samples `z` and the log hyperparameters with the rest of the non-centred state; the
  gradient is pulled back through `beta = z s(a) / u` exactly.
- **Metropolis-within-Gibbs** keeps the coefficients centred and adds a hyperparameter step after
  the mean block. The Bayesian group LASSO's scales are drawn exactly where the declared law is
  conjugate (`1 / tau_g^2` inverse-Gaussian, `lambda^2` gamma); every other hyperparameter takes a
  keyed random walk on its log, whose conditional reads the coefficients only and costs no data
  pass. The mean block's shear proposal reads the coefficients' conditional precision given the
  scales.

The result adds `auxiliary` summaries (mean, quantiles, R-hat, bulk and tail ESS, MCSE) and each
group's shrinkage. The qualification rule reads the hyperparameters as it reads the population
parameters. Both kernels stay bitwise thread-invariant and resume bit for bit.

## 3. Held-out predictive density

`mantra held-out-density MODEL EVENTS --request R (--posterior-sample S | --fit-result F)` scores
subjects the fit never saw:

```
lpd_i = ln (1 / S) sum_s  p(y_i | eta_is, theta_s) N(eta_is; 0, Omega_s) / q_i(eta_is)
```

- With a posterior sample, `theta_s` runs over its (thinned) draws: the estimand is
  `PosteriorPredictiveHeldOutDensity`, Pourzanjani and Davis's equation 2 with an importance
  proposal in place of prior draws.
- With a fit, `theta` is the estimate: `PlugInHeldOutDensity`, by the same estimator, so Bayesian
  and point-estimate arms are on one scale.
- Each subject has one proposal (a Student's t or normal at its conditional mode, on keyed
  streams). The report gives each subject's value, Monte Carlo standard error and effective sample
  size, the sum with its Monte Carlo error and its standard error over subjects, and is qualified
  on the request's declared effective-sample-size rule. A failed subject is listed and the sum is
  then absent: a sum over the rest is of another set of subjects.

It is never a fit objective and never ranks fits in a project.

## 4. On PostRe's draw bank

`postre projpred`'s `reference` takes a declared family:

```json
{"kind": "shrinkage",
 "prior": {"kind": "regularized_horseshoe", "global": {...}, "local": {...}, "slab": {...}},
 "chains": 4, "warmup": 500, "samples_per_chain": 500}
```

The posterior is of the bank's objective, `ImportanceRecycledMarginalContinuous`, over the
coefficients, the population locations and Omega, with the residual and every non-axis parameter
held at the base fit. The record states that in `nuisance`, and adds `hyperparameters`
(diagnostics per hyperparameter), `shrinkage` per group (the scale's mean and quantiles, and the
mean shrinkage factor) and, with `retain_reference_draws`, the reference's own draws apart from
the projection. A reference is qualified on R-hat at most 1.01 and effective sample size at least
100 for coefficients and hyperparameters alike, with no divergence.

A point outside the draws' coverage has no bank density: its potential is infinite, so a
trajectory that reaches the edge of coverage ends as a divergence, and the sample is the posterior
restricted to what the draws cover. Divergences of a bank reference therefore count trajectories
that met that edge, where a direct fit's count integration failures.

With `reference_only: true` the reference is fitted on every subject and nothing is projected: no
path, no folds. The subjects its posterior mean leaves poorly covered are still reported for a
redraw, so the bank's redraw rounds apply as they do to a full run.

The earlier `horseshoe {global_scale, slab_scale}` arm is unchanged, to the bit. The shared prior
equals it up to the half-Cauchy's normalizer, which a test holds.

## 5. From a selected structure to a direct fit

`mantra postre export MODEL EVENTS --fit-result F --bank B --request R [--report REPORT | --group ID
...]` writes:

- the structure's **model package** (the full dictionary without `--report`, the structure a
  projpred or stepwise report selected, or the groups named by `--group`, for a structure chosen
  by a method with no PostRe report; the record's source is then `declared_groups`), coefficients
  at the bank's estimates where a report gives them;
- a **population prior** over that structure's coefficient groups, of the declared family, with
  explicit flat factors on every other sampled parameter;
- a **held request** for the declared nuisance treatment:
  - `free`: nothing held;
  - `held_as_bank`: what the bank held at the base fit (residual and non-axis parameters);
  - `held_with_omega`: Omega as well, the closest comparison with a bank posterior;
- an **export record** (`mantra.postre-export/v1alpha1`): the bank, base-fit and report digests,
  the structure, each coefficient's start and unit, and the digests of the three files.

Only a structure and starting values transfer. No recycled posterior is written as a prior. The
bank's own prior on Omega (a Gaussian on log-Cholesky coordinates) has no factor in the prior
vocabulary, and a chart-flat prior on a covariance unit is improper and refused by the sampler;
the export uses a natural-measure flat factor there and says so in `nuisance_statement`.

**Without a bank.** A direct fit needs no draw of the bank, only the candidate dictionary, and a
base fit a bank refuses (unconverged, a block named by its conditional-Hessian audit, an
unqualified uncertainty report) can still start one. `postre export` with no `--bank` reads the
structure from the fit and the request alone (`individual::structure_only_bank`: the bank's axes,
Omega layout and subjects with no draw, never written, failing its own check by name). The
package, prior and held request are the bank's export to the byte; the record's `no_bank` says no
bank was read and names what a bank would have refused the fit for, and its `bank_digest` is the
structure's. `postre decide --posterior-sample` and the methods on exact fits (`postre lasso
--exact`, `postre stepwise --exact`) read the same structure without `--bank`. Every reader of the
recycled objective still needs a bank and is refused without one, and the bank's rule for its
base fit is unchanged. With a block-diagonal Omega the export writes one flat factor, or one held
group, per covariance unit.

Under the paper's effect sizes (`validation/covariates_bayesian`) the covariate-free model's fit
is rarely one a bank accepts at 300 subjects (7 of 8 pilot datasets refused), which is why the
direct arms there run from this path.

The direct fit is then an ordinary one:

```sh
mantra fit EXPORTED_MODEL EVENTS --optimizer nuts \
  --population-objective bayesian-joint-continuous \
  --population-prior PRIOR --sampling-request S --held-request HELD
```

`postre refit` (the unpenalized `LaplaceContinuous` refit) is unchanged and remains the comparator.

## 6. The decision, apart from the posterior

`mantra postre decide` reads draws (a direct posterior sample of an export, or a bank reference's
retained draws) and applies a declared rule, per group:

- the **interval rule**: selected when the central interval at the declared `level` of any of its
  coefficients excludes zero (the paper's rule at 0.95); `level` is never defaulted;
- **contrasts**: each covariate's effect between declared quantiles, as `postre full-model` defines
  them, with the posterior probability that it lies outside a declared clinical-relevance band; a
  band needs a declared probability threshold.

The report (`mantra.postre-decision/v1alpha1`) names its source, whether that source was
qualified, and is a selection decision, never a posterior summary.

## 7. Parallel invariance

Every path here is bitwise thread-invariant: both samplers with a hierarchical factor, the bank's
shrinkage reference, and the held-out density (draws keyed by seed, subject and draw; subjects
reduced in order).

## 8. What is refused

- A hierarchical factor under any optimizer but `nuts` and `metropolis-gibbs`.
- A coefficient that is held, not real-domain, or named in two groups or two factors.
- A held-out density of a plan the request's proposal cannot be placed on (a subject with no
  conditional mode is a named failure, kept in the denominator).
- `postre export` of the base structure with nothing to shrink, and `postre decide` on draws whose
  labels are not the exported structure's.

## 9. Evidence

`validation/covariates_bayesian/README.md`: the densities against independent oracles, both
samplers on a tractable model, calibration by simulation, a Stan comparison on demand, the prior
predictive grid, the paired bank-against-direct comparison, and the benchmark against FREM, the
full fixed-effects model, SCM+ and COSSAC.

## 10. Decision

Neither route is promoted (recorded run of 2026-12-09, `validation/covariates_bayesian/README.md`,
"Findings and decision"); both stay research.

- The priors do what was asked of them: almost no null relationship selected at any sample size,
  a mean-square error below the full model's and FREM's in every cell, and held-out density
  kept at 12 subjects where the full model's collapses. They miss every effect at 12 subjects in the dense
  cells and come within 0.05 of the full model's Type 2 error at 300.
- Both samplers are calibrated by simulation, but the horseshoe's Metropolis-within-Gibbs chain
  met the declared qualification rule in none of 47 direct fits, and NUTS on 40 coefficients is
  not affordable at the study's scale. The group-LASSO prior, whose hyperparameters are drawn
  exactly, qualified in 17 of 47.
- On the bank, the posterior agrees with the direct one inside the frozen tolerance in 17 of 18
  comparisons, but a bank passes its own check only where effects are few or weak: the
  covariate-free model is the wrong centre for the draws otherwise.

- At 12 subjects with half or more of the effects real, the horseshoe's posterior means of the
  largest effects are near zero where the published study has them near 0.9. Stan gives the same
  posterior from the same model and prior, as do both samplers from two starts
  (`just on-demand covariates-bayesian-stan`, section 8 of the page), so it is the study's setup
  and not the implementation: `postre export` writes the between-subject variances flat, and the
  study's generator puts every effect of size 1 on clearance. With a proper prior on each variance
  and sizes balanced over parameters, Stan and MANTRA both put those effects at 0.6 to 0.9 and
  select three of five. The recorded grid was not rerun that way (#398, closed unrun): a rerun
  would give the grid's selection and size rates under the paper's setup, which section 8 of the
  page implies but does not measure.

To run the analysis the paper describes: export the full structure (`postre export`, section 5),
replace each `flat` factor on a variance in the exported prior by a proper one (an
`inverse_wishart` on the single effect is an inverse-gamma on its variance,
`docs/population-priors.md` section 8), and sample with `metropolis-gibbs` or `nuts`. A flat prior
on a variance is improper for a hierarchical model with few subjects, and here it is what lets a
large variance stand in for every covariate.

What would change the decision: a horseshoe hyperparameter step that mixes (a slice or
parameter-expanded Gibbs draw in place of the walks), and a bank centred on a model that already
carries the large effects.

## References

- Pourzanjani A, Davis C. The regularized horseshoe for covariate selection improves convenience
  and predictive performance in population PK/PD models. CPT Pharmacometrics Syst Pharmacol.
  2026;15(2):e70198. doi:10.1002/psp4.70198.
- Piironen J, Vehtari A. Sparsity information and regularization in the horseshoe and other
  shrinkage priors. Electron J Stat. 2017;11:5018-5051.
- Park T, Casella G. The Bayesian lasso. J Am Stat Assoc. 2008;103:681-686.
- Kyung M, Gill J, Ghosh M, Casella G. Penalized regression, standard errors, and Bayesian lassos.
  Bayesian Anal. 2010;5:369-411.
- Gelman A. Prior distributions for variance parameters in hierarchical models. Bayesian Anal.
  2006;1:515-534.
