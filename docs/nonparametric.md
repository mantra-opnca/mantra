# NPAG: nonparametric maximum likelihood (issue #304)

`mantra fit --optimizer npag --population-objective discrete-mixing-continuous --support-request
RULES.json` (`mantra_fit::fit_support_distribution`, `FitConfig::support_distribution`, `mantra
fit-pipeline`). The design and its sources are in [`extended-inference.md`](extended-inference.md)
section 6. This page says what the stage does, what it reports and what it refuses.

The stage estimates `DiscreteMixingContinuous`: the population likelihood when the random effects
follow a discrete distribution, a set of support points in the plan's random-effect coordinates
with weights. Each subject's integral is then a finite sum, `p(y_i) = sum_k p_k Psi_ik`, with
`Psi_ik` the subject's likelihood at support point `k`, its own covariates applied. The support is
estimated by nonparametric maximum likelihood (Yamada et al. 2021). It is opt-in, never
`converged` in the fit sense, and never authoritative in a pipeline. Pmetrics's and nlmixr2's NPAG
are references for the method; no compatibility with either is claimed.

## Not Pmetrics's likelihood

NPAG was developed at the USC Laboratory of Applied Pharmacokinetics (Leary et al. 2001, as Yamada et
al. 2021 cite it; described in full there) and runs in Pmetrics (Neely et al. 2012), which integrated the
existing NPAG program. Yamada et al. write the likelihood with the assay-error polynomial at the
model **prediction** (their eq. 7), and give the polynomial at the **observation**,
`sd = gamma (c0 + c1 y + c2 y^2 + c3 y^3)` (their eq. 9), as an approximation used for
computational stability that, in their words, "violates the conditions of maximum likelihood".
Pmetrics evaluates the polynomial at the observation (pharmsol, LAPKB's Rust library, computes it so
for every nonparametric algorithm). MANTRA's `npag` departs from Pmetrics's implementation, not from
the published likelihood: it scores every record with the package's own residual error, whose
variance is a function of the prediction, as every other MANTRA likelihood is; nlmixr2est's `npag`
does the same.

The two are different likelihoods whenever the error depends on the level: proportional, power or
combined error, or any Pmetrics polynomial with a non-constant term. They coincide only where the
standard deviation is a constant: an additive error in MANTRA, a constant polynomial in Pmetrics. Under a proportional error:
- Pmetrics's `sd` is a constant per record;
- MANTRA's `sd` moves with the support point.

Each tool then maximizes its own law. On the first evidence layer's data
(`validation/nonparametric`, "Pmetrics"), each support is about two nats better than the other's on
its own law. The three tools' supports put the same mass at nearly the same locations. A MANTRA
`npag` result is therefore an NPML of the package's likelihood, not a Pmetrics NPAG estimate, and is
not to be reported as one.

## What it computes

- **The fixed grid.** On given points, the weights that maximize `sum_i ln (Psi p)_i` over the
  simplex, by Burke's primal-dual interior point (`nonparametric::interior_point`). Each row of
  `Psi` is scaled by its largest entry, which shifts the log-likelihood by a known constant and
  leaves the weights unchanged. Each iteration factors an `N x N` matrix. Near the
  solution that matrix can be singular to rounding although it is positive definite as written;
  where its Cholesky factorization fails, the same factor is taken from an orthogonal reduction of
  the matrix's square root, without forming the product (issue #308).
- **The adaptive grid** (`nonparametric::grid`, the paper's Algorithms 1 to 3). Each cycle solves
  the fixed grid and keeps the points whose weight exceeds `condensation` times the largest. It
  solves again, and records the change in the log-likelihood from that pruning. It then adds
  daughters `eta +- eps (b_d - a_d) e_d` that lie in the box and are at least `minimum_distance`
  from every point. `eps` halves when a cycle gains less than `likelihood_tolerance`. When `eps`
  reaches its floor, the search stops if two such floors agree within `restart_tolerance`
  (`converged_grid`); otherwise `eps` resets. `cycle_budget` is the named budget stop.
- **The shared parameters.** These are the residual parameters and every free fixed effect that no
  random effect is mu-referenced to. Each round runs the adaptive search at their values, then one
  exact EM step at fixed support: the shared surrogate
  (`expectation_maximization::surrogate`, unchanged) over the support points, weighted by each
  subject's posterior weights `P(k | y_i)`, exact zeros dropped. The rounds stop when a step gains
  less than `shared.tolerance` nats (`settled`), and a last search runs at those values, so the
  reported support is the grid's maximum for the reported shared parameters. `round_budget` is the
  named budget stop.
- **What is held.** A fixed effect that a random effect is mu-referenced to is confounded with
  where the support lies. It is held at its package value as the support's reference, and named.
  The package's Omega is not read and not estimated.

### Occasion effects (issue #494)

On a plan with an occasion-level block the mixing distribution is still a distribution of the
**subject-level** effects alone. An occasion's effects `kappa` (and a period's inside it) stay Gaussian, a fresh draw of
`N(0, Pi)` in each occasion, and a support point's likelihood integrates them:

```text
Psi_ik = int p(y_i | eta_k, kappa_i) prod_g N(kappa_ig; 0, Pi) dkappa_i
```

So the stage estimates a discrete law of the subject-level effects beside a Gaussian law between
occasions. A support over every occasion's effects together would be another estimand, and it would
say nothing of an occasion that was not observed.

- **The integral** is over all of a subject's occasions at once, because what one occasion leaves in
  the body is read by the next. The rule is adaptive Gauss-Hermite quadrature, a tensor grid of
  `occasion_nodes_per_effect` nodes centred at the integrand's mode in `kappa` and scaled by its
  Hessian there (`mantra_engine::occasion_integral`). It is exact where the records are linear in
  `kappa` with Gaussian errors. A grid with more points per subject than the runtime policy allows is
  refused.
- **`Pi` is a shared parameter.** The EM step at fixed support sets it to the posterior second moment
  of the occasion effects, pooled over occasions and over each subject's support points. The residual
  parameters and the free fixed effects move by the surrogate over the same points.
- **What is held** is read from the model with every `kappa` at zero, so a fixed effect with a
  subject-level effect is the support's reference, whether or not an occasion effect acts on it too.
- **The result** has `occasion_integral`: the rule, its nodes, the effects and occasions integrated,
  the mode searches that stopped short, and the log-likelihood at the reported point with two more
  nodes per effect. Its distance from `log_likelihood` is what the grid leaves out. `model` has the
  estimated `Pi`, and the package's own Omega.
- Simulation from such a support is refused by name: the simulator draws from supplied effects on
  single-level plans only.

The initial grid is a prefix of an Owen-scrambled Sobol' sequence (`mantra_engine::sobol`, at most
20 effects) in the box. The paper uses Faure points; both are low-discrepancy and nested.

## The request

`SupportDistributionPolicy`. Only `box` is required.

| Field | Default | Meaning |
|---|---|---|
| `box` | required | `{lower, upper}`, one interval per subject-level random effect in the plan's order |
| `initial_points` | 2048 | the Sobol' prefix the first search starts from |
| `seed` | 20261304 | the Sobol' scramble's seed |
| `grid` | the paper's | `initial_eps` 0.2, `eps_floor` 1e-4, `likelihood_tolerance` 1e-4, `restart_tolerance` 1e-2, `minimum_distance` 1e-4, `condensation` 1e-3, `max_cycles` 1000 |
| `interior_point` | the paper's | `tolerance` 1e-8, `max_iterations` 100 |
| `shared` | on | `update`, `max_rounds` 20, `steps` 20, `gradient_tolerance` 1e-6, `tolerance` 1e-4 |
| `max_subjects` | 2000 | the subject limit: the interior point's `N x N` factor is the cost |
| `probes` | 256 | Sobol' points off the support at which the directional derivative is probed |
| `bootstrap` | none | `{replicates, seed, mode}`, the mode `fixed_support` or `adaptive` |
| `occasion_nodes_per_effect` | 5 | Gauss-Hermite nodes per occasion effect, on a plan with occasion effects |

The defaults that are not the paper's were decided at gate GC (2026-11-20): 2048 initial points,
2000 subjects, no bootstrap unless declared. No column-pivoted QR condensation follows the weight
threshold. In every evidence run, condensation by weight alone kept no more points than subjects
and the certificate held; QR would only drop nearly dependent columns, whose weights are not unique.

## The result

`StagePayload::SupportDistribution`, a `SupportDistributionResult` (`mantra.support-distribution/
v1alpha1`):

- **`support`**: each point's stable id, effects and weight. **`log_likelihood`**: `sum_i ln (Psi
  p)_i` at the support, weights and shared parameters. The stage header's objective is its
  negative.
- **`certificate`**: the interior point's stop, iterations, `mu`, residuals and scaled duality gap
  on the reported support, and the largest directional derivative toward a support point,
  `max_k D_k`, `D_k = sum_i Psi_ik / (Psi p)_i - N`. It bounds how far the log-likelihood is below
  the maximum over mixtures of these points, and says nothing off the grid.
- **`probes`**: the largest directional derivative at Sobol' points off the support. That is a
  lower bound on its supremum, never a certificate.
- **`cycles`**, **`grid_stop`**, **`shared_rounds`**, **`shared_stop`**: the last search's cycles
  (`eps`, points, kept, pruning change, daughters and failed daughters) and every round, with the
  EM step's surrogate before and after and the log-likelihood after it.
- **`shared_parameters`**, **`held_as_reference`**, **`model`**: what moved, what was held, and the
  package at the reported shared parameters (its Omega the package's).
- **`failed_points`**: every point whose evaluation failed for some subject, with that subject and
  the reason. A failed point is never weighted or expanded.
- **`subjects`**: each subject's `ln (Psi p)_i` and posterior weights over the support.
- **`moments`**: the support's mean and covariance, labelled as summaries. They are not an Omega,
  and they enter a parametric stage only where a request declares them.
- **`occasion_integral`**: how a plan's occasion effects were integrated (above); absent on every
  other plan.
- **`bootstrap`**: each replicate's log-likelihood, mean and support size, or its failure, kept
  and counted. Support labels are not expected to agree between replicates.

A bundle is `success` only where every stop was the stage's own (`converged_grid`, an interior
point within tolerance, shared parameters `settled` or held); a budget stop gives `partial`.

**Zero and failed evaluations.** A subject's density at a point is zero where its observation term
is infinite, or where a record is refused for zero residual variance while its observation lies
outside its model there (`mantra_engine::zero_variance::is_zero_density`, as in the samplers). A
zero is exact. Every other evaluation failure fails the point. A subject with no positive
likelihood at any point that did not fail is refused by name.

## Simulation

`mantra simulate MODEL EVENTS --support-distribution BUNDLE|STAGE --replicates R` simulates new
subjects with the events' design. Each replicate gives every subject one support point, drawn by
its weight through the same inverse-CDF draw a mixture's class takes, on a stream keyed by
`(seed, "npag/v1/simulate", replicate, subject, "support_point")`. The subject is then simulated at
the fit's shared parameters. The report (`mantra.support-predictive/v1alpha1`) names each
replicate's points. A kernel-smoothed support would be another distribution and is not offered.

## The bootstrap

`bootstrap.mode`:
- `fixed_support` re-solves the weights on the stage's support from the cached likelihoods'
  resampled rows;
- `adaptive` reruns the search on each resampled population at the stage's shared parameters.

Rows are drawn on the stream `(seed, "npag/v1", replicate, "__population__", "bootstrap/rows")`,
and the replicates run on the replicate axis.

## Parallel invariance

Every entry of `Psi` is one subject's value-only observation term at one point, the subjects on the
subject axis. The Newton matrix's rows are on the subject axis too, each entry a left fold over the
points in order. Every sum over subjects goes through `mantra_exec::reduce::Accumulator`. The stage,
its bootstrap and its simulation are the same bytes at 1, 2 and 8 threads, with failed support
points (`tests/stochastic_parallel_invariance.rs`, `just stochastic-invariance-smoke`;
`crates/mantra-cli/tests/npag_cli.rs` through the binary).

## What it refuses

By name:
- group-level plans: a group's effect ties its subjects together, so the likelihood is the logarithm of
  an integral, over that effect, of a product of the subjects' mixtures. It is not concave in the
  support's weights, so neither the interior point's optimum nor the fixed-grid certificate exists;
- mixture and FREM plans, and a held `Pi` or `Rho` on an occasion plan (a mixture's classes would be a second mixing
  distribution over the same support), and a free `omega` cell read by an
  expression (occasion effects declared as `iov_lumped` are coordinates of the support, where those of
  an occasion-level block are integrated; an effect
  held at zero is not one: its box must contain zero, and the support is over the others, issue #494);
- process noise whose drift, diffusion or read-out has no exact Kalman law
  ([`differential-sde.md`](differential-sde.md)), and a censored record whose likelihood defines no probability for it;
- Omega relations;
- a plan with no random effect;
- a population prior: the support distribution has no parameters for it to describe;
- a box of the wrong dimension or an empty interval;
- more subjects than `max_subjects`.

Every other record family is taken, and so are model-triggered events (issue #308): the stage reads
the likelihood's value at each support point, and a support that does not move keeps the shared
parameters' EM step exact where the likelihood jumps. `tests/record_family_consumers.rs` and
`tests/model_event_stages.rs` hold each subject's reported density to the family's own.

Readers of a marginal fit refuse a support distribution: diagnostics, dOFV, SIR, parameter draws,
the score screen, derived metrics and a project transfer.

## Evidence

The fixed grid is held to multiplicative EM (`mantra-reference`'s `nonparametric.rs`, an independent
algorithm) on the objective and every subject's density, never on the weights, which are not
unique where columns are dependent (`tests/nonparametric_fixed_grid.rs`). The adaptive grid
reaches a 6001-point fine grid's maximum with no more points than subjects
(`tests/nonparametric_grid.rs`). On the calibration study's IV bolus with clearances from two
atoms, the stage recovers the atoms' locations and shares and moves the residual scale to the truth
(`tests/nonparametric_stage.rs`). With occasion effects (`tests/nonparametric_occasions.rs`) every
subject's density equals the dense normal mixture written out in the test, that likelihood is
stationary in `Pi` and the residual variance at the reported support, and the largest directional
derivative over a grid of the box, which bounds what weight on those points could gain, is under 0.1
nats; leaving the occasion effects at zero, or drawing one per record, gives another
value. `validation/nonparametric/` is the study, with nlmixr2's and
Pmetrics's NPAG on the same data on demand. Pmetrics's assay error is computed from the observation,
not the prediction, so its NPAG maximizes another likelihood; the study scores every support under
both.

Full citations for the works named here, with the section each claim was checked against:
`mantra references npag` (`docs/references/README.md`).
