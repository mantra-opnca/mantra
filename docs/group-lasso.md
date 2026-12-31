# The group LASSO as a fit (issue #368)

`mantra fit --optimizer group-lasso --group-lasso-request FILE` fits a model under a group-LASSO
penalty at one declared `lambda`, whatever its latent structure (section 9). The estimate is a **penalized estimate**, named
`lasso(<objective>)`. It is not a marginal fit, and every reader of a marginal fit refuses it by
name.

Evidence: `crates/mantra-fit/tests/group_lasso_catalog.rs`,
`crates/mantra-fit/tests/group_lasso_structured.rs` (occasions, groups and mixtures) and
`validation/covariates_bayesian/README.md` ("Penalized fit").

## 1. What is minimized

```
F(theta) = L(theta) + lambda * sum_g w_g * || u_g theta_g ||_2
```

- `L` is the `LaplaceContinuous` negative log-likelihood of the population, the production
  evaluation and its exact gradient and Hessian in the chart.
- `theta_g` are the coefficients of group `g`: free, real-domain fixed effects, whose chart
  coordinate is their value. A parameter on any other chart is refused by name, since a penalty on
  a logged coordinate would shrink toward one, not toward no effect.
- `w_g` is the group's weight, the square root of its size unless declared.
- `u` is each coefficient's unit (one unless declared): the penalty reads `u * theta`, so a
  coefficient of a covariate in its raw units can be penalized as one per standard deviation.
- Every other coordinate (structural parameters, Omega, residual parameters) is estimated with no
  penalty.

## 2. The request

A JSON document, an analysis request (`FitConfig::group_lasso`), never part of a model package:

```json
{
  "groups": [
    {"id": "CL~WT", "parameters": ["BETA_CL"]},
    {"id": "V~WT", "parameters": ["BETA_V"]}
  ],
  "lambda": 0.5,
  "units": {"BETA_V": 2.0},
  "max_iterations": 100
}
```

- `groups`: at least one; each names its coefficients, and optionally its `weight`. A coefficient
  belongs to one group.
- `lambda`: finite and nonnegative. Zero is the unpenalized objective.
- `units`: optional, positive and finite, only for penalized coefficients.
- `max_iterations`: the proximal Newton budget (default 100). `FitConfig::max_iterations` is not
  read.

The group declaration is the one the Bayesian shrinkage priors use
(`docs/bayesian-covariate-search.md`), so a penalized fit and a Bayesian group LASSO over the same
groups are declared alike. They are different estimates: the penalized fit is a mode of the
marginal density with the scales integrated out, the Bayesian one a posterior.

## 3. The method and its stop

Proximal Newton (`mantra_fit::group_lasso::solver`): at each iterate the smooth part is replaced by
its second-order model with the penalty kept as it is, the model is minimized by block coordinate
descent (each group's block by its exact proximal step), and a backtracking search accepts the step
on the penalized value. A group whose gradient cannot overcome its threshold is held at **exactly
zero**, not near it.

The fit is `converged` when the solver settled and the proximal condition holds:

- for a group not at zero, `|| grad_g L + lambda w_g u_g^2 theta_g / ||u_g theta_g|| ||`;
- for a group at zero, the excess of `|| grad_g L / u_g ||` over `lambda w_g`;
- for an unpenalized coordinate, its gradient.

The largest of these, `kkt_residual`, must be within `kkt_tolerance` (1e-4) of `1 + |F|`. An
iteration that finds no step that decreases the penalized value, or spends its budget, gives the
point it reached with `converged` and `settled` false and the reason in the boundary diagnostics. The
optimizer's own stopping settings are the solver's: a declared `stopping` policy, saddle audit,
latent coordinates or fixed-effect metric is refused as one it would ignore.

An iteration follows its own modes (`FollowedObjective`): each evaluation's conditional-mode
searches start from the modes of the last point evaluated with derivatives, which is the point
the solver adopted, as every fitter's searches do. A trial read for its value alone moves no seed,
so a trial and its adoption are one evaluation, and each fit, fold or path owns its own seeds, so
nothing another thread does reaches it. A search that still ends where a subject's conditional
Hessian has no factor, and so no Laplace term (issue #276), is run once more from the prior mean,
and the point is refused as a trial only if that fails too. With every search started from the
start's modes instead, an exact path on a two-compartment model lost its line search at its
fourth or fifth penalty and left every smaller one unreached (`validation/covariates_bayesian`).
The underlying `ProductionObjective::terms` keeps fixed seeds and is a function of the coordinates
alone.

Where no step along the proximal Newton direction decreases the penalized objective, the model's
curvature is damped (`H + mu I`, `mu` from `1e-4` to `1e4` of the largest diagonal entry) and the
shorter direction searched in turn; a damped model only proposes, a step is accepted on the
objective's own decrease, and the stop reads the undamped model alone. It does not rescue a fit
that has walked beside a fold of the Laplace approximation, where a subject's conditional Hessian
is nearly singular: there the objective's gradient is of order `1e7`, its Hessian's smallest
eigenvalue of order `-1e15`, and the value moves by a nat over a step of `1e-12`, so no direction
has a decrease the objective resolves. One training fold of 32 subjects and 40 coefficients ended
so at its seventh penalty (`validation/covariates_bayesian`); the fit fails by name
(`no step along the proximal Newton direction...`) and a path records every penalty it did not
reach.

## 4. The result

An ordinary fit result with a `group_lasso` record:

| Field | Meaning |
| --- | --- |
| `objective` | `lasso(LaplaceContinuous)` |
| `components` | `likelihood`, `penalty` and their `total`; the result's `objective` is the total |
| `lambda`, `units` | as declared |
| `groups` | per group: its parameters, weight, `norm` (`\|\|u_g theta_g\|\|`), `zeroed`, and its own `kkt_residual` |
| `kkt_residual`, `kkt_tolerance` | the stop test |
| `iterations`, `settled`, `path` | the solver's count, whether it settled, and each iterate's likelihood and penalty |

The population evaluation, the conditional-Hessian audit and the objective decomposition are
those of the likelihood at the estimate, as for any fit; the penalty is reported apart and is
never apportioned to an endpoint. A boundary diagnostic, `penalized_fit: ...`, says in words what
the estimate is.

## 5. What refuses it

A penalized estimate's coefficients are shrunk and its objective carries the penalty, so:

| Reader | What it does |
| --- | --- |
| Default uncertainty step of `mantra fit` | keeps the fit, records `uncertainty_unavailable` naming the reason (issue #323) |
| `--uncertainty-request`, `--uncertainty-draws`, `--uncertainty-d-ofv` with the optimizer | refused before the fit |
| `mantra uncertainty`, draws, dOFV | refused by name |
| SIR | refused by name |
| The covariate score screen (`screen-covariates`) | refused as a null |
| PostRe's banks (`postre bank`) | refused as a base fit |
| AIC and BIC in a project | refused by name |
| Project comparisons | the `group lasso penalty` check: a penalized objective is compared only with the same objective under the same `lambda`, groups, weights and units |

The remedy each names is the same: refit the selected structure without the penalty.

Also refused, by name:

- every other optimizer handed a group-LASSO request, and `group-lasso` without one;
- a population prior beside the request. The issue left this open; it is refused because a prior
  on a penalized coefficient would be a second shrinkage of unstated meaning, and a prior on the
  other coordinates would make the estimate a mode of neither objective. A Bayesian reading of the
  group LASSO is the `bayesian_group_lasso` prior factor under a posterior sampler;
- a segmented plan, whose objective is its own (`docs/segmented-iov.md`);
- a group naming a FREM covariate's mean, threshold or cell logit (section 9);
- `mantra benchmark-fit` (its timer observes attempted outer iterations of the catalog's
  line-search and trust-region loops) and a tuning sweep that folds the request into a stage.

## 6. Choosing the penalty

This optimizer fits at one penalty. A penalty path with cross-validation over subject folds is
`mantra postre lasso` (`docs/postre.md`), whose `--exact` backend runs this same solver on the same
objective; `validation/covariates_bayesian` holds the two to the same point at the same penalty.

## 7. Thread invariance

The smooth part is the production evaluation, reduced in the runtime policy's declared order, and
the solver is serial: the result is bitwise the same at every thread count
(`a_penalized_fit_meets_the_proximal_condition_and_is_the_library_fit`).

## 8. Benchmarks

The parallel, large-scale and optimizer-scaling benchmark models have no real-domain coefficient
to penalize, so their tables exclude this optimizer by name with that reason
(`OptimizerKind::require_accounted_for`); its time is recorded with the covariate study.

## 9. Occasions, groups and mixtures (issue #494)

- **Occasion, group, nested group and group-with-occasion plans** run the same solver
  (`group_lasso/structured.rs`). The structure's own fitter supplies the objective, its gradient and
  the curvature its trust region steps by. A trial is one evaluation, and an accepted step adopts
  that same evaluation. The result is the structure's own type with the `group_lasso` record, and
  its trace holds the penalized objective, with the proximal condition's residual where another
  fit's has its gradient norm.
- **A mixture** is fitted with its class weights as unpenalized coordinates, fixed or estimated.
- **A FREM plan** is fitted with its FREM section's coordinates unpenalized. What can be penalized is a
  coefficient of an individual parameter or a category's level shift, where zero means no effect. A
  covariate's mean, threshold or cell logit describes the covariate's distribution and is refused; a
  continuous covariate's effect is a covariance and has no coefficient to shrink.
- **A variance carried to zero is questioned.** The solver has no trust region, so one long step can
  carry a log variance to where the objective is flat, and the proximal condition then holds there
  whether or not zero is the estimate. As for the structured line searches
  (`collapsed_variance.rs`), the variance is raised again, alone; where that lowers the objective the
  fit goes on from there and names it in `collapsed_variance_reopened`, and after three returns it is
  not converged. On two of the test cohorts, without this, the fit ended 0.4 and 0.9 nats too high
  with its condition met. A single-level fit is not asked.
- **The closing comparison** of two starts per block resumes the penalized iteration where it finds
  lower modes, on the budget left (issue #400).

The tests hold each structure to `rtr` three ways: at `lambda = 0` the two objectives agree; with a
coefficient held at its penalized estimate, `rtr` on the rest gives the same likelihood; and at a
penalty large enough to hold a group at zero, the fit is `rtr`'s on the model without it.
