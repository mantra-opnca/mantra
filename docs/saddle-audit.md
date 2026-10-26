# Saddle audits and curvature-guided resets

Issue #286. An opt-in analysis request on `FitConfig` (`saddle_audit`), on `mantra fit`
(`--saddle-*`), in R (`mantra_fit(saddle_policy = ..., ...)`), in a screening request's fit
settings and in a comparison's recorded settings. Off by default: a fit without it does exactly what
it did before, and its result and bundle carry no saddle field.

## Why

Every population optimizer reads convergence from the gradient. At a stationary point that is not a
minimum, it stops and reports convergence. `validation/uncertainty_failure` S3 builds one: an oral
model that is exactly symmetric under exchanging the absorption and elimination rates, started at
the optimum of the model with one rate. Every optimizer stops there at once, 248 NLL units above the
minimum. The observed Hessian has a negative eigenvalue (−270.2) along the antisymmetric
direction, and the expected information is singular along it.

## What it computes

Let `c` be the fit's chart point and `f(c)` the total negative log-likelihood of the declared
objective (`LaplaceContinuous`; a `−2 log L` objective function value is twice it, up to constant
terms). The audit keeps three objects apart:

- `g = ∇f(c)`, the gradient.
- `K`, the observed pullback Hessian of `f` under the fit's additive chart retraction. This is the
  exact coordinate Hessian, Laplace log-determinant derivatives included, from the
  implicit-function-theorem closure. It is not the intrinsic Riemannian Hessian away from a
  stationary point (#167). The audit always reads it with the exact log-determinant curvature,
  whatever curvature model the optimizer itself uses.
- `G = L Lᵀ`, a declared positive-definite metric that measures curvature and step length.

`A = L⁻¹ K L⁻ᵀ` is formed by triangular solves, never an explicit inverse. Its eigenpair
`A u = λ u` gives the witness `v = L⁻ᵀ u`, with `vᵀ G v = 1` and `vᵀ K v = λ`. The stationarity
measure is `‖L⁻¹ g‖ = sqrt(gᵀ G⁻¹ g)`. An expected information or a quasi-Newton matrix may shape
`G`; it never stands in for `K`. The tests hold a positive-definite stand-in for `K` to failing the
saddle test.

### The metric: unit-reference unless declared otherwise

- `unit_reference`: `G = D⁻²`, where `D` holds the chart coordinates' own units
  (`chart_units.rs`).
  - A logged or logit coordinate has unit one.
  - A strict-lower log-Cholesky coordinate has its row effect's prior standard deviation.
  - A `real`-domain fixed effect (identity chart) and a `nonnegative` one (square chart) have no
    unit of their own. Each needs a declared scale (`scales`, `--saddle-scale NAME=LENGTH`), or the
    request is refused by name. Naming any other parameter is refused too.

  This metric is an optimization length. It carries no statistical information.
- `information`: the fit's Fisher-type search metric at the anchor (`rbfgs::assemble_metric`'s
  blocks), with no ridge. Its spectrum is the uncertainty reports' `metric_spectrum`, and the report
  records how each block was assembled (Auto switches, replaced blocks). If it is not numerically
  positive definite, the audit is `inconclusive` with `metric_singular`. No ridge is invented and
  the metric is never switched silently. S3 is that case: the information metric cannot see an
  exchange-symmetry saddle, so the caller declares `unit_reference` for a new audit. A Monte Carlo
  information metric (a seeded, noisy estimate) is refused.

## The audit

The audit reads every exit a fit reports as converged: the gradient test, a plateau, either
noise-floor stop, and a start that already meets the gradient test. It does not read a budget, the
opt-in stop on a nearly singular conditional Hessian, a fit stopped at an accepted point, or an
unresolved radius collapse. Those are not convergence.

1. **Stationarity gate.** `sqrt(gᵀ G⁻¹ g) ≤ gradient_tolerance`. The default is the plateau bound
   `gradient_tolerance × plateau_gradient_multiplier` the fitters already accept. Outside the gate
   the exit is reported `not_stationary` and is never escaped.
2. **What the objective resolves**, `δ_f`. This is the largest of three recorded terms:
   - the `generic_ode` solver error;
   - fresh conditional-mode searches against fresh searches solved
     `REFERENCE_ETA_TOLERANCE_FACTOR` tighter, together with the warm evaluation the fit holds
     against a fresh one (#34);
   - rounding of the population sum.
3. **Reliability.** The audit is `inconclusive`, by name, when:
   - a subject's mode search did not converge;
   - a latent vector was eliminated through a shifted factor;
   - a Hessian failed;
   - a subject failed;
   - a conditional Hessian is not positive definite, could not be audited, or is nearly singular
     against `conditional_hessian_flag_below` (S4). There, the observed Hessian is not the
     objective's curvature.

   The audit never manufactures a Laplace term.
4. **Classification against a reference** (#297). The witness's curvature is read in the reference
   an uncertainty report uses for an observed Hessian (`metric_spectrum::stationary_reference`):
   modes solved tighter, at the stationary point reached by Newton corrections the fit could not
   have resolved. Against `curvature_tolerance + allowance` (eigenpair residual plus the
   `1e-10 × max|λ|` null convention), the result is one of:
   - `negative_curvature_detected`;
   - `near_flat`;
   - `no_negative_curvature_to_tolerance`;
   - `inconclusive`, where the evaluated curvature is no closer to the reference than the reference
     is to zero.

   The default `curvature_tolerance` is `4 δ_f / r²`: the curvature whose step of the initial radius
   `r` changes the objective by no more than twice what it resolves. Eigenvalues within the
   reference's shift of the smallest form a cluster; inside it the witness follows the descent
   direction's projection where there is one.
5. **Direction.** The sign is made deterministic: the largest component positive, the lowest index
   on a tie, then `gᵀ v ≤ 0`. Where the objective cannot tell the two signs' predicted decreases
   apart (`2 r |gᵀ v| ≤ 2 δ_f`, as at an exactly stationary point), both are tried, `+v` first. The
   second is kept only if its decrease is larger by more than `2 δ_f`.

## The escape (policy `escape`)

At a stationary point with `negative_curvature_detected`, and while `max_resets` remains:

- **Trial step.** `s = r v` is tried with predicted decrease `−(gᵀ s + ½ λ r²)`. It is evaluated
  exactly as the fit evaluates a trial: the covariance pivot floor, #276's refusals, and failed
  subjects kept in the denominator.
- **Acceptance.** All three must hold:
  - the predicted decrease is above `δ_f`;
  - the actual decrease is above `2 δ_f`;
  - the agreement ratio is at least the fit's own `StoppingPolicy::acceptance_ratio`.
- **Refusal.** A refused trial quarters `r`, down to `min_radius` or `max_trials`. A step is never
  made by dividing by a small eigenvalue.
- **Adoption and resumption.** An accepted step is adopted into the fit's one run. Its modes become
  the warm start, its exclusions and diagnostics are kept, and the derivatives the optimizer
  resumes from are recomputed. If they cannot be computed, the point is restored and the trial is
  recorded as `candidate_derivative_error`. The optimizer then resumes with fresh state: no BFGS or
  L-BFGS history, a fresh trust-region radius.
- **Budget.** The fit's `max_iterations` is one budget over every episode, never renewed. The trace
  numbers iterations across episodes.
- **Re-audit and resets.** Each new convergence candidate is audited again. `max_resets` counts
  attempts, including one whose every trial was refused.

## Outcomes and what they do to `converged`

| `outcome` (at the reported point) | `converged` |
|---|---|
| `no_negative_curvature_to_tolerance`: a necessary condition for a local minimum, never a proof of one (a higher-order saddle remains possible) | the optimizer's |
| `near_flat` | the optimizer's |
| `not_stationary`: a first-order exit with no stationarity certificate | the optimizer's |
| `inconclusive` | the optimizer's, with `saddle_audit_inconclusive` |
| `negative_curvature_unconfirmed`: every trial along the witness was evaluated and none decreased the objective by more than it resolves, so the objective refutes the quadratic model | the optimizer's, with `saddle_audit_negative_curvature_unconfirmed` |
| `negative_curvature_remains` under `audit` | the optimizer's, with `saddle_audit_negative_curvature` naming a saddle or maximum |
| `negative_curvature_remains` under `escape` (the resets ran out, or nothing along the witness evaluated) | **false**, with `saddle_audit_negative_curvature` |
| `not_audited` (the last episode ended on its budget or a stop) | the optimizer's |

An escape never qualifies an uncertainty report. The final fit's diagnostics and uncertainty are
computed at the reported point, as for any fit.

## The request

| Field | Flag | Default |
|---|---|---|
| `policy` | `--saddle-policy off\|audit\|escape` | `off` |
| `metric` | `--saddle-metric unit-reference\|information`, `--saddle-scale NAME=LENGTH` | `unit_reference` (recorded in `resolved.metric`) |
| `max_resets` | `--saddle-max-resets` | 1 (escape only) |
| `gradient_tolerance` | `--saddle-gradient-tolerance` | plateau bound |
| `curvature_tolerance` | `--saddle-curvature-tolerance` | `4 δ_f / r²` |
| `initial_radius` | `--saddle-radius` | 1 (escape only) |
| `min_radius` | `--saddle-min-radius` | `1e-6` (escape only) |
| `max_trials` | `--saddle-max-trials` | 8 (escape only) |

The defaults were frozen at the study's first decision gate, before the full comparison ran.
The metric's default was settled at its second gate: unit-reference, because an information metric
is singular at an exchange-symmetric saddle. That held at every such saddle in the study. A knob
that has no effect under the declared policy is refused by name, as are settings under `off`.

## Decisions on the extensions (second decision gate)

- **Exploration mode is not promoted.** From a saddle, metric-ball exploration matched chart-jitter
  restarts at about ten times the escape's cost, and it never beat the escape there. Under `bfgs` it
  reached the minimum slightly more often (30 against 21 of 400 natural starts) at about seven times
  the cost, with overlapping intervals. It stays a comparison arm.
- **No HVP/Lanczos path.** Every case in the evidence has at most nine chart coordinates, where the
  dense audit costs about two Hessians. A chart that needs a matrix-free search is a new issue.
- **No intrinsic-Hessian variant.** The additive-chart pullback Hessian found and escaped every
  saddle in the study, and the intrinsic RTR Hessian was already measured and not adopted (#167).

## Scope

The audit covers the single-level `LaplaceContinuous` fitters: `rtr`, `rbfgs`, `bfgs`, `lbfgs`,
`natural_gradient`, `fisher` and `euclidean`. It is refused by name for:

- a `population_mixture` plan or a FREM plan;
- `AdaptiveGaussHermiteContinuous`, which must be validated end to end with its node grid and is
  never audited with Laplace derivatives;
- the occasion, group, group-chain and group-occasion fitters;
- the joint simultaneous step;
- the intrinsic RTR comparator.

The audit is interior only. A boundary optimum needs a feasible-direction treatment it does not
have.

## The report

`FitResult::saddle_audit` records:

- the request and its resolved values;
- the objective and the Hessian in words;
- the first and the final episode's stop, and resets attempted and accepted;
- for every audit:
  - the anchor, trigger and objective;
  - the metric gradient norm and stationarity;
  - the classification and its detail;
  - the eigenvalues, reference curvature and its record, allowance, tolerance and basis;
  - the cluster size and the witness;
  - the objective allowance's terms;
  - the metric's provenance;
  - every trial (radius, sign, predicted and actual decrease, ratio, candidate objective,
    rejection);
  - the episode it resumed, and the evaluations it spent;
- the final outcome.

Thread counts never change it (`--test saddle_reset`).

## Limits

It does not find a global optimum. A clear audit is not a minimum certificate. Degenerate saddles
and other basins are research cases. The S3 saddle is reached by construction. How often ordinary
fits stop at a saddle is a separate question, which the study's full tier measures as its own
stratum.

## Evidence

`validation/saddle_reset/README.md`. The smoke tier reruns every commit (`just saddle-reset`). The full
study (`just saddle-reset-full`) adds the S4 control and the preregistered equal-budget comparison:
- **From an exact saddle**, the escape recovers every constructed start in about a tenth of the iterations restarts
  spend.
- **From natural starts under `rtr`**, no fit stopped at a saddle, and the audit changed nothing.
- **Under `bfgs`**, the failures from natural starts are mostly degenerate regions, not saddles. The audit names the
  ones at negative curvature, and no arm repairs them.
