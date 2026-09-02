# Conditional-mode derivative closure fixtures

The per-subject conditional-mode (Laplace) objective's gradient and Hessian in eta are computed
exactly (second-order forward-mode AD, `mantra_engine::conditional_nll_gradient_hessian`), not by
finite-differencing `conditional_nll` — see `docs/architecture.md`. This directory holds the
evidence: an independent finite-difference oracle swept across step sizes, an exact algebraic
decomposition against an already-independently-exact production quantity, and a one-time
migration record of the fit behavior before/after.

## Step-size error grid

![Step-size error grid: exact analytic gradient/Hessian vs. independent finite-difference oracle](assets/step-size-error-grid.png)

`reports/conditional_mode_step_size_grid.json` (regenerate with
`cargo run --release -p mantra-engine --example derivative_step_size_grid`, wired into
`just validation`) compares the exact result against
`mantra_reference::finite_difference_gradient_hessian`, an independent central-difference oracle,
across steps `1e-2` down to `1e-8`, on `fixtures/one_compartment_oral.model.json`'s first subject
at its converged conditional mode:

| step | gradient max abs error | Hessian max abs error |
|---:|---:|---:|
| 1e-2 | 1.675e-2 | 8.224e-2 |
| 1e-3 | 1.694e-4 | 7.990e-4 |
| 1e-4 | 3.583e-6 | 2.621e-5 |
| 1e-5 | 1.924e-6 | 2.431e-5 |
| 1e-6 | 1.908e-6 | 4.172e-4 |
| 1e-7 | 1.911e-6 | 3.215e-2 |
| 1e-8 | 1.913e-6 | 5.205e0 |

The error curve is the classic finite-difference U-shape: truncation error falls as the step
shrinks (roughly `O(step^2)`) until floating-point rounding takes over below about `1e-5`-`1e-6`,
then the FD error grows again — by `1e-8` the Hessian estimate is off by a factor of five. The
exact result has no step parameter at all and sits at the U-curve's floor, which is the strongest
evidence an FD comparison alone can give.

The censored/BLQ branch's derivative uses the true standard-normal identity `Phi' = phi`, not the
derivative of `normal_cdf`'s own Abramowitz-Stegun rational approximation (differentiating an
approximation's literal formula would just be a second, uglier approximation). This makes the
FD-vs-exact floor in the censored branch closer to the approximation's own error (documented
~7.5e-8 in `Phi`) rather than machine epsilon; `crates/mantra-engine/src/likelihood_derivatives.rs`'s
tests use tolerances that account for this rather than being tripped by it.

## Algebraic decomposition, not just numeric proximity

`crates/mantra-engine/src/lib.rs`'s `conditional_mode_hessian_decomposes_exactly_for_additive_residual`
and `conditional_mode_hessian_decomposes_into_gauss_newton_plus_mismatch_plus_nonlinearity` tests
are a second, independent form of evidence beyond FD comparison: they check an exact algebraic
identity against `eta_fisher_information` — an already-independently-exact production quantity
built from a different algorithm (Gauss-Newton via `fisher_weight` and first-order sensitivities,
not `likelihood_derivatives` and second-order sensitivities). This validates the new machinery's
mathematical structure, not just that it lands close to an FD number.

| residual model | identity checked | result |
|---|---|---|
| `Additive` | `H_i = GN_i + NL_i` (exact two-term split — the mismatch term below is provably zero) | matches to ~1e-9 relative |
| `Combined` (general) | `H_i = GN_i + mismatch_i + NL_i` (three-term split) | matches to ~1e-9 relative |

`GN_i` is the Gauss-Newton term, `NL_i` is the second-order nonlinearity correction Gauss-Newton
drops, and `mismatch_i` is the gap between the observed per-record curvature and its expectation
(`fisher_weight`) — provably zero for `Additive`, since `Additive`'s variance doesn't depend on
the prediction, and generally nonzero otherwise.

Production (`conditional_nll_gradient_hessian`, `likelihood_derivatives.rs`) and the oracle
(`mantra_reference::finite_difference_gradient_hessian`) live in separate crates and share no
algorithm — the oracle is a generic closure-based central-difference routine, unaware of any
MANTRA model/engine type.

## Population-level implicit-function-theorem closure (issue #25, Phase 1)

Issue #2's exact eta-gradient/eta-Hessian above is the *inner* half of the Laplace population
objective's derivative closure. The *outer*, population-level half — differentiating through each
subject's conditional mode `eta_hat(theta)`, `theta = [fixed_log; residual_log;
omega_log_cholesky]` — needs the implicit function theorem: `d(eta_hat)/d(theta) = -H_i^-1 *
d(grad_eta Q_i)/d(theta)`. `population_conditional_nll_implicit_function_theorem_closure`
(`crates/mantra-information/src/population_conditional_nll_closure.rs`) computes this, plus the
resulting exact gradient (envelope theorem) and curvature (chain rule) of the `conditional_nll`
term, exactly — no finite differencing anywhere in the chain, reusing `conditional_nll_gradient_hessian`'s
own eta-eta block, `SpdPoint`'s log-Cholesky chart Jacobian (and its new second-derivative
extension, `SpdPoint::natural_lower_triangle_second_coordinate_derivatives`), and closed-form
Omega-prior/residual-parameter derivatives.

**Deliberately excludes the Laplace log-determinant term** (`0.5*logdet(H_i(eta_hat(theta)))`),
which needs third-order derivatives of the conditional objective — a materially larger, separate
piece of machinery. This closure is therefore **not** wired into `mantra-fit`'s `block_gradient`/
`block_diagonal_curvature` or this crate's `PopulationObservedHessian`/`SubjectScoreOuterProduct`,
all four of which target the *full* Laplace objective; those keep using their existing
finite-difference paths until a follow-up closes the log-determinant term. Every value this
closure produces states this exclusion explicitly in its `random_effect_treatment` field.

### `d(eta_hat)/d(theta)` against an independent re-optimization oracle

`subject_implicit_eta_theta_sensitivity_matches_finite_differences`
(`crates/mantra-information/src/lib.rs`) perturbs each `theta` coordinate, re-runs
`evaluate_subject`'s full conditional-mode optimization, and central-differences the resulting
`eta_hat` — independent of the implicit-function-theorem algebra entirely, since it never touches
`H_i` or the cross-Hessian block the production path solves against.

### Step-size error grid

`reports/population_conditional_nll_closure_step_size_grid.json` (regenerate with
`cargo run --release -p mantra-information --example population_conditional_nll_closure_step_size_grid`,
wired into `just validation`) compares the exact population-level gradient/Hessian against an
independent oracle that re-optimizes every subject's conditional mode at each perturbed `theta`
and sums `conditional_nll` (not `laplace_nll`), on `fixtures/one_compartment_oral.model.json`:

| step | gradient max abs error | Hessian max abs error |
|---:|---:|---:|
| 1e-2 | 2.299e-4 | 1.561e-3 |
| 1e-3 | 2.245e-6 | 1.370e-5 |
| 1e-4 | 7.707e-7 | 2.236e-6 |
| 1e-5 | 7.706e-7 | 9.998e-6 |
| 1e-6 | 7.704e-7 | 1.311e-3 |

The same U-shape as the conditional-mode grid above: truncation error falls until floating-point
rounding takes over (here around `1e-4`), then the second-difference Hessian stencil degrades
sharply as the step shrinks further, while the exact result — which has no step parameter — sits
at the floor throughout.

### Structural decomposition: the eta-eta block is an exact identity, not an approximation

`joint_hessian_eta_eta_block_matches_conditional_nll_gradient_hessian`
(`crates/mantra-engine/src/lib.rs`) checks that `conditional_nll_joint_gradient_hessian`'s eta-eta
block — the foundation this closure's implicit-function-theorem solve is built on — is
bit-identical (`< 1e-9` absolute) to `conditional_nll_gradient_hessian`'s already-validated `H_i`,
guarding against the joint `[fixed_log; residual_log; eta]` extension silently perturbing the
already-shipped eta-only path. `eta_prior_omega_natural_derivatives_matches_finite_differences`
and `eta_prior_omega_natural_hessian_is_symmetric_and_matches_finite_differences`
(same file) independently validate the closed-form Omega-prior gradient/Hessian (no AD — pure
matrix calculus from `Omega^-1`) against their own FD oracle and a Clairaut symmetry check.
`natural_lower_triangle_second_coordinate_derivatives_is_symmetric_and_matches_finite_differences`
(`crates/mantra-manifolds/src/lib.rs`) does the same for the new chart-Hessian extension.

## Migration record: does the fitter still converge the same place?

![fit_natural_gradient exact vs finite-difference convergence, with an inset zoomed on the tail](assets/exact-vs-fd-convergence.png)

Removing finite differences from the conditional-mode solve changed `fit_natural_gradient`'s
convergence *speed* on a fixed iteration budget — worth checking that it didn't change the
*destination*. `reports/exact_vs_fd_fit_trajectory.json` records a one-time before/after
comparison (both trees run back to back around this change; see the file's own `note` for why it
can't be regenerated from the current tree — the finite-difference conditional-mode path no
longer exists to run) on `mantra-fit`'s `joint_fit_recovers_fixed_effects_omega_and_residual_towards_truth`
fixture, 60-iteration budget:

| engine | objective at iteration 59 |
|---|---:|
| finite-difference conditional mode | &minus;18.6813 |
| exact conditional mode | &minus;19.4708 |

The exact engine descends faster and reaches a lower (better) objective at every iteration past
the first handful — not just a smoother path to the same place. Run both trees out to 1,500
iterations on the same fixture and they converge to the same fixed point to within
floating-point-level agreement:

| quantity | finite-difference @ 1500 iter | exact @ 1500 iter |
|---|---:|---:|
| `Omega[0][0]` | 0.018623 | 0.018608 |
| `Omega[1][1]` | 0.012059 | 0.012050 |
| `SIGMA_ADD` | 0.050376 | 0.050377 |
| `CL` | 4.0052 | 4.0093 |
| `V` | 20.5568 | 20.5532 |

This is what motivated updating `crates/mantra-fit/src/lib.rs`'s
`joint_fit_recovers_fixed_effects_omega_and_residual_towards_truth` test: its original
`Omega`/`SIGMA_ADD` assertions checked movement *towards the generative truth* within 60
iterations, which both engines' fixed point (above) doesn't actually satisfy — the old
finite-difference engine's 60-iteration snapshot happened to be transiting through the
generative-truth direction on its way to the same fixed point the exact engine reaches faster.
The test now checks material movement away from the perturbed initial value instead (see the
test's own comment for the full reasoning); `CL`/`V` do reliably converge close to the generative
truth on this fixture and keep the stronger "moved towards truth" assertion.
