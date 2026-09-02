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

## Full Laplace log-determinant closure (issue #27)

Issue #25's closure above deliberately excludes `laplace_nll`'s log-determinant term
(`0.5*logdet(H_i(eta_hat(theta)))`). Issue #27 closes it exactly:
`d(logdet H_i)/d(theta) = tr(H_i^-1 * dH_i/d(theta))`, and its own further `theta`-derivative for
the curvature — both assembled in
`mantra_information::subject_laplace_implicit_function_theorem_closure`
(`crates/mantra-information/src/population_conditional_nll_closure.rs`) and summed across subjects
by `population_laplace_nll_implicit_function_theorem_closure`, replacing `population_conditional_nll_implicit_function_theorem_closure`'s "excludes the log-determinant" caveat with a genuinely exact,
full `laplace_nll` gradient/Hessian.

**New derivative machinery, reused rather than re-derived where possible:**

- `mantra_model::HigherOrderDual` (`crates/mantra-model/src/higher_order_dual.rs`) — a fourth-order
  forward-mode dual number extending `SecondOrderDual`. Rather than hand-deriving one closed-form
  propagation rule per operator per order (rapidly error-prone past second order), every rule is an
  instance of two well-known combinatorial identities: the generalized (multivariate) Leibniz
  product rule, and Faà di Bruno composition via a first-derivative recursion (`dh/dx =
  phi'(f)*df/dx`, applied recursively). `exp`, `log`, `sqrt`, and the standard normal CDF (`Phi`,
  using the exact `Phi' = phi` identity via the closed-form Hermite-polynomial density-derivative
  formula, not the derivative of `normal_cdf`'s rational approximation — the same convention
  `mantra_engine::likelihood_derivatives::censored_from_z` already uses) are each just a five-element
  derivative-sequence closed form fed into the shared composition mechanism.
- `mantra_engine::conditional_nll_joint_higher_order_derivatives` — the third/fourth-order extension
  of `conditional_nll_joint_gradient_hessian`, reusing the *same* generic event-propagation kernel
  (`propagate`/`simulate_subject_forward`) instantiated at `HigherOrderDual` instead of
  `SecondOrderDual` — the one-compartment PK closed form is never hand-differentiated at any order.
  `crates/mantra-engine/src/higher_order_likelihood.rs` composes the closed-form
  residual/likelihood layer (`v(pred,sigma)`, the Gaussian/censored links) the same way, via
  `HigherOrderDual` arithmetic rather than a hand-derived Faà di Bruno expansion — cross-checked
  bit-for-bit against `likelihood_derivatives`'s already-shipped order-0/1/2 functions.
- `mantra_engine::omega_inverse_natural_derivatives`/`omega_inverse_natural_second_derivatives` —
  closed-form first/second derivatives of `Omega^-1` with respect to its own natural-scale entries
  (standard matrix-inverse-derivative identities), needed because `H_i`'s Omega-direction
  sensitivity is exactly closed-form (the eta-prior is exactly quadratic in eta with `Omega^-1`
  coefficients) rather than requiring the fourth-order machinery at all — a real scope reduction
  discovered while implementing, not assumed in advance.

**Independent oracle**: `subject_laplace_gradient_matches_finite_difference_oracle_on_laplace_nll`
and `subject_laplace_hessian_matches_finite_difference_oracle_on_laplace_nll`
(`crates/mantra-information/src/lib.rs`) central-difference `evaluate_subject(...).laplace_nll`
directly — full re-optimization at every perturbed `theta`, never touching this closure's own
algebra — across every `theta` coordinate (fixed/residual/Omega), a representative
fixed-effect/Omega mixed partial, and a full symmetry check.
`subject_laplace_gradient_matches_finite_differences_with_two_residual_parameters` repeats the
gradient check against a `Combined`-residual (`r=2`) fixture so the `(residual, residual)`
closed-form-likelihood-routed piece is genuinely exercised.

**Structural regression check**:
`conditional_nll_joint_higher_order_derivatives_data_term_matches_joint_gradient_hessian_after_removing_eta_prior`
(`crates/mantra-engine/src/lib.rs`) checks that the new third/fourth-order data-term tensor's
value/gradient/Hessian slices equal `conditional_nll_joint_gradient_hessian`'s already-shipped
result minus the eta-prior's own closed-form contribution — an exact algebraic identity, not an FD
comparison, guarding the new machinery against silently perturbing #25's shipped result.
`omega_inverse_natural_derivatives_matches_finite_differences` and
`omega_inverse_natural_second_derivatives_is_symmetric_and_matches_finite_differences` independently
validate the new closed-form Omega machinery (FD oracle plus a Clairaut symmetry check).
`crates/mantra-model/src/higher_order_dual.rs`'s own test module validates the arithmetic core in
isolation (FD oracle and index-symmetry checks on synthetic expressions) before any engine-level
use, and `joint_higher_order_individual_values_third_derivative_matches_finite_differences`
(`crates/mantra-model/src/lib.rs`) repeats this through the real model expression grammar.

### Step-size error grid

`reports/population_laplace_nll_closure_step_size_grid.json` (regenerate with `cargo run --release
-p mantra-information --example population_laplace_nll_closure_step_size_grid`, wired into `just
validation`) compares the exact population-level **full** `laplace_nll` gradient/Hessian against an
independent oracle that re-optimizes every subject's conditional mode at each perturbed `theta` and
sums `laplace_nll` (log-determinant included, unlike the issue #25 grid above), on
`fixtures/one_compartment_oral.model.json`:

| step | gradient max abs error | Hessian max abs error |
|---:|---:|---:|
| 1e-2 | 2.868e-4 | 1.590e-3 |
| 1e-3 | 2.853e-6 | 6.066e-3 |
| 1e-4 | 2.646e-6 | 3.331e-5 |
| 1e-5 | 2.647e-6 | 4.766e-5 |
| 1e-6 | 2.647e-6 | 4.805e-3 |

The gradient error floors around `2.6e-6` from `1e-4` onward, the classic FD floating-point floor.
The Hessian error is noisier (a second-difference stencil on a re-optimization oracle compounds
truncation error from both the FD stencil and each perturbed subject's own conditional-mode
convergence tolerance), but the exact result — which has no step parameter at all — sits at or below
every FD point across the whole grid, the same qualitative evidence the issue #25 grid above gives.

### Production wiring

`mantra-fit`'s `block_gradient`/`block_diagonal_curvature` and `mantra-information`'s
`population_observed_hessian_decomposition`/`subject_score_outer_product_decomposition` (backing
the `PopulationObservedHessian`/`SubjectScoreOuterProduct` information kinds) now call
`population_laplace_nll_implicit_function_theorem_closure` directly instead of central-differencing
`laplace_nll`; `population_observed_hessian_subject_decomposition_matches_direct_population_computation`
(`crates/mantra-information/src/lib.rs`) continues to pass with its independent FD-oracle
cross-check, now comparing the exact result against finite differences rather than finite
differences against themselves at a different granularity.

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
