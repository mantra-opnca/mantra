# Conditional-mode derivative closure fixtures

The complementary gradient-only implicit-adjoint implementation and its STOP-correction geometry
diagnostic are documented under [`validation/adjoint_laplace/`](../adjoint_laplace/README.md).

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

<!-- conditional-mode-grid:start -->
| step | gradient max abs error | Hessian max abs error |
|---:|---:|---:|
| 1e-2 | 1.675e-2 | 8.226e-2 |
| 1e-3 | 1.675e-4 | 8.226e-4 |
| 1e-4 | 1.675e-6 | 8.213e-6 |
| 1e-5 | 1.676e-8 | 1.581e-5 |
| 1e-6 | 2.922e-10 | 8.510e-4 |
| 1e-7 | 5.945e-9 | 1.210e-1 |
| 1e-8 | 4.059e-8 | 8.026e0 |

The error curve is the classic finite-difference U-shape: truncation error falls as the step
shrinks (roughly `O(step^2)`) until floating-point rounding takes over, below `1e-4` for the
Hessian (best error `8.213e-6`) and below `1e-6` for the gradient (best error `2.922e-10`), then the FD error
grows again: at `1e-8` the Hessian estimate's largest absolute error is `8.026e0`. The exact result
has no step parameter at all and sits at the U-curve's floor, which is the strongest evidence an FD
comparison alone can give.
<!-- conditional-mode-grid:end -->

The censored/BLQ branch scores `-ln Phi(z)` with the tail-stable `ln Phi` of the `log_ndtr` leaf
and differentiates it through the inverse Mills ratio `lambda = phi/Phi` (`nll' = -lambda`,
`nll'' = lambda (z + lambda)`), to fourth order in the dual-number path. Until issue #249 it used an
Abramowitz-Stegun 7.1.26 CDF whose relative error grew in the lower tail and saturated far below;
the unit tests now compare value, score, Hessian and the third
and fourth derivatives against 60-digit mpmath constants out to z = -40 (and -100 for the value),
so the censored FD-vs-exact comparison sits at the same floor as the observed branch.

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
`just closure-step-size-grids-full`; `just validation` runs a three-step smoke slice into
`..._grid_smoke.json` and never rewrites the full report) compares the exact population-level
gradient/Hessian against an independent oracle that re-optimizes every subject's conditional mode at
each perturbed `theta` and sums `conditional_nll` (not `laplace_nll`), on
`fixtures/one_compartment_oral.model.json`. The oracle owns its modes: the production search only
supplies a starting point, which the oracle polishes with full Newton steps on the exact conditional
gradient and Hessian (the Laplace grid below records why). The table is rendered from the full
report by `validation/scripts/plot_derivative_diagnostics.py`:

<!-- conditional-closure-grid:start -->
Closure evaluated at `eta_tolerance = 1e-10` (worst mode gradient norm `1.3e-12`); oracle modes polished to a gradient norm of at most `1e-12` (worst accepted `1.0e-12` over 2430 subject evaluations). The last two columns are the same closure at the production default `eta_tolerance = 1e-05` against the same oracle.

| step | gradient max abs error | Hessian max abs error | gradient, default tolerance | Hessian, default tolerance |
|---:|---:|---:|---:|---:|
| 1e-02 | 2.299e-04 | 1.563e-03 | 2.220e-04 | 1.562e-03 |
| 1e-03 | 2.299e-06 | 1.563e-05 | 5.961e-06 | 1.400e-05 |
| 1e-04 | 2.299e-08 | 3.390e-07 | 7.925e-06 | 1.909e-06 |
| 1e-05 | 2.459e-10 | 2.452e-05 | 7.948e-06 | 2.432e-05 |
| 1e-06 | 1.025e-09 | 3.386e-03 | 7.948e-06 | 3.386e-03 |

Gate (declared in the example, enforced by its exit status): best-step gradient error `2.5e-10` against a bound of `1e-08`, best-step Hessian error `3.4e-07` against `1e-05`: **passed**.
<!-- conditional-closure-grid:end -->

The same U-shape as the conditional-mode grid above: truncation error falls as `h^2` until
floating-point rounding takes over, then the second-difference Hessian stencil degrades as `1/h^2`
as the step shrinks further, while the exact result — which has no step parameter — sits at the
floor throughout. The default-tolerance columns show what the same closure carries at the
production `eta_tolerance`: its gradient error is set by that tolerance, not by the algebra.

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
  formula) and `ln Phi` (the `LogNdtr` leaf the censored likelihood is built on, issue #249) are each
  just a five-element derivative-sequence closed form fed into the shared composition mechanism.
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

`reports/population_laplace_nll_closure_step_size_grid.json` (regenerate with
`just closure-step-size-grids-full`; `just validation` runs a three-step smoke slice into
`..._grid_smoke.json`) compares the exact population-level **full** `laplace_nll` gradient/Hessian
against an independent oracle that re-optimizes every subject's conditional mode at each perturbed
`theta` and sums the Laplace term (log-determinant included, unlike the issue #25 grid above), on
`fixtures/one_compartment_oral.model.json`:

<!-- laplace-closure-grid:start -->
Closure evaluated at `eta_tolerance = 1e-10` (worst mode gradient norm `1.3e-12`); oracle modes polished to a gradient norm of at most `1e-12` (worst accepted `1.0e-12` over 2430 subject evaluations). The last two columns are the same closure at the production default `eta_tolerance = 1e-05` against the same oracle.

| step | gradient max abs error | Hessian max abs error | gradient, default tolerance | Hessian, default tolerance |
|---:|---:|---:|---:|---:|
| 1e-02 | 2.870e-04 | 1.589e-03 | 2.791e-04 | 1.587e-03 |
| 1e-03 | 2.870e-06 | 1.588e-05 | 5.928e-06 | 1.418e-05 |
| 1e-04 | 2.869e-08 | 8.130e-07 | 7.935e-06 | 2.038e-06 |
| 1e-05 | 3.520e-10 | 7.593e-05 | 7.964e-06 | 7.574e-05 |
| 1e-06 | 2.495e-09 | 8.093e-03 | 7.964e-06 | 8.093e-03 |

Gate (declared in the example, enforced by its exit status): best-step gradient error `3.5e-10` against a bound of `1e-08`, best-step Hessian error `8.1e-07` against `1e-05`: **passed**.
<!-- laplace-closure-grid:end -->

With the closure's own modes converged, the gradient error falls as `h^2` for four decades and the
Hessian error falls as `h^2` and then rises as `1/h^2`, the signature of an exact result against a
central-difference oracle whose objective is clean to rounding.

**Why the oracle owns its modes (issue #273).** This grid's oracle used to sum
`evaluate_subject(...).laplace_nll` at `RuntimePolicy::default()`, which is accurate only while the
production mode search converges far past its `1e-5` tolerance. The log-determinant term is first
order in the mode error (the conditional term is second order, which is why the issue #25 grid moved
far less), so a search that stops nearer its tolerance shows as a Hessian error with the closure
unchanged. Tightening the oracle's `eta_tolerance` did not repair it: the production search
exited unconverged at some perturbed points at every tolerance tried, because it accepted a step
only on an observed objective decrease and that test cannot be decided once the predicted decrease
reaches the objective's rounding error. One such subject in a four-point stencil is an `error / h^2`
outlier. The same issue then gave the production searches a rounding floor, so they now reach a
tight tolerance (`validation/conditional_mode_resolution/README.md`); the oracle keeps its own modes
regardless, since an oracle should not lean on the search it checks. The oracle therefore polishes
each mode itself and refuses a point whose mode gradient norm exceeds the bound stated with the
table, the tables are generated, and both examples exit non-zero when the best step of the grid
exceeds the bounds declared in their source.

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

<!-- migration-objective:start -->
| engine | objective at iteration 59 |
|---|---:|
| finite-difference conditional mode | &minus;18.6813 |
| exact conditional mode | &minus;19.4708 |

The exact engine reaches a lower (better) objective at every iteration from iteration 3 on — not
just a smoother path to the same place. Run both trees out to 1,500
iterations on the same fixture and they converge to the same fixed point to within
floating-point-level agreement:
<!-- migration-objective:end -->

<!-- migration-fixed-point:start -->
| quantity | finite-difference @ 1500 iter | exact @ 1500 iter |
|---|---:|---:|
| `Omega[0][0]` | 0.018623 | 0.018608 |
| `Omega[1][1]` | 0.012059 | 0.012050 |
| `SIGMA_ADD` | 0.050376 | 0.050377 |
| `CL` | 4.0052 | 4.0093 |
| `V` | 20.5568 | 20.5532 |
<!-- migration-fixed-point:end -->

This is what motivated updating `crates/mantra-fit/src/lib.rs`'s
`joint_fit_recovers_fixed_effects_omega_and_residual_towards_truth` test: its original
`Omega`/`SIGMA_ADD` assertions checked movement *towards the generative truth* within 60
iterations, which both engines' fixed point (above) doesn't actually satisfy — the old
finite-difference engine's 60-iteration snapshot happened to be transiting through the
generative-truth direction on its way to the same fixed point the exact engine reaches faster.
The test now checks material movement away from the perturbed initial value instead (see the
test's own comment for the full reasoning); `CL`/`V` do reliably converge close to the generative
truth on this fixture and keep the stronger "moved towards truth" assertion.

## Expanded expression grammar (issue #28)

Issue #27's closure above closed the derivative *mechanism* (`HigherOrderDual`, fourth-order
`compose_scalar`/Leibniz propagation) for the operators the grammar already had (`exp`, `log`,
arithmetic). Issue #28 adds 24 new operators — trigonometric, hyperbolic, their inverses,
`logit`/`expit`, the log-gamma family, `sqrt`, `abs`, `negate`, `pow`, `softplus`, `relu`, and
binary `min`/`max` — to that same mechanism, rather than building a new one. Because
`evaluate_expression_forward<T: DualNumber>` (`crates/mantra-model/src/lib.rs`) is generic over the
dual type, an operator implemented by *composing* already-validated `DualNumber` methods (`exp`,
`log`, `sqrt`, `asin`, `max`, arithmetic) is correct and FD-validated for `ForwardValue`,
`SecondOrderDual`, and `HigherOrderDual` simultaneously with one implementation — no new closed
form, no new `compose_scalar` array. Only 10 of the 24 needed genuinely new calculus; the other 14
are pure compositions.

**New numerical machinery**: `crates/mantra-model/src/special_functions.rs` — a from-scratch
Lanczos `ln_gamma` and a Bernoulli-asymptotic-series `polygamma` (generalizing digamma/trigamma/
etc. to arbitrary order), needed because `lgamma`/`digamma` require polygamma values up to fourth
order and no dependency in the workspace previously provided them. Cross-checked against known
closed forms (`ln_gamma(0.5) = 0.5 ln(pi)`, `psi(1) = -gamma_E`, `psi(0.5) = -gamma_E - 2 ln 2`,
`psi_1(1) = pi^2/6`, `psi_1(0.5) = pi^2/2`) and a self-consistency check on the shift recurrence,
in the module's own test suite — independent evidence the derivative machinery built on top of it
(below) isn't just internally self-consistent but numerically correct against textbook values.

**Domain-error convention**: an operator errors only where the order-0 *value* is undefined (the
existing `log`-at-`x<=0` precedent), never merely because a derivative is singular at an
otherwise-defined boundary (`asin(1)`'s value is fine; its infinite derivative is caught downstream
by the existing generic `is_finite` check only when a derivative is actually requested, not
treated as a domain error). `abs`/`min`/`max`/`relu` use a documented subgradient convention (zero
derivative at `abs`'s kink; elementwise average of both operands at an exact `min`/`max` tie) —
see `docs/model-ir.md` for the full domain table.

| op | mechanism | domain rule | evidence |
|---|---|---|---|
| `sin` | new closed form (`compose1`/`compose_scalar`) | none | `higher_order_dual::tests::sin_matches_finite_differences_and_is_symmetric`; `tests::sin_cos_tan_match_finite_differences` |
| `cos` | new closed form | none | `higher_order_dual::tests::cos_matches_finite_differences_and_is_symmetric`; `tests::sin_cos_tan_match_finite_differences` |
| `tan` | composition (`sin`/`cos`/`divide`) | none (blow-up at `cos(x)=0` caught by generic `is_finite`) | `tests::sin_cos_tan_match_finite_differences` |
| `asin` | new closed form | `\|x\| > 1` | `higher_order_dual::tests::asin_matches_finite_differences_and_is_symmetric`, `::asin_domain_errors_only_beyond_the_boundary`; `tests::asin_acos_match_finite_differences_and_respect_the_boundary` |
| `acos` | composition (`pi/2 - asin`) | inherited from `asin` | `tests::asin_acos_match_finite_differences_and_respect_the_boundary` |
| `atan` | new closed form | none | `higher_order_dual::tests::atan_matches_finite_differences_and_is_symmetric`; `tests::atan_matches_finite_differences` |
| `sinh` | composition (`exp`/`negate`) | none | `tests::sinh_cosh_tanh_match_finite_differences` |
| `cosh` | composition (`exp`/`negate`) | none | `tests::sinh_cosh_tanh_match_finite_differences` |
| `tanh` | composition (`exp`/`negate`/`divide`) | none | `tests::sinh_cosh_tanh_match_finite_differences` |
| `asinh` | composition (`sqrt`/`log`) | none | `tests::asinh_matches_finite_differences` |
| `acosh` | composition (`sqrt`/`log`) | `x < 1` (inherited from `sqrt`) | `tests::acosh_matches_finite_differences_and_respects_the_boundary` |
| `atanh` | composition (`log`/`divide`) | `\|x\| >= 1` (inherited from `log`/`divide`) | `tests::atanh_matches_finite_differences_and_respects_the_boundary` |
| `logit` | composition (`log`/`divide`) | `x <= 0` or `x >= 1` (inherited) | `tests::logit_matches_finite_differences_and_respects_the_boundary` |
| `expit` | composition (`exp`/`negate`/`divide`) | none | `tests::expit_matches_finite_differences` |
| `lgamma` | new closed form (`special_functions::ln_gamma`/`polygamma`) | `x <= 0` | `higher_order_dual::tests::lgamma_matches_finite_differences_and_known_value`, `::lgamma_domain_error_for_non_positive_values`; `tests::lgamma_digamma_match_finite_differences_and_respect_the_boundary` |
| `digamma` | new closed form (`special_functions::polygamma`) | `x <= 0` | `higher_order_dual::tests::digamma_matches_finite_differences_of_lgamma`, `::digamma_domain_error_for_non_positive_values`; `tests::lgamma_digamma_match_finite_differences_and_respect_the_boundary` |
| `sqrt` | new closed form (promoted from a pre-existing `HigherOrderDual`-only inherent method) | `x < 0` (was `<= 0`; `x = 0` now allowed) | `higher_order_dual::tests::sqrt_matches_finite_differences_and_is_symmetric`, `::sqrt_allows_zero_and_rejects_negative`; `tests::sqrt_matches_finite_differences_and_allows_zero` |
| `abs` | new closed form (subgradient convention) | none; kink convention at `x=0` | `higher_order_dual::tests::abs_matches_finite_differences_away_from_the_kink_and_is_zero_beyond_first_order`, `::abs_kink_convention_is_zero_derivative_at_zero`; `tests::abs_relu_match_finite_differences_away_from_the_kink` |
| `negate` | composition (`0 - x`) | none | `tests::negate_matches_finite_differences` |
| `pow` | composition (`exp(exponent * log(base))`) above a zero base; at a zero base (issue #14) the value 0 with the one-sided limits of its derivatives, exactly zero for a base with no derivatives, `b^n` multiplied out at an integer power | `base < 0`, or `base = 0` with `exponent <= 0`; at `base = 0`, a derivative order whose limit is infinite | `tests::pow_matches_finite_differences_and_respects_the_base_boundary`, `::pow_at_a_zero_base_is_zero_with_its_one_sided_derivatives` |
| `softplus` | composition (`log(1 + exp(x))`) | none (overflows before the true value would, see `docs/model-ir.md`) | `tests::softplus_matches_finite_differences` |
| `relu` | composition (`max(x, 0)`) | none; kink convention inherited from `max` | `tests::abs_relu_match_finite_differences_away_from_the_kink` |
| `min` | new closed form (branch selection / tie average, via `add`+`scale`) | none; tie convention | `higher_order_dual::tests::min_max_select_the_correct_branch_and_average_at_an_exact_tie`; `tests::min_max_match_finite_differences_away_from_the_tie`, `::min_max_use_the_documented_tie_convention_at_the_grammar_level` |
| `max` | new closed form (branch selection / tie average) | none; tie convention | `higher_order_dual::tests::min_max_select_the_correct_branch_and_average_at_an_exact_tie`; `tests::min_max_match_finite_differences_away_from_the_tie` |

Cross-op interaction is covered separately from the per-op table above:
`tests::composite_expression_chaining_several_new_operators_matches_finite_differences`
(`exp(sin(cos(...) + tanh(...)))`) and `tests::composite_pow_softplus_expit_matches_finite_differences`
(`pow(softplus(...), expit(...))`) chain several new operators together through the compiled model
path, catching interaction bugs a single-op test can't (e.g. an outer op reading a composed inner
op's coordinate dimension wrong).

All grammar-level tests above are `crates/mantra-model/src/lib.rs`'s `tests` module unless prefixed
`higher_order_dual::tests::`, and follow the same pattern as the pre-existing
`joint_second_order_individual_values_matches_finite_differences`/
`joint_higher_order_individual_values_third_derivative_matches_finite_differences`: overwrite
`individual_parameters[0]`'s expression, compile, and check the resulting `clearance` component's
gradient/Hessian (over the joint `[fixed_log; eta]` coordinate) against the same local
finite-difference oracle those tests use, plus a structural cross-check that `HigherOrderDual`'s
`d1`/`d2` exactly reproduce `SecondOrderDual`'s FD-validated gradient/Hessian — one FD computation
validating both dual types the generic evaluator instantiates. No new machine-readable artifact or
step-size grid was needed for this issue: it adds *operators* to an already-validated derivative
*mechanism*, not a new mechanism.

## High-dimensional IFT Laplace log-determinant tensor contraction optimization (issue #83)

In the population Laplace NLL implicit function theorem closure
(`mantra_information::population_laplace_nll_implicit_function_theorem_closure`, issue #27),
evaluating the Hessian of the Laplace log-determinant term $\frac{1}{2} \log |H_i(\hat{\eta}_i(\theta), \theta)|$
requires contracting third- and fourth-order data tensors with the first and second derivatives of $\Omega^{-1}$
with respect to the log-Cholesky coordinates $L_{jk}$ ($\theta_c \in [p+r, \dots, p+r+m-1]$).

### The bottleneck: legacy coordinate-level tensor contraction loops

The legacy implementation computed derivatives of $\Omega^{-1}$ via coordinate-level index contractions:
1. First derivative: $\frac{\partial (\Omega^{-1})}{\partial \theta_c} = \sum_{\text{row}} \frac{\partial (\Omega^{-1})}{\partial \Omega_{\text{row}}} J_{\text{row}, c}$
2. Second derivative: $\frac{\partial^2 (\Omega^{-1})}{\partial \theta_a \partial \theta_b} = \sum_{\text{row}_1} \sum_{\text{row}_2} \frac{\partial^2 (\Omega^{-1})}{\partial \Omega_{\text{row}_1} \partial \Omega_{\text{row}_2}} J_{\text{row}_1, a} J_{\text{row}_2, b} + \sum_{\text{row}} \frac{\partial (\Omega^{-1})}{\partial \Omega_{\text{row}}} K_{\text{row}, a, b}$

Inside each subject closure, evaluating $d^2(\hat{\eta}_i)/d\theta_a d\theta_b$ ($T_1$) and $d^2(H_i)/d\theta_a d\theta_b$ (`direct2`)
contracted these 4-index and 6-index tensors across $a, b \in \{0, \dots, D-1\}$ and $k, l \in \{0, \dots, q-1\}$:
$$O(m^2 \cdot \text{omega\_rows}^2 \cdot q^2) \sim O(m^4 q^2) = O(q^{10})$$
operations per subject. For $q=8$ ($m=36$), this required over 100 million loop operations per subject per iteration,
causing severe bottlenecks in high-dimensional random-effect models.

### Algebraic matrix calculus formulation & population hoisting

Issue #83 eliminates all 4-index and 6-index coordinate contraction loops using coordinate-free algebraic matrix calculus.
By differentiating the matrix identity $\Omega^{-1} \Omega = I$:
$$\frac{\partial (\Omega^{-1})}{\partial \theta_c} = -\Omega^{-1} \left(\frac{\partial \Omega}{\partial \theta_c}\right) \Omega^{-1} = -\Omega^{-1} J_c \Omega^{-1} \equiv M_c$$
Differentiating once more with the matrix product rule:
$$\frac{\partial^2 (\Omega^{-1})}{\partial \theta_a \partial \theta_b} = -\Omega^{-1} \left(\frac{\partial^2 \Omega}{\partial \theta_a \partial \theta_b}\right) \Omega^{-1} + M_a \Omega M_b + M_b \Omega M_a$$
where $J_c = \frac{\partial \Omega}{\partial \theta_c}$ and $K_{ab} = \frac{\partial^2 \Omega}{\partial \theta_a \partial \theta_b}$ are symmetric $q \times q$ matrices
obtained from the log-Cholesky chart Jacobians and second derivatives.

`OmegaPrecomputedDerivatives` (`crates/mantra-information/src/population_conditional_nll_closure.rs`) evaluates and caches:
- $\Omega^{-1}$ ($q \times q$)
- $\frac{\partial (\Omega^{-1})}{\partial \theta_c} \equiv M_c$ ($m \times q \times q$)
- $\frac{\partial^2 (\Omega^{-1})}{\partial \theta_a \partial \theta_b}$ ($m \times m \times q \times q$)

**Key structural optimizations:**
1. **Population-level hoisting**: Precomputed once in $O(m^2 q^3)$ time for the entire population at the start of
   `population_laplace_nll_implicit_function_theorem_closure`, entirely independent of the number of subjects $N_{\text{subj}}$.
2. **Instant lookup in subject closure**: $T_1$ in $d^2(\hat{\eta}_i)$ reduces from an $O(m^2 \cdot \text{rows}^2)$ contraction loop to
   a single matrix-vector multiply $\sum_l \frac{\partial^2 (\Omega^{-1})_{kl}}{\partial \theta_a \partial \theta_b} \hat{\eta}_l$,
   and `direct2` in $d^2(H_i)$ is a direct $O(1)$ tensor element read.
3. **Linear solve precomputation**: $X_c := H_i^{-1} \frac{\partial H_i}{\partial \theta_c}$ is pre-solved once per coordinate $c \in \{0, \dots, D-1\}$ ($D$ Cholesky solves),
   eliminating the $2D^2$ inner-loop Cholesky solves in $\text{tr}(X_b X_a)$.
4. **Triangular symmetry**: $d^2(\hat{\eta}_i)/d\theta_a d\theta_b$ and the log-determinant curvature are evaluated exclusively for $b \le a$
   and mirrored, halving inner evaluation operations.

### Verification against independent external & internal oracles

<!-- omega-oracle:start -->
1. **External Oracle (`validation/derivatives/scripts/validate_omega_derivatives_external_oracle.py`)**:
   - **Symbolic verification**: Proves exact symbolic equivalence in SymPy for 2D SpdPoint log-Cholesky coordinates, confirming that the coordinate-level chain rule and algebraic matrix formula are symbolically identical.
   - **Numerical finite-difference oracle**: Evaluates central finite differences $\frac{\Delta (\Omega^{-1})}{\Delta \theta}$ and $\frac{\Delta^2 (\Omega^{-1})}{\Delta \theta_a \Delta \theta_b}$ in NumPy across $q \in \{1, 2, 3, 4, 5, 6, 8\}$ (largest first-derivative error `4.77e-11`, second-derivative `2.84e-8`), and compares the legacy contraction with the algebraic matrix formulation at $q \in \{1, 2, 3, 4, 5\}$, where they agree to machine precision ($\le 2.66 \times 10^{-15}$; `validation/derivatives/reports/omega_derivatives_external_oracle.json`). The legacy contraction is not evaluated at $q \in \{6, 8\}$ (its entries are `null` in the report).
<!-- omega-oracle:end -->
2. **Internal Oracle (`validation/derivatives/reports/population_laplace_nll_closure_step_size_grid.json`)**:
   - Compares the optimized full Laplace population IFT closure against the independent re-optimized conditional mode finite-difference oracle, confirming that the contraction rewrite left the closure's agreement with the oracle intact (the current grid, with the oracle issue #273 repaired, is the generated table under "Step-size error grid" above).

### Visual and tabular benchmark evidence

![Issue #83: IFT Laplace Log-Det Hessian Contraction Optimization](assets/ift_tensor_contraction_optimization.png)

Generated by `cargo run --release -p mantra-information --example ift_tensor_contraction_benchmark`
and plotted by `python3 validation/scripts/plot_ift_contraction_optimization.py .`
(`validation/derivatives/reports/ift_tensor_contraction_benchmark.json`):

<!-- contraction-benchmark:start -->
| $q$ | $\dim(\Omega)$ | $\theta_D$ | Coordinate Contraction (ms) | Algebraic Matrix Calculus (ms) | Contraction Speedup | Full Subject Eval (ms) | Max Abs Diff ($\varepsilon$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6 | 0.062 | 0.021 | **2.9x** | 0.34 | 4.44e-16 |
| 2 | 3 | 8 | 0.153 | 0.058 | **2.6x** | 0.34 | 8.88e-16 |
| 3 | 6 | 11 | 0.605 | 0.212 | **2.9x** | 0.48 | 3.33e-15 |
| 4 | 10 | 15 | 2.014 | 0.772 | **2.6x** | 0.77 | 7.11e-15 |
| 5 | 15 | 20 | 8.985 | 2.992 | **3.0x** | 1.75 | 1.60e-14 |
| 6 | 21 | 26 | 35.804 | 9.916 | **3.6x** | 3.56 | 8.88e-15 |
| 8 | 36 | 41 | 395.063 | 70.566 | **5.6x** | 12.81 | 1.84e-14 |

Across all dimensions $q \in \{1, \dots, 8\}$, coordinate-free algebraic matrix calculus matches coordinate-level tensor contraction to
floating-point machine precision ($\max |\Delta| \le 1.84 \times 10^{-14}$), while accelerating the contraction kernel by **5.6x** at $q=8$.
For a population of $N=100$ subjects at $q=8$, the isolated contraction timings correspond to **39.5 seconds** for coordinate contraction versus **7.06 seconds** for matrix calculus. Packed third-/fourth-order storage greatly reduces the full closure's memory and total evaluation cost, but tuple canonicalization changes the constant factors of this older microbenchmark; both results are retained rather than presenting the storage optimization as a universal speedup for every isolated kernel.
<!-- contraction-benchmark:end -->


## History

- 2026-09-14 to 2026-10-09 (`0e9ca46e`, issue #154; repaired in `8efc5e5f`, issue #273): the committed
  Laplace closure grid showed a Hessian error that had grown by orders of magnitude with the closure
  unchanged, under a hand-typed table that still showed the earlier values; superseded by the
  generated table above and an oracle that owns its modes; see git history at `8efc5e5f`.
- 2026-10-04 (`1f561dad`, issue #249): the censored contribution moved from an Abramowitz-Stegun 7.1.26
  CDF, whose relative error grew in the lower tail, to a tail-stable `ln Phi`.
- 2026-09-06 (`3ca85945`, issue #83): the Omega-inverse contraction rewrite; the closure grid's Hessian
  error at that revision is in git history at `3ca85945`.
- 2026-10-16 (issue #174): numbers in this page are rendered from the reports; the earlier hand-typed
  step-size and contraction-benchmark tables had drifted from them (see git history at `cd727180`).

<!-- evidence-tier: full -->
