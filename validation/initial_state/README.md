# Initial compartment amounts and reset events

Issue #105 lets a structural component declare `initial_state` — a starting amount per named
compartment, either a literal or an individual-parameter expression (typical value, covariates, IIV) —
and adds a `reset` event that sets compartments back to their declared amounts, evaluated at the reset
time. The grammar and semantics are in [`docs/model-ir.md`](../../docs/model-ir.md); this directory
records the evidence.

## Evidence

All of it runs under `cargo test -p mantra-engine --test initial_state --test initial_state_occasion --test initial_state_error_table`
plus the `iov_lumped` and `occasion_execution` unit tests (every commit). Expected
values are closed-form solutions derived in the test, or the output of an algorithmically independent
kernel; no test compares a kernel to itself.

| Invariant | Oracle |
|---|---|
| IV baseline decays from the declared amount; a later dose superposes rather than overwriting it | Hand-derived one-compartment solution |
| Oral `depot` + `central` baselines | Bateman solution |
| Reset returns a literal or parameter baseline, discards the dosed state, zeroes an undeclared compartment, and a partial reset touches only the named compartment | Hand-derived piecewise solutions |
| Reset + dose at one timestamp: explicit `order` required and honored both ways | Compile error / both orderings |
| Parameter-valued baseline carries exact sensitivities: fixed-log and eta gradients (first order), joint second-order Hessian, joint higher-order jet through third order | Hand-derived `p = (A0/V) exp(-k t)` derivatives, including `d²p/dlogA0² = p` |
| `generic_ode` (diffsol BDF) baseline + reset at every derivative order | Same closed forms |
| `matrix_exponential` baselines/resets | Diffsol `generic_ode` built from the same rates |
| `mammillary_linear` — direct, `depot`, and closed-form `absorption` dosing; baselines, partial and full resets, values and first-order derivatives | Independent `matrix_exponential` kernel |
| `one_compartment_michaelis_menten` baseline + reset + sensitivities | diffsol `generic_ode` (Lambert-W closed form vs BDF; no shared algorithm) |
| `one_compartment_zero_order_elimination` baseline, clamp, revival by reset, exactly-zero derivatives past depletion | Hand-derived clamped linear decay |
| `transit_absorption_linear` baseline alone, linearity with dose history, full reset discards history and restarts the baseline decay, partial reset rejected | Direct `mammillary_linear` disposition; superposition |
| Checkpointed ODE adjoint carries `dy0/dtheta` and full and partial resets (two-compartment, both baselines parameter-valued; partial resets with doses, an infusion, consecutive resets, an observation on the reset timestamp) | Forward-mode directional gradient (agreement to 1e-4; the adjoint's own accuracy floor is the plain-dose row of the adjoint table below) |
| Per-occasion baselines (occasion-level kappa): a reset restores the *active* occasion's baseline, time zero uses the first occasion's, values agree between the analytical and `generic_ode` kernels, and a stale occasion-0 baseline is ruled out | Hand-derived piecewise closed form (`tests/initial_state_occasion.rs`, `iov-baseline-trajectory`) |
| Per-occasion baseline sensitivities: value, second-order gradient/Hessian over `[eta; kappa_0..K]`, fixed-log gradient through `A0`, directed third-order slot, truncated scopes | Finite differences of the value pass; analytical kernel vs `generic_ode`; second-order vs directed third-order pass |
| `iov_lumped` baselines: only the active group's eta reaches the baseline, a nonzero-at-origin SHASH transform is hard-zeroed in it, sensitivities at every order | Hand-derived closed form; plain vs transformed model bit-identity; finite differences |
| Derivative styles agree for a parameter baseline on every kernel: first-order, joint second-order, `Dense` and `Hessian` higher-order, and `Gradient` grading (value, gradient, Hessian and every third-order slot it retains); the `generic_ode` and matrix-exponential seeders are the ones that actually honor the grading policy | Cross-style agreement (each style is an independent derivative path) |
| Michaelis-Menten and zero-order oracle-level baseline sensitivities, including an exactly-zero parameter baseline (`dA/dA0 = exp(-Vmax t/Km)` there) | `Jet3` jet oracles in `mantra-reference` (see Error tables) |
| Rejections: unknown/unaddressable compartment, negative or non-finite literal, unresolved parameter, reset naming an unknown compartment | Explicit errors |

Mutation sensitivity: dropping the baseline derivatives from the first-order seeding fails
`parameter_valued_baseline_carries_exact_first_order_sensitivities` and
`second_order_styles_agree_with_the_first_order_gradient_for_a_parameter_baseline`.

`just validation` also runs the CLI on `fixtures/one_compartment_iv_initial_state.*` (a parameter
baseline, a dose, and a reset) and writes `reports/iv_initial_state_predictions.json`.

## Error tables

Regenerated by `just validation` (test `initial_state_error_table`, then
`validation/scripts/verify_initial_state_error_tables.py`, which rewrites this section and fails on
regression). The oracles are the `mantra_reference` jet oracles (`jet.rs`, `michaelis_menten_state_jet`,
`zero_order_elimination_jet`): plain dense Leibniz / Faa di Bruno arithmetic that shares nothing with
the engine's packed `HigherOrderDual`, so agreement is evidence rather than a tautology. Replacing the
oracle's baseline with a parameter-independent constant makes the first-order column fail.

### Per-kernel error by derivative order

<!-- error-tables:start -->
Scaled error is `|engine - oracle| / (1 + |oracle|)`, maximised over every observation and every derivative entry in the joint `[fixed_log; eta]` coordinate (absolute error in parentheses). Every kernel row carries a parameter-valued baseline; the 'exactly-zero' row uses a baseline of `A0 * eta` at `eta = 0`.

| Kernel | Scenario | Oracle | value | 1st | 2nd | 3rd | Entries (3rd) |
|---|---|---|---|---|---|---|---|
| `one_compartment_linear` | baseline + dose + full reset | Jet3 closed form A0 exp(-k t) | 1.1e-16 (4.4e-16) | 6.2e-16 (8.9e-16) | 1.0e-15 (1.9e-15) | 2.3e-15 (5.3e-15) | 1125 |
| `mammillary_linear` | baseline + dose + full and partial reset | Jet3 matrix exponential (expm_jet) | 3.0e-16 (1.3e-15) | 1.5e-15 (2.4e-15) | 1.9e-15 (2.0e-15) | 3.8e-15 (4.4e-15) | 3087 |
| `matrix_exponential` | baseline + dose + full and partial reset | Jet3 matrix exponential (expm_jet) | 1.2e-15 (5.7e-14) | 1.3e-15 (5.0e-14) | 1.1e-14 (3.6e-14) | 4.5e-15 (5.3e-14) | 3087 |
| `generic_ode` | baseline + dose + full and partial reset | Jet3 matrix exponential (expm_jet) | 3.2e-9 (5.6e-8) | 4.1e-8 (1.8e-7) | 2.8e-7 (5.2e-7) | 3.8e-7 (1.8e-6) | 3087 |
| `one_compartment_michaelis_menten` | baseline + dose + full reset | Jet3 Lambert-W closed form (michaelis_menten_state_jet) | 5.7e-16 (1.3e-15) | 9.3e-16 (2.0e-15) | 2.8e-15 (3.1e-15) | 1.6e-14 (2.0e-14) | 1944 |
| `one_compartment_michaelis_menten` | exactly-zero parameter baseline + dose + full reset | Jet3 Lambert-W closed form (michaelis_menten_state_jet) | 2.1e-16 (4.4e-16) | 3.0e-16 (4.4e-16) | 6.7e-16 (7.1e-16) | 2.0e-15 (2.7e-15) | 1944 |
| `one_compartment_zero_order_elimination` | baseline + dose + full reset, clamp active | Jet3 clamped linear decay (zero_order_elimination_jet) | 1.1e-16 (4.4e-16) | 1.1e-16 (4.4e-16) | 1.1e-16 (4.4e-16) | 9.6e-16 (4.0e-15) | 1125 |
| `transit_absorption_linear` | baseline alone + full reset (no dose history) | Jet3 matrix exponential of the disposition (baseline only) | 5.2e-16 (8.9e-16) | 5.5e-16 (8.9e-16) | 5.9e-16 (1.3e-15) | 3.8e-15 (4.3e-15) | 6561 |

Tolerances are about two orders of magnitude above the errors measured when the table was built: `1e-12/1e-11/1e-10/1e-9` (value/1st/2nd/3rd) for the closed-form and Lambert-W kernels, `1e-8/1e-7/1e-6/1e-6` for the diffsol-backed `generic_ode`, whose default solver tolerance is amplified by each differentiation. `transit_absorption_linear` is measured on baseline and reset only: dose-history sensitivities (through the transit count `n`) have no independent higher-order oracle and are not part of the baseline claim.

### Adjoint versus forward gradient

Checkpointed adjoint gradient of the conditional NLL against the forward-mode directional derivative on a two-compartment `generic_ode` with a parameter-valued baseline in both compartments. Scaled difference is `|adjoint - forward| / (1 + |forward|)`, maximum over the gradient coordinates (limit 1e-04, the adjoint's own accuracy).

| Case | What it exercises | Max scaled diff | Worst coordinate |
|---|---|---|---|
| `baseline_only` | parameter-valued baselines, observations only | 4.6e-6 | `Q` |
| `dose_without_reset` | a plain dose after t = 0 (a state jump; the adjoint splits the subject there, #261) | 2.3e-6 | `Q` |
| `full_reset_and_dose` | a dose, then a reset of every compartment | 5.6e-6 | `Q` |
| `partial_reset_and_dose` | a dose, then a reset of Peripheral only; Central survives | 4.3e-7 | `Q` |
| `consecutive_partial_resets` | Peripheral, then Central, then every compartment | 3.3e-8 | `Q` |

The plain-dose row is the accuracy floor of the adjoint itself (its forward pass and quadrature run at diffsol's tolerance); resets, full or partial, are no worse than it. For contrast, the earlier design that handed a reset-to-baseline to diffsol's own adjoint reset step measured ~1e-3 relative error against a finite-difference truth on the same trajectory that a plain dose reproduced to ~2e-5 (a recorded measurement from the original investigation of #105, commit 2653190; that code path no longer exists and is not regenerated here). The checkpointed adjoint therefore never passes a reset to diffsol.
<!-- error-tables:end -->

![Baseline, dose and reset trajectories](assets/initial-state-trajectories.png)

How to read the trajectories. Each panel is one kernel; the blue line is the independent oracle, the
orange points the engine on a dense grid, and the strip underneath is their difference. Dotted lines
mark doses, dashed lines a reset of every compartment, dash-dot a partial reset (Peripheral only).
The curve starts at the baseline rather than zero, jumps up at a dose, and *drops back to the
baseline* (not to zero) at a reset. The zero-order kernel hits zero and stays there until the reset
revives it; the exactly-zero Michaelis-Menten baseline starts at zero and only rises with a dose. The value
axis is a concentration for the kernels that predict `central_concentration` and a central amount for
`matrix_exponential` and `generic_ode` (which predict the compartment).

![Baseline sensitivities](assets/initial-state-sensitivities.png)

How to read the sensitivities. Solid: derivative of the prediction with respect to `log A0`; dashed:
with respect to `eta_2` (clearance / Vmax / K0 variability, and the peripheral baseline). At a reset the
pre-reset history is discarded, so both derivatives jump to what the baseline alone implies (the
`log A0` derivative returns to its time-zero value). For the exactly-zero Michaelis-Menten baseline
(`A0 * eta_1` at `eta_1 = 0`) the `log A0` derivative is exactly zero at every time, since the baseline
itself is zero, while the `eta_2` derivative is not: this is the case a `log`-based Lambert-W argument
would break. The zero-order kernel's derivatives are constant lines until depletion and exactly zero
after, where the clamp is active.

## Population-level recovery

Regenerated by `just validation`
(`generate_initial_state_population.py`, `mantra fit`, `mantra uncertainty`, then
`verify_initial_state_fit_recovery.py`, which rewrites this section and fails on regression). Fixtures
are in [`fixtures/`](fixtures/), reports in [`reports/`](reports/).

<!-- fit-recovery:start -->
24 subjects, each with a parameter-valued baseline `A0 * exp(eta_A0)`, a 50 mg IV bolus at 4 h and a reset to baseline at 10 h; concentrations simulated from an independent Python closed form (fixed seed) with combined residual noise. The fit starts from displaced values (CL 4.8, V 16, A0 48, larger Omega and residual scales), converged in 18 iterations with no conditional-mode failures, and lands within 3 standard errors of truth:

| Parameter | Truth | Estimate | SE | z = (est − truth)/SE | Reset-blind control estimate |
|---|---:|---:|---:|---:|---:|
| CL | 4 | 4.051 | 0.1979 | +0.26 | 2.652 (-7 SE) |
| V | 20 | 21.22 | 1.082 | +1.13 | 26.62 (+6 SE) |
| A0 | 60 | 58.25 | 3.497 | -0.50 | 61.04 (+0 SE) |
| SIGMA_ADD | 0.05 | 0.05121 | 0.01516 | +0.08 | 0.106 (+4 SE) |
| SIGMA_PROP | 0.06 | 0.0569 | 0.00596 | -0.52 | 0.2392 (+30 SE) |

Omega diagonal (truth → estimate): ETA_CL 0.04 → 0.0536, ETA_V 0.04 → 0.0566, ETA_A0 0.06 → 0.0812. Twenty-four subjects identify a covariance only loosely, so the check is a factor of 2, not a calibration claim.

Control: the same model and cohort with the `reset` records removed (the model ignores a reset the data contain) reaches objective 190.9 against -41.6 (232 worse), does not converge within its iteration budget, and inflates `SIGMA_PROP` to 0.239 (truth 0.06) to absorb the misfit, so recovery is a property of honoring the baseline and reset, not of a forgiving model.

Standard errors are the default delta-method natural-scale SE from `mantra uncertainty` (dense observed Hessian, no draws). This is a single-cohort regression fixture, not an estimator-calibration study.
<!-- fit-recovery:end -->

## Findings worth knowing

- **Adjoint resets.** diffsol's discrete-adjoint reset step is exact for a jump with identity state
  Jacobian (a dose) but, for a reset-to-baseline (`dR/dy = 0`), returned gradients measurably off
  a finite-difference truth for the *same trajectory* that a plain dose reproduced closely (see History). The
  checkpointed adjoint therefore never gives a reset to diffsol: it splits the subject into
  independent adjoint problems at each reset (each chunk time-shifted so the reset folds into its
  initial condition, with any active infusion carried over). A full reset severs the chunks, so their
  gradients sum. A partial reset `y0' = M y + (1 - M) b(theta)` couples them through the surviving
  compartments: a forward-only pass collects each chunk's end state, then the chunks are solved
  backwards, seeding the cotangent `M * dL/dy0` of the next chunk on the previous chunk's end state
  (extra identity outputs at the reset time) and reading `dL/dy0` from extra identity parameters on
  the initial condition. Survivors carry no baseline sensitivity of their own; it flows through that
  seed. A bolus after `t = 0` is split the same way (a partial reset that keeps every compartment;
  issue #261 found the diffsol reset-with-jump adjoint far off for a bolus into an
  unobserved first compartment; see History), so only infusion start/stop inside a chunk still use diffsol's
  identity reset.
- **Michaelis-Menten zero baseline.** A parameter-valued baseline whose value is exactly 0 still has
  a nonzero sensitivity (`dA/dA0 = exp(-Vmax t / Km)` at `A0 = 0`). The kernel forms the Lambert-W
  argument without `log` in that case instead of short-circuiting the zero amount; a unit test checks
  the first and second derivative against the closed form and an integration test checks the kernel
  against the `generic_ode` solve.
- **Transit and absorption histories.** Those kernels have no persistent state, so a full reset
  discards the dose history and restarts the baseline decay at the reset time; a named partial reset
  is exact for `mammillary_linear` `absorption` dosing (its histories are independent of the named
  compartments) and rejected for `transit_absorption_linear`.

## Per-occasion baselines

<!-- occasion-baseline-intro:start -->
`just validation` runs `cargo run --example initial_state_occasion_baseline_evidence`, which
simulates a subject with three dose-triggered occasions and a reset in each of the later two on a
dense grid, on both kernels, and `validation/scripts/verify_initial_state_occasion_baseline.py`,
which recomputes the trajectory from a closed form that shares no code with MANTRA and fails on
disagreement (analytical kernel to 1e-12 relative, `generic_ode` to solver tolerance, 1e-5; measured 1.7e-16 and 1.0e-06).
The same script confirms the plausible wrong alternative (re-using the first occasion's baseline at
each reset) differs from the oracle by up to 48% after the first reset, so agreement is
discriminating. Output: `reports/iov_baseline_trajectory.json`,
`reports/iov_baseline_oracle_comparison.json`, `assets/iov-baseline-trajectory.{png,svg}`.
<!-- occasion-baseline-intro:end -->

![Per-occasion baseline trajectory](assets/iov-baseline-trajectory.png)

<!-- occasion-baseline-figure:start -->
How to read the figure. Doses (at 0, 24 and 48 h) open the three occasions and *add* 100 mg; resets (at 30 and 50 h) *set* the amount to the baseline of the occasion they fall in. The baseline is
`A0 · exp(η + κ_A)` with a different κ_A per occasion, so the three baselines differ (54, 104 and 49 mg for the latent vector in the report). Amounts in the table below are the report's own grid samples (the grid omits the event times themselves).
<!-- occasion-baseline-figure:end -->

<!-- occasion-baseline-events:start -->
| Time | Event | Effect on the curve |
|---|---|---|
| 0 h | dose of 100 mg on top of occasion 0's baseline | starts at 154.3 mg (131.9 mg at the first sample, t = 0.5 h) |
| 24 h | dose of 100 mg into an almost empty compartment | 91.0 mg at the first sample after it (t = 24.5 h) |
| 30 h | **reset** to occasion 1's baseline | *upward* step from 35.2 mg (t = 29.5 h) to 94.6 mg (t = 30.5 h): it looks like a dose but replaces the amount (occasion 1's baseline is 104.0 mg) |
| 48 h | dose of 100 mg | 90.9 mg at the first sample after it (t = 48.5 h) |
| 50 h | **reset** to occasion 2's baseline | *downward* step from 70.3 mg (t = 49.5 h) to 43.2 mg (t = 50.5 h), because that occasion's baseline (49.1 mg) is lower |
<!-- occasion-baseline-events:end -->

The dashed orange curve is the wrong alternative: it reuses occasion 0's baseline at both resets. It
falls far below the correct curve after the first reset and slightly above it after the second;
MANTRA's points follow the green closed-form oracle instead.

## Known limits

- The occasion-aware `generic_ode` path has no directed third-order route (an explicit rejection
  that predates this work), so occasion baselines are covered to second order there.
- The other limit above (transit partial resets) is unchanged.

## History

- Original investigation of #105 (commit 2653190): handing a reset-to-baseline to diffsol's own adjoint reset step returned gradients about `1e-3` relative off a finite-difference truth on a trajectory a plain dose reproduced to about `2e-5`, and issue #261 found the diffsol reset-with-jump adjoint off by up to 100% for a bolus into an unobserved first compartment; superseded by the checkpointed adjoint that never passes a reset to diffsol (its agreement is the adjoint table above); the measurements were never written to a report; see git history at 2653190.
- Replacing the error-table oracle's baseline with a parameter-independent constant made the first-order column fail with a scaled error of about 3 (a hand-run mutation, not recorded in `reports/kernel_error_table.json`).
