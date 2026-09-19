# Initial compartment amounts and reset events

Issue #105 lets a structural component declare `initial_state` — a starting amount per named
compartment, either a literal or an individual-parameter expression (typical value, covariates, IIV) —
and adds a `reset` event that sets compartments back to their declared amounts, evaluated at the reset
time. The grammar and semantics are in [`docs/model-ir.md`](../../docs/model-ir.md); this directory
records the evidence.

## Evidence

All of it runs under `cargo test -p mantra-engine --test initial_state` (every commit). Expected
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
| Checkpointed ODE adjoint carries `dy0/dtheta` and resets | Forward-mode directional gradient (agreement to 1e-4; the adjoint's own accuracy is ~2e-5 on a plain dose) |
| Rejections: unknown/unaddressable compartment, negative or non-finite literal, unresolved parameter, reset naming an unknown compartment, `initial_state` with occasion effects / `iov_lumped` | Explicit errors |

Mutation sensitivity: dropping the baseline derivatives from the first-order seeding fails
`parameter_valued_baseline_carries_exact_first_order_sensitivities` and
`second_order_styles_agree_with_the_first_order_gradient_for_a_parameter_baseline`.

`just validation` also runs the CLI on `fixtures/one_compartment_iv_initial_state.*` (a parameter
baseline, a dose, and a reset) and writes `reports/iv_initial_state_predictions.json`.

## Findings worth knowing

- **Adjoint resets.** diffsol's discrete-adjoint reset step is exact for a jump with identity state
  Jacobian (a dose) but, for a reset-to-baseline (`dR/dy = 0`), returned gradients ~1e-3 relative off
  a finite-difference truth for the *same trajectory* that a plain dose reproduced to ~2e-5. The
  checkpointed adjoint therefore splits the subject into independent adjoint problems at each full
  reset (each chunk time-shifted so the reset folds into its initial condition, with any active
  infusion carried over) and sums the chunk gradients. A partial reset couples the chunks through the
  surviving compartments and is rejected by the adjoint explicitly.
- **Michaelis-Menten zero baseline.** The kernel short-circuits an exactly-zero amount (it takes
  `log`), which would drop the sensitivity of a parameter-valued baseline whose value is exactly 0;
  that case is an explicit numerical error rather than a silently wrong derivative.
- **Transit and absorption histories.** Those kernels have no persistent state, so a full reset
  discards the dose history and restarts the baseline decay at the reset time; a named partial reset
  is exact for `mammillary_linear` `absorption` dosing (its histories are independent of the named
  compartments) and rejected for `transit_absorption_linear`.

## Not yet executable

`initial_state` combined with occasion-level random effects or `iov_lumped` is rejected at
`compile()`. The occasion-aware kernels re-seed individual parameters per occasion segment but do not
yet re-evaluate a baseline (at a reset, with that occasion's kappa). This is the remaining part of
issue #105's "baseline may change with the event" requirement and is tracked on the issue.
