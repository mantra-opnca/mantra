# Initial compartment amounts and reset events

Issue #105 lets a structural component declare `initial_state` — a starting amount per named
compartment, either a literal or an individual-parameter expression (typical value, covariates, IIV) —
and adds a `reset` event that sets compartments back to their declared amounts, evaluated at the reset
time. The grammar and semantics are in [`docs/model-ir.md`](../../docs/model-ir.md); this directory
records the evidence.

## Evidence

All of it runs under `cargo test -p mantra-engine --test initial_state --test initial_state_occasion`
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
| Checkpointed ODE adjoint carries `dy0/dtheta` and full and partial resets (two-compartment, both baselines parameter-valued; partial resets with doses, an infusion, consecutive resets, an observation on the reset timestamp) | Forward-mode directional gradient (agreement to 1e-4; the adjoint's own accuracy is ~2e-5 on a plain dose) |
| Per-occasion baselines (occasion-level kappa): a reset restores the *active* occasion's baseline, time zero uses the first occasion's, values agree between the analytical and `generic_ode` kernels, and a stale occasion-0 baseline is ruled out | Hand-derived piecewise closed form (`tests/initial_state_occasion.rs`, `iov-baseline-trajectory`) |
| Per-occasion baseline sensitivities: value, second-order gradient/Hessian over `[eta; kappa_0..K]`, fixed-log gradient through `A0`, directed third-order slot, truncated scopes | Finite differences of the value pass; analytical kernel vs `generic_ode`; second-order vs directed third-order pass |
| `iov_lumped` baselines: only the active group's eta reaches the baseline, a nonzero-at-origin SHASH transform is hard-zeroed in it, sensitivities at every order | Hand-derived closed form; plain vs transformed model bit-identity; finite differences |
| Rejections: unknown/unaddressable compartment, negative or non-finite literal, unresolved parameter, reset naming an unknown compartment | Explicit errors |

Mutation sensitivity: dropping the baseline derivatives from the first-order seeding fails
`parameter_valued_baseline_carries_exact_first_order_sensitivities` and
`second_order_styles_agree_with_the_first_order_gradient_for_a_parameter_baseline`.

`just validation` also runs the CLI on `fixtures/one_compartment_iv_initial_state.*` (a parameter
baseline, a dose, and a reset) and writes `reports/iv_initial_state_predictions.json`.

## Findings worth knowing

- **Adjoint resets.** diffsol's discrete-adjoint reset step is exact for a jump with identity state
  Jacobian (a dose) but, for a reset-to-baseline (`dR/dy = 0`), returned gradients ~1e-3 relative off
  a finite-difference truth for the *same trajectory* that a plain dose reproduced to ~2e-5. The
  checkpointed adjoint therefore never gives a reset to diffsol: it splits the subject into
  independent adjoint problems at each reset (each chunk time-shifted so the reset folds into its
  initial condition, with any active infusion carried over). A full reset severs the chunks, so their
  gradients sum. A partial reset `y0' = M y + (1 - M) b(theta)` couples them through the surviving
  compartments: a forward-only pass collects each chunk's end state, then the chunks are solved
  backwards, seeding the cotangent `M * dL/dy0` of the next chunk on the previous chunk's end state
  (extra identity outputs at the reset time) and reading `dL/dy0` from extra identity parameters on
  the initial condition. Survivors carry no baseline sensitivity of their own; it flows through that
  seed. Doses and infusions inside a chunk still use diffsol's identity-Jacobian reset.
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

`just validation` runs `cargo run --example initial_state_occasion_baseline_evidence`, which
simulates a subject with three dose-triggered occasions and a reset in each of the later two on a
dense grid, on both kernels, and `validation/scripts/verify_initial_state_occasion_baseline.py`,
which recomputes the trajectory from a closed form that shares no code with MANTRA and fails on
disagreement (analytical kernel to 1e-12 relative, `generic_ode` to solver tolerance, 1e-5).
The same script confirms the plausible wrong alternative — re-using the first occasion's baseline at
each reset — differs from the oracle by up to ~48% after the first reset, so agreement is
discriminating. Output: `reports/iov_baseline_trajectory.json`,
`reports/iov_baseline_oracle_comparison.json`, `assets/iov-baseline-trajectory.{png,svg}`.

![Per-occasion baseline trajectory](assets/iov-baseline-trajectory.png)

How to read the figure. Doses (at 0, 24 and 48 h) open the three occasions and *add* 100 mg; resets
(at 30 and 50 h) *set* the amount to the baseline of the occasion they fall in. The baseline is
`A0 · exp(η + κ_A)` with a different κ_A per occasion, so the three baselines differ (about 54, 104
and 49 mg for the latent vector in the report). Amounts are approximate, read off the plot.

| Time | Event | Effect on the curve |
|---|---|---|
| 0 h | dose of 100 mg on top of occasion 0's baseline | starts near 154 mg (about 132 mg at the first sample, t = 0.5 h) |
| 24 h | dose of 100 mg into an almost empty compartment | peak of about 91 mg |
| 30 h | **reset** to occasion 1's baseline | *upward* jump from about 35 mg to about 94 mg at t = 30.5 h — it looks like a dose but replaces the amount |
| 48 h | dose of 100 mg | peak of about 91 mg |
| 50 h | **reset** to occasion 2's baseline | *downward* step from about 57 mg to about 43 mg at t = 50.5 h, because that occasion's baseline is lower |

The dashed orange curve is the wrong alternative: it reuses occasion 0's baseline at both resets. It
falls far below the correct curve after the first reset and slightly above it after the second;
MANTRA's points follow the green closed-form oracle instead.

## Known limits

- The occasion-aware `generic_ode` path has no directed third-order route (an explicit rejection
  that predates this work), so occasion baselines are covered to second order there.
- The other limit above (transit partial resets) is unchanged.
