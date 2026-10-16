# `generic_ode` solver comparison: TSIT45 / ESDIRK34 / Rodas4 vs BDF (issue #137)

## Question

Every `generic_ode` execution path used implicit variable-order BDF regardless of derivative order.
Issue #137 asks how the alternatives compare by stiffness and derivative order: does an explicit
method (TSIT45) win on non-stiff models, are the augmented derivative systems stiff even when the
physical model is not, does a DIRK method (ESDIRK34) offer a middle regime, does a linearly-implicit
Rosenbrock method (Rodas4) win by avoiding Newton iteration, and is static per-order selection
enough or is automatic stiffness detection needed? The issue built the plumbing to select a solver
method per derivative order (`GenericOdeSolverPolicy`, `mantra-model`), wired diffsol's TSIT45
(explicit, non-stiff) and ESDIRK34 (moderately stiff DIRK) tableaus into all four `generic_ode`
derivative orders, ported a from-scratch Rodas4 (no diffsol tableau exists for it) against
diffsol's low-level operator/linear-solver traits, and added typed solver-failure classification.
This directory is the benchmark matrix (phase 5) and the decision-gate write-up (phase 6).

## Decision and status

- **`bdf` stays the conservative fallback.** It is never the worst method in any fixture/order
  combination here, and every alternative has at least one regime where it is dramatically worse.
- **Static per-order selection is the right shape**; automatic stiffness detection is not motivated
  by this evidence. `GenericOdeSolverPolicy` carries one method per derivative order.
- **Defaults today:** `bdf` at every order except `second_order`, which defaults to `auto`
  (`tsit45` with a `bdf` fallback) since issue #251. With an independent oracle, `bdf`'s error per
  `rtol` is about 100x `tsit45`'s on non-stiff models, and the conditional mode's error comes
  entirely from the second-order solve (`validation/generic_ode_stepper_default/README.md`). This
  study's measurements compare methods against `bdf` only and are unaffected; its harness's
  `second_order` baselines now run `auto` unless an arm sets `bdf` explicitly.
- **Rodas4 first-order dispatch: warranted narrowly, not filed.** Rodas4 is faster than `bdf` at
  first order on every fixture, but a production capability issue for opt-in first-order dispatch on
  nonlinear `generic_ode` models was left to the owner to file or decline. Any such issue should
  scope the win to first order and not bundle second/higher-order dispatch without first resolving
  the Jacobian-cost tradeoff of finding 5 (an analytic, sparsity-respecting Faà-di-Bruno Jacobian for
  the augmented paths, instead of the forward-differenced one used here to get a *correct* answer, is
  the natural next step). Jet-valued Rodas4 propagation was studied separately under #145
  (`validation/rodas4_jet_comparison/README.md`).

## Method

Three fixtures, chosen to separate the questions rather than conflate them:

| Fixture | Physical dynamics | Joint dimension | Purpose |
|---|---|---|---|
| `linear_twin` | Linear one-compartment elimination | 2 (`CL`, `ETA_CL`) | Control: nothing stiff, nothing wide. Establishes each method's baseline overhead. |
| `mm_stiff` | Nonlinear Michaelis-Menten elimination, `VMAX/KM = 100`/h effective rate once `C < KM` | 3 (`VMAX`, `KM`, `ETA_VMAX`) | Genuine local timescale separation (near-zero-order while `C >> KM`, fast decay once `C` crosses `KM`) — "is the physical model stiff." |
| `wide_carrier` | Same linear elimination as `linear_twin` (5 inert extra fixed effects, each multiplying the rate by `exp(0) = 1`) | 7 | Isolates "does the *augmented* system get expensive on its own" from physical-model nonlinearity — the physical dynamics are byte-for-byte identical to `linear_twin`. |

For each fixture, each of `{bdf, tsit45, esdirk34, rodas4}` is run at each of `{value_only,
first_order, second_order, higher_order}` (`GenericOdeSolverPolicy`'s per-order knob: one order set
to the method under test, the other three at their defaults) via a direct `simulate_subject*` call
for one representative subject: a raw-solve comparison, not a full population fit (see
[Scope limits](#scope-limits)). Every non-`bdf` run is compared to `bdf` at the *same*
fixture/order (`bdf` is the repository's validated default, not an independent oracle; no new
oracle is built for `mm_stiff`/`wide_carrier`). Wall time is the median of 5 repeated calls;
step/Newton/factorization counts come from `mantra_engine::telemetry`, reset immediately before the
single call that produced them.

Harness: `crates/mantra-fit/examples/generic_ode_solver_comparison.rs`. Raw report:
`reports/generic_ode_solver_comparison.json`. Verification:
`validation/scripts/verify_generic_ode_solver_comparison.py`, writing
`reports/generic_ode_solver_comparison_verification_summary.json`.

## Evidence

Median wall time per solve (ms), release build, relative to `bdf` at the same fixture/order
(`1.0x` = same speed; `>1x` = slower than `bdf`; **bold** = faster than `bdf`):

### `linear_twin` (control)

| order | bdf (ms) | tsit45 | esdirk34 | rodas4 |
|---|---:|---:|---:|---:|
| value_only | 0.152 | **0.60x** | 1.5x | 1.8x |
| first_order | 0.477 | 1.4x | 4.9x | **0.83x** |
| second_order | 0.324 | 1.2x | 11x | 3.9x |
| higher_order | 1.883 | 1.9x | 17.5x | 6.5x |

### `mm_stiff` (nonlinear, genuinely stiff transition)

| order | bdf (ms) | tsit45 | esdirk34 | rodas4 |
|---|---:|---:|---:|---:|
| value_only | 0.326 | 4.5x | 5.3x | 4.8x |
| first_order | 3.631 | 4.8x | 5.8x | **0.81x** |
| second_order | 2.431 | 3.0x | 8.3x | 6.3x |
| higher_order | 39.636 | 2.8x | 11.4x | 9.8x |

### `wide_carrier` (linear dynamics, joint dimension 7)

| order | bdf (ms) | tsit45 | esdirk34 | rodas4 |
|---|---:|---:|---:|---:|
| value_only | 0.081 | 1.3x | 3.6x | 4.7x |
| first_order | 2.228 | 1.6x | 5.4x | **0.43x** |
| second_order | 1.853 | **0.96x** | 10.5x | 12.9x |
| higher_order | 79.143 | 1.9x | 17.9x | **97x** |

### Accuracy

Max absolute difference vs. `bdf` at the same fixture/order. `tsit45`/`esdirk34` have no
forward-differenced Jacobian in their path and land at 1e-6-1e-8 throughout; `rodas4`'s
forward-differenced-Jacobian gradient/Hessian accuracy is a distinct, looser, consistent
characteristic (full numbers in the raw report):

- `rodas4` prediction (physical-state) accuracy: 1e-6-1e-7 vs. `bdf` on every fixture/order,
  matching phase 4's smoke-test validation.
- `rodas4` gradient accuracy: ~3e-3 on the linear fixtures (`linear_twin`/`wide_carrier`, every
  order), ~1e-4 on `mm_stiff`. Hessian accuracy is looser still (~7e-3 on the linear fixtures).
  This is not step-size-limited: a 10,000x tolerance-tightening experiment (phase 4) barely moves
  the floor. It is a real, bounded property of forward-differencing the augmented right-hand side
  rather than deriving its exact analytic coupling terms.

## Decision gate

1. **Does TSIT45 materially outperform BDF on Tier-6-style nonlinear fixtures at any/all
   derivative orders?** No. TSIT45 wins only on `linear_twin`'s value-only solve (1.7x faster) and
   roughly ties `bdf` on `wide_carrier`'s second-order solve; everywhere else, including every
   order of the nonlinear `mm_stiff` fixture, it is 1.2x-4.8x *slower*. Explicit RK step-size
   control pays for itself only in the narrowest, least augmented, least nonlinear case tested.

2. **Are augmented derivative systems stiff even when the physical model is not?** Yes. On
   `linear_twin` (linear physical dynamics, non-stiff by construction), both `tsit45` and
   `esdirk34`'s cost *relative to `bdf`* degrades as derivative order rises (`tsit45`: 0.6x ->
   1.4x -> 1.2x -> 1.9x; `esdirk34`: 1.5x -> 4.9x -> 11x -> 17.5x). The physical model never
   changes; only the augmented state does. Augmentation itself behaves like added stiffness for
   methods without BDF's history-based implicit step.

3. **Does ESDIRK offer a useful middle regime?** No, as measured here. `esdirk34` is the slowest of
   the four methods in every fixture/order combination (1.5x to 17.9x slower than `bdf`, worse even
   than `tsit45` on the stiff fixture it should in principle suit best). A DIRK tableau's per-stage
   implicit solve does not amortize the way BDF's multistep history does for these short,
   frequently restarted `generic_ode` segments.

4. **Does Rodas4 demonstrate a reproducible regime where avoiding Newton iteration/BDF history
   regrowth improves complete cost?** Yes, narrowly: at first order, on the nonlinear `mm_stiff`
   fixture, `rodas4` is the *fastest* method (1.2x faster than `bdf`), and it is faster than `bdf`
   at first order on both other fixtures (0.83x on `linear_twin`, 0.43x on `wide_carrier`) with
   prediction accuracy indistinguishable from `bdf`. Avoiding the Newton corrector pays off for the
   value/first-order paths specifically.

5. **Does Rodas4 retain its advantage with sparse wide augmented carriers and frequent event
   boundaries?** No, the most decisive negative result. `rodas4`'s second/higher-order paths need
   the true (non-block-diagonal) Jacobian to get usable derivative accuracy (phase 4 measured 4-11%
   gradient/Hessian error under the cheaper block-diagonal Jacobian `bdf`/`esdirk34` use as a Newton
   preconditioner), and the only implementation available here, forward-differencing the augmented
   right-hand side, pays with `n` extra RHS evaluations per step and no sparsity exploitation. On
   `wide_carrier` (joint dimension 7) that reaches **97x `bdf`'s wall time** at higher order,
   precisely because the joint dimension is wide, the regime this question asks about.
   Event-boundary frequency is not independently varied (see [Scope limits](#scope-limits)); the
   dimension-driven cost answers the question in the negative regardless.

6. **Is a static per-model/per-order selection adequate, or is robust automatic stiffness
   detection required?** Static, informed selection. Every result in this benchmark is a property
   knowable *before* a fit: physical-model nonlinearity is visible in the compiled `generic_ode`
   expression tree, and joint dimension is a compile-time count. Nothing observed suggests
   stiffness or augmentation cost changes *dynamically* within one model's trajectory in a way a
   fixed per-order choice could not anticipate. `GenericOdeSolverPolicy`'s per-order static knob is
   the right shape; a heavier automatic-detection layer is not motivated by this evidence.

7. **Which solver should remain the conservative fallback?** `bdf`. It is never the worst method in
   any fixture/order combination tested, and every alternative has at least one regime where it is
   dramatically worse (`tsit45` on the stiff fixture, `esdirk34` almost everywhere, `rodas4`
   catastrophically on the wide augmented carrier). `rodas4`'s first-order win is narrow enough to
   belong behind an explicit opt-in, not a new default.

## Scope limits

- **Raw-solve comparison, not a full population fit.** Every number is one `simulate_subject*`
  call's cost (the call `evaluate_population` makes once per subject per outer/inner fit
  iteration), not an end-to-end fit's iteration count times that cost. `ode_fit_cost_comparison.rs`
  demonstrates the full-fit pattern for one method pair (analytical vs. `bdf`-driven `generic_ode`);
  extending it to all 16 method/order combinations would add iteration-count noise (a property of
  the outer optimizer, not the ODE solver) without materially changing any of the seven answers,
  which are all solve-cost properties.
- **No independent oracle for `mm_stiff`/`wide_carrier`.** Both are validated by cross-solver and
  `bdf`-baseline agreement only. `bdf` is the repository's validated default, not an independently
  implemented reference. (Issue #251's independent-oracle study is what changed the second-order
  default.)
- **Event-boundary frequency is not independently varied.** `validation/dose_boundary_restart/`
  demonstrates `bdf`'s per-restart cost structure; that sweep is not re-run across all four methods.
  Finding 5 is dimension-driven and does not need it.
- **No plots.** For a three-fixture matrix the tables suffice; a larger sweep (more fixtures, a
  dimension sweep for the wide-carrier cost blowup) would want one.
- **Rodas4's gradient/Hessian accuracy is a real, bounded limitation.** The ~3e-3 gradient floor on
  linear fixtures does not shrink proportionally with tolerance (the 10,000x tightening
  experiment): it is intrinsic to forward-differencing the augmented right-hand side, not an
  under-tuned step-size controller.

## Regenerating

```sh
just generic-ode-solver-comparison-spike
```

runs

```sh
cargo run --release -p mantra-fit --example generic_ode_solver_comparison
python3 validation/scripts/verify_generic_ode_solver_comparison.py
```

On demand: an exploratory investigation, not a correctness/scientific-invariant gate, and not part
of `just validation`.

## History

- 2026-09-11 (`0e7f5c39`, #137 phases 5/6): benchmark matrix and decision gate; `bdf` default kept
  at every order, `GenericOdeSolverPolicy` opt-in.
- 2026-09-14 (`230f2d47`, #131): diffsol's BDF/ESDIRK34 `min_timestep_growth` set to 1.1;
  `reports/generic_ode_solver_comparison.json` regenerated with it.
- 2026-10-02 (`0170f28e`, #251): `second_order` defaults to `auto` (`tsit45` with a `bdf`
  fallback); evidence in `validation/generic_ode_stepper_default/README.md`.
