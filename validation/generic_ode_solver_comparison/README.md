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

<!-- decision:start -->
- **`bdf` stays the conservative fallback.** It is never the worst method in any fixture/order
  combination here, and every alternative has at least one regime where it is dramatically worse.
- **Static per-order selection is the right shape**; automatic stiffness detection is not motivated
  by this evidence. `GenericOdeSolverPolicy` carries one method per derivative order.
- **Defaults today:** `bdf` at every order except `second_order`, which defaults to `auto`
  (`tsit45` with a `bdf` fallback) since issue #251, on an independent-oracle comparison of the
  two steppers' error per `rtol` and of where the conditional mode's error comes from
  ([generic_ode_stepper_default](../generic_ode_stepper_default/README.md)). This study's
  measurements compare methods against `bdf` only; its harness's `second_order` baselines run
  `auto` unless an arm sets `bdf` explicitly.
- **No first-order Rodas4 dispatch is warranted by this report.** `rodas4` is faster than `bdf`
  at first order only on `wide_carrier` (0.68x); it is
  1.25x `bdf`'s time on `linear_twin` and
  1.15x on the nonlinear `mm_stiff`, the case an opt-in for
  nonlinear models would be for. Second/higher-order dispatch would first need the Jacobian-cost
  tradeoff of gate 5 resolved (an analytic, sparsity-respecting Faà-di-Bruno Jacobian for the
  augmented paths, instead of the forward-differenced one used here to get a *correct* answer).
  Jet-valued Rodas4 propagation was studied separately under #145
  ([rodas4_jet_comparison](../rodas4_jet_comparison/README.md)).
<!-- decision:end -->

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

<!-- cost-linear_twin:start -->
| order | bdf (ms) | tsit45 | esdirk34 | rodas4 |
|---|---:|---:|---:|---:|
| value_only | 0.090 | 1.16x | 2.55x | 1.22x |
| first_order | 0.200 | 1.27x | 4.52x | 1.25x |
| second_order | 0.325 | 1.25x | 5.92x | 3.12x |
| higher_order | 1.110 | 1.58x | 11.4x | 5.16x |
<!-- cost-linear_twin:end -->

### `mm_stiff` (nonlinear, genuinely stiff transition)

<!-- cost-mm_stiff:start -->
| order | bdf (ms) | tsit45 | esdirk34 | rodas4 |
|---|---:|---:|---:|---:|
| value_only | 0.116 | 3.72x | 4.76x | 4.65x |
| first_order | 1.450 | 4.49x | 5.09x | 1.15x |
| second_order | 2.531 | 2.15x | 7.62x | 4.58x |
| higher_order | 18.315 | 2.82x | 9.44x | 9.87x |
<!-- cost-mm_stiff:end -->

### `wide_carrier` (linear dynamics, joint dimension 7)

<!-- cost-wide_carrier:start -->
| order | bdf (ms) | tsit45 | esdirk34 | rodas4 |
|---|---:|---:|---:|---:|
| value_only | 0.040 | **0.98x** | 3.03x | 4.02x |
| first_order | 1.042 | 1.62x | 4.84x | **0.68x** |
| second_order | 2.516 | **0.58x** | 6.58x | 7.78x |
| higher_order | 36.554 | 1.71x | 13.3x | 90.8x |
<!-- cost-wide_carrier:end -->

### Accuracy

Max absolute difference vs. `bdf` at the same fixture/order, ranges over every order (full numbers
in the raw report). `tsit45`/`esdirk34` have no forward-differenced Jacobian in their path;
`rodas4`'s forward-differenced-Jacobian gradient/Hessian accuracy is a distinct, looser, consistent
characteristic:

<!-- accuracy:start -->
- `tsit45`/`esdirk34`: prediction 2.1e-9 to 1.3e-5, gradient 2.8e-8 to 8.9e-6, Hessian 1.8e-6 to 2.5e-5.
- `rodas4` prediction (physical-state) accuracy: 1.6e-7 to 9.4e-6 on every fixture/order.
- `rodas4` gradient accuracy: 3.0e-3 on the linear fixtures (`linear_twin`/`wide_carrier`, every order), 1.1e-4 on `mm_stiff`. Hessian accuracy is looser still (6.7e-3 on the linear fixtures, 3.2e-4 on `mm_stiff`).
<!-- accuracy:end -->

The `rodas4` gradient floor is attributed to forward-differencing the augmented right-hand side
rather than deriving its exact analytic coupling terms, not to step-size control: tightening the
tolerance in phase 4 did not remove it (History). It is a bounded property of the implementation
reported above, not a tuning gap.

## Decision gate

<!-- gates:start -->
1. **Does TSIT45 materially outperform BDF on Tier-6-style nonlinear fixtures at any/all
   derivative orders?** No. On the nonlinear `mm_stiff` fixture it is 2.15x to 4.49x
   *slower* than `bdf` at every order. It is at or below `bdf`'s time only on `wide_carrier`'s value_only solve (0.98x) and `wide_carrier`'s second_order solve (0.58x);
   everywhere else it is 1.16x to 4.49x slower.

2. **Are augmented derivative systems stiff even when the physical model is not?** Yes. On
   `linear_twin` (linear physical dynamics, non-stiff by construction), the cost of `tsit45` and
   `esdirk34` *relative to `bdf`* is higher at higher order than at value-only (`tsit45`:
   1.16x -> 1.27x -> 1.25x -> 1.58x; `esdirk34`: 2.55x -> 4.52x -> 5.92x -> 11.4x). The physical model never changes; only the
   augmented state does. Augmentation itself behaves like added stiffness for methods without BDF's
   history-based implicit step, much more so for `esdirk34` than for `tsit45`.

3. **Does ESDIRK offer a useful middle regime?** No, as measured here. `esdirk34` is never faster
   than `bdf` (2.55x to 13.3x its time), it is slower than `tsit45` at every order of the stiff
   fixture it should in principle suit best, and it is the slowest of the four methods in
   8 of the 12 fixture/order combinations (only `rodas4` is slower,
   in `mm_stiff` higher_order, `wide_carrier` value_only, `wide_carrier` second_order, `wide_carrier` higher_order). A DIRK tableau's per-stage implicit solve does not amortize the way
   BDF's multistep history does for these short, frequently restarted `generic_ode` segments.

4. **Does Rodas4 demonstrate a reproducible regime where avoiding Newton iteration/BDF history
   regrowth improves complete cost?** Not on the nonlinear fixture. Its one win over `bdf` is the
   first-order solve of `wide_carrier` (0.68x), the linear fixture of joint
   dimension 7; at first order it is 1.25x `bdf`'s time on `linear_twin` and
   1.15x on `mm_stiff`, and it is slower than `bdf` at every other order of every
   fixture. Its first-order prediction accuracy is indistinguishable from `bdf`'s (see Accuracy).

5. **Does Rodas4 retain its advantage with sparse wide augmented carriers and frequent event
   boundaries?** No, the most decisive negative result. `rodas4`'s second/higher-order paths need
   the true (non-block-diagonal) Jacobian to get usable derivative accuracy (the cheaper
   block-diagonal Jacobian `bdf`/`esdirk34` use as a Newton preconditioner left a much larger
   gradient/Hessian error; History),
   and the only implementation available here, forward-differencing the augmented right-hand side,
   pays with `n` extra RHS evaluations per step and no sparsity exploitation. On `wide_carrier`
   (joint dimension 7) that reaches **90.8x `bdf`'s wall time** at higher order, precisely
   because the joint dimension is wide, the regime this question asks about. Event-boundary
   frequency is not independently varied (see [Scope limits](#scope-limits)); the dimension-driven
   cost answers the question in the negative regardless.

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
   catastrophically on the wide augmented carrier). `rodas4`'s single first-order win does not
   motivate a new default.
<!-- gates:end -->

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
- **Rodas4's gradient/Hessian accuracy is a real, bounded limitation.** Its gradient floor on the
  linear fixtures (see [Accuracy](#accuracy)) did not shrink with tolerance in the phase-4 tightening
  experiment (History): it is attributed to forward-differencing the augmented right-hand side, not
  to an under-tuned step-size controller.

## Regenerating

```sh
just generic-ode-solver-comparison-spike
```

runs

```sh
cargo run --release -p mantra-fit --example generic_ode_solver_comparison
python3 validation/scripts/verify_generic_ode_solver_comparison.py
python3 validation/scripts/render_generic_ode_solver_comparison.py .
```

On demand: an exploratory investigation, not a correctness/scientific-invariant gate, and not part
of `just validation`.

## History

- 2026-09-11 (`4c6f17e3`, #137 phase 4): two experiments on `rodas4`'s derivative accuracy, neither of which
  left a report. A 10,000x tightening of the tolerances barely moved its gradient floor, and the cheaper
  block-diagonal Jacobian (the Newton preconditioner of `bdf` and `esdirk34`) left several percent of
  gradient/Hessian error, which is why its second/higher-order paths forward-difference the true
  Jacobian; see git history at `4c6f17e3`.
- 2026-09-11 (`0e7f5c39`, #137 phases 5/6): benchmark matrix and decision gate; `bdf` default kept
  at every order, `GenericOdeSolverPolicy` opt-in. That first run had `rodas4` faster than `bdf` at
  first order on all three fixtures, `tsit45` faster on `linear_twin`'s value-only solve and a 97x
  higher-order `rodas4` cost on `wide_carrier`; superseded by the 230f2d47 regeneration below; see
  git history at `0e7f5c39`.
- 2026-09-14 (`230f2d47`, #131): diffsol's BDF/ESDIRK34 `min_timestep_growth` set to 1.1;
  `reports/generic_ode_solver_comparison.json` regenerated with it. `bdf`'s own solves got faster, and of the first-order `rodas4`
  wins only `wide_carrier`'s remains; the page states that run.
- 2026-10-02 (`0170f28e`, #251): `second_order` defaults to `auto` (`tsit45` with a `bdf`
  fallback); evidence in `validation/generic_ode_stepper_default/README.md`.
