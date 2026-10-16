# `generic_ode` fit-cost twin fixture (Phase 0.3)

Issue #112 measured that fitting a `generic_ode` transcription of a model cost many times more per
iteration than an algebraically equivalent closed-form kernel, with no PK-science justification —
even on Tier 0 (`validation/calibration_ladder`), which has no identifiability problem and no real
PK structure. The generic_ode-fitting-cost plan's Phase 0 scoped a "twin fixture" — the *same*
model fit both ways at population scale — as the regression harness for the structural cost
removals that follow (#117-#120); this directory is that fixture.

## Fixture

`crates/mantra-fit/examples/ode_fit_cost_comparison.rs` builds a one-compartment IV-bolus
elimination model with one fixed effect (`CL`, log-domain, with `ETA_CL`) and one residual
parameter (`SIGMA_ADD`), expressed both as the closed-form `OneCompartmentLinear` kernel and as its
`GenericOde` transcription (`dCentral/dt = -CL_i * Central`), over a shared 8-subject synthetic
population generated directly from the closed-form solution.

**Volume is fixed at a compile-time constant (`1.0`), not a free parameter.** The grammar requires
`OneCompartmentLinear`'s endpoint to report `CentralConcentration` (raw state divided by volume)
and `GenericOde`'s endpoint to report the raw `Compartment` state directly — there is no way to
make a `GenericOde` endpoint report a volume-divided quantity, since a bolus event always adds its
fixed data-level `amount` to the state with no per-model scaling. The existing analytical/
generic_ode equivalence tests in `crates/mantra-engine/src/ode.rs` keep a free `V` but,
correspondingly, only ever compare *derivatives* along directions that avoid it, or compare each
kernel to its own closed form rather than to each other's raw prediction directly. This fixture
needs a genuine population-*objective*-level comparison (not just a derivative check at one fixed
point), so pinning `V = 1` — a legitimate simplification for a cost-validation fixture, not a PK
submission — makes `CentralConcentration = Compartment / 1 = Compartment` and the two
representations the identical scalar quantity everywhere, not just at one evaluation point.

## Correctness gate

At the shared truth coordinates, `evaluate_population`'s objective and
`population_laplace_nll_implicit_function_theorem_closure`'s gradient must agree between the two
representations to solver tolerance (`1e-6`, both relative-objective and absolute-gradient). This
is **not** a bitwise gate, per the correctness-gate wording issue #117 established: the analytical
kernel and diffsol's adaptive BDF stepper are genuinely different numerical paths at the same
nominal tolerance, so only "agrees to solver tolerance" is meaningful, not bitwise agreement.
<!-- gate:start -->
Measured: objective relative difference 4.2e-12, gradient max absolute difference 1.3e-8 over the 3 coordinates; the gate (`1e-6`) passes.
<!-- gate:end -->

## Cost evidence (explicitly not a gate)

The same example fits both representations with `fit_natural_gradient` (capped at 20 outer
iterations) from a shared perturbed initial guess and reports iteration counts, wall time, and —
for the `generic_ode` side only, via `mantra_engine::telemetry` — ODE solve/step counts, into
`validation/ode_fit_cost/reports/ode_fit_cost_comparison.json`. The `generic_ode` side is pinned to
the integrator (`GenericOdeBackendChoice::Integrator`): its right-hand side is affine in the state,
so by default compilation would run it on the matrix exponential
([`validation/generic_ode_affine/README.md`](../generic_ode_affine/README.md)) and the fixture would
stop measuring the integrator. On this fixture (8 subjects, 1 eta, 1 compartment):

<!-- cost:start -->
| representation | outer iterations | converged | wall time (ms) | final objective |
|---|---:|---|---:|---:|
| `analytical` | 20 | no | 32.8 | 73.330335 |
| `generic_ode` | 20 | no | 35.8 | 73.330335 |

The integrator-backed `generic_ode` fit takes 1.09x the closed-form fit's wall time: on this minimal, non-stiff, single-eta fixture the two representations cost about the same, so the per-iteration gap issue #112 measured is not present here.
<!-- cost:end -->

The matrix-exponential kernel's own cost comparison is in
[`validation/matrix_exponential/README.md`](../matrix_exponential/README.md). Wall times are
single runs on the machine that regenerated the report and move by tens of percent between runs.

This is deliberately a small, fast fixture (seconds, not the calibration ladder's minutes) so it
can be regenerated on every change touching #119 (theta-graded jets) or #120 (dose-boundary
restarts) without the overhead of the full calibration-ladder study — it is a regression harness
for the *structural* cost removals, not a replacement for the ladder's scientific calibration
evidence.

## Regenerating

```sh
cargo run --release -p mantra-fit --example ode_fit_cost_comparison
```

Wired into `just validation`.
