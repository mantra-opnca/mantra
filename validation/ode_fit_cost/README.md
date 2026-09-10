# `generic_ode` fit-cost twin fixture (Phase 0.3)

Issue #112 measured that fitting a `generic_ode` transcription of a model costs 44-254x more per
iteration than an algebraically equivalent closed-form kernel, with no PK-science justification —
Tier 0 (`validation/calibration_ladder`) has no identifiability problem and no real PK structure
and is still ~70x off. The generic_ode-fitting-cost plan's Phase 0 scoped a "twin fixture" — the
*same* model fit both ways at population scale — as the regression harness for the structural cost
removals that follow (#117-#120), but it was never actually built until now; this directory closes
that gap.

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
Measured: objective relative difference ~1.6e-10, gradient max absolute difference ~2e-8 — both
several orders tighter than the gate, i.e. the two representations track each other far more
closely than the gate requires.

## Cost evidence (explicitly not a gate)

The same example fits both representations with `fit_natural_gradient` from a shared perturbed
initial guess and reports iteration counts, wall time, and — for the `generic_ode` side only, via
`mantra_engine::telemetry` — ODE solve/BDF-step counts, into
`validation/ode_fit_cost/reports/ode_fit_cost_comparison.json`. Measured on this fixture (8
subjects, 1 eta, 1 compartment, 20 outer iterations): analytical ~13ms wall vs. generic_ode
~290ms wall — about **22x**, in the same direction as #112's Tier 0/Tier 1-2 measurements and
`validation/matrix_exponential/README.md`'s 121-254x, confirming the gap is present even in this
minimal, non-stiff, single-eta case and is not specific to any one fixture's parameter dimension or
identifiability properties.

This is deliberately a small, fast fixture (seconds, not the calibration ladder's minutes) so it
can be regenerated on every session touching #119 (theta-graded jets) or #120 (dose-boundary
restarts) without the overhead of the full calibration-ladder study — it is a regression harness
for the *structural* cost removals, not a replacement for the ladder's scientific calibration
evidence.

## Regenerating

```sh
cargo run --release -p mantra-fit --example ode_fit_cost_comparison
```

Wired into `just validation`.
