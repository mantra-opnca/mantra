# Structure-preserving integration for `generic_ode` (issue #14)

## Question

For positive, conservative compartmental systems, would a structure-preserving discretization
(modified Patankar, Mickens NSFD) improve MANTRA's finite-tolerance admissibility, fit robustness or
end-to-end cost over the production `generic_ode` steppers (`bdf`, `auto`, `tsit45`, `esdirk34`,
`rodas4`, `rodas4_jet`), without changing the `LaplaceContinuous` objective? Phase 0 asks whether
MANTRA has a problem worth solving at all, against a gate declared before the run; phase 1 runs
fixture-local prototypes on the same events. Both phases ran, by the user's choice, whatever the
gate said. This is ODE state-space structure; nothing here concerns the Fisher metric or the
parameter manifold.

<!-- generated:provenance:begin -->
Report computed at `b89ef28e7f504a41d99d416ce50075921aa41b06` (working tree dirty: false), 7 concurrent requests; `validation/generic_ode_admissibility/reports/generic_ode_admissibility.json`.
<!-- generated:provenance:end -->

The run before the Rosenbrock starting-step fix (finding 3 below) is kept as
`reports/generic_ode_admissibility_f9665452.json`; this page reads it only where it says so.

## Method

**Fixtures** (`validation/scripts/generic_ode_admissibility.py`), each a `generic_ode` model with
an accumulator for every eliminated amount, so that its mass balance is an exact linear invariant:

| fixture | dynamics | what it probes |
|---|---|---|
| `linear2`, `linear2_stiff` | two-compartment linear disposition (stiff: exchange 1000/h against elimination 0.05/h) | the control, with an exact matrix-exponential oracle |
| `mm_vmax_over_km_{1,10,100,1000}` | Michaelis-Menten elimination, a stiffness ladder | nonlinear stiff transitions, Lambert-W oracle |
| `hill_h_1_5` | Hill elimination `Vmax C^1.5/(Km^1.5 + C^1.5)` | a right-hand side undefined below zero (`pow`) |
| `power_gamma_1` | power-law elimination `k C^gamma`, `gamma = 1` | the same, as a clearance exponent estimated near 1 writes linear elimination, with a quiet tail below the absolute tolerance |
| `tmdd_kon_{0.03,1,10,100}` | target-mediated disposition (issue #251's), ligand and target totals conserved | a coupled nonlinear system, bimolecular binding |

Every scenario variant is varied one at a time from a fixture's base (single bolus, six samples):
`dense` (50 samples), `multidose` (30 doses), `tail` (to 30+ half-lives), `infusion`, and the
coordinate `eta = ±3, ±5` prior SD. **What is admissible is declared in the script**, never read
from the model: every compartment holds an amount (nonnegative) and each fixture names its
invariants. **The oracle** is SciPy's Radau at rtol 1e-12, checked against the closed forms where
they exist and sharing no code with MANTRA; `atol = 1e-4 rtol × scale`, MANTRA's own default
ratio at scale 100.

**Instrumentation** (engine, off by default, never steers): `mantra_engine::step_trace::watched_states`
records every accepted step, every written-out state, the Rosenbrock steppers' rejected attempts
and every right-hand-side evaluation point, with the evaluations the tape refused (a domain error)
split by whether the point had a negative amount; telemetry now records a failed solve with its
work and typed kind, and diffsol's operator counts. The harness is
`crates/mantra-fit/examples/generic_ode_admissibility/`.

**Phase 0** solves every fixture's base scenario at every stepper, derivative order and rtol in
1e-4 … 1e-10 (variants at value and second order, rtol 1e-4, 1e-6, 1e-8), times the base scenario
one request at a time, and evaluates a 12-subject population's objective by stepper and rtol from
the zero start and from `eta = ±4 SD`, against `bdf` at 1e-12. Rodas4's widened higher-order solve
of the TMDD fixtures ran past the harness's 600 s limit, the cost issue #137 measured; those four
requests are recorded as timeouts.

**Phase 1** declares each fixture's production-destruction structure by hand
(`examples/generic_ode_admissibility/pds.rs`, checked against the compiled right-hand side below)
and integrates it with modified Patankar-Euler (`mpe`), MPRK22 (Kopecz & Meister 2018), MPDeC(3)
and MPDeC(4) (Öffner et al. 2020) and a Mickens NSFD step with denominator
`(exp(lambda h) - 1)/lambda`, adaptive on an embedded or step-doubled estimate, landing exactly on
every dose and sample (no interpolant), outside production dispatch and the grammar. TMDD's
binding `L + R -> RL` is no pairwise flow, so its twin carries the complex twice, the ligand it holds
and the target it holds, each in a conservative pairwise half. The plan's third-order MPRK43 was
replaced by MPDeC, whose arbitrary-order construction is the issue's own reference and whose weights
this page could derive and test (`mprk.rs`).

<!-- generated:oracle:begin -->
| fixture | Radau oracle vs closed form, max error / scale | twin vs compiled right-hand side, max relative difference | TMDD lifted pair, max difference |
|---|---:|---:|---:|
| `linear2` | 9.2e-16 | 1.9e-14 | 0 |
| `linear2_stiff` | 6.7e-13 | 3.7e-15 | 0 |
| `mm_vmax_over_km_1` | 7.1e-16 | 0 | 0 |
| `mm_vmax_over_km_10` | 3.6e-15 | 0 | 0 |
| `mm_vmax_over_km_100` | 7.1e-16 | 0 | 0 |
| `mm_vmax_over_km_1000` | 3.0e-15 | 0 | 0 |
| `hill_h_1_5` | (no closed form) | 2.5e-15 | 0 |
| `power_gamma_1` | 3.7e-15 | 8.7e-16 | 0 |
| `tmdd_kon_0.03` | (no closed form) | 5.7e-15 | 0 |
| `tmdd_kon_1` | (no closed form) | 7.7e-14 | 0 |
| `tmdd_kon_10` | (no closed form) | 7.1e-14 | 0 |
| `tmdd_kon_100` | (no closed form) | 4.9e-14 | 0 |
<!-- generated:oracle:end -->

## Phase 0: the gate

<!-- generated:gate:begin -->
| criterion | outcome | runs | fixture/stepper |
|---|---|---:|---|
| (a) an accepted or written-out amount below -10 atol at rtol <= 1e-6 | no | 0 |  |
| (b) a failed solve at a valid coordinate whose trial left the domain at a negative amount | **tripped** | 15 | `hill_h_1_5`/tsit45, `power_gamma_1`/tsit45 |
| (b) domain errors at negative amounts >= 5% of step attempts | **tripped** | 26 | `hill_h_1_5`/tsit45, `power_gamma_1`/auto, `power_gamma_1`/bdf, `power_gamma_1`/esdirk34, `power_gamma_1`/rodas4, `power_gamma_1`/rodas4_jet |
| (b) a population run with failed subjects in which a trial left the domain | **tripped** | 6 | `hill_h_1_5`/tsit45, `power_gamma_1`/tsit45 |
| (c) a loose-tolerance run good and cheap enough to want, refused by (a) or (b) | no | 0 |  |
<!-- generated:gate:end -->

**Gate outcome: tripped on (b), not on (a) or (c).** The earlier runs tripped it on (a) too, by its
letter only and only through `bdf`'s predictor ("While finding the fifth", below); one trip was enough
for phase 1 either way. Read against what tripped it:

<!-- generated:gate_a:begin -->
- **(a)** does not trip: no run put an amount below -10 atol at rtol 1e-6 or tighter, and the smallest over every run is -1.9e-10 of the scale (`auto`, `mm_vmax_over_km_1000` dense). The run kept as `_f9665452` tripped it by its letter on 2 `bdf` value-only runs, whose smallest amounts were `mm_vmax_over_km_100` eta+5, rtol 1e-6 (1.1e-9 of the scale) and `mm_vmax_over_km_1000` base, rtol 1e-10 (1.1e-13 of the scale).
<!-- generated:gate_a:end -->
- **(b)** trips on substance. A right-hand side undefined below zero (`pow`) is evaluated there by
  every stepper: in `power_gamma_1`'s quiet tail at rtol 1e-4, a tenth of `bdf`'s step attempts
  evaluated a negative amount, and `tsit45` (explicit) fails with `non_finite_state` on that tail at
  every tolerance and on `hill_h_1_5` at rtol 1e-4; every subject of `hill_h_1_5`'s population fails
  with it at rtol 1e-4, and every subject of `power_gamma_1`'s started at `+4 SD`. These are the
  failures a positivity-preserving step rules out by construction.
- **(c)** does not trip: no loose-tolerance run was both accurate (relative error <= 1e-4, objective
  within 1e-3) and 1.5x cheaper than the default. A loose tolerance is not a cost benefit that
  admissibility is standing in the way of.

## Phase 0: what the steppers did

<!-- generated:admissibility:begin -->
| stepper | runs at rtol <= 1e-6 | below -10 atol | smallest amount / scale | where | below -10 atol at 1e-4, 1e-5 | smallest amount / scale | where |
|---|---:|---:|---:|---|---:|---:|---|
| bdf | 528 | 0 | -4.3e-11 | `mm_vmax_over_km_1000` multidose, value_only, rtol 1e-6 | 0 | -6.7e-9 | `mm_vmax_over_km_1000` multidose, value_only, rtol 1e-4 |
| auto | 528 | 0 | -1.9e-10 | `mm_vmax_over_km_1000` dense, value_only, rtol 1e-6 | 1 | -4.9e1 | `mm_vmax_over_km_100` multidose, value_only, rtol 1e-4 |
| tsit45 | 528 | 0 | -1.9e-10 | `mm_vmax_over_km_1000` dense, value_only, rtol 1e-6 | 1 | -4.9e1 | `mm_vmax_over_km_100` multidose, value_only, rtol 1e-4 |
| esdirk34 | 528 | 0 | -1.6e-12 | `mm_vmax_over_km_100` base, value_only, rtol 1e-6 | 0 | -3.1e-10 | `mm_vmax_over_km_1000` multidose, value_only, rtol 1e-4 |
| rodas4 | 516 | 0 | -4.8e-13 | `mm_vmax_over_km_100` dense, value_only, rtol 1e-6 | 0 | -5.1e-11 | `mm_vmax_over_km_100` dense, second_order, rtol 1e-4 |
| rodas4_jet | 300 | 0 | -4.8e-13 | `mm_vmax_over_km_100` dense, second_order, rtol 1e-6 | 0 | -5.1e-11 | `mm_vmax_over_km_100` dense, second_order, rtol 1e-4 |
<!-- generated:admissibility:end -->

<!-- generated:domain:begin -->
| stepper | runs | runs whose trial left the domain at a negative amount | such evaluations | runs with an evaluation refused at an admissible point | failed runs | failures by kind | smallest amount at any evaluation point / scale |
|---|---:|---:|---:|---:|---:|---|---:|
| bdf | 816 | 11 | 70 | 6 | 0 |  | -4.5e-2 |
| auto | 816 | 21 | 92 | 0 | 0 |  | -6.3e6 |
| tsit45 | 816 | 21 | 21 | 0 | 98 | non_finite_state 21, step_budget_exceeded 77 | -1.9e2 |
| esdirk34 | 816 | 11 | 194 | 0 | 6 | step_budget_exceeded 6 | -1.8e-1 |
| rodas4 | 796 | 10 | 64 | 6 | 3 | step_budget_exceeded 3 | -3.3e-1 |
| rodas4_jet | 468 | 5 | 32 | 0 | 3 | step_budget_exceeded 3 | -3.3e-1 |
<!-- generated:domain:end -->

![The smallest amount each stepper reached, by rtol](assets/admissibility-min-amount.png)

**Runs that returned without an error and were wrong** (relative error over 1% / over 100% /
over 100% with a negative amount, of the runs that returned):

<!-- generated:silent:begin -->
| stepper | rtol 1e-4 | rtol 1e-5 | rtol 1e-6 | rtol 1e-8 | rtol 1e-10 |
|---|---:|---:|---:|---:|---:|
| bdf | 6 / 0 / 0 of 240 | 0 / 0 / 0 of 48 | 0 / 0 / 0 of 240 | 0 / 0 / 0 of 240 | 0 / 0 / 0 of 48 |
| auto | 14 / 1 / 1 of 240 | 0 / 0 / 0 of 48 | 0 / 0 / 0 of 240 | 0 / 0 / 0 of 240 | 0 / 0 / 0 of 48 |
| tsit45 | 11 / 1 / 1 of 203 | 0 / 0 / 0 of 45 | 0 / 0 / 0 of 213 | 0 / 0 / 0 of 214 | 0 / 0 / 0 of 43 |
| esdirk34 | 3 / 0 / 0 of 240 | 0 / 0 / 0 of 48 | 0 / 0 / 0 of 240 | 0 / 0 / 0 of 240 | 0 / 0 / 0 of 42 |
| rodas4 | 0 / 0 / 0 of 236 | 0 / 0 / 0 of 44 | 0 / 0 / 0 of 236 | 0 / 0 / 0 of 236 | 0 / 0 / 0 of 41 |
| rodas4_jet | 0 / 0 / 0 of 132 | 0 / 0 / 0 of 36 | 0 / 0 / 0 of 132 | 0 / 0 / 0 of 132 | 0 / 0 / 0 of 33 |
<!-- generated:silent:end -->

<!-- generated:silent_cases:begin -->
| fixture | scenario | stepper | order | rtol | relative error | smallest amount / scale | accepted steps | right-hand-side evaluations |
|---|---|---|---|---:|---:|---:|---:|---:|
| `mm_vmax_over_km_100` | multidose | auto | value_only | 1e-4 | 4.9e7 | -4.9e1 | 331 | 2212 |
| `mm_vmax_over_km_100` | multidose | tsit45 | value_only | 1e-4 | 4.9e7 | -4.9e1 | 331 | 2212 |
<!-- generated:silent_cases:end -->

**Scenarios a production stepper refused at an admissible point** (an infusion into an empty
compartment under `pow`), and what the prototypes did:

<!-- generated:boundary:begin -->
No scenario was refused at an admissible point.
<!-- generated:boundary:end -->

In the earlier runs every production stepper refused both scenarios, and those refusals were the
grammar's, not the steppers': `pow` refused a zero base for any exponent, against its own boundary
rule (`docs/model-ir.md`: a domain error only where the value is undefined). Since `cd727180` a zero
base with a positive exponent has the value 0 and its one-sided derivatives, exactly zero where the
amount and its sensitivities all are, and the default steppers run both scenarios at every order
(`an_infusion_into_an_empty_compartment_through_pow_runs_at_every_order`). In this run all six run
both at both orders studied (`tsit45`'s one failure there, `hill_h_1_5` at rtol 1e-4, is a trial
below zero, gate (b)'s, not a refusal at the boundary). The last to follow was `rodas4` at second
order (issue #359, the sixth defect below): its augmented Jacobian differences each derivative slot,
and at an empty compartment that hands `pow` a zero base carrying derivatives, refused for
`1 < p < 2`, where the second derivative is unbounded. The step underflowed there at every
tolerance. It now takes such a column from just inside the domain, and its solves complete with
every refused evaluation at the boundary, none at a negative amount, and a prediction error within
1% of `rodas4_jet`'s in the same number of accepted steps; `bdf` meets 3 or 4 such evaluations and
`rodas4_jet` none.

**Population objective** (12 subjects; gap to `bdf` at 1e-12; failed subjects over the zero and
`±4 SD` starts; evaluations at a negative amount):

<!-- generated:objective:begin -->
| fixture | stepper | objective gap 1e-4 | failed subjects 1e-4 | domain errors at negative amounts 1e-4 | objective gap 1e-6 | failed subjects 1e-6 | domain errors at negative amounts 1e-6 | objective gap 1e-8 | failed subjects 1e-8 | domain errors at negative amounts 1e-8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `linear2` | bdf | 3.5e-2 | 0 |  | 1.3e-3 | 0 |  | 2.5e-5 | 0 |  |
| `linear2` | auto | 1.3e-3 | 0 |  | 2.0e-4 | 0 |  | 3.7e-7 | 0 |  |
| `linear2` | tsit45 | 1.3e-3 | 0 |  | 2.0e-4 | 0 |  | 3.7e-7 | 0 |  |
| `linear2` | esdirk34 | 1.0e-1 | 0 |  | 3.4e-3 | 0 |  | 1.2e-4 | 0 |  |
| `linear2` | rodas4 | 1.7e-2 | 0 |  | 1.2e-4 | 0 |  | 3.7e-7 | 0 |  |
| `linear2` | rodas4_jet | 1.7e-2 | 0 |  | 1.6e-4 | 0 |  | 2.5e-6 | 0 |  |
| `linear2_stiff` | bdf | 2.0e-4 | 0 |  | 5.1e-6 | 0 |  | 5.3e-7 | 0 |  |
| `linear2_stiff` | auto | 2.0e-4 | 0 |  | 5.1e-6 | 0 |  | 5.3e-7 | 0 |  |
| `linear2_stiff` | tsit45 |  | 36/36 |  |  | 36/36 |  |  | 36/36 |  |
| `linear2_stiff` | esdirk34 | 2.7e-3 | 0 |  | 9.5e-5 | 0 |  | 3.5e-6 | 0 |  |
| `linear2_stiff` | rodas4 | 6.7e-4 | 0 |  | 3.0e-4 | 0 |  | 2.7e-6 | 0 |  |
| `linear2_stiff` | rodas4_jet | 6.5e-4 | 0 |  | 3.8e-4 | 0 |  | 8.3e-6 | 0 |  |
| `mm_vmax_over_km_1` | bdf | 2.9e-2 | 0 |  | 1.5e-4 | 0 |  | 3.0e-6 | 0 |  |
| `mm_vmax_over_km_1` | auto | 1.5e-2 | 0 |  | 9.0e-5 | 0 |  | 1.8e-6 | 0 |  |
| `mm_vmax_over_km_1` | tsit45 | 1.5e-2 | 0 |  | 9.0e-5 | 0 |  | 1.8e-6 | 0 |  |
| `mm_vmax_over_km_1` | esdirk34 | 8.0e-3 | 0 |  | 1.6e-5 | 0 |  | 2.4e-7 | 0 |  |
| `mm_vmax_over_km_1` | rodas4 | 2.2e-1 | 0 |  | 6.4e-4 | 0 |  | 5.3e-6 | 0 |  |
| `mm_vmax_over_km_1` | rodas4_jet | 2.2e-1 | 0 |  | 6.4e-4 | 0 |  | 4.9e-6 | 0 |  |
| `mm_vmax_over_km_10` | bdf | 1.8e-3 | 0 |  | 2.5e-4 | 0 |  | 7.9e-6 | 0 |  |
| `mm_vmax_over_km_10` | auto | 2.1e-3 | 0 |  | 1.1e-4 | 0 |  | 9.9e-7 | 0 |  |
| `mm_vmax_over_km_10` | tsit45 | 2.1e-3 | 0 |  | 1.1e-4 | 0 |  | 9.9e-7 | 0 |  |
| `mm_vmax_over_km_10` | esdirk34 | 1.4e-2 | 0 |  | 4.1e-4 | 0 |  | 1.1e-5 | 0 |  |
| `mm_vmax_over_km_10` | rodas4 | 1.4e-1 | 0 |  | 2.1e-4 | 0 |  | 4.7e-6 | 0 |  |
| `mm_vmax_over_km_10` | rodas4_jet | 1.4e-1 | 0 |  | 2.1e-4 | 0 |  | 4.4e-6 | 0 |  |
| `mm_vmax_over_km_100` | bdf | 2.5e-3 | 0 |  | 7.7e-5 | 0 |  | 5.6e-6 | 0 |  |
| `mm_vmax_over_km_100` | auto | 4.7e-4 | 0 |  | 3.7e-5 | 0 |  | 6.6e-7 | 0 |  |
| `mm_vmax_over_km_100` | tsit45 | 4.7e-4 | 0 |  | 3.7e-5 | 0 |  | 6.6e-7 | 0 |  |
| `mm_vmax_over_km_100` | esdirk34 | 6.5e-3 | 0 |  | 1.7e-4 | 0 |  | 4.9e-6 | 0 |  |
| `mm_vmax_over_km_100` | rodas4 | 1.2e-1 | 0 |  | 1.0e-3 | 0 |  | 2.1e-6 | 0 |  |
| `mm_vmax_over_km_100` | rodas4_jet | 1.2e-1 | 0 |  | 1.0e-3 | 0 |  | 4.9e-6 | 0 |  |
| `mm_vmax_over_km_1000` | bdf | 1.2e-3 | 0 |  | 1.0e-5 | 0 |  | 3.3e-6 | 0 |  |
| `mm_vmax_over_km_1000` | auto | 9.5e-5 | 0 |  | 1.1e-5 | 0 |  | 8.1e-8 | 0 |  |
| `mm_vmax_over_km_1000` | tsit45 | 9.5e-5 | 0 |  | 1.1e-5 | 0 |  | 8.1e-8 | 0 |  |
| `mm_vmax_over_km_1000` | esdirk34 | 8.6e-4 | 0 |  | 1.2e-4 | 0 |  | 3.2e-6 | 0 |  |
| `mm_vmax_over_km_1000` | rodas4 | 1.7e-1 | 0 |  | 8.2e-4 | 0 |  | 8.5e-6 | 0 |  |
| `mm_vmax_over_km_1000` | rodas4_jet | 1.7e-1 | 0 |  | 8.2e-4 | 0 |  | 1.1e-5 | 0 |  |
| `hill_h_1_5` | bdf | 7.8e-3 | 0 |  | 3.9e-4 | 0 |  | 8.9e-6 | 0 |  |
| `hill_h_1_5` | auto | 1.1e-3 | 0 | 336 | 3.2e-5 | 0 |  | 1.7e-6 | 0 |  |
| `hill_h_1_5` | tsit45 |  | 36/36 | 36 | 3.2e-5 | 0 |  | 1.7e-6 | 0 |  |
| `hill_h_1_5` | esdirk34 | 9.8e-3 | 0 |  | 3.0e-4 | 0 |  | 6.5e-6 | 0 |  |
| `hill_h_1_5` | rodas4 | 1.7e-1 | 0 |  | 7.7e-4 | 0 |  | 1.0e-5 | 0 |  |
| `hill_h_1_5` | rodas4_jet | 1.7e-1 | 0 |  | 7.7e-4 | 0 |  | 1.0e-5 | 0 |  |
| `power_gamma_1` | bdf | 1.3e-2 | 0 | 24 | 4.7e-4 | 0 |  | 8.3e-6 | 0 |  |
| `power_gamma_1` | auto | 1.8e-3 | 0 | 48 | 1.8e-5 | 0 | 24 | 9.3e-8 | 0 |  |
| `power_gamma_1` | tsit45 | 1.8e-3 | 12/36 | 12 | 1.8e-5 | 12/36 | 12 | 9.3e-8 | 0 |  |
| `power_gamma_1` | esdirk34 | 5.3e-2 | 0 | 120 | 1.5e-3 | 0 |  | 4.7e-5 | 0 |  |
| `power_gamma_1` | rodas4 | 1.5e-2 | 0 |  | 1.1e-4 | 0 |  | 3.5e-6 | 0 |  |
| `power_gamma_1` | rodas4_jet | 1.5e-2 | 0 |  | 1.1e-4 | 0 |  | 3.2e-6 | 0 |  |
| `tmdd_kon_0.03` | bdf | 3.7e-3 | 0 |  | 1.3e-4 | 0 |  | 2.9e-6 | 0 |  |
| `tmdd_kon_0.03` | auto | 6.5e-5 | 0 |  | 1.7e-6 | 0 |  | 3.1e-8 | 0 |  |
| `tmdd_kon_0.03` | tsit45 | 6.5e-5 | 0 |  | 1.7e-6 | 0 |  | 3.1e-8 | 0 |  |
| `tmdd_kon_0.03` | esdirk34 | 2.2e-3 | 0 |  | 8.0e-5 | 0 |  | 2.5e-6 | 0 |  |
| `tmdd_kon_0.03` | rodas4 | 2.7e-4 | 0 |  | 2.7e-6 | 0 |  | 2.6e-8 | 0 |  |
| `tmdd_kon_0.03` | rodas4_jet | 2.7e-4 | 0 |  | 4.8e-6 | 0 |  | 3.9e-8 | 0 |  |
| `tmdd_kon_1` | bdf | 1.8e-3 | 0 |  | 1.0e-4 | 0 |  | 3.8e-6 | 0 |  |
| `tmdd_kon_1` | auto | 1.4e-3 | 0 |  | 6.9e-5 | 0 |  | 4.8e-7 | 0 |  |
| `tmdd_kon_1` | tsit45 | 1.4e-3 | 0 |  | 6.9e-5 | 0 |  | 4.8e-7 | 0 |  |
| `tmdd_kon_1` | esdirk34 | 1.6e-3 | 0 |  | 4.2e-5 | 0 |  | 2.1e-6 | 0 |  |
| `tmdd_kon_1` | rodas4 | 1.2e-3 | 0 |  | 5.8e-6 | 0 |  | 6.5e-9 | 0 |  |
| `tmdd_kon_1` | rodas4_jet | 1.2e-3 | 0 |  | 8.8e-6 | 0 |  | 1.1e-7 | 0 |  |
| `tmdd_kon_10` | bdf | 8.7e-4 | 0 |  | 2.7e-5 | 0 |  | 6.0e-7 | 0 |  |
| `tmdd_kon_10` | auto | 1.7e-4 | 0 |  | 9.5e-5 | 0 |  | 1.1e-6 | 0 |  |
| `tmdd_kon_10` | tsit45 | 1.7e-4 | 0 |  | 9.5e-5 | 0 |  | 1.1e-6 | 0 |  |
| `tmdd_kon_10` | esdirk34 | 4.1e-3 | 0 |  | 1.0e-4 | 0 |  | 3.9e-6 | 0 |  |
| `tmdd_kon_10` | rodas4 | 6.0e-4 | 0 |  | 1.4e-5 | 0 |  | 1.5e-7 | 0 |  |
| `tmdd_kon_10` | rodas4_jet | 6.0e-4 | 0 |  | 1.7e-5 | 0 |  | 4.7e-8 | 0 |  |
| `tmdd_kon_100` | bdf | 6.3e-3 | 0 |  | 1.6e-5 | 0 |  | 1.5e-8 | 0 |  |
| `tmdd_kon_100` | auto | 6.0e-5 | 0 |  | 7.8e-5 | 0 |  | 1.1e-6 | 0 |  |
| `tmdd_kon_100` | tsit45 | 6.0e-5 | 0 |  | 7.8e-5 | 0 |  | 1.1e-6 | 0 |  |
| `tmdd_kon_100` | esdirk34 | 5.9e-2 | 0 |  | 4.6e-4 | 0 |  | 1.1e-5 | 0 |  |
| `tmdd_kon_100` | rodas4 | 4.3e-4 | 0 |  | 1.9e-5 | 0 |  | 3.5e-7 | 0 |  |
| `tmdd_kon_100` | rodas4_jet | 4.3e-4 | 0 |  | 2.2e-5 | 0 |  | 1.9e-7 | 0 |  |
<!-- generated:objective:end -->

**Loose tolerances** (value-only, base scenario; error against the oracle, the default's cost over
the loose run's, and the population objective's gap):

<!-- generated:loose:begin -->
| fixture | stepper | error at 1e-4 | default (1e-8) cost over 1e-4 | objective gap at 1e-4 | error at 1e-5 | default (1e-8) cost over 1e-5 | objective gap at 1e-5 |
|---|---|---:|---:|---:|---:|---:|---:|
| `linear2` | bdf | 1.6e-4 | 2.1x | 3.5e-2 | 3.4e-5 | 1.8x | 8.5e-3 |
| `linear2` | auto | 2.8e-5 | 2.4x | 1.3e-3 | 2.4e-6 | 2.2x | 8.1e-5 |
| `linear2` | tsit45 | 2.8e-5 | 2.4x | 1.3e-3 | 2.4e-6 | 2.2x | 8.1e-5 |
| `linear2` | esdirk34 | 2.4e-4 | 6.0x | 1.0e-1 | 4.6e-5 | 4.2x | 1.7e-2 |
| `linear2` | rodas4 | 1.0e-5 | 6.5x | 1.7e-2 | 4.2e-6 | 4.5x | 7.9e-3 |
| `linear2_stiff` | bdf | 2.6e-8 | 1.8x | 2.0e-4 | 1.3e-10 | 1.6x | 3.6e-6 |
| `linear2_stiff` | auto | 2.6e-8 | 1.0x | 2.0e-4 | 1.3e-10 | 1.0x | 3.6e-6 |
| `linear2_stiff` | tsit45 | failed |  |  | failed |  |  |
| `linear2_stiff` | esdirk34 | 5.6e-6 | 5.6x | 2.7e-3 | 2.4e-6 | 4.3x | 5.3e-4 |
| `linear2_stiff` | rodas4 | 7.9e-8 | 5.3x | 6.7e-4 | 3.1e-7 | 3.8x | 9.0e-5 |
| `mm_vmax_over_km_1` | bdf | 2.4e-4 | 1.5x | 2.9e-2 | 1.9e-5 | 1.4x | 1.8e-4 |
| `mm_vmax_over_km_1` | auto | 5.9e-6 | 1.4x | 1.5e-2 | 5.9e-6 | 1.5x | 8.5e-4 |
| `mm_vmax_over_km_1` | tsit45 | 5.9e-6 | 1.3x | 1.5e-2 | 5.9e-6 | 1.4x | 8.5e-4 |
| `mm_vmax_over_km_1` | esdirk34 | 8.0e-5 | 3.5x | 8.0e-3 | 1.7e-5 | 3.2x | 1.7e-3 |
| `mm_vmax_over_km_1` | rodas4 | 2.5e-5 | 4.4x | 2.2e-1 | 2.8e-6 | 2.7x | 3.4e-3 |
| `mm_vmax_over_km_10` | bdf | 3.2e-3 | 2.2x | 1.8e-3 | 6.7e-4 | 2.0x | 1.1e-3 |
| `mm_vmax_over_km_10` | auto | 3.6e-3 | 2.8x | 2.1e-3 | 1.5e-5 | 2.1x | 7.1e-4 |
| `mm_vmax_over_km_10` | tsit45 | 3.6e-3 | 2.8x | 2.1e-3 | 1.5e-5 | 2.1x | 7.1e-4 |
| `mm_vmax_over_km_10` | esdirk34 | 6.0e-4 | 4.6x | 1.4e-2 | 1.7e-4 | 3.4x | 1.9e-3 |
| `mm_vmax_over_km_10` | rodas4 | 3.1e-5 | 6.4x | 1.4e-1 | 6.3e-6 | 4.1x | 7.2e-4 |
| `mm_vmax_over_km_100` | bdf | 9.1e-3 | 2.5x | 2.5e-3 | 1.3e-3 | 2.1x | 3.8e-4 |
| `mm_vmax_over_km_100` | auto | 1.1e-2 | 2.2x | 4.7e-4 | 3.3e-4 | 2.0x | 1.2e-4 |
| `mm_vmax_over_km_100` | tsit45 | 1.1e-2 | 2.2x | 4.7e-4 | 3.3e-4 | 1.9x | 1.2e-4 |
| `mm_vmax_over_km_100` | esdirk34 | 2.3e-3 | 4.0x | 6.5e-3 | 4.6e-4 | 3.6x | 1.1e-3 |
| `mm_vmax_over_km_100` | rodas4 | 3.1e-5 | 5.8x | 1.2e-1 | 4.0e-6 | 3.7x | 5.9e-3 |
| `mm_vmax_over_km_1000` | bdf | 2.0e-2 | 2.5x | 1.2e-3 | 6.8e-3 | 1.7x | 4.1e-4 |
| `mm_vmax_over_km_1000` | auto | 2.5e-3 | 1.2x | 9.5e-5 | 8.5e-4 | 1.2x | 7.2e-5 |
| `mm_vmax_over_km_1000` | tsit45 | 2.5e-3 | 1.2x | 9.5e-5 | 8.5e-4 | 1.2x | 7.2e-5 |
| `mm_vmax_over_km_1000` | esdirk34 | 1.6e-2 | 4.2x | 8.6e-4 | 2.3e-3 | 3.4x | 4.5e-4 |
| `mm_vmax_over_km_1000` | rodas4 | 6.6e-4 | 5.0x | 1.7e-1 | 2.4e-5 | 3.4x | 1.2e-2 |
| `hill_h_1_5` | bdf | 1.5e-3 | 2.5x | 7.8e-3 | 2.5e-4 | 2.1x | 1.8e-3 |
| `hill_h_1_5` | auto | 1.5e-3 | 1.8x | 1.1e-3 | 1.5e-4 | 2.2x | 1.1e-3 |
| `hill_h_1_5` | tsit45 | failed |  |  | 1.5e-4 | 2.4x | 1.1e-3 |
| `hill_h_1_5` | esdirk34 | 8.4e-4 | 5.9x | 9.8e-3 | 2.3e-4 | 3.7x | 1.7e-3 |
| `hill_h_1_5` | rodas4 | 8.8e-5 | 7.3x | 1.7e-1 | 2.0e-5 | 4.5x | 3.9e-3 |
| `power_gamma_1` | bdf | 2.0e-3 | 2.1x | 1.3e-2 | 3.2e-4 | 1.7x | 1.9e-3 |
| `power_gamma_1` | auto | 2.2e-4 | 2.5x | 1.8e-3 | 1.6e-5 | 2.3x | 2.8e-4 |
| `power_gamma_1` | tsit45 | 2.2e-4 | 2.7x | 1.8e-3 | 1.6e-5 | 2.4x | 2.8e-4 |
| `power_gamma_1` | esdirk34 | 1.2e-3 | 5.3x | 5.3e-2 | 3.6e-4 | 4.3x | 8.5e-3 |
| `power_gamma_1` | rodas4 | 1.2e-4 | 7.3x | 1.5e-2 | 9.7e-6 | 4.7x | 1.9e-3 |
| `tmdd_kon_0.03` | bdf | 1.9e-4 | 2.1x | 3.7e-3 | 2.7e-5 | 1.8x | 6.9e-4 |
| `tmdd_kon_0.03` | auto | 4.2e-5 | 2.6x | 6.5e-5 | 3.3e-6 | 2.2x | 9.2e-7 |
| `tmdd_kon_0.03` | tsit45 | 4.2e-5 | 2.8x | 6.5e-5 | 3.3e-6 | 2.4x | 9.2e-7 |
| `tmdd_kon_0.03` | esdirk34 | 2.7e-4 | 6.1x | 2.2e-3 | 4.3e-5 | 4.0x | 4.2e-4 |
| `tmdd_kon_0.03` | rodas4 | 2.4e-5 | 7.3x | 2.7e-4 | 2.7e-6 | 4.8x | 6.1e-5 |
| `tmdd_kon_1` | bdf | 8.8e-5 | 2.0x | 1.8e-3 | 8.7e-6 | 1.9x | 4.7e-4 |
| `tmdd_kon_1` | auto | 1.9e-4 | 4.1x | 1.4e-3 | 1.2e-5 | 3.1x | 6.0e-4 |
| `tmdd_kon_1` | tsit45 | 1.9e-4 | 4.1x | 1.4e-3 | 1.2e-5 | 3.0x | 6.0e-4 |
| `tmdd_kon_1` | esdirk34 | 5.1e-4 | 6.9x | 1.6e-3 | 4.7e-5 | 4.4x | 5.0e-4 |
| `tmdd_kon_1` | rodas4 | 1.0e-4 | 10.3x | 1.2e-3 | 1.9e-6 | 5.8x | 2.4e-4 |
| `tmdd_kon_10` | bdf | 2.2e-5 | 2.6x | 8.7e-4 | 2.0e-6 | 2.1x | 5.3e-5 |
| `tmdd_kon_10` | auto | 2.0e-4 | 3.6x | 1.7e-4 | 2.3e-5 | 3.0x | 4.6e-5 |
| `tmdd_kon_10` | tsit45 | 2.0e-4 | 3.5x | 1.7e-4 | 2.3e-5 | 3.0x | 4.6e-5 |
| `tmdd_kon_10` | esdirk34 | 1.6e-4 | 9.9x | 4.1e-3 | 2.0e-5 | 5.5x | 1.1e-3 |
| `tmdd_kon_10` | rodas4 | 7.7e-6 | 15.5x | 6.0e-4 | 9.1e-7 | 8.3x | 9.0e-5 |
| `tmdd_kon_100` | bdf | 8.2e-6 | 2.6x | 6.3e-3 | 1.9e-6 | 2.0x | 8.2e-5 |
| `tmdd_kon_100` | auto | 3.8e-4 | 1.6x | 6.0e-5 | 3.1e-5 | 1.6x | 5.5e-4 |
| `tmdd_kon_100` | tsit45 | 3.8e-4 | 1.7x | 6.0e-5 | 3.1e-5 | 1.6x | 5.5e-4 |
| `tmdd_kon_100` | esdirk34 | 7.1e-4 | 11.4x | 5.9e-2 | 7.6e-5 | 6.9x | 4.6e-4 |
| `tmdd_kon_100` | rodas4 | 8.3e-7 | 23.5x | 4.3e-4 | 8.0e-6 | 13.0x | 1.8e-4 |
<!-- generated:loose:end -->

### Defects found and fixed

The instrumentation turned up six defects in production code. Each is fixed, with a test that fails
without the fix:

1. **An explicit step accepted a NaN state, and a solve returned NaN predictions without an error**
   (`5c580565`). diffsol's Runge-Kutta error norm is a `max` that drops a NaN, so a `tsit45` stage
   that left the right-hand side's domain passed its error test. A value-only `tsit45` or `auto`
   solve of `hill_h_1_5` at rtol 1e-4 returned NaN predictions for its later samples. Such a step is
   now the typed failure `OdeSolverFailureKind::NonFiniteState`, and `auto` falls back from it to
   `bdf` (`an_explicit_step_into_a_nan_state_is_a_typed_failure_and_auto_falls_back`).
2. **A Rosenbrock step could never recover from a domain excursion** (`539d223b`). A NaN error norm
   made the step factor NaN, the NaN step slipped past the minimum-step test, and the run spent its
   whole reject budget; it now shrinks by the largest factor
   (`generic_ode_steppers_recover_from_a_trial_outside_the_rhs_domain`).
3. **A Rosenbrock run's first attempt spanned the whole segment** (`ae3c7dec`). In the run kept as
   `_f9665452`, `rodas4` and `rodas4_jet` at rtol 1e-4 on `mm_vmax_over_km_1000` took **one**
   accepted step and returned an amount of about minus half the dose where the solution is 1e-4
   (a relative error above 1e5, asserted by `verify_generic_ode_admissibility.py` against that run),
   at every order and without an error. They now start from the
   Hairer-Wanner starting step; the silent-error tables above have no Rosenbrock row left
   (`rosenbrock_steppers_do_not_take_a_whole_segment_on_trust`).
4. **A `generic_ode` whose right-hand side is undefined at an empty compartment did not compile**
   (`4eb118d5`): the compile-time tape check evaluated at every amount zero, so `pow` or `log` of an
   amount refused the model before it ran. The check now compares both evaluators' refusals and
   checks the tape at a unit amount
   (`a_generic_ode_undefined_at_an_empty_compartment_compiles`).

5. **`bdf` could not cross a quiet tail below its right-hand side's domain** (`521318b9`, found
   after the earlier runs, which have no such failure: every `bdf` failure in them was an infusion into
   an empty compartment, refused at its start, and in this run `bdf` has no failed solve). On `-k sqrt(A) sqrt(A)` (linear elimination guarded
   below zero), once the amount nears its absolute tolerance, diffsol accepts a *corrected* amount
   a hair below zero, well inside the absolute tolerance. The right-hand side is NaN there, every later prediction tends
   to it as the step shrinks, and the solve stopped at the minimum step size, a typed failure.
   The drive loops now keep the solution a segment started from; when a step fails at a solution
   the right-hand side refuses, the segment starts over, checked: a step that reaches such a
   solution is rejected and the solver restarts from the last solution the right-hand side
   accepted, with 0.3 times the step, as a Rosenbrock stepper rejects a trial whose stage leaves
   the domain. A drive that never fails pays nothing and takes the steps it took before; the
   value, first-order (sensitivities carried through the restart), second-order and higher-order
   paths all use it, and telemetry counts the rejections (`domain_rollbacks`)
   (`a_newton_corrector_crosses_a_quiet_tail_below_its_domain`,
   `the_derivative_paths_cross_a_quiet_tail_below_their_domain`). Far enough out the same model
   still stops by name: the value and first-order solves reach subnormal amounts, and the
   higher-order solve spends its step budget on the deepest tails, none of them a domain
   question. The second-order solve stopped there too, its jet of `sqrt` overflowing (`x^-3/2`
   formed at an amount near `1e-230`); since issue #356 the jet is taken in the amount's binary
   units and that solve crosses the tail to the trajectory and its eta-derivatives. The checkpointed
   adjoint's forward solve runs inside diffsol's own checkpointing and keeps the typed failure.
6. **`rodas4` at second order could not start an infusion into an empty compartment read through
   `pow` with `1 < p < 2`** (`b89ef28e`, issue #359, found after `pow` took a zero base). Its
   Jacobian, formed at the step's start whatever the step, forward-differences the augmented state,
   and nudging a derivative slot at a zero amount hands `pow` a zero base that carries derivatives,
   refused where the derivative the carrier needs is infinite. Every attempt failed the same way
   until the step underflowed. Where the right-hand side accepts the start and refuses only such a
   difference, the column is now taken from the start displaced by the amounts' own difference steps
   (the one-sided limit `pow`'s rule gives), and where it is refused there too the solve fails at once
   naming the undefined Jacobian, not as an underflow; a run with no refused column takes the
   arithmetic it took before
   (`an_infusion_into_an_empty_compartment_through_pow_runs_at_every_order`,
   `rodas4_refuses_an_augmented_jacobian_undefined_on_both_sides_of_its_start_by_name`).

While finding the fifth: diffsol's `Bdf` leaves its *predictor* in `state().y` after an accepted step
(still so in 0.17), while its history, its `interpolate` and its own `solve_dense` carry the
corrector. The engine read `state().y` where a target landed on a step and at a segment's end, so
those values, and the state each segment handed the next, were the predictor and every other
target the corrector. It now reports the corrector everywhere (`af3b7a91`): the solution BDF's
error test controls and its next step starts from, so the reported trajectory no longer jumps
where a target meets a step or a dose restarts the solve. It is chosen for that consistency, not
for accuracy at a landing target (History). The run above reads the corrector; the run kept as
`_f9665452` and the one after it (`ab7cb5b7`) read the predictor, and that is all gate (a)'s two `bdf`
trips in them were: bisecting the 1224 commits between `ab7cb5b7` and this run on
`mm_vmax_over_km_100` eta+5 at rtol 1e-6, the smallest accepted amount moves from `-1.06e-7` to
`-3.1e-9`, with the same 193 steps, at `af3b7a91` and nowhere else.

## Phase 1: the prototypes

<!-- generated:prototype:begin -->
| scheme | runs | failed (step budget or non-finite) | smallest stage value, any run | invariants of the linear, MM and Hill fixtures, max residual / scale | TMDD lifted invariants, max residual / scale | TMDD lifted pair, max disagreement at rtol <= 1e-6 | MPDeC terms folded |
|---|---:|---:|---:|---:|---:|---:|---:|
| mpe | 612 | 26 | 0 | 2.5e-12 | 2.4e-12 | 9.9e-2 | 0 |
| mprk22 | 612 | 31 | 0 | 2.0e-12 | 1.8e-12 | 9.9e-5 | 0 |
| mpdec3 | 612 | 4 | 0 | 7.8e-13 | 2.0e-12 | 4.2e-4 | 0 |
| mpdec4 | 612 | 2 | 0 | 2.2e-12 | 2.2e-12 | 1.0e-3 | 0 |
| nsfd | 612 | 57 | 0 | 8.9e105 | 3.9e1 | 0 | 0 |
<!-- generated:prototype:end -->

Every prototype stage, accepted or rejected, at every step size, stayed nonnegative, and
`mpe`, `mprk22` and both MPDeC kept every declared invariant to rounding (TMDD's on its two pairwise
halves); `nsfd` keeps neither, as declared: its explicit production overshoots on a long step, and
the fixed coarse steps of `linear2_stiff`'s order study, which nothing rejects, blow up (the
invariant-residual column above).
TMDD's two copies of the complex agree to the scheme's error, not exactly.

**Observed order under fixed-step refinement** (the finest halving above the 1e-11 rounding floor,
and the range over the halvings), from each fixture's declared start and with every empty
compartment given 5% of the scale:

<!-- generated:orders:begin -->
| fixture | start | mpe (nominal 1) | mprk22 (nominal 2) | mpdec3 (nominal 3) | mpdec4 (nominal 4) | nsfd (nominal 1) |
|---|---|---:|---:|---:|---:|---:|
| `linear2` | declared | 1.00 (0.93 to 1.00) | 1.99 (1.60 to 1.99) | 1.92 (1.74 to 3.12) | 2.05 (1.78 to 4.12) | 1.00 (1.00 to 1.04) |
|  | empty compartments filled | 1.00 (0.97 to 1.00) | 1.99 (1.74 to 1.99) | 2.99 (2.50 to 2.99) | 3.96 (3.46 to 3.96) | 1.00 (1.00 to 1.03) |
| `linear2_stiff` | declared | 1.42 (1.01 to 1.42) | 3.33 (1.30 to 4.18) | 1.94 (1.56 to 5.12) | 1.67 (-0.17 to 4.45) | 2.91 (2.91 to 179.33) |
|  | empty compartments filled | 1.00 (1.00 to 1.00) | 1.50 (1.11 to 4.10) | 0.84 (0.84 to 5.70) | 1.50 (-1.47 to 4.52) | 1.59 (1.59 to 89.17) |
| `mm_vmax_over_km_1` | declared | 1.00 (0.98 to 1.00) | 2.00 (1.93 to 2.00) | 2.92 (2.91 to 3.18) | 2.11 (2.11 to 4.18) | 1.00 (1.00 to 1.02) |
|  | empty compartments filled | 1.00 (0.98 to 1.00) | 2.00 (1.93 to 2.00) | 3.00 (2.90 to 3.00) | 3.98 (3.88 to 3.98) | 1.00 (1.00 to 1.02) |
| `mm_vmax_over_km_10` | declared | 1.00 (0.92 to 1.00) | 2.00 (1.72 to 2.00) | 3.00 (2.59 to 3.00) | 4.00 (3.44 to 4.00) | 1.00 (0.99 to 1.09) |
|  | empty compartments filled | 1.00 (0.92 to 1.00) | 2.00 (1.76 to 2.00) | 2.99 (2.65 to 2.99) | 3.98 (3.53 to 3.98) | 1.00 (0.99 to 1.02) |
| `mm_vmax_over_km_100` | declared | 0.99 (0.80 to 0.99) | 1.97 (1.24 to 1.97) | 2.95 (1.60 to 2.95) | 3.94 (1.95 to 3.94) | 1.02 (0.82 to 2.62) |
|  | empty compartments filled | 0.99 (0.83 to 0.99) | 1.99 (1.47 to 1.99) | 2.98 (2.14 to 2.98) | 3.98 (2.80 to 3.98) | 0.98 (0.78 to 2.58) |
| `mm_vmax_over_km_1000` | declared | 0.96 (0.74 to 0.96) | 1.80 (1.01 to 1.80) | 2.68 (1.11 to 2.68) | 3.56 (1.16 to 3.56) | 0.68 (0.59 to 45.08) |
|  | empty compartments filled | 0.99 (0.81 to 0.99) | 1.99 (1.37 to 1.99) | 2.98 (1.96 to 2.98) | 3.97 (2.53 to 3.97) | 0.68 (0.68 to 45.08) |
| `hill_h_1_5` | declared | 1.00 (0.94 to 1.00) | 1.99 (1.68 to 1.99) | 2.99 (2.46 to 2.99) | 3.98 (3.25 to 3.98) | 1.00 (0.92 to 1.00) |
|  | empty compartments filled | 1.00 (0.92 to 1.00) | 1.99 (1.69 to 1.99) | 2.99 (2.52 to 2.99) | 3.98 (3.35 to 3.98) | 1.00 (0.87 to 1.00) |
| `power_gamma_1` | declared | 1.00 (0.98 to 1.00) | 2.00 (1.93 to 2.00) | 2.05 (1.99 to 3.19) | 2.05 (2.05 to 4.34) | 1.00 (1.00 to 1.02) |
|  | empty compartments filled | 1.00 (0.98 to 1.00) | 2.00 (1.93 to 2.00) | 3.00 (2.75 to 3.00) | 3.98 (3.79 to 3.98) | 1.00 (1.00 to 1.02) |
| `tmdd_kon_0.03` | declared | 1.00 (1.00 to 1.00) | 2.00 (1.98 to 2.00) | 2.02 (1.97 to 2.10) | 2.01 (1.67 to 2.01) | 1.00 (1.00 to 1.00) |
|  | empty compartments filled | 1.00 (1.00 to 1.00) | 2.00 (1.99 to 2.00) | 2.99 (2.96 to 2.99) | 3.96 (3.92 to 3.96) | 1.00 (1.00 to 1.00) |
| `tmdd_kon_1` | declared | 1.00 (0.90 to 1.00) | 2.00 (1.77 to 2.00) | 2.48 (2.48 to 3.05) | 1.84 (1.84 to 4.11) | 1.00 (1.00 to 1.02) |
|  | empty compartments filled | 1.00 (0.90 to 1.00) | 2.00 (1.76 to 2.00) | 2.99 (2.49 to 2.99) | 3.99 (3.19 to 3.99) | 1.00 (1.00 to 1.05) |
| `tmdd_kon_10` | declared | 0.98 (0.52 to 0.98) | 1.96 (0.73 to 1.96) | 3.01 (1.21 to 3.01) | 4.06 (1.37 to 4.06) | 1.01 (1.01 to 1.66) |
|  | empty compartments filled | 0.99 (0.52 to 0.99) | 1.96 (0.72 to 1.96) | 2.90 (1.31 to 2.90) | 3.87 (1.88 to 3.87) | 1.01 (1.01 to 1.64) |
| `tmdd_kon_100` | declared | 0.88 (0.10 to 0.88) | 1.67 (0.03 to 1.67) | 2.31 (0.04 to 2.31) | 3.06 (0.04 to 3.06) | 1.08 (1.08 to 2.68) |
|  | empty compartments filled | 0.88 (0.09 to 0.88) | 1.66 (0.03 to 1.66) | 2.35 (0.02 to 2.35) | 2.91 (0.02 to 2.91) | 1.08 (1.08 to 2.67) |
<!-- generated:orders:end -->

MPRK22 reaches second order on every fixture the refinement reaches the asymptotic range of.
**MPDeC loses its order from an empty compartment**: from the declared starts of `linear2`,
`mm_vmax_over_km_1` (MPDeC(4)), `power_gamma_1`, `tmdd_kon_0.03` and `tmdd_kon_1` its finest
halvings fall to about 2, and with the empty compartments filled they are 3 and 4. A flow carried by a negative
quadrature weight is Patankar-weighted by its receiver, and an empty receiver's weight is read off
the previous correction's estimate of a near-zero amount. Empty compartments (accumulators, a
peripheral before its first dose) are a PK model's ordinary start, so MPDeC's high order does not
carry over to one. `linear2_stiff` and `tmdd_kon_100` are pre-asymptotic over the whole refinement.

![Prototype order under fixed-step refinement](assets/admissibility-orders.png)

**Cost at matched accuracy** (base scenario, value-only production runs against adaptive prototype
runs, both under the same six concurrent requests):

<!-- generated:frontier:begin -->
| fixture | cheapest production run, error <= 1e-3 | cheapest prototype run, error <= 1e-3 | prototype over production | cheapest production run, error <= 1e-5 | cheapest prototype run, error <= 1e-5 | prototype over production |
|---|---|---|---:|---|---|---:|
| `linear2` | 0.043 ms (tsit45 1e-4) | 0.039 ms (mprk22 1e-3) | 0.9x | 0.047 ms (tsit45 1e-5) | 0.171 ms (mpdec4 1e-5) | 3.6x |
| `linear2_stiff` | 0.070 ms (rodas4 1e-4) | 0.042 ms (mprk22 1e-3) | 0.6x | 0.070 ms (rodas4 1e-4) | 0.097 ms (mpdec4 1e-3) | 1.4x |
| `mm_vmax_over_km_1` | 0.023 ms (auto 1e-5) | 0.043 ms (mpdec4 1e-4) | 1.9x | 0.023 ms (auto 1e-5) | 0.115 ms (mpdec4 1e-6) | 5.1x |
| `mm_vmax_over_km_10` | 0.053 ms (tsit45 1e-5) | 0.288 ms (mpdec4 1e-5) | 5.5x | 0.063 ms (tsit45 1e-6) | 1.7 ms (mpdec4 1e-8) | 26.7x |
| `mm_vmax_over_km_100` | 0.116 ms (tsit45 1e-5) | 0.341 ms (mpdec4 1e-5) | 2.9x | 0.169 ms (bdf 1e-8) | 2.0 ms (mpdec4 1e-8) | 11.6x |
| `mm_vmax_over_km_1000` | 0.133 ms (rodas4 1e-4) | 0.693 ms (mpdec4 1e-6) | 5.2x | 0.301 ms (rodas4 1e-6) | 2.2 ms (mpdec4 1e-8) | 7.2x |
| `hill_h_1_5` | 0.149 ms (auto 1e-5) | 0.215 ms (mpdec4 1e-4) | 1.4x | 0.184 ms (auto 1e-6) | 0.593 ms (mpdec4 1e-6) | 3.2x |
| `power_gamma_1` | 0.034 ms (auto 1e-4) | 0.016 ms (nsfd 1e-3) | 0.5x | 0.053 ms (auto 1e-6) | 0.016 ms (nsfd 1e-3) | 0.3x |
| `tmdd_kon_0.03` | 0.070 ms (tsit45 1e-4) | 0.242 ms (nsfd 1e-5) | 3.5x | 0.080 ms (tsit45 1e-5) | 1.1 ms (mpdec4 1e-6) | 13.8x |
| `tmdd_kon_1` | 0.164 ms (auto 1e-4) | 1.3 ms (mprk22 1e-4) | 7.7x | 0.204 ms (bdf 1e-5) | 6.4 ms (mpdec4 1e-6) | 31.2x |
| `tmdd_kon_10` | 0.279 ms (bdf 1e-4) | 2.9 ms (mprk22 1e-4) | 10.3x | 0.359 ms (bdf 1e-5) | 26.9 ms (mpdec4 1e-6) | 74.9x |
| `tmdd_kon_100` | 0.394 ms (bdf 1e-4) | 6.3 ms (mprk22 1e-4) | 16.1x | 0.394 ms (bdf 1e-4) | 87.8 ms (mprk22 1e-6) | 223.0x |
<!-- generated:frontier:end -->

![Accuracy against cost](assets/admissibility-frontier.png)

<!-- generated:cost_range:begin -->
The prototypes cost 1.4x to 223x the cheapest production run for the same accuracy, growing with stiffness and accuracy. They are cheaper in 3 fixtures only: `power_gamma_1` at 1e-5 and 1e-3; `linear2_stiff` at 1e-3; `linear2` at 1e-3.
<!-- generated:cost_range:end -->

`power_gamma_1` is the NSFD scheme's case: its denominator `exp(k h)` makes the step **exact** for that linear
decay, a model-specific exact scheme rather than a property of structure preservation.

## Answers to the issue's questions

1. **Where do current trajectories leave the admissible set?** At rtol <= 1e-6, nowhere material
   (gate (a) above: nothing below -10 atol in this run; `bdf` by the gate's letter only in the
   earlier runs). At rtol 1e-4, explicit `tsit45`/`auto` and (before
   finding 3) the Rosenbrock steppers reached amounts of the order of the dose below zero. Trial
   points, the stages and iterates a stepper discards, go below zero for every stepper (the last
   column of the second table of "what the steppers did": least far for `bdf`, furthest for the
   explicit steppers); that is harmless where the right-hand side is defined there and is the whole
   problem where it is not.
2. **Does the candidate preserve each claimed property by construction?** Yes for positivity
   (every scheme, every stage) and for the declared invariants (all but NSFD), including at doses,
   infusions and every sample, which they land on.
3. **Does it reduce rejected work, failures or fit time at matched error?** It removes the domain
   failures and the boundary refusals (every prototype run of `hill_h_1_5`'s and `power_gamma_1`'s
   tail and infusion completed), at the cost ratios of the matched-accuracy table; it does not reduce fit time.
4. **What order is observed, near zero and in stiff transitions?** Nominal for MPE and MPRK22;
   MPDeC drops to about 2 from an empty compartment; the stiffest fixtures are pre-asymptotic.
5. **Are continuous-flow derivatives recovered?** Not studied: phase 2's question, conditional on
   this page.
6. **Does structure preservation change convergence, recovery or uncertainty usefully?** Phase 2's
   question. What phase 0 shows is that the population failures here (`tsit45` on `pow` models) are
   avoided by `bdf` and `auto` already.
7. **Is the model class large enough for a typed grammar contract?** The benefit seen is narrow: a
   right-hand side undefined below or at zero. Two of its three appearances here are better met
   elsewhere: the boundary refusals by the grammar (`pow` refused a base of zero for any exponent;
   it no longer does, `cd727180`), and the silent errors by the engine fixes above.

## Reproducing

```sh
just generic-ode-admissibility
```

(`render_generic_ode_admissibility.py` renders every table and the two sentences between generated
blocks; `verify_generic_ode_admissibility.py` holds the remaining prose to the report.)

On demand, not part of `just validation`, which runs only
`render_generic_ode_admissibility.py --check` and `verify_generic_ode_admissibility.py` against the
committed report. Commit first and run on the clean tree (issue #279).

## History

- 2026-10-15 (`af3b7a91`, #14): reporting BDF's corrector instead of its predictor where a target lands on a
  step. On the linear fixture the predictor was as accurate there or more: the last observation of a
  48-observation run (rtol 1e-6, four doses) had a relative error of `5.0e-9` from the predictor and `6.4e-8`
  from the corrector. The comparison wrote no report; see git history at `af3b7a91`.
