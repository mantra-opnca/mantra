# Differential-equation classes beyond the ODE (#22)

MANTRA's executable subset has one structural component. Its most general kind is `generic_ode`,
an ODE in the states with forward sensitivities to the fourth order. Issue #22 asks which wider
classes of model MANTRA should hold, and how. Four research spikes answered for four classes:

- index-1 semi-explicit DAEs;
- a bounded 1D reaction-diffusion PDE;
- delay differential equations with constant lags;
- Ito SDEs with affine drift and constant diffusion.

Each spike checked its method against an independent oracle in `mantra-reference`. The evidence,
tables and verdicts are in [`validation/differential_classes/`](../validation/differential_classes/README.md),
and the long notes are under its `notes/`. This page is the capability matrix. It states, for each
class:

- what is supported and how it is expressed;
- where it enters the engine;
- what is approximated, which derivative orders exist and which law scores it;
- what is refused by name;
- the bounds and the evidence.

**Status.** On 2026-12-21 the owner sent all four classes to a first production slice, under the
rulings recorded below, and the four slices were **built** the same day. Each section opens with
what slice 1 holds: what runs, its evidence, what it refuses and what it decided without the owner.
The rest of each section is the spike's record, which chose the route; where the built slice
departs from it, the slice paragraph says so. Each slice's user page is
`docs/differential-{dae,pde,dde,sde}.md`, and its handoff, with the measurements and every
decision in full, is under `validation/differential_classes/slices/`. NONMEM comparators were not
run, by owner decision. The evidence uses independent oracles throughout.

## The matrix

| | DAE | PDE | DDE | SDE |
|---|---|---|---|---|
| supported subclass | index 1, semi-explicit, $g_z$ nonsingular | 1D, uniform fixed mesh, reaction-diffusion with local reaction | constant lags, literal or parameter; explicit history | Ito, drift proved affine, diffusion proved constant |
| expressed as | algebraic variables with constraints in `generic_ode` | a spatial field lowered at compilation to `generic_ode` states | a `delayed` expression leaf and a per-state history | named Wiener drivers and a diffusion matrix in `generic_ode` |
| engine route | nested elimination in the right-hand side | the ordinary `generic_ode` paths | method of steps over diffsol, with restarts | Euler-Maruyama on keyed Brownian trees; Kalman innovation law |
| approximation | none beyond the integrator | the mesh, declared and hashed | the history store and breakpoint depth | simulation: Euler-Maruyama; scoring: exact |
| derivative orders | value to fourth (built) | value, first, second (built; third and fourth not tested on a field) | value to fourth (built, slice 2) | value to fourth (built) |
| law | the endpoint's ordinary likelihood | the endpoint's ordinary likelihood on a declared operator | the endpoint's ordinary likelihood | a subject-level Gaussian law with innovations as record terms |
| verdict | go, route (a) | go, bounded slice | go, first order | go, affine constant-diffusion class |

The four classes compose with nothing else in this first slice. A plan that combines two of them,
or combines one with a capability the class's section does not name, is refused by name. The
slices were built apart, so the combinations are refused at compile: a `generic_ode` that declares
algebraic variables and reads a delayed state (a delay differential-algebraic system), and one
that declares `process_noise` beside algebraic variables or a delayed read. A spatial field is
never beside another component, so it meets none of the others.

## DAE: index-1 semi-explicit systems

**Slice 1, as built** (`docs/differential-dae.md`, `mantra-model`'s `algebraic.rs`).

- **Runs.** `generic_ode.algebraic` (id, optional unit, constraint, optional guess) by nested
  elimination, under every integrator but `rodas4_static_bdf`, which refuses it by name: `bdf`, `tsit45`, `esdirk34`, `rodas4` and `auto` at value,
  first and second order; `tsit45_jet` and `vern7_jet` at value, first and second, `rodas4_jet` at
  value, first and second; third and fourth order; directional sensitivities; population evaluation, the
  same bits at 1, 2 and 8 threads. The pivot floor is `--algebraic-pivot-floor` (default `1e-6`).
  SBML `algebraicRule` imports as constraints.
- **Evidence.** `crates/mantra-engine/tests/dae_index1.rs` against `mantra-reference::dae`: the
  linear closed form with exact gradient and Hessian; Robertson and quasi-equilibrium TMDD against
  Radau IIA; the fold kept up to $t = 3.899$ and refused past 3.9 under six integrators; the pivot
  floor's refusal at $e = 10^{-8}$ at every order; an inconsistent start; the higher orders and
  directional derivatives; thread invariance. `crates/mantra-exchange/tests/sbml_import.rs` imports
  an affine conservation law and checks its closed form.
- **Refused by name.** The checkpointed adjoint; the affine split and the matrix exponential (the
  plan is never proved affine); slice, fixed-width, lane and recorded-tape walks (or they fall back
  to the map walk); transit dosing, processed values, model events, hidden Markov chains,
  occasions and groups, dose inputs, an `equilibrate` start, a constraint that reads `time`, and a
  composition child, all at compile; a delayed read or `process_noise` in the same component;
  SBML rules that do not determine exactly one symbol each.
- **Departures from the ruling below.** The consistent start is damped Newton in `algebraic.rs`
  with the states held, not a masked entry of `equilibrium.rs` (whose Newton is built around the
  full state and conserved totals). The fold rule's predictor is the root at the last accepted
  solution, followed along the straight path of the inputs in halved pieces, not the linear
  predictor $z_{prev} + \frac{dz}{dx}(x - x_{prev})$. Third and fourth order run, so they are not
  refused.
- **Decided without the owner.** The pivot floor sits in `GenericOdeTolerances`, serialized only
  when it differs from the default; the default `1e-6` refuses the spike's `1.25e-8` case and
  acted before the fold at a relative pivot of `9.4e-7`. Each pivot is measured against the
  largest entry of its row of $[g_x\ g_z]$, free of the constraint's unit but not of the relative
  units of $x$ and $z$. A refused start refuses the solve; a pivot below the floor at a trial point
  only rejects the step. SBML rules are paired with symbols by declaration order and the matching
  decides. After an elimination failure, verified `DomainRollback` retries from the last accepted
  solution at 0.3 times the step and rebuilds the Jacobian. Under `esdirk34`, asked for an output
  past the fold, the solve refuses at $t = 3.28$ rather than near 3.9: once a trial lands past the
  fold, diffsol's SDIRK never accepts another step. It is a refusal, never a wrong branch, and its
  cause was not isolated.

**Supported subclass.** $x' = f(x, z, p, t)$, $0 = g(x, z, p, t)$, with as many constraints as
algebraic variables and $g_z$ nonsingular along the solution. Slice 1 refuses a constraint that
reads $t$.

**Grammar change (built; see above).** `generic_ode` gains a list of algebraic variables. Each has a
typed constraint expression $0 = g_i$ and an optional declared guess. The compiler:

- matches constraints to algebraic variables structurally;
- refuses a higher-index or structurally singular system by name;
- emits a notice naming the reduced ODE the backend steps.

In SBML exchange, `algebraicRule` maps to these variables in place of today's refusal
(`crates/mantra-exchange/src/sbml.rs:641`). That reaches the Test Suite's 104 conservation-law
cases; the 21 others keep refusals by name.

**Integration point: route (a), nested elimination.** Inside the `generic_ode` right-hand side:

- Newton on the values from a warm start solves $0 = g$ for $z$;
- the root is carried on MANTRA's derivative carriers by `CHORD_STEPS` chord passes
  (`crates/mantra-model/src/equilibrium.rs:34`), as `equilibrium_forward` does (`:623`);
- $g_z$ is factored once per state and reused for the Jacobian, $f_p$ and the products.

The integrator sees an ordinary ODE in $x$, so every method `generic_ode` drives can step it,
tsit45 included. The consistent start is a masked entry in `equilibrium.rs`. It solves the
algebraic components at $t_0$ with the differential ones held, and certifies the root as the
existing equilibration does.

diffsol's mass-matrix route, route (b), is **not kept**. The pinned source shows why:

- explicit Runge-Kutta refuses a mass matrix (`ode_solver/runge_kutta.rs:231-239`,
  `check_explicit_rk`);
- the forward sensitivities assume $M_p = 0$ (`ode_equations/sens_equations.rs:74`);
- consistent initialization is a bounded Newton (`ode_solver/state.rs:84-162` `set_consistent`,
  bounds in `problem.rs:15-41`), and it fails on TMDD from an inconsistent guess.

**Owner rulings.**

- **Fold.** A branch-continuity test guards each root. A root is accepted only when Newton from
  the predictor $z_{prev} + \frac{dz}{dx}(x - x_{prev})$ contracts from its first iteration. When
  the test fails, the stepper **rejects the step** and shrinks it. The solve is refused by name only
  when the step reaches its floor. The spike showed why: past a fold, elimination under BDF moved to
  the lower branch ($z = -2.0055$) and reported `solved`. Neither the pivot nor the root jump
  separates that run from ordinary ones.
- **Pivot floor.** The relative $g_z$ pivot floor is a **declared runtime policy** with a default.
  At a pivot of 1e-8, with the sensitivities out of the error test, the spike returned a gradient
  90% wrong and raised no error. So a run below the floor is refused by name, with the state and the
  time. The refusal is never left to the integrator.
- **Second order** uses the coupled Newton matrix of the augmented system. The block-diagonal
  matrix failed on Robertson under both routes.

**Approximation.** None beyond the integrator's tolerance. The elimination is exact to Newton's
convergence.

**Derivative orders.** Measured against Radau IIA and closed forms:

- **Value and first order:** forward sensitivities of the reduced ODE, with $z_p$ by chord passes.
  Under BDF the gradient error is at most 3e-8 at rtol 1e-8, and it reaches the reference's
  resolution at 1e-10.
- **Second order:** augmented jets. On the linear closed form the Hessian error falls with the
  tolerance to 1.8e-9. On Robertson and TMDD it lies below the reference resolution.
- **Third and fourth order** were not measured in the spike. Slice 1 runs them (five chord passes
  are exact through order 4) and tests them in `dae_index1.rs`.

**Law and information target.** The endpoints' ordinary likelihoods, on outputs that may read $z$.
The information target is unchanged from `generic_ode`. $z$ is a function of the states and
parameters, so the plan's information operators apply as they stand.

**Typed refusals.**

- higher index;
- a structurally singular $g_z$;
- a numerically singular $g_z$ below the declared floor;
- an inconsistent declared start where Newton fails, never projected silently;
- a fold, at the step floor;
- paths the slice does not reach: the checkpointed adjoint, kernel programs and lanes, the
  closed-form and matrix-exponential backends, occasions and resets that need a fresh consistent
  $z$, and model-triggered events whose condition reads $z$.

**Memory and runtime bounds.** Route (a) costs, per right-hand side, one dense LU on $n_z$
unknowns and `CHORD_STEPS` chord passes on a carrier of width $d$. The integrator carries $n_x$
states and $n_x n_p$ sensitivities, against $(n_x + n_z)$ and $(n_x + n_z) n_p$ for a mass matrix.
At second order the state is $n_x (1 + n_p + n_p (n_p + 1) / 2)$. Every spike run took under 1 s,
except the stiff step-budget exhaustions (tsit45 on Robertson, about 9 s) and route (b) ESDIRK34 at
rtol 1e-10. The 396-run sweep took about 2 minutes in release.

**Fixtures.** The spike's problems are built in `crates/mantra-engine/examples/differential_dae_spike.rs`:

- `linear` (closed form);
- log-rate Robertson;
- quasi-equilibrium TMDD;
- the near-singular family;
- the fold.

Their oracle is `crates/mantra-reference/src/dae.rs`. The slice turns them into package fixtures.

**Verdict: go, by route (a).** Measured reasons:

- Under BDF it solved every problem at every tolerance and at orders 0 to 2, apart from the
  block-diagonal second-order runs that fail under both routes.
- It is the only route that runs under tsit45.
- It keeps first-order accuracy to a pivot near 1e-6, one to two decades below where the mass
  matrix fails.
- Every algebraic rule in the SBML Test Suite that can be read is an affine conservation law (104
  of 125).

## PDE: bounded 1D reaction-diffusion

**Slice 1, as built** (`docs/differential-pde.md`, `mantra-model`'s `spatial_fields.rs`).

- **Runs.** `scientific_model.spatial_fields`, one field, lowered first in compilation to the
  model's one `generic_ode` on the declared uniform cell-centred mesh (2 to 512 cells), with
  zero-flux, Dirichlet or Robin ends, a reaction that may read time and the cell coordinate, and a
  sensor table of points and regions read by one endpoint through a declared selector record
  value. A linear field runs on the matrix exponential, within 1e-9 of the integrator. `mantra
  spatial-refinement` is the refinement check below (`mantra.spatial-refinement/v1alpha1`).
  `inspect-model` lists the mesh and the sensors' weights; authoring has `add_spatial_field` and
  `remove_spatial_field`.
- **Evidence.** `crates/mantra-engine/tests/spatial_fields.rs`: second order against the Fourier
  series; a Dirichlet parabola and its derivative in $\log D$ (worst error 9.2e-5); a manufactured
  Michaelis-Menten solution reading the coordinate and time; the Robin steady state; conservation
  to 1e-12; sensor dispatch bitwise equal to one-sensor packages; the refinement bound within 0.8 to
  1.2 times the actual error; a population Laplace evaluation the same bits at 1, 2 and 8 threads.
  By hand on `validation/differential_classes/slices/pde/tissue.*.json`, a fit of simulated records
  returned D 0.047 (0.05), K 0.184 (0.2), H 0.314 (0.3).
- **Refused by name.** As listed under "Typed refusals" below, with these differences: any dose into
  the field (no region-dosed field yet); a boundary value that reads the state or time; a
  `record_coordinate` sensor; model events; a time-to-event endpoint on a field; a second field, a
  field beside a component, a field in a composition child or in a v1alpha3/v1alpha4 package; and
  every read with no record (a window integral, the checkpointed adjoint, structural
  identifiability, the factored dynamics) of a sensor-table endpoint. Explicit steppers are not
  refused under a field; their step bound still grows as $N^2$.
- **Departures from the ruling below.** The sensor table has one `output` that an ordinary endpoint
  observes, not `field_point` and `field_average` endpoint kinds. The initial field is `uniform` or
  a polynomial in $x / L$, cell-averaged exactly, not one value per cell. Third and fourth order and
  the checkpointed adjoint were not tested on a field; the adjoint refuses a sensor endpoint.
- **Decided without the owner.** The field's `id` is both its component and the state its reaction
  reads. The reaction is evaluated at the cell centre. Boundary values read parameters only. The
  selector may be omitted only with one sensor; codes are integers. The refinement check solves the
  typical subject, uses the $N$ and $4N$ pair, defaults the fraction to 0.1, reads only Gaussian
  residual laws on the prediction's scale, and is a command, not a fit option.

**Supported subclass.** $u_t = D u_{xx} + R(u, p) + S(x, t)$ on a fixed domain $[0, L]$, where:

- the domain is one-dimensional;
- the mesh is uniform and cell-centred;
- the diffusivity is free of state, time and position;
- the reaction is local in the field's own value;
- each boundary is zero flux, Dirichlet or Robin.

**Grammar change (built; see above).** A spatial-field entry names the component it lowers into. It
declares:

- the domain with a length unit;
- **the cell count, in the package** (owner ruling). The mesh is part of the law being fitted, so
  it is hashed with the package and is never a runtime policy;
- the diffusivity, the reaction and the initial field (the exact cell average of a declared
  profile, or one value per cell);
- the boundaries.

The lowering emits **typed constants** for the mesh coefficients, never a parameter $L$ (owner
ruling). The spike had to write $D N^2 / L^2$ through a declared parameter, because no literal
carries a unit, and that made $L$ a chart coordinate every analysis had to drop.

**Sensors (owner ruling).** The package declares a **sensor table** of positions or regions. One
`field_point` or `field_average` endpoint covers them all, and each record selects its sensor by a
declared record value (`record_value`, `docs/model-ir.md`). So K sensors share one residual law,
and experimental design can search positions without rewriting the package. Today each endpoint
owns its residual parameters, so K positions would need K endpoints.

**Integration point.** The ordinary `generic_ode` paths, with no engine change. The compiler proves
a linear-reaction field affine and runs it on the matrix exponential. Otherwise the integrator
runs it. The plan carries the lowering's provenance (cell count, geometry, the cell index of each
state) for `inspect-model` and the model map.

**Approximation.** The mesh. Every observation operator converges at second order against the
series oracles; an aligned average shows exactly 2.0 at every doubling. The time error is
separate: at the default rtol 1e-8 it is over a thousand times below the spatial error at 64
cells. The mesh, not the solver tolerance, sets the distance to the PDE.

**Refinement check (owner ruling).** A separate, declared analysis request, never a compile-time
default:

- recompile at $N$, $2N$ and $4N$;
- at every record, take a Richardson bound on the spatial error from the $N$ and $4N$ pair;
- pass only where that bound is below a declared fraction of the record's residual SD;
- report the change in the objective and in the information.

It uses three meshes because point observations alternate in order with their position in the
cell. A two-mesh check at a point can report any order from -1.7 to 4.7.

**Derivative orders.** Measured:

- value;
- forward first order in every fixed coordinate: against central differences, to about 3e-9 under
  BDF; against the PDE's closed-form derivatives, at second order in space;
- first and second order in $\eta$ on $D$, to 2.0e-9 and 3.4e-8.

Third and fourth order and the checkpointed adjoint are the ordinary `generic_ode` paths, but they
were not run on a field. The slice must test them before claiming them. The second-order state is
$N (1 + P + P (P + 1) / 2)$ wide, so the Laplace path needs a cell bound.

**Law and information target.** The endpoint's ordinary likelihood on a declared linear
observation operator. The information is $J^\top S^{-1} J$ of the records in the plan's chart, so
`mantra-design`'s population information applies unchanged. The operator must report an exact null
and never ridge it (#106). Two structural nulls appeared:

- the midpoint sensor under a symmetric initial field;
- the whole-domain average under zero flux with linear decay.

**Typed refusals.**

- more than one dimension; a non-uniform or moving mesh; a domain length that is not a held
  constant; fewer than 2 cells; more cells than the declared bound;
- advection or any first-derivative term; a diffusivity that reads the state, time or position; a
  reaction that reads another field or a non-local integral;
- a boundary that reads the state or other cells; a time-varying Dirichlet or Robin exterior until
  its derivative contract is written;
- a dose into a field that declares no region;
- a point outside the domain, an empty or out-of-domain average, or a field read other than by a
  declared operator;
- explicit steppers under a field. Their step bound grows as $N^2$, and tsit45 spent its budget at
  128 cells.

**Memory and runtime bounds.** Package size and compile time are linear in $N$: about 1.07 kB and
0.7 ms per cell. Median value solves under dense BDF take 15 ms at 128 cells and 320 ms at 512.
First order takes 69 ms and 1.44 s. The matrix exponential's first-order path takes 5.1 s at 256
cells.

**The sparse linear solver** kept $N^3$ doubles per solve in the spike. It reached 2.87 GB after
20 solves at 256 cells, against 46 MB dense, and it was never faster than dense on this problem.
The cause was in how diffsol detects the Jacobian's pattern: it probes the Jacobian-vector product
with a NaN in one state at a time, MANTRA's tape refuses a non-finite tangent, every probe came
back NaN in every row, and the detected pattern was the full $N^2$ square, factored dense. **Fixed
in the same batch:** each probe is answered from the component's structural Jacobian pattern
(`docs/execution-contract.md`, "The sparse linear solver"), so a lowered field is factored over its
tridiagonal pattern (`a_lowered_pde_is_factored_over_its_tridiagonal_pattern`). After the fix,
sparse is faster than dense on a tridiagonal 1D field from about 128 cells.

**Fixtures.** `validation/differential_classes/fixtures/pde/` holds four generated 16-cell
packages (zero flux with linear decay, Dirichlet, Robin with Michaelis-Menten, the manufactured
source) and an events document. The released binary runs `inspect-model` and `simulate` on them.
The generator is the `lowering` module of `differential_pde_spike.rs`, and the oracle is
`crates/mantra-reference/src/pde.rs`.

**Verdict: go, for the bounded slice.** Measured reasons:

- the lowered package compiles, simulates and differentiates with no engine change;
- convergence is second order against independent series;
- the amount is conserved to 4.4e-16 under BDF;
- the design ranking is identical from 16 cells up.

## DDE: constant lags

**Slice 1, as built** (`docs/differential-dde.md`, `crates/mantra-engine/src/ode/delay_driver.rs`).

- **Runs.** The `delayed` leaf and a per-state `history` (`value` or `series`), solved by the
  method of steps over `bdf` and `tsit45` at value and first order, parameter lags included, with
  the jump correction; `simulate` and every first-order consumer. `inspect-model` reports
  `components[0].delays`.
- **Evidence.** `ode/delay_driver/tests.rs` and `crates/mantra-fit/tests/delay_differential_fit.rs`
  (numbers in `validation/differential_classes/slices/dde_handoff.md`): values against the closed
  form through two boluses at rtol 1e-10 (tsit45 8.2e-11, bdf 2.7e-9) and against the RK4 oracle on
  the nonlinear feedback and two-lag problems; first order in two coefficients and the lag against
  central differences, worst 2.9e-9 under tsit45 and 6.4e-7 under bdf, and 1.02 off in
  $\partial y / \partial \tau$ with the jump correction removed; the store bounded over a thousand
  lags; `FixedEffectsLikelihood` at first order, assembled from production parts and minimized by
  `lbfgs`, recovering every parameter, the lag included, with the same bits at 1, 2 and 8 threads.
- **Slice 2, at the owner's ruling ("build DDE second order now").** Second order and above
  (`delay_driver/carried.rs`) carry the delayed read as its Taylor series in the lag's movement,
  with time jets computed from the dynamics at every node and midpoint and the series stopped at
  the highest power the carrier's shape keeps; a moving discontinuity is corrected by a flow
  forward on the left dynamics and back on the right. `mantra fit` fits a DDE at the default
  `rtr`: `LaplaceContinuous` (its gradient reads third order, `rtr`'s implicit-function Hessian
  fourth) and `FixedEffectsLikelihood`. Evidence: the closed form through fourth order (tsit45
  within 9.4e-14), the jump correction withheld leaves the Hessian off by $a^2 = 0.64$, central
  differences of the first-order gradient on `delayed_inhibition`, the Laplace gradient against
  differences of the objective, and a recovery fit of 32 subjects with a random effect on K
  (converged, the objective below the truth's, every fixed effect within 2.5%, the variance 16%
  high), bitwise at 1 and 8 threads; numbers in `docs/differential-dde.md`.
- **Refused by name.** As listed under "Typed refusals" below. Slice 1 also refused every marginal
  fitter (`FixedEffectsLikelihood` reads the second-order pass); slice 2 removed that refusal.
  From second order up, also: two discontinuities meeting with a parameter moving them
  differently, a dose or reset on a moving breakpoint, a smooth covariate series in the dynamics
  and the occasion drive. Also refused: `auto` at value and first order, `esdirk34`, `rodas4`
  and the jet steppers; the sparse linear solver; `sensitivity_error_control = excluded`; an
  equilibrated start; occasion-aware passes; window integrals; model-event crossings and
  time-to-event records; a covariate series, clock switch or deferred dose that changes the
  dynamics partway through a subject; algebraic variables or `process_noise` in the same component.
- **Departures from the ruling below.** The cubic store with a step cap was measured first, as
  ruled, and not kept: at a cap of a tenth of the lag its error does not follow the tolerance under
  `tsit45`, and a cap fine enough to follow it takes 3 to 46 times the quintic store's steps. The
  quintic store is the production store.
- **Decided without the owner.** `history` is a component-level map keyed by state; a `series` is
  declared at offsets from the state start, a `step` series right-continuous. A lag parameter's
  domain must exclude zero. `KINK_BAND = 1e-9` relative to $\max(1, |t|)$, applied only where the
  right-hand side jumps through a lag with a nonzero tangent. `BREAKPOINT_MERGE = 1e-12`, and a
  delayed read that close to a node is read at the node. Where two lags' breakpoints meet, each
  lag's share of the jump is corrected separately. The implicit stepper's Jacobian is a
  directional difference of the augmented right-hand side, steering Newton only. The store keeps
  one longest lag behind, twice that with a parameter lag.

**Supported subclass.** $x'(t) = f(x(t), x(t - \tau_1), \dots, x(t - \tau_m), p)$ with each lag a
positive literal or a parameter on a positive chart, and an explicit history $\phi$ for each delayed
state.

**Grammar change (built; see above).**

- **A `delayed` expression leaf** `{state, lag}`. It is legal only in `generic_ode` derivatives;
  every other site refuses it by name.
- **A required per-state `history`.** It is a function of time, differentiated for $\phi'$, or a
  typed time-value series. Series knots are breakpoint sources of their interpolation's order, and
  $x(t_0) \ne \phi(t_0)$ is an order-0 source.

**Integration point.** A method-of-steps drive on BDF and tsit45 over diffsol 0.16.2:

- **Stops.** The drive arms a stop at most $\tau_{\min}$ past each segment start. diffsol has no
  maximum step (`ode_solver/problem.rs:98-130`).
- **Restarts.** It restarts at every bolus, reset and propagated breakpoint, to a fixed depth. A
  restart moves the public `OdeSolverProblem::t0` (`problem.rs:172`) and builds a solver from the
  same problem. A stop without a restart is not enough: `set_stop_time` lands on the stop and
  continues without one (`bdf.rs:694-731`), and the stepper carries the left-hand state across.
- **The history store.** It is the drive's own, because diffsol's `HermiteInterpolator` cannot grow
  one step at a time, is cubic and has no left or right limits (`ode_solver/checkpointing.rs:16-143`).
  Each node stores $(t, y, f)$. $f$ is re-evaluated at the accepted point, never BDF's `state.dy`,
  which is a backward difference (`bdf.rs:1476-1477`).
- **The first step after a restart.** It is the drive's own. diffsol's estimate
  (`state.rs:801-863`) is near 1e-18 where $y$ crosses zero, and BDF then fails with
  `StepSizeTooSmall` (`bdf.rs:558-562`).

**Owner rulings.**

- **History.** First try a **cubic history with a step cap** well below $\tau_{\min}$. The quintic
  store is the fallback. The spike measured the cubic store without a cap: tsit45 stalled near
  5.7e-5 whatever the tolerance. The quintic store, which adds the stepper's dense-output midpoint,
  followed the tolerance to 1.7e-13. The capped cubic was not measured, so the slice must show it
  converges before keeping it.
- **Derivative orders.** Value and first order are in slice 1, parameter lags included, with the
  jump correction. Second order was refused by name in slice 1; slice 2 carries every order up to
  four (see "Slice 2" above).
- **Moving discontinuity.** When a parameter lag puts a propagated discontinuity of an order-0
  source within a **fixed band** of a record's time, the record's derivative is refused by name.
  The value is still returned. At such a record the one-sided derivatives in $\tau$ differ by the
  sensitivity jump (0.8 in the spike's fixture), so the derivative does not exist.
- **Fixed constants.** The breakpoint depth (5) and the restart first-step floor (1e-3 of the last
  step that did not end on a stop) are **fixed constants**, not declared tolerances.

**Approximation.** The stepper's tolerance, the history's interpolation, and breakpoints tracked to
depth 5. With the quintic store, the interpolation error stays within 3.5 times the node error.

**Derivative orders.** First order is a forward augmented system. It reads delayed sensitivities
from the same store, reads the lag tangent $x'(t - \tau)$ as $f$ evaluated from the store, and
applies the jump correction $\Delta s = (f^- - f^+)\,\partial\tau/\partial p$ at $t_j + \tau$ for
every order-0 source $t_j$. Without that correction, $\partial y / \partial \tau$ is wrong by 0.72
to 1.04 on the spike's fixtures, including the ordinary case of a zero history with a dose at
$t_0$. With it, every first-order error at tolerance 1e-10 lies between 1e-12 and 2e-8 on the
linear, feedback and two-lag problems.

Second order would need about three times the stored state, a $3\tau_{\max}$ lookback and a second
family of jump corrections. Every consumer that reads second-order sensitivities therefore refuses
a delayed plan by name. That reaches simulation, VPCs and first-order-gradient fits, but no
objective that reads a second order. (The spike's estimate. Slice 2 built second order and above
differently: time jets computed from the dynamics, with no stored second-order history; see
"Slice 2" above.)

**Law and information target.** The endpoints' ordinary likelihoods. An information operator that
needs only first-order sensitivities applies; one that needs second order refuses a delayed plan.

**Typed refusals.**

- a state-dependent, vanishing or distributed delay (point to transit compartments for the last);
- a neutral delay;
- a delay DAE;
- a delayed read outside `generic_ode` derivatives;
- a model-triggered event or state-dependent dose whose time depends on $p$ and whose jump reaches a
  lag;
- second-order consumers;
- the derivative at a moving kink, within the fixed band;
- back ends not tested with a lag: esdirk34, rodas4, the jet steppers, kernel programs, the JIT,
  the checkpointed adjoint and `affine_split`.

**Memory and runtime bounds.**

- **Per node.** $8(1 + 4w)$ bytes for the quintic store and $8(1 + 2w)$ for the cubic one, with
  $w = n(1 + n_p)$.
- **Nodes per unit time at 1e-8.** 7 to 9 under tsit45 and 32 to 46 under BDF, never fewer than
  $1/\tau_{\min}$.
- **Trimming.** Trimmed to its lookback ($\tau_{\max}$, or $2\tau_{\max}$ with a parameter lag),
  the largest store measured is 45 KB. Untrimmed it grows with the horizon.
- **Restarts.** Building a solver takes under 1 µs. A restart's real cost is the warm-up: 2 to 3
  steps under tsit45 and 25 to 40 under BDF.

**Fixtures.** The spike's fixtures are built in `differential_dde_spike.rs`:

- $y' = -y(t - 1)$;
- the linear problem with a bolus or a start jump;
- a nonlinear delayed feedback model;
- a two-lag problem.

Their oracles are in `crates/mantra-reference/src/dde.rs`: the exact method-of-steps closed form,
and a breakpoint-aligned RK4 with Richardson control.

**Verdict: go, with first order.** Measured reasons:

- with the quintic store and restarts, both steppers converge to the closed form (1.4e-11 at
  tolerance 1e-10 under tsit45);
- restarts hold a bolus's propagated breakpoints (4.6e-5 to 1.2e-9 at 1e-6 under tsit45);
- first-order derivatives agree with the oracles once the jump correction is applied.

## SDE: affine drift with constant diffusion

**Slice 1, as built** (`docs/differential-sde.md`, `mantra-model`'s `process_noise.rs`,
`mantra-engine`'s `sde_kalman.rs` and `sde_simulation.rs`).

- **Runs.** `generic_ode.process_noise` (drivers, diffusion, `ito` or `stratonovich`); every
  endpoint of such a plan compiles to the subject-level `kalman_innovation` family. Euler-Maruyama
  simulation on keyed virtual Brownian trees (`mantra simulate --sde-step H [--sde-refinement L]`);
  the exact Kalman law, read by `LaplaceContinuous` at every derivative order; both information
  routes (`--sde-information-route`); `process_noise_confounding` on every single-level fit.
- **Evidence.** `crates/mantra-engine/tests/sde_kalman.rs` (18 tests): the law's value, gradient
  and Hessian against the joint-Gaussian oracle to a worst relative distance of 5.6e-15 (OU) and
  1.8e-13 (oral PK with a dose), and more than 5% off it with the process noise dropped; both
  information routes against each other and the oracle; orders three and four against differences;
  zero diffusion equal to independent `additive_normal` records to 1e-13; Van Loan by sub-step and
  doubling to 1e-12 where one block fails; Euler-Maruyama's strong order 1.067 on additive noise;
  the exact linear law in distribution over 800 replicates; insertion and thread invariance
  (`just stochastic-invariance-smoke`). `crates/mantra-fit/tests/sde_kalman_fit.rs`: 40 simulated
  subjects fitted by `lbfgs`, converging near the truth, with a confounding report of correlation
  -0.62 and condition number 156.
- **Refused by name.** Scoring outside the exact class (recorded codes; no EKF, no particle
  filter); censored, aggregate and zero-variance records under the law; the record-by-record
  readers (population diagnostics, the first-order laws, the factored joint pass, first-order
  lanes, the expected-curvature closure, the EM M-step's per-record families); simulation on a
  sample grid or with supplied draws, segmentation, posterior samples, uncertainty reports or
  support distributions; occasion, group and FREM plans, mixtures, model events, clocks,
  time-reading dynamics or diffusion, observed lags, residual-effect bindings, transit inputs,
  equilibration, resets, records before the state start and series covariates in the simulator;
  processed values, a composition child, an `omega` or `sigma` leaf in a diffusion entry, and
  algebraic variables or a delayed read in the same component, at compile.
- **Built at the merge.** The fitters' metric: the law declares `ExactSubjectLaw`
  expected-information support, so `rtr` reads the law's exact conditional Fisher information for
  the fixed block and the linearized marginal law at each subject's mode for the Omega and residual
  blocks, with no simulation (`docs/differential-sde.md`, "The fitters' metric"; `rtr` and `lbfgs`
  reach the same optimum to 2e-7 in the estimates). `inspect-model` shows the drivers, the
  diffusion entries, what they read and the scoring law or its refusal codes
  (`crates/mantra-cli/tests/process_noise_inspect_cli.rs`); `rename` classifies the drivers and the
  diffusion's state-keyed rows. Authoring has `add_process_noise` and `remove_process_noise`
  (through `mantra model apply`; `show` prints the declaration as JSON).
- **Not built** (#457). Exact transition sampling (deferred by the owner); the uncertainty's cross
  blocks (the reduced block-diagonal information carries no correlation between
  process noise and measurement noise; the confounding report states that correlation).
- **Decided without the owner.** Zero diffusion at a subject's parameters is simulated as the
  deterministic prediction and named in the provenance. Measurement draws are keyed per record, so
  inserting a record moves no other record's noise. Path nodes are the grid and the dose-action
  times; a record between nodes is read by a branch step that never feeds back. The grid and the
  information route are runtime policy, and a policy without a grid is refused, never given a
  default step; the engine's own eta-block information always uses the sensitivity filter. The
  confounding report is computed at each subject's conditional mode over $[fixed; residual]$,
  summed, and a fit is never lost to it.

**Supported subclass.** $dX = f(X, p)\,dt + G(p)\,dW$ in the Ito sense, where:

- the drift is proved affine in the state (`crates/mantra-model/src/affine_state.rs`; failures are
  named by `NotAffineReason`, `:36`);
- the diffusion is proved free of state and time;
- the observations are linear in the state with `additive_normal` residuals.

**Stratonovich (owner ruling).** A package that declares Stratonovich is accepted only where the
diffusion is proved constant. There the two calculi give the same process. Elsewhere it is refused
by name.

**Grammar change (built; see above).** `generic_ode` gains `process_noise`: named Wiener drivers and a
diffusion matrix of typed expressions. Each entry's unit is the state unit over the square root of
the time unit.

**Integration point.**

- **Simulation.** Euler-Maruyama on **keyed Brownian-tree streams**. Each base-grid cell of each
  driver is one `KeyedRng` (`crates/mantra-engine/src/rng.rs:37`), keyed by (seed, replicate,
  subject, driver, cell). Bridge draws refine the cell, so $W(t)$ depends only on $t$. The base
  grid and the solver level are recorded runtime policy.
- **Scoring.** The **exact Kalman innovation likelihood**:
  - the transition and its affine offset come from `expm_generic`
    (`crates/mantra-engine/src/matrix_exponential.rs:143`), which is generic over `DualNumber`;
  - the process covariance is Van Loan's block on a sub-step $\tau = dt / 2^s$ with
    $\lVert A \rVert_\infty \tau \le 1/2$, followed by $s$ doublings.

  A single block exponential over the gap is not used. It holds $e^{-A\,dt}$, and it gave errors
  from 2.7e-3 to non-finite variances once $k_a\,dt \ge 36$.

**Approximation.**

- **Simulation.** Euler-Maruyama has strong order 1 on this class, because with additive noise it
  coincides with Milstein. Its weak order is 1. At zero diffusion it is deterministic Euler, bit
  for bit, and it never stands in for the ODE solution.
- **Scoring.** Exact. Exact transition sampling (owner ruling) is **deferred**.

**Derivative orders.** The Kalman law runs through `ForwardValue`, `SecondOrderDual` and
`HigherOrderDual` unchanged. In the spike, against the joint-Gaussian oracle, the value and Hessian
agree to 7.3e-13 and 5.9e-13 and the gradient to 1.1e-12, scaled. Third derivatives agree with differences of the
Hessian. The spike did not measure the fourth order; slice 1 tests the third and fourth against
differences.

**Law (owner rulings).** The law is **subject-level**, like `hidden_markov_likelihood`. The
records of a subject are one multivariate normal and are not conditionally independent.

- Its **innovations are the per-record terms**, $-\ln p(y_k \mid y_1, \dots, y_{k-1})$. They feed
  the objective decomposition (#225) and the per-record readers. This is a sequential
  factorization, not conditional independence, and a reader not taught it refuses it by name.
- At zero diffusion the law reduces to today's independent `additive_normal` records (2.3e-14
  relative in the spike).

**Information target (owner ruling).** The exact Fisher information of the subject's records:

- **By default**, the **sensitivity filter** (the Cavanaugh-Shumway recursion).
- **As a declared alternative**, the joint-covariance form, $J^\top S^{-1} J + \frac12
  \mathrm{tr}(S^{-1} \partial S\, S^{-1} \partial S)$. It costs $O(\text{records}^2)$ per subject.

Tests hold the two equal (slice 1, `sde_kalman.rs`). The spike prototyped neither on the
production side. It showed only that the observed information is exact and that its Monte Carlo
mean matches the oracle's Fisher information.

**Identifiability (owner ruling).** **Every SDE fit reports** the confounding of process and
measurement noise by name. Under sparse sampling only their sum is informed. Per subject, their
correlation reaches -0.998 at a gap of $8/\theta$, where the condition number is 1.4e8, and it
reaches -0.93 at a sparse PK design. Information adds across subjects, but the correlation does
not improve.

**Typed refusals** (exact scoring; simulation may still run where noted):

- a drift not proved affine (simulation still runs);
- state-dependent diffusion (simulation still runs, at strong order 1/2);
- time-dependent diffusion, or diffusion read from a smooth covariate;
- Stratonovich with diffusion not proved constant;
- jumps (refused for simulation too);
- an endpoint that is not linear in the state, or a residual other than `additive_normal`;
- model-triggered events or state-dependent dosing on an SDE state;
- correlated residuals across endpoints.

EKF and particle filters are out of scope.

**Reproducibility.** Inserting an observation changed none of 51,400 grid states or 1,800
observation states. A naive stream per driver changed 96% of grid states and 78% of observation
states. Thread count changed no replicate. Changing the solver level keeps the same Brownian path.

**Memory and runtime bounds.** Scoring costs under 1 ms per subject through the second order and
2 to 4 ms at the third, for 4 to 24 records. Each sub-step adds $s$ extra $n \times n$ products per
gap. Simulation costs one SHA-256 per cell and driver, one per node below the prefix depth, and
about 28 for an off-grid observation.

**Fixtures.** The spike's processes are built in `differential_sde_spike.rs`:

- OU and GBM;
- the `two_compartment_iv_bolus` fixture's drift with two drivers;
- oral one-compartment PK with process noise.

The oracle is `crates/mantra-reference/src/sde.rs`.

**pharmsol.** pharmsol (v0.31.0, GPL-3.0) was read, not executed. It scores SDEs with a particle
filter, with no exact linear case, no derivatives and no invariance under observation insertion.
No code was taken from it.

**Verdict: go, for the affine constant-diffusion class.** Measured reasons:

- the simulation is reproducible to the bit across threads, insertions and levels;
- the Kalman law is exact against an independent oracle through the third order;
- the class's two defects, the single Van Loan block and the noise confounding, have named remedies.
