# Model composition (issue #34)

Model composition combines portable model packages:
- **in sequence**: solve one model and feed what it produces to the next, for example a population PK
  fit whose exposure drives a PD model;
- **simultaneously**: solve them as one coupled system.

Neither child package is rewritten. Only declared interfaces connect them.

Composition is **compile-time graph construction**, not one model executor calling another at run
time. The pieces are:
- a composition document, `mantra.model-composition/v1alpha2` (`v1alpha1` still read), which names child packages by
  semantic hash, namespaces them and links a declared output port to a declared input port;
- `mantra compose`, which flattens the document into an ordinary self-contained
  `mantra.model-package/v1alpha5` package with one `generic_ode` component, plus a provenance record,
  `mantra.composition-record/v1alpha2`.

Every existing algorithm then runs on the flattened package unchanged: simulation, `LaplaceContinuous`
and its exact derivatives, information, every fitter, geometry and the adapters. The package
compiler's own rejection of several structural components stays.

Sequential use is an **analysis artifact**, `mantra.composition-stage/v1alpha1`, never a change to
either child model.

## What connects two models

**Ports, declared by each child, and links, declared by the composition.** A child reaches another
only through these; never into its states or parameters.

- **An input port** names a covariate the model reads, with its unit
  (`"interface": {"inputs": [{"id": "CP_IN", "covariate": "CP", "unit": {"symbol": "mg/L"}}]}`).
  This answers the issue's own example. A PD model solved on its own reads concentration from the
  data: `CP` is an observed, time-varying covariate, and the model means exactly that standalone.
  Composed, a link replaces every read of `CP` with the PK model's concentration, so the same
  package now reads a signal the PK model computes.
- **An output port** is a named expression over the child's own states and parameters
  (`CP = central / V_i`, `EFFECT = E0 + Emax Ce / (EC50 + Ce)`). An endpoint may observe it, and a
  link may read it.
- **A link** runs from one output to one input:
  `{"from": {"child": "pk", "port": "CP"}, "to": {"child": "pd", "port": "CP_IN"}}`. The units must
  agree, or the link declares a constant conversion (`"scale": {"value": 1000, "unit": {"symbol": "ug/mg"}}`).
  A link may declare its conversion by units instead (issue #240):
  `"conversion": {"from": {"symbol": "mg{morphine}"}, "to": {"symbol": "nmol{morphine}"}}`. This is
  the factor the unit definitions in scope declare (a molar mass or a potency equivalence), and it
  flattens to a `conversion_factor` leaf. A literal `scale` cannot state a molar mass, and a link
  may not declare both.
  An input fed by two links, a port that does not exist and a unit mismatch are refused by name.
- **Units.** Every unit is a UCUM code, read by the unit engine (issue #71). Two units agree when
  they have the same dimension and scale, whatever their spelling: `mg/L` and `ug/mL` are one unit.
  - A linked output declares its unit, or the link is refused: a link is never left unchecked.
  - A scale is a conversion, so its value is checked against its unit. `1000 ug/mg` is exactly one,
    and the source's unit times `ug/mg` must be the input's. `1 ug/mg` and a bare `1000` are
    refused, and the error gives the factor the two units need.
  - Members of a shared parameter, and children that read one covariate from the data through
    their own ports, must agree on its unit.
  - The composition may carry `unit_definitions` (`docs/unit-definitions.md`). They are merged with
    every child's own, and one substance declared differently by two of them is refused by name.
    Every unit is read under the merged set, which the flattened package embeds.
  - Composed, the input port of a covariate still read from the data is compared with the unit
    the event document declares for that covariate or series. A value recorded in another unit is
    converted by the data binding, never by the model.
- **Namespaces.** Every id of a child takes its namespace in the flattened model (`pk.CL`,
  `pd.EC50`, `pd.Ce`). Two children that both say `F` have two parameters, unless the composition
  declares `shared_parameters`. A covariate that stays data keeps its bare name: it is a fact about
  the subject, read the same way by every child.
- **Doses.** Every `generic_ode` declares a route, so the composition names the child that receives
  the subject's doses (`"dosing": {"child": "pk"}`), and the others' routes are dropped and recorded.

`mantra compose COMPOSITION --child pk=pk.json --child pd=pd.json --output flat.json --record rec.json`
flattens a composition. `mantra compose-rebind-events` rewrites an event document's endpoints and
reset compartments to the flattened names.

## What processing is allowed

Three kinds, each with one home, and no callbacks:

- **A pointwise function of a signal is an output port** of the child that has the signal: an
  unbound concentration `fu * CP`, a log, an Emax. It is an expression, differentiated exactly.
- **A summary over a finite window is a processed node** (`mantra.model-composition/v1alpha2`,
  issue #317), below.
- **A summary reported after the fact is not part of the model**: a `mantra metrics` request
  (issue #64) on the flattened model, like any other.

### Processed nodes (issue #317)

```json
{"kind": "processed", "id": "AUC24", "from": {"child": "pk", "port": "CP"},
 "metric": {"kind": "integral"},
 "window": {"kind": "anchored", "anchor": {"kind": "dose", "basis": "administration"},
            "select": "first", "start_offset": 0, "end_offset": 24,
            "start_side": "after", "end_side": "before"},
 "availability": {"kind": "after_window", "before": {"kind": "value", "value": 0}},
 "unit": {"symbol": "mg.h/L"}}
```

A link reads it as `{"child": "processing", "port": "AUC24"}`. Flattened, it is a **processed
value** of the composite package (`processed_values`, `docs/model-ir.md`), carrying the source
output's expression, its unit and where it came from, so a flattened package composes again with the
value renamed under its namespace and its meaning intact.

- **The metric** is the `mantra metrics` vocabulary itself (`metric_contract::MetricKind`, shared
  with the report path): every kind is classified (`processed_values::metric_class`). A numeric one
  is a value: integral, time-weighted average, maximum, minimum and their times, value or slope at a
  time, first, `n`-th or last crossing, duration above or below a threshold, excess or deficit
  integral, the fraction of the window a condition holds, change or percent change from a
  reference, restricted event-free time, and counts. A count or a fraction of assessments has a
  value but no derivative a fit could use, and refuses one by name. An indicator, a censored event
  time, an episode list, a series, a probability of an observation and a rate-of-change extremum
  are refused by name. Every time inside a metric, and a time it reports, is relative to the
  window's start; a threshold is in the source's unit.
- **The window** is `literal` (`[start, end]` in event time), `anchored` (offsets from the `first`
  or `{index: n}` matching anchor, the #303 anchors: a dose by record time or administration
  instant, of one route or tag, an infusion's start or end, a reset, a marker, the state start),
  `anchor_interval` (from the selected anchor to the next one that matches: the interval after
  dose `n`), or `regimen_cycle` (cycle `k` of a declared regimen series, optionally certified by
  the #64 complete-state test at the cycle starts before it, failing by name). Both edges name the
  side of a discontinuity they sit on. `first` is the first matching record in canonical order,
  never a row position. `select: last` on an anchored or interval window is the **most recent**
  window: cut again at every matching anchor, the value is the latest closed window's (the latest
  dosing interval's AUC, trough or peak), held until the next closes; an integral reads the
  quadrature's change over that window. Rolling windows that overlap (a 24 h window after every
  dose of a 12 h regimen) have no one most recent window and are refused by name.
  A window cut at the administration instant of a dose whose lag the model supplies (`basis:
  administration` with a model `dose_values` lag) has an edge that moves with the parameters: the
  solve resolves it when it reaches the dose's record and carries its derivatives (below). An edge
  cut at an infusion's start or end where the model supplies dose values, or at a spread dose
  (`lag_spread`), is refused by name.
- **Availability.** `after_window`: the subject's realized metric, held from the instant the window
  closes (before every record at its end on its `before` side, after them on its `after` side).
  Before that it has no value: a read in the dynamics, a dose or an initial value is refused at
  compilation, and a read at a record before the close is refused per subject, unless the read is
  guarded by `has_processed` or the node declares the value read before (`before: {kind: value}`,
  which flattening writes as that guard). `reference`: the metric of the source alone under a
  declared regimen (each dose stated, or taken from a selected dose record of the subject), run for
  `fixed_cycles`, or for `maximum_cycles` with the complete-state certificate checked over the
  final cycle starts (a fixed count, so the value is one smooth function of the parameters), read in
  the final cycle; available from the state start. It is a model-based reference predictor, not a
  summary of the subject's future trajectory. A reference whose source depends, through the
  dynamics, on a processed value is a dependency cycle, refused by name.
- **Units.** Checked by the metric's output: an integral is the source's unit times a time, an
  average, extremum or value the source's, a duration or time a time, a slope the source's per
  time, a fraction or count `1`. Any time a unit implies must be the events' time unit in scale,
  checked where the model meets an event document, never converted.
- **The estimand** is the residual-free continuous prediction; a sampled schedule or a drawn
  observation is refused by name.

**How it is evaluated.** Inside each subject's own solve, at the solve's derivative order: an
integral-family metric reads a hidden quadrature compartment the plan integrates over the window;
every other metric is reduced by the same algorithm the report path uses, over branch solves from
the states the solve passes through, its located instants (a peak, a crossing) refined by Newton
steps and carried exactly through the flow in the derivative algebra (`Tangent` for the source's
time derivative). Ties, plateaus, tangential crossings and an extremum stationary on an edge have
no derivative and refuse one by name. A moving window edge `a(p) = tau(p) + offset` is stopped at
its value `a0`, and every read there is the state at `a0` flowed by `a - a0` (value zero, the
edge's derivatives) along the trajectory the window's interior continues, exact in the same
algebra: the integral is the quadrature flowed at both edges, a time inside the window moves with
its start, an extremum or a duration's stretch at an edge is read at the flowed state, and an
average or fraction divides by the moving length. A moving edge that falls on a record, a covariate
change or another moving instant has a one-sided derivative and is refused by name. Occasion, group and adjoint paths, and the matrix-exponential
backend, refuse a processed value by name. The evidence is section 6 of
[`validation/model_composition/`](../validation/model_composition/).

### The `v1alpha1` integral

`mantra.model-composition/v1alpha1` is read with its own meaning, unchanged: its
`{"kind": "integral", ...}` node adds the state `processing.AUC` with `d(AUC)/dt = CP`, starting at
zero, cumulative from the state start, so on repeated doses it keeps growing. Its unit is its
source's unit times a time, on the model's one time axis. `v1alpha2` has no cumulative integral and
refuses one by name; neither version is rewritten into the other.

## How the solver's step size sees an analytical PK child

The solver does not "reach out" to the PK model. An analytical child is first written as the ODE
system its closed form solves (`mantra lower-model`). The rewrite keeps the kernel's state names
(`central`, `depot`, `peripheral_k`) and its route table shape for shape, and it is refused by name
where it cannot be exact.

The rewrite keeps the kernel's units too. Its states are amounts in the unit its endpoints imply: a
concentration endpoint's unit times the central volume's, or an amount endpoint's own. Endpoints
that imply two units are refused. The unit check and the model/data boundary then read the time
unit from the rewritten derivatives, as they read it from the kernel's rates. The lowered PK states are then solved together with the PD states in one
adaptive solve. Its error norm is taken component by component (`rtol * |y_i| + atol`), so the
accepted step is the one the whole state allows. A fast PK phase, such as absorption right after a
dose, shortens the step for everything, and a slow PD state alone does not. Section 4 of the
evidence traces every accepted step: the coupled solve takes a few percent more steps than the PK
alone, and the step collapses at each dose and grows as the dose is absorbed and eliminated.

A large PK amount does not hide a small PD state. Each component is held to its own relative
tolerance until it nears `atol`. PK amounts rescaled down to a billionth of a milligram keep the
concentration within `2.3e-6` and the response at the solver's own `rtol` level under the default
tolerances. A state whose natural size is orders below `atol` is the one hazard. The remedy is the
state's units, `--generic-ode-atol`, or a tolerance of that state's own
(`--generic-ode-state-atol pk.central=1e-20`, runtime policy like every tolerance; a name that is not a state
of the solve is refused). Section 2 shows that hazard in a time-to-event fixture,
whose mode drives a prediction to `1e-15`.

What a lowered analytical child costs is the closed form's exactness, replaced by the ODE's error
at `rtol`; it is measured in section 2 (predictions within `1e-8` of the closed form at the
evidence's tolerances). The closed form is not kept beside the ODE even for a child no link
touches: one package has one component.

## How derivatives and the likelihood see the coupling

A flattened composition is one `generic_ode`: one right-hand side over the concatenated state, with
each link's signal written into the right-hand sides that read it. Its sensitivities at every
order — first, second and the higher orders the Laplace closure and the fitters use — are those of
that one system, so the PK-to-PD and PD-to-PK paths appear through the cross blocks of its
Jacobian. No derivative is pasted together from separately computed parts. The likelihood is the
sum over endpoints, each conditionally independent given the random effects (issue #46). The
`LaplaceContinuous` objective runs over the merged random-effect vector, whose Omega is
block-diagonal by child (below), unless a joint block declares otherwise.

An individual parameter that reads a linked signal reads a state once flattened, for example a
clearance that depends on an enzyme level. A parameter of a `generic_ode` that reads a state may
not feed its right-hand side, so the flattening writes its expression into the right-hand sides and
outputs that use it, and records that it did. One reached from a dose value, an initial state or a
likelihood is refused, since no state is in scope there.

The evidence is section 3 of [`validation/model_composition/`](../validation/model_composition/).
Every composition is equal to a monolith written by hand, with a gap of exactly zero in the
objective, the joint gradient and Hessian, and the optimum of a fit.

## Feedback, transitivity and longer chains

A link from PD back to PK is one more edge. When the signal it carries enters a right-hand side,
the cycle passes through a state and is **feedback**: solved as one coupled system, allowed, and
recorded (`feedback` in the record). An example is autoinduction, where clearance is proportional
to an enzyme the concentration induces. A cycle of links whose outputs read their inputs directly,
with no state between, is an **algebraic loop**; it would need a DAE solver, and it is refused,
naming the cycle.

Links compose transitively: an output that reads a linked input is resolved through that link, to
any depth. Nothing limits how many children a composition has. The evidence includes chains of
three and four children (PK, an effect compartment, an indirect response, a downstream marker),
each equal to its monolith.

## A frozen or simulation-only child: sequential modes

The issue asks whether one model of a composition can be treated as simulation-only, using a
solution it already defined in a previous fit. The answer is a sequential stage, an analysis
artifact (`mantra.composition-stage/v1alpha1`) that never changes either child. `mantra
compose-stage` builds it from the composition, its children, the events and the upstream child's
own fit (a `mantra fit` result on that child's data), and writes an ordinary package, a held-
parameter request (issue #199), an event document and a stage record. `mantra fit` then fits it
like any other model. `ppp_and_d`, `ppp` and `ipp` are sequential methods compared by Zhang, Beal
and Sheiner (2003; doi:10.1023/B:JOPA.0000012998.04442.1f); `ippse` is the IPPSE method of Lacroix,
Friberg and Karlsson (2012; doi:10.1007/s10928-012-9240-x); `simultaneous` fits both children at
once, and `replay` is MANTRA's own:

| mode | the upstream child | its random effects | its data | objective |
|---|---|---|---|---|
| `simultaneous` | estimated | estimated | used | the flattened composition |
| `ppp_and_d` | population parameters held at its fit | estimated, from both endpoints | used | the flattened composition, upstream population held |
| `ppp` | held | integrated over their held prior, informed by the downstream data | marked excluded, never dropped | the downstream endpoints |
| `ipp` | held | fixed at its fit's modes, carried as subject covariates (`ipp.*`) | excluded | the downstream endpoints, conditional on those modes |
| `ippse` | held | `eta = eta_hat + L z`, `L L^T` the inverse conditional Hessian at the mode, `z ~ N(0, I)` held at the identity | excluded | as `ipp`, with each mode's uncertainty integrated (Gaussian in the effects' chart) |
| `replay` | not in the model | — | not in the model | the downstream child alone, its input a linearly interpolated series of the upstream output at its fit's modes |

`replay` is the "solution space it has already defined" case taken literally: a stored trajectory,
constant with respect to the fit's coordinates. Its objective is conditional on that path and is not
comparable in value with the other modes', only its parameters are. Its record counts the doses and
the upstream observations it removed: its model has no route for the first and no endpoint for the
second. The series is evaluated just before each dose, so an output that jumps at a dose is carried
across the jump by one grid interval of interpolation. Its slope changes at every point, and the
solve stops at each one as it does at a dose: stepped across, the integrator's error there moved with
the parameters and stalled the trust region in about half the replay fits of the evidence's first
run.

A sequential stage is refused where the upstream child reads a downstream signal (feedback): its
own fit is not then the model the composition describes. A `replay` stage is refused where the composition
has a processing node: replay replaces the upstream child by a stored trajectory, so there is no
upstream solve for the node to reduce (issue #317).

**Clocks (issue #303).** One flattened `generic_ode` has one time axis, so every child that reads
`time` or an anchored clock reads the same event time. A clock names no model id at its top level and
is not namespaced; the data it reads stays the data's (a `marker` anchor keeps its series' bare name,
as a covariate does), and a reset anchor's named compartments are checked against the flattened model
when a subject resolves its clocks. A sequential stage keeps every record the upstream child may read
besides its own observations: the subjects' state starts, the anchors and series, in its re-reading of
the upstream fit and in each `replay` probe, whose grid starts at the subject's state start.
`validation/frem/longitudinal` is the evidence: its weight child reads its age as `time_since` the
`BIRTH` marker, composed with a PK child that reads no clock.

## Random effects of composed children: block-diagonal Omega

Each child brings its own random effects and their covariance. MANTRA executes one subject-level
block, and before issue #34 a fit estimated every covariance of that block. Merging two children's
blocks would therefore have estimated covariances between, say, a PK clearance effect and a PD
potency effect, which neither child declared. A fit of the composite would then mean something
different from fitting the children one after the other.

A block declares `structure: {"kind": "block_diagonal", "blocks": [...]}`
([`model-ir.md`](model-ir.md)). Its cross-group covariances are structural zeros. They are not
coordinates of the chart, the metric or the trust region, a fit writes them back as exactly `0.0`,
and an uncertainty report lists them as `fixed_zero` without a standard error. `mantra compose`
gives the flattened package one group per child's block. A composition that wants PK-PD correlation
declares a joint block, which merges those children's groups.

The evidence is section 1 of [`validation/model_composition/`](../validation/model_composition/):
- **The optimum.** Two disconnected subsystems fitted as one model with a block-diagonal Omega
  reach the optimum of the two separate fits under every production optimizer.
- **The control.** The same model without the structure estimates correlations the data do not
  have.

## Evidence

See [`validation/model_composition/`](../validation/model_composition/).
