# Model-triggered events (issue #194)

MANTRA can only act at times that are in the supplied event records, plus two kinds of moving
instant the model already computes: a dose's lag (issue #99) and a clock switch (issue #303). A
**model event rule** adds a third source. The model declares *when* something follows something
else, and the engine generates the event at a time it computes from the parameters, with exact
timing derivatives, in a declared total order, with a trace of what it generated.

A rule is part of the model package (`scientific_model.model_events`); the supplied event document
is never changed and a generated event is never given a source row. Packages without the field have
the same bytes and the same semantic hash as before.

```json
{
  "id": "rescue",
  "trigger": {"kind": "state_start"},
  "events": [{
    "delay": {"source": "individual", "id": "TRES_i"},
    "unit": {"symbol": "h"},
    "action": {"kind": "dose", "administration": "iv",
               "amount": {"source": "literal", "value": 5.0}}
  }]
}
```

`mantra model add-model-event MODEL --rule TEXT` authors a rule from its text form (issue #396,
`docs/model-authoring.md`): the same rule is

```sh
mantra model add-model-event model.json --rule '{id = rescue, trigger = state_start(),
  events = [{delay = individual(id = TRES_i), unit = {symbol = h},
             action = dose(administration = iv, amount = 5.0)}]}'
```

and `mantra model show` prints every rule in that form. `remove-model-event` removes one that no
other rule's trigger names; `add-model-event-register ID --initial X` and
`remove-model-event-register` declare a rule register.

## Grammar

| field | meaning |
| --- | --- |
| `id` | the rule's name (no `::`); events are named by `(rule, ordinal)` |
| `trigger` | `state_start`; `record` (a #303 anchor: a dose, marker, reset, infusion start or end, with `select` of `first`, `{index: n}` counted from 1, or `each`); `event` (`rule`, `ordinal`: an event of an *earlier* rule); or `threshold` (below) |
| `events[]` | an ordered list. `delay` is a literal or an individual parameter in `unit`; `action` is a `dose`, a `reset` or a `breakpoint`; `repeat {count, interval}` expands at compile time to `count` events at `delay + k * interval` |
| `priority` | an integer (default 0) that orders two rules at one time |
| `lifecycle` | `per_anchor` (the default: every matching record, every firing of the parent event) or `once` (only the first; with a guard, the first whose guard holds) |
| `guard` | optional (issue #326): `{any: [{all: [{cmp, lhs, rhs}, ...]}, ...]}`, read at each firing; a firing whose guard does not hold emits nothing |

A rule may only name an **earlier** rule as its trigger, which makes the causal order total and every
chain finite; a rule triggered by its own events is a cycle and is refused.

Actions:

- `dose {administration, amount, bioavailability?}`: an instantaneous dose into the compartment the
  component's route table says that administration lands in (the same `RouteTable::admit` decision a
  supplied dose faces). `amount` and `bioavailability` are literals or individual parameters.
- `reset {compartments}`: returns `all` or the named compartments to their declared starting amounts
  (issue #105), exactly as a supplied `reset` record does.
- `breakpoint`: a stop of the solver with no change to the state, a time at which the piecewise
  dynamics are reevaluated.
- `set {register, value}` (issue #326): sets a declared register to an expression of literals and
  registers. No stop, no change to the state.

A dose's `amount` and `bioavailability` may also be `{"source": "expression", "expression": ...}`
(issue #326): literals, parameters, registers and, where the event declares `state_read`, the
compartment amounts.

## Rule memory, guards and state reads (issue #326)

`scientific_model.model_event_registers` declares numbers the rules remember, `[{id, initial}]`.
A register is piecewise constant in time, `initial` at the state start, changed only by a rule's
`set` event, and carries no derivative. It is read through `{"op": "register", "id": ...}` by a
guard, a generated event's value, a `set` value, or a dose value (`dose_values` through an
individual parameter, which is then never cached: its value is the one in force at each dose). A
register read by the dynamics, an output, an endpoint, an initial state or a processed value, by a
delay, or by a threshold is refused by name, as is an undeclared one.

A `guard` is a disjunction of conjunctions of comparisons (`cmp` is `gt`, `ge` or `eq`). Each side
reads literals, parameters, registers and `{"op": "assessed", "endpoint": E}`: the endpoint's
prediction from the state as the firing's trigger leaves it. That state is the declared initial
state at the state start; the flow at a threshold crossing; at a record, the flow where no record at
its instant before it acts, and the state as the actions there leave it otherwise (a record between
two actions at one instant is refused); at a generated event, the state its jump leaves. A guard is
read just before the rule's first event at that firing, with the registers in force there. `eq`
compares literals and registers only. A comparison whose sides move with the parameters is decided
by its margin `(lhs - rhs) / max(|lhs|, |rhs|, 1)`: within the guard margin (default `1e-6`) of zero where flipping it would
change the guard's outcome, the decision is refused by name rather than made by rounding (decision
gate 1 of issue #326: runtime policy, `GenericOdeSolverPolicy::guard_margin`, `--guard-margin`,
recorded in run bundles). The trace lists every guarded firing with its
outcome and its smallest decisive margin (of the comparisons that alone would change the outcome).

A `set` or a `breakpoint` may be at its trigger's own instant (`delay` 0): it sits immediately after
the trigger in the total order, after the records before the trigger at that instant and before
those after it, so a visit recorded before a dose at one time changes the register that dose reads.
The total order is `(time, place, priority, rule position, ordinal, firing)`, where `place` is the
canonical position of the record at the root of an event's chain for an event at that record's
instant, before every record at the state start, and after every record elsewhere.

Decisions are made in time order by one decision pass per subject (`model_events_detect.rs`): each
round is a value-only solve of the plan as decided so far, which locates the next threshold crossing
or captures the state at the earliest undecided guard; every guard at that instant is then decided
in the total order. A subject costs one solve per crossing and per instant with guards, plus one. A
dose amount is positive (issue #99), so a held dose is one given with a bioavailability of 0.

A generated dose whose `amount` or `bioavailability` reads the compartment amounts declares which
state it reads, `state_read: at_trigger` (the state as its trigger leaves it, captured where the
solve applies the trigger: after a record's action, at a generated parent's moving instant, at a
crossing, or the initial state) or `before_application` (the state just before the dose at its own,
possibly moving, instant). It is evaluated in the derivative carrier inside the jump
(`Sides::cross`), so the dose's derivatives are exact at every order. `state_read` is required
exactly where a value reads the state, and refused elsewhere. An `at_trigger` value whose trigger is
a dose the model lags past its record, a `set` or an immediate breakpoint, is refused by name.

**Measured reads (simulation only).** `mantra simulate --guard-reads measured` makes a guard read
what an endpoint measures: the prediction with a residual draw. The draw is the one a caller
supplies at the guard's `(time, endpoint)`; else the subject's own record of that endpoint at that
instant, whose draw it shares (a measured simulation draws every record on its own
`residual_error/row/<row>` stream, a grid record on its `residual_error/grid/<row>`); else the
guard's own stream `model_event_guard/<rule>/<time>/<occurrence>`. A built-in normal-family error
without an observed lag only. `--supplied-draws` (`mantra.simulation-draws/v1alpha1`,
`mantra_engine::simulation_draws`) gives, per subject, the random effects to simulate at (every
effect or none) and residual draws at `(time, endpoint)`, `standardized` (an additive or proportional
error's standard normal) or `measured` (the value); a supplied draw replaces the output row's draw at
that `(time, endpoint)` too, so another simulator's draws are reproduced exactly. Supplied draws are
one realization (one replicate). Such a simulation's report records each subject's generated events
and guard decisions (`model_events`), and its bundle the request (`draws.json`). Evaluation and
fitting always read the prediction.

On a group-level plan a group's effects are constant over each member, so the decisions are made on
the member's one flow (issue #326, `a_group_effect_moves_the_guarded_regimen_as_the_subject_effect_does`).
On an occasion- or period-level plan the decision rounds solve the occasion-aware loop, and a guard
is decided under the effects in force at its record or instant
(`an_occasion_level_plan_decides_its_guards_on_the_occasion_aware_loop`); the occasion loops read
each dose value's registers at its record as the single-level ones do. A fit of a plan with a guard
reads the prediction ("Fits", under threshold triggers below).
`crates/mantra-engine/tests/model_events_guards.rs` holds a monitored regimen (hold above a limit,
resume at a stepped-down dose) against `mantra_reference::model_events::held_decay`, the margin
refusal, and each state read against its closed form.

## Threshold triggers (stage 4)

```json
{"id": "rescue",
 "trigger": {"kind": "threshold", "expression": {"op": "state", "id": "A"},
             "threshold": {"source": "literal", "value": 20.0}, "direction": "falling",
             "hysteresis": 0.0},
 "events": [{"delay": {"source": "literal", "value": 0.0}, "unit": {"symbol": "h"},
             "action": {"kind": "dose", "administration": "iv",
                        "amount": {"source": "literal", "value": 60.0}}}]}
```

The rule fires each time `expression` (any expression of the compartment amounts, the individual
parameters and constants; no clock) crosses `threshold` (a literal or an individual parameter) in
`direction`. A threshold's event may be **at the crossing itself** (delay 0), where every other
trigger's is strictly after it. The rules that follow its events are ordinary `event` triggers.

**The crossing is located on the flow, never sampled at a solver step** (issue #326).
`mantra_engine`'s `model_events_detect.rs` runs the subject's own value-only solve with a watcher
that is shown every accepted step together with the stepper's dense output inside it (diffsol's
`interpolate`, Rodas4's continuous extension). On each step it samples the signed function at both
ends and eight interior points, refines every turning point that faces the threshold by golden
section, and refines every sign change by an Illinois iteration on the dense output; so a pair of
crossings inside one step, which no pair of samples sees, is found on either side of the turning
point between them. Each firing becomes a runtime marker that the rule's events and every rule they
trigger follow, and the next crossing is found in a further solve on a trajectory that already
carries every earlier one: a subject with `c` crossings costs `c + 1` solves. The decision solves run
at `rtol` `1e-10` and `atol` `1e-13`, inside the solver's own tolerances.

**The timing derivative is exact at every order.** The solve stops at the located instant and there
finds the crossing's derivatives by the chord iteration `delta <- delta - (g(flow(x, delta)) - c) /
g'` in the algebra of the derivative carrier (`Sides::locate`, the iteration `processed.rs` uses for
a located extremum), each pass fixing one more order: this is the implicit function theorem
`dt*/dp = -(dg/dx . dx/dp) / (dg/dx . f)`, to every order, carrying every earlier crossing's and
event's timing through the state. The events that follow it are at its time plus their delay.
Validated to second order against closed forms for a falling and a rising crossing.

**Hysteresis and direction.** After a firing the rule is disarmed until the function has moved back
past the threshold by `hysteresis` (default 0), so a function that oscillates about the threshold
does not fire on every wiggle; `lifecycle: once` fires at the first crossing only. A rule that has
rearmed by the time of its own rescue dose fires again on the next crossing; one that never regains
the band never does.

**What is refused by name, and what the solve resolves.** A crossing whose rate times the subject's
span is within `1e-6` of the threshold's scale is tangential and refused; a function that jumps
across the threshold at a record (a dose raising the amount past it) crosses by discontinuity, not by
flow, and is refused with the record's source row (or as a generated event's); a turning point within
`1e-8` of the function's scale of the threshold, crossing it or not, is a touch and refused, since the
decision solve's own error (about `1e-9` of the state's scale) does not decide whether it crosses. A
crossing at which the function is within the same `1e-8` of the threshold at a supplied record's time
(`|rate| |t - t_record| <= 1e-8` of the threshold's scale) ties with that record: which comes first,
and so whether the record reads the event, is not decided, and it is refused by name with the record's
source row (issue #326: a crossing located a rounding after an observation had left a second-order
solve a segment of no length). What
is seen is what the integrator's dense output resolves at the decision tolerance; #194's uniform scan,
which missed two crossings within one of its cells and a crossing in the first cell after a jump, is
gone, and with it the `resolution` field (a package that declares one is refused as an unknown field).
A threshold on a group-level plan is located on each member's flow (issue #326,
`a_threshold_level_that_moves_with_a_group_effect_is_located_and_differentiated`). On an occasion-
or period-level plan it is located on the occasion-aware loop, each step read under the effects in
force where it starts, so a level that moves with an occasion's effect changes at the occasion's
first record (a change that puts the function across the threshold there is a jump, refused as
any other), and a crossing's chain reads the effects in force at the crossing
(`a_threshold_level_that_moves_with_an_occasion_effect_is_located_in_each_occasion`). A dose or
reset value that reads the state declares its `state_read` (above).

**Fits (issue #326).** `mantra fit` and `mantra uncertainty` fit a model with thresholds or guards
(any optimizer and objective, any latent structure): each evaluation decides the events on the trajectory at
its own point (every conditional-mode iterate included). A decision is piecewise constant in the
parameters and adds no derivative term; the timing derivatives of a located crossing are the ones
above. The objective is discontinuous where a decision changes (a crossing that appears at a peak, a
guard whose comparison flips), and the fit sees it as a step the model does not predict. An
evaluation whose decision falls in a refusal band (a tangential crossing, a touch, a jump across the
threshold, a guard margin within `1e-6`) fails by name: `rtr` refuses that trial with the reason in
its trace and shrinks its radius, and a fit started in one fails. The result's `model_events` states,
at the estimates and modes, the smallest crossing **transversality** (`|rate| * span / threshold
scale`, the quantity refused at or below `1e-6`) and the smallest decisive guard margin, over the
subjects and per subject. `validation/model_events` ("Recovery through decisions") is the evidence.
Generated events of a threshold are traced with their located time and `time_located: true`
(their derivatives are found inside the solve and are not listed).

## Condition triggers (issue #479)

A `condition` trigger fires each time a declared condition turns from false to true, and its event
gives compartments new amounts. These are the events of the systems biology formats
(`docs/exchange.md`), and they may be authored like any other rule:

```json
{
  "id": "top-up",
  "trigger": {
    "kind": "condition",
    "when": {"any": [{"all": [{"cmp": "ge", "lhs": {"op": "constant", "value": 2.0},
                               "rhs": {"op": "state", "id": "A"}}]}]},
    "initial_value": true,
    "persistent": true
  },
  "events": [{
    "delay": {"source": "literal", "value": 0.0},
    "unit": {"symbol": "h"},
    "state_read": "before_application",
    "action": {"kind": "assign", "targets": [{"compartment": "A", "value":
      {"op": "add", "args": [{"op": "state", "id": "A"}, {"op": "constant", "value": 5.0}]}}]}
  }]
}
```

| field | meaning |
| --- | --- |
| `when` | comparisons (`gt`, `ge`, `eq`) in the form a `guard` has: any clause, all of whose comparisons hold. They read the amounts, the parameters and the event time |
| `initial_value` | what the condition counts as before the state start. `false` makes a condition that holds there fire there |
| `persistent` | whether an event still waiting out its delay is given once its condition has turned false. `false` drops it |
| `precedence` | optional expression; of the events due at one instant, the largest is given first |
| `delay` | zero or more: a literal, an individual parameter or an expression, read where the rule fires |
| `assign` | the compartments and the amounts they take, all computed before any is given |
| `state_read` | `at_trigger` or `before_application`; required exactly where an amount given reads the state or the time |

A rule has one event. A model's rules are all triggered by conditions or none is. A condition rule
takes no `priority`, `lifecycle`, `guard` or `repeat`.

**Order.** At one instant the event with the largest precedence is given, then every condition is
read again, and so on until nothing is due. An event may so set off another rule, or itself, at the
same instant. Two events with no order between them are given only where the order cannot matter: both
orders are carried out, and the subject is refused by name unless they agree in value and in
derivatives. No order is drawn at random.

**A record at an event's time** reads the state after it. This differs from the other rules, whose
ties with a record are refused.

**Derivatives.** Crossings are found on the value-only solve and located again in the carrier's own
algebra when the solve reaches them, so an instant and what is given there are exact at every order.
What has no derivative, or only a one-sided one, is refused for the subject: a condition that is
touched and not crossed, an equality of moving quantities, a condition a dose or reset turns, and an
instant shared by events that move differently.

**Refused by name:** rules that set each other off without end; beside condition rules, any component
but a `generic_ode`, random effects above or below the subject level, registers (a compartment whose
rate is zero remembers a number), processed values, `dose_values`, algebraic variables, delayed
states and process noise; and in a rule's expressions a register, `assessed`, a processed value, a
record's data and an anchored clock.

`crates/mantra-engine/tests/condition_events.rs` holds values and derivatives to fourth order against
a truncated power series, and `crates/mantra-fit/tests/condition_events_fit.rs` a fit against the same
rescue written as a scheduled rule.

## Total order, ties and the horizon

This section is about every rule but a condition's, whose order is given above.


Generated events are ordered by the key `(time, priority, rule position, ordinal, firing)`. In words:

1. an earlier time first;
2. at one time a smaller `priority` first;
3. within a rule, events of one firing apply in declared order (`ordinal`), and the firings of a rule
   triggered more than once apply in trigger order;
4. equal-time identical doses are kept: two doses are two doses, never deduplicated.

What is **refused by name**, for the subject, rather than ordered by accident:

- two events of *different* rules at one time and one priority;
- a generated event at the time of **any supplied record** (an observation, a dose, a reset, a
  marker, a dose's computed infusion end or data-lagged administration), because whether that record
  sees the state before or after the event is not something the data or the model has said;
- a delay that evaluates to zero, a negative number or a non-finite value (an event is strictly after
  its trigger, except that a threshold's event may be at the crossing itself);
- two generated instants that coincide while moving differently with the parameters (the derivative
  there is one-sided);
- a generated instant at a moving clock switch, or at a dose whose lag the model supplies.

A generated event after the subject's last record is traced as `beyond_horizon`, counted, and applied
to nothing. A trigger with no matching occurrence (a rule that selects the third dose of a subject
with two) emits nothing for that subject.

## What is supported

- Rules execute on the `generic_ode` event loops and, where every rule's schedule is known before
  the solve, on six closed-form kernels themselves (issue #332): `one_compartment_linear`,
  `one_compartment_michaelis_menten`, `one_compartment_zero_order_elimination`,
  `matrix_exponential`, `mammillary_linear` dosed into central or into depots (a generated
  dose is split by the depots' fractions and enters a depot's release window as a supplied dose
  does) or into an absorption submodel, alone or beside depots (a generated dose joins the
  submodel's dose history, its moving instant carried by the lag, and a reset empties the history of
  the doses in flight), and `transit_absorption_linear` with a fixed integer stage count of at most 16, on its
  explicit stage chain (the ordinary kernel keeps a dose history, which has no state a rule acts
  on). A rule's reset of that kernel, or beside an absorption submodel, is of every compartment: one
  that names compartments is refused at compile, because the absorption stages or history cannot be
  partially reset. A rule's dose gives a submodel its amount alone: one whose amount or
  bioavailability the submodel declares itself, or whose rate, duration or lag the submodel reads
  from each dose's record, is refused at compile. Such a plan keeps its kernel and has no notice. Its triggers are
  `state_start`, `record` and `event`; its actions are all four; its values read parameters and
  registers. Every derivative order the kernel has carries a generated instant that moves; the
  zero-order clamp carries it exactly through `max` (every derivative past the depletion is zero).
  `crates/mantra-engine/tests/model_events_native.rs` holds each kernel to the `generic_ode` with
  the same rules where the lowering writes one, to itself given the events as supplied records, to
  written-out timing derivatives (the one-compartment and the zero-order kernels), the transit
  kernel to the stage chain written out as a `generic_ode` and, for a
  release window opened at a moving instant, to central differences. A generated reset during a
  release window is refused by name, as a supplied one is (issue #171).
- Any other closed-form model with rules is compiled as the `generic_ode` it solves by
  composition's lowering (#34, held to the closed forms as its oracle) and integrated; the plan
  reports compilation notice `lowered_for_model_events`, whose reason names the feature (issue #326,
  Stage 8; `crates/mantra-engine/tests/model_events_lowered.rs`, to `1e-8`). The choice is read from
  the model when it compiles, for the whole model, and never from a numerical failure. These keep a
  model lowered: a threshold trigger, a guard, a dose that reads the state; an occasion-, period- or
  group-level effect; `dose_values`; a declared covariate imputation; a cohort mixture, a `frem`
  section, a processed value, a hidden chain or a network; any read of the state, the event time, a
  clock, a marker or `model_event_reached`.
- What the lowering cannot write exactly stays refused by name where a rule needs the lowering:
  zero-order elimination's clamp and a dose split across depots under a threshold, a guard or a
  state read; absorption submodels (a dose kept as a history) under a rule that needs the lowering;
  transit dose values under any rule. Transit dosing (a `generic_ode`'s, and a `transit_absorption_linear` whose stage count is
  estimated, not an integer or above 16, or whose rules need the lowering) is refused with rules,
  and so is `iov_lumped` wherever the kernel is a `generic_ode`, authored or lowered to, which has
  no lumped loop (issue #183).
- `iov_lumped` on the six closed-form kernels (issue #332). Each occasion group's effects act while
  that group is in force, on the kernel's parameters and on the rules alike: an event's delay and
  dose values read the effects of the group that holds the record at the root of its chain (a
  `state_start` rule the first record's), the event is applied in the group in force where it falls
  and opens no occasion, and a reset returns to the baseline of that group. So a reset timed by a
  dose in occasion 1 may act in occasion 2, on occasion 2's baseline, at an instant that moves with
  occasion 1's effects. `model_events_native.rs` holds each kernel to itself given the events as
  records, every derivative order to central differences of the order below, and the score to the
  occasion-level plan on the `generic_ode` occasion loop.
- The lane passes, the recorded kernel programs (interpreted, compiled or on a device), the factored
  joint pass, the log-space rerun, the closed-form loops of an occasion- or period-level block and
  the decision gradient of a derived metric refuse or step aside for a plan with rules, so a native
  one takes the per-subject loop. Issue #332 closed with these decided: a threshold, guard or state read on a closed form stays
  on the integrator, whose trajectory decides it, and the batched paths keep stepping aside.
- Value and derivatives to order four (the subject solves' orders: first, second, joint third and
  fourth), exact at every order by the same flow composition a moving switch uses
  (`switch_jumps.rs`): a delay that depends on a model
  parameter moves the dose time, and the state's derivatives carry `k a exp(-k (t - tau)) tau'`,
  `k^2 a exp(-k (t - tau)) tau'^2 + k a exp(-k (t - tau)) tau''` and the rest of the series.
- A `generic_ode` proved affine in its state runs on the integrator, never the matrix exponential,
  while it has rules (`--generic-ode-backend` cannot force the exponential).

- Fitting: `mantra fit`, `mantra fit-pipeline` and `mantra uncertainty`. On a single-level plan
  with every catalog optimizer, marginal approximation (Laplace, AGQ, expected curvature) and
  population objective
  (the marginal integral, both first-order Gaussian laws, the prior-moment law, the iterative
  two-stage stage), the population searches, a population prior and the saddle audit (issue #326;
  `validation/model_events/objectives`, where each is judged by what it estimates; the first-order
  law's value with events matches an independent NumPy computation). The conditional first-order
  result names each subject whose decisions differ between its mode and eta = 0
  (`model_events.decision_differences`, decision gate 6); the first-order result states that its
  decisions are made at eta = 0. `natural-gradient`, `fisher` and `euclidean` end on their budgets
  as they do without events. On an occasion- or group-level plan, `rtr`, `bfgs` and `lbfgs`, and
  on a group or group-chain plan also `rbfgs`, each fitted to `rtr`'s objective within `1e-4` nats
  in `validation/model_events/structured`, and the population searches, which rank candidates by
  that objective. The other line searches run there too (issue #494) and are slow: `natural-gradient`
  was 4.1 nats above `rtr`'s objective after 600 iterations on the study's occasion plan. They end
  on their budgets and are reported as not converged.
  Of the stages that draw, sample or support the effects (issue #308), `importance-sampling`,
  `nuts`, `metropolis-gibbs` and `npag` read the likelihood's values and take events; `saem` and
  `importance-em` take them where every free structural parameter is mu-referenced; `variational` is
  refused, because it follows a derivative that leaves the jumps out (`docs/saem.md`, "Scope").
  `crates/mantra-fit/tests/model_event_stages.rs` holds them to a rescue dose written out.
  Line searches on group plans were refused until issue #331: a
  quasi-Newton first trial was the unscaled negative gradient, 245 chart units long at the group
  study's start, and a halved trial 31 units out was solved rather than refused and did not return
  in 7 minutes. That first step is now the gradient scaled to at most one chart unit, as
  `euclidean`'s is, and group `bfgs` fits in about the time `rtr` takes. The optimizer's gradient and Hessian are the subject solves' exact
  derivatives, timing derivatives included; `validation/model_events/` recovers a model-computed
  rescue time from a perturbed start. **The objective is discontinuous where a timing parameter
  crosses an observation time** (a dose just before an observation is in it, a dose just after is
  not), so a subject whose conditional mode sits there is at a discontinuity, not a stationary point;
  keep the observations away from the generated instants, and note that a tie in value is refused,
  not smoothed. An integrator fit is resolved only to the solver's tolerance.
  Which fits are verified is one table, `mantra_fit::model_events_support` (issue #326), read by
  every fit entry point: the library's direct fit (`fit_with_optimizer`), the first-order and
  iterative two-stage stages, the fit pipeline (every stage before any runs), `AnyFitConfig::resolve`
  and the CLI.

- Group-, occasion- and period-level random effects. The generated schedule is resolved with the
  effects in force at the record that triggers each chain (an event of a rule triggered by an earlier
  event reads its chain's root's occasion and period; a `state_start` rule the first record's), so a
  rescue dose that follows a dose in occasion 2 is timed by occasion 2's draw, and its derivatives
  join that occasion's coordinates (`an_occasion_effect_moves_each_occasions_generated_dose...`,
  `a_period_effect_moves_...`, `a_group_effect_moves_...`). An occasion boundary is the time of the record
  that triggers it, so a generated event at a boundary is a tie with a supplied record and is refused.
  A truncated derivative scope (block elimination, washout, lookahead; `DerivativeScope::Truncated`)
  carries events too (issue #326): a generated event's derivatives are formed with its root
  occasion's effects in the window's last block, and when the solve applies the event they move as
  far older as that occasion's block has moved (`switch_jumps::Frame`), so an event inside its
  root's window is exactly what the full scope gives
  (`a_truncated_window_carries_a_generated_event_rooted_in_an_earlier_occasion`). An event applied
  after its root occasion has left the window while it moves with that occasion's effects is
  refused by name (the composed treatment then falls back to the joint one for that subject), as
  is a model-placed dose, a spread or infusion input, a moving switch or a state-read value under
  a truncated scope. A structured plan is fitted with events
  by its structure's own `rtr` fitter (issue #326): every one (occasion, group, group chain, group
  with occasion) runs the full scope, and `validation/model_events/structured` judges each estimate
  against its own reported standard error (since issue #330 the report carries the random effects'
  variance).
  A fit's `model_events` summary is resolved at the estimates with every random effect at zero.

- The model's own dose values, spread doses and processed values (issue #326). A dose whose lag the
  model supplies (model-level or route-scoped `dose_values`) is administered at an instant the solve
  resolves: a generated event or a located crossing at that instant, or at a corner of a spread
  dose's (`lag_spread`) arrival window, is refused by name when the solve reaches the dose
  (`Jumps::defer_dose`, `defer_spread_dose`), and only data-placed instants are tied against before
  the solve. A `record` trigger on such a dose's `administration` fires at the dose's moving instant
  (the record's time plus the lag, evaluated under the record's occasion with its derivatives, as
  the solve applies the dose); a lag that reads the state or the event time is refused there. A
  generated jump inside a spread window reads the window's inputs in force. A processed value's
  window may hold generated jumps: a read on a jump that moves (its maximum, a crossing across it, a
  stretch it starts) carries the jump's instant (`processed::Snapshot::instant`). The same rule now
  holds for a supplied dose whose model lag moves its jump inside a window, which issue #317 read
  as data (found and fixed here, `a_processed_value_on_a_model_lagged_doses_jump_moves_with_it`).
  Still refused: a threshold expression, a delay or an event value that reads a processed value
  (the schedule is resolved before the solve makes it available), and a `reference` processed value
  beside rules. `crates/mantra-engine/tests/model_events_dose_values.rs` holds each case against
  closed forms, finite differences and the explicit table.

A population mixture runs beside rules (issue #512): a subject has a schedule in each class, resolved
at that class's values, and its marginal is the sum over the classes as it is without rules. The trace
and a result's `model_events` list a subject once for each class it can be in, with its
`mixture_class`, at its conditional mode in that class; a simulation draws the class first. The cells
of a FREM model's categorical covariates are such classes, and a recorded cell is the only one listed.
`crates/mantra-fit/tests/mixture_model_events.rs` holds the marginal, the trace, the simulation and a
fit to two ordinary models that declare no mixture.

Refused by name, each with its own test: transit dosing, `iov_lumped` on a
`generic_ode` kernel, an individual parameter that reads the event time, a value that reads the state without `state_read`,
and every command except
`simulate`, `evaluate-population`, `classify`, `diagnostics`, `information`, `fit`, `fit-pipeline`,
`uncertainty`, `model-events`, `vpc`, `outputs`, `metrics`, `explore` and `explore-sensitivity`
(`MODEL_EVENT_COMMANDS`), and the leaves of `mantra qsp` (`QSP_MODEL_EVENT_COMMANDS`, #479), whose
experiments are subjects of the same solve; `mantra reduce` refuses a plan with rules. `vpc` (issue #393) compares the replicates' own generated events and reads
no dose time of the design: an uncorrected check against `x: time`; `time_after_dose`, a dose-number
or after-dose selection, a correction and a derived-metric check are refused by name
(`docs/vpc.md`). The entry points that
solve segments without carrying a generated stop (the directional primitive, the decision probes)
refuse a plan with rules by name; the occasion-aware loops carry them (stage 3), and so does the
checkpointed adjoint, which opens a chunk at each generated instant and takes the transpose of the
forward passes' own jump there (issue #451, `docs/execution-contract.md`).

No NONMEM/FOCEI compatibility is claimed from MTIME-like behavior: a rule is a declared part of a
MANTRA model, evaluated by MANTRA's own flow composition, not a translation of any other tool's
event-handling.

## Execution

The generated schedule is a pure function of the plan, the subject's canonical events and the
parameters (`mantra_engine::model_events::resolve_schedule`). It is materialised before the solve, so
the same function drives execution, the trace and the tests. Each applied event is a stop in the
generic ODE loop's breakpoint queue and a jump (`GeneratedJump`: a dose, a reset or nothing) that
`Jumps::cross_due` carries the state, and every derivative order of it, across at the event's time.

Deviation from the issue text, which proposed extending `EventScheduler`: the `generic_ode` loops are
not driven by the scheduler (they iterate static lowered events plus a breakpoint queue, and
every moving instant already reaches them through `switch_jumps`), so this increment feeds that
queue from the schedule's total order. A closed-form kernel that runs its rules itself (above, issue
#332) is driven by the scheduler: the same schedule's applied doses and resets enter its heap at
their instants, moving ones with their derivatives, in the total order. A breakpoint and a `set`
change no state, so a closed form makes no stop for them; the trace lists them.

### Reading past the last record (issue #512)

Rules run to the subject's last record or to the last time an analysis reads, whichever is later. So
a metric's window or an output's schedule may end after the last observation, and the events due
before that end happen. A time that is read is no record: no event ties with it, an
observation-anchored rule does not fire at it, and the values at the records do not move. A read at
an event's own time has the two sides every boundary has: `before` is the trajectory the event has
not changed.

`mantra metrics` cuts its trajectory at every generated instant, as at a supplied dose, and lists
them in each metric's `certificate.discontinuities_considered`. They are the instants the solve that
answers the reads resolved (`trajectory::generated_instants`), and every read of a refinement ends at
the same time, so a crossing is the same in all of them. Still refused:

- a decision gradient: it holds the ends of each piece fixed, and these events move with the decision;
- `integral_to_infinity` beside a threshold, a guard or a condition, which can act at any time after
  the window. With rules of known times it is `tail_not_certified` where one is due after the window;
- the `periodic_convergence` burn-in: equal amounts at two cycle ends do not show that the rules'
  memory repeats. `fixed_cycles` runs.

`crates/mantra-engine/tests/model_events_native.rs` holds the metrics and both sides of every event
to the same model given the events as supplied doses and resets, on every kernel.

## The trace and the counts in results

A result of a run whose model declares rules carries `model_events` (issue #194): the counts of the
events the rules generated for each subject (emitted, applied, beyond the horizon, refused), resolved
at the result's own parameters (a fit result's `model`, else the package's values) and the
conditional modes it lists, with the objective's name and every refused subject kept in the
denominators with its reason. `mantra evaluate-population`, `diagnostics`, `information`, `fit` and
`uncertainty` write it. An information names the random effects its counts are at: zero or each
subject's conditional mode, as the information is, and zero for one that averages over draws, whose
events are each draw's own (issue #512). A
stochastic single-level `simulate` instead records what each subject's rules generated and decided in
each replicate (`model_events`, a list by replicate and subject; issue #399), since each replicate
draws its own random effects and so its own events: counts at one set of values would describe none
of them. `outputs`, `metrics`, `explore` and `explore-sensitivity` carry no counts either: each
reads the model at many values or at effects it declares (issue #512). The zero-eta template
`simulate` writes a bare array and carries neither (use `mantra
model-events`). The full trace is the command below.

`mantra model-events MODEL EVENTS [--random-effects FILE] [--output FILE]` writes
`mantra.model-event-trace/v1alpha1` (`schemas/model-event-trace.schema.json`): per subject, every
generated event in the total order with its time, its derivative with respect to each coordinate
(`time_gradient`), the kind and payload, the rule and ordinal, the trigger's identity (state start, a
source row, or a parent event), its rank, and its status (`applied` or `beyond_horizon`); per-subject
and population counts of emitted, applied and beyond-horizon events, and of refused subjects, which
stay in the denominators with the reason. It is resolved at the package's values with each subject's
random effects at zero unless `--random-effects` names them, or at a fit's estimates with `--fit` (the
trace then records the fit's digest, bundle and objective name).

## Evidence

`validation/model_events/` holds the fixtures and the report: generated events at fixed times
against the equivalent explicit event table (bitwise equal values), the ordering and tie cases, and
the timing derivatives against closed form and finite differences. The independent oracle is
`mantra_reference::model_events`, which shares only the declaration types.
