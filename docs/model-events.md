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

## Grammar

| field | meaning |
| --- | --- |
| `id` | the rule's name (no `::`); events are named by `(rule, ordinal)` |
| `trigger` | `state_start`; `record` (a #303 anchor: a dose, marker, reset, infusion start or end, with `select` of `first`, `{index: n}` counted from 1, or `each`); or `event` (`rule`, `ordinal`: an event of an *earlier* rule) |
| `events[]` | an ordered list. `delay` is a literal or an individual parameter in `unit`; `action` is a `dose`, a `reset` or a `breakpoint`; `repeat {count, interval}` expands at compile time to `count` events at `delay + k * interval` |
| `priority` | an integer (default 0) that orders two rules at one time |
| `lifecycle` | `per_anchor` (the default: every matching record, every firing of the parent event) or `once` (only the first) |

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

## Total order, ties and the horizon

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
  its trigger);
- two generated instants that coincide while moving differently with the parameters (the derivative
  there is one-sided);
- a generated instant at a moving clock switch, or at a dose whose lag the model supplies.

A generated event after the subject's last record is traced as `beyond_horizon`, counted, and applied
to nothing. A trigger with no matching occurrence (a rule that selects the third dose of a subject
with two) emits nothing for that subject.

## What is supported

- `generic_ode` components only; every other kernel refuses a
  declared rule by name (`model_events_supported`).
- Value and derivatives to order four (the subject solves' orders: first, second, joint third and
  fourth), exact at every order by the same flow composition a moving switch uses
  (`switch_jumps.rs`): a delay that depends on a model
  parameter moves the dose time, and the state's derivatives carry `k a exp(-k (t - tau)) tau'`,
  `k^2 a exp(-k (t - tau)) tau'^2 + k a exp(-k (t - tau)) tau''` and the rest of the series.
- A `generic_ode` proved affine in its state runs on the integrator, never the matrix exponential,
  while it has rules (`--generic-ode-backend` cannot force the exponential).

- Fitting: `mantra fit` (`LaplaceContinuous` through the default `rtr` only) and `mantra
  uncertainty` on a single-level plan. The optimizer's gradient and Hessian are the subject solves'
  exact derivatives, timing derivatives included; `validation/model_events/` recovers a model-computed
  rescue time from a perturbed start. **The objective is discontinuous where a timing parameter
  crosses an observation time** (a dose just before an observation is in it, a dose just after is
  not), so a subject whose conditional mode sits there is at a discontinuity, not a stationary point;
  keep the observations away from the generated instants, and note that a tie in value is refused,
  not smoothed. An integrator fit is resolved only to the solver's tolerance.
  `AnyFitConfig::resolve` refuses every other optimizer, AGQ, the expected-curvature approximation,
  both first-order laws, the prior-moment law, a population search and a population prior by name
  (`validate_model_events_request`); `mantra fit-pipeline` and its stages, the iterative two-stage
  stage, screening and predictive checks are refused with every command outside the list below.

- Group-, occasion- and period-level random effects. The generated schedule is resolved with the
  effects in force at the record that triggers each chain (an event of a rule triggered by an earlier
  event reads its chain's root's occasion and period; a `state_start` rule the first record's), so a
  rescue dose that follows a dose in occasion 2 is timed by occasion 2's draw, and its derivatives
  join that occasion's coordinates (`an_occasion_effect_moves_each_occasions_generated_dose...`,
  `a_period_effect_moves_...`, `a_group_effect_moves_...`). An occasion boundary is the time of the record
  that triggers it, so a generated event at a boundary is a tie with a supplied record and is refused.
  Only the **full derivative scope** carries events: block elimination, washout and lookahead
  (`DerivativeScope::Truncated`) drop the sensitivities of a generated instant that moves with
  parameters outside their window and are refused by name. A structured plan is not fitted with events:
  `AnyFitConfig::resolve` refuses it by name.

Refused by name, each with its own test: transit dosing and `lag_spread`, `processed_values`,
model-level `dose_values`, `population_mixture`, `iov_lumped`, an individual parameter that reads the compartment state or the event time (a value
read from the state is not supported until the state-read context lands), and every command except
`simulate`, `evaluate-population`, `fit`, `uncertainty` and `model-events` (`MODEL_EVENT_COMMANDS`). The entry points that
solve segments without carrying a generated stop (the checkpointed adjoint, the directional primitive,
the decision probes, the occasion-aware loops) refuse a plan with rules by name.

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
queue from the schedule's total order. A closed-form kernel, when one is taught rules, will push the
same entries into the scheduler heap with the same key.

## The trace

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
