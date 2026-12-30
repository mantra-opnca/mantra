# Resets, steady-state dosing and dataset conventions: decision record (issue #459)

Status: **decided, 2026-12-27, and implemented** (issue #495; `docs/data-binding.md` "Resets",
"Steady-state doses" and "Dosing codes and convention sets", `docs/adppk-import.md`,
`docs/model-ir.md`). The owner's four rulings are at the end. Three things differ from the text below:

- A model lag that is a parameter refuses every reset after a dose, where decision 3 asks only for the
  resets inside it.
- Decision 6 puts `steady_state` on the dose record. It is a field of the `reset` event instead, and a
  steady-state row binds to two ordered records, the reset and the row's own dose, as `EVID = 4` does. A
  kernel that knew only doses would have dropped a field on one silently.
- A model event's `dose` action has no `steady_state`. A steady-state reset beside model-triggered
  events is refused by name, because whether it cancels what they have pending is not declared.

## What the sources say

Read on 2026-12-26. "Not stated" means the pages read do not say it, not that the tool leaves it
undefined.

| Convention | Source | What it states |
| --- | --- | --- |
| `EVID = 3` | [NONMEM `EVID`](https://nmhelp.tingjieguo.com/evid) | "The kinetic system is re-initialized": amounts to zero, each compartment's on/off status to its initial one |
| `EVID = 4` | the same | "The system is first reset, and then a dose is given." |
| `EVID = 3`, `4` | [rxode2 event types](https://nlmixr2.github.io/rxode2/articles/rxode2-event-types.html) | every compartment to its **initial value**; 4 then doses |
| time after a reset | [NONMEM `TIME`](https://nmhelp.tingjieguo.com/time.html) | on a reset or reset-and-dose record "the time may be any number", so it may go back |
| infusions in progress, pending `ADDL`, lagged doses at a reset | all of the above | **not stated** |
| `SS = 1` | [NONMEM `SS`](https://nmhelp.tingjieguo.com/ss.html) | amounts are replaced by the steady-state amounts; "infusions in progress or pending additional doses are cancelled" |
| `SS = 2` | the same | the steady-state amounts are **added** to what would have been there; "meaningful when kinetics are linear" |
| `SS = 3` | the same | `SS = 1`, with the existing state as the first guess of the solver |
| implied doses | [NONMEM steady-state doses](https://nmhelp.tingjieguo.com/ssdose.html) | the record's dose is "the last of a series of implied doses" at interval `II`; lag and bioavailability apply to each of them |
| constant infusion | the same | `AMT = 0`, `RATE > 0`, `II = 0`; the infusion ends at the record's time |
| `SS` with `ADDL` | the same, and rxode2 | the further doses are ordinary ones after the steady-state dose |
| `RATE = -1`, `-2` | [NONMEM `RATE`](https://nmhelp.tingjieguo.com/rate.html) | an infusion whose rate, or duration, the model gives |
| `CENS`, `LIMIT` | | no page read defines them; Monolix's and mrgsolve's documentation could not be read |

Two of these matter most. NONMEM's reset goes to **zero**, while rxode2's and MANTRA's go to the
**declared initial amounts**: they agree only where every initial amount is zero. And no source read
says what a reset does to an infusion, while MANTRA's own `reset` leaves it running.

## Decisions

### Resets

1. **`EVID = 3` binds to a canonical `reset` of every compartment** under a declared code. `EVID = 4`
   binds to two records from one row: the `reset`, then the dose, with explicit `order`. Both keep
   the row's lineage, as `ADDL`'s repeats do.
2. **A declared initial amount is a difference to state, not to hide.** The profile says which
   meaning the source had, `to: "declared_initial"` or `to: "zero"`. `zero` against a model with a
   nonzero initial amount is refused when the package is bound, because the model has no such reset.
3. **What is still running is refused, not guessed.** A bound reset that falls while an infusion is
   in force, before the last repeat of an earlier `ADDL`, or inside a lag is refused by name with
   its rows. An analyst who knows the source's meaning writes it in the data: an infusion that
   ended at the reset is one of a shorter duration, and cancelled repeats are not listed.
4. **Time does not go back.** MANTRA has one event time per subject, and clocks, occasions and
   series covariates read it. A row whose time decreases after a reset is refused, and the refusal
   names the two ways out: a time column that increases, or a separate subject identifier per
   period where the periods share no random effect.
5. **Data resets and model-event resets stay separate records.** Two supplied state actions at one
   time need a declared `order`. A generated event at the time of any supplied record is refused by
   name today (`docs/model-events.md`, "Total order, ties and the horizon"), and that stays: neither
   the data nor the model has said which comes first. The choice between the two forms is one of
   meaning. A reset the protocol imposed is data. A reset the model predicts is a rule.

### Steady state

6. **One semantic core: the periodic state.** For a regimen (dose, interval `tau`, optional infusion
   duration, lag and bioavailability), the state just before a dose is the fixed point
   `x* = P(x*)`, where `P` advances one interval with one dose of the regimen in it. The canonical
   dose record would gain `steady_state: {interval, mode}`, and a model event's `dose` action the
   same field. Both lower to this one core.
7. **The state at the record is a point of the cycle.** With a lag shorter than `tau` the record's
   own dose has not arrived, so the state is the cycle at `tau - lag` after the previous arrival.
   Doses of an infusion longer than `tau` overlap, and those still running continue after the record.
8. **`mode: "replace"` first.** It sets every compartment and ends what earlier doses left pending or
   running, as `SS = 1` does. `mode: "add"` is defined only for a linear system, where it is
   superposition, and is refused elsewhere. `SS = 3` is a solver hint and maps to `replace`, named
   in the binding report.
9. **A constant infusion is not a limit of doses.** `AMT = 0`, `RATE > 0`, `II = 0` is the
   equilibrium under a constant input. It is the existing `equilibrate` start's root, taken with an
   inflow.
10. **Computation follows the kernel.** On a linear system, `x* = (I - Phi)^-1 b` with `Phi` the
    interval's exponential and `b` the effect of one dose, which the closed-form kernels and the
    matrix exponential give at every derivative order. On a nonlinear `generic_ode`, a Newton solve of
    `x - P(x) = 0` with the certificate the root equilibration already reports. A system with no
    periodic state (a singular `I - Phi`, zero-order elimination slower than the dosing rate, a
    solve with no certificate) is refused by name.
11. **Derivatives come from the implicit function theorem**, to the order the objective needs, never
    from differentiating iterations: `(I - P_x) dx* = P_theta`. A path that cannot carry them to that
    order refuses the record.
12. **What varies inside the implied history is refused.** The implied doses have no covariates,
    occasions or clock readings of their own. A covariate, clock or `time` the dynamics read, or an
    occasion effect with a boundary at the record, makes the periodic state undefined unless the
    request declares that the values at the record hold for the whole history.

### Dataset conventions

13. **Conventions are named and versioned, and they expand.** A request may name a set such as
    `nonmem-codes/v1`. Binding replaces it with the ordinary declarations it stands for, which the
    resolved profile and report show in full. A named set is never the default.
14. **Recognition only suggests.** A refusal that sees `-99` in a time or covariate column, or a
    negative `RATE`, prints the declaration that would accept it. It never applies it.
15. **What goes in the first set:** the event codes 0 to 4, `.` and blank as missing, and
    `RATE = -1, -2` where the model declares the dose's rate or duration.
    **What stays out:** zero or half the limit standing for a value below it. Such a value cannot be
    told from a measurement, so it needs a declared limit and a rule on another column. `CENS` and
    `LIMIT` also stay out until their definitions are read from a source.

## What is accepted, conditional and refused

| Input | Under these decisions | Today |
| --- | --- | --- |
| `EVID = 3`, nothing running | accepted under a declared code and `to` | accepted so |
| `EVID = 4`, nothing running | accepted as two ordered records | accepted so |
| a reset during an infusion, an unfinished `ADDL` or a lag | refused by name | refused |
| a supplied reset and a generated event at one time | refused by name | refused |
| time going back after a reset | refused by name | refused |
| `SS = 1` with a bolus or an infusion | accepted | accepted under a declared code |
| `SS = 2` | conditional: linear systems | accepted so |
| `SS = 3` | accepted as `SS = 1`, named | accepted so |
| constant infusion (`II = 0`) | conditional: an equilibrium with a certificate | accepted so |
| `SS` with `ADDL` | accepted: the repeats are ordinary doses | accepted so |
| `SS` where a covariate, clock or occasion varies | conditional: a declared hold | accepted so (`history: held_at_record`) |
| `-99` and similar codes | conditional: a declared token or a named set | accepted so; no published set names `-99` |
| `RATE = -1`, `-2` | conditional: the model declares the rate or duration | accepted so by the generic binding; the ADPPK import refuses it |
| zero or half the limit for a value below it | refused as a convention | refused |

## Reference cases

One compartment with first-order elimination and a half-life of 12 h, so an interval of 12 h halves
the amount. Doses are 100 mg. An implementation is held to these.

| Case | By hand | Amount (mg) |
| --- | --- | --- |
| `SS = 1`, `II = 12`, bolus: just after the record | `100 / (1 - 1/2)` | 200 |
| the same, at the end of the interval | `200 / 2` | 100 |
| `SS = 2` where 40 mg would have remained | `40 + 200` | 240 |
| `SS = 1`, lag of 3 h: at the record | `200 x 2^(-9/12)` | 118.921 |
| the same, just after the dose arrives | the cycle's peak | 200 |
| `SS = 1`, 25 mg/h for 4 h, `II = 12`: end of the infusion | `(25/k)(1 - 2^(-1/3)) / (1 - 1/2)` | 178.576 |
| the same, at the record (the infusion's start) | `178.576 x 2^(-8/12)` | 112.496 |
| constant infusion of 25 mg/h | `25 / k` | 432.809 |
| `EVID = 4` with 60 mg left | `0 + 100` | 100 |
| the canonical `reset` at 2 h into that 4 h infusion, at 4 h | `(25/k)(1 - 2^(-1/6))` | 47.220 |

`k = ln 2 / 12` per hour. The last row is MANTRA's present meaning, in which the infusion continues.
Under the other meaning the amount would be zero, which is why decision 3 refuses to choose.

## Rulings (owner, 2026-12-27)

1. **A reset during an infusion** (decision 3): refused by name, as is one before the last repeat of
   an `ADDL` or inside a lag.
2. **`SS = 2`** (decision 8): accepted on linear systems only, and refused by name elsewhere.
3. **The first implementation:** `EVID` 3 and 4 with `SS = 1` on the linear kernels, the matrix
   exponential and nonlinear `generic_ode`, the last by the certified Newton solve of decision 10.
4. **Named convention sets** (decision 13): only after that implementation. None is ever a default.
