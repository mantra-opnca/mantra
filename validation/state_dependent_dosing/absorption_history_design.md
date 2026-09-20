# Design note: state-dependent dosing for absorption-history kernels (issue #99, Part B)

**Status: approved and implemented (see the decisions at the end).** The sections below are the design as
reviewed; the evidence is in [`README.md`](README.md) and the tests in
`crates/mantra-engine/tests/state_dependent_dosing_absorption.rs`. Scope: `mammillary_linear` with `absorption` dosing and
`transit_absorption_linear`, the two kernels that `dose_values` and event-scoped `State` reads still reject
because their state is a superposed dose *history*, not compartments. This note defines what is readable,
how per-dose values are stored, how reset interacts, the derivative contract, and the oracle and test plan.

## 0. What exists today (verified in the code)

- `mammillary_linear` `absorption` (`crates/mantra-engine/src/mammillary.rs:108-165`): a
  `DoseHistory{time, amount, rate, duration, lag, bioavailability: Option<f64>}` entry stores only
  *event-supplied* data as `f64`. Every `Individual`/`Literal` source is one shared per-subject value read
  through a fresh `SourceCursor` per dose per observation. Only central is computed from the history
  (`projector[0][0]`); the `initial_state` baseline lives in `state.compartments`. No pruning.
- `transit_absorption_linear` (`transit_absorption.rs`): a `(time, amount)` history with one shared `F`,
  `ktr` and `N` (`TransitShape::Fixed(any positive f64)` or `Parameter`, both through the Γ machinery). It
  does not use `EventScheduler`; the event's lag is baked in by static lowering. Pruning at `32.23/μ_min` and
  the 50 most recent doses.
- `dose_values` is rejected for both ("own absorption model"). Addressable compartment names are `central` and
  `peripheral_1..P` only; absorption stages are not addressable.

## 1. Addressable amounts

Readable through `State{id}` in event-scoped parameters. **Readable is not resettable**:
`CompiledComponent::compartment_names()` (the `initial_state` and `reset` authority) is unchanged; a second
authority, `state_read_names()`, adds the stage names. Naming a stage in `initial_state` or `reset` stays an
explicit error. The existing test `declared_compartment_names_agree_with_the_compiled_kernel` extends to both
authorities.

Per dose: `Δ = amount·F` (F applied once), start `s = t_dose + lag`, `e = t − s`. A dose contributes to a stage
read at `t` iff `e ≥ 0`. A same-time earlier dose with zero lag is visible (`order`/`source_row` sequence
them). A dose still in its lag (`e < 0`) is **not visible**, exactly like a lagged dose in the depot kernels,
which enters at nominal + lag. Stage amounts add over doses.

| Model | Names | One dose at `e ≥ 0` |
|---|---|---|
| `first_order` | `absorption` | `Δ·e^{-ka·e}` |
| `zero_order` | `absorption` | `Δ·(1 − e/dur)` for `e < dur`, else 0 (`dur = amount/rate` if rate-parameterized) |
| `parallel` (K pathways) | `absorption_1..K`, declared order | first-order path k: `Δφ_k·e^{-ka_k·e_k}`; zero-order path k: `Δφ_k·(1−e_k/dur_k)⁺`; `e_k = t − t_dose − lag_k` |
| `k0ka` | `absorption_zero`, `absorption_first` | zero: `Δf0·(1−e/dur)⁺`; first: `Δ(1−f0)` for `e ≤ dur` (mass committed, not yet decaying), then `Δ(1−f0)·e^{-ka(e−dur)}` |
| `k0ka_star` | same names | as `k0ka` with `ka = f0/((1−f0)·dur)` |
| transit, integer literal `N` | `transit_1..transit_N` | `Δ·e^{-x}·x^{j−1}/(j−1)!`, `x = ktr·(t − t_dose)` (no lag); the sum over j is `Δ·Q(N, x)`, `Q` the regularized upper incomplete gamma |
| transit, continuous `N` (`Parameter`, or non-integer `Fixed`) | none | no per-stage amounts exist; see decision 1 |

Every model also exposes the aggregate `unabsorbed`, the sum of its stage names (derived, not stored).
Disposition names `central` and `peripheral_k` at read time `t` equal the propagated baseline plus
`Σ_dose Σ_j P_j[:,0]·I_j(dose, t)`, the same function that produces predictions, extended from row 0 to all
rows (new: today only row 0 is computed). A read therefore can never disagree with an observation of the same
compartment.

## 2. Per-dose resolved values

Replace `DoseHistory` (event `f64` plus a shared cursor) with `ResolvedDose<T>`, built **once at the dose's
nominal time** and never re-resolved: `time` (data), `amount`, `bioavailability`, `lag` (per pathway for
`parallel`), `rate`/`duration`, and `fractions: Vec<T>` (pathway `φ_k`, `f0`), each a `T: DualNumber`. Sources
resolve as:

- event → the recorded constant;
- literal → a constant;
- individual, **not** event-scoped → the seeded shared value (bit-identical to today);
- individual, **event-scoped** → evaluated at the nominal time from the pre-dose amounts of section 1.

The absorption model's own `DoseValueSource` fields are the sources; top-level `dose_values` stays rejected for
`mammillary_linear` `absorption`, whose model declares every slot. For `transit_absorption_linear`,
`bioavailability: SemanticId` may name an event-scoped parameter, and top-level `dose_values.amount` and
`.lag` are allowed because transit declares neither (`rate`, `duration` and `bioavailability` stay rejected
there: the model owns or does not have them).

Pathway fractions must sum to 1 **per dose**, checked at resolve time with today's tolerance of 1e-9
(`FR2 = 1 − FR1` works transitively). Domain checks (F ∈ (0,1], φ ∈ (0,1), dur/rate > 0, lag ≥ 0) move to
resolve time with the same messages. A new `dose_events::resolve_history_entry` returns the resolved slot
values without the scheduler's lag shift and queue (the lag is part of the response here, not a delayed
event); the scheduler only orders records (`Slot::Deferred`). `resolves_doses_at_execution()` becomes true for
these kernels when any absorption source or fraction is event-scoped. Reading the pre-dose amounts costs
O(history) per dose, O(n²) in total, which is acceptable next to the O(history) per observation already paid.

## 3. Reset

- **Full reset** (empty list): unchanged. Clears every earlier entry, *including* ones still in their lag,
  and reseeds the baseline; later reads see the baseline only. (The depot kernels let a lagged dose survive a
  reset; the absorption kernels already discard it and `docs/model-ir.md` says so. The documented behavior is
  kept.)
- **Partial reset, mammillary absorption**: today resets only the baseline-carried vector and leaves the
  history in `central`. Because reads come from the same function as predictions, reads stay consistent with
  that. It is arguably not a state-consistent partial reset; see decision 2.
- **Partial reset, transit**: still rejected. A stage name in a reset stays an unknown-compartment error.

## 4. Derivative contract

Everything stays generic over `T`; per-dose values carry sensitivities, including through the chain
"earlier doses → state read → later dose's F / lag / amount / fractions". Supported: value, first order
(joint), second (eta-only and joint), higher (third and fourth, HVP direction column), the styles these
kernels already support. Lag as `T` gives the timing derivative through `positive_elapsed`. Still rejected
with path-named errors: the directional/JVP path and the checkpointed adjoint (both generic_ode-only);
occasion effects and `iov_lumped` (neither kernel is an occasion kernel).

The closed forms branch on primal values at `e = dur` (the end of a zero-order phase, which for `k0ka` is
also where the first-order phase starts). A state-dependent `dur` moves that kink. Value and first derivative stay continuous; the second derivative is
affected only at exact coincidence. Documented, and tested at a non-coincident point plus one coincidence
check at value and first order.

**Suspected pre-existing accuracy issue, unverified.** Transit pruning (`32.23/μ_min` and 50 doses) is exact
for disposition-limited decay but not when `ktr < μ_min`: the unabsorbed transit mass decays at `ktr`, not
`μ`, so a pruned dose can still hold mass (e.g. `ktr = 0.1·μ_min`, `N = 3`: at the cutoff the
unabsorbed fraction is `Q(3, 3.22) ≈ 0.38` of the dose, and the central amount it still feeds is of order 2%
of the dose, against the kernel's stated pruning error of 1e-14). Part B would either read the unpruned history for state reads, or test and
bound it. I will measure it against the matrix-exponential oracle first and, if real, ask whether to file it
(after searching existing issues).

## 5. Independent-oracle plan

- **Primary**: the existing RK4 harness (`state_dependent_dosing_kernels.rs`: `rk4`, `drive`) over the explicit
  stage chain, with dose events hand-applied by test code that evaluates the F/lag/amount function on the RK4
  state. It shares no code with the engine's scheduler or closed forms. Chains: `first_order`
  depot → central; `zero_order` constant infusion into central for `dur`; `parallel` the sum of the two;
  `k0ka` an infusion `Δf0/dur` for `dur` plus a depot with `ka` gated to 0 until `s + dur` holding `Δ(1−f0)`
  (which also yields the stage amounts directly); `k0ka_star` the same with the derived `ka`; peripherals as
  ODE states.
- **Secondary** (linear, constant sources): `mantra-reference::ode::expm` chain and the production
  `matrix_exponential` kernel; extend `mantra-reference::transit_absorption_matrix_exponential` to return the
  full state vector (stage amounts, central, peripherals) for integer `N`.
- **Continuous `N`** (only if decision 1 is option B): `transit_absorption_quadrature` for the survival
  `1 − ∫γ`.
- **Derivatives**: central finite differences per eta and per fixed effect (log coordinate) at first order; FD
  of the gradient for second order; joint block against the eta block for the joint paths; dual timing via lag.

## 6. Minimum test matrix

| Axis | Cases |
|---|---|
| Model | `first_order`, `zero_order` (rate and duration forms), `parallel` (FO+ZO mix, `FR2 = 1−FR1`), `k0ka`, `k0ka_star`, transit integer `N` (1, 3), mammillary with 0 and 2 peripherals |
| Per-dose slot read from state | F, amount, lag, rate/duration, pathway fractions (whichever the model has) |
| Stage reads | every stage name and `unabsorbed` against the oracle chain state at several times, including `e = 0`, `e = dur`, and an in-lag dose not visible |
| History | two overlapping doses; three doses; same-timestamp doses with `order`; a dose exactly at another's `s + dur` |
| Reset | full reset (history and a lagged dose dropped; a read sees the baseline); partial reset (mammillary, per decision 2); transit partial reset rejected |
| Derivatives | value; first (FD); second eta (FD of gradient); joint second/third; dual lag; dual duration |
| Regression | with no event-scoped source, bitwise equal to the current outputs (goldens captured first, as in Part A) |
| Rejections | continuous-`N` read (option A), a stage name in `reset`/`initial_state`, an event-scoped `ka`/`ktr`/`N` or a rate read in a continuous context, directional and adjoint entry points |
| Pruning | transit with `ktr < μ_min` and more than 50 doses: a read matches the oracle |

## 7. Decisions (taken)

1. **Continuous-shape (Savic) `N`.** (A, recommended) explicit rejection of any `State` read for a
   `transit_absorption_linear` model with non-integer or parametric `N`: it has no per-stage meaning, and
   `∂Q(N,x)/∂N` needs a new dual-safe incomplete-gamma tail (series for `x < N+1`, continued fraction beyond)
   with its own accuracy validation. (B) support only the aggregate `unabsorbed = Δ·Q(N, ktr·t)` for
   continuous `N` and add that machinery in this issue.
2. **Partial reset of mammillary absorption.** (Recommended) keep today's documented behavior; or reject a
   partial reset whenever the history is non-empty.
3. **k0ka stage convention.** (Recommended) two names, with the first-order stage holding its committed mass
   from dose start; or a third name for the held mass.
4. **Transit `dose_values`.** (Recommended) event-scoped `bioavailability` plus top-level `amount`/`lag`;
   or only the event-scoped `bioavailability`.

**Outcome.** 1: option **B** — the aggregate `unabsorbed = Δ·Q(N, ktr·t)` for a continuous shape, with a
dual-safe regularized upper incomplete gamma (`transit_absorption::upper_incomplete_gamma_regularized`);
building it exposed that a continued fraction whose value converges early can still owe derivative terms (at an
integer shape), now guarded by a minimum iteration count and a regression test. 2: partial reset keeps the
documented behavior. 3: two names for `k0ka`. 4: transit takes event-scoped `bioavailability` plus top-level
`dose_values.amount`/`.lag`. Beyond the note: a stage that starts at an instant is visible at that instant
(the start is formed as `dose_time + lag`); the transit pruning suspicion in section 4 was **measured** — the
statically lowered path was 7%–24% off for `ktr = 0.1·μ_min`; the resolving path was exact, and the lowered
path's pruner (and its 50-dose cap) was then replaced by a proven cutoff in issue #196.
