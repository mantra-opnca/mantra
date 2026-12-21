# DAE slice 1 (issue #22): handoff

The contract is in `docs/differential-dae.md`. This file holds what the slice could not edit
itself, every decision it made without the owner, and what is still refused.

## Drafted paragraphs

### `docs/model-ir.md`: a new section after "State assignments"

> ## Algebraic variables (issue #22)
>
> A `generic_ode` component's optional `algebraic` list declares a semi-explicit DAE of index
> one: `x' = f(x, z, p)`, `0 = g(x, z, p)`. Each entry has:
>
> - an `id`, unclaimed by any compartment or other declaration and read by `state` leaves;
> - an optional `unit`;
> - a `constraint` expression whose root is the variable;
> - an optional `guess` (default 0), where the consistent start's Newton begins.
>
> The constraints may read the states, every algebraic variable, individual parameters and
> definitions, never `time`. Derivatives, definitions and interface outputs may read the
> variables. An endpoint reads one through an output.
>
> The compiler matches each constraint to a variable it reads, structurally. A system with no
> complete matching (structurally singular, or of index higher than one) is refused by name.
>
> The engine solves `z` by nested elimination wherever the right-hand side is evaluated:
>
> - Newton on values, and `CHORD_STEPS` chord iterations on the derivative carrier;
> - a consistent start from the guesses, the states held;
> - each later root tracked from the root at the last accepted solution, along the straight path
>   of the inputs. Newton must contract and the root may not jump. A failure rejects the step,
>   and the solve is refused by name only at the step floor.
>
> A relative pivot of `g_z` below the declared floor (`GenericOdeTolerances::
> algebraic_pivot_floor`, `--algebraic-pivot-floor`, default `1e-6`) is refused by name at the
> start, and rejects the step elsewhere.
>
> Refused by name:
>
> - transit dosing, processed values, model events, hidden Markov chains, non-subject random
>   effects, dose inputs and an `equilibrate` start;
> - a composed child with algebraic variables;
> - the checkpointed adjoint and the affine split.
>
> A package without algebraic variables keeps its bytes and semantic hash. See
> `docs/differential-dae.md`.

### `docs/agent-context/capabilities.md`: a paragraph under the #22 heading, or a new bullet

> - **Index-one DAEs** (#22 slice 1, `docs/differential-dae.md`, `mantra-model`'s
>   `algebraic.rs`): `generic_ode.algebraic`, run by nested elimination (owner ruling: route a).
>   - Every integrator and order runs the reduced ODE: `bdf`, `tsit45`, `esdirk34`, `rodas4`,
>     `auto`; the jets `tsit45_jet`, `vern7_jet` and `rodas4_jet` at first and second order;
>     third and fourth order; directional sensitivities.
>   - Branch continuity (owner ruling: elimination plus step rejection). Newton contraction from
>     the root at the last accepted solution, and a bounded jump. A failure is a non-finite rate,
>     which `DomainRollback` (verified from the start for these plans) rejects and shrinks. The
>     solve is refused by name only at the step floor.
>   - Pivot floor: declared runtime policy, `--algebraic-pivot-floor`, default `1e-6`.
>   - SBML `algebraicRule` imports as constraints.
>   - The checkpointed adjoint and the affine split are refused by name.
>   - Evidence: `crates/mantra-engine/tests/dae_index1.rs` against `mantra-reference::dae`.

### `docs/agent-context/grammar-boundary.md`: a bullet after "Declared state assignments"

> - Algebraic variables (#22 slice 1, `docs/model-ir.md` "Algebraic variables",
>   `docs/differential-dae.md`, `mantra-model`'s `algebraic.rs`). A `generic_ode` component's
>   optional `algebraic` list (id, optional unit, constraint, optional guess) declares an index-one
>   semi-explicit DAE, solved by nested elimination with exact derivatives at every order through
>   chord iterations.
>   - The compiler refuses a structurally singular matching of `g_z` by name.
>   - The plan is never affine, and its slice, fixed-width, lane and recorded walks are refused
>     or fall back to the map walk.
>   - The constraints are tape outputs after the derivatives.
>   - Refused by name: an id that collides, a non-finite guess, a constraint that reads `time`,
>     transit dosing, processed values, model events, HMM chains, non-subject random effects, dose
>     inputs, `equilibrate`, a composition child, the checkpointed adjoint and the affine split.
>   - A package without the list keeps its bytes and semantic hash.

### `CLAUDE.md`: one line in "The grammar boundary", under "Other grammar features"

> index-one algebraic variables in a `generic_ode` (#22, `docs/differential-dae.md`; nested
> elimination, fold steps rejected, `--algebraic-pivot-floor`)

## Method credits (status `pending`: no source text was read in this slice)

`docs/references/methods.json`, `methods[]`:

```json
{
  "method": "index-one-dae-elimination",
  "title": "Index-one semi-explicit DAE by nested elimination",
  "surfaces": [
    {"command": "simulate", "flag": "--algebraic-pivot-floor"},
    {"command": "fit", "flag": "--algebraic-pivot-floor"}
  ],
  "doc": "docs/differential-dae.md",
  "variant": "The algebraic variables are solved from 0 = g(x, z, p) inside the right-hand side (Newton on values, CHORD_STEPS chord iterations with the root's own g_z^-1 for the derivatives), so the integrator steps the reduced ODE x' = f(x, z(x, p), p); a structural matching (Kuhn's augmenting paths) refuses a system not of index one; each root is followed by contracting Newton from the root at the last accepted solution, a failure rejecting the step; a relative-pivot floor on g_z's LU is a declared runtime policy.",
  "credits": [
    {"key": "brenan1996", "role": "background", "claim": "Semi-explicit index-one DAEs, their reduction to an ODE by the implicit function theorem, and consistent initialization."},
    {"key": "hairer1996", "role": "reference", "claim": "Radau IIA, the oracle's integrator, and the index-one theory the elimination relies on."},
    {"key": "kuhn1955", "role": "origin", "claim": "The augmenting-path assignment algorithm the structural matching of g_z uses."},
    {"key": "pantelides1988", "role": "background", "claim": "Structural index analysis of DAEs by matching on the incidence pattern."}
  ]
}
```

`docs/references/bibliography.json`, entries (each `"verification": {"status": "pending",
"metadata_source": "catalogue", "pending_reason": "not read in the #22 DAE slice"}`):

```json
[
  {"key": "brenan1996", "type": "book", "authors": [{"family": "Brenan", "given": "K. E."}, {"family": "Campbell", "given": "S. L."}, {"family": "Petzold", "given": "L. R."}], "title": "Numerical Solution of Initial-Value Problems in Differential-Algebraic Equations", "publisher": "SIAM", "year": 1996, "doi": "10.1137/1.9781611971224"},
  {"key": "hairer1996", "type": "book", "authors": [{"family": "Hairer", "given": "E."}, {"family": "Wanner", "given": "G."}], "title": "Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems", "publisher": "Springer", "edition": "2", "year": 1996, "doi": "10.1007/978-3-642-05221-7"},
  {"key": "kuhn1955", "type": "article", "authors": [{"family": "Kuhn", "given": "H. W."}], "title": "The Hungarian method for the assignment problem", "container": "Naval Research Logistics Quarterly", "volume": "2", "pages": "83-97", "year": 1955, "doi": "10.1002/nav.3800020109"},
  {"key": "pantelides1988", "type": "article", "authors": [{"family": "Pantelides", "given": "C. C."}], "title": "The consistent initialization of differential-algebraic systems", "container": "SIAM Journal on Scientific and Statistical Computing", "volume": "9", "number": "2", "pages": "213-231", "year": 1988, "doi": "10.1137/0909014"}
]
```

Check whether `hairer1996` or `kuhn1955` already exist under other keys before adding them. The
metadata above is from memory, so every entry stays `pending`.

## New CLI flags (regenerate R's `R/commands.R`)

- `--algebraic-pivot-floor <FLOOR>`: a global flag next to `--guard-margin` in `mantra-cli`. It
  takes a value in (0, 1) and defaults to `1e-6`. It sets
  `GenericOdeTolerances::algebraic_pivot_floor`. It needs an R parity case only if the R
  generator lists global flags per subcommand.

## Decisions made without the owner

1. **Field placement.** The pivot floor is in `GenericOdeTolerances`, which sits inside
   `GenericOdeSolverPolicy`, not directly on the policy. Every literal of the policy would
   otherwise have needed the field. It serializes only when it differs from the default (the
   `guard_margin` pattern). A run at the default therefore records it by omission.
2. **Default floor `1e-6`.** It refuses the spike's `1.25e-8` case by two orders of magnitude.
   The fold test's refusal shows it acting before a fold, at a relative pivot of `9.4e-7`.
3. **Pivot measure.** Each pivot of `g_z`'s LU (partial pivoting) is measured against the
   largest entry of its row of `[g_x g_z]`. That is the spike's measure, and it is free of the
   constraint's unit. A "test against its own diagonal" has no meaning for a scalar `g_z`.
   The measure is not free of the relative units of `x` and `z` within a row.
4. **`guess` field.** It is a literal `f64`, default 0. The grammar has no initial value for an
   algebraic variable, because the start is the constraints' root.
5. **Predictor.** Under every diffsol drive (`DomainRollback`), the predictor is the root at the
   last accepted solution, as ruled. Under a driver that does not report acceptance (the jet
   steppers' own drivers), it is the last root found. Both follow the straight path of the
   inputs in halved pieces. Contraction is each Newton step at most half the one before. The
   jump is bounded by twice Newton's first step.
6. **Consistent start.** It is implemented in `algebraic.rs` as damped Newton with the states
   held, not as a masked entry of `equilibrium.rs`. It shares `CHORD_STEPS` but not the solver:
   `equilibrium.rs`'s Newton is built around the full state vector and conserved totals, and a
   masked entry would have needed a change across its public signatures, which other agents edit
   concurrently. Say whether you want this moved.
7. **Stickiness.** A refused consistent start refuses the whole solve. A pivot below the floor
   at the start refuses the solve. Below the floor at a trial point, it only rejects the step.
8. **Scope.** The thread-local scope is reset at `initial_state_forward`, the start of every
   subject solve. Roots therefore never depend on what the thread solved before, which is what
   the thread-invariance test relies on.
9. **SBML pairing.** Rules are paired with undetermined symbols by declaration order, and the
   compiler's structural matching decides the actual assignment. An undetermined symbol is a
   non-constant parameter, or a non-constant species that no reaction changes (or that is a
   boundary species), read by an algebraic rule. Its declared initial value becomes `guess`.
10. **Compile refusals.** Transit dosing, processed values, model events and registers, HMM
    chains, non-subject random-effect levels and `iov_lumped`, dose inputs, `equilibrate` and
    time-reading constraints are refused. They were not validated in this slice, so they are
    refused rather than guessed.
11. **Tape cross-check.** The compile-time cross-check of tape against tree is skipped for DAE
    plans. The tree walk has no elimination, and the thread-local scope makes it differ by
    design.

12. **Restart after an elimination failure.** In verified mode, `DomainRollback::failed` used to
    return every diffsol error at once. For a DAE solve whose elimination failed since the last
    accepted step, it now retries from the last accepted solution with 0.3 times the step,
    shrinking again on each consecutive failure, and refuses by name under the minimum step.
    `restart` calls `solver.checkpoint()` for DAE solves to rebuild the Jacobian. Both changes
    are gated on `in_algebraic_solve()`, so other plans keep their bits.
13. **Own drivers.** `rodas4`, `rodas4_jet`, `tsit45_jet` and the explicit flat steppers do not
    report acceptance. Their predictor is the last root found, and their step-floor and budget
    messages now append the elimination's last reason.

## Known limitation

When asked for an output past the fold, `esdirk34` refuses at t = 3.28 rather than near the
fold at 3.9. That is a refusal by name, never a wrong branch. Up to t = 3.899 it tracks the
branch correctly. Once a trial step lands past the fold, diffsol 0.16.2's SDIRK never accepts
another step, even after the Jacobian is rebuilt at the restart point. The cause was not
isolated.

## Still refused (candidates for later slices)

- the checkpointed adjoint (`--ode-gradient adjoint`);
- the affine split;
- slice, fixed-width and lane walks, and recorded tapes (`mantra-kernel-jit`);
- model events reading `z`, processed values, transit dosing, HMM, occasions and groups, dose
  inputs, `equilibrate`, composition children;
- SBML rules that do not determine exactly one symbol each.

## Not run

`just check`, `just validation`, `just schemas`, `just coverage` and the SBML test-suite study
were not run, per instructions. The schema gains `AlgebraicVariable` and
`GenericOdeTolerances.algebraic_pivot_floor`, so `just schemas` must be rerun.
