# Model maps (issue #223)

Status: research record, **proposed for owner review**. It records what the issue's research
chose, what is implemented as a prototype (`mantra-authoring`'s `model_map.rs`,
`mantra model show --view map`), and what is still open. Nothing here changes the model grammar,
a model package or its semantic hash.

```sh
mantra model show MODEL --view map                      # 7-bit ASCII
mantra model show MODEL --view map --charset unicode
mantra model show MODEL --view map --width 60           # a coordinate list where the matrix is wider
mantra model show MODEL --view map --format json        # mantra.model-map/v1alpha1
```

## What a map is

A model map is a projection of a compiled `ExecutableModelPlan` into ordered **nodes**, typed
**relations** between them, a **ledger** with each relation's equation, and a list of what the
model has that the map does **not draw**. It is presentation data: no second executable model,
never part of a package, read by every renderer from the one `ModelMap`
(`schemas/model-map.schema.json`).

The default rendering is an N2/DSM square matrix. The same nodes label rows and columns, the
diagonal holds the node, and an off-diagonal cell holds the display ids of the relations from the
**row's node to the column's node**. That direction is stated once, in the artifact
(`direction: row_source_to_column_target`) and at the top of every text rendering.

```text
model map oral-one-compartment (mantra.model-map/v1alpha1, structural profile)
component PK: one_compartment_linear
row -> column: the row's node is the source, the column's node the target

                         | 1   2   3   4   5   6
------------------------------------------------
 1 extravascular         | [I] .   I1  .   .   .
 2 central               | .   [S] .   D1  .   R1
 3 depot                 | .   T1  [S] .   .   .
 4 central_concentration | .   .   .   [A] O1  .
 5 DV                    | .   .   .   .   [E] .
 6 outside               | .   .   .   .   .   [X]

nodes:
  1  [I]  input:extravascular            accepts: extravascular instantaneous
  2  [S]  state:central
  3  [S]  state:depot
  4  [A]  readout:central_concentration
  5  [E]  endpoint:DV
  6  [X]  sink:outside

relations:
  I1  input     1 extravascular -> 3 depot
  D1  derive    2 central -> 4 central_concentration  central_concentration = central / V_i
  R1  removal   2 central -> 6 outside                rate = CL_i / V_i * central
  T1  transfer  3 depot -> 2 central                  rate = Ka_i * depot
  O1  observe   4 central_concentration -> 5 DV       combined_normal(SIGMA_ADD, SIGMA_PROP)

not drawn:
  structural_profile  individual parameters, random effects and covariates are not drawn; `mantra model show` lists each with its expression
```

## The alternatives, and why the matrix with a ledger is the core

| Representation | What it does well | Why it is not the portable core |
|---|---|---|
| Routed graph (Graphviz, Mermaid, SBGN) | Familiar; small models read at a glance | Placement and routing belong to the renderer and its version; labels compete with edges; a terminal cannot route arrows |
| Fixed pharmacometric layout (the `nlmixr2plot` conventions) | Familiar placement of depot, central, peripherals | Still arrows; the conventions cover the mammillary family and give no rule for a general topology |
| Pure N2/DSM adjacency matrix | Deterministic, no routing, works in 7 bits | A cell is too small for an equation, a unit or provenance |
| State-by-process incidence matrix | The honest form of a process with several inputs or outputs | Needs processes as declared objects, which no compiled kind has today; a second axis to order |
| Equations or a table only | Exact, already printed by `mantra model show` | Topology has to be reconstructed by the reader; a `matrix_exponential`'s transfers print as one line of JSON |
| **N2 matrix plus ledger** | The matrix carries topology and direction; the ledger carries equations, reads and provenance, keyed by the ids in the cells | Quadratic area (see "Width and size") |

The matrix with a ledger is chosen. A routed or fixed-layout drawing is a better *secondary* view
for a small mammillary model shown to a reader who expects one, and may be drawn from the same
`ModelMap`; it adds no meaning. An incidence matrix is the right view for a genuine multiway
process, and is deferred until some component kind declares processes: every relation projected
today has one source and one target as the plan declares it, so nothing is being forced into a
binary edge. `mantra model show`'s listing stays the fallback every terminal has and the place
parameter expressions are printed.

## The contract: `mantra.model-map/v1alpha1`

- **Node**: `id` (`<role>:<name>`, the identity), `role`, `label`, optional `unit`, `details`
  (ledger lines: an initial value, a `generic_ode` derivative, the accepted dose shapes).
- **Relation**: `id` (`<kind>:<source>-><target>`, with `#n` if a component ever declares two of a
  kind between the same nodes), `display_id`, `kind`, `source`, `target`, optional `equation`,
  `reads` (the model ids the equation names) and `provenance` (the fact of the plan it was read
  from).
- **Omission**: `code` and `reason`.
- `nodes` are in matrix order and `relations` in row-major order.

Semantic ids are identity; matrix coordinates and display ids are not. A display id (`T3`) is the
kind's letter and an ordinal in row-major order, so it moves when the model changes; `id` does
not (a test removes one transfer and every other identity stays where it was).

Roles, in lane order, with the letter on the diagonal:

| Role | Letter | What it is |
|---|---|---|
| `input` | `I` | A dose route (`iv`, `extravascular`) the compiled `RouteTable` admits, with the shapes it accepts |
| `state` | `S` | An addressable compartment, exactly `CompiledComponent::compartment_names()` |
| `readout` | `A` | A value computed from the state for an endpoint: `central_concentration`, or a declared output port. A view node, not an authored object |
| `endpoint` | `E` | An endpoint |
| `sink` | `X` | `outside`, present only where an elimination is declared |

Relation kinds, with the letter of the display id:

| Kind | Letter | Source -> target | Meaning |
|---|---|---|---|
| `input` | `I` | input -> state | A dose of that route lands in the state |
| `transfer` | `T` | state -> state | Declared movement of amount |
| `removal` | `R` | state -> sink | Declared elimination |
| `derive` | `D` | state -> readout | The readout is computed from the state |
| `state_dependency` | `P` | state -> state | The target's derivative reads the source. **Never a flow** |
| `observe` | `O` | state or readout -> endpoint | The endpoint scores the source; the equation is its likelihood kind and residual parameters |

The kind is spelled out in the ledger of every rendering, so a letter is never the only copy.

## Ordering

1. Lanes in role order: inputs, states, readouts, endpoints, sink.
2. Inputs: `iv` before `extravascular`.
3. States in the compiled plan's order (`compartment_names()`, the one authority on compartment
   naming and order). For the analytical kernels that is `central`, peripherals, then depots, so
   a depot sits after `central`, not before it as a drawn diagram would place it.
4. Readouts in the order their endpoints declare them; endpoints in declared order.
5. Relations in row-major order; within a cell by kind, then id.

Nothing is optimized, so adding or removing a node shifts later coordinates and nothing else. A
saved presentation order is a possible later artifact; it would never change execution.

## Rule for each component kind

The projection is an exhaustive match on `CompiledComponent`, never on a kind's name.

| Kind | Relations |
|---|---|
| `one_compartment_linear` | `depot -> central` transfer where an absorption rate is declared; `central -> outside` removal |
| `one_compartment_michaelis_menten`, `one_compartment_zero_order_elimination` | `central -> outside` removal whose ledger entry lists the declared parameters (`michaelis_menten(vmax, km, volume)`), not a rate formula the map would have to assert |
| `mammillary_linear` | each `depot_i -> central`; `central -> peripheral_i` and `peripheral_i -> central` as **two** relations; `central -> outside`. An absorption submodel (alone or the submodel share of a complex administration) is one `input` relation into `central` with provenance `absorption_history`; depot shares are `input` relations carrying their `fraction` |
| `transit_absorption_linear` | disposition as above; the transit input is one `input` relation into `central` with provenance `absorption_history`. A legacy single-route declaration absorbs an intravenous bolus through the same history (the documented conflation), and the map says so; a declared route set sends `iv` straight to `central` |
| `matrix_exponential` | the declared `transfers` and `eliminations`, one relation each; doses land in `dose_compartment` and the extravascular compartment |
| `generic_ode` | `state_dependency` only (next section) |

Endpoints: a `compartment` prediction is observed directly; `central_concentration` and an
`output` prediction go through a readout node, the output with a `derive` relation from each state
its expression reads.

## The generic-ODE policy: no flow is inferred

A `generic_ode` declares each state's derivative. Those expressions identify no unique physical
flux decomposition: in a TMDD model `-KON * C * R` in `d(C)/dt` and `+KON * C * R` in `d(RC)/dt`
are a binding reaction with two reactants, not a transfer from `C` to `RC`, and nothing in the
syntax tells a transfer from a coincidence of terms. So:

- the map draws `state_dependency j -> i` exactly where `d(i)/dt` contains a `state` leaf of `j`;
- the derivative's text is on the state node, and a self-read is a line there, not a cell;
- there is no `transfer`, no `removal` and no sink node, and the map carries the omission
  `generic_ode_flows_not_inferred`;
- reading the `state` leaves of the derivative itself is every read, because compilation refuses a
  derivative that reaches a state through an individual parameter (a test holds the refusal, so
  the projection is revisited if it ever goes).

```text
                | 1   2   3   4   5   6   7
-------------------------------------------
 1 iv           | [I] I1  .   .   .   .   .
 2 C            | .   [S] P1  P2  .   O1  .
 3 R            | .   P3  [S] P4  D1  .   .
 4 RC           | .   P5  P6  [S] D2  .   .
 5 RTOT         | .   .   .   .   [A] .   O2
 6 FREE_DRUG    | .   .   .   .   .   [E] .
 7 TOTAL_TARGET | .   .   .   .   .   .   [E]
```

A faithful process view of such a model needs flux or process declarations in the grammar. That
is a separate grammar proposal with its own validation and migration, and is not filed until a
use needs it. A model lowered to a `generic_ode` (model-triggered events, a flattened composition)
is mapped as the plan is, with the omission `lowered_component`: the map reads the compiled plan
and does not reconstruct the authored kernel.

## What is not drawn

Every map carries `structural_profile`: individual parameters, random effects and covariates are
not nodes in this profile (their ids are in each relation's `reads`, their expressions in the
listing). Present on the plan and named, not drawn: `population_mixture`, `occasion_effects`,
`group_effects`, `iov_lumped`, `clocks`, `processed_values`, `model_events`, `frem`,
`parameter_relations`, `hidden_quadrature_states`, `absorption_history_not_addressable`.

## Width and size

A matrix is quadratic. Where it is wider than `--width` (default 100), the text rendering prints
the same cells as a coordinate list in the same order, and says so; the ledgers are identical at
every width, and no relation is dropped:

```text
the matrix is wider than 40 columns; the same relations as a coordinate list:
  1 iv -> 3 central:                     I1
  2 extravascular -> 7 depot_1:          I2
  3 central -> 4 peripheral_1:           T1
```

ASCII output is 7-bit: a character outside it in a name or a unit is written as `\u{..}`. The
Unicode charset changes the rules, the empty-cell mark and the arrow, and nothing else. Neither
uses color.

## Evidence

Tests in `crates/mantra-authoring/src/model_map/tests.rs`, each aimed at one wrong map:

| Wrong map | Test |
|---|---|
| Reversed direction | every declared transfer of the enterohepatic `matrix_exponential` is in (row `from`, column `to`), and its mirror cell holds a transfer only where the reverse is declared |
| Collapsed exchange | central and each peripheral give two relations with different equations in mirrored cells |
| Fake generic-ODE flows | TMDD gives exactly its six dependencies, no transfer, no removal, no sink |
| History as compartments | the Savic transit model has `central` and `peripheral_1` as its only states and one history input |
| Omitted likelihood | each of three endpoints has exactly one `observe` naming its likelihood kind, with disjoint residual parameters |
| Unstable ordering | removing a transfer leaves every node and every other relation id in place |
| Renderers disagree | the cells are read back from the ASCII matrix, the Unicode matrix and the narrow list as text and equal the JSON's |
| Meaning in glyphs | ASCII output is 7-bit at both widths over every fixture |

A further test projects every `*.model.json` in the repository that compiles (all seven component
kinds) and holds the invariants on each.

## Open (issue #223 stays open)

- Graphical export on the same coordinates (`mantra-plot-render`) and R-shaped node and
  relation tables: neither is built (issue #334). R reaches the JSON through
  `mantra_model_show(view = "map", format = "json")`. The TUI view is built: `mantra ui`'s `M`
  / `model map` shows this rendering at the panel's width and in the theme's charset
  (`docs/tui.md`).
- The expanded dependency profile (parameter, random-effect, covariate, mixture nodes).
- Sparse or tiled views for a large topology beyond the coordinate list; hierarchy.
- Reset capability, event-sourced dose values and time-varying covariates are not in the ledger.
- Two omissions (`lowered_component`, `parameter_relations`) are reached by no committed fixture
  and so by no test.
- No validation study under `validation/`; the evidence is the unit tests above.
