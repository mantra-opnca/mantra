# Model maps (issues #223 and #334)

Status: research record. It records what issue #223's research chose, what is implemented
(`mantra-authoring`'s `model_map.rs`, `mantra model show --view map`), what issue #334 added beside
it (a graphical export, flat tables, a dependency profile, tiles, dose modifiers as nodes and
annotations) and how the owner decided its eight choices ("Issue #334: the decisions"), and what
is still open. Nothing here changes the model grammar, a model package or its semantic hash.

```sh
mantra model show MODEL --view map                      # 7-bit ASCII
mantra model show MODEL --view map --charset unicode
mantra model show MODEL --view map --width 60           # tiles of whole columns where the matrix is wider
mantra model show MODEL --view map --format json        # mantra.model-map/v1alpha2
mantra model show MODEL --view map --format tables      # mantra.model-map-tables/v1alpha2
mantra model show MODEL --view map --profile dependency # with the dependency matrix
mantra plot model-map MODEL --output map.figure.json    # the matrix and ledger as a figure
mantra plot model-map MAP.json --output map.figure.json # a map or tables document, v1alpha1 migrated on reading
mantra plot model-map MODEL --tile-columns 8 --tile 2 --output tile.figure.json
mantra plot render map.figure.json --format svg --output map.svg --width 900 --height 900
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
model map oral-one-compartment (mantra.model-map/v1alpha2, structural profile)
component PK: one_compartment_linear
row -> column: the row's node is the source, the column's node the target

                         | 1   2   3   4   5   6   7   8   9
------------------------------------------------------------
 1 amount                | [M] .   .   M1  .   .   .   .   .
 2 lag                   | .   [M] .   M2  .   .   .   .   .
 3 bioavailability       | .   .   [M] M3  .   .   .   .   .
 4 extravascular         | .   .   .   [I] .   I1  .   .   .
 5 central               | .   .   .   .   [S] .   D1  .   R1
 6 depot                 | .   .   .   .   T1  [S] .   .   .
 7 central_concentration | .   .   .   .   .   .   [A] O1  .
 8 DV                    | .   .   .   .   .   .   .   [E] .
 9 outside               | .   .   .   .   .   .   .   .   [X]

nodes:
  1  [M]  dose_modifier:amount           amount from the dose record
  2  [M]  dose_modifier:lag              lag from the dose record (0 where it gives none)
  3  [M]  dose_modifier:bioavailability  bioavailability from the dose record (1 where it gives none)
  4  [I]  input:extravascular            accepts: extravascular instantaneous
  5  [S]  state:central
  6  [S]  state:depot
  7  [A]  readout:central_concentration
  8  [E]  endpoint:DV
  9  [X]  sink:outside

relations:
  M1  modify    1 amount -> 4 extravascular
  M2  modify    2 lag -> 4 extravascular
  M3  modify    3 bioavailability -> 4 extravascular
  I1  input     4 extravascular -> 6 depot
  D1  derive    5 central -> 7 central_concentration  central_concentration = central / V_i
  R1  removal   5 central -> 9 outside                rate = CL_i / V_i * central
  T1  transfer  6 depot -> 5 central                  rate = Ka_i * depot
  O1  observe   7 central_concentration -> 8 DV       combined_normal(SIGMA_ADD, SIGMA_PROP)

not drawn:
  structural_profile  individual parameters, random effects and covariates are not drawn; `--profile dependency` adds them as a second matrix and `mantra model show` lists each with its expression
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

## The contract: `mantra.model-map/v1alpha2`

- **Node**: `id` (`<role>:<name>`, the identity), `role`, `label`, optional `unit`, `details`
  (ledger lines: an initial value, a `generic_ode` derivative, the accepted dose shapes, which of
  its route's landings a dose modifier modifies) and `annotations`. A dose modifier also carries
  its `equation` (the quantity's expression text), `reads` (the model ids that expression names)
  and `provenance` (`model_supplied`, `dose_record`, `depot_release` or `lag_spread`); no other
  node does.
- **Relation**: `id` (`<kind>:<source>-><target>`, with `#n` if a component ever declares two of a
  kind between the same nodes), `display_id`, `kind`, `source`, `target`, optional `equation`,
  `reads` (the model ids the equation names), `provenance` (the fact of the plan it was read
  from) and `annotations`.
- **Omission**: `code` and `reason`. An annotation is `code` and `text`.
- `dependencies`: the dependency profile, present exactly when `profile` is `dependency`.
- `nodes` are in matrix order and `relations` in row-major order; every optional field is omitted
  where empty.

`mantra.model-map/v1alpha1` (issue #334's first form) is a read-only migration input, as
`mantra.plot-spec/v1alpha1` is: its schema is kept (`schemas/model-map-v1alpha1.schema.json`,
generated from the retained types in `model_map/v1alpha1.rs`), and `model_map::read` reads it and
returns the v1alpha2 map. In v1alpha1 an input relation carried its route's dose modifiers as
`details` lines, and its `reads` also named the ids they read. The migration parses each line into
the modifier the projection reads from a plan and hands both to the one function that makes the
nodes (`modifiers.rs`), so a migrated map is the map the projection gives for the same model; the
input relation keeps the ids its own equation names, and its annotations and dependency reads move
to whichever of its quantities reads them. Where a v1alpha1 document does not say which (two of a
relation's quantities reaching one input through individual parameters, or an annotation two of
them could carry), the migration refuses by name and the map is projected from the model instead.
Every committed v1alpha1 map of `validation/model_map` migrates to its model's v1alpha2 map, field
for field. The reader's entry point is `mantra plot model-map`, which draws a map document (either
version, or either version's tables) as it draws a model.

Semantic ids are identity; matrix coordinates and display ids are not. A display id (`T3`) is the
kind's letter and an ordinal in row-major order, so it moves when the model changes; `id` does
not (a test removes one transfer and every other identity stays where it was).

Roles, in lane order, with the letter on the diagonal:

| Role | Letter | What it is |
|---|---|---|
| `dose_modifier` | `M` | A dose quantity a route reads (amount, rate, duration, lag, lag spread, bioavailability, a depot's release window), supplied by the model or by the dose record. A view node, not an authored object |
| `input` | `I` | A dose route (`iv`, `extravascular`) the compiled `RouteTable` admits, with the shapes it accepts |
| `state` | `S` | An addressable compartment, exactly `CompiledComponent::compartment_names()` |
| `readout` | `A` | A value computed from the state for an endpoint: `central_concentration`, or a declared output port. A view node, not an authored object |
| `endpoint` | `E` | An endpoint |
| `sink` | `X` | `outside`, present only where an elimination is declared |

Relation kinds, with the letter of the display id:

| Kind | Letter | Source -> target | Meaning |
|---|---|---|---|
| `modify` | `M` | dose modifier -> input | The quantity is set for each dose of that route. **Never a flow** |
| `input` | `I` | input -> state | A dose of that route lands in the state |
| `transfer` | `T` | state -> state | Declared movement of amount |
| `removal` | `R` | state -> sink | Declared elimination |
| `derive` | `D` | state -> readout | The readout is computed from the state |
| `state_dependency` | `P` | state -> state | The target's derivative reads the source. **Never a flow** |
| `observe` | `O` | state or readout -> endpoint | The endpoint scores the source; the equation is its likelihood kind and residual parameters |

The kind is spelled out in the ledger of every rendering, so a letter is never the only copy.

## Ordering

1. Lanes in role order: dose modifiers, inputs, states, readouts, endpoints, sink. A modifier's
   row comes before its route's, so a `modify` cell is above the diagonal, row source -> column
   target like every other.
2. Dose modifiers by slot (amount, rate, duration, lag, lag spread, bioavailability, release
   window, then a submodel's own slot names), then in the order the routes read them; inputs:
   `iv` before `extravascular`.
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
  the projection is revisited if it ever goes). The one exception is a network call (issue #56):
  compilation lowers `network(FLUX, [Peripheral, RENAL], RATE)` to a read of a synthetic definition
  whose definitions read the call's inputs, and the map follows those definitions, so a network in
  `d(Depot)/dt` that reads `Peripheral` is the dependency `Peripheral -> Depot`. The ledger prints
  the call as the model wrote it, never its synthetic definition.

```text
                   | 1   2   3   4   5   6   7   8   9   10  11  12
-------------------------------------------------------------------
 1 amount          | [M] .   .   .   .   M1  .   .   .   .   .   .
 2 rate            | .   [M] .   .   .   M2  .   .   .   .   .   .
 3 duration        | .   .   [M] .   .   M3  .   .   .   .   .   .
 4 lag             | .   .   .   [M] .   M4  .   .   .   .   .   .
 5 bioavailability | .   .   .   .   [M] M5  .   .   .   .   .   .
 6 iv              | .   .   .   .   .   [I] I1  .   .   .   .   .
 7 C               | .   .   .   .   .   .   [S] P1  P2  .   O1  .
 8 R               | .   .   .   .   .   .   P3  [S] P4  D1  .   .
 9 RC              | .   .   .   .   .   .   P5  P6  [S] D2  .   .
10 RTOT            | .   .   .   .   .   .   .   .   .   [A] .   O2
11 FREE_DRUG       | .   .   .   .   .   .   .   .   .   .   [E] .
12 TOTAL_TARGET    | .   .   .   .   .   .   .   .   .   .   .   [E]
```

A faithful process view of such a model needs flux or process declarations in the grammar. That
is a separate grammar proposal with its own validation and migration, and is not filed until a
use needs it. A model lowered to a `generic_ode` (model-triggered events, a flattened composition)
is mapped as the plan is, with the omission `lowered_component`: the map reads the compiled plan
and does not reconstruct the authored kernel.

## What is not drawn

Every structural map carries `structural_profile`: individual parameters, random effects and
covariates are not nodes in this profile (their ids are in each relation's `reads`, their
expressions in the listing; the dependency profile below draws them as a second matrix). Present on
the plan and named, not drawn: `population_mixture`, `occasion_effects`, `group_effects`,
`iov_lumped`, `clocks`, `processed_values`, `model_events`, `frem`, `parameter_relations`,
`hidden_quadrature_states`, `absorption_history_not_addressable`, `lowered_component`.

Issue #334 decided which of these become anything more, and chose annotations on existing nodes
and relations, never relations and never an inferred flow:

| Code | What the map now states | Why not a relation |
|---|---|---|
| `model_events` | a rule's `dose` annotates its route's input node (`model_event_dose`), a `reset` each state it returns (`model_event_reset`); `breakpoint` and `set` change no node and stay the code alone | a rule fires at times the model computes: a dose of a route the map already draws, a jump of a state it already has; no new topology |
| `clocks` | a node or relation whose equation reads a clock, directly or through individual parameters, is annotated `reads_clock` with the clocks it reads | time is an input to an equation, not a node of the topology. A `model_event_reached` read is lowered by compilation to the anchored clock it is, and shows as that clock |
| `processed_values` | a reader is annotated `reads_processed` with the values' ids | a processed value is a window summary of the solve, computed by hidden quadrature compartments the map does not draw |
| time-varying covariates | nothing: whether a covariate varies in time is a property of the events, not of the model; the dependency profile names every covariate a relation reads, with a declared imputation where the model has one | the map is read from the model alone |
| `population_mixture` | a reader of `mixture_class_equals` is annotated `reads_mixture_class`; the code stays | every class shares the one structural component |
| `occasion_effects`, `group_effects` | the dependency profile states each random effect's block and level (`subject`, `occasion`, `period`, `group`) | a level is a property of an effect, not of the topology |

## Dose modifiers as nodes

An input relation says which route lands in which compartment. What the model does to each dose of
that route is a node of its own (issue #334, decision 6 as the owner decided it): every dose
quantity a route reads, its amount, rate, duration, lag, lag spread and bioavailability and a
depot's release window, is a `dose_modifier` node (`[M]`) with a `modify` relation (`M`) into the
input node of each route it modifies. It is read from the same declarations the engine reads
(`ScientificModel::dose_sources_for`, a depot's `release`, an absorption submodel's slots), and
nothing is inferred:

```text
  1   [M]  dose_modifier:amount           amount from the dose record
  2   [M]  dose_modifier:lag              lag = ALAG_i = ALAG * exp(ETA_ALAG)
  4   [M]  dose_modifier:depot_1.release  its share enters at a constant rate over duration = D_LATE_i = D_LATE, after lag = LAG_LATE_i = LAG_LATE
                                          modifies the doses of extravascular that land in depot_1
  M1  modify    1 amount -> 5 extravascular
```

- A quantity the model supplies (`individual` or `literal`, from a `dose_values` block, a route's
  own block or an absorption submodel's declaration) has the equation `slot = ID = expression`, its
  `reads` the individual parameter, and provenance `model_supplied`. One the dose record supplies is
  a node too, `slot from the dose record` with the default the engine takes where the record gives
  none (bioavailability 1, lag 0), provenance `dose_record`. A rate and a duration are nodes only
  where a route takes a finite-duration dose, and modify only such routes.
- One node is one distinct quantity: the same slot, equation, reads and provenance are one node
  whatever the route, with a `modify` relation into each route (the record's amount modifies every
  route; a model-level `dose_values` lag every route it applies to). Its name is its slot where the
  slot has one node (`lag`); where it has several, a node one route alone reads is
  `<route>.<slot>`, and an absorption history's own quantity (a transit history's bioavailability)
  `<route>.absorption_history.<slot>`.
- A depot's release window is `<depot>.release` (provenance `depot_release`), a lag spread
  `lag_spread` (provenance `lag_spread`). A node that modifies some of a route's landings and not
  the others says which in its details.
- A closed-form absorption submodel other than transit declares every dose slot itself, so its
  landing reads the submodel's slots instead of the route's. A model event's generated dose is an
  annotation on the input node (above), not a modifier.

The input relation keeps its own equation (a depot's fraction, an absorption history's rate) and
the ids that equation names, and no longer carries detail lines: no relation has `details` in
v1alpha2.

## The dependency profile

`--profile dependency` adds a second matrix (`dependencies` in the JSON) beside the structural
one, which it leaves exactly as it was (a test holds the nodes and relations equal): its rows are
the **inputs**, population parameters in declared order, then random effects in declared order,
then covariates by name, and its columns the **consumers**, the nodes and relations whose equation
reads any, in the structural matrix's order (each node, then the relations of its row). A cell is
filled where the consumer reads the input, directly or through individual parameters, and each
read names the individual parameters it passes through (`via`), so the individual parameters
themselves are not rows (the omission `dependency_profile` says so). A residual parameter is read
by its endpoint's `observe` relation; a `generic_ode` state's derivative, a readout's expression,
an individual initial value and a dose modifier's expression are read by their node; an `omega`
leaf is an input of its own (`parameter:omega[ROW,COL]`). Direction: `row_input_to_column_consumer`.
A dose modifier is a consumer like any other, and the first lane of the matrix, so a lagged oral
model's lag is its first column:

```text
              | 2 5 6 7 O1
--------------------------
 1 CL         | . x . . .
 2 V          | . x . x .
 3 KA         | . x x . .
 4 ALAG       | x . . . .
 ...
 8 ETA_ALAG   | x . . . .
```

The text rendering numbers a node column by its matrix number and a relation column by its display
id, tiles the matrix as the structural one, and lists the inputs with their details (a parameter's
role and unit, an effect's block and level, a covariate's declared imputation) and every read with
its `via`.

A network call is followed through the synthetic definitions compilation lowers it to, to the
call's inputs (a state, a covariate, an individual parameter) and to every weight the network
declares as a free parameter. The call is one `via` step, `network:<network>.<output>`, and its
input coordinates and hidden units none: in the hybrid ODE fixture `RENAL` and each `FLUX_L*`
weight are read by `state:Central` `via network:FLUX.RATE`, and a network an individual parameter
calls is a step after that parameter. A frozen (constant) weight is no input. A v1alpha1 map of a
model with a network, printed before issue #334's rework, holds none of these reads; the migration
carries what the document says and cannot add them (no committed v1alpha1 fixture has a network),
so such a map is projected from the model again.

## Tables

`--format tables` prints `mantra.model-map-tables/v1alpha2` (`schemas/model-map-tables.schema.json`):
the map as lists of flat rows, one per node, node detail line, node read, relation, relation read,
annotation, omission, dependency input, input detail, dependency read and `via` step. Every field
is a scalar and every row carries every field (`null` where it has no value), so each list is a
data frame as it stands; the ids are the join keys (a relation's `source` and `target` are node
ids, a read's `consumer` a node or relation id), a relation row carries its matrix `row` and
`column`, and a node row its `equation` and `provenance` (a dose modifier's; `null` on every other
node). The tables hold nothing the map does not, and `model_map::read` puts them back into the map
they were printed from (a test holds the round trip over every fixture, under both profiles).

In R, `mantra_model_map_tables(mantra_model_show(model, view = "map", format = "tables"))`
returns them as a named list of data frames, one per list, in the binary's row order, with `NA`
for `null`, integer indices, the header (schema, model, semantic hash, component, profile,
direction) as attributes, and an empty list as a data frame with its columns and no row. It computes
nothing: the R package's `test-model-map.R` holds its columns to the schema and its rows and ids to
the binary's.

The tables moved to `v1alpha2` with the map (decision 8): a node row gained two fields, a list
(`node_reads`) was added and one (`relation_details`) removed, which is a change of wire shape
whatever the schema enumerates (the role and kind fields are strings, so the new role and kind
alone would not have been). `mantra.model-map-tables/v1alpha1` is a read-only migration input under
the same rule as the map (`schemas/model-map-tables-v1alpha1.schema.json`): its rows are put back
into the v1alpha1 map they were printed from, which is then migrated.

## The figure

`mantra plot model-map MODEL` writes the structural matrix and its ledger as a
`mantra.plot-spec/v1alpha2` figure, which `mantra plot render` draws as SVG or PNG like every
other figure (`docs/plotting.md`): one drawing path, byte-reproducible, a theme, the footer, and the
map's provenance in the SVG's `<metadata>` (model id and semantic hash, the package file's digest,
the builder; the layers' statistic record names the map schema, profile, direction and component).
It is a plot-spec figure, not a renderer of its own: two discrete scales (rows `source (row)`,
columns `target (column)`, each level the node's number and name), a polygon square per cell placed
by band offsets (the empty ones outlined and painted over the panel's grid, the diagonal shaded, a
relation's cell filled by its kind's colour slot), the cell text (display ids, or the role letter on
the diagonal) as a text layer, and the ledger (nodes with a dose modifier's equation, details and
annotations, relations with equations and annotations, then what is not drawn) as the figure's
notes. `mantra plot model-map` also reads a map document (`mantra.model-map/v1alpha2`, a v1alpha1
map migrated on reading, or either version's tables) and draws it as it draws the model it was
projected from. The figure's
`labels` table holds each cell's text and relation ids, so exporting the tables exports exactly
what is drawn.

A kind has one colour in every map: the fill levels are the kinds the component's family can have,
in fixed slots within the five qualitative colours a theme has after its ink
(`model_map::colour_slots`):

| Slot | Closed-form kernel | `generic_ode` | `generic_ode` with declared reactions |
|---|---|---|---|
| 1 | `input` | `input` | `input` |
| 2 | `transfer` | `state_dependency` | `transfer or state_dependency` |
| 3 | `derive` | `derive` | `derive` |
| 4 | `observe` | `observe` | `observe` |
| 5 | `removal or modify` | `modify` | `removal or modify` |

A transfer and a state dependency share a slot, and the legend names the one a map has. Only a
`generic_ode` with declared reactions (issue #329) has both, its reactions' transfers and removals
beside its derivatives' state dependencies; its legend names both pairs, and a cell's text (its
relations' display ids) tells them apart. Seven kinds and five colours leave one more pair: `modify` takes the fifth slot in every
family, which a closed-form map shares with `removal`. The two meet in one map, so the legend names
both, and a reader tells them apart by place and letter: a `modify` cell is in a dose modifier's row
(`[M]` on its diagonal) and an input's column, a removal in the sink's column (`[X]`). No colour
beyond the theme's palette is added, so no other figure moves. With
`--tile-columns N --tile K` the figure is tile `K` of bands of `N` whole columns in the map's order,
its title naming the columns and a note its neighbours; a tile leaves out the rows with nothing in
its columns and says how many. The renderer refuses a size too small for the ledger by name
(`validation/model_map` renders each figure at the first height that fits). The dependency matrix
is not drawn as a figure.

## Width and size

A matrix is quadratic. Where it is wider than `--width` (default 100), the text rendering prints
it in **tiles** of whole columns (issue #334): bands of consecutive columns in the matrix's own
order, each as wide as fits, every tile headed by its column range and its neighbours, and every
row printed by its own number so a row can be found in any tile. A row with nothing in a tile's
columns (its diagonal included) is left out of that tile, and the tile says how many were:

```text
tile 1 of 2: columns 1-10 (next: tile 2, columns 11-19)
                   | 1   2   3   4   5   6   7   8   9   10
-----------------------------------------------------------
 1 amount          | [M] .   .   .   .   M1  M2  .   .   .
 ...
(8 rows have nothing in these columns)

tile 2 of 2: columns 11-19 (previous: tile 1, columns 1-10)
```

The order is the compiled order, never a bandwidth-reducing one: an added state shifts the columns
after it and moves no earlier one, so a tile of yesterday's map is still where a reader left it (a
test adds a state and holds every earlier node in place). Where not even one column fits beside the
row labels, the text rendering prints the same cells as a coordinate list in the same order, and
says so; the ledgers are identical at every width, and no relation is dropped:

```text
the matrix is wider than 20 columns; the same cells as a coordinate list:
  1 amount -> 6 iv:                       M1
  1 amount -> 7 extravascular:            M2
  2 rate -> 6 iv:                         M3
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
kinds) and holds the invariants on each. Issue #334 added:

| Wrong map | Test |
|---|---|
| A tile drops or moves a cell | the platelet model's tiles at 60 columns read back (by each row's own number and the tile's header) to the map's cells, every matrix line within the width, the neighbours named; an added state moves no earlier node |
| A dependency read that skips an individual parameter or invents one | the oral model's reads are exactly ten, each with its `via`; rows in declared order, columns in matrix order; the structural part unchanged |
| A dependency matrix the text misprints | the platelet model's matrix read back from the text, whole and tiled |
| A dose modifier lost or misattributed | the lagged oral ODE's lag is a node with its expression, its individual parameter as `reads` and a `modify` relation in its row and the input's column, the input relation keeping no read of it; the record's amount and bioavailability are nodes with their defaults; the late depot's release window modifies that depot alone and says so, a quantity every landing shares is one node; the platelet model's model-sourced amount and bioavailability; the oral route reads no rate or duration; every modifier's equation is on its ledger line |
| A modifier that is not a consumer | the lagged oral ODE's lag is the dependency matrix's first column and reads `ALAG` and `ETA_ALAG` through `ALAG_i`; no input relation reads it |
| A network that hides its reads | the hybrid ODE's `d(Central)/dt` reads `RENAL` and every free weight `via network:FLUX.RATE`, nothing synthetic surfacing; a network added to `d(Depot)/dt` on `Peripheral` gives `state_dependency:Peripheral->Depot`, absent without it; both derivatives print the call as written; a network an individual parameter calls is a step after it |
| An event or clock drawn as a relation | the rescue rule's dose annotates `input:iv`, a reset annotates exactly its state and adds no relation, a clock-reading readout is annotated, and a clock-reading dose amount annotates its modifier node, not the input relation |
| A migration that changes a map | every committed v1alpha1 map (`validation/model_map/fixtures/v1alpha1/`), under both profiles, and two fixtures' v1alpha1 tables read to the v1alpha2 map of the same model, field for field; every fixture's map reads back from its JSON and its tables under both profiles |
| A migration that guesses | an annotation or a dependency read a v1alpha1 input relation's quantities could each carry is refused by name, as are an unknown detail line, a detail on another kind of relation, an unknown version, role, kind or input role, and a map whose relations or reads name what it lacks |
| An omission no fixture reaches | a closed-form model with a model event is `lowered_component`; a `same` relation gives `parameter_relations` |
| Tables that lose or reshape a row | node, relation, detail, read and dependency row counts are the map's; the relation rows' cells are the map's; a dose modifier's row carries its equation and provenance and no other row does; every row of a list has the same fields |
| A figure that misplaces a cell | `crates/mantra-plot/tests/model_map.rs`: the cells read back from the figure's table and from the rendered SVG (each cell text placed against the axis labels by coordinates) are the map's, for four fixtures and for each tile of the platelet model; the PNG is the same bytes twice |
| A kind with two colours, or a colour without a name | every kind has a slot, the same in both families wherever it is in both; a `modify` cell is filled at `removal or modify` in a closed-form map and `modify` in a `generic_ode` one, and the legend lists the five levels; a migrated v1alpha1 map draws the same figure, tile for tile |

`validation/model_map/README.md` is the study: thirteen committed fixtures (all seven component
kinds), each map read back from its JSON, tables, ASCII, Unicode, tiled and list text, figure and
SVG by parsers written in Python, and from the figures `mantra plot model-map` draws from the
fixture's committed v1alpha1 documents; the dependency matrix from the text; every figure rendered
twice.

## Issue #334: the decisions

The issue's research proposed the conservative choice for each of eight questions; the owner
confirmed six and changed two. As decided:

1. **Figure** (confirmed): a `mantra.plot-spec` figure of existing geometries (polygons, text) on
   two discrete scales, drawn by the one renderer; no renderer of the map's own and no new
   geometry. The ledger is the figure's notes.
2. **Colours** (confirmed): fixed slots per component family, so a kind has one colour in every
   map; a transfer and a state dependency share one, never meeting in one map. With decision 6's
   `modify` kind, it takes the fifth slot in every family and shares it with `removal` in a
   closed-form map, the legend naming both (the slot table under "The figure").
3. **Tables** (confirmed): produced by the binary (`--format tables`), one list of flat rows per
   entity, ids as the join keys, `null` for an absent value; R's data-frame conversion belongs to
   the R package.
4. **Dependency profile** (confirmed): a second matrix of inputs by consumers, not nodes added to
   the structural matrix (which stays as it was); individual parameters are `via` steps, not rows;
   an input nothing reads is not listed.
5. **Large models** (confirmed): tiles of whole columns in the compiled order, never a
   bandwidth-reducing reorder; each tile names its column range and its neighbours; a row empty in
   a tile is left out and counted; the coordinate list stays the fallback where one column does
   not fit.
6. **Dose modifiers** (changed): nodes of the matrix, not `details` of the input relation. Every
   dose quantity a route reads, supplied by the model or the record, is a `dose_modifier` node
   (`M` on the diagonal) with its expression text as `equation`, the ids it names as `reads`, and
   its provenance, and a `modify` relation (`M`) into the input node of each route it modifies; one
   node per distinct quantity, shared across routes where it is the same; rate and duration only
   for routes that take a finite-duration dose. The lane comes before the inputs. The dependency
   profile reads a modifier as a consumer like any other, and no relation has `details` any more
   ("Dose modifiers as nodes").
7. **Not-drawn codes** (confirmed): annotations on existing nodes and relations (the table under
   "What is not drawn"); every code stays in the omissions list; no relation for an event, a
   reset, a clock or a processed value; time-variation of a covariate is not stated.
8. **Wire shape** (changed): the map is `mantra.model-map/v1alpha2`, and `v1alpha1` a read-only
   migration input with its schema kept, read by `model_map::read` and migrated losslessly where
   the document says who reads what (refused by name where it does not). The tables follow the same
   rule, `mantra.model-map-tables/v1alpha2` with `v1alpha1` read-only, since their rows changed
   shape. The reader's entry point is `mantra plot model-map`.

## Open

- The TUI view (`mantra ui`'s `M` / `model map`, `docs/tui.md`) shows the structural map and its
  tiles at the panel's width; it does not offer the dependency profile.
- The dependency matrix as a figure; a routed or fixed-layout drawing for small mammillary models.
- Hierarchy (a composed model's children as blocks of the matrix).
- No user study of how readers use the matrix.
