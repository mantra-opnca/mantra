# Model maps (issues #223 and #334)

Status: research record, **proposed for owner review**. It records what issue #223's research
chose, what is implemented (`mantra-authoring`'s `model_map.rs`, `mantra model show --view map`),
what issue #334 added beside it (a graphical export, flat tables, a dependency profile, tiles, dose
modifiers and annotations; "Issue #334: the decisions" lists every choice it made), and what is
still open. Nothing here changes the model grammar, a model package or its semantic hash.

```sh
mantra model show MODEL --view map                      # 7-bit ASCII
mantra model show MODEL --view map --charset unicode
mantra model show MODEL --view map --width 60           # tiles of whole columns where the matrix is wider
mantra model show MODEL --view map --format json        # mantra.model-map/v1alpha1
mantra model show MODEL --view map --format tables      # mantra.model-map-tables/v1alpha1
mantra model show MODEL --view map --profile dependency # with the dependency matrix
mantra plot model-map MODEL --output map.figure.json    # the matrix and ledger as a figure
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
- Added by issue #334, every one optional and omitted where empty, so a structural map without
  them is byte-for-byte what it was and the schema version stays `v1alpha1`: a relation's
  `details` (an input relation's dose modifiers) and `annotations`, a node's `annotations`, and the
  map's `dependencies` (the dependency profile, present exactly when `profile` is `dependency`).
  An annotation is `code` and `text`. A relation's `reads` now also names the ids its details read.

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

## Dose modifiers in the ledger

An input relation says which route lands in which compartment. Issue #334 adds, as the relation's
`details`, what the model does to each dose of that route, read from the same declarations the
engine reads (`ScientificModel::dose_sources_for`, a depot's `release`, an absorption submodel's
slots), each with its expression text:

```text
I1  input  1 extravascular -> 3 depot
                                  lag = ALAG_i = ALAG * exp(ETA_ALAG)
                                  from the dose record: amount, bioavailability (bioavailability 1 and lag 0 where it gives none)
```

A slot the model sources (`individual` or `literal`) is a line `slot = ID = expression`; every
slot left to the record is listed once as `from the dose record`, with the record's defaults; a
rate and a duration are listed only for a route that takes a finite-duration dose. A depot's
release window, a lag spread's width and a transit history's own bioavailability are lines of
their own. A closed-form absorption submodel other than transit declares every dose slot itself,
so its relation lists the submodel's slots instead. The ids a detail reads are in the relation's
`reads`. A model event's generated dose is an annotation on the input node (above), not a detail.

## The dependency profile

`--profile dependency` adds a second matrix (`dependencies` in the JSON) beside the structural
one, which it leaves exactly as it was (a test holds the nodes and relations equal): its rows are
the **inputs**, population parameters in declared order, then random effects in declared order,
then covariates by name, and its columns the **consumers**, the nodes and relations whose equation
reads any, in the structural matrix's order (each node, then the relations of its row). A cell is
filled where the consumer reads the input, directly or through individual parameters, and each
read names the individual parameters it passes through (`via`), so the individual parameters
themselves are not rows (the omission `dependency_profile` says so). A residual parameter is read
by its endpoint's `observe` relation; a `generic_ode` state's derivative, a readout's expression
and an individual initial value are read by their node; an `omega` leaf is an input of its own
(`parameter:omega[ROW,COL]`). Direction: `row_input_to_column_consumer`.

```text
              | D1 R1 T1 O1
---------------------------
 1 CL         | .  x  .  .
 2 V          | x  x  .  .
 ...
 6 ETA_CL     | .  x  .  .
```

The text rendering numbers a node column by its matrix number and a relation column by its display
id, tiles the matrix as the structural one, and lists the inputs with their details (a parameter's
role and unit, an effect's block and level, a covariate's declared imputation) and every read with
its `via`.

## Tables

`--format tables` prints `mantra.model-map-tables/v1alpha1` (`schemas/model-map-tables.schema.json`):
the map as lists of flat rows, one per node, relation, omission, node or relation detail line,
relation read, annotation, dependency input, input detail, dependency read and `via` step. Every
field is a scalar and every row carries every field (`null` where it has no value), so each list is
a data frame as it stands; the ids are the join keys (a relation's `source` and `target` are node
ids, a read's `consumer` a node or relation id), and a relation row carries its matrix `row` and
`column`. The tables hold nothing the map does not.

## The figure

`mantra plot model-map MODEL` writes the structural matrix and its ledger as a
`mantra.plot-spec/v1alpha2` figure, which `mantra plot render` draws as SVG or PNG like every
other figure (`docs/plotting.md`): one drawing path, byte-reproducible, a theme, the footer, and the
map's provenance in the SVG's `<metadata>` (model id and semantic hash, the package file's digest,
the builder; the layers' statistic record names the map schema, profile, direction and component).
It is a plot-spec figure, not a renderer of its own: two discrete scales (rows `source (row)`,
columns `target (column)`, each level the node's number and name), a polygon square per cell placed
by band offsets (the empty ones outlined and painted over the panel's grid, the diagonal shaded, a
relation's cell filled by its kind), the cell text (display ids, or the role letter on the
diagonal) as a text layer, and the ledger (nodes with details and annotations, relations with
equations, details and annotations, then what is not drawn) as the figure's notes. The figure's
`labels` table holds each cell's text and relation ids, so exporting the tables exports exactly
what is drawn.

A kind has one colour in every map: the fill levels are the kinds the component's family can have,
in fixed slots (`input`, `transfer` or `state_dependency`, `derive`, `observe`, then `removal` for a
closed-form kernel), within the five qualitative colours a theme has after its ink. A transfer and a
state dependency share a slot because no map has both, and the legend names the one it has. With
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
tile 1 of 2: columns 1-10 (next: tile 2, columns 11-14)
                 | 1   2   3   4   5   6   7   8   9   10
---------------------------------------------------------
 1 iv            | [I] .   I1  .   .   .   .   .   .   .
 ...
(2 rows have nothing in these columns)

tile 2 of 2: columns 11-14 (previous: tile 1, columns 1-10)
```

The order is the compiled order, never a bandwidth-reducing one: an added state shifts the columns
after it and moves no earlier one, so a tile of yesterday's map is still where a reader left it (a
test adds a state and holds every earlier node in place). Where not even one column fits beside the
row labels, the text rendering prints the same cells as a coordinate list in the same order, and
says so; the ledgers are identical at every width, and no relation is dropped:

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
kinds) and holds the invariants on each. Issue #334 added:

| Wrong map | Test |
|---|---|
| A tile drops or moves a cell | the platelet model's tiles at 60 columns read back (by each row's own number and the tile's header) to the map's cells, every matrix line within the width, the neighbours named; an added state moves no earlier node |
| A dependency read that skips an individual parameter or invents one | the oral model's reads are exactly ten, each with its `via`; rows in declared order, columns in matrix order; the structural part unchanged |
| A dependency matrix the text misprints | the platelet model's 31 x 14 matrix read back from the text, whole and tiled |
| A dose modifier lost or misattributed | the lagged oral ODE's lag with its expression, the late depot's release window, the platelet model's model-sourced amount and bioavailability, the oral route's record slots without rate or duration |
| An event or clock drawn as a relation | the rescue rule's dose annotates `input:iv`, a reset annotates exactly its state and adds no relation, a clock-reading readout and dose are annotated |
| An omission no fixture reaches | a closed-form model with a model event is `lowered_component`; a `same` relation gives `parameter_relations` |
| Tables that lose or reshape a row | node, relation, detail, read and dependency row counts are the map's; the relation rows' cells are the map's; every row of a list has the same fields |
| A figure that misplaces a cell | `crates/mantra-plot/tests/model_map.rs`: the cells read back from the figure's table and from the rendered SVG (each cell text placed against the axis labels by coordinates) are the map's, for four fixtures and for each tile of the platelet model; the PNG is the same bytes twice |

`validation/model_map/README.md` is the study: thirteen committed fixtures (all seven component
kinds), each map read back from its JSON, tables, ASCII, Unicode, tiled and list text, figure and
SVG by parsers written in Python, the dependency matrix from the text, every figure rendered twice.

## Issue #334: the decisions

Each is the conservative choice the issue asked for, recorded for the owner to confirm:

1. **Figure**: a `mantra.plot-spec` figure of existing geometries (polygons, text) on two discrete
   scales, drawn by the one renderer; no renderer of the map's own and no new geometry. The ledger
   is the figure's notes.
2. **Colours**: fixed slots per component family, so a kind has one colour in every map; a transfer
   and a state dependency share one, never meeting in one map.
3. **Tables**: produced by the binary (`--format tables`), one list of flat rows per entity, ids as
   the join keys, `null` for an absent value; R's data-frame conversion belongs to the R package.
4. **Dependency profile**: a second matrix of inputs by consumers, not nodes added to the
   structural matrix (which stays as it was); individual parameters are `via` steps, not rows; an
   input nothing reads is not listed.
5. **Large models**: tiles of whole columns in the compiled order, never a bandwidth-reducing
   reorder; each tile names its column range and its neighbours; a row empty in a tile is left out
   and counted; the coordinate list stays the fallback where one column does not fit.
6. **Dose modifiers**: `details` of the input relation with expression text; every record-supplied
   slot listed once; rate and duration only for routes that take a finite-duration dose.
7. **Not-drawn codes**: annotations on existing nodes and relations (the table under "What is not
   drawn"); every code stays in the omissions list; no relation for an event, a reset, a clock or a
   processed value; time-variation of a covariate is not stated.
8. **Wire shape**: every addition optional and omitted where empty, so `mantra.model-map/v1alpha1`
   is kept; the tables are their own `v1alpha1` schema.

## Open

- R-shaped tables in R: the binary prints them (`--format tables`) and the generated
  `mantra_model_show()` returns them as parsed JSON once regenerated; turning each list into a data
  frame belongs to the R package (`bindings/r`), whose working tree was not available to issue
  #334. The TUI view (`mantra ui`'s `M` / `model map`, `docs/tui.md`) shows the structural map and
  its tiles at the panel's width; it does not offer the dependency profile.
- The dependency matrix as a figure; a routed or fixed-layout drawing for small mammillary models.
- Hierarchy (a composed model's children as blocks of the matrix).
- No user study of how readers use the matrix.
