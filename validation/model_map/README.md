# Model map renderers and profiles (issue #334)

A model map (`docs/model-map.md`) is presentation data projected from a compiled plan, and every
rendering is read from the one `ModelMap`. This study holds the renderings to that: for each
committed fixture below it projects the map through the binary and reads the cells back from every
rendering with parsers of its own, written here in Python and sharing no code with the renderers:

- the JSON (`--format json`), the reference;
- the flat tables (`--format tables`), from each relation row's `row` and `column`;
- the 7-bit ASCII and the Unicode matrix at full width;
- the ASCII text at 60 columns, where a wider matrix is printed as tiles of whole columns in the
  map's order, and at 20 columns, where not even one column fits and the cells are a coordinate
  list;
- the figure `mantra plot model-map` writes (its `labels` table), and the SVG `mantra plot render`
  draws from it, each cell's text placed against the axis labels by its coordinates alone. The
  platelet model is drawn as tiles of seven columns, and the union of its tiles is read;
- the figures the same command draws from the fixture's committed `mantra.model-map/v1alpha1`
  documents ([`fixtures/v1alpha1/`](fixtures/v1alpha1/): its structural map, its dependency map
  and, for two fixtures, its v1alpha1 tables, printed by the binary before v1alpha2), which it
  migrates on reading: each document's figure must hold the same cells, and those the v1alpha2
  JSON's. The Rust tests hold the migrated maps equal to the v1alpha2 projection field for field
  (`crates/mantra-authoring/src/model_map/tests.rs`).

Each reading must be the JSON's cells, exactly. The dependency profile's matrix is read back from
the text at full and at 60 columns against the JSON's reads. Every figure is rendered twice as SVG
and PNG and the bytes compared, and the package file is checked unchanged with the map naming the
package's own semantic hash (`mantra model check`). The ASCII maps are under [`maps/`](maps/), each
with its dependency profile beside it.

```sh
just model-map-evidence    # a few seconds; part of `just validation`
```

<!-- summary:start -->
|  |  |
|---|---|
| Committed fixtures mapped | 13 |
| Component kinds reached | 7 of 7 |
| Readings of the cells (JSON tables, ASCII, Unicode, narrow, list, figure, SVG) | 91 / 91 equal to the JSON's |
| Dependency matrices read back from the text (full and narrow width) | 26 / 26 equal to the JSON's reads |
| Renders the same bytes twice (SVG and PNG) | 28 / 28 |
| Package unchanged, map names its semantic hash | 13 / 13 |
| MANTRA revision | `d7c77ef02e` |
<!-- summary:end -->

## Every rendering, read back

<!-- readings:start -->
| Fixture | Cells | SVG | ascii at 20 width | ascii at 60 width | ascii at full width | figure table | tables | unicode at full width |
|---|---:|---|---|---|---|---|---|---|
| `oral_one_compartment` | 5 | equal (1 figure(s)) | equal (list) | equal (matrix) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `michaelis_menten` | 4 | equal (1 figure(s)) | equal (list) | equal (matrix) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `zero_order` | 4 | equal (1 figure(s)) | equal (list) | equal (matrix) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `mammillary_multi_route` | 12 | equal (1 figure(s)) | equal (list) | equal (2 tiles) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `mammillary_complex` | 8 | equal (1 figure(s)) | equal (list) | equal (matrix) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `transit_savic` | 7 | equal (1 figure(s)) | equal (list) | equal (matrix) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `enterohepatic` | 13 | equal (1 figure(s)) | equal (list) | equal (2 tiles) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `tmdd` | 11 | equal (1 figure(s)) | equal (list) | equal (matrix) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `lagged_oral_ode` | 4 | equal (1 figure(s)) | equal (list) | equal (matrix) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `group_occasion` | 4 | equal (1 figure(s)) | equal (list) | equal (matrix) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `event_rescue` | 3 | equal (1 figure(s)) | equal (list) | equal (matrix) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `clock_readout` | 4 | equal (1 figure(s)) | equal (6 tiles) | equal (matrix) | equal (matrix) | equal (1 figure(s)) | equal (rows) | equal (matrix) |
| `platelet` | 18 | equal (2 figure(s)) | equal (list) | equal (2 tiles) | equal (matrix) | equal (2 figure(s)) | equal (rows) | equal (matrix) |
<!-- readings:end -->

## What each map holds

The dose modifiers are the `dose_modifier` nodes (`[M]`), one for each distinct dose quantity a
route reads: which the model sources and with what expression, which the record supplies, a
release window, a lag spread; each has a `modify` relation (`M`) into the input node of every route
it modifies, so the second count is the first's routes. The annotations are what the map states on a node or relation without drawing it: a model event's dose
on its route's input node, a clock read by an equation. A model's mixture, occasion and group
structure stays a "not drawn" code; the dependency profile states each random effect's level.

<!-- fixtures:start -->
| Fixture | Model | Kind | Nodes | Relations | Dose-modifier lines | Dependency matrix | Annotations | Not drawn |
|---|---|---|---:|---:|---:|---|---|---|
| `oral_one_compartment` | `fixtures/one_compartment_oral.model.json` | `one_compartment_linear` | 6 | 5 | 1 | 8 x 4, 10 reads | none | `structural_profile` |
| `michaelis_menten` | `fixtures/one_compartment_michaelis_menten_multi_dose.model.json` | `one_compartment_michaelis_menten` | 5 | 4 | 1 | 5 x 3, 6 reads | none | `structural_profile` |
| `zero_order` | `fixtures/one_compartment_zero_order_elimination_multi_dose.model.json` | `one_compartment_zero_order_elimination` | 5 | 4 | 1 | 4 x 3, 5 reads | none | `structural_profile` |
| `mammillary_multi_route` | `fixtures/mammillary_multi_route_depot.model.json` | `mammillary_linear` | 10 | 12 | 2 | 12 x 10, 19 reads | none | `structural_profile` |
| `mammillary_complex` | `fixtures/mammillary_complex_transit_late_depot.model.json` | `mammillary_linear` | 7 | 8 | 3 | 12 x 8, 18 reads | none | `absorption_history_not_addressable`, `structural_profile` |
| `transit_savic` | `fixtures/two_compartment_transit_savic.model.json` | `transit_absorption_linear` | 7 | 7 | 2 | 12 x 7, 21 reads | none | `absorption_history_not_addressable`, `structural_profile` |
| `enterohepatic` | `fixtures/parent_metabolite_enterohepatic.model.json` | `matrix_exponential` | 11 | 13 | 2 | 14 x 11, 17 reads | none | `structural_profile` |
| `tmdd` | `validation/global_start/fixtures/full_tmdd.model.json` | `generic_ode` | 7 | 11 | 1 | 10 x 5, 14 reads | none | `generic_ode_flows_not_inferred`, `structural_profile` |
| `lagged_oral_ode` | `validation/model_composition/fixtures/pk_oral_lagged.model.json` | `generic_ode` | 5 | 4 | 2 | 8 x 5, 11 reads | none | `generic_ode_flows_not_inferred`, `structural_profile` |
| `group_occasion` | `fixtures/one_compartment_iv_bolus_group_iov.model.json` | `one_compartment_linear` | 5 | 4 | 1 | 6 x 3, 7 reads | none | `structural_profile`, `occasion_effects`, `group_effects` |
| `event_rescue` | `validation/model_events/fixtures/reached.model.json` | `generic_ode` | 4 | 3 | 2 | 6 x 2, 6 reads | `model_event_dose`, `reads_clock` | `generic_ode_flows_not_inferred`, `structural_profile`, `clocks`, `model_events` |
| `clock_readout` | `validation/clocks/fixtures/one_value.model.json` | `generic_ode` | 6 | 4 | 2 | 6 x 4, 6 reads | `reads_clock` | `generic_ode_flows_not_inferred`, `structural_profile`, `clocks` |
| `platelet` | `validation/model_events/fixtures/platelet.model.json` | `generic_ode` | 14 | 18 | 8 | 31 x 14, 77 reads | none | `generic_ode_flows_not_inferred`, `structural_profile`, `clocks`, `model_events` |
<!-- fixtures:end -->

## Figures

The figure is the specification's own geometries on two discrete scales (`docs/plotting.md`):
every cell an outlined square, the diagonal shaded and lettered by role, a relation's cell filled
by its kind's fixed colour slot (a `modify` cell shares the fifth slot with `removal` in a
closed-form map, and the legend names both), the display ids as text, and the ledger as the
figure's notes. Each is rendered at the
first height its ledger fits (the renderer refuses a smaller size by name). Only the gallery's
PNGs are committed; every SVG is.

<!-- figures:start -->
| Figure | Rows x columns | Ledger notes | Size (CSS px) | SVG / PNG bytes | Same bytes twice | PNG committed |
|---|---:|---:|---|---:|---|---|
| `oral_one_compartment` | 6 x 6 | 13 | 760 x 660 | 19,203 / 94,804 | yes / yes | yes |
| `michaelis_menten` | 5 x 5 | 11 | 760 x 610 | 16,240 / 86,449 | yes / yes | SVG only |
| `zero_order` | 5 x 5 | 11 | 760 x 610 | 16,231 / 86,821 | yes / yes | SVG only |
| `mammillary_multi_route` | 10 x 10 | 24 | 1000 x 860 | 37,424 / 154,217 | yes / yes | SVG only |
| `mammillary_complex` | 7 x 7 | 18 | 790 x 710 | 25,796 / 139,944 | yes / yes | SVG only |
| `transit_savic` | 7 x 7 | 17 | 790 x 710 | 24,828 / 129,226 | yes / yes | SVG only |
| `enterohepatic` | 11 x 11 | 26 | 1070 x 910 | 42,546 / 169,123 | yes / yes | yes |
| `tmdd` | 7 x 7 | 21 | 790 x 710 | 25,585 / 128,420 | yes / yes | yes |
| `lagged_oral_ode` | 5 x 5 | 12 | 760 x 610 | 16,758 / 96,472 | yes / yes | SVG only |
| `group_occasion` | 5 x 5 | 13 | 760 x 610 | 16,794 / 93,986 | yes / yes | SVG only |
| `event_rescue` | 4 x 4 | 12 | 760 x 560 | 16,746 / 121,057 | yes / yes | SVG only |
| `clock_readout` | 6 x 6 | 14 | 760 x 660 | 19,815 / 103,548 | yes / yes | SVG only |
| `platelet_tile_1` | 8 x 7 | 23 | 790 x 760 | 32,304 / 210,775 | yes / yes | yes |
| `platelet_tile_2` | 9 x 7 | 26 | 790 x 810 | 33,438 / 202,810 | yes / yes | SVG only |
<!-- figures:end -->

<!-- gallery:start -->
**`oral_one_compartment`**

![model map oral_one_compartment](assets/oral_one_compartment.png)

**`enterohepatic`**

![model map enterohepatic](assets/enterohepatic.png)

**`tmdd`**

![model map tmdd](assets/tmdd.png)

**`platelet_tile_1`**

![model map platelet_tile_1](assets/platelet_tile_1.png)
<!-- gallery:end -->

## What this does not show

- No user study: whether a reader finds the matrix faster than a drawn diagram is not measured.
- The dependency profile is not drawn as a figure; its text, JSON and tables are the renderings.
- A wider model than the platelet model's nineteen nodes is exercised by the tiling tests in
  `crates/mantra-authoring/src/model_map/tests.rs`, not by a committed fixture: none is larger.

<!-- evidence-tier: full -->
