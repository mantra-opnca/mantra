# Plotting: the figure specification, builders, renderers and themes

Issue #87. MANTRA draws its routine scientific figures itself, from verified run artifacts, without a
plotting detour, and every figure keeps the numbers and definitions it was drawn from. Three layers,
one dependency direction:

```text
run artifacts (bundles, reports, event documents)
      │  read by
      ▼
builders            crates/mantra-plot          compute any summary once, record it on the layer
      │  write
      ▼
figure              crates/mantra-plot-spec     mantra.plot-spec/v1alpha2: data, layers, scales,
      │                                         facets, notes, provenance; no model or renderer
      │  read by
      ▼
renderers           crates/mantra-plot-render   SVG and PNG (one drawing path)
                    crates/mantra-tui           the terminal's braille canvas (the flat view)
```

`mantra-plot-spec` depends on no model, engine, builder or renderer crate, and `mantra-plot-render` on
the spec only (`the_specification_and_the_renderer_depend_on_no_model_engine_or_builder_crate`).
Evidence: `validation/plotting/README.md`.

## 1. The figure (`mantra.plot-spec/v1alpha2`)

A figure is:

- **tables**: named, columnar, typed columns: `number` (`null` where a record has no finite value),
  `text`, and `category` with its declared level order. A column's `role` keeps a mark's record
  identity: `subject`, `source_row`, `replicate`, `endpoint`, or a `label` an inspector prints. Every
  value a figure shows is in a table, so exporting the tables exports exactly what was drawn.
- **layers**: each draws one table with a geometry (`point`, `line`, `step`, `bar`, `tick`, `ribbon`,
  `error_bar`, `area`, `rect`, `segment`, `text`, `polygon`, `field`, `vector`, `surface`, `reference`), a `mapping` from aesthetics
  (`x`, `y`, `xmin`/`xmax`, `ymin`/`ymax`, `xend`/`yend`, `group`, `label`, the position offsets
  `x_offset`/`y_offset`, `fill`, a vector layer's components `u`/`v` and row `id`, and a surface's
  height `z`) to columns, a `role` (what the marks
  stand for: `observed`, `censored`, `predicted`, `simulated_statistic`, ...; one glyph, colour and dash
  per role everywhere), a `stat` record (the transform a builder computed, with its algorithm and
  parameters; `identity` for data as it is), a `position` record where its offsets come from a
  position adjustment (`jitter` with its seed and width, `dodge`, `stack`, `beeswarm`: offsets move
  marks, never values, in the scale's plotted coordinate: data units on a linear scale, decades on a
  log scale, band widths on a discrete one), a fill `opacity` and an `outline_opacity` where it
  declares them (on any filled region, a polygon, ribbon, area, bar or rectangle, either may be
  zero: a transparent fill draws the outline alone, in the fill's colour, so a group told apart by
  fill stays told apart), `occlude` (filled regions painted with the panel's colour and outlined in
  their own, so each later region hides what it covers and every outline stays readable), `tiled`
  (polygon groups that are non-overlapping pieces of regions, drawn one path per fill so no seam
  shows; see "Contour and field views") and,
  wherever it draws an interval, an `interval` definition.
- **an interval definition**: its description, source, nominal level, the chart or scale it was formed
  on, and its `qualification`: `qualified`, `unqualified` with the reason (a ridged metric, failed
  draws), or `not_stated`. A renderer prints every definition with its qualification on the figure,
  and draws an interval that is not qualified dashed, so a ridged covariance interval never reads as a
  qualified one.
- **scales** for x and y: `continuous` (label, unit, `linear`/`log10`/`sqrt` transform, declared limits
  and breaks, `numbers` for a number format of its own (section 4), `reverse` to draw it high to low: time running down a page) or `discrete` (label and level order, drawn from the origin: left to right on x, top to
  bottom on y).
- **a facet**, optionally: `grid` (a row and/or a column variable) or `wrap` (one or more variables in
  a number of columns), each variable a category or text column with its level order, `fixed`,
  `free_x`, `free_y` or `free` scales, and an empty-panel policy (`show`, labelled empty, or `drop`).
  A table without a facet variable's column is drawn in every panel (a reference, a shared summary).
  Facet values come from the tables, never inferred.
- **a fill scale**, where a layer maps `fill`: `continuous` (the theme's sequential or diverging
  palette over declared limits or the data's range, a diverging one centred on a declared midpoint;
  drawn with a colour bar; optionally a `transform`, level `breaks`, `steps` and an `out_of_range`
  rule, see "Contour and field views") or `discrete` (categories in level order through the qualitative palette,
  from its second colour, the first being the ink). A region whose fill value is absent is drawn
  unfilled, and text over a fill takes black or white, whichever contrasts more.
- **an aspect** (issue #360), optional: `equal` draws one unit of x's plotted coordinate as long as one
  unit of y's, so a circle in data space is a circle on the page. It needs two continuous scales on
  one transform and a facet with fixed scales (each refused by name otherwise). The renderer shrinks
  every panel along one side to hold it and centres the panel block where the panels would have been;
  it never widens a domain, declared or padded, and each panel's group carries `data-aspect` and
  `data-pixels-per-unit`. The terminal's flat view cannot keep it and says so in its notes. Absent, each
  axis is sized to its space and the figure is the figure it was, to the byte. `mantra plot slice
  --aspect equal` declares it on a surface over two coordinates of one chart (the report records each
  axis's chart and no unit, so the figure's notes say the equality is the request's); refused on a
  curve, on two charts, and on a geometry report.
- **notes** (facts printed beside the figure: `3 missing records are not drawn`), **panel notes**
  (a panel's own counts, printed in its strip), **annotations** in data coordinates.
- **provenance**: the model id and semantic hash, events fingerprint, bundle, run, attempt and project
  revision ids, the objective or simulation definition, the request digest, the builder and its
  version, the subject or endpoint shown, and every source artifact read with its byte digest.
- **extensions**: `{capability: "name/vN", required, payload}`. A reader refuses a required capability
  it does not know, by name; it may ignore an optional one.

`Figure::digest` is the SHA-256 of the figure's canonical JSON (RFC 8785): its scientific identity,
apart from any rendering of it.

### Validation

`Figure::problems` lists every way a figure breaks the specification, each with the path of its field:
an unknown table or column, a column whose length is not its table's, a number on a discrete scale or
text on a continuous one, a value outside a discrete scale's or a facet's levels, a geometry missing a
column it reads, an interval drawn with no definition, a level outside (0, 1), duplicate ids, an aspect its
scales or facet cannot hold, a required extension the reader does not know. `read_figure` reads a document of any known version, migrates it,
and refuses it with those problems; `mantra plot validate` prints them.

### Writing one

A figure no builder draws can be written as text: a `.mantra` document that begins with `Plot`
([`model-text.md`](model-text.md) "Figures", issue #516), built by `mantra dsl build`. Its tables come from the
document, a CSV file or a finished fit. A `Build` of a model document can also name the figures that accompany its
fit, which `mantra dsl fit` draws.

### Version 1alpha1

`mantra.plot-spec/v1alpha1` (issue #189, Stage 0) is a read-only migration input, as old model package
versions are: `read_figure` migrates it without loss (each series a table and a layer, a band an
interval whose definition keeps its words, qualification `not_stated`; a timeline's lanes a discrete y
scale), and new output is always v1alpha2. Its shape is also the **flat view** of one panel of a
v1alpha2 figure (`Figure::flatten`): role-tagged series of points, which is what the terminal draws. A
v1alpha1 specification migrated and flattened is the specification it was
(`a_v1alpha1_spec_migrates_and_flattens_back_to_itself`). The flat view selects data only; a geometry
it cannot hold (a segment, text) is named in its notes, never drawn as something else.

## 2. Builders (`crates/mantra-plot`)

A builder reads a typed artifact and writes a figure; it computes whatever summary the figure shows
once, records it, and never drops a record silently: a record with no value to draw is counted in a
note, every record state keeps its own layer, failures stay in the denominator.

| Builder | Reads | `mantra plot` |
|---|---|---|
| `timeline::event_timeline` | an event document | `timeline EVENTS` |
| `timeline::observations_vs_time`, `fit::overlay_predictions` | an event document; a diagnostics report's predictions | `observations EVENTS [--diagnostics D]` |
| `profiles::observation_profiles` | an event document, output-trace reports, optionally a diagnostics report | `observations EVENTS --curve-source trace --trace T... --subject ID...` |
| `diagnostics::residuals` | a diagnostics report | `residuals D [--kind K] [--against time\|prediction]` |
| `diagnostics::goodness_of_fit`, `diagnostics::calibration` | a diagnostics report; for EPRED, a simulation of the fitted model (issue #439) | `goodness-of-fit D [--against pred\|ipred\|cpred\|epred] [--simulation S] [--view scatter\|calibration --bins N] [--endpoint E] [--log]` |
| `diagnostics::eta_shrinkage` | a diagnostics report | `shrinkage D` |
| `random_effects::*` | a diagnostics report (and its events) | `random-effects D [--view distribution\|qq\|covariate] [--level subject\|occasion]` |
| `simulation::simulated_observations` | a simulation report | `simulation S [--subject] [--replicate] [--values predictions]` |
| `fit::fit_trace`, `fit::trace_of_result` | a fit result's iterations | `trace FIT` |
| `posterior::posterior_trace` | a posterior sample's retained draws, their digest checked (issue #487) | `posterior-trace STAGE\|BUNDLE --coordinate TARGET [--transform natural] [--label TEXT] [--y-min A --y-max B] [--layout overlay\|panels]` |
| `diagnostics::residual_histogram`, `residual_qq` | a diagnostics report | `residual-histogram D`, `residual-qq D` |
| `uncertainty::forest`, `correlation`, `spectrum` | parameter uncertainty reports | `forest U...`, `correlation U`, `spectrum U` |
| `forest::exposure_rows` + `forest::forest` | derived metric reports, one per scenario | `exposure-forest --source L=M... --reference L` |
| `simulation::trajectories`, `envelope` | a simulation report | `trajectories S`, `envelope S [--values predictions]` |
| `project_comparison::comparison_figure` (over `comparison::*`) | a project comparison | `comparison --project P CMP [--view estimates\|spectrum\|subjects] [--candidate A]`, and the comparison workspace of `mantra ui` |
| `slices::exploration_slice`, `exploration_surface` | a surface exploration (`mantra explore`) | `slice BUNDLE` or `slice REPORT --points POINTS`, `[--view tiles\|contours\|filled-contours\|tiles-contours\|gradient-contours]` |
| `contour::grid_figure` | any declared complete rectilinear grid (issue #351) | through `slice --view` |
| `slices::profile_probe_slices`, `geometry_spectrum` | a geometry report (`mantra geometry`) | `slice GEOMETRY`, `spectrum GEOMETRY` |
| `vectors::vectors`, `add_vector_layer` | any `VectorLayerSource` (issue #363, "Vector layers") | through `vectors` |
| `vector_sources::exploration_gradients`, `radial_directions` | a surface exploration's retained differentials (`gradient_activity`, `grid_differential`) or Fisher-radial audit | `vectors BUNDLE --from gradients\|radial`; `slice BUNDLE --vectors` |
| `vector_sources::geodesic_tangents`, `weak_direction_displacements`, `eigenaxes` | a geometry report's geodesic probes, weak-direction probes or spectrum | `vectors GEOMETRY --from tangents\|natural-tangents\|displacements\|eigenaxes --axes A,B` |
| `surface::surface` | any `SurfaceGridSource` (issue #361, "Surfaces") | through `surface` |
| `surface_sources::exploration_surface` | a surface exploration over a tensor grid of two coordinates | `surface BUNDLE` or `surface REPORT --points POINTS` |
| `surface_sources::decision_surface` | a decision report whose `enumerate` or `points_per_axis` `scan` request declared its grid (`declare_grid`) | `surface REPORT --criterion C --x A --y B [--hold D=V]` |
| `surface_sources::sampling_surface` | an experimental design report whose grid comparator kept its candidates (`comparators.retain_grid`) | `surface REPORT --x S --y T [--hold U=V]` |
| `surface_sources::dose_time_surface` | an experimental design report whose grid comparator kept its candidates at each dose (`comparators.dose_axis`) | `surface REPORT --x dose --y T [--hold U=V]` |
| `sensitivity::trajectory_figure`, `tornado_figure` | a local sensitivity report (`mantra explore-sensitivity`) | `sensitivity S [--view trajectory\|tornado]` |
| `model_map::figure` | a model package's map, or a map or tables document of either version (`docs/model-map.md`, issue #334) | `model-map MODEL [--tile-columns N --tile K]` |
| `covariate_effects::effects_figure`, `profile_figure` | a FREM report bundle (with its retained contrast draws), a PostRe full model, a PostRe selection's reference draws (issue #380, "Covariate analyses") | `covariate-effects SOURCE... [--view forest\|ridgeline\|combined\|profile] [--scale ratio\|shift]` |
| `covariate_effects::frem_variability_figure` | a FREM report | `frem-variability SOURCE [--show fraction-explained\|remaining-variance]` |
| `covariate_search::search_figure`, `lasso_figure`, `projpred_figure` | a covariate search, stepwise search or score screen; a LASSO or projection path | `covariate-search SOURCE [--view path\|candidates]` |
| `covariate_correlation::observed_figure`, `joint_figure` | an event document's baseline covariates; a FREM report's joint covariance | `covariate-correlation SOURCE [--view covariates\|joint]` |
| `vpc::vpc_pair_figure` | two `mantra vpc` summaries of one check | `vpc SUMMARY --against SUMMARY --labels A,B` |
| `decision::decision_figure` | a decision report whose combination is `pareto` (issue #350, `docs/decision-analysis.md`): each candidate under the report's own status, a declared reference and the chosen member as marks of their own; a candidate with no value is counted in the notes | `decision REPORT [--view objectives\|decisions\|parallel] [--x A --y B]` |
| `qsp::fitted` | a QSP fitted view, `mantra qsp simulate --fit` (issue #329, `docs/qsp.md`): a panel per experiment and endpoint, the held-out protocol predictions and every record state their own layers, the bands as whiskers | `qsp-fit VIEW` |

A builder that splits by a group (endpoints, strata, sources, effects, scenarios) draws the groups in a
panel each or overlaid in one panel in their own colours, the caller's choice (`mantra_plot::GroupLayout`,
`--layout panels|overlay` on every such command; each command keeps its own default). `split_by`
does it for any figure whose tables carry the group's column; an overlay needs the figure's colour
scale, so a figure whose colours already show something else refuses it by name. Records of several
endpoints are never pooled or joined: observations, residuals, simulated values, trajectories and the
simulated envelope keep each record's endpoint, each endpoint's prediction is its own line, the
envelope's quantiles are formed per endpoint, and the figure is split by endpoint (panels on their own
y scale by default, since endpoints keep their own units).

### Comparisons, slices and sensitivities

`project_comparison.rs` resolves a project comparison record (`docs/project-contract.md`) into the
comparison builders' rows once, for `mantra plot comparison` and for the workspace alike: every
candidate's estimates beside the reference's, every run's metric spectrum, or one candidate's subject
(or group) terms against the reference's, each run named by its letter (`A` the reference) and attempt;
an incompatible ranking or uncommensurate uncertainty is printed, never drawn as a common contrast.
`slices.rs` draws the objective along declared directions as the reports that evaluated it hold it: a
surface exploration on a tensor grid over one coordinate as a curve (held or profiled; the request's
profile confidence set as its threshold line, with the crossings the report computed), over two as
tiles; any other design has no slice and is refused by name; the point table is read from the bundle
or `--points` and must be the one whose digest the report names. A geometry report's profile probes
are a panel per probe (a direction under each scaling the request named), the profiled objective's
change beside the declared information's quadratic prediction `1/2 t^2 lambda`, failed points counted;
`mantra plot spectrum` reads a geometry report's spectrum as it reads an uncertainty report's, the
information's kind, expectation, random-effect treatment and chart named. `sensitivity.rs` draws a local
sensitivity report as the report states its numbers: a trajectory target's sensitivities of one
subject's prediction against time (parameters overlaid or a panel each, every endpoint its own line), a
derived-metric target as a tornado of one subject's metric, each bar minus to plus the parameter's
sensitivity under the report's definition, ranked by length, its statement printed, an undefined entry
named.

### Contour and field views

A tile is not a contour (issue #351). The tile view (`--view tiles`, the default, unchanged) draws one
rectangle per evaluated grid point, centred on it and reaching halfway to its neighbours, in the
colour of its own value: nothing is said about the surface between points. The contour views
(`crates/mantra-plot/src/contour.rs`) read the same points as the **vertices** of a declared grid and
draw what that grid implies under a named, versioned statistic, never an evaluation between them:

| `--view` | Layers, below to above | Statistic |
|---|---|---|
| `contours` | isolines coloured by their level (no legend entry: the colour bar names the levels) | `isolines` |
| `filled-contours` | the bands between consecutive levels, holes kept, a stepped colour bar | `isobands` |
| `tiles-contours` | the tile view's cells, unchanged, then isolines in ink | `identity`, `isolines` |
| `gradient-contours` | a bilinear colour field, then isolines in ink | `bilinear_field`, `isolines` |

**Input.** Only a complete rectilinear grid: at least two distinct finite coordinates on each axis,
one value per vertex, no vertex twice. Irregular or scattered points (an optimizer's evaluations, a
Sobol' design) are refused by name; there is no triangulation, smoothing, kriging or extrapolation.
The grid is reconstructed with both axes ascending whatever order the rows come in, so the figure is
the same for any row order (a reversed axis is drawn reversed by its scale). A vertex without a finite
value (a failed evaluation) is refused unless the request declares `--contour-missing mask`: every
cell with such a vertex is then masked (no line enters it, no band or field covers it) and the
masked cells and missing vertices are counted on the figure and in each statistic. The builder never
fills an absent evaluation or changes a denominator.

**`marching_squares_v1`.** Interpolation is in plotted coordinates (each axis's transform applied to
its coordinates, the value scale's transform, `--value-transform linear|log10|sqrt`, to the values).
Cells are visited row by row from the lowest y, left to right; a cell's corners and edges are taken
counterclockwise from its lower left.

- *Exact level* (`stable_half_open`): a vertex is above a level when its value is greater than or
  equal to it. An edge is crossed only between a vertex below and one above, at the linear
  interpolation computed from the edge's lower-indexed end, so both cells sharing the edge compute
  the same point to the bit; a crossing at an end is that vertex exactly. A band is `[lower, upper)`.
- *Saddles* (`asymptotic_decider`): a cell whose diagonal corners are above and the others below is
  resolved by the bilinear interpolant's saddle value `(w00 w11 - w10 w01) / (w00 + w11 - w10 - w01)`,
  classed as a vertex would be: above, the above corners are joined through the cell; otherwise
  they are apart.
- *Isolines* run with the higher values on their left (a closed line runs counterclockwise around a
  maximum) and are stitched by the grid edge and level two segments share: a topological join, so no
  distance tolerance enters. A line is open where it reaches the grid's boundary or a masked cell.
  Components are ordered by their first segment in cell order. A zero-length segment (a crossing at a
  vertex) keeps a line joined and adds no point; a component with fewer than two distinct points is
  dropped and counted (`degenerate`).
- *Bands* are tessellated along the grid cells (`per_cell_v1`): in each cell the counterclockwise
  walk of the cell boundary inside the band, closed by the chords of its two levels, is one simple
  counterclockwise polygon per region. Pieces never overlap and tile the band; a piece of zero area is
  dropped and counted. The band's boundary rings (piece edges no other piece shares, stitched turning
  left at a pinch) are counted: counterclockwise rings are its components, clockwise ones its holes.
  The figure carries the pieces as `polygon` groups with `tiled: true`; the renderer draws the
  pieces of one colour as one path, so no seam shows where two pieces meet. The bands, their edges,
  areas (in plotted units), component, hole and piece counts are recorded on the layer.

**Levels** are declared (`--contour-levels 0.1,0.5,0.9`) or generated on the transformed value scale
(`equal:N`: `N` levels in equal steps strictly inside the range; `pretty:N`, the default with `N =
8`: multiples of a 1, 2 or 5 times a power of ten step near the range over `N`, strictly inside it;
`quantile:N`: the values' Type 7 quantiles at `k / (N + 1)`, `mantra_types::quantile`, repeats kept
once). Under declared limits a generated rule works on the range clipped to them (`quantile:N` on
the values inside them), so every level it places has a colour; limits holding none of the values are
refused. The levels and the rule are recorded.

**Colour.** The fill scale gains four optional fields, each absent unless declared, so a figure that
declares none (every tile view) is the figure it was, to the byte: `transform` (the scale the palette
is read on), `breaks` (the values the colour bar ticks and labels: the levels), `steps` (a colour bar
drawn in steps, one per band, each in its band's colour) and `out_of_range`. Limits (`--limits LOW,HIGH`)
default to the values' range widened to every level; a level outside declared limits is refused (it
would have no colour), and a diverging palette (`--palette diverging`) needs its `--midpoint`, inside
the limits. A value outside the limits is drawn per `--out-of-range`: `extend` (the default) in the
nearer end colour, the colour bar marking that end with a triangle; `clip` unfilled. A filled band
takes the colour of its midpoint on the transformed scale between its edges clipped to the limits; a
declared limit inside the values' range is a band edge too, and a band beyond a limit is `under` or
`over`. The colour bar is outlined, so a pale end and its extension mark stay visible. Every level
inside the limits keeps a tick and a label (issue #360): labels that would overlap are moved apart
along the bar as little as possible in least squares (pool-adjacent-violators on the label places less
their cumulative least gaps, kept within the bar and its extension marks), each moved label joined to
its tick by a thin leader, and labels that already fit are drawn on their ticks exactly as before.
Only where the bar is too short for every label even moved apart are they thinned to every k-th, for
the smallest k at which the rest fit, and a rendered note names each level left unlabelled (its tick
is still drawn). The limits and midpoint are then labelled where they overlap no label already placed.
A theme changes how all of this looks, never a level or a piece.

**The field** (`gradient-contours`) is a new geometry, `field`: one vertex per row (`x`, `y`, `fill`),
its interpolation declared (`bilinear_v1`: within each cell the bilinear interpolant of its four
vertices' transformed values in plotted coordinates, so every vertex keeps its value and adjacent
cells agree along their edge) and its sampling (`strip_height`, CSS pixels, default 1,
`--strip-height`). The specification refuses a field whose table is not a complete grid. The
renderer draws it in horizontal strips from the top of the grid down: on a strip's centre line the
interpolant is linear in x within each cell, and the strip is filled by a linear gradient with a stop
at every cell edge and wherever the colour's piecewise-linear course bends (each palette stop, the
midpoint, a limit; under `clip` a limit is a sharp edge to transparent), so the colour is exact along
the line and the only approximation is the strip height. A strip overlaps the next by half a pixel,
which the next covers. Nothing is drawn outside the grid or in a masked cell. This is display
interpolation, said on the figure, not a claim that the response is smooth between the points: no
blur, spline, kernel smoother or image resampling is involved, and the PNG is the same SVG
rasterized.

**The terminal** refuses every contour view by name: its flat view holds no series and says the view
is not drawn there (`CONTOUR_STATISTICS`), since its levels, band topology and colour scale have no
flat form; tiles and isolines are never shown as if they were the view.

**Decisions** taken for the first version, each the conservative choice: bands are tessellated into
simple pieces (`per_cell_v1`) rather than a versioned polygon grammar with rings and a fill rule; the
field is its own geometry drawn by the renderer in exact-along-the-line strips, not tiles of
precomputed sub-cells (thousands of rectangles) or an embedded raster (resvg here decodes none);
isolines carry no inline labels (`labels: none` is recorded), the levels being read on the colour
bar's ticks; out-of-range values default to `extend`; only `mantra plot slice` of a two-axis
exploration builds a contour view from the CLI, and `contour::grid_figure` does so for any declared
grid. `validation/contours/README.md` is the evidence.

### Surfaces

A `surface` layer (issue #361) draws a quantity over one complete rectilinear grid as a height in a
declared 3-D box. One contract serves every producer: a `SurfaceGridSource` offers the grid's
samples, each with a stable id and a typed state (`finite(value)`, `missing`, `failed(reason)`,
`excluded(reason)`, `out_of_bounds(reason)`, and the producer's own finer word where it has one, such
as `profile_at_bound` or `infeasible`), the axes, and the exact quantity the height is (an evaluand
or criterion by its own name, never a bare "likelihood"). `surface::surface` writes every sample to
one table, the finite values as the surface's heights, the counts and the first reasons as notes,
and refuses by name a scattered or irregular set of samples (the spec's complete-grid rule), a
duplicated id, a "finite" sample whose value is not, and a grid larger than the scene's `max_cells`
(a surface is refused, never decimated). A sample without a finite value is a **hole**: every
triangle touching it is left undrawn, nothing is filled, smoothed or interpolated in, and its state
and reason stay in the table.

The figure carries a `z` scale and a `scene` (`Scene3d`), present exactly when a layer is a surface;
a figure with a scene draws surface layers and the vector and point layers lifted onto them (below),
on continuous scales, with no facet or panel aspect:

- `camera`: azimuth (from +x toward +y), elevation (above the grid's plane, `[-90, 90]`), roll, and a
  projection, `orthographic` or `perspective` from a `distance` in box units that must exceed the
  box's half-diagonal (no part of the box behind the eye);
- `box_aspect`: the box's extents along x, y and z, each axis's plotted domain mapped onto its
  extent (declared limits, or the values' range unpadded; reversed and log axes as declared), the
  third the height's exaggeration;
- the versioned rules, each written only where it is not the default: `tessellation`
  (`quad_split_v1`: each cell cut along the diagonal from `(i, j)` to `(i+1, j+1)` in increasing data
  order, never a diagonal the camera or the heights choose), `depth` (`height_field_painter_v1`, below)
  and `shading`: `flat_v1` by default (one colour per triangle, the fill scale's colour at the mean of
  its three vertices' transformed values, edged half a pixel in its own colour so no seam shows; both
  sides alike), or on request `two_sided_v1` (`plot surface --shading two-sided`: where the eye sees
  the triangle's **underside**, the side facing down the box's z axis, that colour mixed 40% toward
  the theme's text colour, `UNDERSIDE_SHADE`, and the figure says how many it shaded). No lighting. A
  surface seen from below or folded over itself shows undersides however it is shaded, and the record
  counts them (`triangles_underside`);
- `mesh_lines` (each cell's outline over its triangles) and `max_cells`.

**Hidden surfaces.** A surface over a grid whose display map is separable and monotone on each axis is
a height field in the box, and a point can hide another only if its footprint in the grid's plane
lies between the other's and the eye's. Cells are therefore painted far to near: by grid column, then
by row within a column, ordered along the eye's direction (orthographic) or toward the eye's
footprint from each side, the cell holding it last (perspective), and within a cell the triangle on
the far side of its diagonal first. The order is exact for both projections, with no depth buffer:
the SVG is vector geometry with every triangle tagged by its cell and half (`data-cell`, `data-tri`),
and the PNG is that SVG rasterized. Triangles are cut to the box's declared limits in 3-D before
projection (Sutherland-Hodgman); a piece stays inside its cell's footprint, so the order holds. The
box's back faces are painted first with the grid of the two axes in their plane, and its front edges
not at all; x and y are labelled along the near floor edges and z up the leftmost vertical edge, its
title above the box.

What a rendering drew is in its record (`scenes`): the grid, cells, hole cells, triangles drawn,
outside the declared limits, cut by them, left unfilled by the colour scale and showing their
underside, each count but the first two a rendered note. `mantra plot render --view top-down` (`RenderSettings::view`,
`Figure::top_down`) draws the same figure from straight above, in two dimensions: each surface as the
bilinear colour field of its fill, its holes undrawn cells. **The terminal** refuses a scene by
name.

**Producers.** `exploration_surface` reads a surface exploration over a tensor grid of two
coordinates (any evaluand; a failed point a hole, a profile that did not converge or stopped at a
bound drawn at its value and named). `decision_surface` reads a decision report whose `enumerate`
request declared its grid (`declare_grid: true` writes `DecisionReport::grid`, one axis per decision
slot, candidates row-major with the last axis fastest; refused with `separable`): a criterion over
two axes, every other axis held at a declared value, a failed candidate or unevaluable criterion a
hole, an infeasible candidate drawn and named; a `points_per_axis` `scan` declares its grid the same
way (#372). `sampling_surface` (#372) reads an experimental design report whose search kept its grid
comparator's candidates (`comparators.retain_grid: true` writes `GridComparison::grid`: one axis per
searched time at the comparator's interior times, each ordered selection at its row-major index with
its criterion, the constraint it breaks or why it has no value): the criterion over two searched
times (`--x`, `--y` as `sample` or `group:sample`), every other searched time held (`--hold`), a
selection out of order a hole saying it is not a design, an infeasible one a hole with its
constraint. `dose_time_surface` (#429) reads a search that also kept its grid at each dose of its
`comparators.dose_axis` (`GridComparison::dose_grid`): the criterion over dose (`--x dose`, in the
template's amount unit) and one searched time (`--y`), every other searched time held; a dose whose
design kept no grid is a row of failed holes with its reason. Dose is never taken on `--y`.

**Frames.** A figure may declare a `frame` axis (`FrameAxis`): a fourth coordinate as ordered frames,
each with a stable id and an exact value (a number with the axis's unit, or a level), an optional
`poster` (the frame a static rendering shows and a viewer opens on; the first by default), the
`domains` of the axes and of the colour across frames (`global_data`, the union over every frame, by
default; `per_frame`, each frame's own, said on every frame and refused against declared limits) and
`playback` (`interval_ms`, `repeat`; there is no autoplay). The surface layer maps each row's frame
(`mapping.frame`); every frame is one complete grid on the first frame's positions, and the cap is per
frame. `Figure::select_frame` is a frame drawn alone: its rows, every global domain written as limits,
and the ticker (`depth = 2 m (3 of 3)`) as its first note, so a frame drawn alone is the frame inside
the sequence. `mantra plot render --frame ID` draws one; `mantra plot frames SPEC --format svg|png
--output-dir DIR` draws each, `1.svg`, `2.svg`, ... in declared order, and records every frame's
digest. A rendering's `figure_digest` is always the figure's as given. `exploration_surface` reads a
tensor grid repeated over one more coordinate (`design.frame: {coordinate, values}`, the frame
slowest, written as `frame_axis` on the report and `frame_index` on each point; summaries refused
beside it), and `decision_surface` takes a third grid axis as the frames (`--frame-axis`).

**The page.** `mantra plot render --format html` writes a scene as one self-contained HTML file (no
script, style, font or image fetched from anywhere): the poster frame's SVG exactly as `plot render`
writes it, the top-down view (inline, its ids prefixed so the two SVGs share one document, and
named with the frame it shows: it is drawn once, at the poster frame), a summary per frame
(collapsed, as the data is, since it grows with the frames) (ranges, lowest and highest finite heights with
their ids, rows by state), the data as a table and a CSV, and MANTRA's own viewer
(`mantra-surface-viewer`, recorded by name, version and digest as the rendering's `viewer`). Every
camera-independent fact is computed by the renderer's scene model and carried in the page
(`mantra.surface-viewer/v1alpha1`: each triangle cut to the box with its top and underside colours
and its normal, each axis's ticks, the notes, the colour bar); the script only turns the camera,
projects and paints by the same painter's order and side rule. It starts paused on the poster, steps,
scrubs, plays at a chosen speed and loops on request, keeps the camera across frames, resets the
camera or turns it straight down ("View from above", x to the right) without changing the frame, answers keys only while the scene has focus, and under reduced
motion shows the next frame where it would play. A figure without a scene is refused, as is
`--view top-down`. A page carries `<meta name="mantra:figure">` where it is a project figure, so a
copy traces back to its manifest, and a plotset may list `html` among its formats.

**On the surface** (issue #361). A vector or point layer is drawn in a scene only lifted onto one of
its surfaces (`Layer.graph_lift`: the surface layer's id, and for a vector layer `height_derivative`,
what its `w` is). Each row maps its vertex's id, x, y and height (`z`), and a vector's `u`, `v` and `w`,
`w` the height's change along `(u, v)` from the producer's own derivative: for an exploration's
differential `g` drawn as itself, `w = g . g`. The renderer never differences the mesh for it. Every
row is joined to its vertex by id and must repeat its x, y, height and frame to the bit, or the figure
is refused naming the row; a displacement is not lifted (its end's height would be the surface's).
An arrow's direction in the box is the display map's derivative at its vertex applied to `(u, v, w)`
(each axis's extent over its domain, times its transform's derivative, signed by its reversal): the
graph's tangent, under log, reversed and unequal axes alike. Its length is `signed_raw` times that,
or a `direction_only` / `fixed_length` number of pixels at the page's scale where the declared camera
draws the box, so it is foreshortened as the box is. The segment is cut by the box, then at every
grid line, cell diagonal and triangle plane it crosses (`lift.rs`), so each piece lies in one
triangle's vertical prism on one side of its plane; none of that depends on the camera. The vertical
planes that make the painter's order exact separate anything in the cells' prisms, so each piece is
painted next to its triangle: before it where it lies on the side of the plane the eye does not see,
after it otherwise (a piece within rounding of the plane, a tangent of a plane, is on it and after
it). Pieces beyond the grid, inside a box with declared limits, take one of the extra columns and
rows the order gains on each side; a mark is painted after the last of its vertex's cells. The head
is drawn on the page after the tip's piece, the shaft trimmed to its base along the projected line,
and only where the tip is in the box. An arrow coloured by its role is inked with a halo over the
surface's colours, as over a colour field.

What the page shows of each row is its display outcome (`glyphs`, `data-id`, `data-part`): `drawn`;
`partly_hidden` (more than half a pixel of its shaft under triangles painted after it, read by
clipping the shaft's page segment to each later triangle, a millionth of a pixel inside its edges);
`hidden` (less than half a pixel uncovered, or a mark under a later triangle); `clipped` (cut by the
box); `outside_view`, `zero_pixels`, `zero_vector`, `not_placed`; each count but `drawn` a rendered
note per layer. A tangent of a convex surface lies under the mesh's chords, so seen from above it is
honestly drawn hidden. `graph_lift.bias_px` declares the one way out: every glyph of the layer is
lifted that many pixels (at the declared camera's scale) along the box's z axis, off the graph, and
the figure says so. Seen from above (`--view top-down`) a lifted layer is its 2-D layer: an arrow is
its `(u, v)`, and the figure says the change in height is in its table.

`mantra plot surface BUNDLE --vectors` (`surface_sources::lift_differentials`, the rows from
`vector_sources::exploration_differentials_lifted`) lifts a tensor grid's retained differentials
(`grid_differential`) onto its own surface, a framed grid's a frame at a time: each row's height is
its point's value, its `w` the point's retained gradient times the drawn components (`|g|^2` for the
differential drawn as itself), its frame its point's. It takes `plot vectors`' flags (default
`--length direction`, `--anchor middle`) and `--bias-px`; a vector flag without `--vectors` is
refused, as is `--vectors` on a decision report, which holds no differentials. The box stays the
data's: an arrow leaving it is cut and counted. `validation/surfaces/README.md` ("On the surface")
is the evidence.

Decisions taken for the first version: no depth buffer, so the static SVG holds no embedded raster;
contours on the surface or a pane, several surfaces in one scene, irregular meshes and lighting are
not drawn. `validation/surfaces/README.md` is the evidence.

### Vector layers

A `vector` layer (issue #363) draws one arrow per row, and says what the rows are. An arrow is not
a pair of numbers: a differential is a covector, which becomes a tangent only when a declared
metric raises it; a finite step is a displacement, not a tangent at a point; an eigenvector is an
axis with no sign; and restricting a differential and a metric to a slice before raising is not
raising in the full space and dropping coordinates. The layer's `vector` declaration
(`VectorSemantics`) therefore carries:

- `kind`: `covector`, `raised_direction`, `point_tangent`, `displacement`, `eigenaxis` or
  `supplied_vector`; and `sense`: `ascent`, `descent`, `signed` or `unsigned`;
- `quantity` and `objective`: the exact quantity the rows are of and the objective, law or
  criterion behind it, by its own name;
- `chart`, the two plotted `axes`, the `omitted_axes` the vector also has components on, and
  `reference_scales` where a norm across coordinates in different units is taken (none is formed
  without them);
- `metric`: the operator's own name, chart, expectation, random-effect treatment, regularization,
  the digest of the artifact it was read from, and its `base` (`per_point`, or `frozen_at` one named
  point and used unchanged at every row). "Natural gradient" is said only of a declared Fisher
  information of the named law; anything else is a metric gradient under the operator named;
- `restriction`: `restricted` (a differential's components on the slice, `J^T b`, nothing raised),
  `restricted_then_raised` (`G_s v_s = J^T b` with `G_s = J^T G J`: the slice's own direction),
  `projected_ambient` (raised in the full space, the plotted components shown, the omitted ones and
  the full norm in the table), `g_orthogonal_projection` and `component_view` (supplied by the
  source, never formed here) or `full_chart`;
- `representation`: `tangent`, or `identity_chart_euclidean`, the one way a covector is drawn (its
  components read in the chart as if it were Euclidean: a picture valid in that chart only);
- `sampled_field` (the source declares the rows samples of one field; rows drawn in one chart are
  otherwise separate vectors, and no transport between them or average of them is implied),
  `approximate`, a declared `magnitude` column and a `qualification`;
- `display`: the `length` (`signed_raw` with one declared `scale`, in the axes' units, so lengths
  compare and the factor never depends on the rows drawn; `direction_only` or `fixed_length` at a
  length in pixels), the `anchor` (`tail` by default, `middle`, `tip`), the `head` (`arrow`, or
  `headless` for an unsigned axis) with its size in pixels, and the versioned construction
  (`arrow_v1`: a straight shaft and an isosceles head 0.7 as wide as long, the shaft ending at the
  head's base; an arrow shorter than its head is the head alone at the arrow's length).

Validation refuses, by the field: a covector without `identity_chart_euclidean` (and that
representation on anything else); a raised direction without its metric or its ascent/descent
sense; an eigenaxis with a sign or a head, and a signed vector without one; a tangent that maps an
end or a displacement that maps components; a displacement not drawn from its start to its end; a
discrete axis; and a vector declaration on any other geometry.

**The builder** (`vectors::add_vector_layer`) reads a `VectorLayerSource`: its declaration, its axes
and its rows, each with a stable id, a base point, components, and a state (`valid`, `exact_zero`,
`missing`, `failed_derivative`, `failed_metric`, `unsupported`, `unqualified`, `excluded`,
`out_of_bounds`, `masked_by_source`, each but the first three with its reason). It writes every row
to one table (`vectors`: id, base, components, state, reason, omitted components, norms, and
whether the selection kept it), draws the valid rows the selection keeps (`arrows`), and gives every
other state a layer of marks at its base points: an exact zero is a mark, never a tiny arrow, and a
row the source does not qualify (a gradient at a point whose profile did not converge) keeps its
components in the table and is not an arrow. The counts are a note.

**Selection** thins the display, never the denominator: `all`, a list of ids, a stride over grid
indices, or `seeded_rank_v1` (the `budget` rows ranked first by the digest of the seed and each
row's id). Every rule reads ids alone and is applied to the rows supplied, so the anchors drawn do
not move when a value, a neighbour's magnitude or a mask changes, and comparable panels keep the
same anchors; a selected row that is not valid is a mark, and its place is not refilled. The layer's
`stat` (`glyph_selection`) records the algorithm, the seed or stride, the ids selected and the
counts supplied, eligible, selected and drawn, and by state.

**Raising** is one function (`vectors::raise`, through `mantra_model::cholesky`), called by an
adapter that names its metric. `restricted_then_raised` restricts the differential and the metric
to the selected coordinates and solves there; `projected_ambient` solves in the full space. With
`b = (0, 0, 1)` and `G = [[2, 0, 1], [0, 3, 0], [1, 0, 2]]` the first gives zero on the first two
coordinates and the second `(-1/3, 0)`. A metric that is not numerically positive definite is a
`failed_metric` row: nothing is ridged, pseudo-inverted or replaced by the identity.

**Sources** (`vector_sources`, `mantra plot vectors SOURCE --from ...`):

| `--from` | Rows | Kind |
|---|---|---|
| `gradients` | the differentials a surface exploration retained at its points (`gradient_activity`, or `grid_differential` on a tensor grid, each row at its grid index), on two of its scanned axes; a failed point, a failed gradient and a point whose profile or conditional modes did not converge keep their rows | `covector`, drawn only with `--representation identity-chart-euclidean`; or, with `--metric GEOMETRY --sense ascent\|descent`, a `raised_direction` on the slice by that report's information block, frozen at that report's point (a held complement only: a profiled one has its own differential and pullback metric, and is refused) |
| `radial` | a Fisher-radial audit's unit-norm directions at the anchor | `point_tangent` |
| `tangents` | each geodesic branch's `initial_tangent` (unit norm in the declared information), drawn whatever became of the path integrated from it, which is noted | `point_tangent`, `projected_ambient` onto `--axes` |
| `natural-tangents` | each branch's `natural_scale_tangent` at its natural-scale base point: the report's central difference (`eps = 1e-6`), declared `approximate`, with `failed_derivative` or `missing` where it has none (never a zero) | `point_tangent`, approximate |
| `displacements` | each weak-direction probe branch's `chart_delta` from the report's point | `displacement` |
| `eigenaxes` | the declared information's eigendirections (their loadings); two eigenvalues within the report's own tolerances are a tied subspace, and their rows are not qualified | `eigenaxis`, headless |

`--axes A,B` names two of the report's coordinates by what the model declares: a parameter by its id
(`CL`), or `variance(ETA_CL)`, `factor(ETA_V, ETA_CL)`, `weight(SLOW)`. A geometry report lists them
as `coordinate_targets`; one written before it did takes no `--axes`.

A report's `ebe_sensitivity` covectors stay data, and a fit's iteration trace holds no full point
and direction, so neither is a source. `--length signed --scale F`, `direction` or `fixed
[--length-px P]`, `--anchor`, `--head-px`, and one of `--ids`, `--budget N [--seed S]` or
`--stride I,J [--offset I,J]` set the request.

**Over the surface** (issue #363): `mantra plot slice BUNDLE --view V --vectors` draws a tensor grid's
retained differentials (`grid_differential`) over that grid's own tiles or contour view
(`slices::overlay_differentials`), with the same flags as `plot vectors` (default `--length direction`,
`--anchor middle`). Each arrow is joined to its grid point by point id: a row whose id names no point,
or whose base is not its point's position to the bit, is refused, as is a figure whose axes are not the
differentials'. The panel reaches half a grid step past the outer points, as the tile view's cells do,
so an arrow centred on an edge point has room; the surface's notes are not repeated. A vector flag
without `--vectors` is refused, and a framed exploration is refused by name in every 2-D view: a plane
holds one frame.

**The renderer** places every arrow with one construction. A tangent's pixel vector is its
components times the derivative of each axis's transform at its base (`1/(x ln 10)` on a log axis),
so reversed, log, square-root and unequal axes all carry the direction the axes show; a
displacement's is the difference of its two mapped ends, and the two differ on any nonlinear axis.
A signed tangent's other end is counted in the axes' range. An arrow coloured by a value keeps an
ink casing and its head an ink edge (the rule for strokes coloured by value); an arrow coloured by its
role over a view coloured by a continuous scale (a field, tiles, isolines) is drawn in the theme's text
ink over a halo in the panel's colour, its legend swatch in the same ink, since a role's hue can be the
palette's own and no hue stands on every colour of every palette (issue #363); a
vector layer whose source does not qualify it is dashed; the legend says how the length is read.
What the panel did with each row is a display outcome, kept apart from its state and written per
row id in the rendering record (`glyphs`) and on the SVG (`data-id`, `data-outcome`): `drawn`,
`clipped` (cut by the panel's edge), `outside_view`, `zero_pixels` (not zero, shorter than a
hundredth of a pixel), `zero_vector` and `not_placed`; each count but the first is a rendered note.
**The terminal** says a vector layer is not drawn there, and never draws it as an undirected line.

Decisions taken for the first version: no streamlines, no differentiation of plotted values, no
metric chosen for the caller, no transport between rows, no arrows inferred from optimizer steps;
value-coloured arrows share the figure's one fill scale, so they are not drawn over a colour field.
`validation/vectors/README.md` is the evidence.

### Goodness of fit (issue #439)

`plot goodness-of-fit D --against pred|ipred|cpred|epred` draws each observed record's value against
one prediction, with an identity line and the kind's definition in the notes
(`diagnostics::PredictionKind`, one enum shared by the figure and its parser; no wildcard arm):

- **PRED**: `E[Y]` of the endpoint's law at `eta = 0`.
- **IPRED**: `E[Y]` at the subject's conditional mode.
- **CPRED**: the first-order linearization of IPRED about the conditional mode, read at `eta = 0`,
  `IPRED - J eta_hat` with `J = dE[Y]/d eta` at the mode: the quantity CWRES is centred on. It is a
  new optional field of a diagnostics report's records (observed records only), written where CWRES
  is formed, and never called NONMEM's CPRED. A report from before it holds none and the figure is
  refused by name.
- **EPRED**: the mean of the record's simulated observations over the replicates of `--simulation S`,
  a simulation of the same model (its hash checked) with random effects and residual error both
  drawn (`mantra simulate --fit ... --replicates N`): a Monte Carlo estimate of the marginal `E[Y]`.
  It is never read from the diagnostics report (`diagnostics::SimulationMeans`). A record that some
  replicate did not simulate (a failed subject, a draw with no value) has no EPRED and is counted:
  the mean is never taken over fewer replicates. The notes name the replicate count.
  `tests/goodness_of_fit_epred.rs` holds it to the closed-form marginal mean of the oral
  one-compartment fixture, within its Monte Carlo bound, a bound PRED misses.

No EIPRED is offered: IPRED is already `E[Y]` of the law at the conditional mode, not the law's
location, so a simulation mean around it estimates IPRED itself.

A censored record is drawn at its one declared limit against the prediction, in its own series
(`SeriesRole::Censored`, "censored (drawn at its limit)"), never as an observed value. The limits
are optional fields `lloq`/`uloq` of a diagnostics report's censored records (#439), so an
interval-censored record, or one in a report written before they were recorded, is counted, not
drawn; so is a censored record with no value of the kind (CPRED is formed for observed records
only). Missing, excluded and aggregate records are counted by state in the notes. A legend is drawn
only when two series are (a legend naming one series says nothing). `--log` puts both axes on
log10, and records with a non-positive coordinate are counted. A multi-endpoint report is drawn as
one panel per endpoint, each on its own scales (`free`), never pooled; `--endpoint` keeps one. The
renderer names the panels; the builder's note says only that each is on its own scales.

**Calibration view** (`--view calibration --bins N`, `diagnostics::calibration`). A discrete
endpoint (its records carry a PIT interval) is refused in the scatter view: an observation against a
location is not its view. The calibration view orders one endpoint's observed records by the
prediction, cuts them into `N` bins of equal count by rank (the first bins take one record more when
the count does not divide; tied predictions are split by record order, and the notes list each bin's
count), and draws each bin's mean prediction against its mean observation, with an identity line.
For a binary endpoint that is the observed frequency against the mean predicted probability; for a
count or an ordered category, the mean observation against the mean `E[Y]`. `N` is declared, never
defaulted; fewer records than bins, fewer than two bins and more than one endpoint are refused by
name. No interval or smoother is drawn.

The same change fixed `plot residuals --against prediction`, which drew a record without a PRED
against its IPRED under the axis "Population prediction": such a record is now counted, never
drawn. The figures as drawn are recorded on demand in `validation/goodness_of_fit/README.md` (`just
on-demand goodness-of-fit-figures`). Colour and panels by a named variable: "Grouping" below.

### Grouping (issue #441)

Every record-level figure takes one set of flags (`GroupingArgs` in `mantra-cli`, `plot::grouping`):
`--color-by VAR` and `--facet-by VAR[,VAR]` (one variable wraps; two are rows by columns; a figure
already in panels, by endpoint or by subject, takes one more and no more than two in all). A
variable is:

- `subject`, `endpoint`, `record_state` (the drawing layer's record role), `replicate`;
- `occasion`: each record's occasion under the model's own occasion rule (`--grouping-model`, or a
  run bundle's model); a model with inferred occasions (#293) or none is refused by name;
- `dose_group`: each subject's distinct dose amounts in record order, with the amount unit;
- a declared covariate of the event document (`--grouping-events`, or the source's own: a run
  bundle's events, the event document `plot observations` reads): a time-invariant one as declared,
  a series as its value in force at the record (its last value at or before the record's time; a
  record before its first value has none). A covariate measured with error has no value at a record
  and is refused;
- a column the figure already holds, or the label of a panel variable it already has (a forest's
  `row` and `item`; the QSP view's `experiment`, its `subject` column).

Resolution order: a figure column, then the record identity (`Figure::push_series`'s subject, source
row, replicate and endpoint columns) joined to the event document. A variable neither reaches is
refused by name, listing what the events declare or the figure's columns; nothing is dropped.

Levels: a categorical covariate in its declared order (the levels met), a text column in the order
met, a numeric variable by its distinct values in numeric order. A numeric variable is binned only at
declared cut points (`--cuts VAR=A,B,...`; a value at a cut point is in the bin above it) or drawn on a
continuous colour bar (`--continuous-color`, colour only); never binned implicitly. A variable with
more levels than a colour scale (8) or a panel grid (12) shows is refused unless `--max-levels N`
declares a cap: the first `N - 1` levels are kept and the rest drawn as one `other (k levels)` level,
named in the notes. A record with no value is drawn as `(no value)` and counted. A variable both
coloured and panelled, or one the figure is already in panels by, is refused: one encoding says it.

Counts: each colour level (in the notes) and each panel (in its strip) states its drawn records by
state; where the source names its records (a diagnostics report), the records the figure does not
draw are counted in their group too, where their subject's group is one level.

Statistics: a figure whose marks are a statistic of its records is built once per group from that
group's records only, then its parts are joined (`grouping::regroup`): `residual-histogram`
(panels only; bars overlaid in colour would hide each other), `residual-qq`, `envelope`, the
random effects' `distribution` and `qq` views (shrinkage and the SHASH diagnostic are the report's,
over every subject, and no group's panel states them), and the calibration view of
`goodness-of-fit`. Each group states how many of the source's items it holds. A VPC's groups are its
request's strata, which form each stratum's simulated intervals, and shrinkage is one statistic over
the subjects: both refuse the flags and name where the grouping belongs.

With nothing requested, a figure is the builder's own, byte for byte. A colour is refused on a figure
whose colours already show a variable (an endpoint overlay); it is never substituted. Evidence:
`tests/plot_grouping_cli.rs` on the two-arm fixture (`validation/plotting/fixtures/grouping`), and
the recorded figures in `validation/grouping/README.md` (`just on-demand grouping-figures`).

### Random effects

`random_effects.rs` (`mantra plot random-effects`) reads a diagnostics report's empirical Bayes
estimates: each subject-level effect (`--level subject`, the etas) or each occasion-level effect pooled
across occasions (`--level occasion`, the kappas against `N(0, pi)`; estimated coordinates only, a
pinned or marginalized one counted), or each group-level effect with one value per group (`--level
group`, a group whose mode search did not converge counted). The per-occasion and per-group values are
the report's detail arrays, which `mantra diagnostics` keeps only when its occasion or group diagnostics
request sets `include_subject_detail` or `include_group_detail`; a report of the rollups alone is
refused with that name. A report gives the effects of an occasion and of a group, so a period-level effect has no view. `--view distribution` draws each effect's density histogram with the prior `N(0, omega)`
density over it and, where the report's SHASH diagnostic (issue #80, `validation/random_effect_transforms/README.md`)
fitted one, the fitted SHASH density, read from the report's location, scale, epsilon and delta;
`qq` the estimates over their prior SD against standard-normal quantiles with the identity line; and
`covariate --covariate ID` the estimates against a declared time-invariant covariate of the events
(points and a zero line for a numeric one, a box per declared level for a categorical one), a subject
without a value counted. Each effect's panel states its `n`, SD shrinkage (which pulls the estimates
towards zero and narrows them below the prior) and the SHASH test's p-values; the diagnostic's
classification is a note. Effects are panels or overlaid (`--layout`), at most `--max-panels`, the rest
counted; `--standardized` divides each estimate by its prior SD. The SHASH density is the engine's
(`mantra_engine::variability::shash_density`, the exponential of minus one observation's term of the
objective the diagnostic minimizes), and every normal curve a builder draws is
`stat::standard_normal_density`.

The flat view a terminal draws carries each point's record (`records`: subject, source row, replicate,
endpoint) from the figure's identity columns, so a reader never takes a record from a label's words; a
v1alpha1 document, which has none, still reads `<subject> row N` from its labels.

Every builder's argument may be a run bundle directory, verified before anything is read; the figure
then names the bundle, and a report built at its own model (a fit's diagnostics, at the fitted model)
keeps that model's id and hash. A fit whose diagnostics report could not be made records why
(`FitResult::diagnostics_unavailable`; before issue #87 the failure was dropped), and a residual
figure asked of its bundle is refused with that reason. `SeriesData` and `Figure::push_series` are the shape most builders
write (one table and one layer per role-tagged series), and `Figure::adopt_layer` copies a layer and its
table from another figure.

### The catalog and its statistics

Every catalog figure is composed from the general geometries; none has a field of its own.
`crates/mantra-plot/src/stat.rs` computes the statistics, each returning its table and the stat record
that says how: histograms (declared edges, equal bins, Sturges or Freedman–Diaconis; left- or
right-closed with the outermost edge closed on both sides; count, proportion or density), kernel
densities (Gaussian or Epanechnikov kernel; Silverman, Scott or a declared bandwidth; reflection at
declared bounds; density or count; grid size and cut), the empirical CDF, box statistics (a declared
Hyndman–Fan quantile type, Tukey's whisker coefficient), normal QQ positions (R's `ppoints`) and
seeded jitter. Sample quantiles are `mantra_types::quantile` (Hyndman & Fan types 1 to 9, matched to
R), the one implementation the predictive checks read too. Non-finite values are counted, never
dropped silently.

`distribution.rs`: histogram, density, ECDF, normal QQ (with the quartile line), box (the box a
polygon, median and whiskers lines, values beyond the whiskers points), violin (a polygon of the
density mirrored about the level), ridgeline (a density rising from each level), strip with jitter or
a deterministic beeswarm, tiles (a heatmap on two discrete scales with each cell's value printed),
stacked bars, a tornado (only for a declared one-at-a-time sensitivity or ranked contrast, whose
definition is printed) and paired values. `forest.rs`: the forest, estimates with their intervals
one row per item (a parameter, a covariate level, a scenario) with several series (models, metrics)
side by side in a row in their own colours and markers, or each in a panel (`ForestLayout`), on one
value axis or a panel per item with its own (`ItemAxes`), with a reference line, a declared band
(`ReferenceLine::VerticalBand`, an equivalence range such as 0.80 to 1.25) and an optional half-eye
above each estimate: a kernel density of the draws its source holds, or the normal its interval
implies, counted and named as such; a half-eye a log axis would cut (draws or an implied normal
reaching zero) is named, not drawn. Every interval keeps its definition on its layer, one layer per
definition. Its adapters: `uncertainty::forest` (`mantra plot forest`) compares runs' estimates, a
panel per parameter, or every run divided by a named run's estimate on one ratio axis
(`--relative-to`; the reference's own uncertainty is not in the interval, and the definition says
so), the half-eyes from the reports' successful parameter draws on the natural scale; and
`forest::exposure_rows` (`mantra plot exposure-forest`) puts labelled `mantra metrics` reports, one
per scenario (a covariate stratum, an interaction, a regimen), against a reference scenario: per
metric the median ratio and the central interval of the realisations' ratios (Hyndman-Fan type 7),
each realisation over the reference's median or, `--paired`, over the same realisation of the
reference (refused unless both come from one seed and hold the same realisations); a realisation
without a value stays in the count and unqualifies its row. `uncertainty.rs`: the correlation of the estimates as a ranked list of pairs (each pair once, since
the matrix is symmetric and its diagonal one: a stem from zero to r, the dot coloured by r and outlined,
r printed beside it, from the highest r to the lowest; pairs below a declared |r| counted in a note, a pair with no
correlation named), and the metric spectrum. The full matrix as tiles stays available for a matrix that
is not symmetric (`distribution::tiles`, a contingency table). `diagnostics.rs` adds the
residual histogram (with the standard normal density) and QQ over observed records;
`simulation.rs` the simulated trajectories and the per-time envelope of the simulations (pooled
quantiles at each distinct time; not a VPC). `plot trajectories`, `envelope`, `simulation` and
`time-ridgeline` also read a simulation with parameter uncertainty (the report `simulate
--parameter-uncertainty-report` writes, or a bundle holding it; issue #469): they draw the simulation
report it wraps, name the source by its own kind (`parameter_uncertainty_simulation_report`) and add a
note that each replicate simulated its own parameter draw, and whether the uncertainty report was
qualified. `plot goodness-of-fit --simulation` refuses one: an EPRED is the mean over replicates of one set
of parameter values.

### Dense time and the time ridgeline

A figure of a quantity over time is only as fine as the times it has. `mantra simulate --sample-grid
START:END:STEP` (`mantra_engine::time_grid`) adds a declared grid's times to every subject as missing
records of the design, with source rows above the design's: a missing record never enters a likelihood,
a residual or a diagnostics denominator. The simulator predicts the design's records exactly as without
the grid and the grid's in a pass of their own at the same random effects (a kernel stepping through
extra times, or an adaptive integrator choosing other steps, would otherwise move the design's
predictions), and draws the grid's residual noise on a stream per grid row, so every design record is
bit for bit what it is without a grid (`a_grid_samples_on_its_own_streams_and_leaves_every_design_draw_as_it_was`).
Grid records are `grid: true` in the report and the grid is recorded in its provenance; with
`--no-random-effects --no-residual-noise` the grid is the typical individual's profile. A grid is
defined for single-level stochastic simulation and refused by name elsewhere (a group or occasion
simulation, a hidden-Markov endpoint whose path steps record by record, a parameter-uncertainty
simulation); a VPC, which compares the observed design, refuses a gridded simulation's records.

`distribution::time_ridgeline` (`mantra plot ridgeline`) draws the distribution of a quantity at each
time as a ridge rising from its time, time running down the page on a reversed scale: dense and
overlapping, nearer ridges hiding farther ones (occluding outlines). Each ridge is scaled to its own
peak by default, so every time's shape is seen (`--shared-heights` puts them on one density scale,
where a near-degenerate ridge flattens the rest); the overlap is a multiple of the time step; on a log
axis the densities are formed on log10 of the positive values and the rest counted. Groups are labelled
sources (`--source LABEL=PATH`), each optionally in a window re-based to its start (`--window
LABEL=START:END`: a first dosing interval against a steady-state one, or scenarios such as a DDI or an
age band), drawn in one panel or each in a panel of its own (`--layout panels`). Its fill is a choice (`--fill`):
`occlude` (the default for one group or panels), `transparent` (outlines alone in each group's colour,
the default for overlaid groups, which stay distinct where they cross) or `translucent`.

### Observation–prediction profiles

`mantra plot observations` draws a subject's observations with lines through the diagnostics report's
predictions at its records by default (`--curve-source record`, unchanged). Joined record by record,
those lines can cut through an absorption peak that lies between two sparse samples, or suggest one that
is not there. `--curve-source trace` (issue #327, `profiles::observation_profiles`) draws instead
**residual-free curves sampled at declared probe times**, computed by the output-trace contract
(`docs/output-traces.md`), never interpolated by a builder or a renderer and never added to the fitting
data:

- the **individual curve** is the `endpoint_prediction` of a `conditional_modes` trace (the fitted
  package at this fit's modes), drawn under the individual-prediction role and named
  `individual curve (conditional_modes trace)`;
- the **typical curve** is the `endpoint_prediction` of a `typical_for_subject` trace (the fitted package,
  every random effect zero, the subject's own covariates and events), named `typical curve
  (typical_for_subject trace)`.

Neither is called PRED or IPRED: those names stay with the diagnostics report's values at the records,
which `--record-predictions` adds as points (`IPRED at fitted records`, `PRED at fitted records`) so the
reader sees where the curve meets the values the fit used.

**Requesting the traces.** A fit writes both into its bundle, beside its diagnostics, when it is given two
requests (`--output-trace-request` is repeatable: the first is `output-traces.json`, the n-th
`output-traces-n.json`):

```sh
mantra fit model.json events.json --bundle fit \
  --output-trace-request individual.json --output-trace-request typical.json
mantra plot observations fit --diagnostics fit --curve-source trace --trace fit \
  --subject 1 --subject 2 --record-predictions --output profile.json
```

A fit that is already done is never refitted: `mantra outputs model.json events.json typical.json --fit
fit` evaluates a request at its fitted package (and, under `conditional_modes`, its own modes) and names
the fit in the report's `provenance.fit`. Each request is a `mantra.output-trace-request/v1alpha1` whose
schedule is typically a `union` of a `grid` (`{"kind": "grid", "start": 0, "end": 24, "step": 0.1,
"event_side": "after"}`, each time `start + i * step`, at most 100 000 of them), the `events` rows on
both sides of every dose, infusion change and reset (`record_side` `before` and `after`), and the
observation-class records (`after`), with one `endpoint_prediction` per endpoint drawn; the grid applies
to every subject and endpoint of the request. The probes at the records are what let the curve be held to
the diagnostics report: at each record the individual trace is the report's IPRED and the typical trace
its PRED, to rounding (`validation/observation_profiles`). Resolution is the step: halve it until the
curve stops changing where it matters; the request, not the figure, records the choice.

**What is joined.** Probes are ordered by the total event order (a time probe `before` precedes every
record at its time, `after` follows them; an event probe sits at its record's own place). A line runs only
within a **segment**: one ends at every record that can move the prediction discontinuously (a dose, an
infusion start or stop, a reset, a series event or covariate value, a state start, an occasion switch),
wherever the occasion or period in force changes, and at every probe whose value is not `ok`, which stays
in the table with no `y` and is counted in a note with its reason. A probe at a boundary belongs to the
side the trace declares, so the `before` and `after` probes of a bolus are the two ends of its jump and no
segment joins them. Lines never join across subjects, endpoints or contexts (the `segment_group` column, one polyline per value, which a flat view such as the terminal names by its layer alone).
A discontinuity the event document does not hold (a model-supplied lag moving a bolus) is not known to
the builder: probe it densely. A smooth-looking curve is a dense sample of the model, not a continuous
guarantee, a spline or an uncertainty band, and it is not a stochastic simulation (`mantra simulate
--sample-grid` is that). The approximations a trace names (`provenance.approximations`, such as a smooth
covariate resampled at the executed event times) are repeated in the figure's notes.

**Subjects, endpoints and other axes.** `--subject` is repeated to declare the set, at most
`--max-subjects` (default 12); every observation state keeps its own layer from the event document and
is counted (`records of the selected subjects: ...`), a missing record is counted and never drawn.
Subjects are panels by default (`--subject-layout overlay` colours them in one panel), endpoints too
(`--layout overlay`); overlaying both is refused by name, since the colours show one. `--endpoint`
restricts the endpoints (the others' records are counted out); by default an observed endpoint with no
curve is refused. `--x-quantity ID` draws against a row quantity of the traces instead of time (an
evaluated quantity: a time-varying covariate is read through its individual parameter or an expression,
never a column of the events); a quantity that is not monotone within a segment is refused unless
`--x-path time-ordered` (a path in time order, not a function of x) or `--x-path points` is declared.
`--annotate-covariate NAME` prints a declared time-invariant covariate in each subject's panel; a series
is refused by name. `--mark-sampled-maximum` marks each curve's largest probe as a **sampled-grid
maximum**, labelled `not Cmax`: the true maximum may lie between probes.

**Identity and refusals.** Every trace is verified: a report's request must hash to the `request_hash` it
records, its context must be one of the two, and a bundle's artifacts are hash-checked by the bundle. All
traces, the diagnostics report and the figure must be of one model hash (the fitted package's), the
traces of the given events' fingerprint, and of one fit (bundle id or estimates digest where they name
one); a subject or endpoint a trace lacks, a curve requested without its trace (by default both are) and
a trace for a curve not requested are named errors, never a substitution. A subject that failed in a
trace keeps its rows, every one `failed`, and its failure is named. The figure's notes name each
curve's context, its request (by the hash's first twelve characters), grid bounds, probe count,
segments and approximations; the optional extension `observation-profile-traces/v1` records each
trace whole (request hash, report digest, model and events stamps, the fit it names, probe counts
and range, segments, failed rows and subjects, solver policy, threads, approximations); the
provenance records the model hash, events fingerprint, objective and every source by digest. Each curve table keeps `context`, `segment_group`, `origin` (`time_probe` or `event_probe`;
observations and fitted-record points are `record`), `side`, `requested_row`, `status`, `segment` and
`event_kind` beside the record identity columns, so the exported figure is the exact plotted table.

The workspace's observations view draws the same figure from a fit bundle's traces (`curves trace`,
`docs/tui.md`), and a plotset plot may name the builder with these arguments (section 6).

### Visual predictive checks

`mantra plot vpc SUMMARY` (`vpc.rs`) draws a `mantra vpc` summary (`docs/vpc.md`) and computes
nothing. The outer percentiles' intervals share one colour and the median's another; each simulated
median is dashed in its interval's colour, and the observed percentiles are ink. A layer's `opacity`
on a mark that is not a filled region (points, lines) is the marks' own, so `--points` draws the
compared records faint beneath. Strata are panels, or with `--layout overlay` one panel told apart by colour
(a line or ribbon whose layer maps `fill` takes its group's level colour). A binless check's curves
carry no point marks and its smoothing is one note. `--censored-fraction` draws the fraction below the
limit, observed against the replicates' interval. `--y-scale log10` (issue #395) puts `transform:
log10` on the y scale of a continuous check, with `--against` on both columns; the tables are
unchanged, and a value at or below zero is left out by the renderer and counted per layer and panel,
never clipped. A proportion (the censored fraction, a categorical, Kaplan-Meier or derived-metric
check) takes no log axis and is refused by name.

`mantra plot vpc SUMMARY --against SUMMARY --labels base,refit` (issue #380) draws two summaries as one
check of two models: a stratum by model grid on shared axes, the second model's layers out of the
legend. It is refused by name unless the two ran one request (by digest) on the same observed events
(by fingerprint), endpoint and strata; the figure names both model hashes, each model's replicates and
every stratum's subjects and records. Strata are drawn in the summary's order, which is the request's:
a numeric covariate's intervals by its breaks, a categorical covariate's declared `levels`, then any
level met in the data, and last the declared missing stratum (`docs/vpc.md`).

### Covariate analyses

Four builders read the typed reports of a covariate analysis (issue #380). Each reads a run bundle
(`frem report --bundle`, `search-covariates --bundle`, `screen-covariates --bundle`, `postre
stepwise|search|lasso|projpred|select|full-model|frem --bundle`) or the bare report, and dispatches on
the report's schema; a `postre refit` or `postre library` report is refused by name.

**Effects** (`covariate_effects.rs`, `mantra plot covariate-effects`). Every source is lowered to one
row type: the parameter, the covariate, the contrast (a value against a reference with its unit, or a
level against a reference level), the estimand, the scale (`ratio` to the reference, null 1, or `shift`
on the parameter's chart, null 0), the method and objective as the report names them, the estimate,
the interval with its source, level and qualification, and the draws where the source kept them. The
estimands are a FREM effect conditional on the covariate alone (`FREM marginal`), adjusted for a named
subset, a continuous effect unadjusted for the categorical covariates (a mixture over the cells), and a
conditional model's coefficient (`full model`, a selection's reference). Rows are one series only
where method and estimand are the same, and two series share a row only where covariate, value,
reference and scale are the same; what a series does not estimate is named. A parameter no covariate
reaches (every contrast the null exactly) is named and left out. The views:

| `--view` | Draws | Needs |
|---|---|---|
| `forest` | each estimate with its interval, panels by parameter | a report with contrasts |
| `ridgeline` | each contrast's density over the source's draws | draws; refused as `insufficient inputs` when no row has any |
| `combined` | the two side by side on the same rows and effect axis | rows without draws keep their estimates and are named; no normal is implied from an interval |
| `profile` | one continuous covariate's effect over the requested values, the reference a point of each curve, the observed range shaded from `--events` or the report | `--covariate C` and its contrasts at three values or more |

`--interval auto|delta|draws` and `--level` choose a FREM report's interval; an interval keeps the
qualification of the uncertainty report it came from, and a PostRe full model's is unqualified (a
research estimate). Failed draws are counted in the notes and are in no quantile or density.

**Remaining variability** (`mantra plot frem-variability`): for each response effect and conditioning
subset, the fraction of its variance the subset explains, or the variance that remains.

**Search evidence** (`covariate_search.rs`, `mantra plot covariate-search`). A search, a stepwise search
and a score screen become steps of candidates, each with its statistic, the threshold it was read
against, and a status in a fixed order: chosen, met its threshold and not chosen, did not meet it,
unqualified, failed, refused. A candidate with no statistic is named in the notes with its reason and
never drawn. `--view path` puts the steps in order with what each chose; `--view candidates` names
every candidate. One threshold common to every candidate is a line on the value axis, otherwise each
candidate carries its own tick. A statistic's Monte Carlo error, where the backend reports one, is a
whisker. The notes hold the method, the objective, the groups a step set aside without fitting them,
the steps that fitted nothing, the fits and failed fits, the stop and the selected structure. A LASSO
is its penalty path and a projection its held-out score by size; neither has candidate tests, and
`--view candidates` says so.

**Correlations** (`covariate_correlation.rs`, `mantra plot covariate-correlation`). `--view covariates`
reads an event document's baseline covariates: Pearson correlations over the subjects with both
values, each cell's support in the notes, a two-level categorical covariate coded 0/1 and one with
more levels named and left out. `--view joint` reads a FREM report's fitted joint covariance of the
response effects and covariate coordinates (`joint_covariance: true` in the report request). The
estimates' correlations are `mantra plot correlation`.

Evidence: `validation/covariate_plotset/README.md`.

### Capabilities and extensions

A builder reads a typed capability, not an artifact (`source.rs`): `OrderedSeriesSource` (series
ordered along x with their role, panel and record identity) and `QualifiedEstimateSource`
(estimates with intervals and their definitions). An adapter resolves an artifact into a capability
once (the uncertainty report's `ReportEstimates`), and a new kind of result that offers a capability
is drawn by the existing builders, facets, themes and export with nothing changed
(`crates/mantra-plot/tests/extension.rs`, fixture A: a body-weight trajectory result defined only in
the test). A downstream layer is a versioned extension on the figure with an `ExtensionDrawer` that
draws it per panel through the renderer's own layout, clipping, theme and provenance
(`render_svg_with`, `render_png_with`); a figure that requires a capability no drawer knows is
refused by name, an optional one is named on the figure as not drawn (fixture B: a therapeutic
window).

## 3. Renderers

**SVG and PNG** (`crates/mantra-plot-render`, `mantra plot render`). Layout builds a scene from the
figure, a resolved theme and the settings (size in CSS pixels, DPI): the title, the panels in their
grid or wrap with strips (a grid's row variable on the right), axes with ticks and units (shared where
the facet's scales are fixed, per panel where free), the layers in the figure's order clipped to their
panel, the legend (one entry per layer name), the notes (the figure's, each interval's definition and
qualification, and what this rendering could not draw), the footer caption and the watermark. The SVG
carries `role="img"`, a `<title>`, a `<desc>` that lists every layer, and `<metadata
id="mantra-provenance">` with the figure digest, theme name and digest, settings and the figure's
provenance (schema `mantra.rendered-figure/v1alpha1`); every layer is a group with its table's id and
every mark carries its row (`data-row`), so a value can be traced to its record. The PNG is that SVG
rasterized by resvg with the bundled DejaVu Sans only (no system font is read), its DPI recorded
(`pHYs`) and no timestamp written: a figure, theme and settings give the same bytes every time. A
viewer without DejaVu Sans substitutes the theme's fallbacks in the SVG; the PNG never does.

Discrete x labels wider than their band are angled at 40 degrees, and text moved beside its point
by an offset is anchored on that side, so labels neither run together nor sit on their marks.

**Strokes and marks coloured by value** follow one rule (issue #360). A continuous palette's end, and
a diverging palette's middle, are close to the panel's colour, so a line or step whose colour is read
from a continuous fill scale is drawn over an ink casing in the theme's `axis` colour (its width plus
0.8 pixels, at 0.55 opacity), and a one-point run of such a line is a dot with an ink ring; a mark
coloured from any fill scale keeps an ink ring of its size. Every built-in theme holds the axis colour
at 3:1 or more against its panel, where the light sequential palette's low end and diverging middle
are under 1.5:1 (`crates/mantra-plot-spec/tests/theme.rs`). The casing keeps the stroke in the colour
the colour bar shows for its value, which a palette trimmed for strokes would not, and it covers a
diverging middle, which trimming cannot. Regions coloured by value are fills (a pale cell is a low
value, and the colour bar is outlined), text over a fill takes black or white, and the qualitative
palette, held at 3:1 against the background, needs no casing.

The renderer computes no statistic. A value a scale cannot place (zero or below on a log scale) is
counted on the figure; a reference line outside the scale is named; a figure that breaks the
specification, a required extension it does not know (it knows none yet), or a size too small for its
panels is refused by name. Each rendering prints a **rendering record** (`mantra.plot-render/v1alpha1`):
format, output, size, DPI, the byte digest of the file written, the figure digest, the theme's name and
digest, the renderer and font, the rendered-view notes, and each vector row's display outcome. The byte digest is kept apart from the
figure digest: a DPI or theme change moves the first and not the second.

**The terminal** (`mantra ui`, `docs/tui.md`) draws each panel's flat view on its braille canvas; a
contour view has none and is refused by name ("Contour and field views"), and a vector layer is
named as not drawn there ("Vector layers").
`crates/mantra-plot/tests/parity.rs` holds the two renderers to the same marks per layer, the same
whiskers and the same notes for every builder.

Plotters was measured as the high-resolution backend (`validation/plotting/README.md`): reproducible
with a bundled font, but no accessible name, description or metadata in its SVG, no DPI in its PNG,
and a larger bitmap laid out again at pixel sizes. MANTRA implements the grammar and layout in either
case, so it writes SVG itself and rasterizes that one document.

## 4. Themes (`mantra.plot-theme/v1alpha1`)

A theme holds every style token: typography (family, fallbacks, sizes), colours (background, panel,
text, muted, axis, grid, strip, footer, watermark), the qualitative, sequential and diverging palettes,
line widths, spacing, the major grid, the ribbon opacity, the legend position, one style per role
(palette colour, marker shape, dash, opacity), the footer (visible, fields, separator) and the
watermark (text, visible, opacity, angle, size). A theme never changes a figure's digest.

Built-in: `light`, `dark` and `print` (`mantra plot theme NAME` prints one to start from). The
qualitative palettes take the Okabe–Ito hues, each kept at 3:1 or more against its background
(WCAG 2.2 non-text contrast), and the default light palette's least separated pair under simulated
protan, deutan and tritan vision is ΔE 17. Every role also has its own marker shape and dash, so no
record state is told apart by colour alone; the print theme is greys only.

`crates/mantra-plot-spec/tests/theme.rs` holds the built-in themes to WCAG 2.2 contrast (text, notes,
footer and strip text at least 4.5:1; the axis and every qualitative colour at least 3:1 against the
background), to a least CIE ΔE*ab of 15 between palette colours under normal vision and Machado et
al.'s (2009) simulated protanopia, deuteranopia and tritanopia, and to distinct marker shapes for every
record state; `validation/plotting` recomputes the same quantities independently in Python and
tabulates them.

Resolution is a chain of JSON merge patches (RFC 7396) over a base theme: built-in → project →
plotset → plot → export settings (`mantra plot render --theme NAME|FILE --theme-patch P ...`). The
resolved theme is checked (every colour `#rrggbb`, every role styled once, every size positive) and its
digest, the base and each patch's digest go into the rendering's metadata. A patch can hold one
concern so that patches combine: `validation/plotting/fixtures/themes/` has four (`compact`,
`bare_footer`, `large_type`, `warm_palette`), and `validation/plotting/README.md` ("Theme variants")
draws four kinds of figure under the built-ins and under two combinations of them. A patch replaces
an array whole (RFC 7396), so a patch to `roles` lists every role.

**Number formats** (`numbers`, `mantra_plot_spec::NumberFormat`, issue #471) say how the numbers of
tick labels, a 3-D scene's axes and a colour bar are written:

| Member | Meaning | Absent |
|---|---|---|
| `digits` | `{"rule": "fixed", "count": 2}` (decimals, 0 to 12) or `{"rule": "significant", "count": 2}` (1 to 15) | as many decimals as the tick step, or the value, needs |
| `scientific_below`, `scientific_from` | a size below the first, or at or above the second, is written `2.5e-5`; `0` and `1e300` turn each off | `0.001`, `100000` |
| `trailing_zeros` | `true` keeps every zero (`0.0`), `false` keeps none (`5` beside `2.5`) | kept with a step's or declared decimals, never on zero itself or before an exponent |
| `thousands` | one character between groups of three digits (`40,000`) | none |

An axis or colour bar that needs its own takes `numbers` on its scale in the figure (`x`, `y`, `z` or
`fill`), which stands in place of the theme's as a whole. Two different values of one axis never get
one label: where the declared digits would write them alike, every label of that axis takes the fewest
more digits that tell them apart. The numbers in notes, forest rows and tile texts are words the
builder wrote before a theme was chosen, so a format does not change them, and the terminal does not
read it. A theme or scale that declares no format does not write one: its digest, and the figure's
bytes, are what they were.

**Display labels** (`labels`, `mantra_plot_spec::labels`) write an id as it is read: `rule_sets`
(`greek`: `omega_variance[ETA_CL]` as `ω²(CL)`, `omega_covariance[ETA_V,ETA_CL]` as `ω(V, CL)`, the
occasion level's `pi_variance[KAPPA_CL]` as `π²(CL)` and the period level's `rho_variance[...]` as
`ρ²(...)` with their covariances, the group level's `sigma_group_variance[...]` and
`sigma_group_covariance[...]`, `ETA_CL` as `η_CL`, `KAPPA_CL` as `κ_CL`, `SIGMA_ADD` as `σ_add`),
declared `rules` (a pattern of literal text and `{name}` placeholders, each matching identifier
characters, with a Unicode and an ASCII output that may write `{name:lower}`), tried first, and
`abbreviations`, exact substitutions of a whole word or of a value a rule captured, tried before
either; `ascii: true` writes each rule's ASCII form. A label matched whole is rewritten whole,
otherwise word by word. The renderer draws a display copy of the figure (scale and facet labels and
levels, table text, layer names, panel keys, title and notes rewritten alike, so every mapping still
matches) and never changes the figure itself: its digest, provenance and the notes in the SVG metadata
stay exact, and the rendering record and the metadata list every substitution (`display_labels`: the
exact id, what was shown, the rule). Two ids a rule would show alike both keep their exact names, so a
substitution never merges two levels. Absent, a theme substitutes nothing and its digest is what it was;
an unknown rule set or a rule that cannot match is refused by name when the theme is resolved. The
terminal shows the `greek` set with `labels` (`docs/tui.md`).

## 5. Footer and watermark

The footer caption is printed inside the canvas, so a crop of the margins keeps it: the fields the
theme lists, in its order (title and analysis, model id with a 12-character hash prefix, run, revision,
endpoint or subject, objective, status, figure id, software), a field with no value left out, wrapped
to the figure's width. Hiding it (`footer.visible: false`) never removes the SVG's provenance metadata.
The notes under the panels are the theme's `notes` setting: `full` (the default), `count` (one line, how
many notes the metadata holds) or `hidden`; a figure meant only to be traced back to its source can take
`{"notes": "hidden"}` and a footer of `figure_id` alone as patches. The theme's `titles` says which
titles are drawn (issue #471): `{"titles": {"figure": false}}` leaves the figure's title off the canvas
(and off an HTML page, whose document title still names it), for a figure set under a caption of its own, and `{"titles": {"axes": false}}` the x and y axis titles of a 2-D
figure; a 3-D scene names its axes inside its own panel and is not affected. Absent, both are drawn, and a
theme file does not write the default, so no recorded theme's digest moves. Every note is in the SVG's metadata
(`notes`, beside `rendered_notes`) whatever is printed, and an unqualified interval stays dashed on the
mark itself. A 3-D scene keeps at least `MIN_SCENE_HEIGHT_SHARE` (0.6) of the page's height (issue
#373): the notes that do not fit under it are printed as one line, "N more note lines in the figure's
metadata", as they are on a 2-D figure.
Display aliases replace an id on the caption only (`RenderSettings::aliases`); the metadata keeps the
exact id. A watermark (`--watermark DRAFT`) is a presentation status drawn over the panels, never
evidence of qualification. Where no watermark text is given (by the rendering, then the theme's
`watermark.text`), the rendering's lifecycle status supplies one from the theme's
`watermark.lifecycle`: `DRAFT` for a draft, `REVIEWED` for a reviewed figure and none for a final one by
default; a patch names only the states it changes, and an empty text draws none
(`{"watermark": {"lifecycle": {"draft": ""}}}`). The default marks are not written into a theme, so a
built-in theme's digest is what it was before they existed.

A project figure's id (`fig:<64 hex>`, section 6) is printed on the caption as `fig:` and its first
twelve hex characters (`mantra_plot_spec::short_figure_id`); the SVG's metadata keeps the whole id, and
a PNG carries it as `tEXt` under the keyword `mantra:figure`
(`mantra_plot_render::embedded_figure_id` reads either). A figure drawn outside a project has no id,
and its PNG no text chunk: its bytes are what they were.

## 6. Plotsets and figures in a project

A project (`docs/project-contract.md` section 19) holds three records for its figures, each a
content-addressed manifest:

- **A theme record** (`mantra.theme-record/v1alpha1`, `thm:`): a whole `mantra.plot-theme/v1alpha1`,
  from a file (`mantra plot theme light` prints one to start from) or a built-in with patches
  (`mantra project add-theme --base light --patch compact.json --name house`).
- **A plotset** (`mantra.plotset/v1alpha1`, `pls:`): ordered named plots, each a `mantra plot` builder
  and its arguments. An argument is literal text or an input: `{"source": "fit"}` (a run's bundle
  directory, or `"part": "model"` or `"events"` for its files), `{"document": "vpc_request"}` (one of the
  plotset's inline documents written to a file) or `{"summary": true}` (what the plot's check wrote). A
  `label` beside any of them writes `LABEL=PATH`, which `ridgeline`'s `--source` takes (issue #469):
  `{"source": "sim", "label": "with uncertainty"}`. A plot may run a check first, `mantra vpc` or `mantra nca-check` with its own arguments, and draw its
  summary. A plot that compares checks declares `checks` instead, each with a `name`, and reads each
  summary as `{"summary_of": NAME}` (issue #380; a plot has `check` or `checks`, never both, the names
  are file-safe and unique, and every named summary is read). A plotset may also list `omitted` plots
  (`name`, `builder`, `reason`): plots a starter could not write from its inputs, which validation
  and rendering report and nothing draws. Sources are rules: `run` and `attempt` pin one run when the plotset is recorded; `ref` and
  `latest` (the attempt of an analysis that ended last with a run) are resolved when it is rendered and
  the figure records the run each gave. The plotset names a base theme (a built-in, or a theme record by
  id or ref name, pinned to its id when recorded) with patches, a page size, the formats, display
  aliases and a destination directory under the project; a plot may override the page, the formats and
  add theme patches, and may name a base theme of its own (`theme_base`, issue #471: one figure of a set
  on a dark ground), which the plotset's patches still apply to and the figure records as its base. A plotset may supersede an earlier one; it and its figures stay.
- **A figure** (`mantra.figure/v1alpha1`, `fig:`): one rendering of one plot. It names the plotset and
  plot, every source as the rule and the run it resolved to (with the run's command and status), the
  builder's arguments with inputs as placeholders (`<source:fit/model>`, `<document:vpc_request>`,
  `<summary>`, so no path of the rendering machine is recorded), the check and its summary, the
  documents, the specification and the resolved theme (each an object, with the figure's own digest and
  the theme's digest, base and patch digests), the page, font, renderer and software line, the aliases,
  the lifecycle state with its note, the figure it supersedes, how any recorded comparison stands the
  attempts it reads where it reads two or more, the time and agent, and its exports (each format's
  bytes, an object). Its id covers everything but the exports, since each export prints the id.

`mantra project validate-plotset` checks a plotset before it is recorded: the document (each input
names one declared source, document or summary, a summary only after a check, every source and document
read, names file-safe, the destination inside the project), each plot's command lines against the
binary's own parser (a builder, never `render`, `validate`, `migrate` or `theme`; no `--output`, which
the rendering gives), its theme against the project (each plot's resolved with its patches, so a member
the theme does not have is refused here and not when it is drawn) and its pinned sources' presence. It also lists
`warnings` (issue #471), which change neither the verdict nor the exit: colour patches (`colors`,
`palette`) drawn over a base theme they were not set for, because a plot names a base of its own under
the plotset's patches, or because a plotset changes the base and keeps the colour patches of the one it
supersedes. `add-plotset` prints the same warnings on stderr.
`mantra project add-plotset` records it.

`mantra project render-plotset` materializes each run a plot reads, runs its check and its builder
through the binary's own command arms (`mantra-cli`'s `figure_cli.rs`), so a plotset draws exactly what
the commands draw. The specification is stamped with the attempt and project revision where every run it
read shares one. The theme resolves through the plotset's patches, the plot's and the rendering's
`--theme-patch`es, in that order. Each format is drawn with the lifecycle state `draft` and the figure's
id, and the specification, resolved theme, documents, summary and exports are published as objects. A
plot whose current figure (the latest of that plot in a plotset of that name that nothing supersedes)
already shows the same specification under the same theme, page, formats, aliases and sources is
reported `unchanged` and nothing is recorded (`--force` records it anyway); otherwise the new draft
supersedes it. A plot that cannot be drawn is reported `failed` with its reason, its inputs named by
placeholder, and the others are drawn; the exit is 1 when one failed. `--export-dir` (or the plotset's
destination) also writes each export as `<plot>.<svg|png>`.

`render-plotset --bind SOURCE=RUN|ATTEMPT|REF` (repeatable, issue #466) reads a source of the plotset
from another run in that rendering, so one recorded plotset serves several runs. Each figure records the
bindings of the sources its plot reads (`plotset.bindings`, absent where there are none, listed by
`figures`), and they are part of what makes a figure current: a rendering supersedes, or finds
unchanged, only the plot's figure under the same bindings. A binding is compared as it was given, so a
ref stays a ref and a later rendering follows it, and the same run named by its attempt is another
binding. The plotset's own rule given again is no binding. A source the plotset does not declare, or one
bound twice, is refused, and so is a bound rendering of a plotset that has a destination without an
`--export-dir`, since it would replace the plotset's own files.

A figure moves forward only, draft to reviewed to final (`mantra project figure-status FIGURE --to
reviewed|final --note ...`): the move draws the figure again under the new state, whose footer and
watermark change, and records it as a figure superseding the one moved. A move backward, or of a figure
already superseded, is refused by name; to start again, render the plot for a new draft.

`mantra project verify-figure [FIGURE] [--file F]` holds a figure (every figure where none is named) to
its manifest: the id, every object present with its bytes, the specification and theme to their recorded
digests, each export carrying the figure's id, and each export drawn again from the specification, theme
and settings to the same bytes. With `--file`, a copy is held to the figure's exports and an altered copy
that still carries the id is named as altered. `mantra project resolve-figure` finds the figure a ref,
an id, the short id a footer prints or any prefix of six or more hex characters names (an ambiguous
prefix is refused naming its matches), or the figure a detached file is an export of: by its bytes, else
by the id it carries. `mantra project export-figure` writes one export's verified bytes, or with
`--format spec` and `--format theme` the plot specification and the resolved theme the figure was drawn
from, each held to its recorded digest (#517). Every figure has these two, whatever formats its plotset
asked for. `mantra plot render SPEC --theme THEME` with the recorded size and `--status` draws the figure
again; its footer carries no figure id, and prints ids where the plotset declared aliases. `mantra project
figures [--all]` lists the current (or every) figure with its short id, plotset, plot, lifecycle and
supersession.

`mantra project starter-plotset --kind K` writes a plotset from runs the project holds, each named by
attempt, run or ref. A plot whose inputs are absent is not left out silently: it is an entry of the
plotset's `omitted` with the reason, repeated by `validate-plotset` and by `render-plotset` (as a
warning and in its report). `mantra project starter-kinds` (`mantra.starter-kinds/v1alpha1`) lists the
kinds, each with its default plotset name and its inputs: the flag, whether it is required, the plotset
source it becomes (the name `--bind` takes) and the flags it goes with. The starters' own refusals read
the same table.

| `--kind` | Inputs | Plots |
|---|---|---|
| `fit-diagnostics` (default) | `--fit`; `--simulation` and `--vpc-request` | observations with predictions, CWRES against time and the prediction, their QQ plot, shrinkage, the trace; from an uncertainty report the forest, correlations and metric spectrum; the VPC |
| `covariate-frem` | `--frem-report` (a `frem report --bundle` run); `--fit`, `--simulation`, `--vpc-request` for the check | the effects as a forest, a ridgeline and the two combined (the last two need `retain_draws`), a profile of each continuous covariate requested at three values or more, remaining variability, the joint correlation (needs `joint_covariance`), the observed covariates' correlations, and a VPC stratified as the request declares. The checked fit is a response model's: `simulate --fit` and `mantra vpc` do not read a FREM model, and a FREM fit given here is named in `omitted` |
| `covariate-search` | `--search` (a search, stepwise search, screen, LASSO or projection run); `--fit` (base) and `--refit` (selected); `--simulation`, `--refit-simulation`, `--vpc-request`; `--full-model` | the search path and candidates, the full model's effects (interval only: the ridgeline is always `omitted`), the observed covariates' correlations, the two fits' estimates, and the matched VPC of base and refit as two named checks under the one request |

Evidence for the covariate kinds: `validation/covariate_plotset/README.md` and
`crates/mantra-cli/tests/covariate_plotset_cli.rs`.

The workspace (`docs/tui.md`) shows a plotset's figures in turn (`plotset NAME [render]`, `figure
next|prev`), one figure by id or short id (`figure ID`), with the cursor on its values, and writes the
shown figure's export (`export PATH`).

Evidence: `validation/plotsets/README.md` (every commit), `crates/mantra-cli/tests/figures_cli.rs` and
`crates/mantra-tui/tests/figures.rs`.
