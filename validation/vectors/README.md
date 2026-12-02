# Typed vector and tangent-vector plots (issue #363)

An arrow drawn from a pair of numbers claims more than the numbers hold. A differential is a
covector, and becomes a tangent only when a declared metric raises it; a finite step is a
displacement, not a tangent at a point; an eigenvector is an axis with no sign; and restricting a
differential and a metric to a slice before raising is not raising in the full space and dropping
coordinates. A `vector` layer (`docs/plotting.md`, "Vector layers") carries what its rows are, and
this study holds the builder (`crates/mantra-plot/src/vectors.rs`, `vector_sources.rs`) and the
renderer (`crates/mantra-plot-render/src/arrow.rs`, `layout.rs`) to an oracle written in
`validation/scripts/vectors_evidence.py`, which shares no code with them:

- **Projection and glyphs.** The oracle reads each figure's own tables, scales and declaration and
  the panel's box from the SVG, and computes every arrow itself: each axis's transform and its
  derivative, a tangent's pixel vector as its components times the derivative at its base (a
  displacement's as the difference of its two mapped ends), the declared length and anchor, and the
  `arrow_v1` shaft and head. Every shaft and head vertex in the SVG must be within 0.02 px of it (the
  scene and the panel box it is read against are both written to two decimals), on linear, reversed, log, square-root and unequal axes and under a declared equal
  aspect.
- **Display outcomes.** The oracle decides what the panel does with each arrow by intersecting it
  with the panel's four edges (the renderer clips the segment's parameter instead), and each row's
  recorded outcome must be its own: drawn, cut by the edge, outside the panel, too short to draw,
  exactly zero.
- **PNG.** The middle of every drawn shaft is sampled in the PNG and must be the shaft's colour:
  the raster is the same scene.
- **Raising.** Each declared case is solved with `numpy.linalg.solve`: the cross-term metric of the
  issue, where restricting first gives zero and projecting after gives `(-1/3, 0)`; one tangent in
  two charts, whose components, norm and pairing must agree; and metrics that do not factor, which
  must be refused and never ridged.
- **Order and selection.** Every figure is built again from its rows in another order (the same
  digest), with every valid vector resized and with one selected row masked (the same rows
  selected); it must validate and come back unchanged through `mantra plot migrate`.
- **Real artifacts.** A scrambled-Sobol' exploration's retained differentials and a geometry
  report's geodesic tangents, natural-scale tangents, weak-direction steps and eigendirections are
  read through `mantra plot vectors` and held to the artifacts themselves and to NumPy.
- **Differentials over their surface.** A tensor grid's retained gradients are drawn over its own
  contour view by `mantra plot slice --vectors`, joined to their points by id, and held to the grid's
  own central differences.

`just validation` runs it (`just vectors-evidence` alone); the Rust tests are
`crates/mantra-plot-spec/tests/vector.rs`, `crates/mantra-plot-render/tests/vectors.rs`,
`crates/mantra-plot/tests/vectors.rs` and `vector_sources.rs`,
`crates/mantra-explore/tests/analytic_surfaces.rs` (the grid differential against a closed-form
gradient, per frame and at 1, 2 and 8 threads), and `crates/mantra-cli/tests/plot_analysis_cli.rs` and
`plot_flags_cli.rs`.

## Summary

<!-- summary:start -->
|  |  |
|---|---|
| Analytical fixtures | 12 |
| Figures built (views of the fixtures) | 17 |
| Valid, and the same after `mantra plot migrate` | 17 / 17 |
| The same figure from the rows in another order | 17 / 17 |
| The same rows selected with every valid vector resized | 17 / 17 |
| The same rows selected with one selected row masked | 17 / 17 |
| Shaft and head vertices against the oracle (largest difference, CSS pixels) | 980 vertices, 0.0067 |
| Rows whose display outcome equals the oracle's | 203 of 203 |
| PNG pixels sampled on shafts (largest channel difference from the shaft's colour) | 179 samples, 0 |
| Raises against `numpy.linalg.solve` (largest difference) | 6 raises, 1.3e-15 |
| Renders the same bytes twice (SVG and PNG) | 34 / 34 |
| Refusals named | 5 / 5 |
| Real-artifact figures | 11 |
| MANTRA revision | a working tree based at `12fa3ab09e` with uncommitted changes to the code |
<!-- summary:end -->

## Fixtures

<!-- fixtures:start -->
| Fixture | What it states | Rows | Views |
|---|---|---:|---|
| `linear` | (1, 0.5) at every point of a 3 x 3 grid: equal parallel arrows from each base to base + components | 9 | `linear.signed` |
| `orthogonal` | (-(b - 3), a - 3) on a 5 x 5 grid: every arrow at a right angle to its radius on the page, exactly zero at the centre | 25 | `orthogonal.signed` |
| `unequal` | a radial field of size r^4 / 16 for r from 1 to 2.83 (a factor of 64): lengths compare under a declared factor, and are all one length when only direction is drawn | 25 | `unequal.signed`, `unequal.direction`, `unequal.middle`, `unequal.tip` |
| `reversed` | the linear fixture's field with a and b reversed: every arrow turned with its axes | 9 | `reversed.signed` |
| `aspect` | (0.1, 100) where a spans 1 and b spans 1000: the arrow's direction on the page is the axes', not the components' ratio | 9 | `aspect.signed`, `aspect.direction` |
| `log` | (a, 0.2 b) with a on log10 and b on sqrt: each tangent crosses its axis by the transform's derivative at its base (1/ln 10 decades along a), not by mapping an endpoint | 12 | `log.tangent` |
| `log_step` | the log fixture's components as displacements: each runs to the mapped point base + step, which is not where the tangent of the same components points | 12 | `log.displacement` |
| `states` | twelve rows, three valid and one in each other state: only valid rows are arrows, every other state keeps its rows, its marks and its count | 12 | `states.all`, `states.stride`, `states.ranked`, `states.unknown_id` |
| `edges` | one arrow inside, one crossing the edge, one beyond it, one a billionth of a unit long, one exactly zero: five display outcomes, kept apart | 5 | `edges.signed` |
| `axes` | three unsigned axes through their base points: a headless line centred on the base, the same drawing for a vector and its negative | 3 | `axes.middle` |
| `covector` | the same rows declared a covector: refused as a tangent, drawn only under the declared Euclidean reading of the chart | 9 | `covector.euclidean` |
| `raising` | the cross-term metric of the issue (restricting first gives zero, projecting after gives (-1/3, 0)), a change of chart x = A y (the tangent, its norm and its pairing are one object in both charts), and metrics that do not factor | 0 |  |
<!-- fixtures:end -->

## Figures against the oracle

"Supplied / valid / selected / arrows" are the layer's own recorded counts: a selection thins the
display, never the denominator.

<!-- figures:start -->
| Figure | Kind | Length | Anchor | Supplied / valid / selected / arrows | Display outcomes | Vertices checked | Largest difference (px) | PNG samples |
|---|---|---|---|---:|---|---:|---:|---:|
| `linear.signed` | supplied vector | signed raw | tail | 9 / 9 / 9 / 9 | 9 drawn | 45 | 0.0053 | 9 |
| `orthogonal.signed` | supplied vector | signed raw | tail | 25 / 24 / 25 / 24 | 24 drawn | 120 | 0.0057 | 24 |
| `unequal.signed` | supplied vector | signed raw | tail | 25 / 24 / 25 / 24 | 4 clipped, 20 drawn | 112 | 0.0054 | 12 |
| `unequal.direction` | supplied vector | direction only | tail | 25 / 24 / 25 / 24 | 24 drawn | 120 | 0.0054 | 24 |
| `unequal.middle` | supplied vector | fixed length | middle | 25 / 24 / 25 / 24 | 24 drawn | 120 | 0.0060 | 24 |
| `unequal.tip` | supplied vector | signed raw | tip | 25 / 24 / 25 / 24 | 24 drawn | 112 | 0.0054 | 16 |
| `reversed.signed` | supplied vector | signed raw | tail | 9 / 9 / 9 / 9 | 9 drawn | 45 | 0.0047 | 9 |
| `aspect.signed` | supplied vector | signed raw | tail | 9 / 9 / 9 / 9 | 9 drawn | 45 | 0.0060 | 9 |
| `aspect.direction` | supplied vector | direction only | tail | 9 / 9 / 9 / 9 | 9 drawn | 45 | 0.0054 | 9 |
| `log.tangent` | supplied vector | signed raw | tail | 12 / 12 / 12 / 12 | 12 drawn | 60 | 0.0054 | 12 |
| `log.displacement` | displacement | signed raw | tail | 12 / 12 / 12 / 12 | 12 drawn | 60 | 0.0067 | 12 |
| `states.all` | supplied vector | fixed length | tail | 12 / 3 / 12 / 3 | 3 drawn | 15 | 0.0060 | 3 |
| `states.stride` | supplied vector | fixed length | tail | 12 / 3 / 6 / 2 | 2 drawn | 10 | 0.0060 | 2 |
| `states.ranked` | supplied vector | fixed length | tail | 12 / 3 / 6 / 2 | 2 drawn | 10 | 0.0060 | 2 |
| `edges.signed` | supplied vector | signed raw | tail | 5 / 5 / 5 / 5 | 2 clipped, 1 drawn, 1 outside view, 1 zero pixels | 15 | 0.0060 | 1 |
| `axes.middle` | eigenaxis | fixed length | middle | 3 / 3 / 3 / 3 | 3 drawn | 6 | 0.0021 | 3 |
| `covector.euclidean` | covector | signed raw | tail | 9 / 8 / 9 / 8 | 8 drawn | 40 | 0.0042 | 8 |
<!-- figures:end -->

## States and selection

Twelve rows, three of them valid and one in each other state. A selection is applied to the rows
supplied, by id or grid index: a selected row that is not valid is a mark in its state's layer, and
its place is not refilled from its neighbours.

<!-- states:start -->
| Figure | Selection | Rows selected | States in the table | State layers drawn |
|---|---|---|---|---|
| `states.all` | all v1 | `g00`, `g01`, `g02`, `g03`, `g10`, `g11`, `g12`, `g13`, `g20`, `g21`, `g22`, `g23` | 1 exact zero, 1 excluded, 1 failed derivative, 1 failed metric, 1 masked by source, 1 missing, 1 out of bounds, 1 unqualified, 1 unsupported, 3 valid | `exact_zero`, `excluded`, `failed_derivative`, `failed_metric`, `masked_by_source`, `missing`, `out_of_bounds`, `unqualified`, `unsupported` |
| `states.stride` | grid stride v1 | `g00`, `g02`, `g10`, `g12`, `g20`, `g22` | 1 exact zero, 1 excluded, 1 failed derivative, 1 failed metric, 1 masked by source, 1 missing, 1 out of bounds, 1 unqualified, 1 unsupported, 3 valid | `failed_derivative`, `missing`, `out_of_bounds`, `unsupported` |
| `states.ranked` | seeded rank v1 | `g00`, `g01`, `g10`, `g20`, `g21`, `g23` | 1 exact zero, 1 excluded, 1 failed derivative, 1 failed metric, 1 masked by source, 1 missing, 1 out of bounds, 1 unqualified, 1 unsupported, 3 valid | `exact_zero`, `excluded`, `failed_derivative`, `masked_by_source` |
<!-- states:end -->

## Raising

`G = [[2, 0, 1], [0, 3, 0], [1, 0, 2]]` and `b = (0, 0, 1)` for the `cross` cases. `chart.y` is
`chart.x` in the chart `x = A y`: its differential is `A^T b` and its metric `A^T G A`.

<!-- raising:start -->
| Case | Restriction | Sense | Components | Omitted components | Check |
|---|---|---|---|---|---|
| `cross.restricted` | restricted then raised | ascent | (0, 0) |  | 0.0e+00 from numpy |
| `cross.projected` | projected ambient | ascent | (-0.333333, 0) | (0.666667) | 2.2e-16 from numpy |
| `cross.descent` | projected ambient | descent | (0.333333, -0) | (-0.666667) | 2.2e-16 from numpy |
| `chart.x` | full chart | ascent | (0.543201, -1.38102, 0.211048) |  | 2.2e-16 from numpy |
| `chart.y` | full chart | ascent | (-0.196524, -2.44714, 0.180004) |  | 1.3e-15 from numpy; against the other chart: components 1.1e-16, norm 2.2e-16, pairing 4.4e-16 |
| `chart.x_slice` | restricted then raised | descent | (-0.398305, -0.110169) |  | 5.6e-17 from numpy |
| `indefinite` | full chart | ascent | refused |  | numerical failure: matrix is not numerically positive definite (numpy's smallest eigenvalue: -1) |
| `singular` | full chart | ascent | refused |  | numerical failure: matrix is not numerically positive definite (numpy's smallest eigenvalue: 0) |
| `unsigned` | full chart | signed | refused |  | a raised direction is an ascent or a descent direction, not `signed` |
<!-- raising:end -->

## Real artifacts

The exploration is the frozen bundle `fixtures/activity.bundle` (a bundle carries its run's id and
time, so the figures are built from the frozen one), compared with a run of the same request made
by the study; the geometry report is run by the study from `fixtures/geometry.request.json` on the
same model and events.

<!-- real:start -->
| Source | What the run holds |
|---|---|
| The frozen exploration against a run of its request now | 32 points, largest relative difference 0.0e+00 |
| A bare differential (`--from gradients` alone) | refused by name |
| Differentials under the declared Euclidean reading | `covector`, `identity_chart_euclidean`, `restricted`; 32 rows of 32 points (scrambled_sobol:2^4x2_seed20260930); largest difference from the point table 0 |
| The same exploration with a failed point, a failed gradient and a profile not converged | 32 rows kept, 29 arrows; 2 failed derivative, 1 unqualified, 29 valid |
| Raised on the slice by the geometry report's information | `raised_direction`, `descent`, `restricted_then_raised`, metric `individual_expected_fim_at_eta_zero` `frozen_at`; largest relative difference from a NumPy 2 x 2 solve 1.7e-18 |
| Geodesic initial tangents | 4 branches; metric norm within 2.2e-16 of one; difference from the report 0; with one path failed, 4 arrows still drawn |
| Natural-scale tangents (approximate) | largest relative difference from the exact pushforward 2.7e-08; with two unavailable: 1 failed derivative, 1 missing, 2 valid |
| Weak-direction steps | `displacement`, 8 steps, each to the report's point plus its `chart_delta` |
| Eigendirections | 3 axes, `headless`; largest difference from `numpy.linalg.eigh` up to sign 3.3e-16 |
<!-- real:end -->

The raised view names its operator and where it was evaluated: a metric gradient under the
geometry report's information frozen at that report's point. The metric at each row's own point is
in no artifact, and the figure does not claim it.

## Differentials over their surface

A tensor grid's `grid_differential` summary keeps the exact chart gradient at every grid point
(`docs/surface-exploration.md`, "Grid differentials"), and `mantra plot slice --vectors` draws it
over the grid's own surface, each arrow joined to its point by id (`docs/plotting.md`, "Over the
surface"). The grid is the frozen bundle `fixtures/grid.bundle` (9 x 9 over `log_CL` and `log_V`,
held at the anchor), compared with a run of `fixtures/grid.request.json` made by the study and with
the same request without the summary.

The oracle is the grid's own values. A central difference over one step and over two have errors in
the ratio four to one where the retained gradient is the surface's derivative (second order), and
their Richardson combination `(4 D_h - D_2h) / 3` removes that leading term, leaving at most a
tenth of the one-step error (the next term and the values' own rounding);
a gradient read at another point, of another objective or with its components swapped would not
converge to it. Errors are relative to `max(1, |gradient|)`, over the points two steps from the
grid's edge along each axis.

<!-- grid:start -->
|  |  |
|---|---|
| The frozen grid against a run of its request now | 81 points (tensor_grid:9_per_axis), largest relative difference 0.0e+00 |
| The same request without `grid_differential` | its point table is this one without the gradients |
| Points with a gradient | 81 of 81 (0 failed, 0 not evaluated) |
| Over the surface (`plot slice --view filled-contours --vectors`) | 81 rows, 81 joined by point id; largest difference from the point table 0; anchor `middle`, `direction_only`; panel half a step past the grid: yes |
| The arrows' ink | shafts in `#1A1A1A` (the theme's text), each over a halo (81) |
| A failed gradient, thinned by `--stride 2,2` | 81 rows kept, 24 arrows; 1 failed derivative, 80 valid |

| Axis | Step | Central difference, one step | Two steps | Ratio | Richardson |
|---|---:|---:|---:|---:|---:|
| `log_CL` | 0.0625 | 7.4e-06 | 3.0e-05 | 4.021 | 4.7e-07 |
| `log_V` | 0.0625 | 6.8e-03 | 2.7e-02 | 4.005 | 2.2e-05 |
<!-- grid:end -->

## Refusals

<!-- refusals:start -->
| Request | Must name | Refusal |
|---|---|---|
| `states.unknown_id` | `supplies no vector `nope`` | the source supplies no vector `nope` |
| `covector.bare` | `a covector is not a tangent` | layers[0].vector.representation: a covector is not a tangent: it is drawn as an arrow only under the declared `identity_chart_euclidean` representation, or raised by a declared metric into a `raised_direction` |
<!-- refusals:end -->

## Gallery

<!-- gallery:start -->
**`orthogonal.signed`**

![orthogonal.signed](assets/orthogonal_signed.png)

**`unequal.direction`**

![unequal.direction](assets/unequal_direction.png)

**`log.tangent`**

![log.tangent](assets/log_tangent.png)

**`log.displacement`**

![log.displacement](assets/log_displacement.png)

**`reversed.signed`**

![reversed.signed](assets/reversed_signed.png)

**`states.all`**

![states.all](assets/states_all.png)

**`real.gradients_raised`**

![real.gradients_raised](assets/real_gradients_raised.png)

**`real.tangents`**

![real.tangents](assets/real_tangents.png)

**`real.eigenaxes`**

![real.eigenaxes](assets/real_eigenaxes.png)

**`real.grid_overlay`**

![real.grid_overlay](assets/real_grid_overlay.png)

**`real.grid_failed_gradient`**

![real.grid_failed_gradient](assets/real_grid_failed_gradient.png)
<!-- gallery:end -->

<!-- evidence-tier: full -->
