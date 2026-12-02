# Surfaces in a 3-D scene (issue #361)

A `surface` layer draws a quantity over one complete rectilinear grid as a height in a declared box
through a declared camera (`docs/plotting.md`, "Surfaces"). One regular-grid contract
(`SurfaceGridSource`) and one builder (`crates/mantra-plot/src/surface.rs`) serve every producer, and
the renderer (`crates/mantra-plot-render/src/surface.rs`) paints the triangles in the height-field
painter's order: no depth buffer, so the SVG is vector geometry and the PNG is that SVG rasterized.
This study holds them to an oracle written in `validation/scripts/surfaces_evidence.py` with NumPy,
which shares no code with them:

- **Projection.** The oracle maps each grid vertex into the box from the figure's own scales and
  scene (each axis's transform, its declared limits or the values' unpadded range, reversed where
  declared) and projects it through the declared camera. Every vertex of every whole triangle in the
  SVG must be that projection under one scale and offset, fitted by least squares, to within 0.01 px:
  the scene writes two decimals.
- **Visibility.** At a 90 x 90 lattice of page points, of every drawn triangle covering the point the
  one painted last must be the nearest to the eye, its depth from the oracle's own projection (linear
  on the page for an orthographic camera, its reciprocal for a perspective one), never from the
  renderer's order.
- **Colour.** Each triangle's fill must be the palette's colour, computed here from the theme's stops,
  at the mean of its three vertices' transformed values; PNG pixels well inside the triangle painted on
  top, and clear of every triangle painted after it, must be that colour.
- **Holes and clipping.** The cells drawn must be exactly those whose four vertices have a height the
  z scale can place (a failed, missing, excluded or out-of-bounds sample is a hole of the cells it
  touches, never filled), and the counts of triangles the record says were cut or dropped by declared
  limits must be the oracle's own clipping of each triangle against the box.
- **Order and round trip.** Every figure is built again from its samples in another order and must
  have the same digest, validate, and come back unchanged through `mantra plot migrate`; every render
  is repeated byte for byte.

The two real artifacts are a held-at-anchor `LaplaceContinuous` exploration over a 15 x 15 tensor grid
of `log_CL` and `log_V` (the frozen bundle `fixtures/objective.bundle`, a bundle carrying its run's id
and time, held to a run of `fixtures/objective.request.json` made now) and a decision report of dose
amount x dosing interval x the heavy group's dose (`fixtures/dose_interval.decision-request.json`, an
`enumerate` with `declare_grid`), run by `mantra design` and drawn as its criterion over dose and
interval with the third axis held. The issue's dose x sampling-time surface needs a producer that
keeps a sampling design's candidate grid; that, and a `scan`'s grid, are #372.

`just validation` runs it (`just surfaces-evidence` alone); the Rust tests are
`crates/mantra-plot-spec/tests/scene.rs`, `crates/mantra-plot-render/tests/surface.rs` (a brute-force
depth oracle of its own, and a probe that a wrong column or triangle order fails it),
`crates/mantra-plot/tests/surface.rs`, `crates/mantra-design/tests/declared_grid.rs` and
`crates/mantra-cli/tests/plot_analysis_cli.rs`.

## Summary

<!-- summary:start -->
|  |  |
|---|---|
| Analytical fixtures (refusals included) | 12 |
| Scenes built from them | 20 |
| Valid, and the same after `mantra plot migrate` | 20 / 20 |
| The same figure from the samples in another order | 20 / 20 |
| Vertices on one projection of the data (largest residual, CSS pixels) | 17,094 vertices, 0.0071 |
| Lattice points where the triangle painted last is the nearest | 80,287 of 80,287 (9,534 with surfaces overlapping) |
| Triangle fills against the palette at their mean value (largest channel difference) | 5,840 triangles, 0 |
| PNG pixels inside the top triangle (largest channel difference) | 22,043 samples, 0 |
| Hole cells recorded as the oracle finds them | 22 / 22 |
| Renders the same bytes twice (SVG and PNG) | 40 / 40 |
| Refusals named | 4 / 4 |
| MANTRA revision | a working tree based at `4080134665` with uncommitted changes to the code |
<!-- summary:end -->

## Fixtures

<!-- fixtures:start -->
| Fixture | What it states | Samples | Scenes |
|---|---|---:|---|
| `plane` | z = 0.5 x - 0.3 y: no part hides another from above; every vertex on one projection | 169 | `plane.orthographic`, `plane.rolled` |
| `paraboloid` | z = x^2 + y^2 / 2: the near rim hides the bowl's floor from low cameras | 169 | `paraboloid.orthographic`, `paraboloid.low`, `paraboloid.perspective` |
| `saddle` | z = x^2 - y^2 + 0.3 sin 3x: ridges fold over valleys from every quadrant of azimuth | 225 | `saddle.azimuth_-150`, `saddle.azimuth_-60`, `saddle.azimuth_30`, `saddle.azimuth_120`, `saddle.perspective`, `saddle.perspective_far` |
| `ellipsoid` | z = sqrt(1 - x^2 - y^2) inside the disc; outside it every sample is out of bounds, so the cells around the rim are holes | 289 | `ellipsoid.above`, `ellipsoid.below` |
| `clipped` | z = x^2 + y^2 drawn with x limited to [-0.5, 1] and z to [0, 1]: triangles outside are dropped and those across a limit cut, in 3-D, before projection | 169 | `clipped.limits`, `clipped.perspective` |
| `axes` | x on a log scale over three decades, y reversed with nonuniform spacing, z on a log scale: the box is the transformed domains | 104 | `axes.log_reversed`, `axes.perspective` |
| `units` | x in micro-units, y in mega-units, z in 1e12: the box normalizes each axis, so the drawing is the unit grid's | 63 | `units.orthographic` |
| `holes` | cos 2x cos 2y on a 9 x 9 grid with one failed, one missing and one excluded sample: each an interior vertex, a hole of four cells, never filled | 81 | `holes.orthographic`, `holes.diverging` |
| `refused_scattered` | a scattered set of samples | 9 | `refused.scattered` |
| `refused_twice` | an id supplied twice | 9 | `refused.duplicate` |
| `refused_nan` | a finite sample with no value | 9 | `refused.disguised` |
| `refused_large` | more cells than the scene allows | 9 | `refused.cells` |
<!-- fixtures:end -->

## Scenes against the oracle

Holes and clipping are given as the record's count, then the oracle's. Nothing is drawn of a cell with
a hole, so its triangles are not counted as cut or dropped.

<!-- figures:start -->
| Scene | Projection | Grid | Cells | Holes (drawn / oracle) | Cut, dropped (drawn / oracle) | Triangles | Projection residual (px) | Nearest painted last (overlapping) | Fill difference | PNG samples |
|---|---|---|---:|---|---|---:|---:|---|---:|---|
| `plane.orthographic` | orthographic | 13 x 13 | 144 | 0 / 0 | 0, 0 / 0, 0 | 288 | 0.0051 | 1714 / 1714 (0) | 0 | 0 (max 0) |
| `plane.rolled` | orthographic | 13 x 13 | 144 | 0 / 0 | 0, 0 / 0, 0 | 288 | 0.0050 | 1204 / 1204 (0) | 0 | 0 (max 0) |
| `paraboloid.orthographic` | orthographic | 13 x 13 | 144 | 0 / 0 | 0, 0 / 0, 0 | 288 | 0.0050 | 3265 / 3265 (396) | 0 | 878 (max 0) |
| `paraboloid.low` | orthographic | 13 x 13 | 144 | 0 / 0 | 0, 0 / 0, 0 | 288 | 0.0058 | 3154 / 3154 (1133) | 0 | 1194 (max 0) |
| `paraboloid.perspective` | perspective | 13 x 13 | 144 | 0 / 0 | 0, 0 / 0, 0 | 288 | 0.0053 | 3575 / 3575 (1194) | 0 | 1180 (max 0) |
| `saddle.azimuth_-150` | orthographic | 15 x 15 | 196 | 0 / 0 | 0, 0 / 0, 0 | 392 | 0.0055 | 3927 / 3927 (258) | 0 | 872 (max 0) |
| `saddle.azimuth_-60` | orthographic | 15 x 15 | 196 | 0 / 0 | 0, 0 / 0, 0 | 392 | 0.0051 | 3840 / 3840 (186) | 0 | 715 (max 0) |
| `saddle.azimuth_30` | orthographic | 15 x 15 | 196 | 0 / 0 | 0, 0 / 0, 0 | 392 | 0.0053 | 3953 / 3953 (40) | 0 | 800 (max 0) |
| `saddle.azimuth_120` | orthographic | 15 x 15 | 196 | 0 / 0 | 0, 0 / 0, 0 | 392 | 0.0051 | 3743 / 3743 (7) | 0 | 814 (max 0) |
| `saddle.perspective` | perspective | 15 x 15 | 196 | 0 / 0 | 0, 0 / 0, 0 | 392 | 0.0052 | 4352 / 4352 (147) | 0 | 736 (max 0) |
| `saddle.perspective_far` | perspective | 15 x 15 | 196 | 0 / 0 | 0, 0 / 0, 0 | 392 | 0.0051 | 4699 / 4699 (28) | 0 | 977 (max 0) |
| `ellipsoid.above` | orthographic | 17 x 17 | 256 | 116 / 116 | 0, 0 / 0, 0 | 280 | 0.0051 | 4459 / 4459 (1201) | 0 | 496 (max 0) |
| `ellipsoid.below` | orthographic | 17 x 17 | 256 | 116 / 116 | 0, 0 / 0, 0 | 280 | 0.0050 | 4373 / 4373 (1449) | 0 | 363 (max 0) |
| `clipped.limits` | orthographic | 13 x 13 | 144 | 0 / 0 | 71, 64 / 71, 64 | 224 | 0.0071 | 3866 / 3866 (1415) | 0 | 1210 (max 0) |
| `clipped.perspective` | perspective | 13 x 13 | 144 | 0 / 0 | 71, 64 / 71, 64 | 224 | 0.0055 | 4658 / 4658 (1239) | 0 | 1500 (max 0) |
| `axes.log_reversed` | orthographic | 13 x 8 | 84 | 0 / 0 | 0, 0 / 0, 0 | 168 | 0.0053 | 2832 / 2832 (0) | 0 | 499 (max 0) |
| `axes.perspective` | perspective | 13 x 8 | 84 | 0 / 0 | 0, 0 / 0, 0 | 168 | 0.0054 | 3973 / 3973 (0) | 0 | 1543 (max 0) |
| `units.orthographic` | orthographic | 9 x 7 | 48 | 0 / 0 | 0, 0 / 0, 0 | 96 | 0.0052 | 3707 / 3707 (212) | 0 | 2092 (max 0) |
| `holes.orthographic` | orthographic | 9 x 9 | 64 | 12 / 12 | 0, 0 / 0, 0 | 104 | 0.0051 | 3734 / 3734 (126) | 0 | 1298 (max 0) |
| `holes.diverging` | orthographic | 9 x 9 | 64 | 12 / 12 | 0, 0 / 0, 0 | 104 | 0.0051 | 3734 / 3734 (126) | 0 | 1298 (max 0) |
| `real.objective` | orthographic | 15 x 15 | 196 | 0 / 0 | 0, 0 / 0, 0 | 392 | 0.0050 | 3754 / 3754 (377) | 0 | 455 (max 0) |
| `real.decision` | orthographic | 3 x 3 | 4 | 0 / 0 | 0, 0 / 0, 0 | 8 | 0.0052 | 3771 / 3771 (0) | 0 | 3123 (max 0) |
<!-- figures:end -->

## Real artifacts

<!-- real:start -->
| Artifact | What the run holds |
|---|---|
| The frozen exploration against a run of its request now | 225 points, largest relative difference 0.0e+00 |
| The exploration's surface | `laplace_continuous_observed_nll` over a 15 x 15 grid; heights are the point table's values: yes; sources `run_bundle:surface_exploration_report`, `surface_exploration_points` |
| The same figure from above (`--view top-down`) | a bilinear field: yes; no scene record: yes |
| The decision report's declared grid | `dose` (3), `interval` (3), `heavy` (2), `row_major_last_axis_fastest`; 18 candidates, 0 not at their coordinates or criterion |
<!-- real:end -->

## Refusals

<!-- refusals:start -->
| Request | Must name | Refusal |
|---|---|---|
| `refused.scattered` | `not one complete grid` | the samples are not one complete grid: 9 vertices on 4 x and 3 y: an irregular or scattered table is not a rectilinear grid |
| `refused.duplicate` | `is supplied twice` | the sample id `p00_00` is supplied twice |
| `refused.disguised` | `a non-finite value is a state` | the sample `p00_00` is `finite` with the value NaN: a non-finite value is a state, not a number |
| `refused.cells` | `never decimated` | the surface has 4 cells; the scene draws at most 3 (`max_cells`): a surface is never decimated |
<!-- refusals:end -->

## Gallery

<!-- gallery:start -->
**`paraboloid.orthographic`**

![paraboloid.orthographic](assets/paraboloid_orthographic.png)

**`saddle.perspective`**

![saddle.perspective](assets/saddle_perspective.png)

**`ellipsoid.below`**

![ellipsoid.below](assets/ellipsoid_below.png)

**`clipped.limits`**

![clipped.limits](assets/clipped_limits.png)

**`axes.log_reversed`**

![axes.log_reversed](assets/axes_log_reversed.png)

**`holes.orthographic`**

![holes.orthographic](assets/holes_orthographic.png)

**`real.objective`**

![real.objective](assets/real_objective.png)

**`real.objective_top_down`**

![real.objective_top_down](assets/real_objective_top_down.png)

**`real.decision`**

![real.decision](assets/real_decision.png)
<!-- gallery:end -->

<!-- evidence-tier: full -->
