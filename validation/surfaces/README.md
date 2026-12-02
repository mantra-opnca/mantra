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
  at the mean of its three vertices' transformed values. Where the eye sees the triangle's underside
  (the oracle's own normal, facing up the box, points away from the eye) and the scene declares
  `two_sided_v1`, the fill must be that colour mixed 40% toward the theme's text colour. Under every
  shading, the record must count the undersides the oracle sees. PNG pixels well inside the triangle
  painted on top, and clear of every triangle painted after it, must be that colour. The cap from
  below is drawn both ways (`ellipsoid.below`, flat, the default; `ellipsoid.below_two_sided`): from
  below, its near half's underside covers the far half's top, which is correct but can read as the
  back drawn over the front.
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
interval with the third axis held. The same exploration is run again over `log_Ka` held at nine
values, the anchor's and 0.2 apart to 0.8 either side (`fixtures/objective_frames.request.json`, a frame coordinate; frozen
as `fixtures/objective_frames.bundle` and held to a run made now, so its run id does not change between
reruns); its frame at the anchor must be the unframed frozen bundle's points bit for bit. The issue's dose x sampling-time surface needs a producer that
keeps a sampling design's candidate grid; that, and a `scan`'s grid, are #372.

`just validation` runs it (`just surfaces-evidence` alone); the Rust tests are
`crates/mantra-plot-spec/tests/scene.rs`, `crates/mantra-plot-spec/tests/frames.rs`,
`crates/mantra-plot-render/tests/surface.rs`, `crates/mantra-plot-render/tests/html.rs` (a brute-force
depth oracle of its own, and a probe that a wrong column or triangle order fails it),
`crates/mantra-plot/tests/surface.rs`, `crates/mantra-design/tests/declared_grid.rs` and
`crates/mantra-cli/tests/plot_analysis_cli.rs`.

## Summary

<!-- summary:start -->
|  |  |
|---|---|
| Analytical fixtures (refusals included) | 16 |
| Scenes built from them | 24 |
| Valid, and the same after `mantra plot migrate` | 24 / 24 |
| The same figure from the samples in another order | 24 / 24 |
| Vertices on one projection of the data (largest residual, CSS pixels) | 35,070 vertices, 0.0071 |
| Lattice points where the triangle painted last is the nearest | 160,438 of 160,438 (14,384 with surfaces overlapping) |
| Triangle fills against the palette at their mean value (largest channel difference) | 11,832 triangles, 0 |
| PNG pixels inside the top triangle (largest channel difference) | 33,204 samples, 0 |
| Undersides seen, recorded as the oracle sees them | 1,964 triangles; 43 / 43 scenes agree |
| Frames drawn alone that are the frame `plot frames` writes in the sequence | 17 / 17 |
| HTML pages: poster the SVG, payload the oracle's cells, every row, every control named, nothing fetched | 5 / 5 |
| Hole cells recorded as the oracle finds them | 43 / 43 |
| Renders the same bytes twice (SVG and PNG) | 48 / 48 |
| Refusals named | 6 / 6 |
| MANTRA revision | a working tree based at `ccd312ecc8` with uncommitted changes to the code |
<!-- summary:end -->

## Fixtures

<!-- fixtures:start -->
| Fixture | What it states | Samples | Scenes |
|---|---|---:|---|
| `plane` | z = 0.5 x - 0.3 y: no part hides another from above; every vertex on one projection | 169 | `plane.orthographic`, `plane.rolled` |
| `paraboloid` | z = x^2 + y^2 / 2: the near rim hides the bowl's floor from low cameras | 169 | `paraboloid.orthographic`, `paraboloid.low`, `paraboloid.perspective` |
| `saddle` | z = x^2 - y^2 + 0.3 sin 3x: ridges fold over valleys from every quadrant of azimuth | 225 | `saddle.azimuth_-150`, `saddle.azimuth_-60`, `saddle.azimuth_30`, `saddle.azimuth_120`, `saddle.perspective`, `saddle.perspective_far` |
| `ellipsoid` | z = sqrt(1 - x^2 - y^2) inside the disc; outside it every sample is out of bounds, so the cells around the rim are holes | 289 | `ellipsoid.above`, `ellipsoid.below`, `ellipsoid.below_two_sided` |
| `clipped` | z = x^2 + y^2 drawn with x limited to [-0.5, 1] and z to [0, 1]: triangles outside are dropped and those across a limit cut, in 3-D, before projection | 169 | `clipped.limits`, `clipped.perspective` |
| `axes` | x on a log scale over three decades, y reversed with nonuniform spacing, z on a log scale: the box is the transformed domains | 104 | `axes.log_reversed`, `axes.perspective` |
| `units` | x in micro-units, y in mega-units, z in 1e12: the box normalizes each axis, so the drawing is the unit grid's | 63 | `units.orthographic` |
| `holes` | cos 2x cos 2y on a 9 x 9 grid with one failed, one missing and one excluded sample: each an interior vertex, a hole of four cells, never filled | 81 | `holes.orthographic`, `holes.diverging` |
| `frames` | z = k (x^2 + y^2) for k = 0.5, 1, 2 as three frames, the deepest with a failed sample: every frame on the union of the domains, or each on its own (said on the page) | 363 | `frames.global`, `frames.per_frame` |
| `levels` | two categorical frames (fasted, fed) of a ridge that shifts: a frame's value is a level, never a number | 242 | `levels.global` |
| `refused_scattered` | a scattered set of samples | 9 | `refused.scattered` |
| `refused_twice` | an id supplied twice | 9 | `refused.duplicate` |
| `refused_nan` | a finite sample with no value | 9 | `refused.disguised` |
| `refused_large` | more cells than the scene allows | 9 | `refused.cells` |
| `refused_frame` | samples naming a frame the axis does not declare | 242 | `refused.frame` |
| `refused_frame_twice` | a frame axis declaring one id twice | 121 | `refused.frame_twice` |
<!-- fixtures:end -->

## Scenes against the oracle

Holes and clipping are given as the record's count, then the oracle's. Nothing is drawn of a cell with
a hole, so its triangles are not counted as cut or dropped.

<!-- figures:start -->
| Scene | Projection | Grid | Cells | Holes (drawn / oracle) | Undersides (drawn / oracle) | Cut, dropped (drawn / oracle) | Triangles | Projection residual (px) | Nearest painted last (overlapping) | Fill difference | PNG samples |
|---|---|---|---:|---|---|---|---:|---:|---|---:|---|
| `plane.orthographic` | orthographic | 13 x 13 | 144 | 0 / 0 | 0 / 0 | 0, 0 / 0, 0 | 288 | 0.0051 | 1714 / 1714 (0) | 0 | 0 (max 0) |
| `plane.rolled` | orthographic | 13 x 13 | 144 | 0 / 0 | 0 / 0 | 0, 0 / 0, 0 | 288 | 0.0050 | 1204 / 1204 (0) | 0 | 0 (max 0) |
| `paraboloid.orthographic` | orthographic | 13 x 13 | 144 | 0 / 0 | 64 / 64 | 0, 0 / 0, 0 | 288 | 0.0050 | 3265 / 3265 (396) | 0 | 878 (max 0) |
| `paraboloid.low` | orthographic | 13 x 13 | 144 | 0 / 0 | 122 / 122 | 0, 0 / 0, 0 | 288 | 0.0058 | 3154 / 3154 (1133) | 0 | 1194 (max 0) |
| `paraboloid.perspective` | perspective | 13 x 13 | 144 | 0 / 0 | 68 / 68 | 0, 0 / 0, 0 | 288 | 0.0053 | 3575 / 3575 (1194) | 0 | 1180 (max 0) |
| `saddle.azimuth_-150` | orthographic | 15 x 15 | 196 | 0 / 0 | 84 / 84 | 0, 0 / 0, 0 | 392 | 0.0055 | 3927 / 3927 (258) | 0 | 872 (max 0) |
| `saddle.azimuth_-60` | orthographic | 15 x 15 | 196 | 0 / 0 | 88 / 88 | 0, 0 / 0, 0 | 392 | 0.0051 | 3840 / 3840 (186) | 0 | 715 (max 0) |
| `saddle.azimuth_30` | orthographic | 15 x 15 | 196 | 0 / 0 | 88 / 88 | 0, 0 / 0, 0 | 392 | 0.0053 | 3953 / 3953 (40) | 0 | 800 (max 0) |
| `saddle.azimuth_120` | orthographic | 15 x 15 | 196 | 0 / 0 | 70 / 70 | 0, 0 / 0, 0 | 392 | 0.0051 | 3743 / 3743 (7) | 0 | 814 (max 0) |
| `saddle.perspective` | perspective | 15 x 15 | 196 | 0 / 0 | 150 / 150 | 0, 0 / 0, 0 | 392 | 0.0052 | 4352 / 4352 (147) | 0 | 736 (max 0) |
| `saddle.perspective_far` | perspective | 15 x 15 | 196 | 0 / 0 | 32 / 32 | 0, 0 / 0, 0 | 392 | 0.0051 | 4699 / 4699 (28) | 0 | 977 (max 0) |
| `ellipsoid.above` | orthographic | 17 x 17 | 256 | 116 / 116 | 80 / 80 | 0, 0 / 0, 0 | 280 | 0.0051 | 4459 / 4459 (1201) | 0 | 496 (max 0) |
| `ellipsoid.below` | orthographic | 17 x 17 | 256 | 116 / 116 | 190 / 190 | 0, 0 / 0, 0 | 280 | 0.0050 | 4373 / 4373 (1449) | 0 | 363 (max 0) |
| `ellipsoid.below_two_sided` | orthographic | 17 x 17 | 256 | 116 / 116 | 190 / 190 | 0, 0 / 0, 0 | 280 | 0.0055 | 4368 / 4368 (1437) | 0 | 253 (max 0) |
| `clipped.limits` | orthographic | 13 x 13 | 144 | 0 / 0 | 91 / 91 | 71, 64 / 71, 64 | 224 | 0.0071 | 3866 / 3866 (1415) | 0 | 1210 (max 0) |
| `clipped.perspective` | perspective | 13 x 13 | 144 | 0 / 0 | 59 / 59 | 71, 64 / 71, 64 | 224 | 0.0055 | 4658 / 4658 (1239) | 0 | 1500 (max 0) |
| `axes.log_reversed` | orthographic | 13 x 8 | 84 | 0 / 0 | 0 / 0 | 0, 0 / 0, 0 | 168 | 0.0053 | 2832 / 2832 (0) | 0 | 499 (max 0) |
| `axes.perspective` | perspective | 13 x 8 | 84 | 0 / 0 | 0 / 0 | 0, 0 / 0, 0 | 168 | 0.0054 | 3973 / 3973 (0) | 0 | 1543 (max 0) |
| `units.orthographic` | orthographic | 9 x 7 | 48 | 0 / 0 | 22 / 22 | 0, 0 / 0, 0 | 96 | 0.0052 | 3707 / 3707 (212) | 0 | 2092 (max 0) |
| `holes.orthographic` | orthographic | 9 x 9 | 64 | 12 / 12 | 15 / 15 | 0, 0 / 0, 0 | 104 | 0.0051 | 3734 / 3734 (126) | 0 | 1298 (max 0) |
| `holes.diverging` | orthographic | 9 x 9 | 64 | 12 / 12 | 15 / 15 | 0, 0 / 0, 0 | 104 | 0.0051 | 3734 / 3734 (126) | 0 | 1298 (max 0) |
| `frames.global` | orthographic | 11 x 11 | 100 | 0 / 0 | 18 / 18 | 0, 0 / 0, 0 | 200 | 0.0050 | 3917 / 3917 (55) | 0 | 796 (max 0) |
| `frames.per_frame` | orthographic | 11 x 11 | 100 | 0 / 0 | 52 / 52 | 0, 0 / 0, 0 | 200 | 0.0053 | 3495 / 3495 (545) | 0 | 947 (max 0) |
| `levels.global` | orthographic | 11 x 11 | 100 | 0 / 0 | 8 / 8 | 0, 0 / 0, 0 | 200 | 0.0051 | 3302 / 3302 (4) | 0 | 1035 (max 0) |
| `real.objective` | orthographic | 15 x 15 | 196 | 0 / 0 | 96 / 96 | 0, 0 / 0, 0 | 392 | 0.0050 | 3754 / 3754 (377) | 0 | 455 (max 0) |
| `real.decision` | orthographic | 3 x 3 | 4 | 0 / 0 | 0 / 0 | 0, 0 / 0, 0 | 8 | 0.0052 | 3771 / 3771 (0) | 0 | 3123 (max 0) |
| `frames.global[shallow]` | orthographic | 11 x 11 | 100 | 0 / 0 | 0 / 0 | 0, 0 / 0, 0 | 200 | 0.0050 | 4185 / 4185 (0) | 0 | 532 (max 0) |
| `frames.global[middle]` | orthographic | 11 x 11 | 100 | 0 / 0 | 18 / 18 | 0, 0 / 0, 0 | 200 | 0.0050 | 3917 / 3917 (55) | 0 | 796 (max 0) |
| `frames.global[deep]` | orthographic | 11 x 11 | 100 | 4 / 4 | 48 / 48 | 0, 0 / 0, 0 | 192 | 0.0053 | 3515 / 3515 (520) | 0 | 942 (max 0) |
| `frames.per_frame[shallow]` | orthographic | 11 x 11 | 100 | 0 / 0 | 52 / 52 | 0, 0 / 0, 0 | 200 | 0.0053 | 3495 / 3495 (545) | 0 | 947 (max 0) |
| `frames.per_frame[middle]` | orthographic | 11 x 11 | 100 | 0 / 0 | 52 / 52 | 0, 0 / 0, 0 | 200 | 0.0053 | 3495 / 3495 (545) | 0 | 947 (max 0) |
| `frames.per_frame[deep]` | orthographic | 11 x 11 | 100 | 4 / 4 | 48 / 48 | 0, 0 / 0, 0 | 192 | 0.0057 | 3509 / 3509 (517) | 0 | 860 (max 0) |
| `levels.global[fasted]` | orthographic | 11 x 11 | 100 | 0 / 0 | 8 / 8 | 0, 0 / 0, 0 | 200 | 0.0051 | 3302 / 3302 (4) | 0 | 1035 (max 0) |
| `levels.global[fed]` | orthographic | 11 x 11 | 100 | 0 / 0 | 8 / 8 | 0, 0 / 0, 0 | 200 | 0.0052 | 3454 / 3454 (4) | 0 | 1099 (max 0) |
| `real.objective_frames[frame 0]` | orthographic | 15 x 15 | 196 | 0 / 0 | 19 / 19 | 0, 0 / 0, 0 | 392 | 0.0053 | 4310 / 4310 (439) | 0 | 238 (max 0) |
| `real.objective_frames[frame 1]` | orthographic | 15 x 15 | 196 | 0 / 0 | 13 / 13 | 0, 0 / 0, 0 | 392 | 0.0052 | 4114 / 4114 (67) | 0 | 112 (max 0) |
| `real.objective_frames[frame 2]` | orthographic | 15 x 15 | 196 | 0 / 0 | 9 / 9 | 0, 0 / 0, 0 | 392 | 0.0051 | 4093 / 4093 (27) | 0 | 94 (max 0) |
| `real.objective_frames[frame 3]` | orthographic | 15 x 15 | 196 | 0 / 0 | 11 / 11 | 0, 0 / 0, 0 | 392 | 0.0050 | 4059 / 4059 (39) | 0 | 127 (max 0) |
| `real.objective_frames[frame 4]` | orthographic | 15 x 15 | 196 | 0 / 0 | 12 / 12 | 0, 0 / 0, 0 | 392 | 0.0054 | 3955 / 3955 (7) | 0 | 93 (max 0) |
| `real.objective_frames[frame 5]` | orthographic | 15 x 15 | 196 | 0 / 0 | 14 / 14 | 0, 0 / 0, 0 | 392 | 0.0052 | 3932 / 3932 (7) | 0 | 84 (max 0) |
| `real.objective_frames[frame 6]` | orthographic | 15 x 15 | 196 | 0 / 0 | 14 / 14 | 0, 0 / 0, 0 | 392 | 0.0052 | 3931 / 3931 (7) | 0 | 78 (max 0) |
| `real.objective_frames[frame 7]` | orthographic | 15 x 15 | 196 | 0 / 0 | 16 / 16 | 0, 0 / 0, 0 | 392 | 0.0052 | 3918 / 3918 (11) | 0 | 79 (max 0) |
| `real.objective_frames[frame 8]` | orthographic | 15 x 15 | 196 | 0 / 0 | 20 / 20 | 0, 0 / 0, 0 | 392 | 0.0055 | 3885 / 3885 (15) | 0 | 67 (max 0) |
<!-- figures:end -->

## Real artifacts

<!-- real:start -->
| Artifact | What the run holds |
|---|---|
| The frozen exploration against a run of its request now | 225 points, largest relative difference 0.0e+00 |
| The exploration's surface | `laplace_continuous_observed_nll` over a 15 x 15 grid; heights are the point table's values: yes; sources `run_bundle:surface_exploration_report`, `surface_exploration_points` |
| The same figure from above (`--view top-down`) | a bilinear field: yes; no scene record: yes |
| The exploration repeated over a frame coordinate | `log_Ka` at 9 values (2025 points, `tensor_grid:15_per_axis_by_9_frames`); the frame at the anchor is the unframed exploration bit for bit: yes; the frozen bundle against a run now, largest relative difference 0.0e+00 |
| The decision report's declared grid | `dose` (3), `interval` (3), `heavy` (2), `row_major_last_axis_fastest`; 18 candidates, 0 not at their coordinates or criterion |
<!-- real:end -->

## Frames

A frame axis steps the scene through a fourth coordinate. Each frame below was drawn alone
(`plot render --frame`) and held to the same oracle as every scene above, with the frame's rows and
the domains the oracle selected for itself: the union over every frame where the domains are global,
the frame's own where they are declared `per_frame`. Each must be byte for byte the frame `plot
frames` writes in the sequence and must print its ticker.

<!-- frames:start -->
| Scene | Frame |  | Triangles | Hole cells | Nearest painted last | Fill difference | Ticker on the figure | Same as in the sequence |
|---|---|---|---:|---:|---|---:|---|---|
| `frames.global` | `shallow` |  | 200 | 0 | 4185 / 4185 | 0 | yes | yes |
| `frames.global` | `middle` | poster | 200 | 0 | 3917 / 3917 | 0 | yes | yes |
| `frames.global` | `deep` |  | 192 | 4 | 3515 / 3515 | 0 | yes | yes |
| `frames.per_frame` | `shallow` | poster | 200 | 0 | 3495 / 3495 | 0 | yes | yes |
| `frames.per_frame` | `middle` |  | 200 | 0 | 3495 / 3495 | 0 | yes | yes |
| `frames.per_frame` | `deep` |  | 192 | 4 | 3509 / 3509 | 0 | yes | yes |
| `levels.global` | `fasted` | poster | 200 | 0 | 3302 / 3302 | 0 | yes | yes |
| `levels.global` | `fed` |  | 200 | 0 | 3454 / 3454 | 0 | yes | yes |
| `real.objective_frames` | `frame 0` | poster | 392 | 0 | 4310 / 4310 | 0 | yes | yes |
| `real.objective_frames` | `frame 1` |  | 392 | 0 | 4114 / 4114 | 0 | yes | yes |
| `real.objective_frames` | `frame 2` |  | 392 | 0 | 4093 / 4093 | 0 | yes | yes |
| `real.objective_frames` | `frame 3` |  | 392 | 0 | 4059 / 4059 | 0 | yes | yes |
| `real.objective_frames` | `frame 4` |  | 392 | 0 | 3955 / 3955 | 0 | yes | yes |
| `real.objective_frames` | `frame 5` |  | 392 | 0 | 3932 / 3932 | 0 | yes | yes |
| `real.objective_frames` | `frame 6` |  | 392 | 0 | 3931 / 3931 | 0 | yes | yes |
| `real.objective_frames` | `frame 7` |  | 392 | 0 | 3918 / 3918 | 0 | yes | yes |
| `real.objective_frames` | `frame 8` |  | 392 | 0 | 3885 / 3885 | 0 | yes | yes |
<!-- frames:end -->

## The HTML page

`plot render --format html` writes a scene as one self-contained page. Each page below was parsed
with Python's `html.parser`. Its poster must be the SVG that `plot render` writes. Its payload must
hold exactly the oracle's cells of every frame, in box coordinates, with top and underside colours
from the theme's palette. Its table and CSV must hold every row, every control must have an
accessible name, and no `src` or `href` may leave the page. The viewer's behaviour in a browser
(paused on load, stepping, keys only with focus, reduced motion, the camera kept across frames, the
painted order against a depth oracle) is the on-demand browser tier.

Two of the pages are kept, byte for byte, to open in a browser from a checkout:
[`frames.global`](assets/frames_global.html), a bowl that deepens over three frames, and
[`real.objective_frames`](assets/real_objective_frames.html), the real exploration's objective over
`log_CL` and `log_V` in nine frames of `log_Ka`. Each is one file with no outside references: play,
step or scrub the frames, turn the camera with the sliders or the arrow keys, and read the summary and
data below the scene. Without scripts, it shows the poster, summary and data.

<!-- pages:start -->
| Page | Frames | Bytes | Cells | Box coordinates against the oracle | Colour difference | Rows (table / CSV) | Controls, all named | Outside references | Poster is the SVG | Per-frame warning | Same bytes twice |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|
| `frames.global` | 3 | 646,789 | 296 | 5.6e-17 | 0 | 363 / 363 | 11 | 0 | yes |  | yes |
| `frames.per_frame` | 3 | 626,690 | 296 | 5.6e-17 | 0 | 363 / 363 | 11 | 0 | yes | yes | yes |
| `levels.global` | 2 | 628,772 | 200 | 5.6e-17 | 0 | 242 / 242 | 11 | 0 | yes |  | yes |
| `real.objective` | 1 | 667,825 | 196 | 5.6e-17 | 0 | 225 / 225 | 5 | 0 | yes |  | yes |
| `real.objective_frames` | 9 | 2,320,468 | 1764 | 5.6e-17 | 0 | 2025 / 2025 | 11 | 0 | yes |  | yes |
<!-- pages:end -->

## The viewer in a browser

On demand (`just on-demand surface-browser`, `validation/scripts/surfaces_browser.py`): each page
below is opened in headless Chromium, and what the viewer painted is held to a NumPy oracle built
from the page's own payload. Every painted point must be the oracle's projection. At the declared
camera, the painted order and fills must be the poster SVG's. At three turned cameras (one from
below, one straight down), the triangle painted last at a lattice of points must be the nearest, and every fill must be
the side the oracle's normal faces. Canvas pixels clear of every lifted glyph must be their
triangle's fill. On the three pages with glyphs lifted onto the surface (`lift.*`), every piece the
payload carries must be painted once, at the oracle's projection of its box points at every camera;
at the declared camera every piece, head and mark of an arrow drawn `signed_raw` (cut into the same
pieces as on the poster) must be painted between the same triangles as in the poster SVG. The
behaviour checks cover these:

- the page is paused on the poster;
- keys act only with focus;
- stepping, scrubbing, playing to the end and looping work;
- the camera is kept across frames, and reset and "View from above" leave the frame;
- under reduced motion, play shows the next frame;
- without scripts, the page shows the poster, summary and data.

<!-- browser:start -->
Chromium 148.0.7778.96 through Playwright 1.60.0; `9b9b9d7da3`.

| Page | Frames | Cameras | Plane against the oracle | Nearest painted last | Wrong side's colour | Declared camera is the SVG's order | Canvas pixels | Behaviour checks | Lifted glyphs |
|---|---:|---:|---:|---|---:|---|---|---|---|
| `frames.global` | 3 | 4 | 1.1e-16 | 11450 / 11450 | 0 | yes | 196 (max 0) | 14 / 14 |  |
| `frames.per_frame` | 3 | 4 | 1.1e-16 | 10655 / 10655 | 0 | yes | 185 (max 0) | 14 / 14 |  |
| `levels.global` | 2 | 4 | 1.1e-16 | 10825 / 10825 | 0 | yes | 212 (max 0) | 14 / 14 |  |
| `ellipsoid.below` | 1 | 4 | 5.6e-17 | 11013 / 11013 | 0 | yes | 203 (max 0) | 6 / 6 |  |
| `saddle.perspective` | 1 | 4 | 2.2e-16 | 11893 / 11893 | 0 | yes | 243 (max 0) | 6 / 6 |  |
| `lift.frames` | 2 | 4 | 1.1e-16 | 12164 / 12164 | 0 | yes | 135 (max 0) | 14 / 14 | 2 / 2 pieces, 1e-12 px |
| `lift.hill_perspective` | 1 | 4 | 2.2e-16 | 11652 / 11652 | 0 | yes | 165 (max 0) | 6 / 6 | 47 / 47 pieces, 2e-12 px; 49 / 49 parts as the poster |
| `lift.hill_low` | 1 | 4 | 1.1e-16 | 11179 / 11179 | 0 | yes | 205 (max 0) | 6 / 6 | 47 / 47 pieces, 2e-12 px; 48 / 48 parts as the poster |
<!-- browser:end -->

## On the surface

A vector or point layer lifted onto a surface (`graph_lift`, `docs/plotting.md`, "On the surface")
is drawn in the scene at its vertex, an arrow along the graph's tangent: the display map's
derivative applied to the row's `(u, v, w)`, `w` the height's change along `(u, v)` from the
producer's own derivative, never the mesh's. `validation/scripts/surfaces_lift_evidence.py` builds
analytical surfaces with the production builder, lifts tangents of their graphs onto them (each `w`
the function's own derivative, written there), draws a real exploration's retained differentials on
its own surface through `mantra plot surface --vectors`, and holds every rendering to this study's
oracle:

- **The tangent.** The arrow's direction in the box is the oracle's own display map differentiated by
  central differences, applied to `(u, v, w)`, its length the declared one at the page's scale
  (fitted from the triangles): every drawn piece lies on that line within 0.02 px, the first starts
  where the segment enters the box, the head's apex is the tip. On a log x, a reversed y and a log z
  the arrow bends as the axes do.
- **Tangency.** `(u, v, w)` is orthogonal to the graph's normal `(-f_x, -f_y, 1)` for the closed
  forms. On the real grid each arrow's height is its point's value and its `w` the point's retained
  gradient times its drawn components, exactly, and the grid's own values' Richardson central
  differences along the arrow agree with `w` (two steps from every edge).
- **Hiding.** Rays cast toward the eye from 200 points along each arrow's 3-D segment (and from each
  mark), through every triangle of the mesh, at two cameras by two projections on a hill: an arrow
  the page calls drawn is more than 90% unobstructed, hidden less than 10%, partly hidden less than
  99.5%, and one fully obstructed is always hidden; a mark is hidden exactly where its ray is
  blocked. A tangent of a convex bowl seen from above lies under the mesh's chords and is drawn
  hidden; a declared bias lifts it off the graph, and the figure says by how much.
- **Frames and the page.** Arrows lifted in one frame only: the other frame draws none and says
  nothing of glyphs. The HTML page carries each frame's own glyphs, every piece on the oracle's
  segment at the viewer's own scale, the same bytes on a rerun.

<!-- lifts:start -->
| Scene | Glyphs | What the page shows | Off the tangent's line (px) | Tangency (closed form) | Disagreements with rays |
|---|---:|---|---:|---:|---:|
| `lift.plane` | 3 | 3 drawn | 0.005 | 0.0e+00 | 0 |
| `lift.plane_perspective` | 3 | 3 drawn | 0.005 | 0.0e+00 | 0 |
| `lift.log_axes` | 3 | 1 drawn, 2 hidden | 0.005 | 0.0e+00 | 0 |
| `lift.bowl_hidden` | 5 | 4 hidden, 1 partly hidden | 0.005 | 0.0e+00 | 0 |
| `lift.bowl_biased` (bias 10 px) | 5 | 5 drawn | 0.005 | 0.0e+00 | 0 |
| `lift.hill_low` | 24 + 5 marks | 5 drawn, 15 hidden, 3 mark drawn, 2 mark hidden, 4 partly hidden | 0.006 | 0.0e+00 | 0 |
| `lift.hill_side` | 24 + 5 marks | 5 drawn, 16 hidden, 4 mark drawn, 1 mark hidden, 3 partly hidden | 0.006 | 0.0e+00 | 0 |
| `lift.hill_perspective` | 24 + 5 marks | 5 drawn, 15 hidden, 3 mark drawn, 2 mark hidden, 4 partly hidden | 0.006 | 0.0e+00 | 0 |
| `lift.hill_perspective_side` | 24 + 5 marks | 4 drawn, 20 hidden, 3 mark drawn, 2 mark hidden | 0.006 | 0.0e+00 | 0 |
| `lift.frames` frame `deep` | 0 | none drawn | 0.000 |  | 0 |
| `lift.frames` frame `shallow` | 2 | 2 drawn | 0.005 |  | 0 |

| Real exploration | Glyphs | What the page shows | Height and change are the point's own, exactly | Richardson along the arrow (relative) | Disagreements with rays |
|---|---:|---|---|---:|---:|
| `lift.real_grid` (bias 8 px) | 16 | 12 drawn, 3 hidden, 1 partly hidden | yes | 2.0e-06 over 4 rows | 0 |
| `lift.real_grid_plain` | 16 | 3 drawn, 12 hidden, 1 partly hidden | yes | 2.0e-06 over 4 rows | 0 |
| `lift.real_grid_failed` (bias 8 px) | 15 + 1 mark | 11 drawn, 3 hidden, 1 mark drawn, 1 partly hidden | yes |  | 0 |

The page of `lift.frames`: frames carry 0 glyphs (`deep`), 2 glyphs (`shallow`); every piece within 1.5e-11 box units of the oracle's segment at the viewer's own scale; the same bytes on a rerun: yes.

**`lift.hill_low`**

![lift.hill_low](assets/lift_hill_low.png)

**`lift.bowl_hidden`**

![lift.bowl_hidden](assets/lift_bowl_hidden.png)

**`lift.bowl_biased`**

![lift.bowl_biased](assets/lift_bowl_biased.png)

**`lift.real_grid`**

![lift.real_grid](assets/lift_real_grid.png)

**`lift.real_grid_failed`**

![lift.real_grid_failed](assets/lift_real_grid_failed.png)
<!-- lifts:end -->

## Refusals

<!-- refusals:start -->
| Request | Must name | Refusal |
|---|---|---|
| `refused.scattered` | `not one complete grid` | the samples are not one complete grid: 9 vertices on 4 x and 3 y: an irregular or scattered table is not a rectilinear grid |
| `refused.duplicate` | `is supplied twice` | the sample id `p00_00` is supplied twice |
| `refused.disguised` | `a non-finite value is a state` | the sample `p00_00` is `finite` with the value NaN: a non-finite value is a state, not a number |
| `refused.cells` | `never decimated` | the surface has 4 cells; the scene draws at most 3 (`max_cells`): a surface is never decimated |
| `refused.frame` | `not a declared frame` | the sample `fasted_p00_00` names the frame `snack`, not a declared frame |
| `refused.frame_twice` | `is declared twice` | frame.frames[1].id: the frame id `fed` is declared twice |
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

**`ellipsoid.below_two_sided`**

![ellipsoid.below_two_sided](assets/ellipsoid_below_two_sided.png)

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

**`frames.global`**

![frames.global](assets/frames_global.png)

**`frames.per_frame`**

![frames.per_frame](assets/frames_per_frame.png)

**`real.objective_frames`**

![real.objective_frames](assets/real_objective_frames.png)
<!-- gallery:end -->

<!-- evidence-tier: full -->
