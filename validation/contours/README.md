# Contour and filled-contour views (issue #351)

A tile is not a contour. `mantra plot slice --view tiles` (the default, unchanged to the byte) draws
one rectangle per evaluated point; the contour views (`contours`, `filled-contours`, `tiles-contours`,
`gradient-contours`) read the same points as the vertices of a complete rectilinear grid and draw what
that grid implies under the versioned statistic `marching_squares_v1` and the display interpolation
`bilinear_v1` (`docs/plotting.md`, "Contour and field views"). This study holds the production
statistic (`crates/mantra-plot/src/contour.rs`) and the renderer to an oracle written in
`validation/scripts/contours_evidence.py` with NumPy, which shares no code with them:

- **Isolines.** The oracle finds every grid edge's crossing (half-open: a vertex equal to a level is
  above it) and each cell's segments from the classic sixteen-case table, a saddle cell resolved by
  the asymptotic decider, then joins the segments into components by a graph search over the edges
  they share. Each level's component count, its closed count, and its points (every production point
  an oracle crossing, every crossing drawn) must agree.
- **Bands.** The oracle computes each band `[lower, upper)` as the area of `{f >= lower}` less the area
  of `{f >= upper}`, each from the case table's per-cell polygons: a decomposition the production
  tessellation (a boundary walk per cell inside the band) does not use. Areas must agree to `1e-12` of
  the grid's; the bands must cover the grid less its masked cells; every serialized piece must be a
  simple counterclockwise polygon, and each drawn band's pieces must sum to its area.
- **Analytical facts.** Each fixture states what its function implies: the plane's isolines on their
  lines, the paraboloid's discs within 3% of `pi c` (the chords cut inside
  the circle by about `h^2 / (8 r^2)` of its area per unit of arc), the log-scale fixture's level 10 exactly on
  `x + y = 1`, the open lines' ends on the sides the hyperbola reaches, and every band's components
  and holes.
- **Order and round trip.** Every figure is built again from its grid's rows reversed and rotated and
  must have the same digest; it must validate and come back unchanged through `mantra plot migrate`.
- **SVG and PNG.** The SVG must draw one path per band colour in band order, each in the palette colour
  this script computes from the light theme's stops; one isoline path per component, in its level's
  colour where the view colours them; a colour-bar tick per level and an extension mark at each end
  exactly when a value lies beyond the limits under `extend`; and every gradient stop of the field in
  the oracle's bilinear colour on its strip's centre line. The PNG is the same SVG rasterized; pixels
  sampled at least three CSS pixels inside a band, or on the field, must be the oracle's colour.
- **Refusals.** Scattered points, a vertex without a value under the default rule, a diverging palette
  without its midpoint and a level outside the limits are refused by name.
- **Aspect and colour-bar labels (issue #360).** The radial fixtures (`circle`, `nested`) declare an
  equal aspect. The study reads the grid's extent on the page and requires a unit of x to be drawn as
  long as a unit of y within 0.5%, and each closed paraboloid ring's SVG path to be as wide as it is
  tall within 1%. The figures that declare none are measured too, to show what the declaration
  changes. On every figure, each level inside the limits must be labelled on the colour bar: the
  saddle's two levels, 6 pixels apart on the bar, are moved apart and each joined to its tick by a
  leader.

The terminal's refusal of every contour view, the tile view's byte identity and the statistic's unit
cases (both saddle outcomes, the exact-level rule, nonuniform and transformed scales, row order) are in
`crates/mantra-plot/tests/contour.rs`, `crates/mantra-plot/tests/slices.rs` and
`crates/mantra-plot-render/tests/layout.rs`; the exploration surface's four views are among
`validation/plotting/`'s figures and its catalog.

```sh
just contours-evidence          # build the example and the binary, run the study, render this page
python3 validation/scripts/verify_contours.py .   # what this page states, against the report
```

## Summary

<!-- summary:start -->
|  |  |
|---|---|
| Analytical fixtures | 16 |
| Figures built (views of the fixtures) | 29 |
| Valid, and the same after `mantra plot migrate` | 29 / 29 |
| The same figure from the grid's rows in another order | 29 / 29 |
| Isoline levels whose components and closed count equal the oracle's, every point a crossing | 56 / 56 |
| Band areas against the oracle's superlevel-set differences (largest error, share of the grid) | 1.8e-14 over 56 bands |
| Serialized band pieces simple and counterclockwise | 5215 / 5215 |
| SVG band fills in the palette's colours and in band order | 13 / 13 |
| Field gradient stops checked against the oracle's bilinear colour (largest channel difference) | 36,511 stops, 1 |
| PNG pixels sampled inside bands and fields (largest channel difference) | 8,382 samples, 2 |
| Levels labelled on their colour bar (labels moved apart and joined to their ticks) | 95 / 95 (2 figures with leaders) |
| Equal aspect declared: a unit of x drawn as a unit of y (largest departure of the ratio from 1) | 4 figures, 3.4e-05 |
| Equal aspect declared: each closed paraboloid ring's width to height | 1.0000 to 1.0001 |
| No aspect declared: a unit of x to a unit of y on the page (for contrast) | 0.76 to 1.66 |
| Renders the same bytes twice (SVG and PNG) | 58 / 58 |
| Refusals named | 4 / 4 |
| MANTRA revision | a working tree based at `5bb8214cfb` with uncommitted changes to the code |
<!-- summary:end -->

## Fixtures

<!-- fixtures:start -->
| Fixture | What it states | Vertices | Views |
|---|---|---:|---|
| `plane` | f = 0.6 x + 0.3 y: every isoline is the straight line 0.6 x + 0.3 y = c, open at the grid's sides | 99 | `plane.contours` |
| `circle` | f = x^2 + y^2: each level c < 1 is one closed ring around the minimum, enclosing nearly pi c | 441 | `circle.filled`, `circle.contours`, `circle.gradient` |
| `reversed` | the paraboloid's vertices listed in descending order and both scales drawn high to low: the same statistic, mirrored on the page | 441 | `reversed.filled`, `reversed.gradient` |
| `saddle` | f = x y: the central cell's saddle value is 0, below the level 0.05 (its above corners kept apart) and above -0.05 (joined) | 16 | `saddle.contours`, `saddle.filled` |
| `nonuniform` | f = sin x + y / 2 on x = 0, 0.1, 0.3, 0.7, 1.5, 3.1 and y = 0, 0.2, 0.5, 1.1, 2.3 | 30 | `nonuniform.contours`, `nonuniform.filled` |
| `exact` | f = min(x + y, 4) on integers: the levels 2 and 4 pass through vertices, and 4 is a plateau's whole edge | 25 | `exact.contours`, `exact.filled` |
| `degenerate` | f = 1 - \|x - 2\| / 2: the ridge x = 2 is exactly the level 1, so its band has zero area and is dropped and counted | 15 | `degenerate.contours`, `degenerate.filled` |
| `disconnected` | three Gaussian bumps, apart even at 0.1: the band below 0.1 is one component with three holes, the one between three rings, the one above 0.5 three discs | 441 | `disconnected.filled` |
| `nested` | f = cos(2 pi r) on [-1.1, 1.1]^2: discs, annuli and the square's corners alternate | 1369 | `nested.filled` |
| `transformed` | f = 10^(x + y) on a log10 value scale: interpolated on it, the level 10 is exactly x + y = 1 | 169 | `transformed.gradient`, `transformed.filled` |
| `masked` | the paraboloid with three vertices without a value: refused by default, their twelve cells masked and counted when the request says so | 289 | `masked.filled`, `masked.contours`, `masked.gradient`, `masked.refused` |
| `boundary` | f = x^2 - y^2: the level 0.5 leaves through the left and right sides, -0.5 through the top and bottom; the bands beyond the limits are clipped | 441 | `boundary.contours`, `boundary.clipped` |
| `diverging` | f = x y with limits [-1, 1] and midpoint 0; the zero level runs along the axes through vertices exactly on it | 441 | `diverging.filled`, `diverging.gradient`, `diverging.contours`, `diverging.tiles` |
| `extended` | f = x + y with limits [0.5, 3] and the extend rule: values beyond take the end colours, the colour bar marks both ends | 225 | `extended.filled`, `extended.gradient` |
| `scattered` | forty scattered evaluations (an optimizer's archive): refused by name, never triangulated | 40 | `scattered.refused` |
| `requests` | a diverging palette without its midpoint, and a level outside the declared limits | 121 | `requests.midpoint`, `requests.limits` |
<!-- fixtures:end -->

## Isolines against the oracle

<!-- lines:start -->
| Figure | Level | Components | Oracle | Points | Points off the oracle's | Open ends on |
|---|---:|---:|---:|---:|---:|---|
| `plane.contours` | 0.15 | 1 (0 closed) | 1 (0 closed) | 7 | 0 |  |
| `plane.contours` | 0.3 | 1 (0 closed) | 1 (0 closed) | 13 | 0 |  |
| `plane.contours` | 0.45 | 1 (0 closed) | 1 (0 closed) | 13 | 0 |  |
| `plane.contours` | 0.6 | 1 (0 closed) | 1 (0 closed) | 13 | 0 |  |
| `plane.contours` | 0.75 | 1 (0 closed) | 1 (0 closed) | 7 | 0 |  |
| `circle.contours` | 0.2 | 1 (1 closed) | 1 (1 closed) | 28 | 0 |  |
| `circle.contours` | 0.45 | 1 (1 closed) | 1 (1 closed) | 44 | 0 |  |
| `circle.contours` | 0.8 | 1 (1 closed) | 1 (1 closed) | 60 | 0 |  |
| `circle.gradient` | 0.2 | 1 (1 closed) | 1 (1 closed) | 28 | 0 |  |
| `circle.gradient` | 0.45 | 1 (1 closed) | 1 (1 closed) | 44 | 0 |  |
| `circle.gradient` | 0.8 | 1 (1 closed) | 1 (1 closed) | 60 | 0 |  |
| `reversed.gradient` | 0.2 | 1 (1 closed) | 1 (1 closed) | 28 | 0 |  |
| `reversed.gradient` | 0.45 | 1 (1 closed) | 1 (1 closed) | 44 | 0 |  |
| `reversed.gradient` | 0.8 | 1 (1 closed) | 1 (1 closed) | 60 | 0 |  |
| `saddle.contours` | -0.05 | 2 (0 closed) | 2 (0 closed) | 8 | 0 |  |
| `saddle.contours` | 0.05 | 2 (0 closed) | 2 (0 closed) | 8 | 0 |  |
| `nonuniform.contours` | 0.3 | 2 (0 closed) | 2 (0 closed) | 10 | 0 |  |
| `nonuniform.contours` | 0.8 | 2 (0 closed) | 2 (0 closed) | 13 | 0 |  |
| `nonuniform.contours` | 1.3 | 1 (0 closed) | 1 (0 closed) | 7 | 0 |  |
| `exact.contours` | 2 | 1 (0 closed) | 1 (0 closed) | 3 | 0 |  |
| `exact.contours` | 4 | 1 (0 closed) | 1 (0 closed) | 5 | 0 |  |
| `degenerate.contours` | 0.5 | 2 (0 closed) | 2 (0 closed) | 6 | 0 |  |
| `degenerate.contours` | 1 | 2 (0 closed) | 2 (0 closed) | 3 | 0 |  |
| `transformed.gradient` | 3 | 1 (0 closed) | 1 (0 closed) | 8 | 0 |  |
| `transformed.gradient` | 10 | 1 (0 closed) | 1 (0 closed) | 9 | 0 |  |
| `transformed.gradient` | 30 | 1 (0 closed) | 1 (0 closed) | 24 | 0 |  |
| `transformed.gradient` | 100 | 1 (0 closed) | 1 (0 closed) | 9 | 0 |  |
| `transformed.gradient` | 300 | 1 (0 closed) | 1 (0 closed) | 10 | 0 |  |
| `masked.contours` | 0.2 | 1 (1 closed) | 1 (1 closed) | 28 | 0 |  |
| `masked.contours` | 0.45 | 1 (0 closed) | 1 (0 closed) | 44 | 0 |  |
| `masked.contours` | 0.8 | 2 (0 closed) | 2 (0 closed) | 58 | 0 |  |
| `masked.gradient` | 0.2 | 1 (1 closed) | 1 (1 closed) | 28 | 0 |  |
| `masked.gradient` | 0.45 | 1 (0 closed) | 1 (0 closed) | 44 | 0 |  |
| `masked.gradient` | 0.8 | 2 (0 closed) | 2 (0 closed) | 58 | 0 |  |
| `boundary.contours` | -0.5 | 2 (0 closed) | 2 (0 closed) | 42 | 0 | bottom, top |
| `boundary.contours` | 0 | 2 (0 closed) | 2 (0 closed) | 41 | 0 |  |
| `boundary.contours` | 0.5 | 2 (0 closed) | 2 (0 closed) | 42 | 0 | left, right |
| `diverging.gradient` | -0.6 | 2 (0 closed) | 2 (0 closed) | 16 | 0 |  |
| `diverging.gradient` | -0.3 | 2 (0 closed) | 2 (0 closed) | 24 | 0 |  |
| `diverging.gradient` | 0 | 2 (0 closed) | 2 (0 closed) | 40 | 0 |  |
| `diverging.gradient` | 0.3 | 2 (0 closed) | 2 (0 closed) | 24 | 0 |  |
| `diverging.gradient` | 0.6 | 2 (0 closed) | 2 (0 closed) | 16 | 0 |  |
| `diverging.contours` | -0.6 | 2 (0 closed) | 2 (0 closed) | 16 | 0 |  |
| `diverging.contours` | -0.3 | 2 (0 closed) | 2 (0 closed) | 24 | 0 |  |
| `diverging.contours` | 0 | 2 (0 closed) | 2 (0 closed) | 40 | 0 |  |
| `diverging.contours` | 0.3 | 2 (0 closed) | 2 (0 closed) | 24 | 0 |  |
| `diverging.contours` | 0.6 | 2 (0 closed) | 2 (0 closed) | 16 | 0 |  |
| `diverging.tiles` | -0.6 | 2 (0 closed) | 2 (0 closed) | 16 | 0 |  |
| `diverging.tiles` | -0.3 | 2 (0 closed) | 2 (0 closed) | 24 | 0 |  |
| `diverging.tiles` | 0 | 2 (0 closed) | 2 (0 closed) | 40 | 0 |  |
| `diverging.tiles` | 0.3 | 2 (0 closed) | 2 (0 closed) | 24 | 0 |  |
| `diverging.tiles` | 0.6 | 2 (0 closed) | 2 (0 closed) | 16 | 0 |  |
| `extended.gradient` | 1 | 1 (0 closed) | 1 (0 closed) | 8 | 0 |  |
| `extended.gradient` | 1.5 | 1 (0 closed) | 1 (0 closed) | 22 | 0 |  |
| `extended.gradient` | 2 | 1 (0 closed) | 1 (0 closed) | 15 | 0 |  |
| `extended.gradient` | 2.5 | 1 (0 closed) | 1 (0 closed) | 22 | 0 |  |
<!-- lines:end -->

## Bands against the oracle

`Range` is the band against the colour scale's limits (`under` and `over` are drawn in the end colour
under `extend` and not at all under `clip`); a band of zero area (the ridge) has no piece and is
counted as degenerate in its record.

<!-- bands:start -->
| Figure | Band | Range | Drawn | Pieces | Components | Holes | Area | Oracle area |
|---|---|---|---|---:|---:|---:|---:|---:|
| `circle.filled` | [, 0.2) | in | yes | 80 | 1 | 0 | 0.617506 | 0.617506 |
| `circle.filled` | [0.2, 0.45) | in | yes | 112 | 1 | 1 | 0.785024 | 0.785024 |
| `circle.filled` | [0.45, 0.8) | in | yes | 156 | 1 | 1 | 1.100426 | 1.100426 |
| `circle.filled` | [0.8, ) | in | yes | 184 | 1 | 1 | 1.497045 | 1.497045 |
| `reversed.filled` | [, 0.2) | in | yes | 80 | 1 | 0 | 0.617506 | 0.617506 |
| `reversed.filled` | [0.2, 0.45) | in | yes | 112 | 1 | 1 | 0.785024 | 0.785024 |
| `reversed.filled` | [0.45, 0.8) | in | yes | 156 | 1 | 1 | 1.100426 | 1.100426 |
| `reversed.filled` | [0.8, ) | in | yes | 184 | 1 | 1 | 1.497045 | 1.497045 |
| `saddle.filled` | [, -0.05) | in | yes | 8 | 2 | 0 | 1.544722 | 1.544722 |
| `saddle.filled` | [-0.05, 0.05) | in | yes | 5 | 1 | 0 | 0.910556 | 0.910556 |
| `saddle.filled` | [0.05, ) | in | yes | 8 | 2 | 0 | 1.544722 | 1.544722 |
| `nonuniform.filled` | [, 0.3) | in | yes | 9 | 2 | 0 | 0.202746 | 0.202746 |
| `nonuniform.filled` | [0.3, 0.8) | in | yes | 16 | 2 | 0 | 1.470025 | 1.470025 |
| `nonuniform.filled` | [0.8, 1.3) | in | yes | 14 | 1 | 0 | 2.904126 | 2.904126 |
| `nonuniform.filled` | [1.3, ) | in | yes | 6 | 1 | 0 | 2.553104 | 2.553104 |
| `exact.filled` | [, 2) | in | yes | 3 | 1 | 0 | 2.000000 | 2.000000 |
| `exact.filled` | [2, 4) | in | yes | 9 | 1 | 0 | 6.000000 | 6.000000 |
| `exact.filled` | [4, ) | over | yes | 10 | 1 | 0 | 8.000000 | 8.000000 |
| `degenerate.filled` | [, 0.5) | in | yes | 4 | 2 | 0 | 4.000000 | 4.000000 |
| `degenerate.filled` | [0.5, 1) | in | yes | 4 | 1 | 0 | 4.000000 | 4.000000 |
| `degenerate.filled` | [1, ) | over | yes | 0 | 0 | 0 | -0.000000 | 0.000000 |
| `disconnected.filled` | [, 0.1) | in | yes | 262 | 1 | 3 | 8.397621 | 8.397621 |
| `disconnected.filled` | [0.1, 0.5) | in | yes | 210 | 3 | 3 | 5.473205 | 5.473205 |
| `disconnected.filled` | [0.5, ) | in | yes | 96 | 3 | 0 | 2.129173 | 2.129173 |
| `nested.filled` | [, -0.5) | in | yes | 424 | 5 | 1 | 1.250917 | 1.250917 |
| `nested.filled` | [-0.5, 0.5) | in | yes | 628 | 6 | 2 | 1.557041 | 1.557041 |
| `nested.filled` | [0.5, ) | in | yes | 636 | 2 | 1 | 2.032043 | 2.032043 |
| `transformed.filled` | [, 3) | in | yes | 10 | 1 | 0 | 0.113822 | 0.113822 |
| `transformed.filled` | [3, 10) | in | yes | 33 | 1 | 0 | 0.386178 | 0.386178 |
| `transformed.filled` | [10, 30) | in | yes | 50 | 1 | 0 | 0.590944 | 0.590944 |
| `transformed.filled` | [30, 100) | in | yes | 61 | 1 | 0 | 0.659056 | 0.659056 |
| `transformed.filled` | [100, 300) | in | yes | 30 | 1 | 0 | 0.363299 | 0.363299 |
| `transformed.filled` | [300, ) | in | yes | 15 | 1 | 0 | 0.136701 | 0.136701 |
| `masked.filled` | [, 0.2) | in | yes | 48 | 1 | 1 | 0.548395 | 0.548395 |
| `masked.filled` | [0.2, 0.45) | in | yes | 87 | 1 | 1 | 0.784865 | 0.784865 |
| `masked.filled` | [0.45, 0.8) | in | yes | 118 | 1 | 0 | 1.039298 | 1.039298 |
| `masked.filled` | [0.8, ) | in | yes | 118 | 1 | 1 | 1.439942 | 1.439942 |
| `boundary.clipped` | [, -0.5) | under | no | 72 | 2 | 0 | 0.532780 | 0.532780 |
| `boundary.clipped` | [-0.5, -0.25) | in | yes | 100 | 2 | 0 | 0.540395 | 0.540395 |
| `boundary.clipped` | [-0.25, 0) | in | yes | 141 | 2 | 0 | 0.926825 | 0.926825 |
| `boundary.clipped` | [0, 0.25) | in | yes | 141 | 2 | 0 | 0.926825 | 0.926825 |
| `boundary.clipped` | [0.25, 0.5) | in | yes | 100 | 2 | 0 | 0.540395 | 0.540395 |
| `boundary.clipped` | [0.5, ) | over | no | 72 | 2 | 0 | 0.532780 | 0.532780 |
| `diverging.filled` | [, -0.6) | in | yes | 26 | 2 | 0 | 0.186310 | 0.186310 |
| `diverging.filled` | [-0.6, -0.3) | in | yes | 66 | 2 | 0 | 0.489286 | 0.489286 |
| `diverging.filled` | [-0.3, 0) | in | yes | 144 | 2 | 0 | 1.314405 | 1.314405 |
| `diverging.filled` | [0, 0.3) | in | yes | 146 | 1 | 0 | 1.334405 | 1.334405 |
| `diverging.filled` | [0.3, 0.6) | in | yes | 66 | 2 | 0 | 0.489286 | 0.489286 |
| `diverging.filled` | [0.6, ) | in | yes | 26 | 2 | 0 | 0.186310 | 0.186310 |
| `extended.filled` | [, 0.5) | under | yes | 10 | 1 | 0 | 0.125000 | 0.125000 |
| `extended.filled` | [0.5, 1) | in | yes | 25 | 1 | 0 | 0.375000 | 0.375000 |
| `extended.filled` | [1, 1.5) | in | yes | 45 | 1 | 0 | 0.625000 | 0.625000 |
| `extended.filled` | [1.5, 2) | in | yes | 60 | 1 | 0 | 0.875000 | 0.875000 |
| `extended.filled` | [2, 2.5) | in | yes | 60 | 1 | 0 | 0.875000 | 0.875000 |
| `extended.filled` | [2.5, 3) | in | yes | 45 | 1 | 0 | 0.625000 | 0.625000 |
| `extended.filled` | [3, ) | over | yes | 28 | 1 | 0 | 0.500000 | 0.500000 |
<!-- bands:end -->

## Renders

<!-- renders:start -->
| Figure | View | Grid | Masked cells | Figure bytes | SVG / PNG bytes | Bar ticks | Extension marks | Gradient stops checked | PNG samples |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `plane.contours` | `contours` | 11 x 9 | 0 | 16,243 | 14,202 / 111,158 | 5 | 0 |  |  |
| `circle.filled` | `filled_contours` | 21 x 21 | 0 | 291,149 | 39,076 / 63,905 | 3 | 0 |  | 433 (max 0) |
| `circle.contours` | `contours` | 21 x 21 | 0 | 55,636 | 14,917 / 95,614 | 3 | 0 |  |  |
| `circle.gradient` | `gradient_contours` | 21 x 21 | 0 | 57,523 | 488,770 / 173,830 | 3 | 0 | 7375 | 409 (max 2) |
| `reversed.filled` | `filled_contours` | 21 x 21 | 0 | 291,175 | 39,744 / 70,600 | 3 | 0 |  | 457 (max 0) |
| `reversed.gradient` | `gradient_contours` | 21 x 21 | 0 | 57,549 | 481,889 / 210,017 | 3 | 0 | 7375 | 425 (max 2) |
| `saddle.contours` | `contours` | 4 x 4 | 0 | 7,518 | 11,940 / 77,563 | 2 | 0 |  |  |
| `saddle.filled` | `filled_contours` | 4 x 4 | 0 | 17,142 | 8,915 / 58,975 | 2 | 0 |  | 493 (max 0) |
| `nonuniform.contours` | `contours` | 6 x 5 | 0 | 9,609 | 12,294 / 94,718 | 3 | 0 |  |  |
| `nonuniform.filled` | `filled_contours` | 6 x 5 | 0 | 27,556 | 10,160 / 61,293 | 3 | 0 |  | 486 (max 0) |
| `exact.contours` | `contours` | 5 x 5 | 0 | 6,518 | 10,676 / 88,525 | 2 | 0 |  |  |
| `exact.filled` | `filled_contours` | 5 x 5 | 0 | 14,121 | 8,213 / 57,642 | 2 | 0 |  | 495 (max 0) |
| `degenerate.contours` | `contours` | 5 x 3 | 0 | 6,253 | 11,323 / 44,551 | 2 | 0 |  |  |
| `degenerate.filled` | `filled_contours` | 5 x 3 | 0 | 9,219 | 7,472 / 42,878 | 2 | 0 |  | 483 (max 0) |
| `disconnected.filled` | `filled_contours` | 21 x 21 | 0 | 332,720 | 41,780 / 70,025 | 2 | 0 |  | 453 (max 0) |
| `nested.filled` | `filled_contours` | 37 x 37 | 0 | 1,042,839 | 108,440 / 78,042 | 2 | 0 |  | 417 (max 0) |
| `transformed.gradient` | `gradient_contours` | 13 x 13 | 0 | 24,978 | 333,000 / 202,571 | 5 | 0 | 4425 | 462 (max 1) |
| `transformed.filled` | `filled_contours` | 13 x 13 | 0 | 109,959 | 19,490 / 61,372 | 5 | 0 |  | 462 (max 0) |
| `masked.filled` | `filled_contours` | 17 x 17 | 12 | 186,228 | 30,468 / 72,073 | 3 | 0 |  | 425 (max 0) |
| `masked.contours` | `contours` | 17 x 17 | 12 | 35,763 | 15,384 / 114,981 | 3 | 0 |  |  |
| `masked.gradient` | `gradient_contours` | 17 x 17 | 12 | 37,654 | 427,388 / 208,705 | 3 | 0 | 5752 | 398 (max 2) |
| `boundary.contours` | `contours` | 21 x 21 | 0 | 54,510 | 15,784 / 108,254 | 3 | 0 |  |  |
| `boundary.clipped` | `filled_contours` | 21 x 21 | 0 | 266,491 | 36,203 / 97,357 | 3 | 0 |  | 296 (max 0) |
| `diverging.filled` | `filled_contours` | 21 x 21 | 0 | 272,129 | 37,225 / 65,390 | 5 | 0 |  | 445 (max 0) |
| `diverging.gradient` | `gradient_contours` | 21 x 21 | 0 | 55,970 | 433,759 / 169,873 | 5 | 0 | 6491 | 437 (max 2) |
| `diverging.contours` | `contours` | 21 x 21 | 0 | 54,049 | 17,279 / 91,997 | 5 | 0 |  |  |
| `diverging.tiles` | `tiles_contours` | 21 x 21 | 0 | 114,233 | 57,132 / 89,418 | 5 | 0 |  |  |
| `extended.filled` | `filled_contours` | 15 x 15 | 0 | 159,250 | 24,328 / 85,935 | 4 | 2 |  | 445 (max 0) |
| `extended.gradient` | `gradient_contours` | 15 x 15 | 0 | 35,115 | 367,255 / 221,094 | 4 | 2 | 5093 | 461 (max 2) |
<!-- renders:end -->

## Refusals

<!-- refusals:start -->
| Request | Must name | Refusal |
|---|---|---|
| `masked.refused` | `--contour-missing mask` | 3 grid vertices have no finite value (the first at (0.5, -0.625)); a contour view refuses them unless its request masks their cells (`--contour-missing mask`) |
| `scattered.refused` | `irregular or scattered` | irregular or scattered points: 40 points on 40 x and 40 y coordinates leave 1560 grid vertices absent; contours are drawn only from a complete rectilinear grid (no triangulation, smoothing or extrapolation) |
| `requests.midpoint` | `needs its midpoint` | a diverging palette needs its midpoint declared (`--midpoint`) |
| `requests.limits` | `outside the limits` | the level 0.9 is outside the limits [-0.5, 0.5]: it would have no colour |
<!-- refusals:end -->

## Gallery (light theme)

<!-- gallery:start -->
**`circle.filled`**

![circle.filled](assets/circle_filled.png)

**`nested.filled`**

![nested.filled](assets/nested_filled.png)

**`diverging.gradient`**

![diverging.gradient](assets/diverging_gradient.png)

**`masked.filled`**

![masked.filled](assets/masked_filled.png)

**`transformed.gradient`**

![transformed.gradient](assets/transformed_gradient.png)

**`boundary.contours`**

![boundary.contours](assets/boundary_contours.png)

**`saddle.filled`**

![saddle.filled](assets/saddle_filled.png)

**`diverging.tiles`**

![diverging.tiles](assets/diverging_tiles.png)
<!-- gallery:end -->

<!-- evidence-tier: full -->
