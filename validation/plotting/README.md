# Plot specification and renderer (issue #87)

Slice 1 of issue #87: the versioned plot grammar `mantra.plot-spec/v1alpha2`
(`crates/mantra-plot-spec`), the builders that write it from run artifacts (`crates/mantra-plot`), and
the renderer that draws it as SVG and PNG (`crates/mantra-plot-render`), reached through
`mantra plot`. `docs/plotting.md` is the contract.

What this page holds to:

- **One figure, every renderer.** A figure is data tables, layers that read them with a declared
  geometry, scales, an optional facet, notes and provenance. The terminal draws each panel's flat view
  and the SVG/PNG renderer draws the layers; `crates/mantra-plot/tests/parity.rs` holds the two to the
  same marks, layer by layer, the same whiskers and the same notes for every builder.
- **Reproducible bytes.** The PNG is the SVG rasterized with the bundled DejaVu Sans only (no system
  font is read), with its DPI recorded and no timestamp, so a figure, theme and settings give the same
  bytes every time. The rendering record keeps the file's byte digest apart from the figure's digest:
  a DPI or theme change moves the first and not the second.
- **Nothing silent.** An interval is drawn with its definition and qualification printed on the figure
  (an unqualified one is also dashed on the marks); a value a log scale cannot place is counted on the
  figure; a figure that breaks the specification, a required extension the renderer does not know, or a
  size too small for its panels is refused by name.
- **v1alpha1 is read, not written.** The Stage 0 fixture migrates to v1alpha2 and flattens back to the
  same series (`crates/mantra-plot-spec/tests/spec.rs`, `crates/mantra-plot/tests/fixture.rs`).

Regenerate with `python3 validation/scripts/plotting_evidence.py .` (part of `just validation`), then
`python3 validation/scripts/render_plotting.py .`.

## Summary

<!-- summary:start -->
|  |  |
|---|---|
| Figures built from committed artifacts | 17 |
| Valid against `mantra.plot-spec/v1alpha2` | 17 / 17 |
| Renders (3 themes x SVG and PNG) | 102 |
| Byte-identical on a second render | 102 / 102 |
| Rendering record names the file's digest | 102 / 102 |
| MANTRA revision | a working tree based at `c11c0726e8` with uncommitted changes to the code |
<!-- summary:end -->

## Figures

Every builder, from committed artifacts: a frozen copy of the golden run bundle
(`validation/plotting/fixtures/golden_bundle`; the original is rewritten with a new bundle id on every
`just validation`, which every footer would carry), the oral event document and the oral simulation
replicates.

<!-- figures:start -->
| Figure | Built with | Layers | Rows drawn | Notes | Identical renders | SVG / PNG bytes (light) |
|---|---|---:|---:|---:|---:|---:|
| `timeline` | `mantra plot timeline fixtures/one_compartment_oral.events.json --subject subject-1` | 3 | 7 | 0 | 6/6 | 6,494 / 34,053 |
| `observations` | `mantra plot observations validation/plotting/fixtures/golden_bundle --diagnostics validation/plotting/fixtures/golden_bundle --subject simple-01` | 3 | 24 | 0 | 6/6 | 8,654 / 70,247 |
| `cwres_vs_time` | `mantra plot residuals validation/plotting/fixtures/golden_bundle --kind cwres --against time` | 2 | 64 | 0 | 6/6 | 16,991 / 52,130 |
| `cwres_vs_prediction` | `mantra plot residuals validation/plotting/fixtures/golden_bundle --kind cwres --against prediction` | 2 | 64 | 0 | 6/6 | 17,448 / 56,621 |
| `shrinkage` | `mantra plot shrinkage validation/plotting/fixtures/golden_bundle` | 1 | 3 | 1 | 6/6 | 6,011 / 41,377 |
| `simulation` | `mantra plot simulation validation/simulation/reports/oral_simulation_replicates.json --replicate 0` | 2 | 11 | 2 | 6/6 | 7,863 / 47,041 |
| `fit_trace` | `mantra plot trace validation/plotting/fixtures/golden_bundle` | 2 | 14 | 0 | 6/6 | 6,094 / 33,026 |
| `residual_histogram` | `mantra plot residual-histogram validation/plotting/fixtures/golden_bundle --kind cwres` | 2 | 207 | 1 | 6/6 | 10,837 / 58,912 |
| `residual_qq` | `mantra plot residual-qq validation/plotting/fixtures/golden_bundle --kind cwres` | 2 | 64 | 1 | 6/6 | 18,937 / 64,982 |
| `forest` | `mantra plot forest validation/plotting/fixtures/golden_bundle --level 0.95` | 1 | 11 | 0 | 6/6 | 23,727 / 79,582 |
| `correlation` | `mantra plot correlation validation/plotting/fixtures/golden_bundle` | 4 | 18 | 4 | 6/6 | 20,987 / 140,232 |
| `spectrum` | `mantra plot spectrum validation/plotting/fixtures/golden_bundle` | 2 | 13 | 2 | 6/6 | 7,631 / 63,802 |
| `trajectories` | `mantra plot trajectories validation/simulation/reports/oral_simulation_replicates.json --limit 40` | 1 | 120 | 0 | 6/6 | 10,237 / 138,819 |
| `envelope` | `mantra plot envelope validation/simulation/reports/oral_simulation_replicates.json --minimum 10` | 2 | 12 | 0 | 6/6 | 6,292 / 63,685 |
| `ridgeline` | `mantra plot ridgeline --source single dose=<grid simulation>/single_grid.json --time-unit h --unit mg/L --overlap 4 --points 96` | 1 | 9506 | 1 | 6/6 | 156,054 / 206,144 |
| `ridgeline_first_vs_steady` | `mantra plot ridgeline --source first dose=<grid simulation>/q12h_grid.json --source steady state=<grid simulation>/q12h_grid.json --window first dose=0:12 --window steady state=96:108 --time-unit h --unit mg/L --overlap 4 --points 96` | 1 | 9604 | 1 | 6/6 | 158,354 / 359,089 |
| `ridgeline_panels` | `mantra plot ridgeline --source first dose=<grid simulation>/q12h_grid.json --source steady state=<grid simulation>/q12h_grid.json --window first dose=0:12 --window steady state=96:108 --time-unit h --unit mg/L --overlap 4 --points 96 --panels` | 1 | 9604 | 1 | 6/6 | 160,187 / 273,472 |
<!-- figures:end -->

## Gallery (light theme)

<!-- gallery:start -->
**Event timeline (subject subject-1)** (`timeline`)

![Event timeline (subject subject-1)](assets/timeline.png)

**Observations (subject simple-01)** (`observations`)

![Observations (subject simple-01)](assets/observations.png)

**CWRES vs time** (`cwres_vs_time`)

![CWRES vs time](assets/cwres_vs_time.png)

**CWRES vs population prediction** (`cwres_vs_prediction`)

![CWRES vs population prediction](assets/cwres_vs_prediction.png)

**Eta shrinkage (SD, percent)** (`shrinkage`)

![Eta shrinkage (SD, percent)](assets/shrinkage.png)

**Simulated observations (replicate 0)** (`simulation`)

![Simulated observations (replicate 0)](assets/simulation.png)

**Fit trace** (`fit_trace`)

![Fit trace](assets/fit_trace.png)

**CWRES distribution** (`residual_histogram`)

![CWRES distribution](assets/residual_histogram.png)

**Normal QQ of CWRES** (`residual_qq`)

![Normal QQ of CWRES](assets/residual_qq.png)

**Estimates** (`forest`)

![Estimates](assets/forest.png)

**Correlation of the estimates** (`correlation`)

![Correlation of the estimates](assets/correlation.png)

**full observed Laplace Hessian · declared fixed-effect domains; declared residual domains; Omega row-major log-Cholesky** (`spectrum`)

![full observed Laplace Hessian · declared fixed-effect domains; declared residual domains; Omega row-major log-Cholesky](assets/spectrum.png)

**Simulated trajectories** (`trajectories`)

![Simulated trajectories](assets/trajectories.png)

**Simulated envelope by time** (`envelope`)

![Simulated envelope by time](assets/envelope.png)

**Simulated distribution over time** (`ridgeline`)

![Simulated distribution over time](assets/ridgeline.png)

**Simulated distribution over time** (`ridgeline_first_vs_steady`)

![Simulated distribution over time](assets/ridgeline_first_vs_steady.png)

**Simulated distribution over time** (`ridgeline_panels`)

![Simulated distribution over time](assets/ridgeline_panels.png)
<!-- gallery:end -->

The last three figures are time ridgelines of dense time-grid simulations (`mantra simulate
--sample-grid`, 25 replicates of the 8-subject population every 15 minutes, written to scratch: they
are large and reproducible from their seed): a single dose, and a twice-daily regimen's first dosing
interval against its ninth (steady state), overlaid and in panels.

## The catalog (slice 2)

The distribution and comparison catalog (`crates/mantra-plot/src/distribution.rs`), the
uncertainty views (`uncertainty.rs`), the residual distributions and the simulation views, written
from the builders' API by the `plot_catalog` example (`crates/mantra-plot/tests/support/catalog_figures.rs`)
and drawn through `mantra plot render`. Every one is composed from the general geometries
(rectangles, polygons, lines, points, text) with its statistic recorded on its layer (histogram
edges and closure, a density's kernel, bandwidth, boundary and grid, box quartile type and whisker
coefficient, QQ plotting positions, quantile type) and any position adjustment recorded too (a
jitter's seed and width, a beeswarm's bin, a stack's order). None needed a field of its own in the
specification; the general ones added for them are position offsets, a `fill` aesthetic with its
scale, and the polygon geometry. The forest's second run is the golden report with its
qualification turned off by hand, to show how an unqualified interval is drawn: dashed, and named
unqualified with the reason. `forest_relative` compares two models relative to the base one on a
ratio axis with half-eyes (implied normals, the golden report holding no draws); `forest_exposure`
puts body-weight strata (the population metrics report scaled per stratum, an illustration) against
the middle one, AUC and Cmax side by side in each row, an equivalence band shaded and each row's
realisations as its half-eye.

<!-- catalog:start -->
| Figure | Title | Geometries | Recorded statistics | Position | Fill scale | Valid | Identical renders |
|---|---|---|---|---|---|---|---:|
| `beeswarm` | Cmax by dose | `point` | — | `beeswarm` | — | yes | 6/6 |
| `box` | Cmax by dose | `polygon`, `line`, `point` | `box` | — | — | yes | 6/6 |
| `correlation` | Correlation of the estimates | `segment`, `point`, `text`, `reference` | `correlation_pairs` | — | continuous | yes | 6/6 |
| `density` | Cmax density by dose | `area` | `density` | — | — | yes | 6/6 |
| `ecdf` | Cmax empirical CDF | `step` | `ecdf` | — | — | yes | 6/6 |
| `envelope` | Simulated envelope by time | `ribbon`, `line` | `quantiles_by_time` | — | — | yes | 6/6 |
| `forest` | Estimates with 95% intervals | `point` | — | — | — | yes | 6/6 |
| `forest_exposure` | Exposure by body weight | `reference`, `polygon`, `point` | `half_eye` | — | — | yes | 6/6 |
| `forest_relative` | Estimates relative to the base model | `polygon`, `reference`, `point` | `half_eye` | — | — | yes | 6/6 |
| `histogram` | Cmax by dose | `rect` | `histogram` | — | — | yes | 6/6 |
| `jitter` | Cmax by dose | `point` | — | `jitter` | — | yes | 6/6 |
| `paired` | Trough before and after | `line`, `point` | — | — | — | yes | 6/6 |
| `qq` | Normal QQ of CWRES | `point`, `reference` | `normal_qq`, `qq_line` | — | — | yes | 6/6 |
| `residual_histogram` | CWRES distribution | `rect`, `line` | `histogram` | — | — | yes | 6/6 |
| `residual_qq` | Normal QQ of CWRES | `point`, `reference` | `normal_qq`, `qq_line` | — | — | yes | 6/6 |
| `ridgeline` | Cmax by dose | `polygon` | `density` | — | — | yes | 6/6 |
| `spectrum` | full observed Laplace Hessian · declared fixed-effect domains; declared residual domains; Omega row-major log-Cholesky | `point`, `line` | — | — | — | yes | 6/6 |
| `stacked` | Responders by arm | `polygon` | — | `stack` | discrete | yes | 6/6 |
| `tiles` | Correlation of the estimates | `polygon`, `text` | — | — | continuous | yes | 6/6 |
| `tornado` | AUC sensitivity | `polygon`, `reference` | `tornado` | — | discrete | yes | 6/6 |
| `trajectories` | Simulated trajectories | `line` | — | — | — | yes | 6/6 |
| `violin` | Cmax by dose | `polygon` | `density` | — | — | yes | 6/6 |
<!-- catalog:end -->

<!-- catalog_gallery:start -->
|  |  |
|---|---|
| ![Cmax by dose](assets/catalog_beeswarm.png) | ![Cmax by dose](assets/catalog_box.png) |
| ![Correlation of the estimates](assets/catalog_correlation.png) | ![Cmax density by dose](assets/catalog_density.png) |
| ![Cmax empirical CDF](assets/catalog_ecdf.png) | ![Simulated envelope by time](assets/catalog_envelope.png) |
| ![Estimates with 95% intervals](assets/catalog_forest.png) | ![Exposure by body weight](assets/catalog_forest_exposure.png) |
| ![Estimates relative to the base model](assets/catalog_forest_relative.png) | ![Cmax by dose](assets/catalog_histogram.png) |
| ![Cmax by dose](assets/catalog_jitter.png) | ![Trough before and after](assets/catalog_paired.png) |
| ![Normal QQ of CWRES](assets/catalog_qq.png) | ![CWRES distribution](assets/catalog_residual_histogram.png) |
| ![Normal QQ of CWRES](assets/catalog_residual_qq.png) | ![Cmax by dose](assets/catalog_ridgeline.png) |
| ![full observed Laplace Hessian · declared fixed-effect domains; declared residual domains; Omega row-major log-Cholesky](assets/catalog_spectrum.png) | ![Responders by arm](assets/catalog_stacked.png) |
| ![Correlation of the estimates](assets/catalog_tiles.png) | ![AUC sensitivity](assets/catalog_tornado.png) |
| ![Simulated trajectories](assets/catalog_trajectories.png) | ![Cmax by dose](assets/catalog_violin.png) |
<!-- catalog_gallery:end -->

## Accessibility of the built-in themes

Computed here in Python from each theme as `mantra plot theme` prints it, independently of the
Rust tests that hold the same limits (`crates/mantra-plot-spec/tests/theme.rs`): WCAG 2.2 contrast
against the background for text and notes (1.4.3, at least 4.5:1) and for the axis and every
qualitative palette colour (1.4.11, at least 3:1), and the least CIE ΔE*ab between any two palette
colours under normal vision and Machado et al.'s (2009) simulated protanopia, deuteranopia and
tritanopia at full severity (at least 15). The print theme is greys only; its roles are told apart
by marker shape and dash, which `no_record_state_is_told_apart_by_colour_alone` holds for every
theme. Human review of dense figures is still owed: these are the automated checks.

<!-- accessibility:start -->
| Theme | Background | Text | Notes | Axis | Least palette contrast | Least ΔE (any vision) | Closest pair |
|---|---|---:|---:|---:|---|---:|---|
| light | `#FFFFFF` | 17.40:1 | 7.46:1 | 9.74:1 | 3.23:1 (`#CA73A3`) | 17.0 | #0072B2 / #009E73 (tritan) |
| dark | `#14171C` | 14.39:1 | 7.96:1 | 6.80:1 | 3.46:1 (`#0072B2`) | 17.2 | #E69F00 / #CC79A7 (tritan) |
| print | `#FFFFFF` | 17.40:1 | 7.46:1 | 9.74:1 | 3.36:1 (`#8C8C8C`) | — | greys only: told apart by shape and dash |
<!-- accessibility:end -->

## Migration of a v1alpha1 figure

<!-- migration:start -->
|  |  |
|---|---|
| Source | `validation/project/fixtures/plot_spec_event_timeline.v1alpha1.json` |
| Read as | `mantra.plot-spec/v1alpha1` |
| Written as | `mantra.plot-spec/v1alpha2` |
| Valid after migration | yes |
| Layers | 3 |
<!-- migration:end -->

## Plotters, measured

The issue asked for plotters to be evaluated for SVG and bitmap output. The same two-panel figure (a
band, a line, points, a reference line, a footer caption) was drawn with plotters 0.3.7's SVG and
bitmap backends, the font registered from the same DejaVu Sans file
(`validation/plotting/plotters_spike`, a package outside the workspace; `just plotting-plotters-spike`).
Plotters is reproducible once a font is bundled, but it writes no accessible name, description or
metadata into its SVG and no DPI into its PNG, and its bitmap backend draws a larger image by laying the
figure out again at pixel sizes. MANTRA has to implement the grammar, layout, facets and themes in
either case, so the renderer writes SVG itself and rasterizes that one document; plotters is not a
dependency.

<!-- plotters:start -->
| plotters 0.3.7 | plotters | mantra-plot-render |
|---|---|---|
| SVG bytes identical across two runs | yes | yes |
| PNG bytes identical across two runs (bundled font) | yes | yes |
| SVG `<title>` and `<desc>` (accessible name) | no | yes |
| SVG `<metadata>` (provenance) | no | yes |
| PNG records its DPI (`pHYs`) | no | yes |
| A 2x PNG scales the same layout | no: redrawn at pixel sizes | yes: the SVG rasterized at the DPI |

Run at `91fd8fe3e6`.
<!-- plotters:end -->

<!-- evidence-tier: full -->
