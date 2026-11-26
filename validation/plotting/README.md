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
| Figures built from committed artifacts | 36 |
| Valid against `mantra.plot-spec/v1alpha2` | 36 / 36 |
| Renders (3 themes x SVG and PNG) | 216 |
| Byte-identical on a second render | 216 / 216 |
| Rendering record names the file's digest | 216 / 216 |
| MANTRA revision | `df0c8c7819` |
<!-- summary:end -->

## Figures

Every builder, from committed artifacts: a frozen copy of the golden run bundle
(`validation/plotting/fixtures/golden_bundle`; the original is rewritten with a new bundle id on every
`just validation`, which every footer would carry), the oral event document and the oral simulation
replicates.

<!-- figures:start -->
| Figure | Built with | Layers | Rows drawn | Notes | Identical renders | SVG / PNG bytes (light) |
|---|---|---:|---:|---:|---:|---:|
| `timeline` | `mantra plot timeline fixtures/one_compartment_oral.events.json --subject subject-1` | 3 | 7 | 0 | 6/6 | 6,505 / 34,053 |
| `observations` | `mantra plot observations validation/plotting/fixtures/golden_bundle --diagnostics validation/plotting/fixtures/golden_bundle --subject simple-01` | 3 | 24 | 0 | 6/6 | 8,632 / 71,742 |
| `cwres_vs_time` | `mantra plot residuals validation/plotting/fixtures/golden_bundle --kind cwres --against time` | 2 | 64 | 0 | 6/6 | 17,015 / 51,554 |
| `cwres_vs_prediction` | `mantra plot residuals validation/plotting/fixtures/golden_bundle --kind cwres --against prediction` | 2 | 64 | 0 | 6/6 | 17,444 / 57,624 |
| `shrinkage` | `mantra plot shrinkage validation/plotting/fixtures/golden_bundle` | 1 | 3 | 1 | 6/6 | 6,067 / 41,502 |
| `simulation` | `mantra plot simulation validation/plotting/fixtures/oral_simulation_replicates.json --replicate 0` | 2 | 11 | 2 | 6/6 | 7,943 / 47,670 |
| `fit_trace` | `mantra plot trace validation/plotting/fixtures/golden_bundle` | 2 | 14 | 0 | 6/6 | 6,105 / 33,026 |
| `residual_histogram` | `mantra plot residual-histogram validation/plotting/fixtures/golden_bundle --kind cwres` | 2 | 207 | 1 | 6/6 | 10,989 / 58,414 |
| `residual_qq` | `mantra plot residual-qq validation/plotting/fixtures/golden_bundle --kind cwres` | 2 | 64 | 1 | 6/6 | 18,090 / 62,116 |
| `forest` | `mantra plot forest validation/plotting/fixtures/golden_bundle --level 0.95` | 1 | 11 | 0 | 6/6 | 24,005 / 79,582 |
| `correlation` | `mantra plot correlation validation/plotting/fixtures/golden_bundle` | 4 | 18 | 4 | 6/6 | 21,211 / 140,232 |
| `spectrum` | `mantra plot spectrum validation/plotting/fixtures/golden_bundle` | 2 | 13 | 2 | 6/6 | 7,768 / 63,802 |
| `trajectories` | `mantra plot trajectories validation/plotting/fixtures/oral_simulation_replicates.json --limit 40` | 1 | 120 | 0 | 6/6 | 10,226 / 139,622 |
| `envelope` | `mantra plot envelope validation/plotting/fixtures/oral_simulation_replicates.json --minimum 10` | 2 | 12 | 1 | 6/6 | 6,643 / 65,340 |
| `ridgeline` | `mantra plot ridgeline --source single dose=<scratch>/single_grid.json --time-unit h --unit mg/L --overlap 4 --points 96` | 1 | 9506 | 1 | 6/6 | 157,163 / 205,242 |
| `ridgeline_first_vs_steady` | `mantra plot ridgeline --source first dose=<scratch>/q12h_grid.json --source steady state=<scratch>/q12h_grid.json --window first dose=0:12 --window steady state=96:108 --time-unit h --unit mg/L --overlap 4 --points 96` | 1 | 9604 | 1 | 6/6 | 158,468 / 359,089 |
| `ridgeline_panels` | `mantra plot ridgeline --source first dose=<scratch>/q12h_grid.json --source steady state=<scratch>/q12h_grid.json --window first dose=0:12 --window steady state=96:108 --time-unit h --unit mg/L --overlap 4 --points 96 --layout panels` | 1 | 9604 | 1 | 6/6 | 160,319 / 273,472 |
| `random_effects` | `mantra plot random-effects <scratch>/shash_diagnostics.json` | 7 | 837 | 3 | 6/6 | 32,505 / 110,486 |
| `random_effects_qq` | `mantra plot random-effects <scratch>/shash_diagnostics.json --view qq --layout overlay` | 4 | 450 | 6 | 6/6 | 163,723 / 149,265 |
| `random_effects_weight` | `mantra plot random-effects <scratch>/weight_diagnostics.json --view covariate --covariate WT --events validation/covariates/fixtures/population.events.json` | 2 | 60 | 2 | 6/6 | 17,641 / 75,853 |
| `random_effects_sex` | `mantra plot random-effects <scratch>/sex_diagnostics.json --view covariate --covariate SEX --events validation/categorical_covariates/fixtures/population_sex.events.json` | 5 | 80 | 2 | 6/6 | 14,554 / 65,208 |
| `random_effects_kappa` | `mantra plot random-effects <scratch>/kappa_diagnostics.json --level occasion` | 2 | 211 | 2 | 6/6 | 12,231 / 68,687 |
| `random_effects_group` | `mantra plot random-effects <scratch>/group_diagnostics.json --level group --view qq` | 2 | 24 | 1 | 6/6 | 11,698 / 70,670 |
| `residuals_by_endpoint` | `mantra plot residuals validation/plotting/fixtures/multi_endpoint_diagnostics.json` | 2 | 213 | 1 | 6/6 | 48,129 / 105,642 |
| `comparison_estimates` | `mantra plot comparison --project validation/project/fixtures/store compared` | 3 | 33 | 1 | 6/6 | 19,909 / 98,984 |
| `comparison_subjects` | `mantra plot comparison --project validation/project/fixtures/store compared --view subjects` | 1 | 8 | 1 | 6/6 | 7,694 / 59,705 |
| `profile_slice` | `mantra plot slice <scratch>/profile/report.json --points <scratch>/profile/points.ndjson` | 4 | 26 | 4 | 6/6 | 10,951 / 103,128 |
| `surface_slice` | `mantra plot slice <scratch>/two_axis/report.json --points <scratch>/two_axis/points.ndjson` | 3 | 49 | 3 | 6/6 | 15,269 / 78,743 |
| `surface_contours` | `mantra plot slice <scratch>/two_axis/report.json --points <scratch>/two_axis/points.ndjson --view contours` | 3 | 51 | 4 | 6/6 | 15,832 / 132,380 |
| `surface_filled_contours` | `mantra plot slice <scratch>/two_axis/report.json --points <scratch>/two_axis/points.ndjson --view filled-contours` | 3 | 320 | 4 | 6/6 | 14,725 / 104,599 |
| `surface_tiles_contours` | `mantra plot slice <scratch>/two_axis/report.json --points <scratch>/two_axis/points.ndjson --view tiles-contours` | 4 | 100 | 4 | 6/6 | 19,458 / 120,966 |
| `surface_gradient_contours` | `mantra plot slice <scratch>/two_axis/report.json --points <scratch>/two_axis/points.ndjson --view gradient-contours` | 4 | 100 | 5 | 6/6 | 188,268 / 196,094 |
| `geometry_spectrum` | `mantra plot spectrum <scratch>/geometry.json` | 2 | 13 | 3 | 6/6 | 11,210 / 152,028 |
| `geometry_probes` | `mantra plot slice <scratch>/geometry.json` | 12 | 28 | 7 | 6/6 | 34,948 / 234,578 |
| `sensitivity_trajectory` | `mantra plot sensitivity <scratch>/sensitivity_trajectory.json` | 2 | 114 | 2 | 6/6 | 9,735 / 76,479 |
| `sensitivity_tornado` | `mantra plot sensitivity <scratch>/sensitivity_metrics.json --view tornado --metric auc` | 2 | 24 | 5 | 6/6 | 8,206 / 71,271 |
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

**Distribution of the eta estimates** (`random_effects`)

![Distribution of the eta estimates](assets/random_effects.png)

**QQ of the standardized eta estimates** (`random_effects_qq`)

![QQ of the standardized eta estimates](assets/random_effects_qq.png)

**eta estimates against WT** (`random_effects_weight`)

![eta estimates against WT](assets/random_effects_weight.png)

**eta estimates by SEX** (`random_effects_sex`)

![eta estimates by SEX](assets/random_effects_sex.png)

**Distribution of the kappa estimates** (`random_effects_kappa`)

![Distribution of the kappa estimates](assets/random_effects_kappa.png)

**QQ of the standardized group kappa estimates** (`random_effects_group`)

![QQ of the standardized group kappa estimates](assets/random_effects_group.png)

**CWRES vs time** (`residuals_by_endpoint`)

![CWRES vs time](assets/residuals_by_endpoint.png)

**estimates relative to A import-20261017-120000-0001** (`comparison_estimates`)

![estimates relative to A import-20261017-120000-0001](assets/comparison_estimates.png)

**LaplaceContinuous subject terms: B import-20261017-120000-0002 − A import-20261017-120000-0001** (`comparison_subjects`)

![LaplaceContinuous subject terms: B import-20261017-120000-0002 − A import-20261017-120000-0001](assets/comparison_subjects.png)

**Profile of the laplace continuous observed nll along log_CL** (`profile_slice`)

![Profile of the laplace continuous observed nll along log_CL](assets/profile_slice.png)

**The laplace continuous observed nll over log_CL and log_V** (`surface_slice`)

![The laplace continuous observed nll over log_CL and log_V](assets/surface_slice.png)

**The laplace continuous observed nll over log_CL and log_V** (`surface_contours`)

![The laplace continuous observed nll over log_CL and log_V](assets/surface_contours.png)

**The laplace continuous observed nll over log_CL and log_V** (`surface_filled_contours`)

![The laplace continuous observed nll over log_CL and log_V](assets/surface_filled_contours.png)

**The laplace continuous observed nll over log_CL and log_V** (`surface_tiles_contours`)

![The laplace continuous observed nll over log_CL and log_V](assets/surface_tiles_contours.png)

**The laplace continuous observed nll over log_CL and log_V** (`surface_gradient_contours`)

![The laplace continuous observed nll over log_CL and log_V](assets/surface_gradient_contours.png)

**population_laplace_nll_observed_hessian (none - exact total derivative (observed curvature) of the full laplace_nll objective at the realized data and current theta; conditional mode differentiated exactly: the conditional_nll term via the implicit function theorem, and the Laplace log-determinant term's exact curvature via third/fourth-order derivatives of the conditional objective (closed-form for any Omega-direction pair, via Omega^-1's own exact matrix-calculus derivative) composed with first- and second-order implicit eta_hat sensitivities (issue #27) - no finite differencing anywhere in this quantity) · log-positive (fixed effects, residual parameters); log-cholesky (Omega)** (`geometry_spectrum`)

![population_laplace_nll_observed_hessian (none - exact total derivative (observed curvature) of the full laplace_nll objective at the realized data and current theta; conditional mode differentiated exactly: the conditional_nll term via the implicit function theorem, and the Laplace log-determinant term's exact curvature via third/fourth-order derivatives of the conditional objective (closed-form for any Omega-direction pair, via Omega^-1's own exact matrix-calculus derivative) composed with first- and second-order implicit eta_hat sensitivities (issue #27) - no finite differencing anywhere in this quantity) · log-positive (fixed effects, residual parameters); log-cholesky (Omega)](assets/geometry_spectrum.png)

**Profile along the weak directions** (`geometry_probes`)

![Profile along the weak directions](assets/geometry_probes.png)

**Sensitivity of the prediction (subject simple-01)** (`sensitivity_trajectory`)

![Sensitivity of the prediction (subject simple-01)](assets/sensitivity_trajectory.png)

**auc value sensitivity (subject simple-01)** (`sensitivity_tornado`)

![auc value sensitivity (subject simple-01)](assets/sensitivity_tornado.png)
<!-- gallery:end -->

The last three figures are time ridgelines of dense time-grid simulations (`mantra simulate
--sample-grid`, 25 replicates of the 8-subject population every 15 minutes, written to scratch: they
are large and reproducible from their seed): a single dose, and a twice-daily regimen's first dosing
interval against its ninth (steady state), overlaid and in panels.

The close-out views of issue #87 are made from committed fixtures in scratch (`<scratch>/` above). The
random-effect views read a fresh SHASH diagnostics report of the 150-subject skewed-eta fit
(`validation/random_effect_transforms`), where the score test sends ETA_CL to a SHASH fit whose density is
drawn, and base fits without the covariate of the 60-subject weight and sex populations
(`validation/covariates`, `validation/categorical_covariates`), whose EBEs carry the left-out effect. The
kappa views read the occasion-level estimates of the committed occasion fit of `validation/iov_lumped_eta`
(150 subject-occasions, against `N(0, pi)`) and the group-level estimates of the two-site group design
repeated over 24 sites, its observations simulated from the group model (seed 87).
`residuals_by_endpoint` is the two-endpoint diagnostics report of `validation/multi_endpoint`, an
endpoint a panel. The comparison is the committed project's (`validation/project/fixtures/store`); the
slices are a profile and a held two-axis exploration of the basic model and the profile probes of a
geometry report at its fit; the sensitivities are both targets of `mantra explore-sensitivity`.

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
| `contours` | Response over two doses | `line` | `isolines` | — | continuous | yes | 6/6 |
| `correlation` | Correlation of the estimates | `segment`, `point`, `text`, `reference` | `correlation_pairs` | — | continuous | yes | 6/6 |
| `density` | Cmax density by dose | `area` | `density` | — | — | yes | 6/6 |
| `ecdf` | Cmax empirical CDF | `step` | `ecdf` | — | — | yes | 6/6 |
| `envelope` | Simulated envelope by time | `ribbon`, `line` | `quantiles_by_time` | — | — | yes | 6/6 |
| `filled_contours` | Response over two doses | `polygon` | `isobands` | — | continuous | yes | 6/6 |
| `forest` | Estimates with 95% intervals | `point` | — | — | — | yes | 6/6 |
| `forest_exposure` | Exposure by body weight | `reference`, `polygon`, `point` | `half_eye` | — | — | yes | 6/6 |
| `forest_relative` | Estimates relative to the base model | `polygon`, `reference`, `point` | `half_eye` | — | — | yes | 6/6 |
| `gradient_contours` | Response over two doses | `field`, `line` | `bilinear_field`, `isolines` | — | continuous | yes | 6/6 |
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
| `tiles_contours` | Response over two doses | `rect`, `line` | `isolines` | — | continuous | yes | 6/6 |
| `tornado` | AUC sensitivity | `polygon`, `reference` | `tornado` | — | discrete | yes | 6/6 |
| `trajectories` | Simulated trajectories | `line` | — | — | — | yes | 6/6 |
| `violin` | Cmax by dose | `polygon` | `density` | — | — | yes | 6/6 |
<!-- catalog:end -->

<!-- catalog_gallery:start -->
|  |  |
|---|---|
| ![Cmax by dose](assets/catalog_beeswarm.png) | ![Cmax by dose](assets/catalog_box.png) |
| ![Response over two doses](assets/catalog_contours.png) | ![Correlation of the estimates](assets/catalog_correlation.png) |
| ![Cmax density by dose](assets/catalog_density.png) | ![Cmax empirical CDF](assets/catalog_ecdf.png) |
| ![Simulated envelope by time](assets/catalog_envelope.png) | ![Response over two doses](assets/catalog_filled_contours.png) |
| ![Estimates with 95% intervals](assets/catalog_forest.png) | ![Exposure by body weight](assets/catalog_forest_exposure.png) |
| ![Estimates relative to the base model](assets/catalog_forest_relative.png) | ![Response over two doses](assets/catalog_gradient_contours.png) |
| ![Cmax by dose](assets/catalog_histogram.png) | ![Cmax by dose](assets/catalog_jitter.png) |
| ![Trough before and after](assets/catalog_paired.png) | ![Normal QQ of CWRES](assets/catalog_qq.png) |
| ![CWRES distribution](assets/catalog_residual_histogram.png) | ![Normal QQ of CWRES](assets/catalog_residual_qq.png) |
| ![Cmax by dose](assets/catalog_ridgeline.png) | ![full observed Laplace Hessian · declared fixed-effect domains; declared residual domains; Omega row-major log-Cholesky](assets/catalog_spectrum.png) |
| ![Responders by arm](assets/catalog_stacked.png) | ![Correlation of the estimates](assets/catalog_tiles.png) |
| ![Response over two doses](assets/catalog_tiles_contours.png) | ![AUC sensitivity](assets/catalog_tornado.png) |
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

## Theme variants

A theme applies to every figure: the builders choose roles, never colours, sizes or fonts, and the
renderer reads them all from the theme. Here four different kinds of figure (lines and points with a
legend, intervals with half-eyes and six notes, a diverging fill, filled densities) are drawn under the
three built-in themes and under two themes made from the light one by merge patches
(`mantra plot render --theme light --theme-patch A.json --theme-patch B.json`; RFC 7396, applied in
order). Each patch holds one concern, so they combine: `compact` and `large_type` set type, lines,
spacing, grid and legend; `bare_footer` trims the footer to what traces the figure to its source and
turns the notes and watermark off; `warm_palette` changes the background and the palettes. Every
render here is a draft with a `DRAFT` watermark, which the journal theme turns off.

`plotting_evidence.py` holds what the page states: each variant resolves to one theme digest and no
two variants to the same one; no theme changes a figure's digest; the SVG's metadata names the base
theme and every patch; a theme that hides the notes prints none, and every variant's metadata keeps
the same notes. The patches set colours outside the built-in palettes, so the accessibility table above
does not cover them.

<!-- theme_variants:start -->
| Variant | Theme | Patches, in order | What changes | Forest notes printed / kept | Theme digest |
|---|---|---|---|---|---|
| light | `light` | — | built-in default | 6 / 6 | `2dc2c8f9965d` |
| dark | `dark` | — | built-in | 6 / 6 | `4c51aef2b5b9` |
| print | `print` | — | built-in, greys only | 6 / 6 | `457ee0c3901c` |
| journal | `light` | [`compact`](fixtures/themes/compact.json), [`bare_footer`](fixtures/themes/bare_footer.json) | small type, no grid, legend below; footer trimmed to what traces the figure, notes and watermark off | 0 / 6 | `6fd36ef1d320` |
| slides | `light` | [`large_type`](fixtures/themes/large_type.json), [`warm_palette`](fixtures/themes/warm_palette.json) | large type and thick lines, legend below, notes counted; a warm background and Paul Tol's palette | a count line / 6 | `fd58b6566024` |

**light**

|  |  |
|---|---|
| ![Observations (subject simple-01) (light)](assets/theme_light_observations.png) | ![Estimates relative to the base model (light)](assets/theme_light_forest_relative.png) |
| ![Correlation of the estimates (light)](assets/theme_light_tiles.png) | ![Simulated distribution over time (light)](assets/theme_light_ridgeline_first_vs_steady.png) |

**dark**

|  |  |
|---|---|
| ![Observations (subject simple-01) (dark)](assets/theme_dark_observations.png) | ![Estimates relative to the base model (dark)](assets/theme_dark_forest_relative.png) |
| ![Correlation of the estimates (dark)](assets/theme_dark_tiles.png) | ![Simulated distribution over time (dark)](assets/theme_dark_ridgeline_first_vs_steady.png) |

**print**

|  |  |
|---|---|
| ![Observations (subject simple-01) (print)](assets/theme_print_observations.png) | ![Estimates relative to the base model (print)](assets/theme_print_forest_relative.png) |
| ![Correlation of the estimates (print)](assets/theme_print_tiles.png) | ![Simulated distribution over time (print)](assets/theme_print_ridgeline_first_vs_steady.png) |

**journal**

|  |  |
|---|---|
| ![Observations (subject simple-01) (journal)](assets/theme_journal_observations.png) | ![Estimates relative to the base model (journal)](assets/theme_journal_forest_relative.png) |
| ![Correlation of the estimates (journal)](assets/theme_journal_tiles.png) | ![Simulated distribution over time (journal)](assets/theme_journal_ridgeline_first_vs_steady.png) |

**slides**

|  |  |
|---|---|
| ![Observations (subject simple-01) (slides)](assets/theme_slides_observations.png) | ![Estimates relative to the base model (slides)](assets/theme_slides_forest_relative.png) |
| ![Correlation of the estimates (slides)](assets/theme_slides_tiles.png) | ![Simulated distribution over time (slides)](assets/theme_slides_ridgeline_first_vs_steady.png) |
<!-- theme_variants:end -->

## Display labels

A theme's display labels (`docs/plotting.md` section 4) write an id as it is read: the `greek` rule set
(`greek_labels.json`, and its ASCII spelling, `ascii_labels.json`, under `fixtures/themes/`) over three
figures. The figure itself is never changed: its digest and the provenance in the SVG metadata are the
exact figure's, and the metadata and the rendering record list every substitution.

<!-- labels:start -->
| Figure | Theme patch | Ids written otherwise | For example | Drawn as shown, kept exact in the figure and metadata |
|---|---|---:|---|---|
| `forest` | `greek_labels` | 8 | `SIGMA_ADD` → σ_add, `SIGMA_PROP` → σ_prop, `omega_covariance[ETA_KA,ETA_CL]` → ω(KA, CL), `omega_covariance[ETA_KA,ETA_V]` → ω(KA, V) (and 4 more) | yes |
| `forest` | `ascii_labels` | 8 | `SIGMA_ADD` → sigma_add, `SIGMA_PROP` → sigma_prop, `omega_covariance[ETA_KA,ETA_CL]` → omega(KA, CL), `omega_covariance[ETA_KA,ETA_V]` → omega(KA, V) (and 4 more) | yes |
| `correlation` | `greek_labels` | 8 | `SIGMA_ADD` → σ_add, `SIGMA_PROP` → σ_prop, `omega_covariance[ETA_KA,ETA_CL]` → ω(KA, CL), `omega_covariance[ETA_KA,ETA_V]` → ω(KA, V) (and 4 more) | yes |
| `correlation` | `ascii_labels` | 8 | `SIGMA_ADD` → sigma_add, `SIGMA_PROP` → sigma_prop, `omega_covariance[ETA_KA,ETA_CL]` → omega(KA, CL), `omega_covariance[ETA_KA,ETA_V]` → omega(KA, V) (and 4 more) | yes |
| `random_effects` | `greek_labels` | 3 | `ETA_CL` → η_CL, `ETA_KA` → η_KA, `ETA_V` → η_V | yes |
| `random_effects` | `ascii_labels` | 3 | `ETA_CL` → eta_CL, `ETA_KA` → eta_KA, `ETA_V` → eta_V | yes |

![correlation with display labels](assets/labels_correlation.png) ![forest with display labels](assets/labels_forest.png) ![random_effects with display labels](assets/labels_random_effects.png)
<!-- labels:end -->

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
