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
| Figures built from committed artifacts | 7 |
| Valid against `mantra.plot-spec/v1alpha2` | 7 / 7 |
| Renders (3 themes x SVG and PNG) | 42 |
| Byte-identical on a second render | 42 / 42 |
| Rendering record names the file's digest | 42 / 42 |
| MANTRA revision | a working tree based at `fb387195fe` with uncommitted changes to the code |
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
| `observations` | `mantra plot observations validation/plotting/fixtures/golden_bundle --diagnostics validation/plotting/fixtures/golden_bundle --subject simple-01` | 3 | 24 | 0 | 6/6 | 8,057 / 66,375 |
| `cwres_vs_time` | `mantra plot residuals validation/plotting/fixtures/golden_bundle --kind cwres --against time` | 2 | 64 | 0 | 6/6 | 16,247 / 47,670 |
| `cwres_vs_prediction` | `mantra plot residuals validation/plotting/fixtures/golden_bundle --kind cwres --against prediction` | 2 | 64 | 0 | 6/6 | 16,102 / 51,065 |
| `shrinkage` | `mantra plot shrinkage validation/plotting/fixtures/golden_bundle` | 1 | 3 | 1 | 6/6 | 5,258 / 36,677 |
| `simulation` | `mantra plot simulation validation/simulation/reports/oral_simulation_replicates.json --replicate 0` | 2 | 11 | 2 | 6/6 | 7,863 / 47,041 |
| `fit_trace` | `mantra plot trace validation/plotting/fixtures/golden_bundle` | 2 | 14 | 0 | 6/6 | 5,652 / 31,250 |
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
<!-- gallery:end -->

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

Run at a working tree based at `fb387195fe` with uncommitted changes to the code.
<!-- plotters:end -->

<!-- evidence-tier: full -->
