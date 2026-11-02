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
  `error_bar`, `area`, `rect`, `segment`, `text`, `reference`), a `mapping` from aesthetics (`x`, `y`,
  `xmin`/`xmax`, `ymin`/`ymax`, `xend`/`yend`, `group`, `label`) to columns, a `role` (what the marks
  stand for: `observed`, `censored`, `predicted`, `simulated_statistic`, ...; one glyph, colour and dash
  per role everywhere), a `stat` record (the transform a builder computed, with its algorithm and
  parameters; `identity` for data as it is) and, wherever it draws an interval, an `interval`
  definition.
- **an interval definition**: its description, source, nominal level, the chart or scale it was formed
  on, and its `qualification`: `qualified`, `unqualified` with the reason (a ridged metric, failed
  draws), or `not_stated`. A renderer prints every definition with its qualification on the figure,
  and draws an interval that is not qualified dashed, so a ridged covariance interval never reads as a
  qualified one.
- **scales** for x and y: `continuous` (label, unit, `linear`/`log10`/`sqrt` transform, declared limits
  and breaks) or `discrete` (label and level order, drawn from the origin: left to right on x, top to
  bottom on y).
- **a facet**, optionally: `grid` (a row and/or a column variable) or `wrap` (one or more variables in
  a number of columns), each variable a category or text column with its level order, `fixed`,
  `free_x`, `free_y` or `free` scales, and an empty-panel policy (`show`, labelled empty, or `drop`).
  A table without a facet variable's column is drawn in every panel (a reference, a shared summary).
  Facet values come from the tables, never inferred.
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
column it reads, an interval drawn with no definition, a level outside (0, 1), duplicate ids, a required
extension the reader does not know. `read_figure` reads a document of any known version, migrates it,
and refuses it with those problems; `mantra plot validate` prints them.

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
| `diagnostics::residuals` | a diagnostics report | `residuals D [--kind K] [--against time\|prediction]` |
| `diagnostics::eta_shrinkage` | a diagnostics report | `shrinkage D` |
| `simulation::simulated_observations` | a simulation report | `simulation S [--subject] [--replicate]` |
| `fit::fit_trace`, `fit::trace_of_result` | a fit result's iterations | `trace FIT` |
| `comparison::*` | a project comparison | (the comparison workspace of `mantra ui`) |

Every builder's argument may be a run bundle directory, verified before anything is read; the figure
then names the bundle, and a report built at its own model (a fit's diagnostics, at the fitted model)
keeps that model's id and hash. `SeriesData` and `Figure::push_series` are the shape most builders
write (one table and one layer per role-tagged series), and `Figure::adopt_layer` copies a layer and its
table from another figure.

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

The renderer computes no statistic. A value a scale cannot place (zero or below on a log scale) is
counted on the figure; a reference line outside the scale is named; a figure that breaks the
specification, a required extension it does not know (it knows none yet), or a size too small for its
panels is refused by name. Each rendering prints a **rendering record** (`mantra.plot-render/v1alpha1`):
format, output, size, DPI, the byte digest of the file written, the figure digest, the theme's name and
digest, the renderer and font, and the rendered-view notes. The byte digest is kept apart from the
figure digest: a DPI or theme change moves the first and not the second.

**The terminal** (`mantra ui`, `docs/tui.md`) draws each panel's flat view on its braille canvas.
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

Resolution is a chain of JSON merge patches (RFC 7396) over a base theme: built-in → project →
plotset → plot → export settings (`mantra plot render --theme NAME|FILE --theme-patch P ...`). The
resolved theme is checked (every colour `#rrggbb`, every role styled once, every size positive) and its
digest, the base and each patch's digest go into the rendering's metadata.

## 5. Footer and watermark

The footer caption is printed inside the canvas, so a crop of the margins keeps it: the fields the
theme lists, in its order (title and analysis, model id with a 12-character hash prefix, run, revision,
endpoint or subject, objective, status, figure id, software), a field with no value left out, wrapped
to the figure's width. Hiding it (`footer.visible: false`) never removes the SVG's provenance metadata.
Display aliases replace an id on the caption only (`RenderSettings::aliases`); the metadata keeps the
exact id. A watermark (`--watermark DRAFT`) is a presentation status drawn over the panels, never
evidence of qualification.
