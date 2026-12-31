# Third-party notices

## ucum-units (MIT)

MANTRA depends on the `ucum-units` crate (MIT) for UCUM unit parsing, dimensions and scale.
The crate is used only behind `mantra_types::units::UnitEngine`.

`ucum-units` builds its atom and prefix tables at build time from `ucum-essence.xml`:

> The Unified Code for Units of Measure (UCUM) is copyright (c) 1999-2024, Regenstrief
> Institute, Inc. and the UCUM Organization. All rights reserved. Licensed under the UCUM
> License, Version 1.1 (<https://unitsofmeasure.org/license>). Distributed "AS IS" without
> warranties or conditions of any kind.

This product is not affiliated with, sponsored by, or endorsed by the Regenstrief Institute or
the UCUM Organization. The licence text is [`licenses/UCUM-LICENSE-1.1.md`](licenses/UCUM-LICENSE-1.1.md)
and accompanies every released binary. Whether the compiled tables derived from the UCUM essence
file are a derivative work under that licence has not had legal review (issue #71).

The engine treats `mol` as dimensionless, as UCUM does. MANTRA keeps amount of substance a separate
dimension with a small tokenizer of its own over the already-validated code (`mantra_types::units`);
a native amount-of-substance dimension in the engine would remove it. No upstream request has been
filed.

## DejaVu Sans (Bitstream Vera licence and public domain)

`crates/mantra-plot-render/fonts/DejaVuSans.ttf` and `DejaVuSans-Bold.ttf` are bundled into the
plot renderer (issue #87) so that a rendered PNG never depends on the fonts installed where it runs.
They are the files matplotlib ships. DejaVu fonts are (c) Bitstream (Bitstream Vera Fonts copyright),
with DejaVu changes in the public domain and glyphs imported from Arev fonts (c) Tavmjong Bah; the full
licence is `crates/mantra-plot-render/fonts/LICENSE_DEJAVU`, which travels with the fonts.

## The SVG rasterizer (resvg and its dependencies)

The plot renderer rasterizes its SVG with `resvg` and `usvg` (Apache-2.0 OR MIT), `tiny-skia`
(BSD-3-Clause), `fontdb` and `harfrust` (MIT), `ttf-parser`, `skrifa`, `read-fonts`, `png`, `kurbo`
and `svgtypes` (MIT OR Apache-2.0). Plotters (MIT) is not a dependency: it is measured in
`validation/plotting/plotters_spike`, a package outside the workspace.

## The linear-programming solver (microlp)

`mantra-predictive-check` solves a binless VPC's additive quantile regressions (issue #87,
`docs/vpc.md`) with `microlp` 0.7.0 (Apache-2.0), a pure-Rust simplex solver.
`validation/vpc` checks every fit against scipy's HiGHS and, on demand, `quantreg::rqss`.

## FeRx example models and data

`validation/ferx/cases/` holds model and data files copied verbatim from
[ferx-core](https://github.com/FeRx-NLME/ferx-core), under the MIT license in
[`licenses/FeRx-LICENSE-MIT.txt`](licenses/FeRx-LICENSE-MIT.txt). `validation/ferx/manifest.json`
pins the commits and each case's `mapping.json` holds the file hashes. FeRx's
`data/mbma_naproxen.csv` (CC BY-NC 4.0) is not copied. The released `mantra` binaries contain none
of these files.
