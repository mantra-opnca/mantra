# MANTRA overview talk

A Quarto reveal.js deck for small-group discussions with pharmacometricians: the core ideas,
the features a NONMEM user will look for first, what is unique to MANTRA, and the roadmap.

```sh
cd talks/mantra-overview
quarto render index.qmd          # writes index.html, one self-contained file
quarto preview index.qmd         # live preview while editing
```

`mantra-overview.pdf` is the same deck printed for passing around (40 pages, 16:9). Regenerate it
after `quarto render` with the walkthrough's printer (Node 22 or later and Google Chrome), which waits
for reveal.js to lay out every page:

```sh
node ../mantra-walkthrough/tools/print_pdf.mjs index.html mantra-overview.pdf
```

The title, section and closing slides use the announcement film's palette (near-black, warm white,
one amber accent); `theme.scss` is shared, unchanged, with `talks/mantra-walkthrough`.

Figures are read in place from `validation/*/assets/`, so the deck shows the committed evidence
and moves with it. The one exception is `figures/pmx_coveval_selection.png`, the selection panel
cropped from `validation/pmx_coveval/assets/stratified.png` so it can be read on a slide. `figures/hero-surface.png`, on the title and closing slides, is the
`LaplaceContinuous` objective over log Ka × log V of the one-compartment oral study, drawn by
`mantra plot surface` for the announcement film, cropped to the surface (title, color bar and notes
removed) and scaled to 1200 px wide. Rendered output is not committed (`.gitignore`). Facts on the slides are as of
commit history through December 2026; issue numbers refer to the repository's GitHub issues.
