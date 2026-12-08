# MANTRA overview talk

A Quarto reveal.js deck for small-group discussions with pharmacometricians: the core ideas,
the features a NONMEM user will look for first, what is unique to MANTRA, and the roadmap.

```sh
cd talks/mantra-overview
quarto render index.qmd          # writes index.html, one self-contained file
quarto preview index.qmd         # live preview while editing
```

Figures are read in place from `validation/*/assets/`, so the deck shows the committed evidence
and moves with it. The one exception is `figures/pmx_coveval_selection.png`, the selection panel
cropped from `validation/pmx_coveval/assets/stratified.png` so it can be read on a slide. Rendered output is not committed (`.gitignore`). Facts on the slides are as of
commit history through December 2026; issue numbers refer to the repository's GitHub issues.
