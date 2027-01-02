# Changelog

The release workflow publishes the section of the released version as the release notes.

## [Unreleased]

- A `.mantra` document can be a figure: tables from the document, a CSV file or a finished fit, and
  layers of all sixteen geometries (`docs/model-text.md` "Figures", #516).
- A `Build` can say which figures accompany its fit (`After fit plot`, `After fit plotset`).
  `mantra dsl fit` draws them beside the run, and `mantra dsl figures` draws them again (#516).
- The Linux executables run on glibc 2.28 and later, so on Enterprise Linux 8, Debian 10 and Ubuntu
  20.04; the 0.1.0 ones need glibc 2.35 (#518).
- `mantra project export-figure --format spec` and `--format theme` write what a figure was drawn
  from, which `mantra plot render` draws again (#517).
- `mantra commands` lists `--trust-project` on every `mantra dsl` command (#515).

## [0.1.0]

First public release, for evaluation.

- The `mantra` command: simulation, likelihood evaluation, information and identifiability
  analysis, fitting and plots from one portable model package (`mantra.model-package/v1alpha5`).
- Population objectives are named and declared; `LaplaceContinuous` is the default.
- `.mantra` documents hold the data, the fit settings and the alternatives of a study beside its
  model. `mantra dsl fit` runs one, and `mantra dsl export --bundle` turns a run back into a
  document that gives the same fit (`docs/model-text.md`).
- A `.mantra` document can put several models together, and can use a heading a Lua module adds;
  three such modules come with MANTRA (`docs/model-text-extensions.md`).
- A project keeps the builds of a document (`mantra project add-build`).
- Three kinds of model that did not run before can be simulated, evaluated, fitted and diagnosed:
  groups inside groups beside occasion effects, lumped occasion effects beside an occasion block, and
  mixtures with model-triggered events.
- `metrics` reads models with occasion, period and group effects, model-triggered events or FREM
  covariates. `outputs` and `explore` read models with model-triggered events, and `simulate` and
  `outputs` read FREM models. `simulate` takes a FREM model's covariate experiment by name
  (`--experiment`).
- `mantra update-check` asks whether a newer release is published, only when it is run.
- Executables for Linux, macOS and Windows on x86-64 and arm64, with `SHA256SUMS` and a signed
  manifest. They are not signed by Apple or Microsoft.
- The terminal workspace `mantra-ui` for the same platforms. Rename it to `mantra-ui` and put it
  beside `mantra` for `mantra ui` to find it.
