# Changelog

The release workflow publishes the section of the released version as the release notes.

## [Unreleased]

- `.mantra` documents hold the data, the fit settings and the alternatives of a study beside its
  model. `mantra dsl fit` runs one, and `mantra dsl export --bundle` turns a run back into a
  document that gives the same fit (`docs/model-text.md`).
- A `.mantra` document can put several models together, and can use a heading a Lua module adds;
  three such modules come with MANTRA (`docs/model-text-extensions.md`).
- A project keeps the builds of a document (`mantra project add-build`).
- `simulate`, `metrics`, `outputs`, `explore`, `information` and `evaluate-population` run on
  combinations of occasions, groups, model-triggered events and FREM covariates that they refused
  before. `simulate` takes the covariate experiment of a FREM model by name (`--experiment`).
- Runs imported into a project keep their population prior, and runs of the same events share one
  data record. An analysis imported before keeps the id it has.
- A run bundle that names a file outside its own directory no longer verifies.
- `--expected-curvature` beside `--stage-request` is refused; it was ignored.

## [0.1.0]

First public release, for evaluation. MANTRA is still under development.

- The `mantra` command: simulation, likelihood evaluation, information and identifiability
  analysis, fitting and plots from one portable model package (`mantra.model-package/v1alpha5`).
- Population objectives are named and declared; `LaplaceContinuous` is the default.
- `mantra update-check` asks whether a newer release is published, only when it is run.
- Executables for Linux, macOS and Windows on x86-64 and arm64, with `SHA256SUMS` and a signed
  manifest. They are not signed by Apple or Microsoft.
- The terminal workspace `mantra-ui` for the same platforms. Rename it to `mantra-ui` and put it
  beside `mantra` for `mantra ui` to find it.
