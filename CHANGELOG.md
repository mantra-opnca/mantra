# Changelog

The release workflow publishes the section of the released version as the release notes.

## [Unreleased]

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
- Corrected results: a value read just before or after a model-triggered event or a covariate change
  could come from the wrong side of it; `outputs` started an occasion at the first time it was asked
  to read instead of at the occasion's first dose or observation; an ordinal FREM covariate was
  ignored with the random effects off; a lumped occasion effect on a `matrix_exponential` model
  could act outside its occasion where its transform is not zero at the origin.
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
