# Models as text

Issue #503, [`docs/model-text.md`](../../docs/model-text.md). A `.mantra` document must say everything its
package says. This study runs the `mantra` binary over the example library and the golden run bundles:

1. `mantra dsl export` writes the package as text;
2. `mantra dsl fmt` lays it out twice, and lays out a copy with its indentation and alignment removed;
3. `mantra dsl build` makes a package of it again;
4. the two packages are compared, value by value by the script and by the semantic hash
   `mantra inspect-model` gives each.

The packages are found from `examples/models/catalog.toml`, so a new example is covered with no edit here.

<!-- packages:start -->
| group | packages | every check holds | lines of JSON | lines of text |
|---|---:|---:|---:|---:|
| Basic pharmacokinetics | 12 | 12 | 2961 | 469 |
| Nonlinear and time-dependent pharmacokinetics | 3 | 3 | 1503 | 157 |
| Pharmacodynamics | 7 | 7 | 2956 | 374 |
| Disease and systems models | 6 | 6 | 2329 | 262 |
| Item response and hidden Markov models | 5 | 5 | 2508 | 388 |
| Likelihood families | 5 | 5 | 1132 | 169 |
| Time to event | 2 | 2 | 427 | 66 |
| Variability structures and covariates | 8 | 8 | 1882 | 351 |
| Advanced model features | 5 | 5 | 1581 | 241 |
| Golden run bundles | 3 | 3 | 537 | 123 |
| All | 56 | 56 | 17816 | 2600 |
<!-- packages:end -->

<!-- checks:start -->
| check | holds for |
|---|---:|
| the text checks with no error | 56 of 56 |
| formatting the export changes nothing | 56 of 56 |
| formatting twice changes nothing | 56 of 56 |
| a squeezed copy is laid out as the export | 56 of 56 |
| the rebuilt package is the original | 56 of 56 |
| the semantic hash is the original's | 56 of 56 |
| a second export is the first | 56 of 56 |
<!-- checks:end -->

An optional field that is present and empty is taken as the same as the field left out, which is how the
grammar reads it.

## Faulty translators

Each row changes a document as a translator with that fault would have written it, builds it, and makes the
same comparison. All four documents compile, so the compiler alone would not notice.

<!-- controls:start -->
| what a faulty translator would do | model | caught | places that differ | first of them | semantic hash moved |
|---|---|---|---:|---|---|
| parameters written in the order of their names | `irt-mixed-item-3pl` | yes | 19 | `/scientific_model/parameters/0/domain` | yes |
| a declared covariance factor left out | `frem-covariates` | yes | 1 | `/scientific_model/random_effects/0/covariance_cholesky` | yes |
| network weights drawn again | `neural-covariate-effect` | yes | 17 | `/scientific_model/parameters/5/value` | yes |
| a free covariance at zero read as a fixed one | `one-compartment-iv-bolus` | yes | 1 | `/scientific_model/random_effects/0/structure` | yes |
<!-- controls:end -->

## Documents written with an extension

Three documents in [`extensions/`](extensions) were written by hand with a heading a module adds
([`docs/model-text-extensions.md`](../../docs/model-text-extensions.md)). Each must build to the package of the
example library that was written without it, and so must the core rows `mantra dsl expand` gives for it.

<!-- extensions:start -->
| document | lines | lines of its core rows | both build the committed package |
|---|---:|---:|---|
| `friberg-myelosuppression.mantra` | 61 | 66 | yes |
| `hmm-fev1-pro-bivariate.mantra` | 76 | 80 | yes |
| `irt-mixed-item-3pl.mantra` | 37 | 99 | yes |
<!-- extensions:end -->

## Compositions

Every committed composition is exported as documents, one for it and one for each of its models, and built.
`mantra compose` makes the package and the record it is compared with.

<!-- compositions:start -->
| composition | models | lines of text | same package and record |
|---|---:|---:|---|
| `pkpd` | 2 | 8 | yes |
| `weight_pk` | 2 | 8 | yes |
| `auc_driven` | 2 | 13 | yes |
| `auc_window_driven` | 2 | 14 | yes |
| `autoinduction` | 2 | 9 | yes |
| `biomarker_duration_er` | 2 | 14 | yes |
| `cavg_ss_driven` | 2 | 23 | yes |
| `chain_four` | 4 | 14 | yes |
| `chain_three` | 3 | 11 | yes |
| `cmax_driven` | 2 | 14 | yes |
| `disconnected_pk_biomarker` | 2 | 7 | yes |
| `lagged_auc_driven` | 2 | 14 | yes |
| `pkpd_biomarker` | 2 | 7 | yes |
| `pkpd_effect_emax` | 2 | 8 | yes |
| `pkpd_irm` | 2 | 8 | yes |
<!-- compositions:end -->

## One document, three builds, three sets of settings

One document holds an oral model, a recipe for lumped occasion variability, a recipe for a FREM and three sets of
fit settings. Each of the nine fits is made by `mantra dsl fit`, then

- by `mantra fit` on the build's package with the flags its manifest lists,
- by `mantra dsl fit` on the document `mantra dsl export --bundle` writes of the run,

and the estimates, the resolved configuration and the runtime policy must be the same bytes. `mantra dsl restore`
must give the document back byte for byte. One or two iterations are enough for that; these are no fits to read.

<!-- runs:start -->
| build | settings | flags of the fit | the fit of the build, by hand, is the same | the fit of the run's exported document is the same | the restored document is the one written |
|---|---|---|---|---|---|
| base | default | `--max-iterations 2 --allow-fewer-subjects-than-omega-coordinates --no-uncertainty` | yes | yes | yes |
| base | quick | `--max-iterations 1 --allow-fewer-subjects-than-omega-coordinates --no-uncertainty` | yes | yes | yes |
| base | careful | `--max-iterations 2 --allow-fewer-subjects-than-omega-coordinates --no-uncertainty --generic-ode-rtol 1e-9` | yes | yes | yes |
| covariates | default | `--max-iterations 2 --allow-fewer-subjects-than-omega-coordinates --no-uncertainty` | yes | yes | yes |
| covariates | quick | `--max-iterations 1 --allow-fewer-subjects-than-omega-coordinates --no-uncertainty` | yes | yes | yes |
| covariates | careful | `--max-iterations 2 --allow-fewer-subjects-than-omega-coordinates --no-uncertainty --generic-ode-rtol 1e-9` | yes | yes | yes |
| occasions | default | `--max-iterations 2 --allow-fewer-subjects-than-omega-coordinates --no-uncertainty` | yes | yes | yes |
| occasions | quick | `--max-iterations 1 --allow-fewer-subjects-than-omega-coordinates --no-uncertainty` | yes | yes | yes |
| occasions | careful | `--max-iterations 2 --allow-fewer-subjects-than-omega-coordinates --no-uncertainty --generic-ode-rtol 1e-9` | yes | yes | yes |
<!-- runs:end -->

<!-- study:start -->
| over the nine runs | holds |
|---|---|
| a set of settings changes no package | yes |
| each build has its own package | yes |
| each set has its own flags | yes |
<!-- study:end -->

## Figures

Issue #516, [`docs/model-text.md`](../../docs/model-text.md) "Figures". A document can be a figure. The worked
document of each geometry on the reference page is built and drawn, and so are the two in [`figures/`](figures): one
of a CSV file, and one that reads the golden run bundle. The script reads every value a second time from its source
(the document's text, the CSV file, the bundle's `diagnostics.json`) and compares it with the built figure.

<!-- figures:start -->
| figure | marks | values | every value is its source's | formatting changes nothing | it is drawn |
|---|---|---:|---|---|---|
| Measured concentrations in P01 | point | 6 | yes | yes | yes |
| Two profiles | line | 12 | yes | yes | yes |
| Participants still in the study | step | 8 | yes | yes | yes |
| Participants by dose | bar | 6 | yes | yes | yes |
| Doses taken | tick | 10 | yes | yes | yes |
| P01 and the cohort | ribbon | 9 | yes | yes | yes |
| Ratio of exposures | error bar, point | 8 | yes | yes | yes |
| Distribution of clearance | area | 10 | yes | yes | yes |
| Ages at entry | rect | 12 | yes | yes | yes |
| Change from baseline | segment | 8 | yes | yes | yes |
| Participants to look at | text | 6 | yes | yes | yes |
| Observed and predicted | point, reference | 6 | yes | yes | yes |
| Region of the design | polygon | 8 | yes | yes | yes |
| Objective around the estimate | field | 18 | yes | yes | yes |
| Steps of a search | vector | 8 | yes | yes | yes |
| Objective as a surface | surface | 18 | yes | yes | yes |
| P01 and the cohort | line, point, ribbon | 30 | yes | yes | yes |
| Shrinkage by random effect | point | 6 | yes | yes | yes |
<!-- figures:end -->

A build may name figures that accompany its fit. One fit is made without them and once more with two of them, a
builder's and a document's. Both stop after two iterations.

<!-- after:start -->
| a fit with figures after it and the same fit without | holds |
|---|---|
| the model, the configuration, the estimates and the subject results are the same bytes | yes |
| only the build with figures has any | yes |
| both figures are drawn | yes |
| drawing again from the run changes no figure | yes |
| drawing changes no file of the run | yes |
<!-- after:end -->

`crates/mantra-cli/tests/dsl_after_fit.rs` has what goes wrong: a figure that fails beside one that does not, a fit
that fails, and a project's plotset whose other source must stay the run it was.

## What this does not show

That the notation is easy to read or to write. No one was asked to use it for this study. Nor does it judge how a
figure looks; it shows that the values in it are the source's.

`crates/mantra-model-text/tests/round_trip.rs` does the same inside the library for every package in
`fixtures/` and under `validation/`, and `tests/documents.rs` there holds what a broken document reports.

## Run it

```sh
just model-text
```

Under a minute with a built binary. It is part of `just validation`.
