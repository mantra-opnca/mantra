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

## What this does not show

That the notation is easy to read or to write. No one was asked to use it for this study.

`crates/mantra-model-text/tests/round_trip.rs` does the same inside the library for every package in
`fixtures/` and under `validation/`, and `tests/documents.rs` there holds what a broken document reports.

## Run it

```sh
just model-text
```

A few seconds with a built binary. It is part of `just validation`.
