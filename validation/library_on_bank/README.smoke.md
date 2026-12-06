# Sparse-library effect search on the PostRe draw bank (issue #377)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just library-on-bank-study`; a smoke run never writes it.

<!-- population:start -->
| cell | teacher route | searched | nonconstant, bank | nonconstant, teacher | class support, bank | class support, teacher | error after refit, bank | error after refit, teacher | refits converged | held-out less teacher route's | held-out less true form's | selection frequency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | run here | 1/1 | 1/1 | 1/1 | 1.00 | 0.00 | 0.194 | 0.354 | 1/1 | -0.0009 | -0.0003 | 1.00 |
| null | run here | 1/1 | 0/1 | 1/1 | 1.00 | 0.00 | 0 | 0.511 | 1/1 | -0.0476 |  | 0.00 |
<!-- population:end -->

<!-- rules:start -->
| cell | nonconstant: bank one_se | bank bic | teacher, teacher_discrepancy | teacher, one_se | class support: bank one_se | bank bic |
|---|---:|---:|---:|---:|---:|---:|
| base | 1/1 | 1/1 | 1/1 | 1/1 | 1.00 | 1.00 |
| null | 0/1 | 0/1 | 1/1 | 1/1 | 1.00 | 1.00 |
<!-- rules:end -->

<!-- support:start -->
| cell | searched | path entries with no fit | failed resamples | replicates with a redraw round | subjects redrawn | replicates with tails after the last round |
|---|---:|---:|---:|---:|---:|---:|
| base | 1/1 | 0/13 | 0/5 | 0/1 | 0 | 0/1 |
| null | 1/1 | 0/13 | 0/5 | 0/1 | 0 | 0/1 |
<!-- support:end -->

<!-- many:start -->
| scenario | method | replicates | true positive rate | false positive rate | exact set |
|---|---|---:|---:|---:|---:|
| smoke | bank library one se | 1/1 | 0.00 | 0.00 | 0/1 |
| smoke | bank library bic | 1/1 | 1.00 | 0.50 | 0/1 |

`smoke`: 0 of the 0 covariates the primary rule selected were selected by an exponential term alone, on a linear truth.
<!-- many:end -->

<!-- failures:start -->
No replicate, search or refit failed.
<!-- failures:end -->

<!-- figures:start -->
![selection](assets/selection-smoke.png)

![error](assets/error-smoke.png)

![held_out](assets/held_out-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
