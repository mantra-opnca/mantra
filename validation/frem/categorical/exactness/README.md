# Categorical FREM exactness (issue #302)

A FREM model can carry categorical baseline covariates: nominal ones under the general location
model, and ordinal ones under the latent threshold model (`docs/frem.md`). These checks hold the
joint objective to an independent oracle and show how far each plausible wrong implementation
lands. Every number below is rendered from `reports/exactness.json`, which `just validation`
regenerates through `mantra-frem`'s `frem_categorical_exactness` example
(`validation/scripts/frem_categorical_exactness_evidence.py`). `render_frem_categorical.py --page
exactness` fails when a statement of this page stops holding.

## A nominal covariate against the oracle

The model is a linear-Gaussian FREM: a `generic_ode` ramp linear in two response effects, additive
normal errors, and a log-weight coordinate. Its four-level covariate RACE has probabilities from
relative logits, and each level shifts the response effects and the weight coordinate.

- **Why the objective is exact here.** Within a cell, the stacked vector `(y, z_O)` is Gaussian. So
  `LaplaceContinuous` is exact, and a subject's term is a finite sum over the cells its observed
  category allows.
- **The oracle.** `mantra-reference` forms each cell's stacked Gaussian in full, at that cell's
  shifted means. It weights each by the cell's probability. It reads no mixture posterior and makes
  no change of variable.
- **The subjects.** They cross every category pattern (missing, or each level) with the weight
  recorded or missing.
- **What `cells evaluated` shows.** It counts the cells the engine evaluated for each subject: one
  where the category is recorded, four where it is missing.

<!-- oracle:start -->
| subject | category | weight | cells evaluated | MANTRA | oracle | absolute error |
|---|---|---|---:|---:|---:|---:|
| s00 | missing | recorded | 4 | 43.49756047 | 43.49756047 | 7.1e-15 |
| s01 | missing | missing | 4 | 5.361194587 | 5.361194587 | 0 |
| s02 | W | recorded | 1 | 9.255594742 | 9.255594742 | 0 |
| s03 | W | missing | 1 | 5.666372306 | 5.666372306 | 8.9e-16 |
| s04 | B | recorded | 1 | 44.82914271 | 44.82914271 | 7.1e-15 |
| s05 | B | missing | 1 | 6.35659403 | 6.35659403 | 8.9e-16 |
| s06 | A | recorded | 1 | 11.4859025 | 11.4859025 | 3.6e-15 |
| s07 | A | missing | 1 | 7.449950106 | 7.449950106 | 8.9e-16 |
| s08 | O | recorded | 1 | 46.88674292 | 46.88674292 | 0 |
| s09 | O | missing | 1 | 9.295335407 | 9.295335407 | 0 |
<!-- oracle:end -->

## What a wrong implementation would report

The oracle computes each wrong objective with its fault built in. The production objective's own
distance from the exact one is at rounding. Every fault lands many orders of magnitude farther away
than that.

<!-- mutants:start -->
| wrong objective | what it computes | distance from exact (nats) | times production's distance |
|---|---|---:|---:|
| every_cell_summed | every subject the mixture over all four cells, its category ignored | 15.7 | 3.73e+14 |
| reference_probability_swapped | the reference cell's probability given to level B and B's to the reference | 0.015 | 3.55e+11 |
| coordinate_shift_omitted | the levels' shift of the weight coordinate left out | 0.643 | 1.52e+13 |
| response_shift_omitted | the levels' shift of the response effects left out | 2.48 | 5.87e+13 |
| missing_imputed_at_reference | a missing category imputed at the reference level and scored as observed | 1.41 | 3.33e+13 |
<!-- mutants:end -->

![A wrong categorical FREM objective, and the Laplace gap of the ordinal model](assets/exactness.png)

## Ordinal covariates under the threshold model

The second model is the same linear model with two ordinal covariates: SEV with three levels and
GRADE with two. Their latent coordinates trail the joint block, each with its factor diagonal at
one.

- **The covariate term at fixed response effects.** Given the response effects, the term is the
  Gaussian density of the observed weight times the probability of the recorded levels' rectangle.
  That is one interval, or a bivariate rectangle when both levels are recorded. The engine's term
  is compared with the oracle's at several response effects. The oracle conditions the joint
  covariance by Gauss-Jordan elimination, and computes the rectangle by the reference normal CDF
  and an adaptive quadrature of the bivariate normal.
- **The Laplace gap.** With a rectangle probability in the integrand, `LaplaceContinuous` is not
  exact even for a linear response. Its distance from the exact stacked density (the density of
  `(y, z_O)` times the rectangle's probability given them) is measured on one subject whose
  response records are copied. It must shrink as they grow. A subject with no ordinal level
  recorded has nothing non-Gaussian in its integrand, and is exact.
- **The bivariate normal.** Genz's `Phi_2` (Gauss-Legendre over the Plackett integral, the
  closures' and the engine's) is compared with the oracle's adaptive quadrature of
  `phi(x) Phi((k - rho x) / sqrt(1 - rho^2))` on a grid covering every one of its branches.

<!-- gap:start -->
| records per endpoint | Laplace | exact | gap (nats) |
|---|---:|---:|---:|
| 2 | 10.94275929 | 10.94264858 | 0.000111 |
| 6 | 17.75946303 | 17.75944334 | 1.97e-05 |
| 20 | 39.20618231 | 39.20618025 | 2.05e-06 |
| 60 | 96.92054469 | 96.92054448 | 2.07e-07 |
<!-- gap:end -->

<!-- checks:start -->
| check | result |
|---|---:|
| ordinal term at fixed response effects, 20 points | largest relative error 2.6e-15 |
| no ordinal level recorded: Laplace against the exact density | difference 8.9e-16 |
| Genz's bivariate normal against adaptive quadrature, 360 points | largest absolute error 2.4e-15 |
<!-- checks:end -->
