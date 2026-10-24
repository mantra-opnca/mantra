# FREM exactness (issue #212)

A FREM model scores a subject's observed baseline covariates jointly with its responses
(`docs/frem.md`). These checks hold the joint objective, its derivatives and the reported
conditional moments to independent algorithms, and show how far each plausible wrong
implementation lands. Every number below is rendered from `reports/exactness.json`, which `just
validation` regenerates through `mantra-frem`'s `frem_exactness` example
(`validation/scripts/frem_exactness_evidence.py`); `render_frem.py --page exactness` fails when a
statement of this page stops holding.

## The joint likelihood against the oracle

On a linear-Gaussian FREM (a `generic_ode` ramp linear in two response effects, additive normal
errors, weight log-transformed and age untransformed), `LaplaceContinuous` is the exact joint
likelihood. Each subject's term is compared with `mantra-reference`'s density of the stacked
vector `(y, z_O)`, its covariance formed in full and eliminated (no Schur complement, no Laplace
term). The subjects cover complete, partially observed and all-missing covariates, and the same
document with weight recorded in grams.

<!-- oracle:start -->
| subject | MANTRA | oracle | absolute error |
|---|---:|---:|---:|
| s1 (complete, weight in kg) | 46.78615278 | 46.78615278 | 7.1e-15 |
| s2 (weight only, weight in kg) | 9.687604674 | 9.687604674 | 3.6e-15 |
| s3 (age only, weight in kg) | 8.295221061 | 8.295221061 | 5.3e-15 |
| s4 (none, weight in kg) | 4.969241214 | 4.969241214 | 8.9e-16 |
| s5 (complete, weight in kg) | 22.48293818 | 22.48293818 | 3.6e-15 |
| s1 (complete, weight in g) | 53.69390806 | 53.69390806 | 0 |
| s2 (weight only, weight in g) | 16.59535995 | 16.59535995 | 3.6e-15 |
| s3 (age only, weight in g) | 8.295221061 | 8.295221061 | 5.3e-15 |
| s4 (none, weight in g) | 4.969241214 | 4.969241214 | 8.9e-16 |
| s5 (complete, weight in g) | 29.39069346 | 29.39069346 | 3.6e-15 |
<!-- oracle:end -->

## What a wrong implementation would report

Each wrong objective is computed by the oracle with its fault built in. The production
objective's own distance from the exact one is at rounding, so every fault is many orders of
magnitude past it.

<!-- mutants:start -->
| wrong objective | what it computes | distance from exact (nats) | times production's distance |
|---|---|---:|---:|
| density_omitted | the response given the covariates alone, p(y \| c_O) | 25.8 | 1.26e+15 |
| jacobian_omitted | the coordinates' density, without d z / d c | 13.1 | 6.42e+14 |
| density_per_response_row | the covariate density counted once per response record | 95.4 | 4.66e+15 |
| missing_imputed_at_mean | a missing covariate filled at exp(mu)/mu + reference and scored as observed | 13.8 | 6.75e+14 |
| missing_imputed_at_reference | a missing covariate filled at its reference and scored as observed | 13.7 | 6.67e+14 |
<!-- mutants:end -->

![A wrong FREM objective against the exact one](assets/mutants.png)

## Units, the translation identity, conditioning, derivatives, refusals

- **Units.** Recording weight in grams converts each value to kilograms. The density is per
  recorded gram, so the objective rises by exactly `ln 1000` per observed weight and no mode moves.
- **Translation identity.** On the nonlinear one-compartment fixture, a complete subject's joint
  term minus its covariate density is the response-only Laplace term. That term has prior
  `N(0, V)` and each effect shifted by `B (z - mu)`, the sweep's conditional moments. This holds
  at the fixture and at randomly moved FREM and Omega coordinates.
- **Conditioning.** `frem report`'s `B_S` and `V_S` come from Cholesky solves on the joint block,
  and the oracle uses Goodnight's sweep; the two are compared for random joint blocks.
- **Derivatives.** The dense Laplace closure's gradient and Hessian, with the covariate term on its
  dual, are compared with central differences of the engine's objective, which uses a different
  QR in `f64`.
- **Refusals.** A duplicated covariate makes the joint block singular, and it is refused, never
  repaired.

<!-- checks:start -->
| check | result |
|---|---:|
| weight in g against kg: objective shift | 20.7232658369 (ln 1000 × 3 = 20.7232658369) |
| weight in g against kg: largest mode change | 0 |
| translation identity, 10 points, 3 complete subjects | largest difference 1e-13 |
| B_S and V_S against the sweep, 20 random blocks | largest error 5.6e-17 |
| closure gradient against differences (18 coordinates, 9 FREM) | largest relative error 1.4e-09 |
| closure Hessian against differences of the gradient | largest error over its scale 7.2e-10 |
| a duplicated covariate (singular joint block) | refused: validation error |
<!-- checks:end -->
