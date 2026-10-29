# The first-order Gaussian objective (issue #305)

`FirstOrderGaussianContinuous` is a separately named population objective: the negative log
density of each subject's observations under its first-order (FO) Gaussian marginal law,

```text
y_i ~ N(mu_i, V_i),  mu_i = f_i(theta, 0),  V_i = J_i Omega J_i^T + R_i
```

linearized in the random effects at `eta = 0`, with `R_i` the observation variance `Var(y | mu)`
(never the `1 / fisher_weight` working variance a Laplace search metric uses). Its value, exact
score and full same-law Fisher information come from one differentiated-law assembly
(`mantra-information/src/first_order_gaussian.rs` over `first_order_marginal.rs`'s
`subject_law`); the Fisher information is `first_order_fisher_rao_information`'s bit for bit. A
log-normal record is stated on `ln y`, and the value adds `ln y` per such record, so it is the
density of the original data as `LaplaceContinuous`'s is. It is not `LaplaceContinuous`, not a
lower-order Laplace term and not FOCE/FOCEI: it has no conditional-mode search and no Laplace
blocks. It is evaluated by `mantra evaluate-population --population-objective
first-order-gaussian-continuous`.

Every subject is evaluated: a censored or aggregate record, a variance that is not positive, a
covariance that does not factor fails its subject by name with its source rows, and an evaluation
with a failure carries no value, with every subject still counted (`crates/mantra-information/
tests/first_order_gaussian.rs`, `crates/mantra-cli/tests/first_order_cli.rs`).

## Independent oracle

`validation/scripts/first_order_gaussian_oracle.py` shares no algorithm with mantra:

* every record's FO law quantities (mean, latent Jacobian, residual variance) are sympy expressions
  in the chart coordinates themselves, differentiated symbolically, with the one-compartment oral
  concentration and the linear mixed model written there, and every residual family's variance
  written there (additive, proportional, combined, power, SD-additive combined, log-normal);
* its own log-Cholesky chart of Omega;
* the negative log density, the closed-form score and the full Fisher information by 50-digit
  mpmath linear algebra;
* the score a second time by 50-digit central differences of that density, which shares nothing
  with the closed form;
* the linear mixed model's maximum-likelihood point by scipy on that density (the FO law of a linear
  model is its exact marginal law).

Fixtures (`generate_first_order_gaussian_fixtures.py`, deterministic): the oral model under each
residual family, eight subjects with 1 to 12 observations each; the combined-error model with an
ill-conditioned Omega (CL/V correlation 0.999, Ka variance 1e-6 of CL's); the linear mixed model,
ten subjects with 2 to 7 observations.

A score entry is compared in units of its coordinate's Fisher standard deviation `sqrt(F_aa)` (the
score's own scale under the law), a Fisher cell in units of `sqrt(F_aa F_bb)`, the value relative to
itself. The page's bounds are 1e-12 (value), 1e-10 (score and Fisher), 1e-12 (the oracle's two
scores), stated in the renderer, which fails when one no longer holds. They are rounding bounds for
this evaluator, set here, not the ablation's tolerances (issue #305's preregistration sets those).

![agreement](assets/oracle_agreement.png)

<!-- oracle:start -->
| fixture | subjects | records per subject | coordinates | scaled Fisher condition | value: rel. difference | score: difference / sd | Fisher: difference / sd | oracle FD vs closed-form score / sd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oral_additive` | 8 | 1-12 | 10 | 4.4 | 5.3e-15 | 2.3e-13 | 3.8e-15 | 0 |
| `oral_proportional` | 8 | 1-12 | 10 | 17.9 | 1.7e-15 | 7.7e-15 | 8.7e-16 | 0 |
| `oral_combined` | 8 | 1-12 | 11 | 7.5 | 4.7e-16 | 1.1e-15 | 5.9e-16 | 0 |
| `oral_power` | 8 | 1-12 | 11 | 24.6 | 8.6e-16 | 5.1e-15 | 1.3e-15 | 0 |
| `oral_combined_sd` | 8 | 1-12 | 11 | 9.7 | 6.0e-16 | 1.8e-15 | 6.2e-16 | 0 |
| `oral_lognormal` | 8 | 1-12 | 10 | 5.2 | 5.6e-16 | 1.4e-15 | 3.9e-16 | 1.7e-16 |
| `oral_ill` | 8 | 1-12 | 11 | 160.8 | 5.6e-16 | 2.3e-13 | 5.2e-14 | 0 |
| `lmm` | 10 | 2-7 | 6 | 1.4 | 3.2e-16 | 7.9e-15 | 1.1e-15 | 0 |
| `oral_occasion_cl` | 8 | 3-8 | 12 | 12.9 | 2.7e-16 | 8.0e-15 | 7.6e-16 | 0 |
| `oral_occasion_ka_v` | 8 | 3-8 | 13 | 29.4 | 1.1e-16 | 7.1e-15 | 1.1e-15 | 0 |
<!-- oracle:end -->

### The linear mixed model's optimum

At the oracle's maximum-likelihood point (`fixtures/lmm_optimum.model.json`), mantra's score:

<!-- optimum:start -->
| quantity | value |
|---|---:|
| value: rel. difference to the oracle | 5.7e-16 |
| score: difference to the oracle / sd | 7.8e-15 |
| mantra's score at the optimum / sd (largest) | 1.4e-11 |
<!-- optimum:end -->

## Reproduce

```sh
just first-order-gaussian
python3 validation/scripts/render_first_order_gaussian.py . --check
```
