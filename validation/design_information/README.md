# Design information operators (issue #49)

The information a design criterion reads is always a declared operator, never "the FIM". Issue #49
adds two population operators beside #45's individual eta-zero FIM, both over the population
closures' `[fixed; residual; omega_log_cholesky]` coordinates:

* **`laplace_expected`** (the design layer's default): the expected information of the Laplace
  objective a fit minimizes, by Monte Carlo over virtual subjects. Each virtual subject's random
  effects and each record's residual are drawn on keyed streams (`residual_error/row/<source_row>`),
  so a record keeps its draw whatever time a design moves it to: candidates share their draws and the
  criterion is a smooth sample-average. Its two forms, the score outer product `E[s s^T]` and the
  expected observed Hessian `E[H]`, are different quantities (Laplace is an approximation) and are
  reported with their Monte Carlo standard errors (`mantra-information/src/laplace_expected.rs`).
* **`first_order_fisher_rao`**: the Fisher information of each subject's first-order (FO)
  Gaussian marginal law `N(f(theta, 0), J Omega J^T + diag Var(y | mu))`, exact in theta, `full`
  or `block_diagonal` (the design literature's reduced FIM), a reusable operator
  (`mantra-information/src/first_order_marginal.rs`; model screening's marginal-law separation reads
  the same law builder).

Both have their derivative in an observation's time; the FO and eta-zero ones are exact (the
observed quantity's time derivative from the system's right-hand side on its jets, through the
observation-rate plan of `observation_rate_package`, and the information formula on dual numbers).

## Independent oracle

`validation/scripts/design_information_oracle.py` shares no algorithm with mantra: the closed-form
one-compartment oral concentration with exponential IIV on CL, V and Ka (combined, proportional and
log-normal error) and the linear mixed model `y = (A + eta_A) + (B + eta_B) t`, every derivative by
sympy, its own residual variances, log-Cholesky Jacobian and Gaussian Fisher-Rao formula, and the
time derivatives by closed-form matrix differentials. Fixtures: `fixtures/` (three subjects with
different schedules for the oral model, two for the linear model).

![agreement](assets/first_order_agreement.png)

### First-order Fisher-Rao information and its exact time derivative

The information matrix (every cell) and the D-criterion's derivative in every sample's time,
`d ln det F / dt = tr(F^-1 dF/dt)`, mantra against the oracle:

<!-- first-order:start -->
| fixture | variant | coordinates | information: max rel. difference | samples | d ln det F / dt: max rel. difference |
|---|---|---:|---:|---:|---:|
| `oral_combined` | `full` | 11 | 5.7e-16 | 11 | 2.1e-14 |
| `oral_combined` | `block_diagonal` | 11 | 5.9e-16 | 11 | 1.9e-14 |
| `oral_proportional` | `full` | 10 | 9.4e-16 | 11 | 5.8e-14 |
| `oral_proportional` | `block_diagonal` | 10 | 3.3e-16 | 11 | 1.1e-14 |
| `oral_lognormal` | `full` | 10 | 4.5e-16 | 11 | 3.3e-14 |
| `oral_lognormal` | `block_diagonal` | 10 | 3.3e-16 | 11 | 1.4e-14 |
| `lmm` | `full` | 6 | 1.2e-15 | 6 | 3.1e-13 |
| `lmm` | `block_diagonal` | 6 | 1.2e-15 | 6 | 3.1e-13 |
<!-- first-order:end -->

On the linear mixed model the FO law is the exact marginal law: the FO information (both variants)
against the closed-form Fisher information of `N(X beta, Z Omega Z' + s^2 I)`:

<!-- lmm-exact:start -->
| variant | max rel. difference to the exact information |
|---|---:|
| `full` | 1.0e-15 |
| `block_diagonal` | 1.0e-15 |
<!-- lmm-exact:end -->

## The Laplace expected information

On the linear mixed model the Laplace objective is the exact marginal likelihood, so both forms
must reach the exact Fisher information, each within its own Monte Carlo error. Cells whose draws all
agree to rounding (the Hessian's fixed-effect block of a linear model) have no Monte Carlo error and
are compared directly:

<!-- laplace-lmm:start -->
| form | virtual subjects per subject | cells with MC error | max abs z | cells without MC error | their max rel. difference |
|---|---:|---:|---:|---:|---:|
| `score_outer_product` | 400 | 21 | 1.49 | 0 | - |
| `expected_observed_hessian` | 400 | 18 | 1.55 | 3 | 2.3e-14 |
<!-- laplace-lmm:end -->

![Laplace z-scores](assets/laplace_lmm_z_scores.png)

On the oral model the Laplace and FO informations are different approximations of the marginal
law's information; their diagonals are shown side by side (Laplace over FO, 200 virtual subjects per
template subject). This is a measurement, not a test against one:

<!-- laplace-oral:start -->
| coordinate | E[s s^T] / FO | E[H] / FO |
|---|---:|---:|
| `log_CL` | 0.801 | 0.763 |
| `log_V` | 0.721 | 0.718 |
| `log_Ka` | 0.611 | 0.614 |
| `log_SIGMA_ADD` | 1.472 | 1.081 |
| `log_SIGMA_PROP` | 1.149 | 1.067 |
| `omega_log_cholesky_0_0` | 1.087 | 1.115 |
| `omega_log_cholesky_1_0` | 1.126 | 1.146 |
| `omega_log_cholesky_1_1` | 0.760 | 1.086 |
| `omega_log_cholesky_2_0` | 0.972 | 1.050 |
| `omega_log_cholesky_2_1` | 0.871 | 0.985 |
| `omega_log_cholesky_2_2` | 0.888 | 0.862 |
<!-- laplace-oral:end -->

## Reproduce

```sh
just design-information      # fixtures, oracle, release CLI runs, figures; README via render_design_information.py
cargo test -p mantra-information --test first_order_fisher_rao --test observation_time_derivatives --test laplace_expected_information
```
