# Design criteria (issue #49)

A design criterion is a utility to maximize on a declared information matrix, in a declared chart,
about declared parameters: the full matrix, a principal block (the parameters of interest with the
others known) or the Schur complement `G_II - G_IN G_NN^-1 G_NI` (the others unknown; its D-criterion
is Ds-optimality). With `R` the reduced information,

| criterion | value | gradient in `R` |
|---|---|---|
| D | `ln det R` | `R^-1` |
| A | `-tr(W R^-1)` | `R^-1 W R^-1` |
| c | `-c^T R^-1 c` | `R^-1 c c^T R^-1` |

The gradient is carried back through the reduction and the chart (`crates/mantra-design/src/sampling/criteria.rs`)
and contracted with the information's exact time derivative. A singular design is not evaluable by
default; a ridge or the pseudo-inverse is a named opt-in, reported with what it did.

The fixture is the oral one-compartment model with combined error and correlated IIV on CL, V and Ka
(eleven coordinates), the first-order Fisher-Rao information, one template subject at group size 24,
four samples in `(0, 24)` h, baseline `(0.5, 2, 6, 12)`.

## Independent oracle

`validation/scripts/design_criteria_oracle.py` shares no algorithm with mantra: its information and
time derivatives come from `design_information_oracle.py` (sympy), each criterion's time derivative
from the forward matrix differential of the reduction (`dR = dF_II - dF_IN B^T - B dF_NI + B dF_NN B^T`,
`B = F_IN F_NN^-1`) where mantra carries the adjoint `dPhi/dG` back, its own natural-chart Jacobian,
the AUC estimand's gradient in closed form, and each optimum by scipy BFGS over softmax-ordered
times (ten starts).

## Values, gradients and optima

<!-- criteria:start -->
| criterion | baseline value: abs. difference | baseline time gradient: max rel. difference | selected times (h) | times: max abs. difference to the oracle | value: mantra - oracle | starts agreeing |
|---|---:|---:|---|---:|---:|---:|
| D, full | 7.1e-15 | 3.6e-15 | 0.2240, 2.7563, 7.3907, 17.0936 | 1.6e-8 | 7.1e-15 | 5 of 8 |
| Ds (Schur over the variances) | 0 | 9.4e-15 | 0.1812, 1.6999, 5.1760, 14.2686 | 1.7e-8 | 0 | 8 of 8 |
| D, principal fixed-effect block | 0 | 7.6e-15 | (evaluated only) | - | - | - |
| A, identity weight (Schur) | 3.5e-18 | 1.5e-14 | 0.1761, 1.6259, 5.3904, 15.1289 | 8.3e-10 | -3.5e-18 | 5 of 8 |
| c, log CL (Schur) | 0 | 2.4e-14 | 1.3050, 4.7207, 9.5367, 20.0560 | 1.2e-7 | 8.7e-19 | 4 of 8 |
| D, natural chart | 7.1e-15 | 4.5e-15 | 0.2240, 2.7563, 7.3907, 17.0936 | 1.9e-8 | 1.4e-14 | 5 of 8 |
| A, natural chart, identity weight | 8.9e-16 | 4.1e-15 | 1.9645, 3.8182, 3.8182, 14.2604 | 4.4e-4 | 7.2e-9 | 2 of 8 |
| A, natural chart, transformed weight | 6.9e-18 | 1.0e-14 | 0.1761, 1.6259, 5.3904, 15.1289 | 8.4e-8 | 0 | 6 of 8 |
| c, log CL + log Ka (Schur) | 3.5e-18 | 7.4e-15 | 0.1510, 1.5470, 5.4373, 14.8683 | 1.7e-7 | 3.5e-18 | 2 of 8 |
| c, natural chart, the same contrast untransformed (CL + Ka) | 4.2e-17 | 3.8e-14 | 0.1635, 1.5784, 5.3728, 10.0213 | 1.8e-10 | 1.4e-17 | 5 of 8 |
| c, natural chart, the contrast transformed (J^-T c) | 1.7e-18 | 5.4e-15 | 0.1510, 1.5470, 5.4373, 14.8683 | 7.3e-8 | 6.9e-18 | 3 of 8 |
| c, typical AUC over [0, 24] (estimand) | 6.2e-9 | 2.2e-7 | 1.3839, 4.4846, 9.3846, 20.0689 | 6.6e-8 | 4.4e-9 | 3 of 8 |
| c, typical AUC, natural chart (estimand) | 6.2e-9 | 2.2e-7 | 1.3839, 4.4846, 9.3846, 20.0689 | 6.2e-8 | 4.4e-9 | 4 of 8 |
<!-- criteria:end -->

![optima](assets/optima.png)

The c-criterion for the typical AUC over `[0, 24]` reads its contrast from a derived-metric (#64)
estimand: the metric's gradient in the fixed effects, a declared central difference at step `1e-4` in
each chart coordinate (the derived-metric sensitivities are exact in decision coordinates only). Its
contrast against the closed-form gradient:

<!-- estimand:start -->
| coordinate | mantra (central difference) | oracle (closed form) |
|---|---:|---:|
| `log_CL` | -23.617402 | -23.617402 |
| `log_V` | -1.135705 | -1.1357051 |
| `log_Ka` | 0.049378618 | 0.049378482 |
| max rel. difference | 2.7e-6 |  |
<!-- estimand:end -->

## Charts

The D-criterion is coordinate-free up to a constant: its optimal design is the same in the operator
chart and in the natural chart, and the two values differ by `2 ln |det J|`. The A-criterion is not:
its weight is a statement in one chart, and the identity weight declared in the natural chart is a
different criterion with a different optimum; the operator chart's identity weight transformed to the
natural chart (`J^-T W J^-1`, dual to a covariance) gives back the operator chart's optimum. A
c-contrast is a covector on the same inverse: `log CL + log Ka` declared unchanged in the natural chart
is `CL + Ka`, another estimand with another optimum, while the contrast transformed as a gradient
(`J^-T c`) gives back the operator chart's optimum. An estimand's contrast is a gradient, so the AUC
estimand read in the natural chart is that transformation already, and its optimum is the operator
chart's.

<!-- charts:start -->
| comparison | value |
|---|---:|
| D-optimal times, operator vs natural chart: max abs. difference (h) | 3.4e-9 |
| D value, natural minus operator chart, at the optimum | 18.035875538272 |
| the same at the baseline | 18.035875538272 |
| `2 ln abs(det J)` (oracle) | 18.035875538272 |
| A-optimal times, operator chart vs natural chart with the transformed weight (h) | 4.6e-8 |
| A-optimal times, operator chart vs natural chart with the identity weight (h) | 2.192 |
| c-optimal times (log CL + log Ka), operator chart vs natural chart with the contrast transformed (h) | 1.7e-7 |
| c-optimal times (log CL + log Ka), operator chart vs natural chart with the contrast untransformed (h) | 4.847 |
| c-optimal times for the AUC estimand, operator vs natural chart (h) | 1.3e-9 |
<!-- charts:end -->

## Singularity

Two samples cannot inform eleven coordinates. The default policy reports the design not evaluable
(never `-inf`); the pseudo-inverse reports the rank it kept (the oracle's numerical rank is the
same); the ridge reports its size.

<!-- singularity:start -->
| policy | status | rank | value | what it says |
|---|---|---:|---:|---|
| `non_evaluable` | not_evaluable | - | - | world local: criterion: the reduced information is numerically rank deficient: lambda_min/lambda_max = -3.201098950740755e-17 < floor 1e-12 |
| `pseudo_inverse` | evaluable | 5 | 24.062774 | Moore-Penrose pseudo-inverse and pseudo-determinant over the 5 of 11 eigenvalues above 1e-10 times the largest |
| `ridge` | evaluable | 11 | -58.830289 | ridge 1e-6 added to every diagonal entry |
| oracle numerical rank (eigenvalues above 1e-10 of the largest) |  | 5 |  |  |
<!-- singularity:end -->

## Reproduce

```sh
just design-criteria       # oracle, release CLI runs, figure; README via render_design_criteria.py
cargo test -p mantra-design --test sampling_design
```
