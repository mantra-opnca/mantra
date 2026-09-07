# Analytical fixtures

This directory records analytical-model evidence, including special absorption added for issue
#91. It is not merely a collection of finite/no-panic examples.

The established fixtures cover one-compartment IV bolus (`Dose/V * exp(-CL/V*t)`), first-order
extravascular absorption (the Bateman function and its `Ka ≈ CL/V` limit), finite-duration dose
input, and exact forward sensitivities in fixed-log and eta coordinates. The equal-rate fixture
checks coordinate-correct derivatives as well as the value and uses a stable analytic expansion.

## K0KA and K0KA*

`fixtures/mammillary_k0ka*` exercise the Holford sequential models with repeated doses. K0KA gives
fraction `f0` at a constant rate for `TK0`, then starts first-order absorption of the remainder at
`Tlag + TK0`. K0KA* derives `Ka = f0 / ((1-f0) TK0)` instead of fitting Ka independently. The
fixture fits `TK0`, `Ka`, and `Tlag` through individual-parameter sources (including IIV), while
amount comes explicitly from each dose event.
The model definitions follow the local Holford reference
[`refs/holford1992-absorption.pdf`](../../refs/holford1992-absorption.pdf), including the K0KA*
transition-matching relationship rather than treating the paper's labels as interchangeable.

Regenerate the evidence with `just validation`. MANTRA predictions are compared with a SciPy
`solve_ivp`/DOP853 state-space implementation which neither uses the production spectral
convolution nor its closed-form formula. The checked-in result is
[`reports/special_absorption_oracle.json`](reports/special_absorption_oracle.json); row-level
values are in [`reports/special_absorption_oracle.csv`](reports/special_absorption_oracle.csv).

| model | observations | maximum absolute error | tolerance |
|---|---:|---:|---:|
| K0KA | 8 | 5.74e-13 | 5e-10 |
| K0KA* | 8 | 5.76e-13 | 5e-10 |

The Rust regression suite separately checks the sequential closed form, requires K0KA and K0KA*
to differ materially under the fixture parameters, and compares the nonzero fitted-duration IIV
sensitivity with a central finite difference. This prevents an implementation returning finite
but scientifically wrong parallel absorption from passing trivially.

![MANTRA and independent ODE oracle](assets/special-absorption-oracle.svg)

Production and oracle paths share data types and fixture values, but not scientific algorithms.
