# Predictions below a solve's absolute tolerance (issue #454)

<!-- Rendered by validation/scripts/ode_resolution.py from reports/ode_resolution.json. Do not edit by hand. -->

A Poisson count reads the logarithm of its predicted rate. When an integrated `generic_ode` drives that rate near or below the solver's absolute tolerance, the solver returns its own noise. This study asks what can score such a record: a tighter solve, or one of the substitution rules issue #454 proposed.

**Result.** A tighter solve can, and no substitution is needed. With `--generic-ode-atol 1e-300` and `vern7_jet` at every order, the term, its score and its Hessian match the exact solution at every amount down to `1e-290`. No substitution rule was built. `vern7_jet` is an explicit method. For a stiff model `rodas4_jet` is the one that takes such a tolerance, and it resolves less far before its step budget ends.

**A warning about the defaults.** At the default absolute tolerance (`1e-10`), a prediction a little above or below it is scored without any message. The relative error is about the tolerance divided by the prediction, and it is largest in the Hessian. A model whose likelihood reads the logarithm of a prediction that small should declare a tolerance far below it.

## Solvers

Michaelis-Menten elimination from a bolus, against its implicit solution. Each cell is the largest relative error of the record's term, score and Hessian, by the amount predicted. A word is a named failure: `refused` is the likelihood meeting a prediction that is not positive.

| method | absolute tolerance | 1e-05 | 1e-09 | 1e-11 | 1e-13 | 1e-20 | 1e-100 | 1e-290 |
|---|---|---|---|---|---|---|---|---|
| default (`bdf`, `auto` at second order) | 1e-10 | 4e-06 | 1e-02 | 3e-01 | 1e+00 | refused | failed | failed |
| default (`bdf`, `auto` at second order) | 1e-20 | 5e-08 | 5e-08 | 5e-08 | 6e-08 | 7e-03 | failed | failed |
| default (`bdf`, `auto` at second order) | 1e-60 | minimum step | minimum step | minimum step | minimum step | minimum step | minimum step | failed |
| default (`bdf`, `auto` at second order) | 1e-300 | non-finite | non-finite | non-finite | non-finite | non-finite | non-finite | non-finite |
| `bdf` | 1e-10 | 1e-04 | 4e-02 | 8e-01 | refused | refused | refused | refused |
| `bdf` | 1e-20 | 6e-06 | 6e-06 | 6e-06 | 6e-06 | 7e-02 | refused | 9e-01 |
| `bdf` | 1e-60 | minimum step | minimum step | minimum step | minimum step | minimum step | minimum step | minimum step |
| `bdf` | 1e-300 | non-finite | non-finite | non-finite | non-finite | non-finite | non-finite | non-finite |
| `esdirk34` | 1e-10 | 5e-05 | 1e-02 | 2e-01 | refused | refused | refused | refused |
| `esdirk34` | 1e-20 | 5e-06 | 5e-06 | 5e-06 | 6e-06 | 7e-03 | refused | 9e-01 |
| `esdirk34` | 1e-60 | minimum step | minimum step | minimum step | minimum step | minimum step | minimum step | minimum step |
| `esdirk34` | 1e-300 | minimum step | minimum step | minimum step | minimum step | minimum step | minimum step | minimum step |
| `rodas4_jet` | 1e-10 | 1e-06 | 6e-03 | 1e-01 | 6e-01 | 5e-01 | 9e-01 | 1e+00 |
| `rodas4_jet` | 1e-20 | 2e-08 | 2e-08 | 2e-08 | 3e-08 | 1e-02 | 8e-01 | 9e-01 |
| `rodas4_jet` | 1e-60 | 2e-08 | 2e-08 | 2e-08 | 2e-08 | 2e-08 | 4e-01 | 8e-01 |
| `rodas4_jet` | 1e-300 | 2e-08 | 2e-08 | 2e-08 | 2e-08 | 2e-08 | step budget | step budget |
| `tsit45_jet` | 1e-10 | 2e-06 | 2e-02 | 6e-01 | 1e+00 | 1e+00 | failed | failed |
| `tsit45_jet` | 1e-20 | 5e-08 | 4e-08 | 4e-08 | 5e-08 | 1e-01 | failed | failed |
| `tsit45_jet` | 1e-60 | 5e-08 | 4e-08 | 4e-08 | 4e-08 | 4e-08 | failed | failed |
| `tsit45_jet` | 1e-300 | 5e-08 | 4e-08 | 4e-08 | 4e-08 | 4e-08 | 4e-08 | step budget |
| `vern7_jet` | 1e-10 | 5e-08 | 7e-03 | 5e-01 | refused | 1e+01 | 3e+00 | 3e+00 |
| `vern7_jet` | 1e-20 | 4e-10 | 3e-09 | 4e-09 | 6e-09 | 5e-02 | refused | refused |
| `vern7_jet` | 1e-60 | 4e-10 | 3e-09 | 4e-09 | 5e-09 | 6e-09 | refused | refused |
| `vern7_jet` | 1e-300 | 4e-10 | 3e-09 | 4e-09 | 5e-09 | 6e-09 | 8e-09 | 9e-09 |

## Substitution rules

Each rule applied to the exact solution below a floor of `1e-07`, so the error is the rule's own. The log-linear rule continues `ln A` at its rate where it crosses the floor. It is close here because Michaelis-Menten elimination is first-order at small amounts; a system with a slower phase below the floor would not be. The floor itself has no derivative, so its score and Hessian are lost.

| amount | log-linear: term | score | Hessian | floor: term | score | Hessian |
|---|---|---|---|---|---|---|
| 1e-09 | 2e-10 | 2e-07 | 8e-08 | 2e-01 | 1e+00 | 1e+00 |
| 1e-11 | 4e-10 | 2e-07 | 8e-08 | 4e-01 | 1e+00 | 1e+00 |
| 1e-13 | 5e-10 | 2e-07 | 8e-08 | 5e-01 | 1e+00 | 1e+00 |
| 1e-20 | 8e-10 | 2e-07 | 8e-08 | 6e-01 | 1e+00 | 1e+00 |
| 1e-100 | 1e-09 | 2e-07 | 8e-08 | 9e-01 | 1e+00 | 1e+00 |
| 1e-290 | 1e-09 | 2e-07 | 8e-08 | 1e+00 | 1e+00 | 1e+00 |

## The matrix exponential

First-order elimination as a `matrix_exponential` component, against its closed form. Below `f64`'s range the subject is taken again in binary units (`docs/log-space-predictions.md`), so the prediction's logarithm is exact there.

| ln prediction | term | score | Hessian |
|---|---|---|---|
| -195 | 7e-16 | 7e-16 | 7e-14 |
| -915 | 0e+00 | 4e-16 | 1e-13 |
| -3995 | 4e-16 | 7e-16 | 9e-13 |

Run it with `just on-demand ode-resolution` (a few seconds after the build).
