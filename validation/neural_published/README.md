# Published neural ODE benchmark (issue #448)

Two published neural ODE analyses of the theophylline data, refitted here to test MANTRA against
other people's models, data and programs. The plan, rule and failure limits were fixed in
[`predeclared.json`](predeclared.json) before any held-out subject of arm A was scored; the full mode
refuses to start otherwise. The equation checks and short fits are on
[`README.smoke.md`](README.smoke.md).

The separate [arm D pilot](huang-training.md) compares `mantra fit`, a custom Rust trainer and
NumPy on three doses of enfortumab vedotin. It has its own training loss and evaluation.

## Result

<!-- result:start -->
Computed at `71452af7d9`.

- **Neural ODE, MANTRA SAEM:** holds up by the declared rule.
- **Neural ODE, MANTRA variational EM:** holds up by the declared rule.

The rule asks for a median error ratio of at most 1.25 in all four rows of a fit.

| Fit | Against | Evaluation | Median error ratio | Failures as worst | Fit lower | Within |
|---|---:|---:|---:|---:|---:|---:|
| Neural ODE, MANTRA SAEM | Neural ODE, nlmixr2 SAEM | Typical prediction | 1.07 | 1.14 | 4 of 9 | yes |
| Neural ODE, MANTRA SAEM | Neural ODE, nlmixr2 SAEM | Forecast from early samples | 0.447 | 0.663 | 6 of 9 | yes |
| Neural ODE, MANTRA SAEM | Two-compartment model, MANTRA | Typical prediction | 0.904 | 0.933 | 6 of 9 | yes |
| Neural ODE, MANTRA SAEM | Two-compartment model, MANTRA | Forecast from early samples | 0.717 | 0.721 | 6 of 9 | yes |
| Neural ODE, MANTRA variational EM | Neural ODE, nlmixr2 SAEM | Typical prediction | 1.05 | 1.07 | 3 of 9 | yes |
| Neural ODE, MANTRA variational EM | Neural ODE, nlmixr2 SAEM | Forecast from early samples | 1.2 | 1.25 | 3 of 9 | yes |
| Neural ODE, MANTRA variational EM | Two-compartment model, MANTRA | Typical prediction | 0.93 | 0.935 | 7 of 9 | yes |
| Neural ODE, MANTRA variational EM | Two-compartment model, MANTRA | Forecast from early samples | 1.17 | 1.51 | 3 of 9 | yes |

`Failures as worst` was added after the run and is not part of the rule: it counts a split with no score, or whose fit stopped early, as the largest ratio of the ten.


Medians over the splits. Errors are in (mg/L)² (MSE) or relative (MRAE).

| Fit | Scored | Typical MSE | Typical MRAE | Forecast MSE | Forecast MRAE | Training MSE | Minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neural ODE, MANTRA SAEM | 9 of 10 | 2.78 | 19.9 | 0.647 | 14.6 | 1.98 | 3.76 |
| Neural ODE, MANTRA variational EM | 9 of 10 | 2.79 | 18.9 | 1.04 | 13.9 | 2.04 | 24 |
| Neural ODE, nlmixr2 SAEM | 10 of 10 | 2.34 | 21.8 | 0.973 | 14.8 | 1.98 | 2.27 |
| Neural ODE, nlmixr2 SAEM, raw start | 10 of 10 | 2.76 | 19.1 | 0.724 | 16.5 | 2.11 | 1.75 |
| Two-compartment model, MANTRA | 10 of 10 | 3.03 | 19.5 | 0.648 | 13.8 | 2.15 | 0.0155 |

![Held-out error by split](assets/held_out_error.png)

![Typical curves over the held-out subjects](assets/held_out_curves.png)

Failures, early stops and extreme errors:

- split 1, Neural ODE, nlmixr2 SAEM: training MSE 1.6e+24 (mg/L)².
- split 2, Neural ODE, MANTRA SAEM: forecast MSE above 50 (mg/L)² from the first 2, 3 sample(s); the median over sample counts hides it.
- split 3, Neural ODE, MANTRA SAEM: fitted, but the scorer failed: Required step size is less than spacing between numbers.
- split 4, Neural ODE, MANTRA SAEM: forecast MSE above 50 (mg/L)² from the first 2 sample(s); the median over sample counts hides it.
- split 6, Neural ODE, MANTRA variational EM: stopped after 29 iteration(s) because its objective could not be evaluated; its last point was scored.
- split 8, Neural ODE, MANTRA variational EM: failed: Error: numerical failure: subject 10, draw 1: ode solver failure (StepBudgetExceeded): generic_ode solve exceeded the 5000-step budget without reaching the target time
- split 9, Neural ODE, MANTRA SAEM: stopped after 1 iteration(s) because its M-step failed; its last point was scored.
- split 9, Neural ODE, MANTRA SAEM: forecast MSE above 50 (mg/L)² from the first 1, 2, 3, 4, 5, 6, 8 sample(s); the median over sample counts hides it.

### Arm B: the EB-VAE's own code

Computed at `3516a271d1`. 100 splits, 0 failed.

| Metric | Article | Rerun | 95% interval over splits | Agrees | Rerun, 98 unseen splits | Agrees |
|---|---:|---:|---:|---:|---:|---:|
| Median absolute error (mg/L) | 0.42 | 0.508 | 0.456 to 0.548 | no | 0.505 | no |
| Mean squared error, trimmed 5% | 0.40 | 0.502 | 0.407 to 0.619 | no | 0.492 | yes |
| R squared, trimmed 5% | 0.88 | 0.847 | 0.817 to 0.873 | no | 0.850 | no |

By the declared rule a value agrees when the article's lies in the interval, or within 15% of the rerun's (0.03 for R squared). The interval redraws whole splits, so it covers the choice of held-out subjects and not a difference between two versions of the code.

![Arm B, observed against predicted](assets/arm_b_predictions.png)
<!-- result:end -->

**Arm B does not reproduce the article.** The later code runs all 100 splits, and its error is about a
fifth larger than published on every metric. We cannot say why: the paper's own script stops before it
writes a metric, and neither its splits nor its package versions are published. The article reports
0.57, 0.46 and 0.87 for the low-dimensional model it compared with, so the advantage it shows for the
EB-VAE is smaller here. This arm says nothing about MANTRA, which has no part in it.

| Arm | Source | What runs here |
| --- | --- | --- |
| A | Bräm et al., low-dimensional neural ODEs in Monolix and NONMEM ([doi](https://doi.org/10.1002/psp4.13265)) | The same network, with ReLU units, in MANTRA and in nlmixr2, beside a mechanistic model |
| B | Baaz et al., an encoder and neural ODE decoder ([doi](https://doi.org/10.1002/psp4.70280)) | The authors' own code, unmodified, with its metrics recomputed |

The arms are not compared with each other: they hide different records from different numbers of
subjects.

## Sources

[`sources.json`](sources.json) lists each file with its address, licence and SHA-256, what was read,
what is missing, and where the sources contradict themselves or each other. No file of either source
is kept in this repository. Three points shape the plan:

- **The held-out subjects of arm A are not published**, nor are the Monolix projects. Its numbers
  cannot be reproduced, only the method.
- **The initialization script and the model disagree** about the sign of the time units' biases. With
  the script's sign both time networks start switched off. The plan follows the article's text.
- **The paper tag of arm B does not reach a metric.** Its clinical script runs one split and ends in an
  error, so arm B runs the authors' later commit.

## Arm A's equations

The depot `A` (mg/kg) and concentration `C` (mg/L) follow four networks, each with one hidden layer
of five units, at dose `d` in mg/kg:

```text
dA/dt = -d f1(t) - f2(A)                       A(0) = d
dC/dt =  d f1(t) + f2(A) + f3(C) + d f4(t)     C(0) = 0
```

A network of a state has 16 parameters. A network of time has 15: its input weight is `-w^2` and it
has no output bias. That makes 62. A count of 64 would need an output bias on all four networks.

- **Activation.** The study fits the article's ReLU units. MANTRA refuses `relu` inside a declared
  network, so every weight is written out as a scalar and the units use the scalar `relu` operator,
  which declares a subgradient at the kink. The smoke page's fits predate this and use a smooth
  stand-in, `s softplus(z / s)`.
- **Random effects.** A random effect cannot sit in a network's weight slot, so the fitted package
  writes every weight out as a scalar, `W + ETA_W`.
- **Estimators.** All 62 effects are fitted under `GaussianVariationalBound` and by SAEM. `LaplaceContinuous`
  refuses more variances than subjects, and one evaluation of one subject with 62 effects takes about
  a minute. MANTRA's SAEM (`StochasticApproximationEm`) fits the same model on nlmixr2's schedule, so
  that comparison is of two programs under one algorithm. All three start at the same fit without
  random effects.

## Running it

```sh
python3 -I validation/scripts/neural_published_sources.py DIRECTORY   # fetch and check arm A's files
python3 validation/scripts/neural_published_baaz.py prepare --work DIRECTORY --theoph Theoph.csv
just neural-published-smoke                                         # checks and short fits
just neural-published                                               # arm A, ten splits
```

The full study's commands and their estimated durations are in `predeclared.json` under `commands`.
