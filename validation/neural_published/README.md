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

### Arm A again: a weak prior on the residual error, on ten new splits

Computed at `e09a25b6a5`. Splits 14 to 23, none scored before.

- **Neural ODE, MANTRA SAEM, prior on the residual SDs:** holds up by the declared rule.
- **Neural ODE, MANTRA SAEM:** holds up by the declared rule.

| Fit | Against | Evaluation | Median error ratio | Failures as worst | Fit lower | Within 1.25 |
|---|---:|---:|---:|---:|---:|---:|
| Neural ODE, MANTRA SAEM, prior on the residual SDs | Neural ODE, nlmixr2 SAEM | Typical prediction | 0.962 | 0.962 | 6 of 10 | yes |
| Neural ODE, MANTRA SAEM, prior on the residual SDs | Neural ODE, nlmixr2 SAEM | Forecast from early samples | 0.909 | 0.909 | 6 of 10 | yes |
| Neural ODE, MANTRA SAEM, prior on the residual SDs | Two-compartment model, MANTRA | Typical prediction | 1.13 | 1.13 | 4 of 10 | yes |
| Neural ODE, MANTRA SAEM, prior on the residual SDs | Two-compartment model, MANTRA | Forecast from early samples | 0.659 | 0.659 | 6 of 10 | yes |
| Neural ODE, MANTRA SAEM | Neural ODE, nlmixr2 SAEM | Typical prediction | 0.925 | 0.925 | 6 of 10 | yes |
| Neural ODE, MANTRA SAEM | Neural ODE, nlmixr2 SAEM | Forecast from early samples | 0.565 | 0.565 | 7 of 10 | yes |
| Neural ODE, MANTRA SAEM | Two-compartment model, MANTRA | Typical prediction | 1.03 | 1.03 | 5 of 10 | yes |
| Neural ODE, MANTRA SAEM | Two-compartment model, MANTRA | Forecast from early samples | 0.743 | 0.743 | 7 of 10 | yes |

Errors over the splits, in (mg/L)².

| Fit | Scored | Typical MSE, median | Typical MSE, worst | Forecast MSE, median | Forecast MSE, worst |
|---|---:|---:|---:|---:|---:|
| Neural ODE, MANTRA SAEM, prior on the residual SDs | 10 of 10 | 3.29 | 1.95e+113 | 0.593 | 2.75e+152 |
| Neural ODE, MANTRA SAEM | 10 of 10 | 3.18 | 26.6 | 0.355 | 1.33 |
| Neural ODE, nlmixr2 SAEM | 10 of 10 | 2.44 | 5.49 | 0.55 | 1.37 |
| Two-compartment model, MANTRA | 10 of 10 | 2.6 | 4.43 | 0.4 | 1.31 |

Failures, early stops and extreme errors:

- split 15, Neural ODE, MANTRA SAEM: forecast MSE above 50 (mg/L)² from the first 3 sample(s); the median over sample counts hides it.
- split 16, Neural ODE, MANTRA SAEM, prior on the residual SDs: forecast MSE above 50 (mg/L)² from the first 2, 3, 4, 5, 6, 7, 8, 9 sample(s); the median over sample counts hides it.
- split 16, Neural ODE, MANTRA SAEM, prior on the residual SDs: training MSE 6.9e+109 (mg/L)².
- split 17, Neural ODE, MANTRA SAEM: forecast MSE above 50 (mg/L)² from the first 2, 3, 4 sample(s); the median over sample counts hides it.
- split 19, Neural ODE, MANTRA SAEM: forecast MSE above 50 (mg/L)² from the first 2 sample(s); the median over sample counts hides it.
- split 19, Neural ODE, MANTRA SAEM, prior on the residual SDs: forecast MSE above 50 (mg/L)² from the first 2 sample(s); the median over sample counts hides it.
- split 20, Neural ODE, MANTRA SAEM, prior on the residual SDs: forecast MSE above 50 (mg/L)² from the first 3, 4, 5, 6, 7, 8, 9 sample(s); the median over sample counts hides it.

### Arm B: the EB-VAE's own code

Computed at `3516a271d1`. 100 splits, 0 failed.

| Metric | Article | Rerun | 95% interval over splits | Agrees | Rerun, 98 unseen splits | Agrees |
|---|---:|---:|---:|---:|---:|---:|
| Median absolute error (mg/L) | 0.42 | 0.508 | 0.456 to 0.548 | no | 0.505 | no |
| Mean squared error, trimmed 5% | 0.40 | 0.502 | 0.407 to 0.619 | no | 0.492 | yes |
| R squared, trimmed 5% | 0.88 | 0.847 | 0.817 to 0.873 | no | 0.850 | no |

By the declared rule a value agrees when the article's lies in the interval, or within 15% of the rerun's (0.03 for R squared). The interval redraws whole splits, so it covers the choice of held-out subjects and not a difference between two versions of the code.

![Arm B, observed against predicted](assets/arm_b_predictions.png)

### A conventional model on arm B's splits

**Added after arm B's result was known, with no rule attached.** The article compares its method with another neural ODE only. Computed at `b17fd5a233`. 0 of 100 splits failed.

| Model | Median absolute error (mg/L) | RMSE (mg/L) |
|---|---:|---:|
| Two-compartment model, MANTRA | 0.268 | 0.574 |
| EB-VAE, the authors' code | 0.508 | 0.846 |

The two-compartment model has the lower median error in 84 of 100 splits. The splits share twelve subjects, so they are not independent. The two-compartment model reads a held-out subject's earlier observations through its conditional mode, the EB-VAE through its encoder.

### Arm A: conditional Hessians, other starts and memory

**Added after arm A's result was known, with no rule attached.** Computed at `4cad6c5107`.

A fit's marginal approximations need each subject's conditional Hessian to be positive definite at its mode. The number is its smallest eigenvalue in the coordinates where the prior is the identity: 1 where the data say nothing, flagged by MANTRA's fitters below 0.3, no Laplace term at or below 0. It is computed here in NumPy at the recorded estimates, one row per split and training subject. The networks' units are ReLU, so the Hessian exists between their kinks.

| Fit | Subjects | Not evaluated | Mode search stopped short | Flagged | Not positive definite | Smallest | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neural ODE, MANTRA SAEM | 80 | 1 | 25 | 5 | 16 | -90.9 | 0.749 |
| Neural ODE, MANTRA variational EM | 72 | 1 | 0 | 1 | 8 | -4.86 | 0.906 |
| Neural ODE, nlmixr2 SAEM | 80 | 0 | 5 | 1 | 15 | -1.28e+03 | 0.965 |

![Conditional curvature and starts](assets/additions.png)

Three starting networks on each of the splits 0, 1, 2: arm A's own and two new draws of the starting weights, every algorithm's own seed unchanged.

| Fit | Split | Evaluation | Scored | Lowest MSE | Highest MSE | Highest over lowest |
|---|---:|---:|---:|---:|---:|---:|
| Neural ODE, MANTRA SAEM | 0 | Typical prediction | 3 of 3 | 1.34 | 1.64 | 1.22 |
| Neural ODE, MANTRA SAEM | 0 | Forecast from early samples | 3 of 3 | 0.184 | 0.214 | 1.16 |
| Neural ODE, MANTRA SAEM | 1 | Typical prediction | 3 of 3 | 3.67 | 4.55 | 1.24 |
| Neural ODE, MANTRA SAEM | 1 | Forecast from early samples | 3 of 3 | 0.414 | 0.642 | 1.55 |
| Neural ODE, MANTRA SAEM | 2 | Typical prediction | 3 of 3 | 1.37 | 5.11 | 3.73 |
| Neural ODE, MANTRA SAEM | 2 | Forecast from early samples | 3 of 3 | 0.269 | 2.63 | 9.79 |
| Neural ODE, MANTRA variational EM | 0 | Typical prediction | 3 of 3 | 1.42 | 1.97 | 1.39 |
| Neural ODE, MANTRA variational EM | 0 | Forecast from early samples | 3 of 3 | 0.477 | 1.68 | 3.52 |
| Neural ODE, MANTRA variational EM | 1 | Typical prediction | 3 of 3 | 3.36 | 4.25 | 1.26 |
| Neural ODE, MANTRA variational EM | 1 | Forecast from early samples | 3 of 3 | 0.933 | 2 | 2.15 |
| Neural ODE, MANTRA variational EM | 2 | Typical prediction | 3 of 3 | 1.55 | 2.22 | 1.43 |
| Neural ODE, MANTRA variational EM | 2 | Forecast from early samples | 3 of 3 | 0.212 | 0.873 | 4.12 |
| Neural ODE, nlmixr2 SAEM | 0 | Typical prediction | 3 of 3 | 1.34 | 1.63 | 1.21 |
| Neural ODE, nlmixr2 SAEM | 0 | Forecast from early samples | 3 of 3 | 0.301 | 0.434 | 1.44 |
| Neural ODE, nlmixr2 SAEM | 1 | Typical prediction | 3 of 3 | 3.8 | 4.09 | 1.07 |
| Neural ODE, nlmixr2 SAEM | 1 | Forecast from early samples | 3 of 3 | 0.472 | 1.84 | 3.9 |
| Neural ODE, nlmixr2 SAEM | 2 | Typical prediction | 3 of 3 | 1.53 | 3.13 | 2.04 |
| Neural ODE, nlmixr2 SAEM | 2 | Forecast from early samples | 3 of 3 | 0.384 | 1.09 | 2.83 |

Peak resident memory of one fit's process, over the same runs. nlmixr2's includes R and the compiling of its model.

| Fit | Measured | Median (MiB) | Largest (MiB) |
|---|---:|---:|---:|
| Neural ODE, MANTRA SAEM | 9 of 9 | 78.7 | 80.6 |
| Neural ODE, MANTRA variational EM | 9 of 9 | 112 | 121 |
| Neural ODE, nlmixr2 SAEM | 9 of 9 | 555 | 569 |
<!-- result:end -->

**Some training subjects have no Laplace term at these estimates, whichever tool made them.** The
Hessian is not positive definite for 16 of the 79 subjects evaluated from MANTRA's SAEM fits, 15 of 80
from nlmixr2's and 8 of 71 from the variational fits. In 9, 5 and none of those the mode search had
stopped short, so the point read is not a mode and says less. At least one such subject sits in 16 of
the 29 fits, whose Laplace or FOCE objective would then be undefined. That is one more reason why arm A
compares held-out predictions and never objectives. Two subjects' searches passed ten minutes of
processor time and count as not evaluated.

**The starting network matters, and most for forecasts.** On split 2, MANTRA's SAEM forecasts differ
tenfold between three starts; nlmixr2's differ up to fourfold (split 1) and the variational fits' up to
fourfold (split 2). A single start is no measure of this model's accuracy under any of the three. Three
starts on three splits show that the spread exists; they do not rank the tools.

**The residual prior is not a fix.** We added it because two of arm A's SAEM fits stopped early. On
ten new splits neither SAEM arm stopped early, both pass the rule, and the prior's errors are no lower
than the plain fit's. Its fit of split 16 is useless at the higher doses, which the medians hide. Every
training subject's own curve there follows its data, and the typical curve is sound at 4 and
4.5 mg/kg. At 5.5 mg/kg the typical concentration turns negative and runs away. Nothing in the
article's equations keeps an amount positive or bounds a ReLU network's output, so a typical curve can
fail where no subject's does. Look at typical curves over the whole dose range before using such a fit.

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

**nlmixr2's arm carries a defect since fixed.** nlmixr2est 7.0.2 samples the random effects of a `combined2`
model under the `combined1` error ([nlmixr2est #912](https://github.com/nlmixr2/nlmixr2est/issues/912), closed as
fixed after that release). That raises its proportional residual SD
([`saem_time`](../saem_time/README.md), "The proportional residual SD"). What it does to the held-out
errors above was not measured, and the arm was not refitted.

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
