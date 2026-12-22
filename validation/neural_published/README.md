# Published neural ODE benchmark (issue #448)

Two published neural ODE analyses of the theophylline data, prepared and not yet run as a study.
**This page holds no result.** The plan, [`predeclared.json`](predeclared.json), is a draft until its
margins and failure limits are reviewed. Until its `status` is `frozen`, the full mode refuses to
start, so no held-out subject of arm A can be scored. The checks and short fits made so far are on
[`README.smoke.md`](README.smoke.md).

| Arm | Source | What runs here |
| --- | --- | --- |
| A | Bräm et al., low-dimensional neural ODEs in Monolix and NONMEM ([doi](https://doi.org/10.1002/psp4.13265)) | The same equations in MANTRA (a smooth form) and in nlmixr2 (the exact form), beside a mechanistic model |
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

- **Activation.** MANTRA refuses `relu` inside a declared network. The fitted form replaces it by
  `s softplus(z / s)`, a different and smooth function. MANTRA's scalar `relu` operator does exist and
  reproduces the exact form in simulation.
- **Random effects.** A random effect cannot sit in a network's weight slot, so the fitted package
  writes every weight out as a scalar, `W + ETA_W`.
- **Two routes to the random effects.** MANTRA refuses a `LaplaceContinuous` fit with more variances
  than subjects, and one evaluation of one subject with 62 effects takes about a minute. All 62 are fitted under `GaussianVariationalBound`, and
  eight of them, the other weights held, under `LaplaceContinuous`.

## Running it

```sh
python3 -I validation/scripts/neural_published_sources.py DIRECTORY   # fetch and check arm A's files
python3 validation/scripts/neural_published_baaz.py prepare --work DIRECTORY --theoph Theoph.csv
just neural-published-smoke                                         # checks and short fits
```

The full study's commands and their estimated durations are in `predeclared.json` under `commands`.
