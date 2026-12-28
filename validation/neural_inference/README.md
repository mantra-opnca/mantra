# Ways to fit a neural ODE with random effects (issues #55, #177 and #488)

Joint Laplace is MANTRA's documented way to fit a neural ODE with random effects. This study asks
what the alternatives buy: alternating updates, importance EM, variational EM and an amortized
encoder. The plan, the gain rule and the budgets are in [`predeclared.json`](predeclared.json); the
full mode refuses to start until its status is `frozen`. The short runs that show every arm and
figure working are on [`README.smoke.md`](README.smoke.md).

## Result

<!-- result:start -->
Computed at `5123a450a0`.

### A known elimination, learned by a network

A network of 33 weights, 6 data sets:

| Arm | Failed | Held-out -ln L above the truth's | Training -ln L above the truth's | Elimination rate, log RMSE | Inside the 90% interval (%) | New regimen, log RMSE | Variance, elimination | Variance, volume | CPU seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint Laplace, BFGS | 0/6 | 19.7 | -7.7 | 0.117 | 89.6 | 0.162 | 0.0909 | 0.0437 | 19 | 66 |
| Joint Laplace, BFGS, contracted adjoint | 0/6 | 19.7 | -7.7 | 0.117 | 89.6 | 0.162 | 0.0909 | 0.0437 | 12 | 62 |
| Joint Laplace, R-BFGS | 0/6 | 94.5 | 24.7 | 0.442 | 93.5 | 0.167 | 0.399 | 0.209 | 96 | 76 |
| Alternating Laplace, L-BFGS | 0/6 | 17.0 | -6.3 | 0.114 | 89.5 | 0.162 | 0.0914 | 0.0436 | 20 | 66 |
| Importance EM | 0/6 | 82.5 | 30.4 | 0.582 | 92.4 | 0.179 | 0.426 | 0.0475 | 578 | 59 |
| Variational EM, mean field | 0/6 | 21.1 | -5.2 | 0.116 | 88.4 | 0.162 | 0.0898 | 0.0574 | 151 | 60 |
| Variational EM, low rank | 0/6 | 18.2 | -6.6 | 0.111 | 89.4 | 0.162 | 0.0899 | 0.0438 | 213 | 60 |
| Variational EM, structured | 0/6 | 17.2 | -6.5 | 0.112 | 89.3 | 0.161 | 0.0893 | 0.0433 | 112 | 59 |
| Variational, joint natural gradient | 0/6 | 47.4 | 6.1 | 0.251 | 83.5 | 0.168 | 0.106 | 0.0443 | 175 | 59 |
| Amortized (EB-VAE) | 0/6 | 22.9 | 2.3 | 0.153 | 91.4 | 0.164 | 0.0992 | 0.0447 | 129 | 73 |
| Conventional model, linear elimination | 0/6 | 792.0 | 372.4 | 0.739 | 92.6 | 0.299 | 0.159 | 0.0395 | 0 | 36 |
| *The true model* |  | 0.0 | 0.0 | 0 | 90.4 | 0.162 | 0.09 | 0.04 |  |  |

By the plan's gain rule, against the cheaper gradient route of joint Laplace:

| Arm | Held-out -ln L above joint Laplace's | Matched | Coverage kept | CPU time ratio | Memory ratio | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Joint Laplace, R-BFGS | 72.7 | no | yes | 8.21 | 1.23 | no |
| Alternating Laplace, L-BFGS | 0.1 | yes | yes | 1.67 | 1.06 | no |
| Importance EM | 57.7 | no | yes | 49.3 | 0.956 | no |
| Variational EM, mean field | 1.3 | yes | yes | 12.9 | 0.959 | no |
| Variational EM, low rank | -2.2 | yes | yes | 18.2 | 0.961 | no |
| Variational EM, structured | -2.4 | yes | yes | 9.55 | 0.955 | no |
| Variational, joint natural gradient | 22.8 | no | no | 14.9 | 0.943 | no |
| Amortized (EB-VAE) | 2.9 | yes | yes | 11 | 1.18 | no |

A network of 337 weights, 4 data sets:

| Arm | Failed | Held-out -ln L above the truth's | Training -ln L above the truth's | Elimination rate, log RMSE | Inside the 90% interval (%) | New regimen, log RMSE | Variance, elimination | Variance, volume | CPU seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint Laplace, BFGS | 0/4 | 23.3 | -11.2 | 0.14 | 89.6 | 0.164 | 0.0835 | 0.0422 | 257 | 705 |
| Joint Laplace, BFGS, contracted adjoint | 0/4 | 23.3 | -11.2 | 0.14 | 89.6 | 0.164 | 0.0835 | 0.0422 | 97 | 224 |
| Alternating Laplace, L-BFGS | 0/4 | 22.8 | -8.3 | 0.125 | 89.9 | 0.161 | 0.0841 | 0.0425 | 273 | 713 |
| Variational EM, structured | 0/4 | 21.5 | -8.2 | 0.118 | 90.4 | 0.162 | 0.0881 | 0.0419 | 1035 | 229 |
| Amortized (EB-VAE) | 0/4 | 22.2 | -3.9 | 0.141 | 90.5 | 0.162 | 0.087 | 0.0446 | 394 | 201 |
| *The true model* |  | 0.0 | 0.0 | 0 | 90.8 | 0.162 | 0.09 | 0.04 |  |  |

By the plan's gain rule, against the cheaper gradient route of joint Laplace:

| Arm | Held-out -ln L above joint Laplace's | Matched | Coverage kept | CPU time ratio | Memory ratio | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Alternating Laplace, L-BFGS | -2.0 | yes | yes | 2.81 | 3.19 | no |
| Variational EM, structured | -2.3 | yes | yes | 10.7 | 1.02 | no |
| Amortized (EB-VAE) | -1.6 | yes | yes | 4.05 | 0.899 | no |

### Theophylline, by a latent neural ODE

| Arm | Failed | Training -ln L | Held-out -ln L | Held-out scores not qualified | Forecast RMSE (mg/L), conditional mode | Forecast RMSE (mg/L), encoder | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| EB-VAE (prior learned) | 0/6 | 125.6 | 50.3 | 0/6 | 0.818 | 1.16 | 71 |
| VAE (prior fixed) | 0/6 | 133.2 | 53.5 | 0/6 | 0.749 | 1.18 | 61 |
| Variational, no encoder | 0/6 | 269.1 | 80.5 | 1/6 | 0.695 | none | 55 |
| EB-VAE (prior learned), trained longer | 0/6 | 84.8 | 85.7 | 0/6 | 1.74 | 1.83 | 253 |
| VAE (prior fixed), trained longer | 0/6 | 78.0 | 98.2 | 0/6 | 1.64 | 1.74 | 248 |
| Variational, no encoder, trained longer | 0/6 | 102.8 | 44.8 | 0/6 | 0.643 | none | 297 |
| Two-compartment model | 0/6 | 129.3 | 40.7 | 0/6 | 0.294 | none | 2 |
| EB-VAE, no pretraining | 0/2 | none | 68.3 | 0/2 | 1.83 | 0.817 | 67 |
| EB-VAE, no warm-up | 0/2 | 127.4 | 47.5 | 0/2 | 0.566 | 1.07 | 81 |
| EB-VAE, inputs not normalized | 0/2 | 136.7 | 49.4 | 0/2 | 0.569 | 2.06 | 76 |
| *The EB-VAE's authors' own program, same splits* |  |  |  |  |  | 0.684 |  |

### Figures

![Held-out score and error of the learned elimination rate against CPU time](assets/accuracy_against_cost.png)

Down and to the left is better.

![The learned elimination rate against the truth, one panel for each arm](assets/learned_elimination.png)

![Observed against predicted: the last three observations of each held-out subject](assets/forecasts.png)

![The fitted population of the first split against the data](assets/fitted_populations.png)

The bands are at the median dose; the subjects' doses differ.

### Arms that failed

No arm failed.
<!-- result:end -->

## Conclusion

**Joint Laplace stays the documented way to fit a neural ODE with random effects. No alternative
met the plan's gain rule**, at 33 weights or at 337.

- **Same answer, more work.** Alternating updates, variational EM in its three posterior families and
  the amortized encoder predict new subjects about as well as joint Laplace and learn the elimination
  rate about as well. Against joint Laplace with the contracted adjoint (#455) the cheapest of them
  takes 1.7 times the processor time at 33 weights and 2.8 times at 337; variational EM takes about
  ten times.
- **The contracted adjoint is the gain at 337 weights.** It gives joint Laplace's fit for about 40% of
  the forward route's processor time and a third of its memory.
- **Three arms did not match at their budgets**: R-BFGS, importance EM (8 iterations) and the joint
  natural gradient. That is no verdict on where they would end with more work.
- **Every network fit stopped on its budget**, joint Laplace included (100 iterations). The comparison
  is between budgets, not between optima. The conventional model is the only arm that converged.

On theophylline, with nine subjects to learn from:

- **The two-compartment model is better than every neural arm**, on new subjects and on forecasts, for
  a fraction of the time.
- **Training length decides the encoder arms' result.** Trained five times longer, both fit their nine
  subjects better and new subjects worse. The arm with no encoder is the opposite: it is far from
  fitted at the short length (the flat population below) and is the best neural arm at the long one.
  A normal prior on the weights was on in every one of these arms.
- **The authors' own program forecasts better than this encoder does**: 0.684 mg/L against 1.16. The
  encoder here is smaller and its activation smooth. Which difference matters was not tested.
- The ablations ran on two splits and only describe.

When to use which: joint Laplace with the contracted adjoint for a network inside an ODE with a few
random effects; variational EM where a posterior per subject is wanted; the encoder only where new
subjects must be scored without a fit, with its training length chosen on held-out subjects.

A separate one-core job overlapped about seven minutes of the run. Costs are processor time, which that
affects little, and the nearest arm is a factor of three from the gain rule's limit on it.

## Frozen modes: what holding the conditional modes leaves out (issue #177, track A)

The Laplace objective reads each subject at its own conditional mode, and the mode moves with the
parameters. For one subject, with $U$ the negative log joint density and $H$ its Hessian in $\eta$,

$$
J=U(\hat\eta(\theta);\theta)+\tfrac12\log\det H(\hat\eta(\theta);\theta)-\tfrac q2\log 2\pi,
\qquad
\frac{dJ}{d\theta}=\underbrace{\partial_\theta U+\tfrac12\,\partial_\theta\log\det H}_{\text{frozen}}
+\underbrace{\tfrac12\,\partial_\eta\log\det H\cdot\frac{d\hat\eta}{d\theta}}_{\text{omitted}} .
$$

$U$ is stationary in $\eta$ at the mode, so the mode's movement drops out of the first term. It does not
drop out of the log determinant. A gradient taken with the modes held lacks the omitted term. The term
is zero only where the curvature does not depend on $\eta$, as in a model linear in $\eta$ with a
constant residual variance: there $H$ is a function of $\theta$ alone.

This section measures that term on the two network fixtures, on the ODE network with half its samples,
and on a conventional model fitted to the covariate network's data. The limits below which it would be
called negligible, the arms and the budgets are in
[`predeclared_frozen_mode.json`](predeclared_frozen_mode.json). Parameters are on their own chart:
logarithms, the weights as they are, and Omega's log-Cholesky coordinates.

<!-- frozen-mode:start -->
Computed at `60dc1f7ab6`.

The definition, checked:

| Check | Limit | Found | Inside |
|---|---:|---:|---|
| linear model: exact gradient against the closed form | 1e-07 | 1.4e-14 | yes |
| linear model: omitted term against the closed form | 1e-07 | 2.8e-17 | yes |
| linear model: objective against the closed form | 1e-07 | 7.1e-15 | yes |
| linear model: the omitted term itself | 1e-08 | 9.1e-16 | yes |
| exponential model: exact gradient against the closed form | 1e-07 | 8.6e-11 | yes |
| exponential model: omitted term against the closed form | 1e-07 | 3.3e-13 | yes |
| exponential model: objective against the closed form | 1e-07 | 9.1e-12 | yes |
| network and conventional models: frozen + omitted against the production gradient | 1e-07 | 1.1e-08 | yes |
| the same: the objective read at the modes against the production objective | 1e-07 | 2.8e-14 | yes |
| the same: the gradient and omission a fit steps on against these | 1e-07 | 6.5e-10 | yes |
| the same: production gradient against differences of the objective, modes solved again | 0.0001 | 4e-07 | yes |
| the same: frozen gradient against differences of the objective, modes held | 0.0001 | 1.4e-05 | yes |

The gradient, by block. Limits: relative error 0.05, cosine 0.998, omitted term over the score's standard deviation 0.1. The exact gradient goes to zero at an optimum, so at the fitted point only the last is read.

| Case | Point | Block | Size of exact gradient | Size of omitted term | Relative error | Cosine | Omitted / score SD | The same, whitened mode held | Inside the limits |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Covariate network | Package values | Network weights | 25.3 | 56.8 | 2.25 | 0.8964 | 2.4 |  | no |
| Covariate network | Package values | Structural fixed effects | 31.8 | 80.7 | 2.54 | -0.4685 | 2.8 |  | no |
| Covariate network | Package values | Residual scales | 10.9 | 2.49 | 0.23 | 0.9763 | 0.22 |  | no |
| Covariate network | Package values | Omega | 31.4 | 4.59 | 0.146 | 0.994 | 0.15 | 0.58 | no |
| Covariate network | Start | Network weights | 47.2 | 40.5 | 0.858 | 0.9305 | 1.9 |  | no |
| Covariate network | Start | Structural fixed effects | 36.6 | 78.8 | 2.15 | 0.7457 | 3.5 |  | no |
| Covariate network | Start | Residual scales | 33.9 | 4.65 | 0.137 | 0.9979 | 0.46 |  | no |
| Covariate network | Start | Omega | 27.9 | 2.69 | 0.0964 | 0.9954 | 0.1 | 1.1 | no |
| Covariate network | Fitted | Network weights | 30.4 | 790 |  |  | 2 |  | no |
| Covariate network | Fitted | Structural fixed effects | 1.68 | 82.6 |  |  | 3.2 |  | no |
| Covariate network | Fitted | Residual scales | 0.0234 | 3.01 |  |  | 0.24 |  | no |
| Covariate network | Fitted | Omega | 0.317 | 1.82 |  |  | 0.085 | 0.61 | yes |
| Network in the ODE | Package values | Network weights | 114 | 3.25 | 0.0284 | 0.9999 | 0.054 |  | yes |
| Network in the ODE | Package values | Structural fixed effects | 451 | 19.7 | 0.0436 | 0.9993 | 0.097 |  | yes |
| Network in the ODE | Package values | Residual scales | 5.52 | 0.0779 | 0.0141 | 1 | 0.0053 |  | yes |
| Network in the ODE | Package values | Omega | 10.3 | 0.0843 | 0.00818 | 1 | 0.0043 | 0.62 | yes |
| Network in the ODE | Start | Network weights | 90.4 | 2.43 | 0.0269 | 0.9999 | 0.072 |  | yes |
| Network in the ODE | Start | Structural fixed effects | 418 | 19.5 | 0.0466 | 0.9992 | 0.13 |  | no |
| Network in the ODE | Start | Residual scales | 20.8 | 0.0392 | 0.00189 | 1 | 0.0035 |  | yes |
| Network in the ODE | Start | Omega | 15.5 | 0.048 | 0.00309 | 1 | 0.0039 | 0.62 | yes |
| Network in the ODE | Fitted | Network weights | 6.98 | 3.5 |  |  | 0.032 |  | yes |
| Network in the ODE | Fitted | Structural fixed effects | 11.2 | 15 |  |  | 0.082 |  | yes |
| Network in the ODE | Fitted | Residual scales | 0.0981 | 0.0567 |  |  | 0.0041 |  | yes |
| Network in the ODE | Fitted | Omega | 0.197 | 0.0573 |  |  | 0.0043 | 0.46 | yes |
| Network in the ODE, 4 of 8 samples | Package values | Network weights | 51.6 | 3.28 | 0.0636 | 0.9997 | 0.094 |  | no |
| Network in the ODE, 4 of 8 samples | Package values | Structural fixed effects | 213 | 27.2 | 0.128 | 0.9926 | 0.18 |  | no |
| Network in the ODE, 4 of 8 samples | Package values | Residual scales | 1.89 | 0.0945 | 0.0501 | 1 | 0.012 |  | no |
| Network in the ODE, 4 of 8 samples | Package values | Omega | 9.01 | 0.12 | 0.0133 | 0.9999 | 0.0063 | 0.8 | yes |
| Network in the ODE, 4 of 8 samples | Start | Network weights | 28.5 | 2.32 | 0.0812 | 0.9997 | 0.16 |  | no |
| Network in the ODE, 4 of 8 samples | Start | Structural fixed effects | 176 | 27.4 | 0.156 | 0.9898 | 0.29 |  | no |
| Network in the ODE, 4 of 8 samples | Start | Residual scales | 6.94 | 0.0314 | 0.00452 | 1 | 0.0052 |  | yes |
| Network in the ODE, 4 of 8 samples | Start | Omega | 15 | 0.0756 | 0.00504 | 1 | 0.0063 | 0.79 | yes |
| Network in the ODE, 4 of 8 samples | Fitted | Network weights | 3.22 | 7.89 |  |  | 0.096 |  | yes |
| Network in the ODE, 4 of 8 samples | Fitted | Structural fixed effects | 1.59 | 24.8 |  |  | 0.12 |  | no |
| Network in the ODE, 4 of 8 samples | Fitted | Residual scales | 0.0166 | 0.0643 |  |  | 0.0078 |  | yes |
| Network in the ODE, 4 of 8 samples | Fitted | Omega | 0.0585 | 0.0663 |  |  | 0.0052 | 0.54 | yes |
| Conventional model | Package values | Structural fixed effects | 63 | 78.8 | 1.25 | 0.6153 | 1.8 |  | no |
| Conventional model | Package values | Residual scales | 11.8 | 3.41 | 0.29 | 0.9746 | 0.3 |  | no |
| Conventional model | Package values | Omega | 115 | 7.14 | 0.0622 | 0.9986 | 0.11 | 0.51 | no |
| Conventional model | Start | Structural fixed effects | 75.8 | 77.8 | 1.03 | 0.875 | 2.7 |  | no |
| Conventional model | Start | Residual scales | 31.2 | 5.45 | 0.175 | 0.9965 | 0.57 |  | no |
| Conventional model | Start | Omega | 80.1 | 4.59 | 0.0572 | 0.9984 | 0.11 | 1.7 | no |
| Conventional model | Fitted | Structural fixed effects | 2.17e-05 | 86.6 |  |  | 4.8 |  | no |
| Conventional model | Fitted | Residual scales | 1.8e-05 | 3.3 |  |  | 0.27 |  | no |
| Conventional model | Fitted | Omega | 2.16e-05 | 2.78 |  |  | 0.12 | 1.2 | no |

The fits. Limits: 0.1 units of J (-ln L) and 5% of any standard deviation. The exact rows give J itself.

| Case | Gradient | Line search: J above exact's | Exact gradient there | Largest SD ratio | Fixed schedule: J above exact's | Exact gradient there | Largest SD ratio | Line search's stop and iterations | Inside the limits |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Covariate network | Exact | 35.16 | 30.4 |  | 35.14 | 0.37 |  | MaxIterations, 200 |  |
| Covariate network | Weights frozen | +23.5 | 52.5 | 2.22 | +175 | 506 | 4.95 | NoStep, 4 | no |
| Covariate network | Omega frozen | +1.14 | 3.69 | 1.06 | +0.0259 | 1.81 | 0.972 | NoStep, 56 | no |
| Covariate network | All frozen | +32.7 | 79.7 | 1.77 | +508 | 978 | 7.6 | NoStep, 4 | no |
| Network in the ODE | Exact | 176.40 | 13.2 |  | 176.32 | 0.414 |  | MaxIterations, 200 |  |
| Network in the ODE | Weights frozen | +3.81 | 7.64 | 1.31 | +0.00706 | 3.17 | 1.01 | NoStep, 76 | no |
| Network in the ODE | Omega frozen | -0.0811 | 1.48 | 1.01 | +5.58e-05 | 0.418 | 0.998 | MaxIterations, 200 | yes |
| Network in the ODE | All frozen | +14.8 | 34.8 | 2.37 | +1.46 | 15.4 | 1.09 | NoStep, 22 | no |
| Network in the ODE, 4 of 8 samples | Exact | 119.59 | 3.6 |  | 119.57 | 0.113 |  | MaxIterations, 200 |  |
| Network in the ODE, 4 of 8 samples | Weights frozen | +0.878 | 4.12 | 0.918 | +0.119 | 6.13 | 0.935 | NoStep, 93 | no |
| Network in the ODE, 4 of 8 samples | Omega frozen | -0.00489 | 3.15 | 1 | +5.22e-05 | 0.131 | 0.998 | MaxIterations, 200 | yes |
| Network in the ODE, 4 of 8 samples | All frozen | +12.2 | 32.6 | 1.3 | +2.77 | 26.4 | 1.19 | NoStep, 28 | no |
| Conventional model | Exact | 58.02 | 3.56e-05 |  | 58.02 | 6.46e-08 |  | ObjectivePlateau, 17 |  |
| Conventional model | Omega frozen | +0.0492 | 2.81 | 0.969 | +0.0512 | 2.82 | 0.966 | NoStep, 11 | yes |
| Conventional model | All frozen | +25 | 53.4 | 1.58 | +45.3 | 11.2 | 3.87 | NoStep, 3 | no |

No arm failed.

![The omitted term by block and case, and what each frozen fit loses](assets/frozen_mode.png)
<!-- frozen-mode:end -->

### Reading it

- **Where the term comes from.** A parameter that enters as $\theta_k e^{\eta_k}$ moves the curvature
  through the product alone. When $\log\theta_k$ rises, the mode falls to meet it, and the curvature
  hardly changes. The frozen gradient sees the parameter's half of that and not the mode's, once for
  every subject, so more subjects do not make it smaller against the score.
- **What decides its size** is how strongly the curvature depends on $\eta$. A proportional error makes it
  depend strongly; a constant error with many samples a subject makes it depend little.
- **Omega has two frozen gradients.** The study holds $\hat\eta$. The production adjoint's own `stop`
  part holds the whitened mode, which moves $\hat\eta$ with Omega; its column is given beside the other,
  and the two are not interchangeable. The other blocks are the same under both.
- **The fitted point is where the exact gradient's line search ended**, at its tolerance or at its
  budget. The table's stop column says which. Where it is the budget, a frozen fit can end slightly
  below it, and a negative difference there is not an advantage of freezing.
- **The fixed schedule** starts every arm at that point and lets it walk to where its own gradient
  leads. It is a budget of steps, not a converged fit.

No MANTRA estimator uses a frozen gradient, and this study adds no option for one. The same term on a
conventional oral model is in [`../adjoint_laplace`](../adjoint_laplace/README.md).

## What an encoder reads, and what a frozen read is worth (issue #488)

An amortized encoder reads a subject's records and gives its posterior in one pass. It can read them raw,
against the typical prediction, standardized by the record's own law there, or whitened by the first-order
marginal law. One encoder per input is trained on the same simulated subjects, seed and budget, and then
read frozen on new subjects of the same design and of a simulated shifted one. Each posterior is compared
with an exact one, by importance sampling in NumPy with closed-form predictions.

The question, the rules and the budgets are in [`predeclared_parallax.json`](predeclared_parallax.json).

<!-- parallax:start -->
<!-- parallax:end -->

Not claimed:

- **No reproduction of Parallax.** Its network, training curriculum and batch-normalized feature are not
  rebuilt, and the comparison with a conditional RealNVP posterior was not run.
- **Nothing about veliparib.** The article's unseen studies are proprietary and unavailable here.
- **No external validation.** The shifted cohorts are simulated, and theophylline is split within one study.

## What is compared

- **A known elimination.** Thirty subjects are simulated from a one-compartment model whose
  elimination rate depends on the amount and on renal function. A network of 33 or 337 weights learns
  that rate inside the ODE, beside two random effects. Sixty new subjects score the fit.
- **Theophylline.** A latent neural ODE of two states is fitted to nine subjects and predicts the last
  three observations of three others, on splits of the EB-VAE article (Baaz et al.). There is no known
  truth, so the arms are described and a two-compartment model stands beside them.

Bounds and Laplace values are never ranked against each other. Each arm's last point is scored by the
same importance-sampling evaluation of the marginal likelihood, on another integrator than the fit's.

## Running it

```sh
just neural-inference-smoke           # every arm for a few steps
just on-demand neural-inference       # the study
just neural-frozen-mode-smoke         # the frozen-mode ablation, a few steps of each fit
just on-demand neural-frozen-mode     # the frozen-mode ablation
just neural-parallax-smoke            # the encoder inputs, a few steps of each fit
just on-demand neural-parallax        # the encoder inputs
```
