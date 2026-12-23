# Ways to fit a neural ODE with random effects (issues #55 and #177)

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
Not recorded yet: `just on-demand neural-frozen-mode` writes it.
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
```
