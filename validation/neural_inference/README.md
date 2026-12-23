# Ways to fit a neural ODE with random effects (issues #55 and #177)

Joint Laplace is MANTRA's documented way to fit a neural ODE with random effects. This study asks
what the alternatives buy: alternating updates, importance EM, variational EM and an amortized
encoder. The plan, the gain rule and the budgets are in [`predeclared.json`](predeclared.json); the
full mode refuses to start until its status is `frozen`. The short runs that show every arm and
figure working are on [`README.smoke.md`](README.smoke.md).

## Result

<!-- result:start -->
<!-- result:end -->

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
```
