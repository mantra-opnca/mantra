# MANTRA's posterior samplers against Stan (issue #304)

Stan's NUTS is the reference implementation of the algorithm MANTRA's `nuts` follows (Hoffman and
Gelman 2014; Betancourt 2017). This layer hands Stan a hand-written model of the posterior MANTRA
samples and asks three questions:
- Is it one density?
- Do the two programs report one posterior?
- Do their samplers behave alike on it?

The last question is asked because MANTRA's `nuts` diverged after warm-up in 294 of the calibration
study's 1000 replicates (`validation/posterior_sbc/`) while staying calibrated. If Stan diverges on
the same data, the divergences belong to the posterior's geometry, not to MANTRA's implementation.

It is on demand: Stan is not part of the repository's environment. No compatibility with Stan is
claimed.

<!-- provenance:start -->
<!-- provenance:end -->

## Preregistration

Fixed before the first run:

- **Data.** The calibration study's first twenty replicates (`posterior_sbc.generate`, replicates 0
  to 19: NumPy and SciPy, the parameters drawn from the prior, then the data), its one-compartment IV
  bolus model and its prior (`mode` reading of the inverse-Wishart).
- **Stan's model.** [`fixtures/iv_bolus.stan`](fixtures/iv_bolus.stan), written by hand on MANTRA's
  chart and in its non-centred state:
  - `log CL`, `log V`, `log sigma`;
  - Omega's log-Cholesky coordinates;
  - `w_i ~ N(0, I)` with `eta_i = L w_i`;
  - the inverse-Wishart's Jacobian on the chart.
  Every constant is kept.
- **Arms.** Each runs 4 chains of 1000 warm-up transitions:
  - MANTRA `nuts` and Stan's NUTS: 1000 kept transitions each, at the shared default target
    acceptance 0.8 and again at 0.95;
  - MANTRA `metropolis-gibbs`: 4000 kept transitions.
  MANTRA runs at the calibration study's seeds (`10000 + r`), so its default `nuts` arm repeats that
  study's sample of each dataset. Each Stan chain starts at its own draw from the prior, as MANTRA's
  `start: prior` does.
- **Density.** At every 160th kept `nuts` draw and every 640th `metropolis-gibbs` draw of each
  chain, Stan's log density is evaluated (`log_prob`, 18 significant figures) at MANTRA's point,
  with `w = L^-1 eta`.
  - Stan's log density plus MANTRA's potential must equal `-N q ln(2 pi) / 2`, the normal constant
    MANTRA leaves out of the latent term.
  - For `metropolis-gibbs`'s centred state, the sum first loses `N ln |L|`, the change of variables
    from `w` to `eta`.
  - Criterion: within `1e-9` of `max(1, |log density|)` at every point.
- **Posterior.** Nine quantities: the six chart coordinates and Omega's three cells. For each, the
  posterior mean and standard deviation of `nuts` (0.8) and of `metropolis-gibbs` are differenced
  against Stan's (0.8).
  - Each difference is divided by the two Monte Carlo standard errors combined.
  - Every arm's errors come from one NumPy estimator that belongs to neither program. The mean's
    error uses Geyer's initial monotone multi-chain ESS (Vehtari et al. 2021, without rank
    normalization); the standard deviation's uses the delta method on the second central moment
    with its own ESS.
  - Criterion: every difference within the bound that gives a family-wise 0.01 over the
    `20 x 9 x 2 x 2 = 720` comparisons (Bonferroni, 4.34).
  - A comparison is never dropped, whatever either side's diagnostics say.
- **Behaviour.** Reported, never gated. Per dataset and arm:
  - divergent transitions after warm-up;
  - step size;
  - mean tree depth and transitions at the largest depth;
  - gradients;
  - the smallest ESS per 1000 gradients and per second;
  - wall time.
- **Failures.** A failed fit on either side fails the study and is named.

## What differs between the two programs

- **Failed gradients.** MANTRA counts a numerically failed gradient (a non-finite potential inside a
  trajectory) apart from a divergence. Stan counts both as divergent. The divergence comparisons
  below add MANTRA's two counts.
- **Starting points.** Both start each chain at a prior draw, but the draws differ. Stan's default
  start (uniform on (-2, 2) on the unconstrained scale) was not used: in a trial on dataset 0, two
  of its four chains stayed far from the posterior through warm-up, one with 130 divergences.
- **Random numbers.** Each side has its own random number generator and seeds, so the comparison
  is between samples, never between draws.
- **Timing.** Each fit runs its chains one after another on one thread. Four MANTRA fits, and then
  four Stan fits, run at once.
- **Shared settings.** Adaptation is the same schedule on both sides:
  - dual averaging with `gamma` 0.05, `t0` 10 and `kappa` 0.75;
  - windowed diagonal metric with buffers 75, 25 and 50;
  - maximum tree depth 10;
  - divergence at an energy error of 1000.

## Setup

<!-- setup:start -->
<!-- setup:end -->

## One density

<!-- density:start -->
<!-- density:end -->

## One posterior

<!-- agreement:start -->
<!-- agreement:end -->

## The samplers' behaviour

<!-- behaviour:start -->
<!-- behaviour:end -->

By dataset:

<!-- divergences:start -->
<!-- divergences:end -->

## Reading

<!-- reading:start -->
<!-- reading:end -->

## Figures

Every draw where the density was evaluated: its deviation from the constant.

![Density identity](assets/density.png)

Each posterior mean and standard deviation against Stan's, in combined MCSEs, beside the
distribution they would have if both sides sampled one posterior.

![Posterior agreement](assets/agreement.png)

MANTRA's NUTS against Stan's on each dataset: divergences, step size and ESS per gradient.

![Sampler behaviour](assets/behaviour.png)

## Reproducing

```sh
just on-demand posterior-stan    # this page; needs cmdstanpy and CmdStan in MANTRA_STAN_ENV
```

The Stan environment is its own virtual environment (default `~/.mantra-envs/stan`), with cmdstanpy
and CmdStan installed under `cmdstan/`. It is never the repository's `.venv`.

<!-- evidence-tier: full -->
