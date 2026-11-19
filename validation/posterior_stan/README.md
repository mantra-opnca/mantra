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
Run at `9da7fd9a`.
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
One-compartment IV bolus (`validation/posterior_sbc/fixtures/iv_bolus.model.json`), 8 subjects, the calibration study's replicates 0 to 19 (20 datasets) under its prior; Stan's model `validation/posterior_stan/fixtures/iv_bolus.stan`. Arms: MANTRA nuts: `nuts`, 4 chains of 1000 warm-up and 1000 kept transitions, target acceptance 0.8; MANTRA metropolis-gibbs: `metropolis-gibbs`, 4 chains of 1000 warm-up and 4000 kept transitions; Stan NUTS: CmdStan NUTS (`diag_e`), 4 chains of 1000 warm-up and 1000 kept transitions, target acceptance 0.8; MANTRA nuts at 0.95: `nuts`, 4 chains of 1000 warm-up and 1000 kept transitions, target acceptance 0.95; Stan NUTS at 0.95: CmdStan NUTS (`diag_e`), 4 chains of 1000 warm-up and 1000 kept transitions, target acceptance 0.95. CmdStan 2.36, cmdstanpy 1.2.5, NumPy 1.26.4, SciPy 1.13.1.
<!-- setup:end -->

## One density

<!-- density:start -->
| sampler whose draws are evaluated | draws | datasets | constant | largest deviation from it, relative | tolerance |
|---|---:|---:|---:|---:|---:|
| MANTRA nuts | 560 | 20 | -14.7030165313 | 3.8e-14 | 1e-09 |
| MANTRA metropolis-gibbs | 560 | 20 | -14.7030165313 | 5.0e-14 | 1e-09 |
<!-- density:end -->

## One posterior

<!-- agreement:start -->
Each cell: the largest, over the 20 datasets, of the difference from Stan in combined Monte Carlo standard errors. The bound is 4.35, a family-wise 0.01 over 720 comparisons.

- MANTRA nuts: 360 comparisons, root mean square z 1.00, 19 beyond |z| = 2 (16.4 expected if both sides sample the one posterior; at least 19 has binomial probability 0.29, the comparisons taken as independent, which the quantities of one dataset are not)
- MANTRA metropolis-gibbs: 360 comparisons, root mean square z 1.09, 25 beyond |z| = 2 (16.4 expected if both sides sample the one posterior; at least 25 has binomial probability 0.03, the comparisons taken as independent, which the quantities of one dataset are not)

| quantity | MANTRA nuts: largest absolute z of the mean | MANTRA nuts: largest absolute z of the SD | MANTRA metropolis-gibbs: largest absolute z of the mean | MANTRA metropolis-gibbs: largest absolute z of the SD |
|---|---:|---:|---:|---:|
| `log_CL` | 2.29 | 2.07 | 1.55 | 2.20 |
| `log_V` | 2.68 | 1.92 | 2.49 | 1.81 |
| `log_SIGMA_PROP` | 1.97 | 1.76 | 2.51 | 2.19 |
| `omega_0_0` | 2.47 | 2.50 | 2.76 | 2.14 |
| `omega_1_0` | 2.38 | 2.71 | 2.48 | 2.15 |
| `omega_1_1` | 1.58 | 2.38 | 1.90 | 2.50 |
| `omega_variance[ETA_CL]` | 2.60 | 2.53 | 2.95 | 2.85 |
| `omega_covariance[ETA_V,ETA_CL]` | 2.47 | 2.30 | 2.76 | 2.57 |
| `omega_variance[ETA_V]` | 1.98 | 1.73 | 1.73 | 2.14 |
<!-- agreement:end -->

## The samplers' behaviour

<!-- behaviour:start -->
| arm | datasets with a divergence after warm-up (divergences) | failed gradients after warm-up | median step size | median mean tree depth | transitions at the largest depth | median gradients per kept draw | median smallest ESS per 1000 gradients | median smallest ESS per second | median seconds | unqualified samples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MANTRA nuts | 8 (37) | 0 | 0.0345 | 6.65 | 5630 | 153 | 1.81 | 24 | 47.3 | 8 |
| MANTRA metropolis-gibbs | 0 (0) | 0 | - | - | - | - | - | 409 | 4.8 | 4 |
| Stan NUTS | 4 (29) | - | 0.0359 | 6.59 | 5909 | 143 | 1.90 | 130 | 8.6 | - |
| MANTRA nuts at 0.95 | 0 (0) | 0 | 0.0280 | 6.99 | 8986 | 191 | 1.47 | 18 | 62.4 | 1 |
| Stan NUTS at 0.95 | 1 (1) | - | 0.0293 | 6.84 | 9109 | 176 | 1.38 | 92 | 11.1 | - |
<!-- behaviour:end -->

By dataset:

<!-- divergences:start -->
| dataset | divergent at 0.8: MANTRA / Stan | divergent at 0.95: MANTRA / Stan | step size at 0.8: MANTRA / Stan | step size at 0.95: MANTRA / Stan | transitions at the largest depth at 0.8: MANTRA / Stan |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 / 0 | 0 / 0 | 0.0548 / 0.0573 | 0.0433 / 0.0498 | 0 / 0 |
| 1 | 7 / 0 | 0 / 0 | 0.0082 / 0.0077 | 0.0062 / 0.0057 | 557 / 860 |
| 2 | 0 / 0 | 0 / 0 | 0.0427 / 0.0440 | 0.0353 / 0.0357 | 0 / 0 |
| 3 | 0 / 0 | 0 / 0 | 0.0151 / 0.0141 | 0.0132 / 0.0123 | 0 / 13 |
| 4 | 0 / 0 | 0 / 0 | 0.0505 / 0.0475 | 0.0467 / 0.0411 | 0 / 0 |
| 5 | 0 / 0 | 0 / 0 | 0.0368 / 0.0379 | 0.0275 / 0.0328 | 0 / 0 |
| 6 | 0 / 0 | 0 / 0 | 0.0232 / 0.0255 | 0.0205 / 0.0205 | 0 / 0 |
| 7 | 2 / 0 | 0 / 0 | 0.0144 / 0.0145 | 0.0116 / 0.0133 | 32 / 33 |
| 8 | 0 / 0 | 0 / 0 | 0.0503 / 0.0480 | 0.0425 / 0.0405 | 0 / 0 |
| 9 | 0 / 0 | 0 / 0 | 0.0637 / 0.0663 | 0.0516 / 0.0507 | 0 / 0 |
| 10 | 1 / 0 | 0 / 0 | 0.0505 / 0.0492 | 0.0410 / 0.0353 | 0 / 0 |
| 11 | 1 / 13 | 0 / 0 | 0.0069 / 0.0077 | 0.0063 / 0.0060 | 1217 / 840 |
| 12 | 0 / 0 | 0 / 0 | 0.0606 / 0.0584 | 0.0476 / 0.0477 | 0 / 0 |
| 13 | 17 / 10 | 0 / 0 | 0.0083 / 0.0073 | 0.0060 / 0.0062 | 835 / 1189 |
| 14 | 1 / 4 | 0 / 0 | 0.0297 / 0.0286 | 0.0243 / 0.0232 | 0 / 0 |
| 15 | 4 / 2 | 0 / 1 | 0.0036 / 0.0037 | 0.0030 / 0.0031 | 2989 / 2974 |
| 16 | 0 / 0 | 0 / 0 | 0.0323 / 0.0341 | 0.0284 / 0.0290 | 0 / 0 |
| 17 | 0 / 0 | 0 / 0 | 0.0273 / 0.0288 | 0.0246 / 0.0216 | 0 / 0 |
| 18 | 0 / 0 | 0 / 0 | 0.0407 / 0.0377 | 0.0311 / 0.0296 | 0 / 0 |
| 19 | 4 / 0 | 0 / 0 | 0.0466 / 0.0438 | 0.0349 / 0.0298 | 0 / 0 |
<!-- divergences:end -->

## Reading

<!-- reading:start -->
- The density: at every draw evaluated, Stan's log density and MANTRA's potential add to the constant within 5e-14 of the log density, for both MANTRA targets, so the two programs sample one posterior.
- The posterior: every mean and standard deviation of both MANTRA samplers is within 2.95 combined MCSEs of Stan's (bound 4.35).
- Divergent transitions at target acceptance 0.8: MANTRA on 8 of 20 datasets, Stan on 4, both on 4 (11, 13, 14, 15).
- Divergent transitions at target acceptance 0.95: MANTRA on 0 of 20 datasets, Stan on 1, both on 0.
- Step size after warm-up, MANTRA over Stan, median over datasets: 1.01. Wall time per gradient, MANTRA nuts over Stan NUTS, median: 5.3 (issue #341).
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
