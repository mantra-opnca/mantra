# SAEM, importance sampling and the Louis information (issue #54)

Three opt-in reference pathways for single-level plans (`docs/saem.md`), none of which uses a
Laplace approximation:

- the **SAEM reference stage** (optimizer `saem`, objective `StochasticApproximationEm`), a
  stochastic-approximation EM whose E-step is Metropolis-Hastings chains on each subject's
  conditional distribution and whose M-step is the shared one the iterative two-stage stage uses
  (`mantra-fit`'s `expectation_maximization/`), unchanged;
- the **importance-sampling evaluation** (optimizer `importance-sampling`, objective
  `ImportanceSamplingContinuous`), a Monte Carlo estimate of the exact marginal likelihood at a
  point, which moves no parameter: what follows a SAEM stage in a pipeline, since SAEM computes
  no marginal likelihood;
- the **Louis information** (`mantra information --kind complete_data_louis`, and the opt-in
  uncertainty metric `complete_data_louis_information`), the observed information of the exact
  marginal likelihood by Louis' identity over the same chains.

None is exact: all are Monte Carlo estimates that carry their seed, their counts and their Monte
Carlo error, and none is the production estimator. No compatibility with another tool's SAEM,
importance sampling or information matrix is claimed.

`just saem` (run by `just validation`) writes `reports/evidence.json` from the release example
`saem_evidence` and the figure below, and `reports/records.json` (section 7, issue #355) from
`saem_records_evidence`; the tables are rendered from the reports by `render_saem.py`, which fails
when a bound stated here no longer holds.

![Six panels: the sampler's draws against the exact conditional density; the SAEM trace against the exact estimate; the SAEM and Laplace estimates against the quadrature fit on the nonlinear model; the Louis information with and without the latent centering; Louis and Laplace information against the quadrature Hessian on skewed data; importance-sampling and Laplace subject terms against the quadrature's](assets/saem.png)

Thread counts are runtime policy and change no bit of any of the three: sections 2, 4 and 5 each
compare a whole result's bytes at 1, 2, 4 and 8 threads, and
`just stochastic-invariance-smoke` (`crates/mantra-fit/tests/stochastic_parallel_invariance.rs`,
0.4 s, in `just check`) holds the same at 1, 2 and 8 threads with a failed subject, failed
proposals and failed draws in its fixtures. It is the target a CI job would run. A sampler whose
streams are seeded from the order subjects arrive in fails four of its six tests.

## 1. The sampler draws from the conditional distribution

On a linear-Gaussian model (`y = A_i + B_i t + e`, a dense Omega over the two effects) each
subject's conditional distribution is Gaussian in closed form (`mantra-reference`'s `em.rs`).
Four chains per subject, started at the prior mean, adapt their random-walk scales for 200 sweeps
and are then frozen for 1000 kept sweeps. The mean error is in units of the chains' own
batch-means standard error; the covariance error is against `sqrt(V_aa V_bb)`. The bounds the
renderer holds: a mean within 5 standard errors, a covariance entry within 0.1, split R-hat below
1.05.

<!-- sampler:start -->
| subject | mean error (standard errors) | covariance error (scaled) | split R-hat | effective sample size | acceptance: prior / walk / coordinate |
|---|---:|---:|---:|---:|---|
| `s000` | 0.84 | 0.041 | 1.005 | 931 | 0.06 / 0.39 / 0.40 |
| `s001` | 2.00 | 0.019 | 1.001 | 1643 | 0.04 / 0.43 / 0.39 |
| `s002` | 1.05 | 0.022 | 1.005 | 839 | 0.00 / 0.40 / 0.36 |
| `s003` | 1.42 | 0.019 | 1.002 | 1041 | 0.04 / 0.38 / 0.38 |
<!-- sampler:end -->

`crates/mantra-engine/tests/conditional_sampler.rs` holds the same comparison and fails when the
prior is dropped from the random walk's acceptance ratio (the mean is then 5 standard errors out).
The prior-independence kernel is accepted rarely here because these subjects' records are far more
informative than the prior; it is the kernel that can move a chain between separated modes, and it
is kept for that.

## 2. The stage reaches the exact maximum-likelihood estimate

On the same model with 40 subjects, the reference EM run to its fixed point is the exact
maximum-likelihood estimate. The stage runs 40 burn-in and 60 averaging iterations with two chains
per subject at the default step exponent (0.7), the surrogate retaining the whole averaging phase. The difference is the largest over
the coordinates: a mean in its effect's standard deviations, an Omega cell against
`sqrt(w_ii w_jj)`, the residual variance relative. The exact estimate's own standard errors are an
order of magnitude larger than the bound the renderer holds (0.03).

<!-- saem_seeds:start -->
| case | stop | largest difference from the exact estimate | Newton decrement of the averaged score |
|---|---|---:|---:|
| seed 1 | `schedule_complete` | 0.0163 | 2.4e-02 |
| seed 2 | `stationary` | 0.0091 | 8.3e-03 |
| seed 3 | `stationary` | 0.0224 | 2.1e-03 |
<!-- saem_seeds:end -->

The Newton decrement is the stage's own stationarity statistic: `0.5 g' I^-1 g` of the averaged
complete-data score in the averaged information, against a tolerance of `1e-2` nats. A completed
schedule is a budget; only `stationary` is convergence.

The same data under other schedules. Each row changes one rule of the schedule above:

<!-- saem_variants:start -->
| case | stop | largest difference from the exact estimate | Newton decrement of the averaged score |
|---|---|---:|---:|
| burn-in of 10 iterations | `schedule_complete` | 0.0232 | 3.1e-02 |
| step exponent 1 (a step of 1/k) | `stationary` | 0.0147 | 7.6e-03 |
| one chain per subject | `schedule_complete` | 0.0478 | 2.5e-02 |
| surrogate retains 10 iterations | `schedule_complete` | 0.0192 | 1.3e-02 |
<!-- saem_variants:end -->

The retention cap is a cost bound with a price. The surrogate (here it moves only the residual
scale) is then a moving average over the retained iterations and its parameter keeps their Monte
Carlo noise; the closed-form part of the M-step averages over the whole phase either way.

`crates/mantra-fit/tests/saem.rs` also holds production's running statistics (moments of the
whitened random effects, re-centred after every M-step and re-based before every blend) to the
textbook recursion on statistics of the individual parameters
(`mantra-reference`'s `reference_saem_step`) from the same draws, to `1e-10` at every iterate.

### The stage is the same at every thread count

A whole stage result (estimates, the trace of every iteration, acceptance counts, adapted scales,
the latent seed) serialized at each thread count:

<!-- saem_threads:start -->
| threads | identical to one thread, byte for byte |
|---:|---|
| 2 | yes |
| 4 | yes |
| 8 | yes |
<!-- saem_threads:end -->

## 3. The stage against Laplace and adaptive Gauss-Hermite fits

A nonlinear model (a parent-metabolite chain on the matrix-exponential kernel, exponential random
effects on two rate constants, two endpoints, sparse simulated data), fitted from a start with
every structural parameter 25% high by `rtr` under `LaplaceContinuous`, by `rtr` under adaptive
Gauss-Hermite quadrature with 7 nodes per dimension, and by the SAEM stage over three seeds and
two step exponents. The two marginal fits agree to a tenth of a standard error, so the quadrature
fit stands for the maximum-likelihood estimate. Distances are in units of the Laplace fit's own
standard errors (the inverse of its exact observed Hessian), root mean square over the
coordinates. The renderer holds every run within 0.35.

<!-- saem_nonlinear:start -->
**parent-metabolite chain, two effects, two endpoints, 24 subjects** (24 subjects; 40 burn-in and 60 averaging iterations, 2 chains per subject).

| seed | step exponent | stop | distance from the AGQ fit (rms, SE) | worst coordinate (SE) | Laplace value above the Laplace fit (nats) | Newton decrement | acceptance: prior / walk / coordinate |
|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 0.7 | `schedule_complete` | 0.074 | 0.149 | +0.033 | 0.085 | 0.08 / 0.36 / 0.37 |
| 2 | 0.7 | `schedule_complete` | 0.241 | 0.548 | +0.208 | 0.048 | 0.09 / 0.37 / 0.37 |
| 3 | 0.7 | `schedule_complete` | 0.115 | 0.178 | +0.019 | 0.012 | 0.08 / 0.37 / 0.37 |
| 1 | 1 | `schedule_complete` | 0.075 | 0.145 | +0.022 | 0.099 | 0.08 / 0.36 / 0.37 |
| 2 | 1 | `schedule_complete` | 0.130 | 0.263 | +0.060 | 0.210 | 0.09 / 0.38 / 0.37 |
| 3 | 1 | `schedule_complete` | 0.122 | 0.219 | +0.045 | 0.038 | 0.08 / 0.37 / 0.37 |

Coordinate by coordinate, for seed 1 at step exponent 0.7:

| coordinate | Laplace fit | AGQ fit (7 nodes) | SAEM | Laplace standard error | AGQ minus Laplace (SE) | SAEM minus AGQ (SE) |
|---|---:|---:|---:|---:|---:|---:|
| `log_KE` | -1.5959 | -1.6001 | -1.5937 | 0.1192 | -0.035 | +0.053 |
| `log_K12` | -1.1883 | -1.1849 | -1.1937 | 0.1171 | +0.029 | -0.076 |
| `log_KM` | -2.1070 | -2.1055 | -2.1126 | 0.0472 | +0.031 | -0.149 |
| `log_SIG_ADD` | 1.2267 | 1.2277 | 1.2290 | 0.0642 | +0.016 | +0.020 |
| `log_SIG_PROP` | -1.4269 | -1.4283 | -1.4222 | 0.0682 | -0.020 | +0.089 |
| `omega_log_cholesky_0_0` | -0.7687 | -0.7509 | -0.7431 | 0.1699 | +0.105 | +0.045 |
| `omega_log_cholesky_1_0` | 0.2858 | 0.2810 | 0.2861 | 0.1193 | -0.041 | +0.043 |
| `omega_log_cholesky_1_1` | -0.7911 | -0.7707 | -0.7733 | 0.1794 | +0.114 | -0.015 |

A Laplace stage started from that SAEM stage's model and latent seed converges in 3 iterations to an objective 1.7e-08 nats from the direct fit's (9 iterations from the same start).
<!-- saem_nonlinear:end -->

No run here is `stationary`: at this budget the stage is a few tenths of a standard error from
the estimate, and its own test says so. As an initializer it does its job: the Laplace stage
after it converges in a third of the direct fit's iterations, to the same optimum.

### Schedules (on demand)

`just on-demand saem-schedules` runs the stage on the same data over twelve seeds, three step
exponents and three schedules (`reports/schedules.json`):

![Left: every seed's distance from the quadrature fit by schedule and step exponent. Right: the burn-in's iterates of one coordinate about the quadrature fit's value, with two and with eight chains per subject](assets/saem-schedules.png)

<!-- schedules:start -->
parent-metabolite chain, two effects, two endpoints, 24 subjects; 12 seeds per row.

| chains | burn-in + averaging | step exponent | distance from the AGQ fit (mean rms, SE) | worst seed (rms, SE) | Laplace value above the Laplace fit (mean, nats) | `stationary` |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 40 + 60 | 1 | 0.198 | 0.544 (seed 20260054) | +0.152 | 0 of 12 |
| 2 | 40 + 60 | 0.7 | 0.174 | 0.476 (seed 20260054) | +0.121 | 1 of 12 |
| 2 | 40 + 60 | 0.55 | 0.167 | 0.503 (seed 20260054) | +0.122 | 1 of 12 |
| 2 | 40 + 200 | 1 | 0.155 | 0.438 (seed 20260054) | +0.101 | 2 of 12 |
| 2 | 40 + 200 | 0.7 | 0.090 | 0.197 (seed 20260054) | +0.047 | 0 of 12 |
| 2 | 40 + 200 | 0.55 | 0.116 | 0.251 (seed 2) | +0.077 | 3 of 12 |
| 8 | 40 + 200 | 1 | 0.065 | 0.121 (seed 6) | +0.032 | 4 of 12 |
| 8 | 40 + 200 | 0.7 | 0.054 | 0.102 (seed 3) | +0.032 | 4 of 12 |
| 8 | 40 + 200 | 0.55 | 0.057 | 0.152 (seed 3) | +0.030 | 4 of 12 |
<!-- schedules:end -->

What limits the stage here is EM's own rate, not the sampler. Over a burn-in of 400 iterations
(step size one, seed 1) each coordinate wanders about the estimate, and consecutive iterates are
strongly correlated:

<!-- burn_in_wander:start -->
| coordinate | spread (SE), 2 chains | lag-1 autocorrelation, 2 chains | spread (SE), 8 chains | lag-1 autocorrelation, 8 chains |
|---|---:|---:|---:|---:|
| `log_KE` | 0.42 | 0.90 | 0.24 | 0.91 |
| `log_K12` | 0.25 | 0.71 | 0.14 | 0.75 |
| `log_KM` | 0.59 | 0.92 | 0.32 | 0.92 |
| `log_SIG_ADD` | 0.28 | 0.25 | 0.14 | 0.21 |
| `log_SIG_PROP` | 0.31 | 0.65 | 0.15 | 0.61 |
| `omega_log_cholesky_0_0` | 0.37 | 0.71 | 0.18 | 0.72 |
| `omega_log_cholesky_1_0` | 0.34 | 0.65 | 0.20 | 0.71 |
| `omega_log_cholesky_1_1` | 0.36 | 0.64 | 0.19 | 0.68 |
<!-- burn_in_wander:end -->

The time average of those iterates is the quadrature fit to within its noise; the iterate the
burn-in happens to end at is not. An averaging phase with step `1/k` removes that offset only as
`k^-(1 - rate)`, where `rate` is the lag-one autocorrelation above, so with a rate near 0.9 it
barely removes it. A slower-decaying step (`k^-0.7`) removes it geometrically at a small cost in
noise, which is why 0.7 is the default `step_exponent` and the textbook `1` is not. More chains
per subject shrink the wander itself.

### Against nlmixr2's SAEM (on demand)

`just on-demand saem-nlmixr2` exports the same rows and start, fits the same model with nlmixr2's
SAEM over five seeds, and maps its estimates onto MANTRA's chart (`reports/nlmixr2.json`).

**No hyperparameter is matched.** The model, the data and the start are the same; everything else
is each tool's own default, listed in the first table below. The chains, iteration counts, step
sizes, kernels, adaptation, treatment of `KM` (the parameter without a random effect) and random
streams all differ. MANTRA's row is also one seed against nlmixr2's five; its spread over seeds on
these data is in the schedule table above. The distances are therefore not a ranking of the two
algorithms. They show that both, at their defaults, estimate the same maximum-likelihood
estimate. No compatibility is claimed.

![Each coordinate's estimate minus MANTRA's quadrature fit, in standard errors: nlmixr2's SAEM over five seeds, MANTRA's SAEM stage and MANTRA's Laplace fit](assets/saem-nlmixr2.png)

<!-- nlmixr2:start -->
parent-metabolite chain, two effects, two endpoints, 24 subjects. nlmixr2 7.0.1 (nlmixr2est 7.0.2, rxode2 5.1.6, R 4.6.1), `saemControl(nBurn = 200, nEm = 300)` and its defaults otherwise.

| setting | MANTRA SAEM (its defaults) | nlmixr2 SAEM (its defaults, read back) |
|---|---|---|
| chains per subject | 2 | 3 (`nmc`) |
| transitions per sweep of the three kernels | 2 / 2 / 2 (prior independence / random walk / coordinate walk) | 2 / 2 / 2 (`nu`; its documentation multiplies these by 20 in the first iterations) |
| burn-in + averaging iterations | 100 + 200 | 200 + 300 |
| averaging step size | `k^-0.7` | nlmixr2's own (`saemControl` declares no step exponent) |
| random-walk scale adaptation | toward an acceptance of 0.4, first 50 iterations | nlmixr2's own |
| `KM`, the parameter without a random effect | the shared M-step's surrogate | `nonMuTheta = "regress"` |
| seeds | 1 | 1, 2, 3, 4, 5 |

| fit | `log_KE` | `log_K12` | `log_KM` | `log_SIG_ADD` | `log_SIG_PROP` | `omega_log_cholesky_0_0` | `omega_log_cholesky_1_0` | `omega_log_cholesky_1_1` | distance from the AGQ fit (rms, SE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MANTRA `LaplaceContinuous` (`rtr`) | -1.5959 | -1.1883 | -2.1070 | 1.2267 | -1.4269 | -0.7687 | 0.2858 | -0.7911 | 0.060 |
| MANTRA adaptive Gauss-Hermite, 7 nodes (`rtr`) | -1.6001 | -1.1849 | -2.1055 | 1.2277 | -1.4283 | -0.7509 | 0.2810 | -0.7707 | 0 |
| MANTRA SAEM (default schedule, seed 1) | -1.5891 | -1.1859 | -2.1097 | 1.2255 | -1.4272 | -0.7582 | 0.2907 | -0.7858 | 0.065 |
| nlmixr2 SAEM, seed 1 | -1.6334 | -1.1683 | -2.0775 | 1.2283 | -1.4216 | -0.7579 | 0.2736 | -0.7658 | 0.242 |
| nlmixr2 SAEM, seed 2 | -1.5998 | -1.1873 | -2.1106 | 1.2280 | -1.4343 | -0.7474 | 0.2746 | -0.7550 | 0.062 |
| nlmixr2 SAEM, seed 3 | -1.6419 | -1.1681 | -2.0799 | 1.2270 | -1.4324 | -0.7275 | 0.2489 | -0.7365 | 0.267 |
| nlmixr2 SAEM, seed 4 | -1.6784 | -1.1500 | -2.0582 | 1.2279 | -1.4265 | -0.7229 | 0.2435 | -0.7195 | 0.465 |
| nlmixr2 SAEM, seed 5 | -1.7088 | -1.1410 | -2.0391 | 1.2286 | -1.4227 | -0.7184 | 0.2131 | -0.7084 | 0.656 |
| Laplace standard error | 0.1192 | 0.1171 | 0.0472 | 0.0642 | 0.0682 | 0.1699 | 0.1193 | 0.1794 | - |
<!-- nlmixr2:end -->

## 4. Importance sampling evaluates the exact marginal likelihood

Each subject's integral is sampled from a proposal centred at its conditional mode with the
conditional covariance the Laplace term's own factor gives; the Laplace evaluation places the
proposals and nothing more. On the linear-Gaussian model (20 subjects) the conditional
distribution is that Gaussian exactly, so a normal proposal there is the posterior itself: every
weight is the subject's marginal likelihood, and the estimate must be the closed-form value to
rounding. The default proposal (a Student's t with four degrees of freedom, whose tails bound the
weights) must agree within its own standard error. The renderer holds `1e-8` nats on the first
and four standard errors on the second.

<!-- importance_exact:start -->
| proposal | draws per subject | seed | objective minus exact (nats) | standard error | smallest effective sample size |
|---|---:|---:|---:|---:|---:|
| normal at the exact posterior | 50 | - | -2.8e-14 | 0 | 50.0 |
| Student's t, 4 degrees of freedom | 2000 | 1 | -0.0431 | 0.0328 | 1797 |
| Student's t, 4 degrees of freedom | 2000 | 2 | -0.0652 | 0.0327 | 1776 |
| Student's t, 4 degrees of freedom | 2000 | 3 | -0.0177 | 0.0330 | 1787 |
| Student's t, 4 degrees of freedom | 2000 | 4 | +0.0408 | 0.0334 | 1777 |
| Student's t, 4 degrees of freedom | 2000 | 5 | +0.0129 | 0.0332 | 1785 |
<!-- importance_exact:end -->

On the nonlinear fixtures, at the simulation's own parameter values, against adaptive
Gauss-Hermite quadrature with 15 nodes per dimension (2000 draws per subject, held within four
standard errors):

<!-- importance_nonlinear:start -->
| fixture | subjects | AGQ (15 nodes) objective | importance sampling minus AGQ ± standard error | Laplace minus AGQ | largest Laplace subject term minus AGQ | smallest effective sample size | failed draws |
|---|---:|---:|---:|---:|---:|---:|---:|
| parent-metabolite chain, two effects, two endpoints, 24 subjects | 24 | 918.7090 | +0.0283 ± 0.0463 | +1.1538 | +0.1327 (s005) | 1560 | 0 |
| one effect, two records per subject, skewed | 8 | 71.1683 | -0.0093 ± 0.0155 | +0.0675 | +0.0388 (s005) | 1841 | 0 |
<!-- importance_nonlinear:end -->

The two estimates of the exact integral, a quadrature and a Monte Carlo average, agree; the
Laplace value is the one apart, by more than a nat in total on the first fixture.

### SAEM, then importance sampling

The standard pair, as one `fit-pipeline`: the SAEM stage from a start 25% high, then the
importance-sampling evaluation at its estimates. No stage of this pipeline is a converged
marginal fit, so it names no authoritative fit.

<!-- importance_pipeline:start -->
parent-metabolite chain, two effects, two endpoints, 24 subjects; SAEM stop `schedule_complete`; the pipeline's authoritative stage: none.

| objective at the SAEM stage's estimates | value (nats) |
|---|---:|
| `ImportanceSamplingContinuous` (the pipeline's second stage) | 901.9895 ± 0.0435 |
| adaptive Gauss-Hermite, 15 nodes | 902.0049 |
| `LaplaceContinuous` (the SAEM stage's own one evaluation) | 902.7549 |
| adaptive Gauss-Hermite, 15 nodes, at its own optimum (an `rtr` fit) | 901.9866 |
<!-- importance_pipeline:end -->

The evaluation and the quadrature agree at SAEM's estimates, and both sit a few hundredths of a
nat above the quadrature's own optimum: that is what SAEM's remaining Monte Carlo error costs in
likelihood on this model. The Laplace value at the same point is not comparable with either.

### The evaluation is the same at every thread count

<!-- importance_threads:start -->
| threads | identical to one thread, byte for byte |
|---:|---|
| 2 | yes |
| 4 | yes |
| 8 | yes |
<!-- importance_threads:end -->

## 5. The Louis information is the exact observed information

On the linear-Gaussian model (20 subjects, at the package's own parameter values) the marginal
likelihood is closed form, and its observed information over the production chart is a second
difference of a closed form (`mantra-reference`'s `saem.rs`). The standard error of each entry is
read across the four chains' own estimates, so an entry's error over its standard error follows a
Student's t with three degrees of freedom: 86% of entries are expected within two standard errors
and 94% within three. The bounds the renderer holds: every entry within 0.15 of the exact against
`sqrt(I_aa I_bb)`, the matrix positive definite, and at least 85% of entries within three standard
errors over the seeds.

<!-- louis_exact:start -->
| seed | largest difference from the exact (scaled) | largest entry error (standard errors) | largest score error (standard errors) | worst split R-hat | smallest effective sample size | failed proposals |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.009 | 4.62 | 3.83 | 1.036 | 168 | 0 of 256000 |
| 2 | 0.014 | 4.41 | 5.09 | 1.045 | 199 | 0 of 256000 |
| 3 | 0.038 | 2.92 | 2.14 | 1.042 | 162 | 1 of 256000 |
| 4 | 0.009 | 1.46 | 1.81 | 1.041 | 192 | 2 of 256000 |
| 5 | 0.011 | 2.18 | 4.56 | 1.035 | 210 | 0 of 256000 |
| 6 | 0.027 | 4.60 | 3.26 | 1.022 | 221 | 0 of 256000 |

Over the 6 seeds, 108 of 126 entries are within two of their own standard errors and 117 within three.
<!-- louis_exact:end -->

### Which latent variable the identity is taken over

Louis' identity is a difference of two terms, the conditional expectation of the complete-data
Hessian and the conditional covariance of the complete-data score. The difference does not depend
on which latent variable is held fixed; the terms do. With the random effect held, a mu-referenced
population parameter acts through every record, the first term is the records' information, and
nearly all of it is cancelled. With the individual parameter held, it acts through the prior
alone. The same request both ways (seed 1):

<!-- louis_centering:start -->
Centred coordinates: `A`, `B`.

| coordinate | exact information | first term, individual parameter held | Louis ± standard error | first term, random effect held | Louis ± standard error |
|---|---:|---:|---:|---:|---:|
| `A` | 20.03 | 21.33 | 20.04 ± 0.03 | 1111.11 | 0.46 ± 13.71 |
| `B` | 491.59 | 533.33 | 491.59 ± 0.66 | 18944.44 | -49.09 ± 23.60 |
| `log_SIGMA_ADD` | 78.42 | 159.47 | 79.13 ± 0.71 | 159.47 | 79.13 ± 0.71 |
| `omega_log_cholesky_0_0` | 49.56 | 54.40 | 49.15 ± 0.20 | 54.40 | 49.15 ± 0.20 |
| `omega_log_cholesky_1_0` | 626.38 | 693.10 | 621.02 ± 1.45 | 693.10 | 621.02 ± 1.45 |
| `omega_log_cholesky_1_1` | 23.72 | 27.83 | 23.73 ± 0.22 | 27.83 | 23.73 ± 0.22 |
<!-- louis_centering:end -->

`expectation_maximization::latent_centering` lists the coordinates the closed-form M-step moves
(a mu-referenced intercept on its own chart, each regressed covariate coefficient); the operator's
result names them.

### The operator is the same at every thread count

<!-- louis_threads:start -->
| threads | identical to one thread, byte for byte |
|---:|---|
| 2 | yes |
| 4 | yes |
| 8 | yes |
<!-- louis_threads:end -->

## 6. Against the Laplace and quadrature observed Hessians

At a fixed point (the simulation's own parameter values), three informations of the same data:
the exact observed Hessian of `LaplaceContinuous`, the exact observed Hessian of the adaptive
Gauss-Hermite objective with 15 nodes per dimension (whose error against the true marginal
integral on this family of fixtures is in `validation/agq/README.md`), and the Louis information.
The last two estimate the same matrix by unrelated means, a deterministic quadrature and a Markov
chain. Differences are in units of the Louis entry's own standard error.

<!-- louis_nonlinear:start -->
**parent-metabolite chain, two effects, two endpoints, 24 subjects** (24 subjects, 4 chains of 600 draws; worst split R-hat 1.009, smallest effective sample size 789, 0 failed proposals; the Louis matrix is `positive_definite`). Largest scaled difference from the AGQ Hessian: Laplace 0.021, Louis 0.038.

| coordinate | Laplace observed Hessian | AGQ (15 nodes) | Louis ± standard error | Laplace minus AGQ (Louis SE) | Louis minus AGQ (Louis SE) |
|---|---:|---:|---:|---:|---:|
| `log_KE` | 73.089 | 72.763 | 72.934 ± 0.135 | +2.4 | +1.3 |
| `log_K12` | 66.889 | 66.715 | 66.771 ± 0.032 | +5.4 | +1.7 |
| `log_KM` | 556.778 | 557.821 | 578.943 ± 13.048 | -0.1 | +1.6 |
| `log_SIG_ADD` | 114.836 | 114.684 | 115.322 ± 0.474 | +0.3 | +1.3 |
| `log_SIG_PROP` | 201.241 | 201.569 | 203.317 ± 0.623 | -0.5 | +2.8 |
| `omega_log_cholesky_0_0` | 27.522 | 27.523 | 27.768 ± 0.234 | -0.0 | +1.0 |
| `omega_log_cholesky_1_0` | 45.788 | 46.114 | 46.049 ± 0.513 | -0.6 | -0.1 |
| `omega_log_cholesky_1_1` | 31.201 | 31.264 | 31.505 ± 0.366 | -0.2 | +0.7 |

Standard errors of the coordinates (square roots of the inverse's diagonal):

| information | `log_KE` | `log_K12` | `log_KM` | `log_SIG_ADD` | `log_SIG_PROP` | `omega_log_cholesky_0_0` | `omega_log_cholesky_1_0` | `omega_log_cholesky_1_1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Laplace observed Hessian | 0.1571 | 0.1408 | 0.0534 | 0.0934 | 0.0713 | 0.1965 | 0.1944 | 0.2290 |
| AGQ (15 nodes) observed Hessian | 0.1576 | 0.1412 | 0.0536 | 0.0934 | 0.0711 | 0.1968 | 0.1912 | 0.2248 |
| Louis information | 0.1550 | 0.1406 | 0.0514 | 0.0932 | 0.0707 | 0.1955 | 0.1912 | 0.2244 |

**one effect, two records per subject, skewed** (8 subjects, 4 chains of 600 draws; worst split R-hat 1.002, smallest effective sample size 1941, 0 failed proposals; the Louis matrix is `no Cholesky factor: numerical failure: matrix is not numerically positive definite`; the model does not read `log_KM`, whose information is zero in all three and which is left out). Largest scaled difference from the AGQ Hessian: Laplace 3.284, Louis 0.253.

| coordinate | Laplace observed Hessian | AGQ (15 nodes) | Louis ± standard error | Laplace minus AGQ (Louis SE) | Louis minus AGQ (Louis SE) |
|---|---:|---:|---:|---:|---:|
| `log_KE` | 0.426 | 0.645 | 0.682 ± 0.033 | -6.6 | +1.1 |
| `log_K12` | 1.065 | 0.772 | 0.786 ± 0.010 | +28.9 | +1.4 |
| `log_SIG_ADD` | 18.509 | 17.975 | 17.943 ± 0.054 | +9.9 | -0.6 |
| `omega_log_cholesky_0_0` | 1.689 | 0.394 | 0.494 ± 0.284 | +4.6 | +0.4 |

None of the three matrices is positive definite at this point, so none gives standard errors.
<!-- louis_nonlinear:end -->

This is the audit the operator exists for. Where the data are informative the three agree, the
Laplace Hessian is adequate, and at this Monte Carlo budget the Louis estimate is the noisiest of
them. Where the conditional distributions are skewed (two records per subject, a large residual
variance and a wide prior) the Laplace Hessian's diagonal departs from the quadrature's by many of
the Louis entries' standard errors, and the Louis information stays with the quadrature. The
renderer holds both: on the first fixture the Louis matrix within 0.1 of the quadrature Hessian
(scaled), on the second every informed Louis diagonal entry within 4 of its standard errors of the
quadrature's and the Laplace Hessian further from the quadrature's than the Louis matrix is.

## 7. Censored and count records (issue #355)

The SAEM stage used to refuse censored records and every discrete, time-to-event, mixed and
hidden-Markov likelihood, because it called the iterative two-stage stage's refusal unchanged. Most
of those refusals exist for that stage's surrogate, whose spread term `1/2 tr(C A)` reads the
observation term's fourth-order pass at a Gaussian's covariance. The M-step over draws has no
spread term: it reads each record's likelihood value (the chains' target) and its exact
second-order pass at each draw (the surrogate), and its closed form reads the draws' moments
alone. Those are the production record terms every Laplace evaluation reads, and a censored record
is scored by its tail probability `-ln Phi((LLOQ - c) / sigma)` in all of them. So the refusal is
split by consumer (`expectation_maximization::Consumer`): the M-step over draws takes what is shown
here, and the two-stage stage takes the left-censored records too since issue #440:

| records | SAEM (`saem`) | importance-sampling EM (`importance-em`) | the two-stage stage |
|---|---|---|---|
| left-censored, on a built-in normal residual error | taken | taken | taken (issue #440: its spread term reads the record's `-ln Phi` curvature; `docs/iterative-two-stage.md`) |
| `poisson` | taken | taken (issue #356; refused before it, see below) | refused |
| censored, on any other likelihood; censored aggregate records | refused: not shown | refused: not shown | refused |
| negative binomial, Bernoulli, exponential TTE, discrete library families, mixed, observed-lag, hidden-Markov | refused: not shown, each by name | refused: not shown, each by name | refused |

Each refusal names what is missing. A family whose records the draws' surrogate can score but whose
recovery is not shown says so; it is not called unsupported.

Two fixtures, each simulated by hand from its truth (an LCG, Box-Muller normals and Knuth's Poisson
sampler; `crates/mantra-fit/tests/support/record_families.rs`): a one-compartment IV bolus with an
exponential random effect on clearance and an additive normal error, whose concentrations below
`LLOQ = 0.8` are left-censored records; and the same kinetics read as `poisson` counts. One random
effect, so each subject's exact marginal likelihood is a one-dimensional integral. The reference
shares no algorithm with production: each record's likelihood is written from its definition with
`mantra-reference`'s normal CDF and log-gamma, each subject's integral is a fixed composite Simpson
rule under the standard normal (`mantra-reference`'s
`reference_simpson_normal_expectation_on_interval`, which agrees with the windowed oracle of
`marginal_likelihood.rs` to `1e-8` nats), the exact maximum-likelihood estimate is Newton on
central differences of that integral, and the exact observed information is their central second
differences.

![Four panels: each fixture's estimates against the exact estimate in its standard errors (the Laplace fit, the SAEM stage over three seeds, importance-sampling EM over three seeds, and the control that leaves the censored records out); the importance-sampling evaluation and the Laplace value against the exact marginal likelihood; the Louis information's diagonal over the exact observed information](assets/saem-records.png)

### SAEM and importance-sampling EM recover the exact maximum-likelihood estimate

Every fit starts from the same point (clearance 25% high, volume 20% low, the variance halved and
the residual scale half again too large). The SAEM stage runs 40 burn-in and 60 averaging
iterations with two chains, the schedule of section 3. Distances are in the exact estimate's own
standard errors. The renderer holds every SAEM and importance-sampling EM run within 0.35 of them,
with no failed subject, and holds the control at least that far.

<!-- records_recovery:start -->
**left-censored concentrations, additive normal error** (60 subjects, 420 records, 31% of them below the limit; exact negative log-likelihood at its optimum 185.7906).

| fit | seed | stop | distance from the exact estimate (rms, SE) | worst coordinate (SE) | exact negative log-likelihood above its optimum (nats) | failed proposals or draws |
|---|---:|---|---:|---:|---:|---:|
| LaplaceContinuous (rtr) | - | `converged` | 0.002 | -0.005 (`log_SIGMA_ADD`) | 0.0000 | - |
| SAEM | 1 | `stationary` | 0.039 | -0.064 (`log_V`) | 0.0029 | 0 of 72000 proposals |
| SAEM | 2 | `stationary` | 0.047 | +0.074 (`log_V`) | 0.0041 | 0 of 72000 proposals |
| SAEM | 3 | `stationary` | 0.036 | -0.045 (`log_V`) | 0.0023 | 0 of 72000 proposals |
| importance-sampling EM | 1 | `stationary` | 0.003 | -0.006 (`log_SIGMA_ADD`) | 0.0000 | 0 of 250620 draws |
| importance-sampling EM | 2 | `stationary` | 0.002 | +0.004 (`omega_log_cholesky_0_0`) | 0.0000 | 0 of 262740 draws |
| importance-sampling EM | 3 | `stationary` | 0.007 | -0.010 (`omega_log_cholesky_0_0`) | 0.0001 | 0 of 412860 draws |
| SAEM, censored records left out (control) | 1 | `stationary` | 0.829 | +1.482 (`log_V`) | 1.2719 | - |

**poisson counts** (60 subjects, 360 records; exact negative log-likelihood at its optimum 658.2205).

| fit | seed | stop | distance from the exact estimate (rms, SE) | worst coordinate (SE) | exact negative log-likelihood above its optimum (nats) | failed proposals or draws |
|---|---:|---|---:|---:|---:|---:|
| LaplaceContinuous (rtr) | - | `converged` | 0.143 | -0.242 (`omega_log_cholesky_0_0`) | 0.0291 | - |
| SAEM | 1 | `schedule_complete` | 0.045 | +0.058 (`log_CL`) | 0.0027 | 0 of 72000 proposals |
| SAEM | 2 | `schedule_complete` | 0.125 | +0.183 (`omega_log_cholesky_0_0`) | 0.0207 | 0 of 72000 proposals |
| SAEM | 3 | `schedule_complete` | 0.103 | -0.145 (`log_CL`) | 0.0136 | 0 of 72000 proposals |
| importance-sampling EM | 1 | `stationary` | 0.044 | -0.068 (`omega_log_cholesky_0_0`) | 0.0026 | 0 of 437940 draws |
| importance-sampling EM | 2 | `stationary` | 0.005 | +0.008 (`log_CL`) | 0.0000 | 0 of 620820 draws |
| importance-sampling EM | 3 | `stationary` | 0.020 | -0.033 (`omega_log_cholesky_0_0`) | 0.0006 | 0 of 829020 draws |
<!-- records_recovery:end -->

On the censored fixture the Laplace fit is already the exact estimate to within a hundredth of a
standard error, and both draw-based stages reach it too. The control, the same stage on the same
data with the censored records left out, is the estimate of a fit that discards what those records
say: the records left are the late concentrations that happened to stay above the limit, they
overstate how much drug is left, and the estimate is far off, furthest in the volume. On the counts
the Laplace approximation is the one apart: its value at the exact estimate is more than half a nat
above the exact (the importance-sampling table below), and its variance is further from the exact
estimate than any SAEM run's. No proposal on the counts fails (see the log-space paragraph below).
The renderer holds each of these statements.

Importance-sampling EM refused the counts until issue #356. A draw far in the proposal's tail keeps
a positive weight, and there a rate can be far below `1e-154`: the record's curvature in its rate,
`y / lambda^2`, overflowed while its value `lambda - y ln lambda` was finite, the second-order pass
at that draw failed, and one of two seeds stopped at `m_step_failed`. A custom likelihood's record
derivatives are now taken with respect to `prediction / s`, `s` a power of two near the prediction,
and composed with the sensitivities divided by `s`, and every jet's logarithm is formed in its
value's binary units (`mantra_model::binary_scale`), so the rate's scale cancels before anything
leaves the normal numbers. `crates/mantra-engine/tests/record_terms_in_binary_units.rs` holds the
second- and fourth-order passes at a rate of `1e-160` to the closed form.

The failures left after that were all of one kind (issue #357): a walk or a draw that reached a
clearance where the rate underflows to exactly zero in the kinetics, so the value's `ln lambda`
was refused (`log expression received a non-positive value`). There were SAEM's 1, 0 and 4 failed
proposals, two failed draws in each importance-sampling evaluation (which unqualified it), the
Louis run's 18 failed proposals, and importance-sampling EM seeds 2 and 3 ending at `draw_budget`
because their late iterates kept failing draws. The true rate there (about `1e-400`) is positive
and its record's negative log-likelihood finite. A subject whose value pass or joint second-order
pass fails at such a record is now run again over a carrier with an unbounded binary exponent
(`mantra_model::scaled`, `docs/log-space-predictions.md`), on which the logarithm is exact, and
scored there. Only failing subjects take it, so every subject that succeeded before is computed as
before, bit for bit. Every count above is now zero; every importance-sampling evaluation is
qualified; and every importance-sampling EM run ends `stationary`.

What moved, beyond the counts, is importance-sampling EM's seeds 2 and 3, which now stop at an
iterate the ascent rule shows stationary. Seed 2's estimate is unchanged to the digits shown.
Seed 3 stops earlier, 0.020 standard errors from the exact estimate where it was 0.003. The SAEM
runs' estimates, the importance-sampling estimates and the Louis matrix are the same numbers as
before: a draw at such a rate carries no weight to the precision printed, and a proposal there is
rejected either way. The renderer holds the counts to zero and the stops to `stationary`.

Coordinate by coordinate:

<!-- records_coordinates:start -->
**left-censored concentrations, additive normal error**

| coordinate | truth | exact estimate | exact standard error | Laplace (SE) | SAEM seed 1 (SE) | SAEM seed 2 (SE) | SAEM seed 3 (SE) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `log_CL` | 1.3863 | 1.4085 | 0.0551 | -0.000 | +0.041 | -0.051 | +0.033 |
| `log_V` | 2.9957 | 3.0006 | 0.0078 | -0.000 | -0.064 | +0.074 | -0.045 |
| `log_SIGMA_ADD` | -1.2040 | -1.1602 | 0.0442 | -0.005 | -0.006 | -0.019 | +0.039 |
| `omega_log_cholesky_0_0` | -0.9163 | -0.8893 | 0.0975 | -0.001 | -0.016 | -0.024 | +0.021 |

**poisson counts**

| coordinate | truth | exact estimate | exact standard error | Laplace (SE) | SAEM seed 1 (SE) | SAEM seed 2 (SE) | SAEM seed 3 (SE) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `log_CL` | 0.6931 | 0.7627 | 0.0799 | +0.046 | +0.058 | -0.112 | -0.145 |
| `log_V` | 2.3026 | 2.2536 | 0.0464 | -0.033 | -0.049 | +0.026 | +0.038 |
| `omega_log_cholesky_0_0` | -0.6931 | -0.7305 | 0.1600 | -0.242 | -0.020 | +0.183 | +0.097 |
<!-- records_coordinates:end -->

### Importance sampling evaluates the exact marginal likelihood on these records

At the exact estimate, 2000 draws per subject from the default proposal (a Student's t with four
degrees of freedom at each conditional mode), against the exact value. The renderer holds four
standard errors.

<!-- records_importance:start -->
| fixture | seed | importance sampling minus exact ± SE (nats) | in standard errors | Laplace minus exact (nats) | smallest effective sample size | failed draws | qualified |
|---|---:|---:|---:|---:|---:|---:|---|
| censored | 1 | -0.0426 ± 0.0420 | -1.01 | +0.0447 | 1863 | 0 of 120000 | yes |
| censored | 2 | +0.0119 ± 0.0422 | +0.28 | +0.0447 | 1864 | 0 of 120000 | yes |
| censored | 3 | -0.0355 ± 0.0421 | -0.84 | +0.0447 | 1870 | 0 of 120000 | yes |
| poisson | 1 | -0.0132 ± 0.0437 | -0.30 | +0.6681 | 1846 | 0 of 120000 | yes |
| poisson | 2 | +0.0686 ± 0.0441 | +1.56 | +0.6681 | 1849 | 0 of 120000 | yes |
| poisson | 3 | -0.0412 ± 0.0435 | -0.95 | +0.6681 | 1855 | 0 of 120000 | yes |
<!-- records_importance:end -->

On the counts a draw far in the Student's t tail can reach a clearance where the rate underflows to
zero in `f64`. Its evaluation used to fail, which unqualified each run (two failed draws per run).
Since issue #357 it is scored in log space (the paragraph above), and no draw fails. The estimates
are the numbers they were: such a draw's weight is far below the precision printed.

### The Louis information is the exact observed information on these records

At the truth, against the central second differences of the exact marginal over the same chart.
The renderer holds every entry within 0.05 of the exact, scaled by `sqrt(I_aa I_bb)`, and every
diagonal entry within 6 of its own standard errors (a Student's t with seven degrees of freedom).

<!-- records_louis:start -->
**left-censored concentrations, additive normal error** (8 chains of 1000 draws per subject; worst split R-hat 1.001; 0 failed proposals; the matrix is `positive_definite`). Largest entry difference from the exact, scaled by `sqrt(I_aa I_bb)`: 0.0008; largest in its own standard errors: 2.23.

| coordinate | exact observed information | Louis ± standard error | difference (SE) |
|---|---:|---:|---:|
| `log_CL` | 352.554 | 352.547 ± 0.053 | -0.13 |
| `log_V` | 18224.655 | 18222.640 ± 7.129 | -0.28 |
| `log_SIGMA_ADD` | 559.015 | 558.881 ± 0.296 | -0.45 |
| `omega_log_cholesky_0_0` | 111.706 | 111.652 ± 0.140 | -0.39 |

**poisson counts** (8 chains of 1000 draws per subject; worst split R-hat 1.001; 0 failed proposals; the matrix is `positive_definite`). Largest entry difference from the exact, scaled by `sqrt(I_aa I_bb)`: 0.0017; largest in its own standard errors: 7.12.

| coordinate | exact observed information | Louis ± standard error | difference (SE) |
|---|---:|---:|---:|
| `log_CL` | 144.950 | 145.199 ± 0.166 | +1.51 |
| `log_V` | 462.790 | 462.917 ± 0.140 | +0.90 |
| `omega_log_cholesky_0_0` | 40.344 | 40.334 ± 0.180 | -0.06 |
<!-- records_louis:end -->

### The same at every thread count

<!-- records_threads:start -->
**left-censored concentrations, additive normal error**, a SAEM stage of 6 + 6 iterations:

| threads | identical to one thread, byte for byte |
|---:|---|
| 2 | yes |
| 4 | yes |
| 8 | yes |

**poisson counts**, a SAEM stage of 6 + 6 iterations:

| threads | identical to one thread, byte for byte |
|---:|---|
| 2 | yes |
| 4 | yes |
| 8 | yes |
<!-- records_threads:end -->

`crates/mantra-fit/tests/saem_records.rs` holds the same comparisons on smaller cohorts: the
production observation term against each record's reference likelihood, the chains' conditional
mean against the exact one (and far from the mean a censored record scored by its density at the
limit would give), the importance-sampling estimate within four standard errors of the exact value
(and far from the density-scored one), the Louis information against the exact observed
information, the refusals, and (heavy) the recovery above. The stochastic-invariance smoke runs
every path of this section at 1, 2 and 8 threads.

## Reproduce

```sh
just saem                                              # the report, the figure and this page's tables
just on-demand saem-schedules                          # the schedule study (about an hour)
just on-demand saem-nlmixr2                            # nlmixr2's SAEM on the same rows (needs R)
cargo test -p mantra-engine --test conditional_sampler # the sampler against the exact posterior
cargo test -p mantra-fit --test saem                   # the stage, the recursion, the Louis operator
cargo test -p mantra-reference saem                    # the oracles' own checks
cargo test -p mantra-fit --test importance_sampling    # the importance-sampling evaluation
cargo test -p mantra-fit --test saem_records           # section 7: censored and count records
just stochastic-invariance-smoke                       # every stochastic path at 1, 2 and 8 threads
cargo test -p mantra-cli --test saem_cli               # the stages and the operator through the binary
```
