# Importance-sampling EM (issue #304)

Evidence for the `importance-em` stage (`docs/importance-em.md`; design in
`docs/extended-inference.md` section 4) and for the importance-sampling evaluation's diagnostics.
Every table is rendered from `reports/evidence.json` by `validation/scripts/render_importance_em.py`.
It fails, and with it `just validation`, when a bound stated here no longer holds. Every figure is
drawn from the same report by `validation/scripts/importance_em_evidence.py`. The oracles are
independent of the stage: `mantra-reference`'s exact EM and the 15-node adaptive Gauss-Hermite
evaluation, which share no algorithm with it.

## 1. The stage's path approaches the exact EM path as its sample grows

On a mu-referenced linear-Gaussian model (40 subjects, two effects with a correlation, an additive
residual), holding the individual parameters fixed separates the complete-data likelihood into the
prior's part (the means and Omega) and the observations' part (the residual variance). The shared
M-step is therefore exactly EM here, and `mantra-reference`'s `reference_linear_gaussian_em_step` is
that EM with no sampling. With the exact posterior as a normal proposal, the stage's iterate `k` must
approach exact EM's iterate `k` from the same start as the sample `S` grows. Monte Carlo error alone
shrinks the distance as `1/sqrt(S)`; a wrong weight, a wrong M-step or a lost term leaves a distance
that stops shrinking.

The comparison uses the iterates whose previous step was taken at the nominal sample (the ascent
rule enlarges a sample only near the estimate).

<!-- exact_em_path:start -->
| draws per subject | iterates at that sample | rms distance from exact EM (chart units) | stop |
|---:|---:|---:|---|
| 250 | 5 | 4.18e-03 | `budget` |
| 1000 | 5 | 1.44e-03 | `budget` |
| 4000 | 5 | 8.19e-04 | `budget` |
| slope of log rms on log S |  | -0.59 |  |
<!-- exact_em_path:end -->

![The stage's distance from the exact EM path by iterate, and its rms against the sample size](assets/exact_em.png)

The stage at its default rules (300 draws, a Student's t proposal at the mode), run to its own stop
over seeds, ends at the exact estimate within Monte Carlo error:

<!-- exact_em_seeds:start -->
| seed | stop | iterates | draws evaluated | largest distance from the exact estimate (chart units) |
|---:|---|---:|---:|---:|
| 1 | `stationary` | 6 | 84040 | 0.0008 |
| 2 | `stationary` | 12 | 279160 | 0.0011 |
| 3 | `stationary` | 10 | 256400 | 0.0009 |
| 4 | `stationary` | 7 | 88000 | 0.0010 |
| 5 | `stationary` | 14 | 220040 | 0.0015 |
<!-- exact_em_seeds:end -->

Its whole result at 1, 2, 4 and 8 threads:

<!-- exact_em_threads:start -->
| threads | identical to one thread, byte for byte |
|---:|---|
| 2 | yes |
| 4 | yes |
| 8 | yes |
<!-- exact_em_threads:end -->

## 2. The ascent rule appends draws until a step is resolved

A run that starts at 12 draws per subject with a strict acceptance level, so that steps near the
estimate are lost in Monte Carlo error (Caffo, Jank and Jones 2005, sections 2.1 to 2.3). Each
refused ascent appends a third of the sample on the same stream and takes the M-step again from the
larger sample. Each accepted one sizes the next iterate's start by their equation 15. The stage
stops as `stationary` when a step's upper bound is below the tolerance, whether or not its ascent
was shown; on a refused step it stops at the last accepted iterate.

<!-- ascent:start -->
Starting at 12 draws per subject, alpha 0.05, beta 0.45, gamma 0.05, tolerance 0.001; 21 ascents refused, the stage stopped `stationary` after 126300 draws.

| iterate | draws per subject at each ascent | change in Q | its standard error | lower bound | upper bound | accepted | next start |
|---:|---|---:|---:|---:|---:|---|---:|
| 0 | 12 | 4.96e+00 | 3.57e-01 | +4.37e+00 | 5.54e+00 | yes | 12 |
| 1 | 12 | 6.33e-01 | 1.83e-01 | +3.32e-01 | 9.33e-01 | yes | 12 |
| 2 | 12 -> 16 -> 22 -> 30 | 6.04e-02 | 3.22e-02 | +7.46e-03 | 1.13e-01 | yes | 27 |
| 3 | 27 -> 36 -> 48 -> 64 | 1.40e-02 | 8.24e-03 | +4.36e-04 | 2.75e-02 | yes | 70 |
| 4 | 70 | 2.86e-02 | 1.23e-02 | +8.37e-03 | 4.89e-02 | yes | 70 |
| 5 | 70 | 3.37e-02 | 1.64e-02 | +6.76e-03 | 6.06e-02 | yes | 70 |
| 6 | 70 -> 94 | 6.41e-03 | 3.87e-03 | +3.89e-05 | 1.28e-02 | yes | 108 |
| 7 | 108 -> 144 -> 192 -> 256 -> 342 -> 456 | 2.27e-03 | 1.06e-03 | +5.22e-04 | 4.02e-03 | yes | 314 |
| 8 | 314 -> 419 -> 559 -> 746 -> 995 -> 1327 -> 1770 -> 2360 | 5.65e-04 | 2.76e-04 | +1.10e-04 | 1.02e-03 | yes | 1770 |
| 9 | 1770 -> 2360 -> 3147 | 4.68e-04 | 2.74e-04 | +1.72e-05 | 9.18e-04 | yes | 3383 |
<!-- ascent:end -->

![Every ascent's change in Q with its bounds, and the sample it was taken at](assets/ascent.png)

## 3. Nonlinear models: the stage lands on the quadrature fit

The stage under each proposal policy, a `LaplaceContinuous` fit and an adaptive Gauss-Hermite fit,
all from the same start (every structural value moved by a quarter). Distances are in the Laplace
fit's standard errors where its observed Hessian factors. In the skewed case it does not factor,
so distances there are in chart units.

The final objective is the evaluation-only importance estimate at the stage's last iterate, against
the 15-node quadrature value at the same point. A run fails the page if it is further than 0.35
standard errors (rms) from the quadrature fit, if its final objective is more than four of its own
standard errors from quadrature, or, in the skewed case, if it is no closer to quadrature than the
Laplace fit is.

<!-- nonlinear:start -->
**parent-metabolite chain, two effects, two endpoints, 24 subjects** (24 subjects; distances from the AGQ-7 fit in the Laplace fit's standard errors).

| policy | stop | iterates | draws evaluated | Laplace evaluations | rms distance (SE) | worst coordinate (SE) | final objective minus AGQ-15 at the estimate (nats) |
|---|---|---:|---:|---:|---:|---:|---:|
| `mode_curvature` | `stationary` | 30 | 459432 | 32 | 0.017 | 0.027 | +0.020 ± 0.062 |
| `moment_adaptation` | `stationary` | 24 | 564888 | 2 | 0.033 | 0.064 | +0.020 ± 0.062 |
| `hybrid` | `stationary` | 25 | 411696 | 7 | 0.024 | 0.048 | +0.020 ± 0.062 |
| Laplace fit |  |  |  |  | 0.060 | 0.114 |  |

**one effect, two records per subject, skewed** (8 subjects; distances from the AGQ-15 fit in chart units: the Laplace fit's observed Hessian has no Cholesky factor).

| policy | stop | iterates | draws evaluated | Laplace evaluations | rms distance (chart units) | worst coordinate (chart units) | final objective minus AGQ-15 at the estimate (nats) |
|---|---|---:|---:|---:|---:|---:|---:|
| `mode_curvature` | `stationary` | 11 | 159328 | 13 | 0.068 | 0.097 | -0.007 ± 0.022 |
| `moment_adaptation` | `stationary` | 11 | 142208 | 2 | 0.073 | 0.103 | -0.007 ± 0.022 |
| `hybrid` | `stationary` | 11 | 153360 | 4 | 0.071 | 0.101 | -0.007 ± 0.022 |
| Laplace fit |  |  |  |  | 6.383 | 14.247 |  |
<!-- nonlinear:end -->

![Each coordinate's distance from the quadrature fit: the stage and the Laplace fit](assets/nonlinear.png)

## 4. The evaluation's diagnostics name a proposal that does not cover the integrand

On the skewed fixture at its truth (eight subjects, two records each), the evaluation with every
diagnostic requested:

- a Student's t proposal at the conditional covariance, which covers the integrand;
- a normal at 0.3 of the conditional scale, which is designed to fail.

The narrow proposal's weights have heavy right tails. The Pareto `k` names the subjects, the tail
probe (a Student's t with three degrees of freedom on its own stream) finds the estimate wrong by
many standard errors, and the evaluation is not qualified.

<!-- diagnostics:start -->
| proposal (1000 draws) | qualified | estimate minus AGQ-15 (nats) | smallest effective sample size | largest Pareto k | above k = 0.67 | tail probe (nats) | mode probe (nats) |
|---|---|---:|---:|---:|---:|---:|---:|
| Student's t, 4 degrees of freedom, at the conditional covariance | yes | -0.016 ± 0.022 | 925 | -0.87 | 0 of 8 | +0.017 ± 0.034 | +0.051 ± 0.031 |
| normal at 0.3 of the conditional scale (designed to fail) | no | +2.726 ± 0.297 | 35 | 0.92 | 5 of 8 | -2.669 ± 0.331 | -1.673 ± 0.769 |
<!-- diagnostics:end -->

The reported standard error's coverage: 60 independent seeds of the covering proposal at 300 draws,
against the 15-node quadrature value (the page fails below 52 of 60, about three binomial standard
deviations under the 57 expected):

<!-- coverage:start -->
| seeds | draws each | within estimate ± 1.96 SE of AGQ-15 | share |
|---:|---:|---:|---:|
| 60 | 300 | 58 | 0.967 |
<!-- coverage:end -->

![Pareto k and effective sample size by subject under both proposals, and the coverage z-scores](assets/diagnostics.png)

## 5. Recovery over seeds and policies (on demand)

`just on-demand importance-em-recovery` runs every policy over ten seeds on both nonlinear
fixtures, every seed in the denominators, and writes `reports/recovery.json`; its figure is
`assets/recovery.png`.

<!-- recovery:start -->
Run at `241c9bc3`.

**parent-metabolite chain, two effects, two endpoints, 24 subjects** (distances in the Laplace fit's standard errors).

| policy | seeds | failed | stationary | median rms distance (SE) | largest (SE) | median Laplace evaluations | median draws evaluated |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mode_curvature` | 10 | 0 | 10 | 0.018 | 0.033 | 30 | 588192 |
| `moment_adaptation` | 10 | 0 | 10 | 0.024 | 0.042 | 2 | 543768 |
| `hybrid` | 10 | 0 | 9 | 0.024 | 0.036 | 7 | 654240 |
| Laplace fit |  |  |  | 0.060 |  |  |  |

The other stops, all at their last accepted iterate: `draw_budget`: `hybrid` seed 7.

**one effect, two records per subject, skewed** (distances in chart units: the Laplace fit's observed Hessian has no Cholesky factor).

| policy | seeds | failed | stationary | median rms distance (chart units) | largest (chart units) | median Laplace evaluations | median draws evaluated |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mode_curvature` | 10 | 0 | 8 | 0.068 | 0.100 | 12 | 113560 |
| `moment_adaptation` | 10 | 0 | 8 | 0.063 | 0.104 | 2 | 84248 |
| `hybrid` | 10 | 0 | 7 | 0.063 | 0.101 | 3 | 94688 |
| Laplace fit |  |  |  | 6.383 |  |  |  |

The other stops, all at their last accepted iterate: `draw_budget`: `hybrid` seeds 7, 8, 9; `draw_budget`: `mode_curvature` seeds 5, 7; `draw_budget`: `moment_adaptation` seeds 8, 10.
<!-- recovery:end -->

## 6. Against nlmixr2's importance-sampling EM (on demand)

`just on-demand importance-em-nlmixr2` fits the chain fixture of section 3 from the same start with
nlmixr2est's `imp` and `impmap` over five seeds, and MANTRA's stage over the same five. Every
estimate is compared with MANTRA's 7-node adaptive Gauss-Hermite fit in the Laplace fit's standard
errors. Only the model, the data and the start are matched. Each method runs on its own defaults,
recorded below as read back from nlmixr2's control objects, so this compares default
configurations estimating one maximum-likelihood estimate. It is not a ranking, and no
compatibility with nlmixr2 or NONMEM is claimed. The figure is `assets/nlmixr2.png`.

<!-- nlmixr2:start -->
Run at `241c9bc3` with R 4.6.1, nlmixr2 7.0.1, nlmixr2est 7.0.2, rxode2 5.1.6.

| method | seeds | failed | median rms distance from AGQ-7 (Laplace SE) | range |
|---|---:|---:|---:|---|
| MANTRA `importance-em`, `hybrid` | 5 | 0 | 0.021 | 0.015 to 0.024 |
| MANTRA `importance-em`, `mode_curvature` | 5 | 0 | 0.016 | 0.011 to 0.019 |
| nlmixr2est `imp` | 5 | 0 | 0.036 | 0.016 to 0.059 |
| nlmixr2est `impmap` | 5 | 0 | 0.021 | 0.018 to 0.037 |
| MANTRA Laplace fit |  |  | 0.060 |  |

What nlmixr2 ran with, read back from its control objects:

- `imp`: `isample` 300, `nIter` 100, `mapIter` 0, `gamma` 1, `gammaMethod` "auto", `gammaRule` "target", `df` 0, `auto` true, `iscaleMin` 0.1, `iscaleMax` 10, `iaccept` 0.4, `nConvWindow` 20, `muModel` "lin", `qr` false, `sir` false
- `impmap`: `isample` 300, `nIter` 100, `mapIter` 1, `gamma` 1, `gammaMethod` "auto", `gammaRule` "target", `df` 0, `auto` true, `iscaleMin` 0.1, `iscaleMax` 10, `iaccept` 0.4, `nConvWindow` 20, `muModel` "lin", `qr` false, `sir` false

What MANTRA ran with: 300 starting draws, a Student's t proposal, ascent alpha 0.25, beta 0.25, tolerance 0.001, up to 60 iterates.
<!-- nlmixr2:end -->

## Reproduce

```sh
cargo build --release -p mantra-fit --example importance_em_evidence
just importance-em                      # this page, every commit (about 80 s)
just on-demand importance-em-recovery   # section 5
just on-demand importance-em-nlmixr2    # section 6 (needs R with nlmixr2)
cargo test -p mantra-fit --test importance_em --test importance_sampling --test stochastic_parallel_invariance
cargo test -p mantra-engine --test importance_draws
```
