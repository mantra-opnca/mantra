# Simulation-based calibration of the posterior samplers (issue #304)

If a sampler draws from the posterior it claims to, then for parameters drawn from the prior and
data drawn from the model at those parameters, the rank of each true value among the posterior
draws is uniform (Talts et al. 2018; Modrák et al. 2023). This layer checks that for both samplers,
`nuts` and `metropolis-gibbs`, on a nonlinear model, through `mantra fit` itself. It also checks that
the test can fail: a control fitted under a mis-stated prior must not calibrate.

<!-- provenance:start -->
<!-- provenance:end -->

The every-commit slice is [`README.smoke.md`](README.smoke.md): Metropolis-within-Gibbs and the
control at a few replicates each, the same schedule, no NUTS. It guards the pipeline and the oracle.
It is too small to test uniformity.

## Preregistration

Fixed before the first full run (this section is committed with the smoke tier, and the full run
reads it as it stands):

- **Model.** `fixtures/iv_bolus.model.json`: one-compartment IV bolus, `CL_i = CL exp(eta_CL)`,
  `V_i = V exp(eta_V)`, a dense 2 x 2 Omega and a proportional error. Eight subjects are each given
  100 mg at time 0 and sampled at 0.25, 1, 2, 4, 8 and 12 h.
- **Prior.** On the natural measure:
  - lognormal on CL (log-mean `ln 4`), V (`ln 20`) and the residual SD (`ln 0.1`), each with
    log-sd 0.3;
  - an inverse-Wishart on Omega, `mode` convention, `M = diag(0.1, 0.1)`, 10 degrees of freedom.
  The model is defined on the prior's whole support.
- **Generator.** NumPy and SciPy only, sharing no code with MANTRA. Replicate `r` draws from its own
  stream `(2304, r)`: the parameters from the prior (`scipy.stats.invwishart` with `scale = (df + q +
  1) M`), each subject's effects, and the data from the closed form.
- **Sampling.** `mantra fit --optimizer <sampler> --population-objective bayesian-joint-continuous`.
  Each replicate runs 4 chains, every chain started at a prior draw (`start: prior`), sampler seed
  `10000 + r`:
  - NUTS: 1000 warm-up and 1000 kept transitions, every 40th kept draw;
  - Metropolis-within-Gibbs (and the control): 1000 warm-up and 4000 kept transitions, every 160th.
    Its residual SD mixes more slowly per transition, and a transition costs far less.
- **Ranks.** Ten quantities: the six chart coordinates, Omega's three natural cells and the
  observation log-likelihood at the true effects. Each is ranked among the first 99 thinned draws
  (chains in order), giving ranks 0 to 99. The log-likelihood is a data-dependent test
  quantity (Modrák et al. 2023), and its value at a draw is the stage's own observation term, which
  the oracle recomputes at the first draw of every replicate.
- **Arms.**
  - Metropolis-within-Gibbs at 1000 replicates.
  - NUTS at 1000 replicates.
  - The control: Metropolis-within-Gibbs on the same datasets, with the inverse-Wishart read as
    `nwpri`, `Psi = df M`, where the data were drawn with `Psi = (df + q + 1) M`.
- **Criterion.** For each quantity, the rank ECDF's smallest two-sided binomial tail probability
  over the evaluation points `k / 100` (Säilynoja et al. 2022). It is tested against the
  simultaneous level gamma for a family-wise 0.01 over the ten quantities, found from 4000
  simulated uniform samples of the same size.
  - Each sampler passes when no quantity falls below gamma.
  - The control passes as a control when at least one does.
  - The chi-square over twenty bins is reported and not used.
- **Denominators.**
  - A replicate whose sample is not qualified keeps its ranks: dropping it would condition on the
    data. The table counts it.
  - A fit that fails is counted and named, and has no ranks. Any failed fit fails the study.

## Setup

<!-- setup:start -->
<!-- setup:end -->

## The arms

<!-- arms:start -->
<!-- arms:end -->

## Uniformity

<!-- uniformity:start -->
<!-- uniformity:end -->

## Figures

Each panel shows a quantity's rank ECDF minus the uniform CDF, with the simultaneous band at the
preregistered level. The histograms put twenty bins of the ranks against one bin's 99% binomial
range.

<!-- figures:start -->
<!-- figures:end -->

## Reproducing

```sh
just posterior-sbc-smoke          # every commit: README.smoke.md
just on-demand posterior-sbc      # this page
```

<!-- evidence-tier: full -->
