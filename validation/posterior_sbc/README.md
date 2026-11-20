# Simulation-based calibration of the posterior samplers (issue #304)

If a sampler draws from the posterior it claims to, then for parameters drawn from the prior and
data drawn from the model at those parameters, the rank of each true value among the posterior
draws is uniform (Talts et al. 2018; Modrák et al. 2023). This layer checks that for both samplers,
`nuts` and `metropolis-gibbs`, on a nonlinear model, through `mantra fit` itself. It also checks that
the test can fail: a control fitted under a mis-stated prior must not calibrate.

<!-- provenance:start -->
Run at `278a58cd`.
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
One-compartment IV bolus (`validation/posterior_sbc/fixtures/iv_bolus.model.json`), 8 subjects sampled at 0.25, 1, 2, 4, 8, 12 h. Per replicate, 4 chains started at prior draws: `nuts` 1000 warm-up and 1000 kept transitions, every 40th; `metropolis-gibbs` 1000 warm-up and 4000 kept transitions, every 160th kept draw of each chain; the first 99 of those ranked against the truth. Replicates: Metropolis-within-Gibbs 1000, NUTS 1000, control 1000. NumPy 1.26.4, SciPy 1.13.1.
<!-- setup:end -->

## The arms

<!-- arms:start -->
| arm | replicates | ranked | fits failed | unqualified (kept) | replicates with a divergence after warm-up (divergences) | failed gradients or proposals after warm-up, all replicates | smallest bulk ESS: least / median | log-likelihood against the oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Metropolis-within-Gibbs | 1000 | 1000 | 0 | 120 | 0 (0) | 973 | 6 / 2059 | 3.9e-14 |
| NUTS | 1000 | 1000 | 0 | 298 | 294 (1446) | 0 | 11 / 1156 | 3.1e-14 |
| control: `metropolis-gibbs` reading the inverse-Wishart as `nwpri` | 1000 | 1000 | 0 | 83 | 0 (0) | 821 | 5 / 2043 | 4.0e-14 |
<!-- arms:end -->

## Uniformity

<!-- uniformity:start -->
Each cell: the smallest two-sided binomial tail probability of the rank ECDF over the evaluation points (Säilynoja et al. 2022). A quantity fails below the simultaneous level gamma for a family-wise 0.01 over the 10 quantities (2.97e-05 at 1000 replicates); the chi-square over twenty bins is reported beside it, not used.

| quantity | Metropolis-within-Gibbs | NUTS | control: `metropolis-gibbs` reading the inverse-Wishart as `nwpri` |
|---|---:|---:|---:|
| `log_CL` | 0.027 (chi-square p 0.77) | 0.0529 (chi-square p 0.83) | 0.00141 (chi-square p 0.0061) |
| `log_V` | 0.113 (chi-square p 0.18) | 0.156 (chi-square p 0.55) | 0.00299 (chi-square p 0.045) |
| `log_SIGMA_PROP` | 0.0326 (chi-square p 0.024) | 0.0714 (chi-square p 0.69) | 0.0133 (chi-square p 0.022) |
| `omega_0_0` | 0.00512 (chi-square p 0.48) | 0.00251 (chi-square p 0.23) | 2.08e-30 **fails** (chi-square p 2.1e-34) |
| `omega_1_0` | 0.0148 (chi-square p 0.095) | 0.00486 (chi-square p 0.38) | 7.4e-06 **fails** (chi-square p 0.031) |
| `omega_1_1` | 0.0248 (chi-square p 0.53) | 0.0248 (chi-square p 0.88) | 3.98e-32 **fails** (chi-square p 3.8e-33) |
| `omega_variance[ETA_CL]` | 0.00512 (chi-square p 0.48) | 0.00251 (chi-square p 0.23) | 2.08e-30 **fails** (chi-square p 2.1e-34) |
| `omega_covariance[ETA_V,ETA_CL]` | 0.0299 (chi-square p 0.46) | 0.00866 (chi-square p 0.94) | 1.29e-06 **fails** (chi-square p 1.8e-05) |
| `omega_variance[ETA_V]` | 0.0604 (chi-square p 0.98) | 0.127 (chi-square p 0.69) | 1.6e-23 **fails** (chi-square p 1e-24) |
| `log_likelihood` | 0.0624 (chi-square p 0.69) | 0.0266 (chi-square p 0.28) | 0.0889 (chi-square p 0.92) |
<!-- uniformity:end -->

## Reading

<!-- reading:start -->
- Calibrated: Metropolis-within-Gibbs and NUTS pass all 10 quantities. The control fails 6 (`omega_0_0`, `omega_1_0`, `omega_1_1`, `omega_variance[ETA_CL]`, `omega_covariance[ETA_V,ETA_CL]`, `omega_variance[ETA_V]`): reading the inverse-Wishart the other way changes the prior on Omega, and the test sees it.
- `omega_0_0` and `omega_variance[ETA_CL]` have the same ranks in every replicate: the variance is `exp(2 c)` of that coordinate, a monotone map. Both were preregistered and both are kept.
- Metropolis-within-Gibbs: 120 of 1000 samples unqualified, their ranks kept. Kinds of reason: a proposal after warm-up whose posterior could not be evaluated; an R-hat; a bulk ESS; a tail ESS.
- NUTS: 298 of 1000 samples unqualified, their ranks kept. Kinds of reason: divergent transitions after warm-up; an R-hat; a bulk ESS; a tail ESS.
- control: `metropolis-gibbs` reading the inverse-Wishart as `nwpri`: 83 of 1000 samples unqualified, their ranks kept. Kinds of reason: a proposal after warm-up whose posterior could not be evaluated; an R-hat; a bulk ESS; a tail ESS.
- A proposal whose posterior could not be evaluated is, in every reason recorded, one where a subject's predicted concentration far in the tail is so small that its proportional residual variance underflows to zero, which the zero-variance rule (issue #312) refuses. The proposal is rejected, as a Metropolis step must reject a density of zero. Gate GB decided that such a point is a density of zero, not a failure (`docs/posterior-sampling.md`, "The result"). This run predates that decision, so these samples are unqualified here. The rejection was already the step the chain took, so after the decision the Metropolis-within-Gibbs draws and ranks are the same, and only the qualification changes.
<!-- reading:end -->

## Figures

Each panel shows a quantity's rank ECDF minus the uniform CDF, with the simultaneous band at the
preregistered level. The histograms put twenty bins of the ranks against one bin's 99% binomial
range.

<!-- figures:start -->
![ECDF differences](assets/ecdf.png)

![The control](assets/ecdf_control.png)

![Rank histograms](assets/ranks.png)
<!-- figures:end -->

## Reproducing

```sh
just posterior-sbc-smoke          # every commit: README.smoke.md
just on-demand posterior-sbc      # this page
```

<!-- evidence-tier: full -->
