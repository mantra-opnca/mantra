# The first-order law of an occasion-level plan as a recovery stage (issue #315)

Issue #315 let `mantra fit-pipeline` run on occasion- and group-level plans
([`docs/fit-pipeline.md`](../../docs/fit-pipeline.md)), and extended `FirstOrderGaussianContinuous`
to occasion-level effects: each subject's latent vector `[eta; kappa_0; ...; kappa_{K-1}]` is
linearized at zero, and

```text
V_i = J_i blockdiag(Omega, Pi x K, Rho x M) J_i^T + R_i
```

([`docs/first-order-recovery.md`](../../docs/first-order-recovery.md)). Its value, score and Fisher
agree with an independent 50-digit oracle on two occasion fixtures, one with drug carried between
occasions and one with a correlated two-effect Pi
([`../first_order_gaussian`](../first_order_gaussian/README.md), `oral_occasion_cl` and
`oral_occasion_ka_v`). This page measures what the law is for: a cheap stage ahead of the occasion
fit (`rtr[occasion; warm_start_with_predictor]`).

## Five kernels, two starts

Issue #100's occasion recovery data ([`../occasion_kernels`](../occasion_kernels/README.md)): five
kernels, 36 subjects each, three doses, an occasion at every dose, `omega^2 = 0.04`, `pi^2 = 0.09`,
simulated by an independent RK4 integrator. Each start sets every structural parameter to 1.3x
(`near`) or 2.5x (`far`) its true value, `pi^2 = 0.2` and the residual SD to twice the truth. Three
arms per start, each one `run_pipeline` request (`crates/mantra-fit/examples/occasion_first_order_pipeline.rs`):

- **direct**: the occasion fit alone;
- **staged**: `full-fisher-rao-trust-region` on the first-order law, then the same occasion fit from
  everything the estimate transfer writes;
- **Pi kept declared**: the same, with the transfer restricted (`only`) to the fixed effects, the
  residual SD and Omega, so Pi starts the occasion fit at its declared value.

<!-- kernels:start -->
Computed at `86f876975c` (clean tree); 36 subjects per kernel, true `pi^2 = 0.09`, staged Laplace stage faster than direct on 10 of 10 cases.

| kernel | start | direct: converged, iterations | direct: objective | first-order: iterations, pi^2 | staged: converged, iterations | staged: objective - direct | staged: pi^2 | Pi kept declared: converged, iterations | Pi kept declared: objective - direct | Pi kept declared: pi^2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `michaelis_menten` | near (1.3x) | yes, 28 | 446.8381 | 16, 0.0888 | yes, 15 | -6.14e-05 | 0.0911 | yes, 14 | -6.21e-05 | 0.0911 |
| `michaelis_menten` | far (2.5x) | yes, 27 | 849.7488 | 42, 0.121 | yes, 9 | -2.39e-08 | 0.116 | yes, 15 | -4.56e-08 | 0.116 |
| `zero_order` | near (1.3x) | yes, 18 | 274.1171 | 10, 0.0897 | yes, 6 | +9.31e-07 | 0.0939 | yes, 11 | -1.49e-08 | 0.0939 |
| `zero_order` | far (2.5x) | **no**, 75 | 590.5447 | 15, 1.26e-306 | yes, 5 | -1.77e+02 | 1.26e-306 | yes, 9 | -3.16e+02 | 0.0939 |
| `mammillary` | near (1.3x) | yes, 34 | 289.6023 | 16, 0.0992 | yes, 11 | +4.63e-09 | 0.107 | yes, 9 | +1.12e-06 | 0.107 |
| `mammillary` | far (2.5x) | yes, 69 | 289.6023 | 35, 0.0992 | yes, 11 | -6.04e-07 | 0.107 | yes, 9 | +5.09e-07 | 0.107 |
| `matrix_exponential` | near (1.3x) | yes, 14 | 1260.8058 | 12, 0.0934 | yes, 11 | -5.07e-07 | 0.1 | yes, 10 | -3.70e-07 | 0.1 |
| `matrix_exponential` | far (2.5x) | yes, 26 | 1260.8058 | 20, 0.0934 | yes, 11 | -6.45e-09 | 0.1 | yes, 10 | +1.30e-07 | 0.1 |
| `transit` | near (1.3x) | yes, 21 | 358.7685 | 19, 0.0942 | yes, 14 | +4.67e-05 | 0.0911 | yes, 18 | +6.12e-11 | 0.0911 |
| `transit` | far (2.5x) | yes, 21 | 364.2144 | 33, 0.141 | yes, 9 | +3.59e-06 | 0.137 | yes, 10 | +3.59e-06 | 0.137 |
<!-- kernels:end -->

![Laplace-stage iterations by arm](assets/laplace_iterations.png)

What the table shows:

- **Where the direct fit converged** (nine of ten cases), both staged arms converge to its objective
  within `1e-4` nats, and the Pi-kept-declared arm within `1e-6` of it relative. The staged
  Laplace stage needs fewer iterations in every case, and the far mammillary start drops from 69
  to 11. The first-order stage estimates `pi^2` between 0.089 and 0.14 against a true 0.09, so it
  hands the occasion fit a usable Pi.
- **Zero-order elimination from the far start** is the case the stage is for, and the case that
  shows its limit. The direct occasion fit spends its 75 iterations without converging. The
  first-order stage recovers the structural parameters but drives `pi^2` to the chart's floor
  (`1.3e-306`). Its law linearizes every kappa at zero, and for a dose that saturates the
  zero-order rate the occasion effect has no first-order footprint. Handed that Pi, the Laplace
  stage converges at once at a point 177 nats worse than the truth's basin, with Pi still
  collapsed: its metric carries no information on a variance at zero. Keeping Pi at its declared
  value and transferring everything else reaches the near start's optimum (274.1171, `pi^2 = 0.094`)
  in nine iterations. Whenever the first-order stage reports a variance it collapsed, restrict the
  transfer with `only` so that variance keeps its declared value
  ([`docs/fit-pipeline.md`](../../docs/fit-pipeline.md)).
- **Michaelis-Menten and transit from the far start** converge in all three arms to worse optima
  than from the near start (849.75 against 446.84, and 364.21 against 358.77). The staged arms find
  the same optimum the direct fit finds. A first-order stage changes where the Laplace stage
  starts, not which basin a far start lies in; that question belongs to a global search
  ([`docs/global-start.md`](../../docs/global-start.md)).

## The K = 181 cohort

The every-dose Ka model of [`../iov_fitting`](../iov_fitting/README.md) section 5 (300 subjects,
181 doses each, 184 latent coordinates per subject, data simulated with no IOV), through the
staged and Pi-kept-declared pipelines (`validation/scripts/occasion_first_order_k181.py`), against
the direct fit committed there.

<!-- k181:start -->
Computed at `86f876975c` (clean tree); the direct fit at `41e41baae3`.

|  | direct (`validation/iov_fitting` section 5) | staged | staged, Pi kept declared |
|---|---:|---:|---:|
| iterations | 59 | 16 first-order + 32 Laplace (converged) | 16 first-order + 35 Laplace (converged) |
| objective | 1061.2504 | 1061.2504 | 1061.2504 |
| `pi^2` | 0.003656 | 0.002877 then 0.003656 | 0.002877 then 0.003656 |
| wall time (min) | 49.2 | 26.0 | 27.6 |
<!-- k181:end -->

Both staged pipelines converge to the direct fit's objective within `4e-7` nats, and agree with
its estimates to six or more digits. The staged pipeline takes 26 min, about half the direct
fit's 49. The first-order stage itself takes 22 s, about 1.4 s per iteration over 300 subjects.
It already puts `pi^2` within 25% of the Laplace estimate, so here keeping Pi declared gains
nothing (35 Laplace iterations against 32).

Reproduce: `just on-demand occasion-first-order-kernels` (a few minutes) and
`just on-demand occasion-first-order-k181` (about an hour); `just render` renders this page from
`reports/pipeline_kernels.json` and `reports/pipeline_k181.json`.
