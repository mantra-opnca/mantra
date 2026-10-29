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
Not yet run: `just on-demand occasion-first-order-kernels`.
<!-- kernels:end -->

![Laplace-stage iterations by arm](assets/laplace_iterations.png)

## The K = 181 cohort

The every-dose Ka model of [`../iov_fitting`](../iov_fitting/README.md) section 5 (300 subjects,
181 doses each, 184 latent coordinates per subject, data simulated with no IOV), through the
staged and Pi-kept-declared pipelines (`validation/scripts/occasion_first_order_k181.py`), against
the direct fit committed there.

<!-- k181:start -->
Not yet run: `just on-demand occasion-first-order-k181`.
<!-- k181:end -->

Reproduce: `just on-demand occasion-first-order-kernels` (a few minutes) and
`just on-demand occasion-first-order-k181` (about an hour); `just render` renders this page from
`reports/pipeline_kernels.json` and `reports/pipeline_k181.json`.
