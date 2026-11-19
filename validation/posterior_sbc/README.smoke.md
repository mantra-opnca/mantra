# Simulation-based calibration of the posterior samplers (issue #304)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just posterior-sbc`; a smoke run never writes it.

<!-- provenance:start -->
Every-commit slice, rerun by `just validation`.
<!-- provenance:end -->

<!-- setup:start -->
One-compartment IV bolus (`validation/posterior_sbc/fixtures/iv_bolus.model.json`), 8 subjects sampled at 0.25, 1, 2, 4, 8, 12 h. Per replicate, 4 chains started at prior draws: `nuts` 1000 warm-up and 1000 kept transitions, every 40th; `metropolis-gibbs` 1000 warm-up and 4000 kept transitions, every 160th kept draw of each chain; the first 99 of those ranked against the truth. Replicates: Metropolis-within-Gibbs 12, control 12. NumPy 1.26.4, SciPy 1.13.1.
<!-- setup:end -->

<!-- arms:start -->
| arm | replicates | ranked | fits failed | unqualified (kept) | replicates with a divergence after warm-up (divergences) | failed gradients or proposals after warm-up, all replicates | smallest bulk ESS: least / median | log-likelihood against the oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Metropolis-within-Gibbs | 12 | 12 | 0 | 2 | 0 (0) | 1 | 1409 / 1972 | 8.5e-15 |
| control: `metropolis-gibbs` reading the inverse-Wishart as `nwpri` | 12 | 12 | 0 | 1 | 0 (0) | 1 | 1242 / 2052 | 1.2e-14 |
<!-- arms:end -->

<!-- uniformity:start -->
Each cell: the smallest two-sided binomial tail probability of the rank ECDF over the evaluation points (Säilynoja et al. 2022). A quantity fails below the simultaneous level gamma for a family-wise 0.01 over the 10 quantities (3.17e-04 at 12 replicates); the chi-square over twenty bins is reported beside it, not used.

| quantity | Metropolis-within-Gibbs | control: `metropolis-gibbs` reading the inverse-Wishart as `nwpri` |
|---|---:|---:|
| `log_CL` | 0.145 (chi-square p 0.52) | 0.0785 (chi-square p 0.52) |
| `log_V` | 0.315 (chi-square p 0.74) | 0.275 (chi-square p 0.74) |
| `log_SIGMA_PROP` | 0.0747 (chi-square p 0.74) | 0.236 (chi-square p 0.52) |
| `omega_0_0` | 0.15 (chi-square p 0.74) | 0.036 (chi-square p 0.32) |
| `omega_1_0` | 0.128 (chi-square p 0.52) | 0.112 (chi-square p 0.32) |
| `omega_1_1` | 0.376 (chi-square p 0.52) | 0.0869 (chi-square p 0.32) |
| `omega_variance[ETA_CL]` | 0.15 (chi-square p 0.74) | 0.036 (chi-square p 0.32) |
| `omega_covariance[ETA_V,ETA_CL]` | 0.0326 (chi-square p 0.52) | 0.0455 (chi-square p 0.52) |
| `omega_variance[ETA_V]` | 0.265 (chi-square p 0.74) | 0.0462 (chi-square p 0.91) |
| `log_likelihood` | 0.327 (chi-square p 0.74) | 0.185 (chi-square p 0.74) |
<!-- uniformity:end -->

<!-- figures:start -->
![ECDF differences](assets/ecdf-smoke.png)

![The control](assets/ecdf_control-smoke.png)

![Rank histograms](assets/ranks-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
