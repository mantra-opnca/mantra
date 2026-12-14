# Large-Scale Sparse Multidose Population Validation Layer (Issue #16)

This layer documents the large-scale population pharmacokinetic validation of MANTRA on a pooled multi-study chronic dosing cohort, resolving **[Issue #16](https://github.com/jprybylski/mantra/issues/16)**:
> *"Large-scale validation: 300 patients over 180 days (4,320 h) of chronic daily dosing (~56,400 events) across 3 pooled study designs with sparse/unscheduled observations, Pearson $r=0.3$ CL-V covariance, and optimizer resilience against extremely wrong initial estimates."*

---

## 1. Study Cohort and Dataset Design

The synthetic validation dataset simulates 300 adult patients undergoing 6 months (180 days, 4,320 hours) of oral once-daily (QD) chronic dosing with an oral one-compartment linear absorption model ($CL = 1.0\text{ L/h}, V = 10.0\text{ L}, K_a = 0.8\text{ h}^{-1}$).

### Three Pooled Study Populations

<!-- generated:design:begin -->
| Study | Subjects | Dose Levels | Sampling Protocol | Description |
|:---|:---:|:---:|:---|:---|
| **Study 1** | 50 | 50, 100, 200 mg | Intensive PK day 1 and 90 + monthly troughs | Rich Phase 1/2a pharmacokinetic characterization |
| **Study 2** | 100 | 100, 200 mg | Jittered clinical visit troughs | Moderate clinical Phase 2b outpatient monitoring |
| **Study 3** | 150 | 100 mg | Sparse opportunistic 2-4 random unscheduled samples | Real-world / Phase 3 sparse observational sampling |
<!-- generated:design:end -->

### Cohort Summary Statistics:
<!-- generated:cohort:begin -->
- **Total Subjects**: 300
- **Total Dosing Events**: 54,300 (181 QD doses per subject over 4,320 h)
- **Total Observation Events**: 2,101 (rich + trough + opportunistic)
- **Total Canonical Event Records**: **56,401**
- **Binding Fidelity**: 100% (56,401 CSV rows map 1:1 to canonical event records, binding status `success`, validated via `mantra bind-data`)
<!-- generated:cohort:end -->

---

## 2. Parameter Covariance & Random Effects

Inter-individual variability (IIV) is parameterized on the unconstrained product manifold using row-major log-Cholesky coordinates for the symmetric positive-definite covariance matrix $\Omega$:

$$\Omega_{\text{truth}} = \begin{bmatrix} \omega_{CL}^2 & \operatorname{Cov}(\eta_{CL}, \eta_V) & 0 \\ \operatorname{Cov}(\eta_{CL}, \eta_V) & \omega_V^2 & 0 \\ 0 & 0 & \omega_{Ka}^2 \end{bmatrix} = \begin{bmatrix} 0.090 & 0.018 & 0.000 \\ 0.018 & 0.040 & 0.000 \\ 0.000 & 0.000 & 0.040 \end{bmatrix}$$

- **Clearance Variability**: $\omega_{CL} = \sqrt{0.09} = 0.30$ (30% CV)
- **Volume Variability**: $\omega_V = \sqrt{0.04} = 0.20$ (20% CV)
- **Absorption Variability**: $\omega_{Ka} = \sqrt{0.04} = 0.20$ (20% CV)
<!-- generated:pearson:begin -->
- **Pearson Correlation**:
  $$r = \frac{\operatorname{Cov}(\eta_{CL}, \eta_V)}{\omega_{CL} \omega_V} = \frac{0.018}{0.30 \times 0.20} = \mathbf{0.300}$$
<!-- generated:pearson:end -->

---

## 3. Robustness from 5 Extreme Starting Estimate Regimes

To test optimizer resilience against adverse initialization on non-convex NLME likelihood manifolds, the model is fitted from 5 distinct parameter regimes ranging from near-truth to severely misspecified fixed effects and variance structures:

| Regime | Description | Initial Fixed Effects | Initial Residuals | Initial $\Omega$ Diagonal |
|:---|:---|:---|:---|:---|
| **`near_truth`** | Standard initial values near truth | $CL=1.2, V=9.0, K_a=0.7$ | $\sigma_{\text{add}}=0.03, \sigma_{\text{prop}}=0.12$ | $[0.10, 0.05, 0.05]$ |
| **`overestimated_10x`** | Fixed effects 10x higher than truth | $CL=10.0, V=100.0, K_a=8.0$ | $\sigma_{\text{add}}=0.20, \sigma_{\text{prop}}=0.50$ | $[0.25, 0.15, 0.15]$ |
| **`underestimated_0_1x`** | Fixed effects 0.1x lower than truth | $CL=0.10, V=1.0, K_a=0.08$ | $\sigma_{\text{add}}=0.005, \sigma_{\text{prop}}=0.02$ | $[0.04, 0.02, 0.02]$ |
| **`anisotropic_misleading`** | Inverted clearance/volume ratio | $CL=5.0, V=2.0, K_a=0.15$ | $\sigma_{\text{add}}=0.05, \sigma_{\text{prop}}=0.25$ | $[0.15, 0.08, 0.08]$ |
| **`extreme_omega`** | Massive IIV (~10x variance) | $CL=1.0, V=10.0, K_a=0.8$ | $\sigma_{\text{add}}=0.10, \sigma_{\text{prop}}=0.30$ | $[0.90, 0.40, 0.40]$ |

### Optimization Trajectories

Each regime is fitted with `natural-gradient` on every available thread for a fixed two-iteration
budget, so the final objectives are trajectory snapshots, not optima:

<!-- generated:trajectories:begin -->
| Regime | Initial NLL | Final NLL | Reduction | Iterations | CL (truth 1.0) | V (truth 10.0) | Ka (truth 0.8) | Wall clock at 14 threads (s) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `near_truth` | 1218.38 | 1156.04 | 62.35 | 2 | 1.209 | 9.18 | 0.732 | 0.18 |
| `overestimated_10x` | 5636.39 | 5520.52 | 115.87 | 2 | 8.700 | 140.20 | 0.174 | 0.55 |
| `underestimated_0_1x` | 35545.25 | 3358.09 | 32187.16 | 2 | 0.100 | 6.14 | 0.466 | 0.37 |
| `anisotropic_misleading` | 4342.79 | 2322.17 | 2020.61 | 2 | 4.884 | 1.96 | 0.148 | 0.29 |
| `extreme_omega` | 2475.75 | 1539.51 | 936.24 | 2 | 1.003 | 10.09 | 0.816 | 0.22 |
<!-- generated:trajectories:end -->

The wall clocks are machine-specific and are not portable guarantees.

### Memory Characterization

<!-- generated:memory:begin -->
A separate allocator-instrumented single-thread pass measured incremental peak live Rust heap of **13.76 MiB** for population evaluation and **13.46 MiB** for the exact full `LaplaceContinuous` gradient/observed-Hessian closure (**83.14 MiB** when its report, with one entry per source record, is asked for).
<!-- generated:memory:end -->

Its timings are discarded because allocation accounting adds overhead. The metric excludes thread
stacks, native-library allocations, allocator bookkeeping, and process RSS; raw baseline, peak, and
incremental byte counts are in the report.

### Accounting for Subject Failures and Denominator Integrity

<!-- generated:failures:begin -->
| Regime | Subjects in the objective's denominator | Evaluated subjects | Failed subjects | Unconverged conditional modes | Raw $\Delta \text{NLL}$ | Boundary diagnostics at the fitted point |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`near_truth`** | 300 | 300 | 0 | 0 | 62.35 | 0 |
| **`overestimated_10x`** | 300 | 300 | 0 | 0 | 115.87 | 1 |
| **`underestimated_0_1x`** | 300 | 300 | 0 | 0 | 32,187.16 | 0 |
| **`anisotropic_misleading`** | 300 | 300 | 0 | 0 | 2,020.61 | 2 |
| **`extreme_omega`** | 300 | 300 | 0 | 0 | 936.24 | 0 |

#### Key Observations:
1. **All 300 subjects stay in every regime's objective denominator**, so the documented NLL reduction is on the complete population; the evaluated, failed and unconverged counts are the fitted point's own population evaluation. What the fitted points' reports name is the boundary diagnostics column: `overestimated_10x`: 1 of 300 subjects has a conditional Hessian that is nearly singular against the random-effect prior at the fitted point: SUBJ-214; `anisotropic_misleading`: 2 of 300 subjects have more than one conditional mode: the searches from the warm start and from the prior mean end at different joint objectives, and the reported point keeps the lower; `anisotropic_misleading`: not converged: at the fitted point the conditional-mode searches started from the prior mean found lower modes than the warm starts the optimizer stopped on, for subject SUBJ-258, and the objective at those modes is 2322.1749966975276 where it stopped at 2324.0317167202247; its stopping test was passed on the warm modes' objective, not this one. None of these is silently converted into an exclusion.
2. Each regime runs the same two-iteration budget, so the final objectives are trajectory snapshots, not optima.
<!-- generated:failures:end -->

---

## 4. Multi-Core Scaling Evidence

For full strong scaling sweeps across thread counts (1, 2, 4, 8, 14 cores), speedup curves, parallel efficiency, and proof of bitwise numerical invariance between single-core and multi-threaded execution, see the dedicated validation layer:
- **[validation/parallel/README.md](../parallel/README.md)**

This cohort doesn't exercise a `MonteCarloScore`-tagged likelihood (no closed-form Fisher weight), so it doesn't cover issue [#229](https://github.com/jprybylski/mantra/issues/229)'s dispatch-granularity fix to `monte_carlo_score_information` and its siblings — that fix's own before/after evidence is in `validation/hidden_markov_likelihoods/README.md`, cross-referenced from `validation/parallel/README.md` §item 4.

---

## 4b. Segmented IOV at 300 subjects (issue #293)

A separate cohort, since the chronic cohort's 181 doses per subject would admit tens of thousands of
segmentations each. It has 300 subjects of the segmented IOV calibration study's base design: four
IV doses 24 h apart, each sampled at 1, 6 and 20 h, and clearance changing at up to two of the later
doses under `p(K) = (0.5, 0.3, 0.2)`. It was simulated by that study's own numpy model
(`validation/scripts/generate_segmented_iov_cohort.py`, fixtures
`validation/large_scale/fixtures/segmented_iov_cohort.*`). The fit starts from the calibration
study's start with the count law fixed at the truth's. Its thread scaling is
`validation/parallel/README.md` section 6b.

<!-- segmented-iov:start -->
300 subjects, 4800 records, 2100 admissible segmentations; true counts K = 0, 1, 2 in 160, 84 and 56 subjects. The fit converged in 10 iterations at objective 422.971, against 423.714 at the truth.

| Parameter | Truth | Estimate | Relative error |
|---|---:|---:|---:|
| CL | 4 | 3.94 | -1.5% |
| V | 20 | 20 | -0.0% |
| sigma | 0.2 | 0.2021 | +1.0% |
| omega^2 | 0.09 | 0.09887 | +9.9% |
| pi^2 | 0.09 | 0.08382 | -6.9% |
<!-- segmented-iov:end -->

## 5. Reproducibility

```bash
# Generate the 300-patient dataset
python3 validation/scripts/generate_sparse_multidose_study.py

# Verify 1:1 CSV data binding
mantra bind-data validation/large_scale/fixtures/sparse_multidose_study.binding.json validation/large_scale/fixtures/sparse_multidose_study.csv --output validation/large_scale/fixtures/sparse_multidose_study.events.json

# Execute validation and benchmark suite
cargo run --release -p mantra-fit --example large_scale_sparse_multidose_validation

# Generate visual diagnostics and re-render this README's measured tables
python3 validation/scripts/plot_parallel_scaling.py
python3 validation/scripts/render_parallel_readmes.py .
```

---

## History

- 2026-09-18 (issue #190, damped-Newton ratchet fix; `9b2ea40d`, `52a0b20b`): the five robustness fits took 8.9, 13.4, 30.9,
  36.5 and 9.9 s before the fix, because conditional-mode solves that now converge in roughly ten
  iterations hit the 200-iteration cap; 173, 114, 61, 183 and 113 subjects' conditional modes were
  unconverged during them, so both initial and final objectives were evaluated at non-stationary
  etas. `underestimated_0_1x` and `anisotropic_misleading` descended 8.5x and 2.8x further within
  the two-iteration budget after the fix; `overestimated_10x` and `extreme_omega` ended at higher
  (worse) objectives than the earlier report, and the rerun did not separate the trajectory effect
  from the mode-convergence effect. Superseded by the trajectories above; see git history of
  `reports/large_scale_validation_benchmark.json` before `d80feb17`.
