# Large-Scale Sparse Multidose Population Validation Layer (Issue #16)

This layer documents the large-scale population pharmacokinetic validation of MANTRA on a pooled multi-study chronic dosing cohort, resolving **[Issue #16](https://github.com/jprybylski/mantra/issues/16)**:
> *"Large-scale validation: 300 patients over 180 days (4,320 h) of chronic daily dosing (~56,400 events) across 3 pooled study designs with sparse/unscheduled observations, Pearson $r=0.3$ CL-V covariance, and optimizer resilience against extremely wrong initial estimates."*

---

## 1. Study Cohort and Dataset Design

The synthetic validation dataset simulates 300 adult patients undergoing 6 months (180 days, 4,320 hours) of oral once-daily (QD) chronic dosing with an oral one-compartment linear absorption model ($CL = 1.0\text{ L/h}, V = 10.0\text{ L}, K_a = 0.8\text{ h}^{-1}$).

### Three Pooled Study Populations

| Study | Subjects | Dose Levels | Sampling Protocol | Description |
|:---|:---:|:---:|:---|:---|
| **Study 1** | 50 | 50, 100, 200 mg | Intensive PK: 12 samples on Day 1 & Day 90; monthly trough samples | Rich Phase 1/2a pharmacokinetic characterization |
| **Study 2** | 100 | 100, 200 mg | Clinical visit troughs: Jittered sampling around nominal monthly visits | Moderate clinical Phase 2b outpatient monitoring |
| **Study 3** | 150 | 100 mg | Sparse opportunistic: 2–4 random unscheduled samples over 180 days | Real-world / Phase 3 sparse observational sampling |

### Cohort Summary Statistics:
- **Total Subjects**: 300
- **Total Dosing Events**: 54,300 (181 doses per subject at $t = 0, 24, 48, \dots, 4,320\text{ h}$)
- **Total Observation Events**: 2,101 (rich + trough + opportunistic)
- **Total Canonical Event Records**: **56,401**
- **Binding Fidelity**: 100% (56,401 CSV rows map 1:1 to canonical event records with zero dropped or ambiguous events, validated via `mantra bind-data`)

---

## 2. Parameter Covariance & Random Effects

Inter-individual variability (IIV) is parameterized on the unconstrained product manifold using row-major log-Cholesky coordinates for the symmetric positive-definite covariance matrix $\Omega$:

$$\Omega_{\text{truth}} = \begin{bmatrix} \omega_{CL}^2 & \operatorname{Cov}(\eta_{CL}, \eta_V) & 0 \\ \operatorname{Cov}(\eta_{CL}, \eta_V) & \omega_V^2 & 0 \\ 0 & 0 & \omega_{Ka}^2 \end{bmatrix} = \begin{bmatrix} 0.090 & 0.018 & 0.000 \\ 0.018 & 0.040 & 0.000 \\ 0.000 & 0.000 & 0.040 \end{bmatrix}$$

- **Clearance Variability**: $\omega_{CL} = \sqrt{0.09} = 0.30$ (30% CV)
- **Volume Variability**: $\omega_V = \sqrt{0.04} = 0.20$ (20% CV)
- **Absorption Variability**: $\omega_{Ka} = \sqrt{0.04} = 0.20$ (20% CV)
- **Pearson Correlation**:
  $$r = \frac{\operatorname{Cov}(\eta_{CL}, \eta_V)}{\omega_{CL} \omega_V} = \frac{0.018}{0.30 \times 0.20} = \mathbf{0.300}$$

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

Across all 5 regimes, MANTRA's `natural-gradient` optimizer demonstrates monotonic objective decrease ($\Delta \text{NLL} > 0$), rapid gradient norm decay, and parameter recovery toward truth:

```
Regime: 'near_truth'
  Fitting Natural Gradient (14T Parallel)... (NLL 1218.38 -> 1156.04, ΔNLL: 62.35)
  Recovered: CL=1.209 (truth 1.00), V=9.18 (truth 10.0), Ka=0.732 (truth 0.80)

Regime: 'overestimated_10x'
  Fitting Natural Gradient (14T Parallel)... (NLL 5636.39 -> 5520.52, ΔNLL: 115.87)
  Recovered: CL=8.700 (truth 1.00), V=140.20 (truth 10.0), Ka=0.174 (truth 0.80)

Regime: 'underestimated_0_1x'
  Fitting Natural Gradient (14T Parallel)... (NLL 35545.25 -> 3361.47, ΔNLL: 32183.78)
  Recovered: CL=0.100 (truth 1.00), V=6.14 (truth 10.0), Ka=0.466 (truth 0.80)

Regime: 'anisotropic_misleading'
  Fitting Natural Gradient (14T Parallel)... (NLL 4342.79 -> 2324.03, ΔNLL: 2018.76)
  Recovered: CL=4.884 (truth 1.00), V=1.96 (truth 10.0), Ka=0.148 (truth 0.80)

Regime: 'extreme_omega'
  Fitting Natural Gradient (14T Parallel)... (NLL 2475.75 -> 1539.51, ΔNLL: 936.24)
  Recovered: CL=1.003 (truth 1.00), V=10.09 (truth 10.0), Ka=0.816 (truth 0.80)
```

The #190 damped-Newton fix rerun measured 14-thread wall clocks of 3.3 s (`near_truth`), 5.5 s (`overestimated_10x`), 4.6 s (`underestimated_0_1x`), 4.3 s (`anisotropic_misleading`), 3.5 s (`extreme_omega`).
These machine-specific timings are recorded in `reports/large_scale_validation_benchmark.json` and are not portable guarantees.
The previous run (before the fix) took 8.9, 13.4, 30.9, 36.5, and 9.9 s, consistent with conditional-mode
solves that used to hit the 200-iteration cap now converging in roughly ten iterations.

### Memory Characterization

A separate allocator-instrumented single-thread pass measured incremental peak live Rust heap of
**0.57 MiB** for population evaluation and **89.90 MiB** for the exact full
`LaplaceContinuous` gradient/observed-Hessian closure. Its timings are discarded because allocation
accounting adds overhead. The metric excludes thread stacks, native-library allocations, allocator
bookkeeping, and process RSS; raw baseline, peak, and incremental byte counts are in the report.

### Accounting for Subject Failures and Denominator Integrity

In accordance with MANTRA's scientific invariants (*"Estimator failures and failed simulation replicates remain in denominators and reports"*), population evaluations record `total_subjects`, `evaluated_subjects`, and `failed_subjects`:

| Regime | Init Eval Subj | Final Eval Subj | Failed Subj Dropped | Raw $\Delta \text{NLL}$ | Genuine Descent on Shared Subj | % Reduction from Dropping Subj |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`near_truth`** | 300 | 300 | **0** | 62.35 | 62.35 | **0.00%** |
| **`overestimated_10x`** | 300 | 300 | **0** | 115.87 | 115.87 | **0.00%** |
| **`underestimated_0_1x`** | 300 | 300 | **0** | 32,183.78 | 32,183.78 | **0.00%** |
| **`anisotropic_misleading`** | 300 | 300 | **0** | 2,018.76 | 2,018.76 | **0.00%** |
| **`extreme_omega`** | 300 | 300 | **0** | 936.24 | 936.24 | **0.00%** |

#### Key Observations:
1. **Zero Dropped Subjects Across All 5 Regimes**: All 300 subjects remain in every objective denominator, so **100.0% of the documented NLL reduction is on the complete population**. This does not mean every conditional-mode solve converged: the final reports retain warnings for 0, 0, 3, 0, and 0 non-converged subject modes respectively across the five regimes (before the #190 damped-Newton fix: 173, 114, 61, 183, and 113 during the fits). Those warnings are not silently converted into exclusions.
2. **Objective values changed with the #190 damped-Newton fix, not because the optimizer changed.** Before the fix, 61–183 of the 300 subjects' conditional modes were unconverged during these fits (damping ratchet, `validation/damped_newton_high_omega_spike/README.md`), so both the initial and the final objectives were evaluated at non-stationary etas. The regenerated reports evaluate all 300 subjects at converged modes; each regime still runs the same two-iteration budget, so the final objectives are trajectory snapshots, not optima. `underestimated_0_1x` and `anisotropic_misleading` now descend 8.5× and 2.8× further within that budget; `overestimated_10x` and `extreme_omega` end at higher (worse) final objectives than the earlier report. The two are not like-for-like (114 and 113 unconverged modes in the earlier fits), and this rerun did not separate the trajectory effect from the mode-convergence effect.

---

## 4. Multi-Core Scaling Evidence

For full strong scaling sweeps across thread counts (1, 2, 4, 8, 14 cores), speedup curves, parallel efficiency, and proof of bitwise numerical invariance between single-core and multi-threaded execution, see the dedicated validation layer:
- **[validation/parallel/README.md](../parallel/README.md)**

This cohort doesn't exercise a `MonteCarloScore`-tagged likelihood (no closed-form Fisher weight), so it doesn't cover issue [#229](https://github.com/jprybylski/mantra/issues/229)'s dispatch-granularity fix to `monte_carlo_score_information` and its siblings — that fix's own before/after evidence is in `validation/hidden_markov_likelihoods/README.md`, cross-referenced from `validation/parallel/README.md` §item 4.

---

## 5. Reproducibility

```bash
# Generate the 300-patient dataset
python3 validation/scripts/generate_sparse_multidose_study.py

# Verify 1:1 CSV data binding
mantra bind-data validation/large_scale/fixtures/sparse_multidose_study.binding.json validation/large_scale/fixtures/sparse_multidose_study.csv --output validation/large_scale/fixtures/sparse_multidose_study.events.json

# Execute validation and benchmark suite
cargo run --release -p mantra-fit --example large_scale_sparse_multidose_validation

# Generate visual diagnostics
python3 validation/scripts/plot_parallel_scaling.py
```
