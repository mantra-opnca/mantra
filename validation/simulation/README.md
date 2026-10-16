# Stochastic Simulation Validation

Validation evidence for reproducible stochastic population and residual simulation with keyed RNG streams and deterministic parallel scheduling.

## Scientific Invariants Verified

1. **Keyed RNG Stream Isolation:**
   - Every subject, replicate, and stream purpose (`random_effects` vs `residual_error`) derives an isolated 32-byte seed via SHA-256 and `ChaCha8Rng`.
   - Simulating subject $S_i$ produces bitwise-identical draws regardless of population size, subject ordering, or parallel scheduling.
   - Distinct replicates $r_1 \neq r_2$ produce uncorrelated random draws.
2. **Distributional & Moment Recovery:**
   - Simulated random effects $\eta \sim \mathcal{N}(0, \Omega)$ recover the theoretical zero mean and declared $\Omega$ covariance matrix.
   - Simulated residual errors across additive, proportional, combined, and lognormal error models recover theoretical noise variances and standard normal distributions.
3. **Deterministic Parallel Scheduling & Reductions:**
   - Parallel subject execution via Rayon preserves canonical subject ordering and serial reduction accumulation.
   - Execution on different thread counts produces bitwise identical simulated datasets and population evaluations.
4. **Distinct Record State Preservation:**
   - Dosing records, missing observations, and excluded records are never transformed into noisy values.
   - Censored/BLQ observations with lower quantification limits are preserved with explicit flags.
5. **Explicit Parameter Uncertainty (issue #107):**
   - `mantra uncertainty` defaults to geometric inverse-metric covariance and Jacobian-propagated
     natural-scale SE/RSE using the full observed `LaplaceContinuous` Hessian. A request can instead
     select expected block-product information and can opt into affine or connection-aware draws.
   - `mantra simulate --parameter-uncertainty-report ...` consumes exactly one successful
     population-parameter draw per replicate without weighting, resampling, or replacing a failed
     draw. Every subject in that replicate shares the selected population parameters; individual
     random effects and residual noise retain their independent keyed streams.
   - dOFV evaluation is optional and off by default. An enabled but unqualified dOFV-CDF result is
     rejected unless the caller supplies the explicit
     `--allow-unqualified-parameter-uncertainty` opt-in. The original status and override remain
     in the result and portable run bundle.

## Diagnostics Dashboard

![Simulated population profiles with 5th/50th/95th percentile envelopes, random-effect bivariate distribution with theoretical 95% ellipse, standardized residual histogram, and moment recovery table](assets/simulation-diagnostics.png)

The dashboard is generated directly from the checked-in [simulation report](reports/oral_simulation_replicates.json) and verified via [statistical summary](reports/simulation_summary.json).

## Statistical Recovery Matrix

<!-- sim-recovery:start -->
| Parameter / quantity | Target | Empirical (ChaCha8) | Relative error / verification status |
|---|---:|---:|:---:|
| $\mathbb{E}[\eta_{\text{CL}}]$ | 0.000 | -0.0454 | PASS (\|mean\| < 0.15) |
| $\mathbb{E}[\eta_{\text{V}}]$ | 0.000 | -0.0931 | PASS (\|mean\| < 0.15) |
| $\mathbb{E}[\eta_{\text{Ka}}]$ | 0.000 | -0.0398 | PASS (\|mean\| < 0.15) |
| $\text{Var}(\eta_{\text{CL}})$ | 0.0900 | 0.1082 | +20.22% |
| $\text{Var}(\eta_{\text{V}})$ | 0.0900 | 0.1221 | +35.69% |
| $\text{Var}(\eta_{\text{Ka}})$ | 0.1600 | 0.1784 | +11.50% |
| Standardized residual mean | 0.000 | +0.002 | PASS (unbiased noise) |
| Standardized residual variance | 1.000 | 1.068 | +6.79% (PASS within 0.25) |
<!-- sim-recovery:end -->

<!-- sim-counts:start -->
The recovery matrix is computed from 10 replicates (20 unique subject-replicates, seed 20260901, ChaCha8) and 110 standardized residuals.
<!-- sim-counts:end -->

Thread invariance is not a report field: `parallel_simulation_is_bitwise_identical_across_thread_counts`
(`mantra-engine`'s `simulate.rs`) asserts that a population simulated on different thread counts is
bitwise identical, and `just check` runs it.

The parameter-uncertainty layer's checked-in evidence consists of the explicitly qualified
[source report](reports/parameter_uncertainty_source.json), the [replicate consumption
report](reports/oral_simulation_parameter_uncertainty.json), and the `parameter_uncertainty`
section of the [statistical summary](reports/simulation_summary.json). The reported spread is an
empirical draw summary, not truth-recovery evidence. The independent NumPy/SciPy oracle under
`validation/geometric_uncertainty/` verifies whitening, transformations, summaries, dOFV values,
and the one-sided finite-sample qualification without sharing the production algorithm.

<!-- sim-uncertainty:start -->
The parameter-uncertainty section of the summary covers 20 replicates drawn for `CL`, `V`, `Ka`.
<!-- sim-uncertainty:end -->

Regenerate the fixtures, simulation replicates, reports, and visual with `just validation`.
