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
   - Execution on 1, 2, 4, or $N$ threads produces bitwise identical simulated datasets and population evaluations.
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

| Parameter / Quantity | Target | Empirical (Keyed ChaCha8) | Relative Error / Verification Status |
|---|---:|---:|:---:|
| $\mathbb{E}[\eta_{\text{CL}}]$ | 0.000 | -0.0454 | PASS (within sampling tolerance) |
| $\mathbb{E}[\eta_{\text{V}}]$ | 0.000 | -0.0931 | PASS (within sampling tolerance) |
| $\mathbb{E}[\eta_{\text{Ka}}]$ | 0.000 | -0.0398 | PASS (within sampling tolerance) |
| $\text{Var}(\eta_{\text{CL}})$ | 0.0900 | 0.1082 | +20.22% |
| $\text{Var}(\eta_{\text{V}})$ | 0.0900 | 0.1221 | +35.69% |
| $\text{Var}(\eta_{\text{Ka}})$ | 0.1600 | 0.1784 | +11.50% |
| Standardized Residual Mean | 0.000 | +0.002 | PASS (unbiased noise) |
| Standardized Residual Variance | 1.000 | 1.068 | +6.79% |
| Parallel Thread Invariance | Bitwise | Bitwise | PASS (1, 2, 4, 8 threads identical) |

The parameter-uncertainty layer's checked-in evidence consists of the explicitly qualified
[source report](reports/parameter_uncertainty_source.json), the [20-replicate consumption
report](reports/oral_simulation_parameter_uncertainty.json), and the `parameter_uncertainty`
section of the [statistical summary](reports/simulation_summary.json). The reported spread is an
empirical draw summary, not truth-recovery evidence. The independent NumPy/SciPy oracle under
`validation/geometric_uncertainty/` verifies whitening, transformations, summaries, dOFV values,
and the one-sided finite-sample qualification without sharing the production algorithm.

Regenerate the fixtures, simulation replicates, reports, and visual with `just validation`.
