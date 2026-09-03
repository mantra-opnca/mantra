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
5. **Parameter Uncertainty (issue #24):**
   - `mantra simulate --with-parameter-uncertainty` draws one joint fixed-effect/Omega/residual
     sample per replicate from the model's observed-information covariance at its current point
     (assumed at/near the MLE), shared by every subject in that replicate; per-subject
     random-effects/residual-noise draws then proceed exactly as in items 1-4 above, conditioned
     on that replicate's drawn model — parameter uncertainty at the outer (replicate) level,
     individual variability at the inner (subject) level.
   - Two covariance sources, kept explicit in every report's `provenance` block: a **dense**
     population-observed Hessian for the fixed effects (`x = L^{-T}z` sampling from its Cholesky
     factor, so cross-parameter correlation is preserved), and **diagonal** population-observed
     curvature for Omega (log-Cholesky coordinates) and the residual scales (log-positive
     coordinates) — the latter is a pre-existing approximation of `mantra-fit`'s own uncertainty
     reporting (cross-coordinate curvature for those two blocks is not computed anywhere in this
     crate yet) and is not closed by this work.
   - The parameter draw is keyed by its own `KeyedRng` stream,
     `(seed, run_id, replicate, "__population__", "parameter_uncertainty")` — independent, by
     construction, of the per-subject `random_effects`/`residual_error` streams above.
   - **Not implemented:** bootstrap (re-fit on resampled subjects) and sampling-importance-
     resampling (reweighting this same first-order-normal proposal against the true
     posterior/likelihood) are deliberately out of scope here; both would plug in by supplying an
     alternative `replicate_models`/reweighting scheme to the same
     `simulate_population_stochastic_with_replicate_models` reduction this feature already calls
     — see `mantra_fit::simulate_population_with_parameter_uncertainty`'s doc comment.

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

The parameter-uncertainty layer's own checked-in evidence is the [20-replicate
report](reports/oral_simulation_parameter_uncertainty.json) plus the `parameter_uncertainty`
section of the [statistical summary](reports/simulation_summary.json) (empirical replicate
spread of the sampled fixed-effect draws — not a truth-recovery check, since this fixture's
fitted point has no known generative truth to recover). The sampling routine itself (draw a
correlated normal from a Cholesky-factored precision matrix; draw independent normals from a
diagonal precision) is generic numerical linear algebra, not a second scientific-kernel
implementation, so its correctness evidence is an in-crate moment-recovery test against a
hand-inverted small matrix
(`mantra-fit`'s `simulate_uncertainty::tests::sample_parameter_draw_recovers_the_hessian_implied_covariance`)
rather than a `mantra-reference` independent-oracle implementation — the observed Hessian/
curvature it samples from already has its own independent finite-difference oracle from issue
#27's derivative closure.

Regenerate the fixtures, simulation replicates, reports, and visual with `just validation`.
