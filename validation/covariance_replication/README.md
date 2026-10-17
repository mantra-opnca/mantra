# Omega covariance replication ("same") (issues #98, #186)

## Question

Can a model declare that one random effect's variance is the *same* as another's (one shared,
fitted between-subject variance, with forced-zero cross terms), and is that tie usable end to end:
declared, fitted, and reported with uncertainty? The worked example ties `ETA_KA` to `ETA_CL`
(`same`) while `ETA_V` stays independent. Tying CL's and Ka's *variances* is an identifiable claim:
each drives a distinguishable part of the concentration-time curve (terminal decline/AUC vs. the
absorption phase), so the tie is testable from data. (Summing several etas into one individual
parameter instead would identify only their *sum*, not the tie; the example does not do that.)

`generate_fixture.py` simulates a 60-subject population from `truth.model.json` (`ω_CL = ω_Ka =
0.09`, `ω_V = 0.16`, zero correlation) and writes `initial.model.json` (the same shape, perturbed
starting values, for fitting) and `initial_untied.model.json` (an identical control with no `same`
declaration, so the only difference between the two is whether the tie is declared).

## Status

- **Shipped (issue #186, closed): Omega `same` is usable end to end**: declaring, validating,
  simulating, diagnosing, fitting, and reporting uncertainty around either a fitted or an
  externally supplied parameter point.
- The compiler reduces the free log-Cholesky coordinate count (`omega_free_dimension`/
  `omega_coordinate_dimension`, `expand_omega_like`), and expected-information/uncertainty
  reporting reduces and re-expands through it, tagging each natural parameter
  `independent`/`tied_to`/`fixed_zero`.
- The exact `FullImplicitClosure`/`ImplicitAdjoint` Laplace closure that every `mantra fit`
  optimizer entry point (`rtr`, `bfgs`, `rbfgs`, `natural-gradient`, `fisher`, `euclidean`,
  `joint-simultaneous`) needs differentiates the reduced chart:
  `OmegaPrecomputedDerivatives::for_omega`
  (`crates/mantra-information/src/population_conditional_nll_closure.rs`) builds the chart on
  `model.free_omega_matrix()` and expands each Jacobian column/Hessian slice back to the full shape
  via `model.expand_omega_like(...)`, the same reduced/expanded linear map used for natural values
  and the fitting-coordinate round trip.
- **Open (issue #98):** this is the Omega-only slice of #98's `same` convenience; the Sigma side and
  any generalization stay with #98.

## Evidence

### Reduced free coordinate count

<!-- counts:start -->
| Model | `eta_dimension()` | `omega_free_dimension()` | `omega_coordinate_dimension()` |
|---|---:|---:|---:|
| tied (`truth.model.json`, `ETA_KA` same as `ETA_CL`) | 3 | 2 | 3 |
| untied (`initial_untied.model.json`) | 3 | 3 | 6 |
<!-- counts:end -->

The counts are read from the committed reports: the effects and `same` replicas of each fit's
`random_effects` block, and the Omega log-Cholesky coordinates of each uncertainty report's metric.

### Untied control: `mantra fit` recovers normally

`fit_untied.json` (`mantra fit initial_untied.model.json population.events.json --optimizer rtr
--max-iterations 200`), converged:

<!-- untied:start -->
| Parameter | Truth | Recovered |
|---|---:|---:|
| CL | 4 | 3.927 |
| V | 20 | 21.905 |
| Ka | 1.2 | 1.212 |
| ω(CL) | 0.09 | 0.0591 |
| ω(Ka) | 0.09 | 0.0780 |
<!-- untied:end -->

CL's and Ka's variances land at different values, as expected for two independently fit
parameters on N = 60: the comparison the tied fit and uncertainty reports are measured against.

### Tied model: `mantra fit` converges

<!-- tied-convergence:start -->
`fit_tied.json` (`mantra fit initial.model.json population.events.json --optimizer rtr
--max-iterations 200`), converged in 8 iterations from the same perturbed starting point as the
untied control:
<!-- tied-convergence:end -->

<!-- tied:start -->
| Parameter | Truth | Recovered |
|---|---:|---:|
| CL | 4 | 3.926 |
| V | 20 | 21.917 |
| Ka | 1.2 | 1.212 |
| ω(CL) | 0.09 | 0.066384 |
| ω(Ka) | 0.09 | **0.066384** |
<!-- tied:end -->

<!-- tied-reading:start -->
`ω(CL)` and `ω(Ka)` land on the same floating-point value, `0.06638388327135855` in both cells of the fitted `random_effects[0].covariance` matrix, because they are the same free coordinate, not two independently converged estimates that happen to agree. In the untied control the two variances converge to different numbers (0.0591 vs. 0.0780): that difference is what declaring `same` removes.
<!-- tied-reading:end -->

### Tied model: expected-information uncertainty at the fitted point

`mantra uncertainty initial.model.json population.events.json --fit-result reports/fit_tied.json
--request expected_block_product.uncertainty-request.json` (the non-gated
`ExpectedBlockProductInformation` metric operator) produces `uncertainty_tied_fit.json`:

<!-- fitted-uncertainty:start -->
| Natural parameter | Value | Std. error | Derivation |
|---|---:|---:|---|
| `omega_variance[ETA_CL]` | 0.066384 | 0.010038 | independent |
| `omega_variance[ETA_V]` | 0.153135 | 0.029375 | independent |
| `omega_covariance[ETA_V,ETA_CL]` | 0.002537 | 0.013611 | independent |
| `omega_variance[ETA_KA]` | **0.066384** | **0.010038** | **tied_to(omega_variance[ETA_CL])** |
| `omega_covariance[ETA_KA,ETA_CL]` | 0.000000 | 0.000000 | fixed_zero |
| `omega_covariance[ETA_KA,ETA_V]` | 0.000000 | 0.000000 | fixed_zero |
<!-- fitted-uncertainty:end -->

`ETA_KA`'s variance is reported bit-identical in value and standard error to `ETA_CL`'s: the
exact-closure gradient/Hessian that reached this fitted point and the expected-information metric
that reports its uncertainty agree on the tie.

### Tied model: expected-information uncertainty at the true parameter point

An independent cross-check of the reporting machinery that does not depend on the fitter:
`fit_tied_at_truth.json` is a hand-assembled `FitResult` (`mantra evaluate-population`'s output,
`converged: false`) exercising `estimate_parameter_uncertainty` at the model's true values rather
than a fitted point. The same `mantra uncertainty ... --request
expected_block_product.uncertainty-request.json` produces `uncertainty_tied_at_truth.json`:

<!-- truth-uncertainty:start -->
| Natural parameter | Value | Std. error | Derivation |
|---|---:|---:|---|
| `omega_variance[ETA_CL]` | 0.090000 | 0.013171 | independent |
| `omega_variance[ETA_V]` | 0.160000 | 0.030727 | independent |
| `omega_covariance[ETA_V,ETA_CL]` | 0.000000 | 0.016132 | independent |
| `omega_variance[ETA_KA]` | **0.090000** | **0.013171** | **tied_to(omega_variance[ETA_CL])** |
| `omega_covariance[ETA_KA,ETA_CL]` | 0.000000 | 0.000000 | fixed_zero |
| `omega_covariance[ETA_KA,ETA_V]` | 0.000000 | 0.000000 | fixed_zero |
<!-- truth-uncertainty:end -->

<!-- truth-reading:start -->
`ETA_KA`'s variance is reported bit-identical in value and standard error to `ETA_CL`'s, never independently (mis-)computed; its forced-zero cross terms report exactly `0.0` standard error (a structural constant has no uncertainty); and `ETA_V`'s independent covariance with `ETA_CL` (0.0 at truth, but a free parameter, unlike the forced-zero cells) keeps its own nonzero standard error (0.0161). In the untied fit, `ETA_CL`'s and `ETA_KA`'s variances are separately estimated, with different standard errors (0.0591 ± 0.0113 vs. 0.0780 ± 0.0189): what declaring `same` changes.
<!-- truth-reading:end -->

### Defects found along the way

Running the reduction through `mantra uncertainty` found and fixed three pre-existing bugs in
`crates/mantra-fit/src/uncertainty.rs`/`geometric_uncertainty.rs`: a swapped coordinate/natural
label pairing in the matrix summaries, an out-of-bounds (rectangular-Jacobian) delta-method
contraction in `delta_covariance`, and an unconditional exact-closure call inside
`parameter_names()` used only to fetch label strings.

## Regenerating

There is no `just` recipe; this is on-demand evidence, not part of `just validation`. Run:

```sh
python3 validation/covariance_replication/generate_fixture.py .
cargo run -q --release -p mantra-cli -- fit validation/covariance_replication/fixtures/initial_untied.model.json validation/covariance_replication/fixtures/population.events.json --optimizer rtr --max-iterations 200 --output validation/covariance_replication/reports/fit_untied.json
cargo run -q --release -p mantra-cli -- fit validation/covariance_replication/fixtures/initial.model.json validation/covariance_replication/fixtures/population.events.json --optimizer rtr --max-iterations 200 --output validation/covariance_replication/reports/fit_tied.json
cargo run -q --release -p mantra-cli -- uncertainty validation/covariance_replication/fixtures/initial.model.json validation/covariance_replication/fixtures/population.events.json --fit-result validation/covariance_replication/reports/fit_tied.json --request validation/covariance_replication/fixtures/expected_block_product.uncertainty-request.json --output validation/covariance_replication/reports/uncertainty_tied_fit.json
cargo run -q --release -p mantra-cli -- uncertainty validation/covariance_replication/fixtures/initial_untied.model.json validation/covariance_replication/fixtures/population.events.json --fit-result validation/covariance_replication/reports/fit_untied.json --request validation/covariance_replication/fixtures/expected_block_product.uncertainty-request.json --output validation/covariance_replication/reports/uncertainty_untied_fit.json
# The at-truth cross-check:
cargo run -q --release -p mantra-cli -- evaluate-population validation/covariance_replication/fixtures/truth.model.json validation/covariance_replication/fixtures/population.events.json --output /tmp/tied_pop_eval.json
# assemble reports/fit_tied_at_truth.json from truth.model.json + /tmp/tied_pop_eval.json (see above)
cargo run -q --release -p mantra-cli -- uncertainty validation/covariance_replication/fixtures/truth.model.json validation/covariance_replication/fixtures/population.events.json --fit-result validation/covariance_replication/reports/fit_tied_at_truth.json --request validation/covariance_replication/fixtures/expected_block_product.uncertainty-request.json --output validation/covariance_replication/reports/uncertainty_tied_at_truth.json
```

The assembly of `fit_tied_at_truth.json` is a manual step with no script.

## History

- 2026-09-17 (`c545bde9`, #186): grammar, reduced coordinates and uncertainty reporting for
  `same`; the exact Laplace closure rejected a replicated model by name, so no optimizer could fit
  one, and the at-truth report was the only tied-model uncertainty evidence. Three uncertainty
  reporting bugs fixed.
- 2026-09-17 (`710a9b4a`, #186): the exact Laplace closure gradient differentiates the reduced
  chart; `mantra fit` converges on the tied model; the fitted-point uncertainty report added.
- 2026-10-07 (`291a9ccb`, #17): the dead `deterministic` runtime-policy field removed from the
  reports; no estimate changed.
