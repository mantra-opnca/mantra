# Omega covariance replication ("same"), issues #98/#186

A worked, simulate-and-report example of covariance replication: `ETA_KA` is declared `same` as
`ETA_CL` (both driven by one shared, fitted between-subject variance) while `ETA_V` stays
independent. Unlike summing several etas into one individual parameter (which only identifies
their *sum*, not the tie itself — a design mistake caught and corrected during this session), tying
CL's and Ka's *variances* is a genuinely identifiable claim: each drives a distinguishable part of
the concentration-time curve (terminal decline/AUC vs. the absorption phase), so the tie is
testable from data, not just a grammar exercise.

`generate_fixture.py` simulates a 60-subject population from `truth.model.json` (`ω_CL = ω_Ka =
0.09`, `ω_V = 0.16`, zero correlation) and writes `initial.model.json` (the same shape, perturbed
starting values, for fitting) and `initial_untied.model.json` (an identical control with no `same`
declaration, so the only difference between the two is whether the tie is declared).

## What this landing enables

Building this worked example first surfaced a real gap: **`mantra fit`'s optimizers could not fit
a model that declares `same`**, because the exact `FullImplicitClosure`/`ImplicitAdjoint` Laplace
closure every optimizer entry point (`rtr`, `bfgs`, `rbfgs`, `natural-gradient`, `fisher`,
`euclidean`, `joint-simultaneous`) needs still differentiated the log-Cholesky chart against the
full, unreduced Omega matrix. That gap is now closed: `OmegaPrecomputedDerivatives::for_omega`
(`crates/mantra-information/src/population_conditional_nll_closure.rs`) builds the chart on
`model.free_omega_matrix()` and expands each Jacobian column/Hessian slice back to the full shape
via `model.expand_omega_like(...)` — the same reduced/expanded linear map already used for natural
values and the fitting coordinate round-trip — so `mantra fit` now reaches a genuine fitted point
for a `same`-declared model (see "Tied model: `mantra fit` now converges" below).

Also landed: the grammar, the fitting *coordinate* round-trip (`omega_free_dimension`/
`omega_coordinate_dimension`), and the expected-information-based uncertainty report. Chasing this
down through `mantra uncertainty` also found and fixed three pre-existing bugs this same reduction
exposed (a naming mix-up between coordinate- and natural-scale parameter lists, an out-of-bounds
delta-method contraction, and an unconditional exact-closure call inside `parameter_names()` used
only to fetch label strings) — all fixed in
`crates/mantra-fit/src/uncertainty.rs`/`geometric_uncertainty.rs` alongside this example.

## Reduced free coordinate count

| Model | `eta_dimension()` | `omega_free_dimension()` | `omega_coordinate_dimension()` |
|---|---:|---:|---:|
| tied (`truth.model.json`, `ETA_KA` same as `ETA_CL`) | 3 | 2 | 3 |
| untied (`initial_untied.model.json`) | 3 | 3 | 6 |

## Untied control: `mantra fit` recovers normally

`fit_untied.json` (`mantra fit initial_untied.model.json population.events.json --optimizer rtr
--max-iterations 200`), converged:

| Parameter | Truth | Recovered |
|---|---:|---:|
| CL | 4.0 | 3.927 |
| V | 20.0 | 21.905 |
| Ka | 1.2 | 1.212 |
| ω(CL) | 0.09 | 0.0591 |
| ω(Ka) | 0.09 | 0.0780 |

CL/Ka's two variances land at different values, as expected for two independently fit parameters
on N = 60 — the comparison the tied fit and uncertainty report below are measured against.

## Tied model: `mantra fit` now converges

`fit_tied.json` (`mantra fit initial.model.json population.events.json --optimizer rtr
--max-iterations 200`), converged in 8 iterations from the same perturbed starting point as the
untied control:

| Parameter | Truth | Recovered |
|---|---:|---:|
| CL | 4.0 | 3.926 |
| V | 20.0 | 21.917 |
| Ka | 1.2 | 1.212 |
| ω(CL) | 0.09 | 0.066384 |
| ω(Ka) | 0.09 | **0.066384** |

`ω(CL)` and `ω(Ka)` land on the exact same floating-point value — `0.06638388327135855` in both
cells of the fitted `random_effects[0].covariance` matrix — because they are the same free
coordinate, not two independently converged estimates that happen to agree. Contrast this with the
untied control immediately above, where the two variances converge to genuinely different numbers
(0.0591 vs. 0.0780): that difference is exactly what declaring `same` removes.

## Tied model: expected-information uncertainty report at the fitted point

`mantra uncertainty initial.model.json population.events.json --fit-result reports/fit_tied.json
--request expected_block_product.uncertainty-request.json` (the non-gated
`ExpectedBlockProductInformation` metric operator) produced `uncertainty_tied_fit.json`:

| Natural parameter | Value | Std. error | Derivation |
|---|---:|---:|---|
| `omega_variance[ETA_CL]` | 0.066384 | 0.010038 | independent |
| `omega_variance[ETA_V]` | 0.153135 | 0.029375 | independent |
| `omega_covariance[ETA_V,ETA_CL]` | 0.002537 | 0.013611 | independent |
| `omega_variance[ETA_KA]` | **0.066384** | **0.010038** | **tied_to(omega_variance[ETA_CL])** |
| `omega_covariance[ETA_KA,ETA_CL]` | 0.000000 | 0.000000 | fixed_zero |
| `omega_covariance[ETA_KA,ETA_V]` | 0.000000 | 0.000000 | fixed_zero |

`ETA_KA`'s variance is reported bit-identical in both value and standard error to `ETA_CL`'s — the
exact-closure gradient/Hessian used to reach this fitted point, and the expected-information metric
used to report its uncertainty, agree on the tie.

## Tied model: expected-information uncertainty report at the true parameter point

Kept as an independent cross-check from before the fitting gap closed: `fit_tied_at_truth.json` is
a hand-assembled `FitResult` (`mantra evaluate-population`'s output, `converged: false`) exercising
`estimate_parameter_uncertainty`'s reporting machinery at the model's own true values rather than a
fitted point. `mantra uncertainty ... --request expected_block_product.uncertainty-request.json`
(the non-gated `ExpectedBlockProductInformation` metric operator) produced
`uncertainty_tied_at_truth.json`:

| Natural parameter | Value | Std. error | Derivation |
|---|---:|---:|---|
| `omega_variance[ETA_CL]` | 0.090000 | 0.013171 | independent |
| `omega_variance[ETA_V]` | 0.160000 | 0.030727 | independent |
| `omega_covariance[ETA_V,ETA_CL]` | 0.000000 | 0.016132 | independent |
| `omega_variance[ETA_KA]` | **0.090000** | **0.013171** | **tied_to(omega_variance[ETA_CL])** |
| `omega_covariance[ETA_KA,ETA_CL]` | 0.000000 | 0.000000 | fixed_zero |
| `omega_covariance[ETA_KA,ETA_V]` | 0.000000 | 0.000000 | fixed_zero |

`ETA_KA`'s variance is reported bit-identical in both value and standard error to `ETA_CL`'s —
never independently (mis-)computed — while its forced-zero cross terms report exactly `0.0`
standard error (a structural constant has no uncertainty), and `ETA_V`'s genuinely independent
covariance with `ETA_CL` (0.0 at truth, but a real free parameter, unlike the forced-zero cells)
keeps its own nonzero standard error. Contrast this with the untied fit above, where `ETA_CL` and
`ETA_KA`'s variances are separately estimated, different numbers with different standard errors
(0.0591 ± 0.0113 vs. 0.0780 ± 0.0189) — exactly what declaring `same` changes.

## Regenerating

```sh
python3 validation/covariance_replication/generate_fixture.py .
cargo run -q --release -p mantra-cli -- fit validation/covariance_replication/fixtures/initial_untied.model.json validation/covariance_replication/fixtures/population.events.json --optimizer rtr --max-iterations 200 --output validation/covariance_replication/reports/fit_untied.json
cargo run -q --release -p mantra-cli -- fit validation/covariance_replication/fixtures/initial.model.json validation/covariance_replication/fixtures/population.events.json --optimizer rtr --max-iterations 200 --output validation/covariance_replication/reports/fit_tied.json
cargo run -q --release -p mantra-cli -- uncertainty validation/covariance_replication/fixtures/initial.model.json validation/covariance_replication/fixtures/population.events.json --fit-result validation/covariance_replication/reports/fit_tied.json --request validation/covariance_replication/fixtures/expected_block_product.uncertainty-request.json --output validation/covariance_replication/reports/uncertainty_tied_fit.json
cargo run -q --release -p mantra-cli -- uncertainty validation/covariance_replication/fixtures/initial_untied.model.json validation/covariance_replication/fixtures/population.events.json --fit-result validation/covariance_replication/reports/fit_untied.json --request validation/covariance_replication/fixtures/expected_block_product.uncertainty-request.json --output validation/covariance_replication/reports/uncertainty_untied_fit.json
# Kept as a pre-fitting-gap cross-check (see "at the true parameter point" above):
cargo run -q --release -p mantra-cli -- evaluate-population validation/covariance_replication/fixtures/truth.model.json validation/covariance_replication/fixtures/population.events.json --output /tmp/tied_pop_eval.json
# assemble reports/fit_tied_at_truth.json from truth.model.json + /tmp/tied_pop_eval.json (see above)
cargo run -q --release -p mantra-cli -- uncertainty validation/covariance_replication/fixtures/truth.model.json validation/covariance_replication/fixtures/population.events.json --fit-result validation/covariance_replication/reports/fit_tied_at_truth.json --request validation/covariance_replication/fixtures/expected_block_product.uncertainty-request.json --output validation/covariance_replication/reports/uncertainty_tied_at_truth.json
```

## Status

Closed: `OmegaPrecomputedDerivatives`/the exact Laplace closure now differentiates the reduced,
free-only Omega chart and expands back to the full shape via `expand_omega_like`, so `mantra fit`
reaches a genuine fitted point for a `same`-declared model (see "Tied model: `mantra fit` now
converges" above). `same` is now usable end to end: declaring, validating, simulating, diagnosing,
fitting, and reporting uncertainty around either a fitted or an externally-supplied parameter
point.
