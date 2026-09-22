# Likelihood fixtures

Coverage includes additive, proportional, combined-normal, power-normal, combined-sd-normal
(issue #188), and lognormal continuous likelihoods and the normalized multivariate Gaussian eta
prior. Adversarial fixtures check additive and lognormal left-censored contributions against
known standard-normal tail probabilities, including their direction on each side of the LLOQ. A
retained missing record contributes exactly zero to the observation likelihood.

`power_normal` and `combined_sd_normal` are cross-checked against finite differences at every
derivative order (`crates/mantra-engine/src/likelihood_derivatives.rs`,
`crates/mantra-engine/src/higher_order_likelihood.rs`), against an algorithmically independent
formula in `crates/mantra-reference/src/likelihood.rs`
(`power_normal_and_combined_sd_normal_match_independently_written_variance_formulas`), and
against the engine's production dispatch via the clean-room test in
`crates/mantra-cli/tests/information_closure.rs`. `power_normal` at `power = 1` and
`combined_sd_normal` reduce to `proportional_normal`'s and `combined_normal`'s formulas at their
respective degenerate parameter values, which `crates/mantra-model/src/lib.rs`'s compile/resolve
tests exercise directly.

The quantitative table/figures below extend this to all six built-in normal-family kinds
(`additive_normal`, `proportional_normal`, `combined_normal`, `power_normal`,
`combined_sd_normal`, `log_normal`) with a generated accuracy grid and parameter-recovery study
through the default `Rtr` optimizer (the latter also covers `sample_size_scaled`, which wraps
these same kinds — issue #188, `crates/mantra-fit/tests/support/library_recovery.rs`'s
`residual_model_scenarios`).

<!-- evidence:start -->
### Accuracy against an independent reference

`variance` and the closed-form Fisher weight, evaluated across a grid of predictions, compared to a value computed from the documented formula, hand-coded independently in `crates/mantra-fit/examples/residual_model_evidence.rs` (it never calls `ResidualError::variance`/`fisher_weight`). Limit `1.0e-09` on both.

| kind | max variance rel. error | max Fisher weight rel. error |
|---|--:|--:|
| `additive_normal` | 0 | 0 |
| `proportional_normal` | 0 | 0 |
| `combined_normal` | 0 | 0 |
| `power_normal` | 0 | 1.5e-16 |
| `combined_sd_normal` | 0 | 5.7e-17 |
| `log_normal` | 0 | 0 |

### Figure

![Accuracy](assets/residual-models-accuracy.png)

### Parameter recovery through the default `Rtr`

9 independent datasets (60 subjects, 6 observations each) simulated from the exact sampler at the true parameters, refit from a perturbed start. Median must be within 35% of the truth.

| scenario | parameter | truth | median estimate | converged |
|---|---|--:|--:|:-:|
| power_normal | `SIGMA_PROP` | 0.15 | 0.146 (-2.6%) | 8/9 |
| power_normal | `POWER` | 1.3 | 1.28 (-1.9%) | 8/9 |
| combined_sd_normal | `SIGMA_ADD` | 0.3 | 0.304 (+1.2%) | 9/9 |
| combined_sd_normal | `SIGMA_PROP` | 0.15 | 0.143 (-4.8%) | 9/9 |
| sample_size_scaled (event-declared n, proportional error) | `SIGMA_PROP` | 0.15 | 0.147 (-2.0%) | 9/9 |

![Recovery](assets/residual-models-recovery.png)
<!-- evidence:end -->
