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
