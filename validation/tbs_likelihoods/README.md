# Transform-both-sides (dTBS) likelihood evidence

The `transform_both_sides` endpoint kind (issue #188) is documented, with its formula and
scope, in [`docs/likelihood-library.md`](../../docs/likelihood-library.md)'s "Transform-both-sides
(dTBS)" section. This directory holds the evidence backing that documentation.

- **NLL correctness.** `crates/mantra-model/src/lib.rs`'s
  `transform_both_sides_box_cox_compiles_and_matches_a_hand_computed_nll` and
  `transform_both_sides_proportional_error_scales_with_the_transformed_prediction` compile a
  small model, desugar it, and check the resulting `custom` likelihood's `observed_nll` against
  a value computed by hand from the documented formula (not by delegating to the same
  expression-building code under test) — the second confirms the error model is not constrained
  to additive: `proportional_normal`'s variance scales with the *transformed* prediction
  `g(pred)`, not the raw one. The quantitative table/figure below extend this across a grid of
  shape parameters and observation/prediction values, for every transform family.
- **Jacobian correctness.** Every transform family's `ln|dg/dy|` term is checked against an
  independent central-difference of that same family's own forward map, in
  `transform_both_sides_jacobian_matches_finite_difference_of_each_forward_map` — this is the
  check that would catch a wrong Jacobian formula, since the Jacobian term is constant in `pred`
  and so cannot be caught by a pred-only derivative self-consistency check.
- **Fisher-weight correctness.** Each `error` kind's inner closed-form Fisher weight formula,
  before composing with the transform, is checked against the corresponding native
  `ResidualError::fisher_weight` (from `power_normal`/`combined_sd_normal`'s own validation,
  `validation/likelihood/`) in `transform_both_sides_fisher_weight_matches_native_kind_fisher_weight`.
  The *composed* (transform included) Fisher weight — `I(g(pred)) * g'(pred)^2`, the
  reparametrization identity — is checked separately in
  `transform_both_sides_fisher_weight_uses_the_transform_derivative_at_the_raw_prediction` and in
  the quantitative grid below: an earlier version of the desugaring evaluated the transform's
  derivative at the wrong point (`g(pred)` instead of `pred`), a bug this grid caught before the
  narrower isolated-formula test would have (see that test's own doc comment).
- **Derivative contract.** `transform_both_sides` desugars into a `custom` likelihood before any
  other likelihood-kind dispatch runs (`desugar_transform_both_sides_likelihoods`), so its full
  derivative contract — gradient, Hessian, higher-order duals — comes from the same generic AD
  tape every other `custom` likelihood already uses and is validated by; no new derivative code
  was written for `transform_both_sides` itself.
- **CLI smoke.** `fixtures/one_compartment_tbs_box_cox.model.json` (a `box_cox`/`additive_normal`
  transform-both-sides endpoint on the standard one-compartment-oral fixture) exercises
  `inspect-model`, `simulate`, `evaluate-population`, `information` and `diagnostics` end to end.
- **PharmPy adapter.** `transform_both_sides` is not translated (no equivalent PharmPy
  construct); `adapters/pharmpy/tests/test_roundtrip.py::test_transform_both_sides_stops_translation`
  checks the explicit rejection.

Note: the underlying built-in normal-family error models (`additive_normal`, `proportional_normal`,
`combined_normal`, `power_normal`, `combined_sd_normal`) that `error` selects from are validated on
their own terms in [`validation/likelihood/`](../likelihood/README.md); this directory validates
only what `transform_both_sides` itself adds (the transform, the Jacobian, and their composition
with the chosen error model), not the error models in isolation. Sample-size scaling (MBMA,
`sample_size_scaled`) is a separate kind with its own evidence in
[`validation/mbma/`](../mbma/README.md) — it shares desugaring infrastructure with
`transform_both_sides` but is not itself a transform-both-sides likelihood.

<!-- evidence:start -->
### Accuracy against an independent reference

For each transform family and shape-parameter setting, `observed_nll` and the closed-form Fisher weight are evaluated across a grid of observation/prediction values and compared to a value computed from the documented formula, hand-coded independently in `crates/mantra-fit/examples/tbs_likelihood_evidence.rs` (it never calls the `mantra_model` functions that build the production expressions). Limit `1.0e-06` on both.

| transform | shape parameters | max NLL rel. error | max Fisher weight rel. error |
|---|---|--:|--:|
| `box_cox` | lambda=-1.5 | 5.0e-16 | 2.2e-16 |
| `box_cox` | lambda=-0.5 | 1.2e-15 | 4.4e-16 |
| `box_cox` | lambda=0.001 | 2.8e-13 | 1.8e-16 |
| `box_cox` | lambda=0.4 | 1.1e-15 | 1.9e-16 |
| `box_cox` | lambda=1 | 7.1e-16 | 0 |
| `box_cox` | lambda=2.5 | 2.5e-15 | 6.8e-16 |
| `tukey_gh` | g=0.3, h=0.15 | 6.5e-16 | 9.8e-10 |
| `tukey_gh` | g=-0.5, h=0 | 5.7e-16 | 1.4e-09 |
| `tukey_gh` | g=0, h=0.4 | 2.1e-16 | 2.7e-09 |
| `tukey_gh` | g=0.8, h=0.05 | 3.5e-16 | 1.8e-09 |
| `heavy_tail_t_dist` | df=0.5 | 0 | 5.9e-16 |
| `heavy_tail_t_dist` | df=1 | 0 | 1.7e-16 |
| `heavy_tail_t_dist` | df=3 | 0 | 1.9e-16 |
| `heavy_tail_t_dist` | df=8 | 0 | 0 |
| `heavy_tail_t_dist` | df=30 | 0 | 0 |

### Figure

![Accuracy](assets/tbs-likelihoods-accuracy.png)

### Parameter recovery through the default `Rtr`

`box_cox` paired with `additive_normal` — the classical dTBS pairing, since the transform's job is to bring the data onto a scale where additive, constant-variance noise applies (a fitted transform combined with an error model that *also* scales as a power of the transformed prediction, e.g. `proportional_normal`, makes the two jointly control something like a power-law scaling of variance with `pred` — a much harder-to-separate combination not exercised here; `proportional_normal`'s formula correctness on the transformed scale is checked directly above, and in `transform_both_sides_proportional_error_scales_with_the_transformed_prediction`). 9 independent datasets (60 subjects, 6 observations each) are simulated from the true transformed-scale generating process (drawing `z ~ N(0,1)` and inverting `box_cox` in closed form — not the production `custom`-likelihood fallback sampler described in "Known limitation" below) and refit from a perturbed start.

| parameter | truth | median estimate | IQR | converged |
|---|--:|--:|---|:-:|
| `LAMBDA` | 0.4 | 0.386 (-3.4%) | 0.366 to 0.404 | 9/9 |
| `SIGMA_ADD` | 0.15 | 0.146 (-2.9%) | 0.143 to 0.15 | 9/9 |

As a cross-check independent of the optimizer: summing the production `observed_nll` over every simulated `(pred, y)` pair, the true parameters give -39.56, the fit's median estimate gives -39.40 — the two agree closely, as expected for a converged fit recovering the true optimum (not just a lower-NLL point the search happened to prefer).

### Skew normalization

The same simulated data, viewed on the identity scale (`y - pred`) vs. the `box_cox`-transformed scale (`g(y) - g(pred)`) it is actually fit on: the transform's job is to make this second distribution closer to a symmetric, constant-variance Gaussian.

| scale | skewness |
|---|--:|
| identity (`y - pred`) | 0.156 |
| `box_cox`-transformed (`g(y) - g(pred)`) | 0.038 |

![Skew normalization](assets/tbs-likelihoods-skew.png)
<!-- evidence:end -->

## Known limitation

Simulation from a `transform_both_sides` endpoint keeps `custom`'s historical Gaussian-draw-
around-the-prediction fallback, **not** the transformed-scale generating process the likelihood
actually encodes (draw on the transformed scale, then invert `g`). This is the same documented
limitation every hand-authored `custom` likelihood already has; a proper transformed-scale
sampler (closed-form inversion for `box_cox`, numerical monotone inversion for `tukey_gh`/
`heavy_tail_t_dist`) is a natural next step, not yet built.
