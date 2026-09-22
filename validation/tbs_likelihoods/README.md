# Transform-both-sides (dTBS) likelihood evidence

The `transform_both_sides` endpoint kind (issue #188) is documented, with its formula and
scope, in [`docs/likelihood-library.md`](../../docs/likelihood-library.md)'s "Transform-both-sides
(dTBS)" section. This directory holds the evidence backing that documentation:

- **NLL correctness.** `crates/mantra-model/src/lib.rs`'s
  `transform_both_sides_box_cox_compiles_and_matches_a_hand_computed_nll` and
  `transform_both_sides_proportional_error_scales_with_the_transformed_prediction` compile a
  small model, desugar it, and check the resulting `custom` likelihood's `observed_nll` against
  a value computed by hand from the documented formula (not by delegating to the same
  expression-building code under test) — the second confirms the error model is not constrained
  to additive: `proportional_normal`'s variance scales with the *transformed* prediction
  `g(pred)`, not the raw one.
- **Jacobian correctness.** Every transform family's `ln|dg/dy|` term is checked against an
  independent central-difference of that same family's own forward map, in
  `transform_both_sides_jacobian_matches_finite_difference_of_each_forward_map` — this is the
  check that would catch a wrong Jacobian formula, since the Jacobian term is constant in `pred`
  and so cannot be caught by a pred-only derivative self-consistency check.
- **Fisher-weight correctness.** Each `error` kind's closed-form Fisher weight, evaluated on the
  transformed scale, is checked against the corresponding native `ResidualError::fisher_weight`
  (Stage A of issue #188, itself independently tested) in
  `transform_both_sides_fisher_weight_matches_native_kind_fisher_weight`.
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

## Known limitation

Simulation from a `transform_both_sides` endpoint keeps `custom`'s historical Gaussian-draw-
around-the-prediction fallback, **not** the transformed-scale generating process the likelihood
actually encodes (draw on the transformed scale, then invert `g`). This is the same documented
limitation every hand-authored `custom` likelihood already has; a proper transformed-scale
sampler (closed-form inversion for `box_cox`, numerical monotone inversion for `tukey_gh`/
`heavy_tail_t_dist`) is a natural next step, not yet built.
