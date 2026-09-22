# MBMA sample-size scaling evidence (early)

The `sample_size_scaled` endpoint kind (issue #188) is documented, with its formula and scope,
in [`docs/likelihood-library.md`](../../docs/likelihood-library.md)'s "Sample-size-scaled
likelihoods (MBMA)" section. This is an **early** slice: `n` is a declared constant only today
(the common per-record, event-declared `n` case is tracked separately in issue #206, along with
the richer composite-event case — a reported mean, SD, censored count and threshold scored
jointly). This directory validates the constant-`n` scaling itself, not the underlying built-in
normal-family error models it wraps, which are validated on their own terms in
[`validation/likelihood/`](../likelihood/README.md), nor `transform_both_sides` (a different
kind that happens to share desugaring infrastructure — `TbsErrorModel`'s expression builders —
documented in [`validation/tbs_likelihoods/`](../tbs_likelihoods/README.md)).

- **NLL correctness.** `crates/mantra-model/src/lib.rs`'s
  `sample_size_scaled_compiles_and_matches_a_hand_computed_nll` compiles a model with a
  heteroscedastic (`proportional_normal`) error model and a declared `n`, and checks the
  resulting `custom` likelihood's `observed_nll` against a value computed by hand from the
  documented `V(pred)/n` formula — a heteroscedastic error model is used so the test cannot pass
  by accident on the constant-variance (`additive_normal`) special case.
- **Fisher-weight correctness.** The `(n-1)/V(pred)` correction term (**not** the naive `n *
  I(pred)`, which is wrong for every kind but `additive_normal`) is checked in
  `sample_size_scaled_fisher_weight_matches_finite_difference_hessian` against an independent
  finite-difference evaluation of the general heteroscedastic-Gaussian Fisher-information
  identity `1/V_eff + 0.5*(V_eff'/V_eff)^2` — not against a finite difference of the whole NLL
  surface at `y = pred`, which is a different, provably unequal quantity (the test's own doc
  comment derives why: the gap is exactly `0.5*V_eff''/V_eff - (V_eff'/V_eff)^2`, which only
  vanishes after averaging over `Y`'s actual distribution, not at the single point `r = 0`).
- **Derivative contract.** Same architecture as `transform_both_sides`: desugars into a `custom`
  likelihood before any other likelihood-kind dispatch runs
  (`desugar_sample_size_scaled_likelihoods`), so no new derivative code was written.
- **CLI smoke.** `fixtures/one_compartment_sample_size_scaled.model.json` (a
  `proportional_normal` error model with a declared `n = 12` on the standard
  one-compartment-oral fixture) exercises `inspect-model`, `simulate`, `evaluate-population`,
  `information` and `diagnostics` end to end.
- **PharmPy adapter.** `sample_size_scaled` is not translated (no equivalent PharmPy construct);
  `adapters/pharmpy/tests/test_roundtrip.py::test_sample_size_scaled_stops_translation` checks
  the explicit rejection.

## Known limitation

`n` is a declared constant only (`{"kind": "constant", "value": c}`); the common MBMA case of a
per-record, event-declared `n` (and the richer composite case of `n` alongside a reported SD,
censored count and threshold, scored jointly against a truncated-normal/censored likelihood)
needs a new `EventKind` variant threaded through every structural kernel and is tracked
separately in issue #206, informed by this session's investigation of the ~26 production call
sites that touch it. This directory is expected to grow substantially once that work lands —
"early" in the title is deliberate.
