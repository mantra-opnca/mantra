# Model-integrated-evidence bioequivalence (issue #237)

Work in progress. This directory holds the fixtures of an independently authored analogue of the
single-model scenario of Chen et al. (2024, CPT:PSP 13:1734), built from the settings their main
text publishes; their supplementary code was not used. `validation/scripts/generate_mie_bioequivalence_fixtures.py`
writes them:

- `analysis.model.json`: one compartment, first-order absorption and elimination. Between-subject
  variability is on CL, V and ka, and between-occasion variability is on F (one occasion per
  period). The error is proportional. Treatment, period and sequence effects act on ka and F as
  log-scale coefficients, with reference coding 0.
- `independent_iiv.held-request.json` holds the between-subject covariances at zero. An
  occasion-level plan takes one dense subject block, so independence is a held analysis request.
- `truth_{low,high}_{080,090,125}.model.json` are the data-generating truths, with
  `LF_TRT = ln(GMR)`.
- `scenario.events.json` is the counterfactual template: one dose, with period and sequence at
  their reference levels.
- `study_n24_rich.events.json` is one simulated study (NumPy, independent of MANTRA): 24 subjects,
  10 samples per period, true GMR 0.9.
- `template_{rich,sparse,very_sparse}.events.json` are one-subject-per-sequence design templates.

Tested here so far: the provider-neutral uncertainty ensemble and SIR on an occasion-level fit,
in `crates/mantra-fit/tests/uncertainty_ensemble.rs` (see `validation/sir/README.md`).
