# Model-integrated-evidence bioequivalence (issue #237)

This page is the study's full tier. `just mie-be-calibration` rewrites it from the analysis with
1000 draws and the paper's SIR schedule, together with every calibration arm that has run. That has
not happened yet at this revision. Each arm is long and is approved before it is launched:

| arm | recipe |
|---|---|
| geometric | `just mie-be-calibration-geometric` |
| SIR | `just mie-be-calibration-sir` |
| population target | `just mie-be-calibration-population` |

The every-commit evidence is [`README.smoke.md`](README.smoke.md):

- the analysis kernel against a NumPy closed form, for every draw of both uncertainty arms;
- the typical-subject and population targets under each occasion pairing;
- the table of the wrong implementations the issue lists, each caught;
- the design evaluator's thread invariance and its resume from a partial checkpoint.

The method, the contracts and the non-claims are in
[`docs/mie-bioequivalence.md`](../../docs/mie-bioequivalence.md).

`validation/scripts/generate_mie_bioequivalence_fixtures.py` writes the fixtures (`fixtures/`). They
are an independently authored analogue of the single-model scenario of Chen et al. (2024, CPT:PSP
13:1734), built from the settings its main text publishes; the supplementary code was not used.

- **Model:** one compartment with first-order absorption, between-subject variability on CL, V and
  ka, and between-occasion variability on F.
- **Analysis effects:** treatment, period and sequence effects on F and ka.
- **Truths:** `LF_TRT = ln(GMR)` at GMR 0.80, 0.90 and 1.25, each at the low and the high
  variability.
- **Designs:** 2x2 crossover templates with 10, 5 and 3 samples per period.
