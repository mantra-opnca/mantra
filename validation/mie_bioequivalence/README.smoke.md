# MIE bioequivalence: analysis kernel and design evaluator (issue #237)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just mie-be-calibration`; a smoke run never writes it.

The real `mantra` binary on the crossover analogue's fixtures (`fixtures/`, written by
`validation/scripts/generate_mie_bioequivalence_fixtures.py`). The analogue is an independently
authored reconstruction of Chen et al. (2024)'s single-model scenario from its main text: one
compartment with oral absorption, IIV on CL, V and ka, IOV on F, and treatment, period and sequence
effects on F and ka. Each result below is checked against an independent NumPy reading of the same
draws. The method and contracts are in `docs/mie-bioequivalence.md`.

## The fit

The observed study has 24 subjects with 10 samples per period, true GMR 0.9, simulated by NumPy.
`mantra fit` with the independent-IIV held request gives an `occasion`-level fit
(converged: True, objective -1872.4534). The fitted treatment effect on F
is `LF_TRT` = -0.1478 (GMR 0.8626).
Its geometric uncertainty report has 200 draws and is qualified:
True. SIR on the same fit (2 iterations of
400 candidates) is qualified: True.

## Every draw against the closed form

For the typical-subject target, each draw's GMR is replayed by NumPy from the draw's natural values with the one-compartment closed forms: Cmax at the Bateman `tmax`, AUC over [0, 24] and `F D / CL`. The interval is replayed with NumPy's type-7 quantiles.

| arm | metric | draws | max rel. GMR diff. | MANTRA 90% interval | rel. interval diff. | verdict |
|---|---|---|---|---|---|---|
| geometric | cmax | 200 | 5.7e-11 | [0.83662, 0.88851] | 4.0e-16 | pass |
| geometric | auc_0_24 | 200 | 5.7e-11 | [0.83719, 0.89186] | 3.0e-11 | pass |
| geometric | auc_0_inf | 200 | 5.7e-11 | [0.83753, 0.89222] | 2.5e-11 | pass |
| sir | cmax | 200 | 5.5e-11 | [0.83644, 0.88490] | 2.7e-16 | pass |
| sir | auc_0_24 | 200 | 5.5e-11 | [0.83730, 0.88478] | 4.0e-14 | pass |
| sir | auc_0_inf | 200 | 5.5e-11 | [0.83737, 0.88484] | 3.5e-14 | pass |

## The analyses

![per-draw typical GMRs under both arms with each arm's interval](assets/gmr-draws-smoke.png)

The 90% interval of each metric's GMR across draws is shown with the Monte Carlo interval of its
lower endpoint (95%, distribution-free order statistics). A shared or zero occasion pairing gives the
typical-subject ratios here because the effect is on F alone. Independent occasion effects widen
the interval.

| analysis | target | IOV pairing | metric | 90% interval | lower endpoint MC 95% | metric verdict | decision |
|---|---|---|---|---|---|---|---|
| typical_geometric | typical |  | cmax | [0.8366, 0.8885] | [0.8321, 0.8412] | pass | pass |
| typical_geometric | typical |  | auc_0_24 | [0.8372, 0.8919] | [0.8318, 0.8420] | pass | pass |
| typical_geometric | typical |  | auc_0_inf | [0.8375, 0.8922] | [0.8318, 0.8416] | pass | pass |
| typical_sir | typical |  | cmax | [0.8364, 0.8849] | [0.8312, 0.8389] | pass | pass |
| typical_sir | typical |  | auc_0_24 | [0.8373, 0.8848] | [0.8311, 0.8394] | pass | pass |
| typical_sir | typical |  | auc_0_inf | [0.8374, 0.8848] | [0.8311, 0.8393] | pass | pass |
| population_zero_geometric | population | zero | cmax | [0.8366, 0.8883] | [0.8321, 0.8410] | pass | pass |
| population_zero_geometric | population | zero | auc_0_24 | [0.8372, 0.8919] | [0.8318, 0.8420] | pass | pass |
| population_zero_geometric | population | zero | auc_0_inf | [0.8375, 0.8922] | [0.8318, 0.8416] | pass | pass |
| population_shared_geometric | population | shared | cmax | [0.8366, 0.8883] | [0.8321, 0.8410] | pass | pass |
| population_shared_geometric | population | shared | auc_0_24 | [0.8372, 0.8919] | [0.8318, 0.8420] | pass | pass |
| population_shared_geometric | population | shared | auc_0_inf | [0.8375, 0.8922] | [0.8318, 0.8416] | pass | pass |
| population_independent_geometric | population | independent | cmax | [0.8270, 0.8929] | [0.8145, 0.8300] | pass | pass |
| population_independent_geometric | population | independent | auc_0_24 | [0.8250, 0.8968] | [0.8163, 0.8321] | pass | pass |
| population_independent_geometric | population | independent | auc_0_inf | [0.8247, 0.8971] | [0.8166, 0.8324] | pass | pass |

## Plausible wrong implementations

Each wrong reduction or pairing the issue lists is either computed and shown to differ from what MANTRA reports, or attempted through the binary and refused by name.

| wrong implementation | outcome | evidence |
|---|---|---|
| test/reference random effects drawn independently when the policy says paired | caught | shared: AUC0-inf GMR = exp(LF_TRT) to 2.3e-11; independent: off by up to 5.11e-02 |
| sequence/period effects left active in the neutral counterfactual | caught | MANTRA matches the reference-level closed form to 5.7e-11; with LF_SEQ/LKA_SEQ active it would be off by 1.25e-03 |
| ratio of means substituted for the geometric mean of paired ratios | caught | draw 0 Cmax: MANTRA 0.803175 = paired GMR 0.803175; ratio of means 0.800488 |
| metric of the mean curve substituted for the GMR of per-subject metrics | caught | 200 NumPy subjects at draw 0 with independent occasion effects on F (sd 0.1): Cmax of the mean curves 0.85699, GMR of per-subject Cmax 0.85602 (what the kernel reduces, the ratio-of-means row) |
| inner subjects pooled across outer parameter draws | caught | Cmax interval of the per-draw GMRs [0.8270, 0.8929]; of pooled subject ratios [0.7457, 0.9919] |
| failed fits/draws/metrics dropped from denominators | caught | 1 of 200 draws without a plan stays in the denominator; the decision is indeterminate |
| a finite horizon mislabelled AUC0-inf | caught | AUC0-inf GMR = exp(LF_TRT) to 4.9e-11 (the certified tail); the window's AUC0-24 GMR differs by up to 8.1e-04 |
| observed sample maximum mislabelled model Cmax | caught | mean observed sample maximum 0.07121 mg/L; typical model Cmax of the reference at the fitted point 0.07051 mg/L; the request refuses a sampled trajectory |
| a typical-subject result labelled population | caught | typical report: target `typical`, one virtual subject; population report: target `population`, 20 virtual subjects |
| unqualified uncertainty accepted without opt-in | caught | Error: validation error: the uncertainty report is unqualified; an ensemble of it needs the explicit opt-in (allow_unqualified), which is then recorded |
| treatment effects applied to undeclared parameters | caught | Error: validation error: `LKA_TRT` reaches `Ka_i`, which is not a declared absorption parameter: the treatment, period and sequence effects may change absorption only |
| changed results across thread counts | caught | the population report on one and four threads is identical (the recorded thread count aside) |
| an overall BE pass when a required primary metric fails | caught | with the lower limit at 0.83690 the metrics are ['fail', 'pass', 'pass']; the decision is fail |

## The design evaluator

![BE rate of each candidate and truth](assets/design-rates-smoke.png)

The design request is `fixtures/design_smoke.request.json`: two candidates, a null truth (GMR 0.80)
and a bioequivalent one (GMR 0.90), the geometric arm. It produced 12 study
outcomes. The same report came out on one and four threads (True), and a run
resumed from a checkpoint cut to 6 outcomes reported exactly what a
fresh run did (True). With three studies a cell, no gate can be resolved:
the evaluator says so and selects nothing.

| arm | candidate | truth | role | studies | statuses | BE rate | Clopper-Pearson 95% |
|---|---|---|---|---|---|---|---|
| geometric | n12_rich | low_080 | null lower | 3 | analysed 2, uncertainty_unqualified 1 | 0.000 | [0.000, 0.708] |
| geometric | n12_rich | low_090 | alternative | 3 | analysed 2, uncertainty_unqualified 1 | 0.667 | [0.094, 0.992] |
| geometric | n24_sparse | low_080 | null lower | 3 | analysed 3 | 0.000 | [0.000, 0.708] |
| geometric | n24_sparse | low_090 | alternative | 3 | analysed 3 | 0.667 | [0.094, 0.992] |

| arm | candidate | verdict | reasons |
|---|---|---|---|
| geometric | n12_rich | not_met | the power interval [0.0943, 0.9916] at `low_090` contains the target 0.8: more replicates are required; the uncertainty failed or was unqualified in 0.3333 of studies, above 0.05 |
| geometric | n24_sparse | indeterminate | the power interval [0.0943, 0.9916] at `low_090` contains the target 0.8: more replicates are required |

## Cost of the full calibration

Measured here on one machine, these numbers are its timing fields and not evidence:

- fit plus geometric uncertainty: 1.60 s;
- typical analysis: 0.62 s;
- SIR at this tier's schedule: 4.75 s;
- the design smoke (12 studies): 18.44 s.

Each calibration arm runs on its own (`just mie-be-calibration-<arm>`, the paper's grid at 500
studies a cell, or `-<arm>-reduced`: two designs at 100), resumable from its checkpoint, and is not
started without a measured estimate approved first; `just mie-be-calibration` renders what has run.

<!-- evidence-tier: smoke -->
