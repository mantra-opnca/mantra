# MIE bioequivalence: analysis kernel and design evaluator (issue #237)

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
Its geometric uncertainty report has 1000 draws and is qualified:
True. SIR on the same fit (6 iterations of
2000 candidates) is qualified: True.

## Every draw against the closed form

For the typical-subject target, each draw's GMR is replayed by NumPy from the draw's natural values with the one-compartment closed forms: Cmax at the Bateman `tmax`, AUC over [0, 24] and `F D / CL`. The interval is replayed with NumPy's type-7 quantiles.

| arm | metric | draws | max rel. GMR diff. | MANTRA 90% interval | rel. interval diff. | verdict |
|---|---|---|---|---|---|---|
| geometric | cmax | 1000 | 6.3e-11 | [0.83516, 0.88802] | 1.3e-16 | pass |
| geometric | auc_0_24 | 1000 | 6.3e-11 | [0.83682, 0.89003] | 6.3e-12 | pass |
| geometric | auc_0_inf | 1000 | 6.3e-11 | [0.83695, 0.89015] | 6.9e-12 | pass |
| sir | cmax | 1000 | 6.1e-11 | [0.84077, 0.89457] | 3.7e-16 | pass |
| sir | auc_0_24 | 1000 | 6.1e-11 | [0.84227, 0.89650] | 3.9e-11 | pass |
| sir | auc_0_inf | 1000 | 6.1e-11 | [0.84254, 0.89667] | 3.3e-11 | pass |

## The analyses

![per-draw typical GMRs under both arms with each arm's interval](assets/gmr-draws.png)

The 90% interval of each metric's GMR across draws is shown with the Monte Carlo interval of its
lower endpoint (95%, distribution-free order statistics). A shared or zero occasion pairing gives the
typical-subject ratios here because the effect is on F alone. Independent occasion effects widen
the interval.

| analysis | target | IOV pairing | metric | 90% interval | lower endpoint MC 95% | metric verdict | decision |
|---|---|---|---|---|---|---|---|
| typical_geometric | typical |  | cmax | [0.8352, 0.8880] | [0.8331, 0.8368] | pass | pass |
| typical_geometric | typical |  | auc_0_24 | [0.8368, 0.8900] | [0.8334, 0.8381] | pass | pass |
| typical_geometric | typical |  | auc_0_inf | [0.8369, 0.8902] | [0.8334, 0.8380] | pass | pass |
| typical_sir | typical |  | cmax | [0.8408, 0.8946] | [0.8376, 0.8429] | pass | pass |
| typical_sir | typical |  | auc_0_24 | [0.8423, 0.8965] | [0.8392, 0.8438] | pass | pass |
| typical_sir | typical |  | auc_0_inf | [0.8425, 0.8967] | [0.8392, 0.8440] | pass | pass |
| population_zero_geometric | population | zero | cmax | [0.8351, 0.8880] | [0.8332, 0.8369] | pass | pass |
| population_zero_geometric | population | zero | auc_0_24 | [0.8368, 0.8900] | [0.8334, 0.8381] | pass | pass |
| population_zero_geometric | population | zero | auc_0_inf | [0.8369, 0.8902] | [0.8334, 0.8380] | pass | pass |
| population_shared_geometric | population | shared | cmax | [0.8351, 0.8880] | [0.8332, 0.8369] | pass | pass |
| population_shared_geometric | population | shared | auc_0_24 | [0.8368, 0.8900] | [0.8334, 0.8381] | pass | pass |
| population_shared_geometric | population | shared | auc_0_inf | [0.8369, 0.8902] | [0.8334, 0.8380] | pass | pass |
| population_independent_geometric | population | independent | cmax | [0.8327, 0.8919] | [0.8294, 0.8349] | pass | pass |
| population_independent_geometric | population | independent | auc_0_24 | [0.8325, 0.8947] | [0.8308, 0.8347] | pass | pass |
| population_independent_geometric | population | independent | auc_0_inf | [0.8326, 0.8953] | [0.8308, 0.8347] | pass | pass |

## Plausible wrong implementations

Each wrong reduction or pairing the issue lists is either computed and shown to differ from what MANTRA reports, or attempted through the binary and refused by name.

| wrong implementation | outcome | evidence |
|---|---|---|
| test/reference random effects drawn independently when the policy says paired | caught | shared: AUC0-inf GMR = exp(LF_TRT) to 2.3e-11; independent: off by up to 5.08e-02 |
| sequence/period effects left active in the neutral counterfactual | caught | MANTRA matches the reference-level closed form to 6.3e-11; with LF_SEQ/LKA_SEQ active it would be off by 1.32e-03 |
| ratio of means substituted for the geometric mean of paired ratios | caught | draw 0 Cmax: MANTRA 0.837245 = paired GMR 0.837245; ratio of means 0.838089 |
| metric of the mean curve substituted for the GMR of per-subject metrics | caught | 200 NumPy subjects at draw 0 with independent occasion effects on F (sd 0.1): Cmax of the mean curves 0.85699, GMR of per-subject Cmax 0.85602 (what the kernel reduces, the ratio-of-means row) |
| inner subjects pooled across outer parameter draws | caught | Cmax interval of the per-draw GMRs [0.8327, 0.8919]; of pooled subject ratios [0.7490, 0.9908] |
| failed fits/draws/metrics dropped from denominators | caught | 1 of 1000 draws without a plan stays in the denominator; the decision is indeterminate |
| a finite horizon mislabelled AUC0-inf | caught | AUC0-inf GMR = exp(LF_TRT) to 5.5e-11 (the certified tail); the window's AUC0-24 GMR differs by up to 9.2e-04 |
| observed sample maximum mislabelled model Cmax | caught | mean observed sample maximum 0.07121 mg/L; typical model Cmax of the reference at the fitted point 0.07051 mg/L; the request refuses a sampled trajectory |
| a typical-subject result labelled population | caught | typical report: target `typical`, one virtual subject; population report: target `population`, 50 virtual subjects |
| unqualified uncertainty accepted without opt-in | caught | Error: validation error: the uncertainty report is unqualified; an ensemble of it needs the explicit opt-in (allow_unqualified), which is then recorded |
| treatment effects applied to undeclared parameters | caught | Error: validation error: `LKA_TRT` reaches `Ka_i`, which is not a declared absorption parameter: the treatment, period and sequence effects may change absorption only |
| changed results across thread counts | caught | the population report on one and four threads is identical (the recorded thread count aside) |
| an overall BE pass when a required primary metric fails | caught | with the lower limit at 0.83599 the metrics are ['fail', 'pass', 'pass']; the decision is fail |

## The design evaluator

![BE rate of each candidate and truth](assets/design-rates.png)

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

## Kernel scaling

The population analysis (1000 draws, 50 virtual subjects, both formulations) on each thread count; its report is bitwise the same throughout (the recorded thread count aside). Timings are this machine's.

| threads | seconds | report identical |
|---|---|---|
| 1 | 96.36 | True |
| 2 | 53.14 | True |
| 4 | 29.09 | True |
| 8 | 18.11 | True |
| all | 12.86 | True |

## Cost of the full calibration

Measured here on one machine, these numbers are its timing fields and not evidence:

- fit plus geometric uncertainty: 2.08 s;
- typical analysis: 1.58 s;
- SIR at this tier's schedule: 12.25 s;
- the design smoke (12 studies): 11.83 s.

Each calibration arm runs on its own (`just mie-be-calibration-<arm>`, the paper's grid at 500
studies a cell, or `-<arm>-reduced`: two designs at 100), resumable from its checkpoint, and is not
started without a measured estimate approved first; `just mie-be-calibration` renders what has run.

## Repeated-study calibration

![type-I error and power by design and arm](assets/calibration.png)

### Arm `geometric`

500 studies a cell. Every failed study is in its denominator. The type-I acceptance region is [0.032, 0.070]. Selection: `geometric`: selected n40_very_sparse (adequate n40_rich, n40_very_sparse; indeterminate n24_rich, n24_sparse). The invocation that wrote the report took 2.9 h (a run resumed from its checkpoint counts only that part).

| design | variability | type-I at 0.80 | type-I at 1.25 | power at 0.90 | failed studies | AUC0-inf coverage (0.90) | AUC0-inf mean log width |
|---|---|---|---|---|---|---|---|
| n40_rich | low | 0.058 [0.039, 0.082] | 0.034 [0.020, 0.054] | 0.998 [0.989, 1.000] | 5/1500 | 0.860 | 0.075 |
| n40_rich | high | 0.056 [0.038, 0.080] | 0.036 [0.021, 0.056] | 0.960 [0.939, 0.975] | 4/1500 | 0.870 | 0.109 |
| n24_rich | low | 0.048 [0.031, 0.071] | 0.060 [0.041, 0.085] | 0.960 [0.939, 0.975] | 36/1500 | 0.859 | 0.095 |
| n24_rich | high | 0.048 [0.031, 0.071] | 0.050 [0.033, 0.073] | 0.802 [0.764, 0.836] | 3/1500 | 0.864 | 0.138 |
| n24_sparse | low | 0.044 [0.028, 0.066] | 0.036 [0.021, 0.056] | 0.956 [0.934, 0.972] | 26/1500 | 0.872 | 0.100 |
| n24_sparse | high | 0.044 [0.028, 0.066] | 0.044 [0.028, 0.066] | 0.794 [0.756, 0.829] | 3/1500 | 0.872 | 0.142 |
| n40_very_sparse | low | 0.036 [0.021, 0.056] | 0.030 [0.017, 0.049] (deflated) | 0.988 [0.974, 0.996] | 13/1500 | 0.895 | 0.085 |
| n40_very_sparse | high | 0.052 [0.034, 0.075] | 0.028 [0.015, 0.047] (deflated) | 0.928 [0.902, 0.949] | 3/1500 | 0.890 | 0.116 |

### Arm `sir`

500 studies a cell. Every failed study is in its denominator. The type-I acceptance region is [0.032, 0.070]. Selection: `sir`: selected none (adequate none; indeterminate none). The invocation that wrote the report took 86.7 h (a run resumed from its checkpoint counts only that part).

| design | variability | type-I at 0.80 | type-I at 1.25 | power at 0.90 | failed studies | AUC0-inf coverage (0.90) | AUC0-inf mean log width |
|---|---|---|---|---|---|---|---|
| n40_rich | low | 0.056 [0.038, 0.080] | 0.036 [0.021, 0.056] | 0.984 [0.969, 0.993] | 24/1500 | 0.866 | 0.077 |
| n40_rich | high | 0.036 [0.021, 0.056] | 0.016 [0.007, 0.031] (deflated) | 0.534 [0.489, 0.578] | 658/1500 | 0.886 | 0.113 |
| n24_rich | low | 0.050 [0.033, 0.073] | 0.054 [0.036, 0.078] | 0.910 [0.881, 0.934] | 83/1500 | 0.850 | 0.097 |
| n24_rich | high | 0.034 [0.020, 0.054] | 0.032 [0.018, 0.051] | 0.530 [0.485, 0.574] | 528/1500 | 0.860 | 0.141 |
| n24_sparse | low | 0.044 [0.028, 0.066] | 0.036 [0.021, 0.056] | 0.876 [0.844, 0.904] | 127/1500 | 0.869 | 0.102 |
| n24_sparse | high | 0.040 [0.025, 0.061] | 0.034 [0.020, 0.054] | 0.580 [0.535, 0.624] | 387/1500 | 0.869 | 0.146 |
| n40_very_sparse | low | 0.040 [0.025, 0.061] | 0.028 [0.015, 0.047] (deflated) | 0.928 [0.902, 0.949] | 103/1500 | 0.884 | 0.088 |
| n40_very_sparse | high | 0.042 [0.026, 0.063] | 0.024 [0.012, 0.042] (deflated) | 0.782 [0.743, 0.817] | 234/1500 | 0.881 | 0.120 |

### Arm `population`

500 studies a cell. Every failed study is in its denominator. The type-I acceptance region is [0.032, 0.070]. Selection: `geometric_population`: selected n40_very_sparse (adequate n40_very_sparse; indeterminate none). The invocation that wrote the report took 24.6 h (a run resumed from its checkpoint counts only that part).

| design | variability | type-I at 0.80 | type-I at 1.25 | power at 0.90 | failed studies | AUC0-inf coverage (0.90) | AUC0-inf mean log width |
|---|---|---|---|---|---|---|---|
| n24_rich | low | 0.028 [0.015, 0.047] (deflated) | 0.034 [0.020, 0.054] | 0.916 [0.888, 0.939] | 36/1500 | 0.845 | 0.093 |
| n24_rich | high | 0.030 [0.017, 0.049] (deflated) | 0.032 [0.018, 0.051] | 0.722 [0.680, 0.761] | 3/1500 | 0.858 | 0.136 |
| n40_very_sparse | low | 0.026 [0.014, 0.044] (deflated) | 0.016 [0.007, 0.031] (deflated) | 0.978 [0.961, 0.989] | 13/1500 | 0.885 | 0.084 |
| n40_very_sparse | high | 0.036 [0.021, 0.056] | 0.018 [0.008, 0.034] (deflated) | 0.874 [0.842, 0.902] | 3/1500 | 0.884 | 0.114 |

### SIR and population: the full grids against the reduced runs

Each reduced run is the first replicates of two of the full grid's designs. The table gives how many
of its studies the full run reproduced (status, verdict and fitted effects, all equal), and how many
of the full run's studies have the same fitted effects as the geometric arm's study of that replicate.

| arm | reduced studies reproduced | full studies with the geometric arm's fitted effects |
|---|---|---|
| `sir` | 1200/1200 | 12000/12000 |
| `population` | 1200/1200 | 6000/6000 |

**Rates on the designs the reduced runs covered.** The two runs differ only in the number of studies.
The geometric column is the full geometric arm on the full run's studies; the population arm's target
differs from its typical-subject target.

| arm | design | variability | rate | reduced | full | geometric, full |
|---|---|---|---|---|---|---|
| `sir` | n24_rich | high | type-I at 0.80 | 0.070 | 0.034 | 0.048 |
| `sir` | n24_rich | high | type-I at 1.25 | 0.030 | 0.032 | 0.050 |
| `sir` | n24_rich | high | power at 0.90 | 0.600 | 0.530 | 0.802 |
| `sir` | n24_rich | low | type-I at 0.80 | 0.080 | 0.050 | 0.048 |
| `sir` | n24_rich | low | type-I at 1.25 | 0.050 | 0.054 | 0.060 |
| `sir` | n24_rich | low | power at 0.90 | 0.950 | 0.910 | 0.960 |
| `sir` | n40_very_sparse | high | type-I at 0.80 | 0.070 | 0.042 | 0.052 |
| `sir` | n40_very_sparse | high | type-I at 1.25 | 0.010 | 0.024 | 0.028 |
| `sir` | n40_very_sparse | high | power at 0.90 | 0.860 | 0.782 | 0.928 |
| `sir` | n40_very_sparse | low | type-I at 0.80 | 0.050 | 0.040 | 0.036 |
| `sir` | n40_very_sparse | low | type-I at 1.25 | 0.010 | 0.028 | 0.030 |
| `sir` | n40_very_sparse | low | power at 0.90 | 0.920 | 0.928 | 0.988 |
| `population` | n24_rich | high | type-I at 0.80 | 0.050 | 0.030 | 0.048 |
| `population` | n24_rich | high | type-I at 1.25 | 0.020 | 0.032 | 0.050 |
| `population` | n24_rich | high | power at 0.90 | 0.800 | 0.722 | 0.802 |
| `population` | n24_rich | low | type-I at 0.80 | 0.050 | 0.028 | 0.048 |
| `population` | n24_rich | low | type-I at 1.25 | 0.040 | 0.034 | 0.060 |
| `population` | n24_rich | low | power at 0.90 | 0.950 | 0.916 | 0.960 |
| `population` | n40_very_sparse | high | type-I at 0.80 | 0.070 | 0.036 | 0.052 |
| `population` | n40_very_sparse | high | type-I at 1.25 | 0.010 | 0.018 | 0.028 |
| `population` | n40_very_sparse | high | power at 0.90 | 0.960 | 0.874 | 0.928 |
| `population` | n40_very_sparse | low | type-I at 0.80 | 0.050 | 0.026 | 0.036 |
| `population` | n40_very_sparse | low | type-I at 1.25 | 0.010 | 0.016 | 0.030 |
| `population` | n40_very_sparse | low | power at 0.90 | 0.980 | 0.978 | 0.988 |

**Why the full SIR run's studies were unqualified** (2128 of 12000).

| condition failed | low variability | high variability | all |
|---|---|---|---|
| failed evaluations | 0 | 1646 | 1646 |
| proposal under-dispersed | 226 | 0 | 226 |
| fit at a boundary + proposal under-dispersed | 71 | 0 | 71 |
| dOFV test | 31 | 30 | 61 |
| failed evaluations + unconverged mode search in a draw | 0 | 60 | 60 |
| failed evaluations + dOFV test + proposal under-dispersed | 0 | 23 | 23 |
| dOFV test + proposal under-dispersed | 0 | 17 | 17 |
| failed evaluations + dOFV test | 0 | 9 | 9 |
| failed evaluations + proposal under-dispersed | 0 | 6 | 6 |
| fit at a boundary | 6 | 0 | 6 |
| failed evaluations + dOFV test + unconverged mode search in a draw + proposal under-dispersed | 0 | 1 | 1 |
| failed evaluations + unconverged mode search in a draw + proposal under-dispersed | 0 | 1 | 1 |
| unconverged mode search in a draw | 0 | 1 | 1 |

Among the 1646 studies unqualified only for failed evaluations, the failed fraction of SIR's
candidates is small: 1243 at 0.1% or less, 1550 at 0.5% or less, 1609 at 1.0% or less, 1642 at 2.5% or less. The run allows none (`maximum_failure_fraction` 0). A study within SIR's
default of 1% and meeting every other condition would have been qualified under it; what it would have
concluded is not recorded, so no rate under that rule is given here.

**The SIR rates with the unqualified studies left out of the denominator**, beside the geometric arm
on all of a cell's studies and on the same qualified ones.

| design | variability | rate | SIR, all studies | SIR, qualified studies | geometric, all studies | geometric, SIR's qualified studies |
|---|---|---|---|---|---|---|
| n24_rich | high | type-I at 0.80 | 0.034 (500) | 0.052 (326) | 0.048 | 0.049 |
| n24_rich | high | power at 0.90 | 0.530 (500) | 0.803 (330) | 0.802 | 0.818 |
| n24_rich | high | type-I at 1.25 | 0.032 (500) | 0.050 (319) | 0.050 | 0.044 |
| n24_rich | low | type-I at 0.80 | 0.050 (500) | 0.053 (472) | 0.048 | 0.051 |
| n24_rich | low | power at 0.90 | 0.910 (500) | 0.960 (474) | 0.960 | 0.979 |
| n24_rich | low | type-I at 1.25 | 0.054 (500) | 0.057 (471) | 0.060 | 0.064 |
| n24_sparse | high | type-I at 0.80 | 0.040 (500) | 0.054 (371) | 0.044 | 0.051 |
| n24_sparse | high | power at 0.90 | 0.580 (500) | 0.790 (367) | 0.794 | 0.787 |
| n24_sparse | high | type-I at 1.25 | 0.034 (500) | 0.045 (378) | 0.044 | 0.050 |
| n24_sparse | low | type-I at 0.80 | 0.044 (500) | 0.048 (458) | 0.044 | 0.044 |
| n24_sparse | low | power at 0.90 | 0.876 (500) | 0.954 (459) | 0.956 | 0.969 |
| n24_sparse | low | type-I at 1.25 | 0.036 (500) | 0.039 (457) | 0.036 | 0.037 |
| n40_rich | high | type-I at 0.80 | 0.036 (500) | 0.065 (275) | 0.056 | 0.062 |
| n40_rich | high | power at 0.90 | 0.534 (500) | 0.947 (282) | 0.960 | 0.968 |
| n40_rich | high | type-I at 1.25 | 0.016 (500) | 0.028 (289) | 0.036 | 0.024 |
| n40_rich | low | type-I at 0.80 | 0.056 (500) | 0.057 (493) | 0.058 | 0.057 |
| n40_rich | low | power at 0.90 | 0.984 (500) | 0.996 (494) | 0.998 | 0.998 |
| n40_rich | low | type-I at 1.25 | 0.036 (500) | 0.037 (491) | 0.034 | 0.035 |
| n40_very_sparse | high | type-I at 0.80 | 0.042 (500) | 0.050 (424) | 0.052 | 0.052 |
| n40_very_sparse | high | power at 0.90 | 0.782 (500) | 0.907 (431) | 0.928 | 0.926 |
| n40_very_sparse | high | type-I at 1.25 | 0.024 (500) | 0.029 (414) | 0.028 | 0.029 |
| n40_very_sparse | low | type-I at 0.80 | 0.040 (500) | 0.043 (465) | 0.036 | 0.039 |
| n40_very_sparse | low | power at 0.90 | 0.928 (500) | 0.994 (467) | 0.988 | 0.994 |
| n40_very_sparse | low | type-I at 1.25 | 0.028 (500) | 0.030 (465) | 0.030 | 0.032 |

### SIR, reduced run: the per-study seeds, and its unqualified studies

**Before and after the per-study seeds.** The run before the fix (`reports/calibration_sir_reduced_d20396d0.json`) reused
the declared seeds in every study, so every study drew the same SIR candidates. The run after it
draws each study's own. The geometric column is the full geometric arm on the same studies, its
first 100 replicates (the fitted effects agree study by study, so the data are the same).
The last two columns compare SIR with geometric study by study on AUC0-inf: the mean of
`ln median(SIR) - ln median(geometric)`, and the mean ratio of their interval widths on the log
scale.

| design | variability | rate | SIR before | SIR after | geometric, same studies | unqualified before / after | SIR - geometric median (log) | width ratio |
|---|---|---|---|---|---|---|---|---|
| n24_rich | low | type-I at 0.80 | 0.14 | 0.08 | 0.08 | 6 / 3 | +0.0015 | 1.038 |
| n24_rich | low | type-I at 1.25 | 0.00 | 0.05 | 0.06 | 8 / 6 | +0.0015 | 1.037 |
| n24_rich | low | power at 0.90 | 0.94 | 0.95 | 0.98 | 6 / 3 | +0.0015 | 1.038 |
| n24_rich | high | type-I at 0.80 | 0.08 | 0.07 | 0.08 | 39 / 37 | +0.0020 | 1.017 |
| n24_rich | high | type-I at 1.25 | 0.01 | 0.03 | 0.04 | 39 / 32 | +0.0013 | 1.034 |
| n24_rich | high | power at 0.90 | 0.60 | 0.60 | 0.86 | 36 / 32 | +0.0027 | 1.016 |
| n40_very_sparse | low | type-I at 0.80 | 0.07 | 0.05 | 0.06 | 15 / 8 | +0.0016 | 1.048 |
| n40_very_sparse | low | type-I at 1.25 | 0.01 | 0.01 | 0.01 | 16 / 9 | +0.0017 | 1.050 |
| n40_very_sparse | low | power at 0.90 | 0.85 | 0.92 | 1.00 | 15 / 8 | +0.0016 | 1.048 |
| n40_very_sparse | high | type-I at 0.80 | 0.11 | 0.07 | 0.10 | 15 / 15 | +0.0013 | 1.052 |
| n40_very_sparse | high | type-I at 1.25 | 0.01 | 0.01 | 0.01 | 18 / 15 | +0.0017 | 1.039 |
| n40_very_sparse | high | power at 0.90 | 0.83 | 0.86 | 0.99 | 16 / 13 | +0.0016 | 1.038 |

The shared Monte Carlo error is gone. SIR's type-I error at each limit is now within a few points
of the geometric arm's on the same studies. What asymmetry is left, such as 0.07 against
0.01 in the high-variability very sparse design (geometric:
0.10 against 0.01), the geometric arm shows on the same studies too, so
it belongs to this sample of 100 studies. Study by study, SIR's median sits a little above the geometric arm's and
its interval is a few percent wider. SIR's power is lower where many of its studies were
unqualified.

**Why a study's SIR was unqualified.** Each unqualified study's record holds the conditions SIR's
qualification tested, except one in this run: whether the final proposal was under-dispersed,
which the record has carried since (`sir_stopping`). A study that met every condition its record
holds failed that one, by elimination. This run was made with the strictest rule on failed
candidate evaluations: none allowed (`maximum_failure_fraction` 0) and the failures tested. SIR's
default is now 1%.

| design | variability | studies | failed evaluations | failed evaluations + unconverged mode search in a draw | dOFV test | unconverged mode search in a draw | fit at a boundary | proposal under-dispersed (by elimination) |
|---|---|---|---|---|---|---|---|---|
| n24_rich | low | 300 | 0 | 0 | 0 | 0 | 9 | 3 |
| n24_rich | high | 300 | 98 | 3 | 0 | 0 | 0 | 0 |
| n40_very_sparse | low | 300 | 0 | 0 | 3 | 0 | 1 | 21 |
| n40_very_sparse | high | 300 | 41 | 0 | 1 | 1 | 0 | 0 |

Among the studies unqualified only for failed evaluations, the failed fraction of SIR's 12,000
candidates is small: 115 at 0.1% or less, 133 at 0.5% or less, 136 at 1.0% or less, 139 at 2.5% or less (of 139). Each failed candidate has no weight and stays in
SIR's candidate counts either way.

**With the unqualified studies left out of the denominator.** Under the default every study is in
its cell's denominator and an unqualified one counts as not bioequivalent. A design request may
declare `gates.unqualified_studies: excluded` instead. That changes only the denominator, so these
rates are exact for this run. Each cell shows the rate and, in brackets, its denominator. Leaving
them out is not neutral: the studies SIR could not qualify are not a random sample of the cell. In
the high-variability rich design the type-I error at 0.80 rises from 0.07 to
0.11 on the 63 studies left.

| design | variability | type-I at 0.80, all studies | type-I at 0.80, qualified studies | type-I at 1.25, all studies | type-I at 1.25, qualified studies | power at 0.90, all studies | power at 0.90, qualified studies |
|---|---|---|---|---|---|---|---|
| n24_rich | low | 0.08 (100) | 0.08 (97) | 0.05 (100) | 0.05 (94) | 0.95 (100) | 0.98 (97) |
| n24_rich | high | 0.07 (100) | 0.11 (63) | 0.03 (100) | 0.04 (68) | 0.60 (100) | 0.88 (68) |
| n40_very_sparse | low | 0.05 (100) | 0.05 (92) | 0.01 (100) | 0.01 (91) | 0.92 (100) | 1.00 (92) |
| n40_very_sparse | high | 0.07 (100) | 0.08 (85) | 0.01 (100) | 0.01 (85) | 0.86 (100) | 0.99 (87) |

## Against an established NCA comparator

`just mie-be-nca` analyses the same simulated studies twice: by MIE (the design evaluator, geometric
arm, typical subject; it writes each study it simulates with `--studies`) and by observed-sample NCA
with average bioequivalence: PKNCA 0.12.1.9000 for Cmax and AUClast (linear-up/log-down, a
pre-dose zero), then nlme 3.1.169's `lme(log(x) ~ sequence + period + formulation, random = ~1 | subject), REML, 90% interval of the formulation contrast`, both metrics inside
0.80-1.25. 100 studies a cell. The two are not required to agree: MIE reads the
model's continuous trajectory and NCA the observed samples.

The comparator's own data handling is checked first. PKNCA and an independent NumPy implementation of
the same two definitions agree on all 52800 profiles to a relative
5.5e-13.

![MIE against NCA on the same studies](assets/nca-comparison.png)

| design | truth | true GMR | MIE BE rate | NCA BE rate | both / MIE only / NCA only / neither | NCA not evaluable | log GMR correlation (AUC) |
|---|---|---|---|---|---|---|---|
| n24_rich | low_125 | 1.25 | 0.04 [0.01, 0.10] | 0.03 [0.01, 0.09] | 3/1/0/96 | 0 | 0.995 |
| n24_rich | low_090 | 0.90 | 1.00 [0.96, 1.00] | 0.93 [0.86, 0.97] | 93/7/0/0 | 0 | 0.995 |
| n24_rich | high_090 | 0.90 | 0.82 [0.73, 0.89] | 0.74 [0.64, 0.82] | 74/8/0/18 | 0 | 0.992 |
| n24_sparse | low_125 | 1.25 | 0.06 [0.02, 0.13] | 0.03 [0.01, 0.09] | 3/3/0/94 | 0 | 0.984 |
| n24_sparse | low_090 | 0.90 | 0.98 [0.93, 1.00] | 0.94 [0.87, 0.98] | 93/5/1/1 | 0 | 0.984 |
| n24_sparse | high_090 | 0.90 | 0.78 [0.69, 0.86] | 0.66 [0.56, 0.75] | 64/14/2/20 | 0 | 0.987 |
| n40_very_sparse | low_125 | 1.25 | 0.03 [0.01, 0.09] | 0.02 [0.00, 0.07] | 2/1/0/97 | 0 | 0.973 |
| n40_very_sparse | low_090 | 0.90 | 1.00 [0.96, 1.00] | 0.99 [0.95, 1.00] | 99/1/0/0 | 0 | 0.973 |
| n40_very_sparse | high_090 | 0.90 | 0.92 [0.85, 0.96] | 0.89 [0.81, 0.94] | 86/6/3/5 | 0 | 0.980 |

<!-- evidence-tier: full -->
