# The objective decomposed by endpoint and shared term

Issue #225 reports the declared population objective decomposed into each endpoint's conditional
data negative log-likelihood **at the joint mode** and the shared terms, at population and subject
level and along a fit's accepted points. The contract is in
[`docs/objective-decomposition.md`](../../docs/objective-decomposition.md); `mantra
objective-decomposition` prints it as tables or as `mantra.objective-decomposition-report/v1alpha1`.
This directory is the evidence. Every number below is rendered from `reports/` by
`validation/scripts/objective_decomposition_evidence.py`, which `just validation` runs with
`--check`.

For a subject `i` with conditional mode `eta_i`,

```
L_i = sum_e D_ie + P_i + (1/2 ln|H_i| - q_i/2 ln 2 pi)
```

`D_ie` is endpoint `e`'s records' fully normalized terms at `eta_i`, the mode **every** endpoint's
records determine together; it is not endpoint `e`'s own marginal likelihood and not its term at
the mode its records alone would give (section 3). `P_i` is the random-effect prior's density and
the last term the Laplace correction. Both are shared: they are reported at the level they are
added at and never divided among endpoints. OFV is `2 NLL`, labelled wherever it appears.

## 1. One evaluation, by term

The generating parent/metabolite model of #46 with the metabolite under a proportional error and a
third endpoint, a second parent assay `DV_Parent_B` declared with no records at all
(`fixtures/three_endpoint.model.json`), on #46's twelve-subject cohort (one censored parent row,
one excluded parent row, one missing metabolite row):

<!-- generated:objective-decomposition-population:begin -->
| Term | Likelihood or kind | Obs/Cens/Aggr/Miss/Excl | Scored | NLL | OFV |
|:--|:--|--:|--:|--:|--:|
| DV_Parent | additive_normal | 118/1/0/0/1 | 119 | 93.310609 | 186.621218 |
| DV_Metabolite | proportional_normal | 95/0/0/1/0 | 95 | 216.791255 | 433.582509 |
| DV_Parent_B | additive_normal | 0/0/0/0/0 | 0 | 0.000000 | 0.000000 |
| random_effect_prior (subject) | shared | 12 blocks |  | -6.049885 | -12.099770 |
| laplace_correction (subject) | shared | 12 blocks |  | 9.393571 | 18.787141 |
| total |  |  |  | 313.445549 | 626.891098 |

The terms sum to the objective with a residual of `-5.684e-14` against the declared rounding bound `2.615e-10`.
<!-- generated:objective-decomposition-population:end -->

The record-free endpoint is reported with zero terms rather than omitted; the missing and excluded
rows are counted and contribute nothing; the censored row is scored as `-ln Phi` on its own
endpoint.

## 2. Every term against an oracle with no MANTRA code

<!-- generated:objective-decomposition-checks:begin -->
| Case | Size | Agreement | Oracle |
|:--|--:|:--|:--|
| Parent (additive, censored row), metabolite (proportional), record-free endpoint | 12 subjects | record terms 4.1e-14 relative, prior 1.1e-16, correction 5.2e-07 | scipy `expm` predictions, `norm.logpdf`/`logcdf`, finite-difference curvature |
| Hidden-Markov endpoint (one forward-marginal term) | 20 subjects | 1.4e-15 relative | numpy forward algorithm, `poisson.pmf` |
| Aggregate records (MBMA truncated summary) | 11 records | counts, reconciliation, data + prior = conditional objective | identity (no independent density) |
| Occasion-level plan | 44 subjects by hand | subject prior once, Pi once per occasion group | Gaussian densities at the reported modes |
| Group-level plan | 2 groups | group prior once per group, member priors, one unit correction | Gaussian densities at the reported modes |
| Two-class mixture | 10 subjects | identity residuals 8.9e-16, 1.8e-15 | `L_i = L_ik - ln w_k + ln P(k\|y_i)` for every class |
| A subject failing by name (zero proportional variance) | 1 of 13 | counted, its records reported, in no term | the event document |
| Strict and relaxed thread counts | 1, 2, 5 threads | identical serializations | byte comparison |
<!-- generated:objective-decomposition-checks:end -->

The population tables are a left fold of the subjects' terms in canonical subject order, the
objective's own reduction, and agree with it bit for bit (`check_population`). A record whose term
does not factorize by record is attributed to its endpoint whole: the hidden-Markov endpoint is
one forward-algorithm term over its records (`attribution: forward_marginal`), never split per
record.

## 3. A term at the joint mode is not an endpoint-only quantity

The parent's term is reported at the joint mode. The parent-only model on the parent's records
(`fixtures/parent_only.*`) has its own mode, and the parent's records scored there give a
different number again:

<!-- generated:objective-decomposition-joint-mode:begin -->
| Subject | Joint mode | Parent-only mode | Reported parent term (joint mode) | Parent term at the parent-only mode | Parent-only evaluation's own term |
|:--|--:|--:|--:|--:|--:|
| subject-01 | -0.0638 | -0.0702 | 7.754882 | 7.743432 | 7.743432 |
| subject-02 | 0.2006 | 0.1897 | 4.655341 | 4.707222 | 4.707222 |
| subject-03 | -0.1178 | -0.1255 | 13.691597 | 13.666993 | 13.666993 |
| subject-04 | 0.2461 | 0.2366 | 6.556469 | 6.612449 | 6.612449 |
| subject-05 | -0.0669 | -0.0744 | 5.916193 | 5.902014 | 5.902014 |
| subject-06 | 0.0771 | 0.0656 | 8.860871 | 8.879471 | 8.879471 |
<!-- generated:objective-decomposition-joint-mode:end -->

## 4. A fit's path

`mantra fit` of #46's perturbed start for six iterations (`reports/fit.json`,
`reports/fit_report.txt`). Each change is after minus before, so a negative change is an
improvement, and each reconciles to its endpoint and shared parts within the bound both points
declare:

<!-- generated:objective-decomposition-fit:begin -->
| From | To | ΔNLL | Δ DV_Parent | Δ DV_Metabolite | Δ random_effect_prior | Δ laplace_correction | Residual |
|:--|:--|--:|--:|--:|--:|--:|--:|
| initial | step 1 | -3182.2967 | 136.4994 | -2925.1353 | -355.4773 | -38.1835 | 3.2e-12 |
| step 1 | step 2 | -369.1315 | -7.3720 | -363.7113 | 33.6553 | -31.7035 | 3.0e-12 |
| step 2 | step 3 | -569.6492 | -67.3241 | -482.0858 | -236.1788 | 215.9395 | -1.8e-12 |
| step 3 | step 4 | -1335.1160 | -51.2334 | -1283.8825 | -0.0000 | -0.0000 | -3.0e-12 |
| step 4 | final | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0e+00 |
| initial | final | -5456.1934 | 10.5699 | -5054.8150 | -558.0008 | 146.0525 | 9.1e-13 |
<!-- generated:objective-decomposition-fit:end -->

The total improves at every step while the parent's term worsens overall: the decomposition shows
what a total alone hides. The figure plots the same changes on a symmetric log scale.

![Each accepted step's change by endpoint and shared term](assets/fit_path_deltas.svg)

`reports/comparison_report.json` compares the fit with an evaluation of the generating model on the
same data: the model difference is marked, endpoints are aligned by the records they score, and an
input on different data is refused (`crates/mantra-cli/tests/objective_decomposition_cli.rs`).

## 5. Mutation sensitivity

Each plausible wrong decomposition, applied to the reports above, is rejected by the checks of
section 2:

<!-- generated:objective-decomposition-mutations:begin -->
| Wrong decomposition | Outcome | First reason |
|:--|:--|:--|
| every record on the first endpoint | rejected | subject-01 DV_Parent: data NLL 26.103136555659912 against 7.754882458360394 |
| excluded records scored | rejected | subject-07 DV_Parent: data NLL 7.400557559024261 against 6.400557559024349 |
| the prior dropped | rejected | subject-01: expected one subject-level prior, got [] |
| the prior apportioned by record count | rejected | subject-01 DV_Parent: data NLL 7.399518256479104 against 7.754882458360394 |
| endpoints reordered | rejected | subject-01: endpoints ['DV_Parent_B', 'DV_Metabolite', 'DV_Parent'] not in declaration order |
| failed subjects dropped from the counts | rejected | population DV_Parent: failed-subject records None against {'observed': 1, 'censored': 0, 'aggregate': 0, 'missing': 0, 'excluded': 0, 'scored': 0} |
| the group prior once per member | rejected | S0: does not reconcile |
<!-- generated:objective-decomposition-mutations:end -->

## 6. On demand

`just on-demand objective-decomposition-overhead` times `evaluate-population` and a 100-iteration
`fit` against the revision before issue #225, and requires the same objective bits from both.
`just on-demand ferx-objective-decomposition` scores each endpoint of FeRx's two-endpoint PK/PD
case (`validation/ferx/`, issue #23's matched model) with FeRx's own likelihood at MANTRA's joint
mode. Both reports carry the revision they ran at.

<!-- generated:objective-decomposition-on-demand:begin -->
Overhead against `497742c6`, run at `b3dc07eb` (darwin, 14 cores), medians:

| Command | Repeats | Before (s) | With the decomposition (s) | Time ratio | Peak memory ratio | Same objective bits |
|:--|--:|--:|--:|--:|--:|:--|
| evaluate-population | 15 | 0.038 | 0.040 | 1.058 | 1.035 | yes |
| fit | 3 | 7.230 | 7.208 | 0.997 | 0.965 | yes |

FeRx (`4a9510fe`) on `pkpd_two_endpoint` at 4 declared points, run at `3aa2c619`: each endpoint's term at MANTRA's joint mode, FeRx's `individual_nll` on that endpoint's records alone, its dropped `n/2 ln 2 pi` restored. Tolerance `1e-06` relative.

| Endpoint | Subject-points | Records scored | Worst relative difference |
|:--|--:|--:|--:|
| DV_PD | 48 | 240 | 5.9e-12 |
| DV_PK | 48 | 240 | 6.3e-14 |
<!-- generated:objective-decomposition-on-demand:end -->

No CI ran any of this (issue #13); the gates were run locally.
