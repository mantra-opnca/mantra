# Sparse-library proposals for empirical effect functions (issue #227)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just on-demand sindy-effect-study`; a smoke run never writes it.

<!-- stamp:start -->
Reports and the revision each was made at:

- `engine`: `25ec7496` (working tree dirty)
- `population`: `25ec7496` (working tree dirty)
- `dosing`: `25ec7496` (working tree dirty)
- `series`: `25ec7496` (working tree dirty)
<!-- stamp:end -->

<!-- outcome:start -->
The smoke tier runs every experiment at a size that gates nothing. The limits below are the full tier's, applied to it only to show the table.
<!-- outcome:end -->

<!-- gates:start -->
| Group | Gate | Declared | Value | Verdict | n | Note |
|:---|---:|---:|---:|---:|---:|---:|
| engine | `oracle_coefficient_rel` | <= 1e-08 | 3.02e-11 | pass | 21 | 0 path settings differ from the oracle |
| engine | `noiseless_planted_class_support_recovered_fraction` | = 1.0 | 1.000 | pass | 5 |  |
| engine | `units_change_identical_support_fraction` | = 1.0 | 1.000 | pass | 1 |  |
| engine | `units_change_coefficient_rel` | <= 1e-10 | 3.19e-16 | pass | 1 |  |
| engine | `thread_invariance` | bitwise at 1, 2 and 8 threads | yes | pass | 3 |  |
| proposal | `relative_function_error_vs_teacher_met_fraction` | >= 0.9 within 0.1 | 0.000 | fail | 5 |  |
| proposal | `selected_class_support_bootstrap_frequency_median` | >= 0.6 | 1.000 | pass | 5 |  |
| proposal | `class_support_jaccard_under_resampling_median` | >= 0.7 | 1.000 | pass | 5 |  |
| proposal | `null_nonconstant_proposal_rate` | <= 0.1 | 0.500 | fail | 2 |  |
| proposal | `confident_wrong_equation_rate (truth absent)` | <= 0.1 | 0.000 | pass | 1 |  |
| refit | `refit_converged_fraction` | >= 0.95 | 1.000 | pass | 51 | 0 replicates did not complete |
| refit | `held_out_deficit_vs_true_form_median` | <= 0.02 | 0.00062 | pass | 1 |  |
| refit | `held_out_vs_best_conventional_form_median` | <= 0.02 | -0.004 | pass | 1 |  |
| refit | `held_out_vs_teacher_median` | <= 0.02 | -0.005 | pass | 1 |  |
| refit | `relative_function_error_vs_truth_after_refit_met_fraction` | >= 0.8 within 0.2 | 0.000 | fail | 1 |  |
| refit | `confirmation_split_interval_coverage` | in [0.88, 0.99] | n/a | not_evaluated | 0 | the cell is not in this tier |
| operational | `wall_time_ratio_vs_enumeration` | <= 0.5 | 0.003 | pass | 5811 | enumeration extrapolated from a sample |
<!-- gates:end -->

<!-- engine:start -->
| Fixture | Kind | Teacher noise | LASSO: class support recovered | LASSO: error vs truth | Thresholding: recovered | Thresholding: error vs truth | LASSO, one-SE rule: recovered | LASSO, one-SE: error vs truth |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| power | well_specified | 0.0 | 1/1 | 6.15e-16 | 1/1 | 1.24e-14 |  |  |
| power | well_specified | 0.1 | 1/1 | 0.126 | 1/1 | 0.182 | 1/1 | 0.126 |
| power_and_saturating | well_specified | 0.0 | 1/1 | 4.44e-14 | 1/1 | 3.76e-14 |  |  |
| power_and_saturating | well_specified | 0.1 | 1/1 | 0.082 | 1/1 | 0.167 | 1/1 | 0.083 |
| interaction | well_specified | 0.0 | 1/1 | 3.45e-16 | 1/1 | 3.45e-16 |  |  |
| interaction | well_specified | 0.1 | 0/1 | 0.341 | 0/1 | 0.341 | 1/1 | 0.139 |
| null | null | 0.0 | 1/1 | 0.000 | 1/1 | 0.000 |  |  |
| null | null | 0.1 | 1/1 | 0.279 | 1/1 | 0.279 | 1/1 | 0.279 |
| states | well_specified | 0.0 | 1/1 | 1.71e-16 | 1/1 | 4.44e-14 |  |  |
| states | well_specified | 0.1 | 1/1 | 0.133 | 1/1 | 0.137 | 1/1 | 0.133 |
| collinear_terms | adversarial | 0.0 | 1/1 | 8.88e-16 | 1/1 | 2.55e-11 |  |  |
| collinear_terms | adversarial | 0.1 | 1/1 | 0.077 | 1/1 | 0.136 | 1/1 | 0.077 |
| truth_absent | adversarial | 0.0 | truth absent | 0.193 | truth absent | 0.197 |  |  |
| truth_absent | adversarial | 0.1 | truth absent | 0.178 | truth absent | 0.179 | truth absent | 0.178 |
<!-- engine:end -->

<!-- invariance:start -->
| Quantity | Value |
|:---|---:|
| Engine runs (completed / planned) | 21/21 |
| Largest coefficient difference from the oracle (well-conditioned supports) | 3.02e-11 |
| Largest fitted-value difference from the oracle | 5.84e-05 |
| Proposals on a support with condition number above 1e4 | 6 |
| Path settings whose support differs from the oracle's | 0/666 |
| Path settings undecided (within rounding of a threshold) | 0 |
| LASSO path settings the oracle's coordinate descent did not settle on (not compared) | 111 |
| Documents identical at 1, 2 and 8 threads | yes |
| Change of units, lasso: identical support | 1/1 |
| Change of units, lasso: largest coefficient difference | 3.19e-16 |
| Change of units, stlsq: identical support | 1/1 |
| Change of units, stlsq: largest coefficient difference | 1.81e-12 |
| Change of an input's chart: another library, another search (terms differ) | 1/1 |
<!-- invariance:end -->

<!-- population:start -->
| Cell | Replicates completed | Teacher error vs truth | Class support recovered (null: nonconstant) | Selected class-support frequency | Refit error vs truth | Held-out vs true form | Held-out vs best conventional | Held-out vs teacher | Held-out vs null |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 1/1 | 0.368 | 0/1 | 0.200 | 0.354 | 0.00062 | -0.004 (power_both) | -0.005 | -0.231 |
| null | 1/1 | 1.526 | 1/1 | 0.000 | 0.511 | n/a | 0.053 (power_both) | -0.114 | 0.048 |
<!-- population:end -->

<!-- sensitivity:start -->
Each entry: class support recovered (in the null cell, nonconstant proposals) over completed replicates; median number of terms.

| Cell | LASSO, teacher's uncertainty | Thresholding, teacher's uncertainty | LASSO, one-SE | Thresholding, one-SE |
|:---|---:|---:|---:|---:|
| base | 0/1; 4 | 0/1; 7 | 0/1; 4 | 0/1; 7 |
| null | 1/1; 3 | 1/1; 2 | 1/1; 4 | 1/1; 4 |
<!-- sensitivity:end -->

<!-- entries:start -->
| Entry (base cell) | Converged | Median objective | Median held-out score | Median error vs truth | Uncertainty qualified |
|:---|---:|---:|---:|---:|---:|
| proposal (primary) | 1/1 | 332.868 | 3.3954 | 0.354 | 1/1 |
| teacher | 1/1 | 332.743 | 3.4003 | n/a | 1/1 |
| null | 1/1 | 357.943 | 3.6259 | 1.030 | 1/1 |
| allometric | 1/1 | 346.410 | 3.5122 | 0.563 | 1/1 |
| power_both | 1/1 | 334.722 | 3.3999 | 0.195 | 1/1 |
| linear_both | 1/1 | 338.818 | 3.4411 | 0.407 | 1/1 |
| true_form | 1/1 | 334.323 | 3.3948 | 0.194 | 1/1 |
<!-- entries:end -->

<!-- control:start -->
| Cell | Completed | EBE regression: class support recovered | EBE regression: error vs truth | Refitted proposal: error vs truth |
|:---|---:|---:|---:|---:|
| base | 1/1 | 1/1 | 0.355 | 0.354 |
<!-- control:end -->

<!-- cost:start -->
Wall time on a machine that was not quiet; the fit counts are beside it. The enumeration refits carry no held-out folds or uncertainty step, which favours it.

| Quantity (base cell, medians) | Value |
|:---|---:|
| Teacher fits (every subject and each fold), s | 1.009 |
| Sampling, s | 0.054 |
| Proposal search under both rules, with resamples, s | 1.527 |
| Refits and held-out training fits, s | 1.838 |
| Discovery, total, s | 4.428 |
| Population fits per replicate | 27 |
| Library terms | 13 |
| Supports up to the largest retained proposal's size | 5811 |
| Supports refitted directly (a keyed sample) | 6 |
| Seconds per direct refit | 0.220 |
| Enumeration, s (extrapolated) | 1276.327 |
| Discovery over enumeration | 0.003 |
| Threads | 4 |
<!-- cost:end -->

<!-- dosing:start -->
| Truth | Completed | Engine vs recursion (largest relative) | Circular request refused | Class support recovered (constant: nonconstant) | Refit error vs truth | Held-out vs true form | Held-out vs Emax form | Held-out vs teacher | Held-out vs constant F |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| falling | 1/1 | 7.04e-16 | 1/1 | 1/1 | 0.063 | -0.020 | -0.319 | 0.019 | -11.131 |
| constant | 1/1 | 9.14e-16 | 1/1 | 1/1 | 0.084 | -0.025 | -0.026 | -0.063 | -0.022 |
<!-- dosing:end -->

<!-- series:start -->
| Completed | Engine vs closed form (largest relative) | Sampled inputs are the declared series values | Class support recovered | Proposal error vs truth | Held-out vs true form |
|:---|---:|---:|---:|---:|---:|
| 1/1 | 9.47e-16 | 1/1 | 0/1 | 0.088 | 0.053 |
<!-- series:end -->

<!-- figures:start -->
![Class-support recovery on analytic functions by teacher noise, for each solver and complexity rule.](assets/recovery-smoke.png)

Class-support recovery on analytic functions by teacher noise, for each solver and complexity rule.

![The base cell's first replicate: the truth, the teacher fitted on every subject and the refitted proposal along each input.](assets/functions-smoke.png)

The base cell's first replicate: the truth, the teacher fitted on every subject and the refitted proposal along each input.

![Held-out score of the refitted proposal against the true form, the best conventional form and the teacher, by cell (nats per subject; below zero favours the proposal).](assets/held_out-smoke.png)

Held-out score of the refitted proposal against the true form, the best conventional form and the teacher, by cell (nats per subject; below zero favours the proposal).

![Bioavailability against the pre-dose concentration: truth, teacher samples and the refitted proposal.](assets/dosing-smoke.png)

Bioavailability against the pre-dose concentration: truth, teacher samples and the refitted proposal.
<!-- figures:end -->

<!-- evidence-tier: smoke -->
