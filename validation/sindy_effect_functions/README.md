# Sparse-library proposals for empirical effect functions (issue #227)

Research evidence for `mantra propose-effect` (`docs/effect-discovery.md` is the decision record):
can a SINDy-style sparse search over a declared library turn a flexible estimate of a typed effect
function into a compact expression that compiles, refits under `LaplaceContinuous` and holds up
out of sample? The method is sparse symbolic regression of a static or event-scoped map. It is not
SINDy: no state derivative is regressed and no dynamics are identified.

The limits were preregistered in [`protocol.json`](protocol.json) before the engine existed and
are frozen; the renderer refuses a protocol whose content no longer matches its digest. This page
is the full tier. [`README.smoke.md`](README.smoke.md) is the every-commit slice, which runs every
experiment at a size that gates nothing.

<!-- stamp:start -->
Reports and the revision each was made at:

- `engine`: `d3ac51c0`
- `population`: `d3ac51c0`
- `dosing`: `d3ac51c0`
- `series`: `d3ac51c0`
<!-- stamp:end -->

A rule that also scores design points (issue #378) has its own page: [`DESIGN_RULE.md`](DESIGN_RULE.md).

## Outcome

<!-- outcome:start -->
**Decision: `research_only`**

Limits not met: `relative_function_error_vs_teacher_met_fraction`, `refit_converged_fraction`, `relative_function_error_vs_truth_after_refit_met_fraction`.

The discrepancy rule was met (a support within 1.5 times the teacher's variance was on the path) in 741 of 743 primary runs with an uncertain teacher; this gates nothing.

Stage C (the alternating method): not triggered (1 of 11 well-specified cells exceed the preregistered held-out gap, and the trigger also requires every limit to be met).
<!-- outcome:end -->

<!-- gates:start -->
| Group | Gate | Declared | Value | Verdict | n | Note |
|:---|---:|---:|---:|---:|---:|---:|
| engine | `oracle_coefficient_rel` | <= 1e-08 | 5.56e-11 | pass | 1760 | 10 path settings differ from the oracle |
| engine | `noiseless_planted_class_support_recovered_fraction` | = 1.0 | 1.000 | pass | 330 |  |
| engine | `units_change_identical_support_fraction` | = 1.0 | 1.000 | pass | 30 |  |
| engine | `units_change_coefficient_rel` | <= 1e-10 | 2.19e-15 | pass | 30 |  |
| engine | `thread_invariance` | bitwise at 1, 2 and 8 threads | yes | pass | 3 |  |
| proposal | `relative_function_error_vs_teacher_met_fraction` | >= 0.9 within 0.1 | 0.016 | fail | 743 |  |
| proposal | `selected_class_support_bootstrap_frequency_median` | >= 0.6 | 1.000 | pass | 743 |  |
| proposal | `class_support_jaccard_under_resampling_median` | >= 0.7 | 1.000 | pass | 743 |  |
| proposal | `null_nonconstant_proposal_rate` | <= 0.1 | 0.075 | pass | 80 |  |
| proposal | `confident_wrong_equation_rate (truth absent)` | <= 0.1 | 0.000 | pass | 60 |  |
| refit | `refit_converged_fraction` | >= 0.95 | 0.990 | fail | 9810 | 3 replicates did not complete |
| refit | `held_out_deficit_vs_true_form_median` | <= 0.02 | 6.94e-09 | pass | 143 |  |
| refit | `held_out_vs_best_conventional_form_median` | <= 0.02 | -0.001 | pass | 143 |  |
| refit | `held_out_vs_teacher_median` | <= 0.02 | -0.017 | pass | 143 |  |
| refit | `relative_function_error_vs_truth_after_refit_met_fraction` | >= 0.8 within 0.2 | 0.385 | fail | 143 |  |
| refit | `confirmation_split_interval_coverage` | in [0.88, 0.99] | 0.950 | pass | 240 |  |
| operational | `wall_time_ratio_vs_enumeration` | <= 0.5 | 0.006 | pass | 8177 | enumeration extrapolated from a sample |
<!-- gates:end -->

### Reading the outcome

The search does what it was asked as a proposal step, and the decision is still `research_only`.

- **What held.** Every planted support is recovered from a noiseless teacher, the result does not
  depend on units or threads, and the engine agrees with its oracle. A refitted proposal scores
  out of sample within the margin of the true form, of the best prespecified conventional form
  and of the teacher. A null truth gets a nonconstant proposal in fewer than one run in ten,
  intervals from a confirmation split cover as declared, and discovery costs under one percent of
  enumerating the library.
- **The teacher-distance limit fails by construction.** The primary rule stops at the smallest
  support inside the teacher's own uncertainty, so it does not follow the teacher to within 0.10.
  The limit was written for a search that takes the teacher as exact; the owner kept it as
  preregistered, and it is reported as failing.
- **The refitted function is not the truth's function.** In the median well-specified cell the
  refit is 0.15 to 0.63 of the truth's spread away from it, and so is the true form refitted on
  the same data (0.197 in the base cell against the proposal's 0.277). These populations do not
  hold the function to within 0.2, which is why the held-out scores agree while the function-error
  limit fails. The limit asked more than the data carry at these sizes.
- **Three replicates were lost, and the convergence gate counts them.** Of the fits that ran, 99%
  converged. Two sparse-sampling replicates had no usable cross-fitted row (in one, no fitted row
  at all; in the other, a row with no teacher standard error), and one network-teacher replicate
  had a non-finite value at a design point. All three stay in the denominator.
- **A network is not a usable teacher here.** Its error against the truth is some 30 times the
  truth's spread, the discrepancy rule then admits the constant, and every proposal from it is
  constant. The spline teacher is the one the positive results rest on.
- **Misspecification shows where it should.** With a spline teacher that cannot represent the
  truth, the proposal is 0.065 nats per subject worse than the true form; with the library
  missing the truth's term it is 0.005 worse.
- **Stage C is not triggered.** The one well-specified cell past the preregistered gap is the
  network teacher's, where the fault is the teacher and not the propose-then-refit split, and the
  trigger needs every limit met as well. The alternating method was not prototyped.

The first full-tier run (at `d9dd928f`) also missed the oracle limit, at `3.6e-8`: the unpenalized
fit solved the normal equations alone, which loses digits on a nearly collinear support. The fit
now corrects that solution twice by its own residual, and this run is of that code. No other
verdict moved between the two runs.

The primary arm is the LASSO path under the `teacher_discrepancy` rule, which admits the smallest
support the teacher cannot be told apart from, given the teacher's own standard error at each
row. It was named primary in the protocol's amendment, after the smoke tier and before any
full-tier run: with the teacher taken as exact (the `one_se` rule), a search follows the teacher's
estimation error, and proposed nonconstant functions under a null truth. Where a teacher is exact
(noise 0 on analytic functions) there is no uncertainty to read and the primary rule is `one_se`.
The thresholding solver and the `one_se` rule on an uncertain teacher are reported against the
same limits and gate nothing.

## How the evidence is made

Every data set is drawn by NumPy alone (`validation/scripts/sindy_effect_*.py`); the engine sees
typed samples, models and events, never a truth. Each workflow runs through the `mantra` binary.

1. **Engine on analytic functions.** Typed samples of a known function of body weight and renal
   function, with Gaussian teacher error on the chart, searched by both solvers. Each run is
   checked against the study's own oracle (`sindy_effect_common.py`: its own term functions,
   least squares by `numpy.linalg.lstsq`, thresholding with the ridge as augmented rows,
   coordinate-descent LASSO), which shares no code with the engine or with `mantra-reference`.
2. **Populations.** A closed-form one-compartment intravenous bolus with the effect on clearance.
   The teacher is a restricted cubic spline of each covariate (a declared network in one cell),
   fitted on every subject and on each cross-fitting fold's training events. The proposals are
   refitted beside the teacher, the null, three prespecified conventional forms and the true form,
   each with held-out scores over the same folds. Cells vary one factor of the base cell at a
   time.
3. **Bioavailability from the pre-dose concentration.** Repeated intravenous doses whose
   bioavailability falls with the concentration before the dose; the teacher is a hand-written
   expansion on an event-scoped individual parameter, sampled at each dose from the state before
   it. The data's own recursion is the oracle of the engine's predictions.
4. **A time-varying driver.** Renal function is a series covariate that changes at each dose; the
   effect is sampled at each series event through the engine's own read of the series.

The thresholding solver's ridge was set to 1% of the scaled columns' unit diagonal after the first
smoke runs, where a ridge of `1e-6` left its path on these collinear libraries holding nearly every
term or none. No full-tier result was seen before that choice.

## Figures

<!-- figures:start -->
![Class-support recovery on analytic functions by teacher noise, for each solver and complexity rule.](assets/recovery.png)

Class-support recovery on analytic functions by teacher noise, for each solver and complexity rule.

![The base cell's first replicate: the truth, the teacher fitted on every subject and the refitted proposal along each input.](assets/functions.png)

The base cell's first replicate: the truth, the teacher fitted on every subject and the refitted proposal along each input.

![Held-out score of the refitted proposal against the true form, the best conventional form and the teacher, by cell (nats per subject; below zero favours the proposal).](assets/held_out.png)

Held-out score of the refitted proposal against the true form, the best conventional form and the teacher, by cell (nats per subject; below zero favours the proposal).

![Bioavailability against the pre-dose concentration: truth, teacher samples and the refitted proposal.](assets/dosing.png)

Bioavailability against the pre-dose concentration: truth, teacher samples and the refitted proposal.

![Propofol clearance relative to its own value at 70 kg and 35 years: along weight and along age with the other input at its reference, and at each age band's median weight and age, for the spline teacher at its design points and four refitted forms.](assets/propofol.png)

Propofol clearance relative to its own value at 70 kg and 35 years: along weight and along age with the other input at its reference, and at each age band's median weight and age, for the spline teacher at its design points and four refitted forms.
<!-- figures:end -->

## 1. The engine on analytic functions

Class support is recovered where the selected terms' equivalence classes (columns correlated at or
above 0.98 over the fitted rows) are the truth's. Error is the root mean square difference from
the truth on the chart over the fitted rows, relative to the truth's standard deviation there (to
0.1 chart units where the truth is constant).

<!-- engine:start -->
| Fixture | Kind | Teacher noise | LASSO: class support recovered | LASSO: error vs truth | Thresholding: recovered | Thresholding: error vs truth | LASSO, one-SE rule: recovered | LASSO, one-SE: error vs truth |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | well_specified | 0.0 | 30/30 | 8.73e-17 | 3/30 | 1.39e-16 |  |  |
| linear | well_specified | 0.05 | 30/30 | 0.014 | 9/30 | 0.025 | 10/10 | 0.014 |
| linear | well_specified | 0.15 | 29/30 | 0.059 | 13/30 | 0.076 | 9/10 | 0.073 |
| power | well_specified | 0.0 | 30/30 | 1.72e-17 | 30/30 | 9.61e-17 |  |  |
| power | well_specified | 0.05 | 30/30 | 0.031 | 29/30 | 0.034 | 10/10 | 0.036 |
| power | well_specified | 0.15 | 30/30 | 0.108 | 18/30 | 0.188 | 10/10 | 0.071 |
| exponential | well_specified | 0.0 | 30/30 | 1.83e-16 | 30/30 | 1.81e-16 |  |  |
| exponential | well_specified | 0.05 | 30/30 | 0.021 | 30/30 | 0.021 | 9/10 | 0.021 |
| exponential | well_specified | 0.15 | 29/30 | 0.061 | 28/30 | 0.061 | 8/10 | 0.068 |
| saturating | well_specified | 0.0 | 30/30 | 5.54e-17 | 29/30 | 1.09e-16 |  |  |
| saturating | well_specified | 0.05 | 30/30 | 0.057 | 26/30 | 0.066 | 9/10 | 0.052 |
| saturating | well_specified | 0.15 | 18/30 | 0.234 | 11/30 | 0.335 | 10/10 | 0.148 |
| power_and_saturating | well_specified | 0.0 | 30/30 | 1.3e-16 | 29/30 | 1.58e-16 |  |  |
| power_and_saturating | well_specified | 0.05 | 30/30 | 0.043 | 24/30 | 0.048 | 7/10 | 0.047 |
| power_and_saturating | well_specified | 0.15 | 15/30 | 0.261 | 14/30 | 0.201 | 9/10 | 0.141 |
| interaction | well_specified | 0.0 | 30/30 | 1.33e-16 | 30/30 | 1.33e-16 |  |  |
| interaction | well_specified | 0.05 | 30/30 | 0.044 | 30/30 | 0.044 | 9/10 | 0.050 |
| interaction | well_specified | 0.15 | 2/30 | 0.325 | 4/30 | 0.310 | 9/10 | 0.156 |
| correlated_inputs | well_specified | 0.0 | 30/30 | 1.24e-17 | 26/30 | 1.31e-17 |  |  |
| correlated_inputs | well_specified | 0.05 | 30/30 | 0.042 | 30/30 | 0.042 | 10/10 | 0.038 |
| correlated_inputs | well_specified | 0.15 | 28/30 | 0.096 | 27/30 | 0.101 | 7/10 | 0.082 |
| boundary | well_specified | 0.0 | 30/30 | 1.44e-17 | 16/30 | 1.52e-16 |  |  |
| boundary | well_specified | 0.05 | 30/30 | 0.044 | 21/30 | 0.068 | 10/10 | 0.037 |
| boundary | well_specified | 0.15 | 29/30 | 0.130 | 10/30 | 0.210 | 10/10 | 0.119 |
| weak | well_specified | 0.0 | 30/30 | 1.68e-17 | 1/30 | 1.000 |  |  |
| weak | well_specified | 0.05 | 1/30 | 1.006 | 0/30 | 1.006 | 7/10 | 0.281 |
| weak | well_specified | 0.15 | 0/30 | 1.146 | 0/30 | 1.146 | 0/10 | 1.210 |
| null | null | 0.0 | 30/30 | 0.000 | 30/30 | 0.000 |  |  |
| null | null | 0.05 | 30/30 | 0.022 | 30/30 | 0.022 | 9/10 | 0.035 |
| null | null | 0.15 | 30/30 | 0.116 | 30/30 | 0.116 | 10/10 | 0.126 |
| states | well_specified | 0.0 | 30/30 | 2.65e-17 | 30/30 | 1.07e-16 |  |  |
| states | well_specified | 0.05 | 29/30 | 0.046 | 30/30 | 0.057 | 10/10 | 0.054 |
| states | well_specified | 0.15 | 29/30 | 0.133 | 25/30 | 0.169 | 10/10 | 0.119 |
| collinear_terms | adversarial | 0.0 | 30/30 | 2e-17 | 30/30 | 1.29e-16 |  |  |
| collinear_terms | adversarial | 0.05 | 30/30 | 0.033 | 30/30 | 0.063 | 9/10 | 0.030 |
| collinear_terms | adversarial | 0.15 | 30/30 | 0.112 | 27/30 | 0.126 | 10/10 | 0.089 |
| truth_absent | adversarial | 0.0 | truth absent | 0.201 | truth absent | 0.192 |  |  |
| truth_absent | adversarial | 0.05 | truth absent | 0.170 | truth absent | 0.167 | truth absent | 0.168 |
| truth_absent | adversarial | 0.15 | truth absent | 0.183 | truth absent | 0.183 | truth absent | 0.196 |
| overcomplete | adversarial | 0.0 | 24/30 | 1.17e-16 | 29/30 | 1.57e-16 |  |  |
| overcomplete | adversarial | 0.05 | 27/30 | 0.051 | 24/30 | 0.052 | 8/10 | 0.057 |
| overcomplete | adversarial | 0.15 | 14/30 | 0.211 | 6/30 | 0.262 | 6/10 | 0.112 |
| nonsmooth | adversarial | 0.0 | truth absent | 0.478 | truth absent | 0.443 |  |  |
| nonsmooth | adversarial | 0.05 | truth absent | 0.480 | truth absent | 0.378 | truth absent | 0.500 |
| nonsmooth | adversarial | 0.15 | truth absent | 0.550 | truth absent | 0.493 | truth absent | 0.550 |
| input_error | adversarial | 0.0 | 28/30 | 0.459 | 14/30 | 0.459 |  |  |
| input_error | adversarial | 0.05 | 0/30 | 0.452 | 0/30 | 0.444 | 9/10 | 0.450 |
| input_error | adversarial | 0.15 | 17/30 | 0.479 | 4/30 | 0.481 | 8/10 | 0.467 |
<!-- engine:end -->

<!-- invariance:start -->
| Quantity | Value |
|:---|---:|
| Engine runs (completed / planned) | 1760/1760 |
| Largest coefficient difference from the oracle (well-conditioned supports) | 5.56e-11 |
| Largest fitted-value difference from the oracle | 0.007 |
| Proposals on a support with condition number above 1e4 | 445 |
| Path settings whose support differs from the oracle's | 10/52308 |
| Path settings undecided (within rounding of a threshold) | 0 |
| LASSO path settings the oracle's coordinate descent did not settle on (not compared) | 12728 |
| Documents identical at 1, 2 and 8 threads | yes |
| Change of units, lasso: identical support | 30/30 |
| Change of units, lasso: largest coefficient difference | 2.19e-15 |
| Change of units, stlsq: identical support | 30/30 |
| Change of units, stlsq: largest coefficient difference | 1.88e-08 |
| Change of an input's chart: another library, another search (terms differ) | 3/3 |
<!-- invariance:end -->

## 2. Populations: propose, then refit

Held-out columns are the refitted primary proposal's score less the comparator's, in nats per
subject over the cross-fitting folds (lower is better, so a negative number favours the
proposal); the preregistered margin is 0.02.

<!-- population:start -->
| Cell | Replicates completed | Teacher error vs truth | Class support recovered (null: nonconstant) | Selected class-support frequency | Refit error vs truth | Held-out vs true form | Held-out vs best conventional | Held-out vs teacher | Held-out vs null |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 20/20 | 0.415 | 15/20 | 1.000 | 0.277 | 1.63e-05 | -0.001 (power_both) | -0.012 | -0.199 |
| null | 20/20 | 0.864 | 6/20 | 1.000 | 0.000 | n/a | -0.005 (allometric) | -0.033 | 0.000 |
| few_subjects | 10/10 | 0.713 | 4/10 | 0.783 | 0.629 | -0.003 | -0.003 (power_both) | -0.067 | -0.152 |
| many_subjects | 10/10 | 0.219 | 10/10 | 1.000 | 0.169 | 0.000543 | -0.000238 (power_both) | -0.008 | -0.209 |
| sparse_sampling | 8/10 | 0.307 | 5/8 | 1.000 | 0.269 | -6.23e-08 | -0.0009 (power_both) | -0.011 | -0.168 |
| high_iiv | 10/10 | 0.642 | 2/10 | 0.917 | 0.604 | -0.004 | -0.005 (power_both) | -0.030 | -0.027 |
| high_residual | 10/10 | 0.462 | 5/10 | 0.950 | 0.378 | 0.002 | -0.000136 (power_both) | -0.015 | -0.139 |
| correlated_inputs | 10/10 | 0.250 | 9/10 | 0.867 | 0.150 | 8.07e-08 | -0.00028 (power_both) | -0.009 | -0.271 |
| narrow_coverage | 10/10 | 0.449 | 2/10 | 1.000 | 0.347 | -0.002 | -0.002 (power_both) | -0.021 | -0.148 |
| linear_and_exponential | 10/10 | 0.261 | 9/10 | 1.000 | 0.163 | 0.000906 | -0.020 (linear_both) | -0.029 | -0.543 |
| teacher_misspecified | 10/10 | 0.576 | 0/10 | 1.000 | 0.553 | 0.065 | 0.066 (power_both) | -0.011 | -0.182 |
| library_misspecified | 10/10 | 0.297 | n/a | 0.933 | 0.294 | 0.005 | 0.005 (power_both) | -0.011 | -0.221 |
| network_teacher | 3/3 | 37.673 | 0/3 | 1.000 | 1.003 | 0.116 | 0.110 (power_both) | -1.363 | 0.000 |
| confirmation_split | 40/40 | 0.245 | 37/40 | 1.000 | 0.201 | -9.63e-08 | -9.25e-05 (power_both) | n/a | -0.209 |
| realistic | 10/10 | 0.233 | n/a | 1.000 | 0.227 | 0.006 | -0.005 (power_both) | -0.018 | -0.243 |
| realistic_network | 2/3 | 27.549 | n/a | 1.000 | 1.060 | 0.237 | 0.233 (power_both) | -0.239 | 0.000 |
<!-- population:end -->

### The teacher's uncertainty against the teacher taken as exact

<!-- sensitivity:start -->
Each entry: class support recovered (in the null cell, nonconstant proposals) over completed replicates; median number of terms.

| Cell | LASSO, teacher's uncertainty | Thresholding, teacher's uncertainty | LASSO, one-SE | Thresholding, one-SE |
|:---|---:|---:|---:|---:|
| base | 15/20; 2.00 | 11/20; 3.50 | 9/20; 3.50 | 9/20; 8.00 |
| null | 6/20; 0.00 | 6/20; 0.00 | 20/20; 4.00 | 17/20; 5.00 |
| few_subjects | 4/10; 1.50 | 3/10; 5.00 | 7/10; 3.00 | 4/10; 4.50 |
| many_subjects | 10/10; 2.00 | 9/10; 5.50 | 5/10; 4.00 | 5/10; 7.00 |
| sparse_sampling | 5/8; 2.00 | 5/8; 4.50 | 4/8; 4.00 | 5/8; 6.50 |
| high_iiv | 2/10; 1.00 | 2/10; 2.00 | 2/10; 3.00 | 2/10; 6.00 |
| high_residual | 5/10; 2.00 | 3/10; 4.50 | 6/10; 3.00 | 4/10; 4.50 |
| correlated_inputs | 9/10; 2.00 | 5/10; 6.00 | 5/10; 2.50 | 4/10; 7.00 |
| narrow_coverage | 2/10; 1.00 | 7/10; 4.50 | 7/10; 4.00 | 6/10; 8.00 |
| linear_and_exponential | 9/10; 2.00 | 7/10; 5.50 | 6/10; 4.50 | 4/10; 8.50 |
| teacher_misspecified | 0/10; 1.00 | 0/10; 2.00 | 1/10; 1.00 | 0/10; 3.00 |
| library_misspecified | n/a; 2.00 | n/a; 4.00 | n/a; 4.00 | n/a; 4.50 |
| network_teacher | 0/3; 0 | 0/3; 0 | 0/3; 0 | 0/3; 0 |
| confirmation_split | 37/40; 2.00 | 29/40; 5.00 | 29/40; 3.00 | 23/40; 7.00 |
| realistic | n/a; 2.00 | n/a; 5.00 | n/a; 3.50 | n/a; 8.00 |
| realistic_network | n/a; 0.00 | n/a; 0.00 | n/a; 0.00 | n/a; 0.00 |
<!-- sensitivity:end -->

### The base cell's entries

<!-- entries:start -->
| Entry (base cell) | Converged | Median objective | Median held-out score | Median error vs truth | Uncertainty qualified |
|:---|---:|---:|---:|---:|---:|
| proposal (primary) | 20/20 | 329.836 | 3.3875 | 0.277 | 20/20 |
| teacher | 20/20 | 328.657 | 3.3962 | n/a | 20/20 |
| null | 20/20 | 346.281 | 3.5429 | 1.010 | 20/20 |
| allometric | 20/20 | 333.184 | 3.4093 | 0.560 | 20/20 |
| power_both | 20/20 | 330.730 | 3.3899 | 0.202 | 20/20 |
| linear_both | 20/20 | 331.765 | 3.4043 | 0.386 | 20/20 |
| true_form | 20/20 | 330.508 | 3.3886 | 0.197 | 20/20 |
<!-- entries:end -->

### The control: regression on empirical Bayes estimates

The decision record does not accept empirical Bayes estimates as a teacher. This control runs the
same search on the null model's clearance modes as though they were the function.

<!-- control:start -->
| Cell | Completed | EBE regression: class support recovered | EBE regression: error vs truth | Refitted proposal: error vs truth |
|:---|---:|---:|---:|---:|
| base | 10/10 | 7/10 | 0.323 | 0.277 |
| sparse_sampling | 10/10 | 3/10 | 1.002 | 0.269 |
<!-- control:end -->

### Cost against enumerating the library

<!-- cost:start -->
Wall time on a machine that was not quiet; the fit counts are beside it. The enumeration refits carry no held-out folds or uncertainty step, which favours it.

| Quantity (base cell, medians) | Value |
|:---|---:|
| Teacher fits (every subject and each fold), s | 1.810 |
| Sampling, s | 0.087 |
| Proposal search under both rules, with resamples, s | 1.635 |
| Refits and held-out training fits, s | 1.733 |
| Discovery, total, s | 5.307 |
| Population fits per replicate | 54.000 |
| Library terms | 13 |
| Supports up to the largest retained proposal's size | 8177 |
| Supports refitted directly (a keyed sample) | 200 |
| Seconds per direct refit | 0.105 |
| Enumeration, s (extrapolated) | 859.676 |
| Discovery over enumeration | 0.006 |
| Threads | 8 |
<!-- cost:end -->

## 3. Bioavailability from the pre-dose concentration

<!-- dosing:start -->
| Truth | Completed | Engine vs recursion (largest relative) | Circular request refused | Class support recovered (constant: nonconstant) | Refit error vs truth | Held-out vs true form | Held-out vs Emax form | Held-out vs teacher | Held-out vs constant F |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| falling | 20/20 | 9.88e-16 | 20/20 | 20/20 | 0.026 | -2.31e-08 | -0.128 | -0.020 | -11.213 |
| constant | 20/20 | 9.14e-16 | 20/20 | 1/20 | 0.000 | -0.007 | -0.006 | -0.029 | 0.000 |
<!-- dosing:end -->

The lowered slot reads the same pre-dose driver as the teacher. The driver has a unit and the
grammar has no literal with one, so its reference and scale are parameters in that unit which the
refit holds. A request to evaluate the target after its own dose is refused as
`circular_evaluation_context`.

## 4. A time-varying driver

<!-- series:start -->
| Completed | Engine vs closed form (largest relative) | Sampled inputs are the declared series values | Class support recovered | Proposal error vs truth | Held-out vs true form |
|:---|---:|---:|---:|---:|---:|
| 10/10 | 1.85e-15 | 10/10 | 9/10 | 0.023 | -1.37e-08 |
<!-- series:end -->

## 5. Comparators and a published data set (on demand)

These three runs gate nothing: the protocol's limits are applied to sections 1 to 4 alone.

### PySINDy's thresholded least squares

PySINDy is a comparator, never an oracle and never a dependency of the engine (the optional
`comparators` dependency group). It is given the engine's standardized columns, thresholds and
ridge, and the supports are compared along the path.

<!-- pysindy:start -->
Run at `d3ac51c0`.

| Quantity | Value |
|:---|---:|
| PySINDy / scikit-learn / NumPy | 1.7.5 / 1.3.2 / 1.26.4 |
| Fixtures compared | linear, power, exponential, saturating, power_and_saturating, correlated_inputs, boundary, weak, null, truth_absent, nonsmooth |
| Fixtures left out (interactions or repeated columns) | interaction, overcomplete, collinear_terms, states, input_error |
| Path settings giving the same support | 1540/1540 |
<!-- pysindy:end -->

### The symbolic regression network of Wahlquist, Sundell and Soltesz (2024)

A NumPy re-implementation from the paper's description, not the authors' Julia code, run on this
study's `realistic` cell: a deterministic model with no random effect, trained on the median
absolute logarithmic error and pruned by salience. The pruned network is then written as an
expression and refitted under `LaplaceContinuous` beside the study's entries.

<!-- srnet:start -->
Run at `d3ac51c0`. Re-implementation of Wahlquist, Sundell and Soltesz (2024) in NumPy; simulated data; finite-difference gradients. Replicates completed: 5/5.

| Replicate | Status | Parameters kept | Network error vs truth | Refit | Refitted network: held-out | Primary proposal: held-out | True form: held-out |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0 | completed | 12 | 0.400 | failed | n/a | 3.4624 | 3.4839 |
| 1 | completed | 12 | 0.341 | converged | 3.1927 | 3.1625 | 3.1560 |
| 2 | completed | 12 | 1.056 | failed | n/a | 3.6832 | 3.7206 |
| 3 | completed | 12 | 0.159 | unconverged | 3.4255 | 3.3491 | 3.3330 |
| 4 | completed | 12 | 0.550 | failed | n/a | 3.5421 | 3.5320 |
<!-- srnet:end -->

Salience pruning leaves parameters the population likelihood carries no information on: three of
the five pruned networks are refused by the refit, which names the uninformed coordinate, and a
fourth does not converge. The one that converges scores 0.03 nats per subject behind the primary
proposal on the same data. The network was not run on the propofol data.

### Propofol: clearance against weight and age

The data of Eleveld et al. as redistributed by Wahlquist et al., fetched at a pinned commit and
digest and never committed. A three-compartment model with fixed allometric sizes on the volumes
(exponent 1) and inter-compartmental clearances (0.75) and a random effect on clearance alone
(with a second on the central volume, two subjects' Laplace terms went nearly singular and no fit
reached a stationary point); the one learned slot is clearance, its teacher a restricted cubic spline of weight and of age. Each proposal is refitted beside the null,
an allometric power, that power times a maturation in age, and the product of the paper's Eq. 10
expressions for `k10` and `V1` with its coefficients re-estimated. This is one slot with random effects, where the paper learns six
parameter maps with none: a comparison of functional form on clearance, not a reproduction.

<!-- propofol:start -->
Run at `6c8275bb`.

| Quantity | Value |
|:---|---:|
| Source | `wahlquisty/learning-pharmacometric-covariate-structures` at `939d3069`, `symbreg/data/dataframe.csv` (MIT); fetched, never committed |
| Subjects used / in the file | 1033/1033 |
| Observations / doses | 15433 / 39344 |
| Weight range (kg); age range (y) | [0.68, 160.0]; [0.0027, 88.0] |
| Status | completed |
| Fits planned / failed / not converged | 56 / 0 / 3 |
| Teacher (spline on weight and age) converged | yes |

Subjects by age band:

| Age band | Subjects | Median age (y) | Median weight (kg) |
|:---|---:|---:|---:|
| under 2 y | 66 | 0.33 | 6.4 |
| 2 to 11 y | 117 | 6.00 | 21.0 |
| 12 to 17 y | 16 | 14.96 | 53.0 |
| 18 to 64 y | 664 | 44.00 | 75.0 |
| 65 y and over | 170 | 70.00 | 75.0 |

The arms. Each proposal is the LASSO path's under the teacher's uncertainty; `shape` is what the refit does with a saturating term's half-value.

| Arm | Age terms offered beyond the standard ones | Shape | Selected (LASSO) | Selected (thresholding) |
|:---|---:|---:|---:|---:|
| standard | none | held | WT:log, WT:saturating(0.1), AGE:linear | WT:log, WT:saturating(0.1), AGE:log, AGE:linear, AGE:saturating(0.05) |
| maturation | log_saturating(0.007), log_saturating(0.03), log_saturating(0.09) | held | WT:log, WT:saturating(0.1), AGE:linear, AGE:log_saturating(0.09) | WT:log, WT:saturating(0.1), AGE:linear, AGE:saturating(0.05) |
| maturation_estimated | log_saturating(0.007), log_saturating(0.03), log_saturating(0.09) | estimated | WT:log, WT:saturating(0.1), AGE:linear, AGE:log_saturating(0.09) | WT:log, WT:saturating(0.1), AGE:linear, AGE:saturating(0.05) |

Held-out scores are nats per held-out subject, lower better, over all subjects and within each age band.

| Entry | Terms | Status | Objective | Held-out | under 2 y | 2 to 11 y | 12 to 17 y | 18 to 64 y | 65 y and over | Uncertainty qualified |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| standard.proposal_0 | WT:log, WT:saturating(0.1), AGE:linear | converged | 14248.907 | 13.8750 | 8.650 | 15.437 | 17.544 | 14.815 | 10.812 | yes |
| standard.proposal_1 | WT:log, WT:saturating(0.1), AGE:log, AGE:linear, AGE:saturating(0.05) | converged | 14207.422 | 13.8301 | 8.008 | 15.391 | 17.511 | 14.817 | 10.813 | yes |
| standard.proposal_2 | WT:log, WT:saturating(0.1), AGE:log, AGE:linear | converged | 14237.090 | 13.8649 | 8.507 | 15.414 | 17.528 | 14.816 | 10.818 | yes |
| teacher |  | converged | 14238.113 | 13.8689 | 8.616 | 15.411 | 17.523 | 14.815 | 10.807 | yes |
| null |  | converged | 15094.569 | 14.8079 | 15.647 | 16.422 | 18.017 | 15.273 | 11.250 | yes |
| allometric |  | converged | 14345.706 | 13.9732 | 9.250 | 15.591 | 17.728 | 14.863 | 10.863 | yes |
| allometric_maturation |  | converged | 14250.089 | 13.8542 | 7.861 | 15.425 | 17.648 | 14.853 | 10.843 | yes |
| paper_eq10_form |  | converged | 14253.394 | 13.8729 | 8.751 | 15.389 | 17.520 | 14.812 | 10.807 | no |
| maturation.proposal_0 | WT:log, WT:saturating(0.1), AGE:linear, AGE:log_saturating(0.09) | converged | 14231.985 | 13.8646 | 8.400 | 15.439 | 17.522 | 14.821 | 10.823 | yes |
| maturation.proposal_1 | WT:log, WT:saturating(0.1), AGE:linear, AGE:saturating(0.05) | converged | 14233.941 | 13.8666 | 8.476 | 15.464 | 17.540 | 14.816 | 10.808 | yes |
| maturation.proposal_2 | WT:log, WT:saturating(0.1), AGE:linear | converged | 14248.907 | 13.8750 | 8.650 | 15.437 | 17.544 | 14.815 | 10.812 | yes |
| maturation_estimated.proposal_0 | WT:log, WT:saturating(0.1), AGE:linear, AGE:log_saturating(0.09) | converged | 14213.895 | 13.8753 | 8.619 | 15.415 | 17.519 | 14.821 | 10.818 | yes |
| maturation_estimated.proposal_1 | WT:log, WT:saturating(0.1), AGE:linear, AGE:saturating(0.05) | converged | 14235.532 | 13.9147 | 9.213 | 15.429 | 17.538 | 14.822 | 10.813 | yes |
| maturation_estimated.proposal_2 | WT:log, WT:saturating(0.1), AGE:linear | converged | 14237.999 | 13.9171 | 9.285 | 15.435 | 17.534 | 14.817 | 10.814 | yes |

Distance from the teacher. The first column is the proposal's relative error on the subjects' own rows before the refit; the others are the refitted entry's root mean square difference in log clearance at the teacher's design points.

| Entry | Subjects' rows, before refit | Along weight and along age | At the age bands' medians |
|:---|---:|---:|---:|
| standard.proposal_0 | 0.088 | 0.706 | 0.032 |
| standard.proposal_1 | 0.070 | 0.623 | 0.187 |
| standard.proposal_2 | 0.074 | 0.069 | 0.024 |
| allometric | n/a | 0.501 | 0.191 |
| allometric_maturation | n/a | 0.168 | 0.261 |
| paper_eq10_form | n/a | 0.568 | 0.066 |
| maturation.proposal_0 | 0.084 | 0.105 | 0.078 |
| maturation.proposal_1 | 0.078 | 1.466 | 0.116 |
| maturation.proposal_2 | 0.088 | 0.706 | 0.032 |
| maturation_estimated.proposal_0 | 0.084 | 0.444 | 0.146 |
| maturation_estimated.proposal_1 | 0.078 | 0.604 | 0.061 |
| maturation_estimated.proposal_2 | 0.088 | 0.713 | 0.082 |

Estimated half-values (an age term's in units of the 35-year reference, a weight term's of 70 kg):

| Entry | Parameter | Estimate |
|:---|---:|---:|
| allometric_maturation | `K_MAT` | 0.0015 |
| maturation_estimated.proposal_0 | `XI_K1` | 0.0582 |
| maturation_estimated.proposal_0 | `XI_K2` | 0.0003918 |
| maturation_estimated.proposal_1 | `XI_K1` | 0.0321 |
| maturation_estimated.proposal_1 | `XI_K2` | 1.3053 |
| maturation_estimated.proposal_2 | `XI_K1` | 0.0392 |
<!-- propofol:end -->

Every full fit converged; three fold fits of the estimated-shape arm did not. The search is run
with three libraries on the same teacher and folds: the standard one, the same with
`log_saturating` terms in age (a maturation, half-way at about 3 months, 1 year and 3 years of
postnatal age; the data carry no postmenstrual age), and that library again with each saturating
half-value estimated by the refit. The comparators add the conventional paediatric form, an
allometric power times a maturation with its half-way age estimated.

![Propofol clearance against weight and against age.](assets/propofol.png)

- **Offered a maturation term, the search selects it.** The LASSO path's primary proposal takes
  `AGE:log_saturating(0.09)` with the weight terms and a linear decline in age, where the standard
  library's primary has the linear decline alone.
- **That primary is closer to the teacher, which is what the proposal step is for.** On the
  subjects' own rows the two primaries are level before the refit (0.084 against 0.088), and at
  the age bands' medians both are close after it (0.08 and 0.03 in log clearance). Along each
  input taken alone they are not: the maturation primary is within 0.10 of the teacher and the
  standard primary 0.71 away, since it has no term for the fall of clearance toward birth and the
  refit loads that onto weight. An expression that matches the teacher input by input can be read
  one effect at a time and extrapolates as the teacher does.
- **The standard library did hold a faithful expression; it was not the primary.** Its third
  retained proposal reads age through `log` and `linear`, a power of age times an exponential
  decline, which also falls to zero at birth, and it is the closest to the teacher of every entry
  (0.07 along the inputs, 0.02 at the medians). The selection rule scores the subjects' rows
  alone, where these supports are level, so it cannot prefer the one whose effects separate; the
  new term changed which expression came first, not whether one existed.
- **None of this predicts better.** Over all subjects the entries other than the null and the
  plain allometric power are within 0.09 nats per subject of one another. In the 66 subjects under
  two years, the standard library's five-term proposal (8.01), which is far from the teacher, and
  the allometric-times-maturation form (7.86) score better than the maturation primary (8.40),
  the teacher (8.62) and the Eq. 10 form (8.75). The teacher is not the truth, and a proposal
  faithful to it inherits its error where it is weakest.
- **Estimating the half-value did not help and cost most of the run.** With the maturation's
  half-value free, the refit moves it from 3 years to about 5 days, the overall score is no better
  (13.875 against 13.865 held), and the arm took about 70 of the run's 89 minutes. The
  allometric-times-maturation form also puts its half-way age under a month: with weight in the
  model, postnatal age has little maturation left to describe in these data.

These are differences of a few tenths of a nat per subject in one band of 66 subjects over three
folds, with no standard error; they order nothing with confidence.

## What is not claimed

- That a selected expression is causal, biologically true, identified by the observations or valid
  outside the inputs' observed range.
- That selection frequencies are probabilities, or that an interval from an exploratory refit is a
  confirmatory statement. No chi-square reference is attached to a selected expression.
- Anything about neural components beyond their use as a teacher (#56, #103 and #177 stay `gen:X`).
- Reproduction of any external tool or result: every population in sections 1 to 4 is simulated,
  and section 5 states what each comparison is.

<!-- evidence-tier: full -->
