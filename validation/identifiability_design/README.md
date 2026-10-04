# Identifiability design screen (issue #61)

`mantra identifiability <model> <events> --request ...` answers, **before fitting**, what the declared
doses, sampling times, endpoints and observation states can *locally* inform about the free
parameters, and (post-fit) whether a converged fit's realized-data geometry agrees. It is generated
from the artifacts in `fixtures/` by `just identifiability-design`
(`validation/scripts/identifiability_design_evidence.py`), which exits non-zero on any disagreement
with the independent oracle.

## What is claimed, and what is not

Every report names its information operator (kind, chart, expectation, random-effect treatment,
observation model, censoring/missing treatment, regularization), the evaluation points, the resolved
null and weak cutoffs and the supplied design. The strongest positive state is
`locally_identified_at_tested_points`: full numerical rank under that operator and chart at the
tested points. It is **not** global uniqueness, structural identifiability or finite-sample
precision. Nothing here proves two isolated solutions are the only ones; the bounded probe can find
a separated alternative, and its silence is not a proof. Eigenvalues, condition numbers, loadings and
the weak cutoff are chart- and scale-dependent; only rank is chart-invariant. The null and weak
cutoffs (`max(abs, rel x lambda_max)`, defaults `1e-10` and `1e-4`) are calibration choices.

![Design ablations, flip-flop and the #46 fitted spectrum](assets/identifiability_design.png)

## Cases

| Case | Mode | Operator | Points assessed | State | Rank |
|---|---|---|---|---|---|
| `oral_rich` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 1/1 | `locally_identified_at_tested_points` | 3/3 |
| `oral_sampling_2_6_12` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 1/1 | `locally_identified_at_tested_points` | 3/3 |
| `oral_late_only` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 1/1 | `locally_unidentifiable_under_design` | 2/3 |
| `oral_early_two` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 1/1 | `locally_unidentifiable_under_design` | 2/3 |
| `oral_single_time` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 1/1 | `locally_unidentifiable_under_design` | 1/3 |
| `oral_proportional` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 1/1 | `locally_identified_at_tested_points` | 3/3 |
| `amount` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 1/1 | `locally_unidentifiable_under_design` | 1/2 |
| `amount_probe` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 1/1 | `locally_unidentifiable_under_design` | 1/2 |
| `amount_ensemble` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 9/9 | `locally_unidentifiable_under_design` | 1/2 |
| `oral_flip_flop` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 1/1 | `candidate_global_ambiguity` | 3/3 |
| `oral_ensemble` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 9/9 | `locally_identified_at_tested_points` | 3/3 |
| `oral_special_point` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 9/9 | `weakly_informed_under_design` | 2/3 |
| `oral_monte_carlo` | `pre_fit_design` | `monte_carlo_expected_fim` | 1/1 | `locally_identified_at_tested_points` | 3/3 |
| `pm_pre_fit` | `pre_fit_design` | `individual_expected_fim_at_eta_zero` | 1/1 | `locally_unidentifiable_under_design` | 10/12 |
| `pm_post_fit` | `post_fit` | `population_laplace_nll_observed_hessian` | 1/1 | `locally_unidentifiable_under_design` | 10/15 |

## Analytical oracle and design ablations (acceptance: full rank, ablations)

The oracle (`identifiability_design_oracle.py`) differentiates the closed-form concentration by
complex step in the log chart and builds `N sum_t w J J^T` with numpy; it shares no code with mantra.

| Design | Times (h) | State | Rank | Null dim | Weak dim | Max relative error vs oracle |
|---|---|---|---|---|---|---|
| `oral_rich` | [1.0, 2.0, 6.0, 12.0, 24.0] | `locally_identified_at_tested_points` | 3 | 0 | 0 | 6.3e-15 |
| `oral_sampling_2_6_12` | [2.0, 6.0, 12.0] | `locally_identified_at_tested_points` | 3 | 0 | 0 | 1.1e-14 |
| `oral_late_only` | [18.0, 24.0, 36.0, 48.0] | `locally_unidentifiable_under_design` | 2 | 1 | 0 | 7.4e-09 |
| `oral_early_two` | [0.25, 0.5] | `locally_unidentifiable_under_design` | 2 | 1 | 0 | 8.9e-08 |
| `oral_single_time` | [2.0] | `locally_unidentifiable_under_design` | 1 | 2 | 0 | 7.0e-08 |

Removing the late samples leaves `log Ka` as the resolved null direction (angle to the oracle's
weakest eigenvector 2.4e-14 rad): past about five absorption half-lives `dC/d log Ka` is
exponentially small. Two early times cannot support three coordinates, and one time gives rank one.

## Exact continuous null (acceptance: CL/V)

An IV bolus read as an **amount** depends on the parameters only through `CL/V`. The report gives
one null *combination*, `log CL + log V`, and the estimable combination `log CL - log V`; neither
`CL` nor `V` is called unidentifiable on its own (each axis is exactly half inside the null
subspace). The same model read as a concentration has rank 2, so an
amount-treated-as-concentration mutation would fail the amount fixture. Both endpoints/records
project zero information onto the null subspace (`contributions` in the report).

## Parameter-dependent variance (mutation guard)

For `V = (sigma mu)^2` the Fisher weight is `1/V + 2/mu^2`; every eigenvalue is `1 + 2 sigma^2 =
1.08` times the mean-term-only value. The report matches the oracle with the
variance term (relative 4.1e-15); a mean-term-only implementation would be 8.0% off and
fail.

## Flip-flop (acceptance: separated alternatives)

For the oral model `(CL, V, Ka) -> (CL, V k/Ka, k)` with `k = CL/V` produces the same curve to round
off (oracle: 1.3e-15 absolute). Both solutions are full rank, so the
local screen alone calls the design `locally_identified_at_tested_points`; with the probe requested
the report is `candidate_global_ambiguity` and the probe's candidate matches the closed-form partner
to 2.2e-11. Search: 48 of 48 starts run; 21 converged back
to the reference, 1 to a non-equivalent point, 17 did not converge outside
the equivalence region and 0 failed (all counted, none dropped).

| Kind | Separation (chart) | Design discrepancy (SD) | Dense-grid max (SD) | Segment barrier (SD) | Starts here |
|---|---|---|---|---|---|
| separated_alternative | 1.79 | 1.2e-11 | 3.9e-11 | 2.51 | 9 |

The dense-grid column re-evaluates the candidate on a time grid the search never saw; the segment
barrier distinguishes this discrete alternative from the CL/V continuum (whose candidates are all
`connected_continuum`, so the verdict stays the local null).

## Point robustness

Subspaces at each point are compared with principal angles (not eigenvector signs or order).

| Case | Class | Verdict | Dimension by point | Max angle to anchor (rad) |
|---|---|---|---|---|
| `amount_ensemble` | null | `persistent` | [1, 1, 1, 1, 1, 1, 1, 1, 1] | 0.0e+00 |
| `amount_ensemble` | weak | `absent` | [0, 0, 0, 0, 0, 0, 0, 0, 0] | nan |
| `oral_ensemble` | null | `absent` | [0, 0, 0, 0, 0, 0, 0, 0, 0] | nan |
| `oral_ensemble` | weak | `absent` | [0, 0, 0, 0, 0, 0, 0, 0, 0] | nan |
| `oral_special_point` | null | `point_specific` | [1, 0, 0, 0, 0, 0, 0, 0, 0] | 0.0e+00 |
| `oral_special_point` | weak | `point_specific` | [0, 1, 1, 1, 1, 0, 0, 0, 1] | nan |

At `Ka = CL/V` the oral curve is symmetric in `(Ka, k)`, so the information loses rank at that one
point only: the audit reports the null as `point_specific` and the design as
`weakly_informed_under_design`, not as a resolved null.

## Monte Carlo path

60 replicates, fixed seed 20261004: the report reproduces byte for byte
(also with `--threads 1`) and every direction carries a delta-method eigenvalue uncertainty; classes
`informed, informed, informed` (an interval that straddles a cutoff is `indeterminate`, never rounded).

## #46 parent/metabolite

Pre-fit (generating values, eta-zero expected FIM): rank 10 of 12. The null space equals the
kernel of the analytical rate map (the ten rate constants every amount curve depends on) to
2.3e-09 rad, and both endpoints are numerically zero on it.

| Null combination (pre-fit, log chart, row-reduced) |
|---|
| +1·`log_CL_RENAL` +1·`log_V_PARENT` +1·`log_Q_TISSUE` +1·`log_V_TISSUE` +1·`log_CL_HEPATIC` |
| +1·`log_CL_MET` +1·`log_V_MET` |

Post-fit (`laplace_observed_hessian`, full theta, fitted values of `reports/fit.json`): the converged
fit is rank 10 of 15.

| Null combination (fitted point, row-reduced) |
|---|
| +1·`log_CL_RENAL` -172·`log_Q_TISSUE` |
| +1·`log_V_PARENT` +173·`log_Q_TISSUE` +1·`log_CL_HEPATIC` |
| +1·`log_V_TISSUE` |
| +1·`log_CL_MET` +1·`log_V_MET` |
| +1·`omega_log_cholesky_0_0` |

| Coordinate | Start | Fitted | Ran to a boundary | Flag |
|---|---|---|---|---|
| `log_KA` | 3.04 | 2.52 | no |  |
| `log_CL_RENAL` | 0.645 | 1.88 | no |  |
| `log_V_PARENT` | 23.6 | 20.2 | no |  |
| `log_Q_TISSUE` | 1.69 | 0.0109 | yes | ran to a boundary, and the fixed-effect displacement lies 99 |
| `log_V_TISSUE` | 45.9 | 1.6e+06 | yes | ran to a boundary, and the fixed-effect displacement lies 99 |
| `log_CL_HEPATIC` | 25.4 | 31.4 | no |  |
| `log_K_BILIARY` | 0.609 | 0.532 | no |  |
| `log_K_GALLBLADDER` | 0.322 | 0.304 | no |  |
| `log_K_EHC` | 0.709 | 0.849 | no |  |
| `log_K_MET` | 0.254 | 0.293 | no |  |
| `log_CL_MET` | 4.59 | 3.95 | no |  |
| `log_V_MET` | 17.7 | 20.5 | no |  |

`Q_TISSUE` and `V_TISSUE` ran to a boundary *and* 99% of the fixed-effect
displacement lies in the fitted null/weak subspace; other coordinates are never flagged by contact
alone. The expected design had rank 10 at the start and 8 at the fitted
values; the two are different operators at different points and need not agree.

## Event semantics, schemas and mutation controls

Observed, censored, aggregate, missing, excluded and dose records stay distinct
(`crates/mantra-identifiability/tests/event_states.rs`): realized values are never read, missing and
excluded records add exactly zero information but are counted, a censored record is refused unless
the design approximation is declared, and an unsupported expected-information endpoint (a hidden
Markov chain) is reported as `unsupported`. Requests and reports validate against
`schemas/identifiability-{request,report}.schema.json`; a mutated report and an unnamed
operator are rejected (both checked above).

## Limitations and open items

* Eta-only plans for the probe and post-fit operators; occasion/group-aware plans support only the
  latent-zero expected screen. The group/occasion zero screens do not yet honour held parameters
  (the operator errors rather than mislabeling).
* The observed Hessian has no additive per-record decomposition: post-fit attribution uses the
  expected information of the same design at the fitted point projected onto the fixed-effect shadow
  of the fitted subspaces, and says so.
* The directional objective probe is a slice, not a profile; use `mantra explore` for profiles.
* R bindings (a separate submodule) are not yet extended; they should consume these schemas.
