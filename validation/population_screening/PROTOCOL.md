# Population screening campaign: protocol (issue #50, Tier 8)

This protocol was committed before the first result. Its limits are in `protocol.json`, which
the study, the verifier and the renderer read; a changed limit is a new protocol version beside
this one. The maturity the screening reports stays `research_fixture` whatever the outcome:
the campaign measures the research policy's operating characteristics, it does not calibrate a
claim.

## What is generated

Every scenario names a **truth** package and a **base** package (the initial values a screening
starts from) built from the authoring templates (`crates/mantra-authoring/templates/`) through
the typed operations, and a candidate **space** declared as proposals on the catalog's axes
(`docs/model-screening.md`). For each information level (subjects x samples per subject) and
each replicate, a population is simulated from the truth with keyed seeds
(`KeyedRng(seed, scenario, replicate, subject, purpose)`): one bolus (or oral dose) of 100 mg at
time zero per subject, `samples` observation times spread over 0.5 to 24 h (the oral schedules
start at 0.25 h), residual noise from the truth's error model, no censoring. Every planned
replicate is kept: one whose screening fails is counted as failed in every rate's denominator.

The screening request is the same for every scenario apart from its proposals and its reference
(the base tuple): `LaplaceContinuous`, `Rtr`, the iteration budget, folds, NPDE replicates,
multistart and thresholds of `protocol.json`'s `request` block; the policy's objective margin is
`3.84` (the one-degree-of-freedom chi-square 95% point, in objective units, chosen as a familiar
scale and not as a test) and its separation threshold `4.0` (two standardized units of summed
mean difference, in the separation's own units). Both are the declared inputs of a research
policy, not universal tolerances.

## Scenarios

| id | family | truth | space | truth tuple | tiers |
|---|---|---|---|---|---|
| `iv_truth_1cmt` | recoverable | one-compartment IV bolus | disposition {1, 2} | one_compartment | smoke, full |
| `iv_truth_2cmt` | recoverable | two-compartment IV bolus, separated peripheral | disposition {1, 2} | two_compartment | smoke, full |
| `residual_truth_proportional` | recoverable | one-compartment IV, proportional error | residual {combined, proportional, additive} | proportional | smoke, full |
| `iiv_truth_no_ka` | recoverable | one-compartment oral, no IIV on Ka | iiv {all, no Ka} | no_iiv_ka | smoke, full |
| `tiny_peripheral_sparse` | ambiguous | two-compartment IV, peripheral the schedule barely sees | disposition {1, 2}, class {1, 2} | two_compartment (class) | smoke, full |
| `negative_3cmt_on_1cmt` | negative | the one-compartment truth | disposition {1, 2, 3} | one_compartment | full |

The ambiguous scenario's equivalence class is declared by the generator (the truth's peripheral
is below what the schedule informs), independently of the policy, which only reads the request's
`equivalence_classes`.

## Information levels and replicates

Smoke (every commit, `just population-screening`): 12 subjects x 4 samples, 2 replicates, five
scenarios. Full (on demand, `just population-screening-full`): 12 x 3, 12 x 6, 24 x 3, 24 x 6,
48 x 6; 20 replicates each; six scenarios.

## What is reported

Per scenario, information level and policy (`population_screening_policy/1`,
`population_screening_policy/2` since the amendment below, `objective_only/1`,
`condition_eigenvalue_only/1`): the planned, generated, evaluable, failed and summarized
replicate counts; the rates of `preferred`, `plausible_alternatives` and
`geometrically_indeterminate`; **recovery** (the preferred unit contains the truth tuple, or the
declared class); **false certainty** (preferred and the truth is not in it; for the ambiguous
scenario, any single-candidate preference); **false indeterminacy** (indeterminate in a
recoverable scenario); exact structural recovery (the preferred unit is exactly the truth tuple);
selected complexity (the mean number of structural parameters of the preferred candidate);
the top-evidence margin (the leader's objective advantage over the runner-up) and separation;
stability transitions (arms that moved the decision, per replicate); the held-out objective of
the truth candidate and of the leader; and, for the truth candidate's own fit, the bias, RMSE and
nominal 95% coverage (estimate +/- 1.96 reported SD) of CL and V, unconditional over planned
replicates and conditional on a qualified uncertainty report. Every proportion carries a Wilson
95% interval and its half-width. Every failure class is counted.

Since the fourth amendment, beside those: every parameter of the truth (fixed, residual, Omega
cells) from the truth candidate's own fit, unconditional and conditional on a qualified
uncertainty report, with the bias's Monte Carlo standard error, the mean nominal 95% interval
width and, for a variance, covariance or residual parameter, the **collapse frequency** (the
fit's metric carries no information on the coordinate, or its boundary diagnostics report it
collapsed); **proposal-level** true and false positives and misses per axis against the truth
tuple, **false inclusion** (any false positive), **overfit** and **underfit** (a single preferred
candidate strictly nesting, or nested in, the truth candidate by the frozen ledger's nesting) and
the duplicate-derivation rate of the candidate graph; the **in-sample NPDE** mean and variance of
the truth candidate and of the leader, whether the leader's held-out objective is at most the
truth's, whether the held-out best candidate is the truth and whether a preferred decision holds
it; a Monte Carlo standard error, `sd / sqrt(n)` over the independent replicates, beside every
reported mean (the replicates are independent by construction, keyed per scenario, replicate and
subject, and at most twenty per cell, so the error is analytic and no bootstrap seed is added;
an RMSE carries the bias's error beside it); and the fixture's declared **intended-use summary**
(`intended_use` on every scenario: `typical_concentration` at a declared time after the declared
dose, eta zero, with an envelope factor) simulated from the truth and from every fitted
candidate, with the truth fit's bias and RMSE, and over each policy's retained set the spread
ratio, whether the truth's value lies within the retained envelope widened by the factor, and
whether the set is one candidate.

## Preregistered limits (full tier)

| scenario | recovery floor (highest information) | false-certainty ceiling | false-indeterminacy ceiling (highest information) | failure-fraction ceiling | other |
|---|---|---|---|---|---|
| `iv_truth_1cmt` | 0.60 | 0.10 | 0.50 | 0.20 | |
| `iv_truth_2cmt` | 0.60 | 0.10 | 0.50 | 0.20 | |
| `residual_truth_proportional` | 0.50 | 0.10 | 0.60 | 0.20 | |
| `iiv_truth_no_ka` | 0.50 | 0.10 | 0.70 | 0.30 | |
| `tiny_peripheral_sparse` | | 0.10 | | 0.20 | class-or-indeterminate >= 0.80 |
| `negative_3cmt_on_1cmt` | | 0.10 | | 0.30 | three-compartment preferred <= 0.05 |

Paired information: in every recoverable scenario, recovery at the highest information level is
at least recovery at the lowest level minus the Wilson half-width, and false indeterminacy does
not rise with information by more than the half-width.

Every policy listed in `protocol.json` is held to every limit above.

Graduation: a geometric policy version leaves experimental status only if every limit above is
met on the full tier and its false-certainty rate is no higher than `objective_only/1`'s on every
scenario. Otherwise the negative result stays checked in. No literature supplies these numbers;
they are this fixture's commitments.

The smoke tier runs two replicates: it checks that the campaign runs end to end, that every
count and interval is reported, and that the report's shape is the full tier's; its rates have
no operating-characteristic meaning and are not held to the limits.

## Amendments

An amendment adds to the protocol without changing a limit; it is dated, recorded in
`protocol.json` (`amendments`) and echoed into every later report, and the verifier holds a
report made before it to the protocol minus the amendment (a request setting an amendment
changes is recorded as `request: {field: {from, to}}`, and a report made before it is held to
the earlier value).

- **2026-10-21.** `population_screening_policy/2` is added to the policies evaluated, after the
  third full run (947c9691) and before its own first full run. Its rules are
  `docs/model-screening.md` at the commit that adds this entry: over the catalog's declared
  nesting of mechanisms (`nests_in`) and the request's declared base mechanisms, a passing
  extension not ahead of a passing nested subset by the margin is an unsupported extension and
  does not compete; a gated extension within the margin whose only failed gates say its added
  structure is not informed (the rank gate, the metric gate, or an uncertainty report unqualified
  by boundary diagnostics or the metric alone) supports its subset instead of blocking, while an
  unconverged, flagged or non-commensurate one blocks as before; and a declared class is
  preferred only where every member passes. The gates, the margin, the separation, the
  stability arms and the baselines are version 1's. The campaign's screening request names
  version 2 as its main policy and re-decides version 1, with its own stability arms, on the same
  report. No limit, tier, seed or request setting changed.
- **2026-10-21, second.** The request's fit budget (`max_iterations`) is raised from 40 to 200
  after the fourth full run (cf975acf), which found the nested superset of a simpler truth
  unconverged at 40 in up to half the replicates of a cell: a fit the budget cuts short blocks the
  decision under both geometric versions by design, so the one-compartment and IIV scenarios were
  decided by the budget, not by the policy. The fit-budget ladder (`reports/budget_ladder.json`,
  `validation/scripts/screening_budget_ladder.py`, `just population-screening-budget-ladder`) at
  48 x 6 decided the value, after two defects it exposed were corrected: the spectral kernel's
  elimination eigenvalue is Vieta's product with the determinant formed from the parameters
  (`crates/mantra-engine/src/mammillary.rs`), where the quadratic formula had lost every digit by
  the time a two-compartment fit on one-compartment data walked `Q` to `1e13`, so every
  conditional-mode search failed and the fit descended noise to a trust-region collapse; and the
  fold, thinning and multistart draws are keyed by the events' fingerprint, never the request
  hash, so an amendment no longer redraws them. With both, every nested extension of every
  recoverable scenario converges in every replicate at 100 iterations and the negative
  challenge's two-compartment candidate at 200; its three-compartment candidate still stops short
  at the trust region's collapse in three replicates at 200 and at 400. 200 is the smallest rung at
  which no extension the ladder could converge is cut short. The policies, their thresholds, the
  limits, the tiers and the seeds are unchanged. The stability arms are redrawn once more against
  the fourth run by the re-keying, and never again by a request-only change.
- **2026-10-21, third.** A stability arm in which a refit the arm reads did not converge is
  reported and never counted, under every policy version. A subject-fold arm reads each fitted
  candidate's training refit on the fold, a thinning arm its refit on the thinned schedule; where
  any such refit did not converge within the budget, failed or is absent, the arm reads a
  candidate as unconverged where the main decision read a converged fit, which is no evidence
  against the preference. The arm carries `refits_converged_in_arm: false` and its own rationale
  line, as the arm the leading unit is absent from already does (`leader_in_arm`) and as a
  multistart arm already refuses a start that did not converge (`multistart_arm_value`). Decided
  after the fifth full run (3ebe250f), in which 52 of the 77 subject-fold arms that moved a
  preferred decision of `population_screening_policy/2` read an unconverged training refit on
  half the subjects (every one of the one-compartment scenario's 7, 35 of the negative
  challenge's 45) where the main decision had read an uninformed extension. The study reports
  the arms not counted, by reason and kind (`arms_not_counted`), in place of the fold transitions
  with an unconverged refit, which the rule makes zero. No limit, policy threshold, tier, seed or
  request setting changed.
- **2026-10-21, fourth.** Reporting added; no scenario, limit, policy, tier, seed or request
  setting changed. The quantities are listed under "What is reported" ("Since the fourth
  amendment"); each scenario gains `intended_use` (`typical_concentration` at 24 h after the
  100 mg dose, by the scenario's route, envelope factor 1.1), recorded in the amendment as
  `fields_added: {scenarios: [intended_use]}` so a report made before it is held to the protocol
  without the field.
