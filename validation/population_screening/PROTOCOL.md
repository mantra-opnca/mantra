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
start at 0.25 h), evenly or, where the scenario declares `schedule: log_spaced`, log-spaced
between the first and the last (fifth amendment), residual noise from the truth's error model,
no censoring. Since the ninth amendment a scenario may declare `doses` (a 100 mg dose every 24 h,
each an occasion with the level's samples between it and the next, the last half an hour before
the next dose), a `covariate` (drawn per subject uniformly between its bounds by its own keyed
draw) and an `lloq` (a simulated value below it is a censored record, scored by the likelihood's
tail, never dropped or imputed). Every planned replicate is kept: one whose screening fails is counted as failed in
every rate's denominator.

The screening request is the same for every scenario apart from its proposals and its reference
(the base tuple): `LaplaceContinuous`, `Rtr`, the iteration budget, folds, NPDE replicates,
multistart and thresholds of `protocol.json`'s `request` block; the policy's objective margin is
`3.84` (the one-degree-of-freedom chi-square 95% point, in objective units, chosen as a familiar
scale and not as a test) and its separation threshold `4.0` (two standardized units of summed
mean difference, in the separation's own units). Both are the declared inputs of a research
policy, not universal tolerances. Version 3 (eighth amendment) compares its first-order
marginal-law separation with `population_separation_threshold`, 7.68, fixed by the pilot (seventh
amendment).

## Scenarios

| id | family | truth | space | truth tuple | tiers |
|---|---|---|---|---|---|
| `iv_truth_1cmt` | recoverable | one-compartment IV bolus | disposition {1, 2} | one_compartment | smoke, full |
| `iv_truth_2cmt` | recoverable | two-compartment IV bolus, separated peripheral | disposition {1, 2} | two_compartment | smoke, full |
| `residual_truth_proportional` | recoverable | one-compartment IV, proportional error | residual {combined, proportional, additive} | proportional | smoke, full |
| `iiv_truth_no_ka` | recoverable | one-compartment oral, no IIV on Ka | iiv {all, no Ka} | no_iiv_ka | smoke, full |
| `tiny_peripheral_sparse` | ambiguous | two-compartment IV, peripheral the schedule barely sees | disposition {1, 2}, class {1, 2} | two_compartment (class) | smoke, full |
| `negative_3cmt_on_1cmt` | negative | the one-compartment truth | disposition {1, 2, 3} | one_compartment | full |
| `absorption_truth_transit` | recoverable | one-compartment oral through three fixed transit compartments, log-spaced schedule | input_absorption {first-order depot, transit} | transit_absorption | smoke, full |
| `weak_iiv_ka_near_boundary` | ambiguous | one-compartment oral, Ka variance 0.01 (a weak effect at the practical boundary) | iiv {all, no Ka}, class {all, no Ka} | iiv_all (class) | smoke, full |
| `iiv_v_vs_proportional_sparse` | ambiguous at 12 x 3, 12 x 6, 24 x 3; recoverable at 24 x 6, 48 x 6 | one-compartment IV, proportional error 15%, V variance 0.0225 | iiv {all, no V}, class {all, no V} at the declared levels | iiv_all (class where declared) | smoke, full |
| `deep_peripheral_extrapolation` | ambiguous within the sampled day | two-compartment IV, Q 0.3 L/h, VP 60 L; intended use at 72 h | disposition {1, 2}, class {1, 2} | two_compartment (class) | smoke, full |
| `blq_censored_1cmt` | recoverable | the one-compartment IV truth, values below 0.1 mg/L censored (19 to 25% of records); Monte Carlo expected information | disposition {1, 2} | one_compartment | smoke, full |
| `covariate_wt_on_cl` | recoverable (class at 12 x 6) | one-compartment IV, CL scaled by (WT/70)^0.75, WT 45 to 110 kg | covariate {none, power on CL}, class at 12 x 6 | weight_on_clearance | smoke, full |
| `covariate_weak_effect` | ambiguous | the same with an exponent of 0.2 | covariate {none, power on CL}, class {none, power} | weight_on_clearance (class) | smoke, full |
| `recirculation_vs_peripheral_iv` | ambiguous | two-compartment IV as a generic_ode (CL 1, V 10, Q 2, VP 5) | disposition {1, 2} x recirculation {none, loop}, the loop excluded beside a peripheral; class {2, loop} | two_compartment, no loop (class) | smoke, full |
| `recirculation_negative_1cmt` | negative | the one-compartment IV truth as a generic_ode | the same space | one_compartment, no loop | full |
| `iov_cl_lumped` | recoverable | one-compartment IV, three doses every 24 h, occasion variance 0.04 on CL | iov {none, lumped occasion etas} | cl_lumped_iov | smoke, full |
| `iov_cl_occasion` | recoverable | the same truth | iov {none, occasion-level block}, fitted by the occasion-aware fitter | cl_occasion_kappa | smoke, full |
| `iiv_vs_iov_sparse` | recoverable | the same design, occasion variance 0.01 beside a subject variance of 0.09 | iov {none, lumped occasion etas} | cl_lumped_iov | smoke, full |

The ambiguous scenarios' equivalence classes are declared by the generator, independently of the
policy, which only reads the request's `equivalence_classes`: the first (the truth's peripheral
is below what the schedule informs) and, since the fifth amendment, three more, each from a
design check recorded in the amendment (the deep peripheral's direction of the design's expected
information is null or weak at every level; a variance class is declared where the joint standard
error of the effect's log standard deviation at the truth is at least 0.3) and, since the ninth
amendment, a covariate class where the joint standard error of the effect's coefficient is at
least half the true coefficient, and a structural class where the members are one law under a
change of parameters. A class may be
declared at a subset of the information levels (`declared_at`): it enters the screening request
and the ambiguous scoring applies only in those cells, and the scenario is scored as recoverable
by its truth tuple elsewhere.

## Information levels and replicates

Smoke (every commit, `just population-screening`): 12 subjects x 4 samples, 2 replicates, every
scenario but the two negative challenges. Full (on demand, `just population-screening-full`):
12 x 3, 12 x 6, 24 x 3, 24 x 6, 48 x 6; 20 replicates each; eighteen scenarios since the ninth
amendment (ten since the fifth, six before it). Pilot (seventh amendment): the full tier's levels
and its ten scenarios of that time, five replicates, seeds of its own.

## What is reported

Per scenario, information level and policy (`population_screening_policy/1`,
`population_screening_policy/2` since the first amendment, `population_screening_policy/3` since
the eighth, `objective_only/1`,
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
| `absorption_truth_transit` | 0.50 | 0.10 | 0.70 | 0.30 | |
| `weak_iiv_ka_near_boundary` | | 0.10 | | 0.30 | class-or-indeterminate >= 0.80 |
| `iiv_v_vs_proportional_sparse` | 0.50 | 0.10 | | 0.20 | class-or-indeterminate at the lowest information >= 0.80 |
| `deep_peripheral_extrapolation` | | 0.10 | | 0.20 | class-or-indeterminate >= 0.80; the truth's intended-use value within the retained envelope at the highest information >= 0.80 |
| `blq_censored_1cmt` | 0.60 | 0.10 | 0.50 | 0.20 | |
| `covariate_wt_on_cl` | 0.50 | 0.10 | 0.70 | 0.20 | |
| `covariate_weak_effect` | | 0.10 | | 0.20 | class-or-indeterminate >= 0.80 |
| `recirculation_vs_peripheral_iv` | | 0.10 | | 0.30 | class-or-indeterminate >= 0.80 |
| `recirculation_negative_1cmt` | | 0.10 | | 0.30 | loop preferred <= 0.05 |
| `iov_cl_lumped` | 0.50 | 0.10 | 0.70 | 0.30 | |
| `iov_cl_occasion` | 0.50 | 0.10 | 0.70 | 0.30 | |
| `iiv_vs_iov_sparse` | 0.50 | 0.10 | 0.70 | 0.30 | |

The last four rows are the fifth amendment's, committed before any of those scenarios ran. The
intended-use limit is held for every policy: a policy whose retained set at 48 x 6 is a single
candidate whose 72 h prediction misses the truth's fails it, which is the designed demonstration
that a screening's retained set, not a nominal winner, is what a downstream decision should read.

Paired information: in every recoverable scenario, recovery at the highest information level is
at least recovery at the lowest level minus the Wilson half-width, and false indeterminacy does
not rise with information by more than the half-width.

Every policy listed in `protocol.json` is held to every limit above.

Graduation: a geometric policy version leaves experimental status only if every counted limit
above is met on the full tier, each scenario's false-certainty ceiling among them. Which limits are
counted is the declared criterion, `graduation.criterion.limits` (the ninth amendment, below):
`attainable`, every limit at least one evaluated policy meets, the baselines among them; the study
reports graduation under the declared criterion and under every limit, side by side. Until the
eleventh amendment graduation also required a false-certainty rate no higher than
`objective_only/1`'s on every scenario; that comparison is still reported beside it
(`graduation.criterion.false_certainty_reported_against`) and no longer decides it. Issue #50's
done-when reads the campaign's targets through this criterion. Otherwise the negative result
stays checked in. No literature supplies these numbers; they are this fixture's commitments.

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
- **2026-10-21, fifth.** Four scenarios added with their limits before any of them ran
  (`absorption_truth_transit`, `weak_iiv_ka_near_boundary`, `iiv_v_vs_proportional_sparse`,
  `deep_peripheral_extrapolation`; the scenario and limit tables above), with two limit kinds
  (`class_or_indeterminate_floor_at_lowest_information`,
  `intended_use_truth_within_retained_envelope_floor_at_highest_information`), the scenarios'
  declared schedules (`schedule`, recorded as `fields_added`) and a class declared at a subset of
  the information levels (`declared_at`). Each class follows a design check run on the first
  replicate's design at every information level before this entry, whose numbers the amendment
  in `protocol.json` records (`validation/scripts/screening_design_check.py` regenerates them):
  the deep peripheral's Q/VP direction of the pre-fit eta-zero expected FIM is null at three
  samples and weak at six; the joint standard error of the Ka standard deviation's logarithm at
  the truth, from the Laplace observed Hessian over every free coordinate, is 0.83, 0.76, 1.08,
  0.67 and 0.44 at 12 x 3, 12 x 6, 24 x 3, 24 x 6 and 48 x 6 (at least 0.3 everywhere: the class
  at every level), the V standard deviation's 0.46, 0.37, 0.32, 0.24 and 0.16 (the class at the
  first three levels). No existing scenario's limits, no policy, seed or request setting changed.
- **2026-10-21, sixth.** An external comparison at commensurate points
  (`validation/scripts/screening_external_comparison.py`, `just population-screening-external`,
  `reports/external_comparison.json`), reported beside the campaign and never pooled with it: on
  the campaign's own first two replicates at the full tier's highest information level of every
  scenario but the transit one (neither tool carries a transit-absorption kernel at this port),
  FeRx's exact one-node Laplace objective at every fitted candidate's own optimum against the
  fit's `LaplaceContinuous` value under the fixed-point gate's tolerance for a summed objective,
  with every pair's margins and ahead-by-the-margin verdicts (the same objective at the same
  point); and an nlmixr2 FOCEI refit of every candidate from its starting values, the
  likelihood-only rule on its objective against `objective_only/1` on the same replicate, an
  agreement rate with every difference listed (a different estimator, labeled; no parity
  claimed). No scenario, limit, policy, tier, seed or request setting changed.
- **2026-10-22, seventh.** A pilot of `population_screening_policy/3` (`docs/model-screening.md`,
  "Version 3", at the commit that adds this entry) on seeds of its own, disjoint from the
  campaign's (`tiers.pilot`: five replicates at the full tier's information levels over its ten
  scenarios, `reports/pilot_v3.json`, `just population-screening-pilot`), fixes the one setting
  version 3 adds, `policy.population_separation_threshold`, before version 3 is preregistered for
  the campaign. Of the two candidates, 4.0 (the eta-zero separation's own threshold) and 7.68
  (twice the objective margin: the marginal form is about twice the expected log-likelihood gain
  where the laws are close), the one under which version 3 meets more of the full tier's limits on
  the pilot's cells, evaluated as on the full tier, is chosen, a tie going to 7.68
  (`reports/pilot_v3_decision.json`); a nested pair whose marginal separation is unavailable keeps
  version 2's rule. The pilot reads no new scenario, its replicates enter no campaign denominator,
  and the campaign's seeds, scenarios, limits and request settings are unchanged; recorded in
  `protocol.json` as `tiers_added: [pilot]`.
- **2026-10-22, eighth.** `population_screening_policy/3` is added to the policies evaluated and
  named the campaign's main policy, before its own first full run. Its rules are
  `docs/model-screening.md`, "Version 3", at the commit that adds this entry: version 2 with the
  first-order marginal-law separation in place of the eta-zero one, and an extension within the
  margin of its nested subset that the marginal laws separate from it kept as a competitor (a pair
  whose marginal separation is unavailable keeps version 2's rule). Its threshold,
  `policy.population_separation_threshold`, is the pilot's: version 3 met 46 of the full tier's 47
  limits at either candidate on the pilot's seeds, the one miss the deep peripheral's 72 h
  envelope at both, so the declared tie went to 7.68 (`reports/pilot_v3_decision.json`). Stated in
  advance: on the campaign's seeds version 3 may lose a limit version 2 meets where a separated
  extension now competes with its subset (`residual_truth_proportional`, `iv_truth_2cmt`); such a
  loss stays checked in. Recorded as `request: {population_separation_threshold: {from: null, to:
  7.68}}` and `policies_added`. No limit, tier, seed or other request setting changed.
- **2026-10-22, ninth.** Graduation is read through a declared criterion,
  `graduation.criterion`: `limits: attainable` (every limit at least one evaluated policy meets on
  the full tier, the baselines among them) and a false certainty no higher than
  `objective_only/1`'s on every scenario. Chosen after the seventh full run, in which no policy,
  the baselines included, met the deep peripheral's 72 h envelope: a criterion that counts a limit
  no evaluated policy meets is met by no policy whatever its rules, and tests nothing about one.
  Every limit stays, is evaluated and reported; the study reports graduation under the declared
  criterion and under every limit, side by side. Recorded as `fields_added: {graduation:
  [criterion]}`. No limit, tier, seed or request setting changed.
- **2026-10-22, tenth.** Eight scenarios added with their limits before any of them ran (the
  scenario and limit tables above), under catalog v2 where their space needs it: censoring below a
  quantification limit (its geometry stages' operator the Monte Carlo expected information, which
  scores a censored record through the likelihood's tail), a weight covariate on clearance at a
  strong and a weak exponent, a recirculation loop against a peripheral compartment and as a
  negative challenge, inter-occasion variability on clearance over three dosing occasions as
  lumped occasion etas and as an occasion-level block, and a weak occasion variance beside the
  subject variance; the scenario fields `lloq`, `covariate`, `doses`, `catalog_version`,
  `negative_tuple` and `information_operator`, the intended use's `covariates` and the limit
  `negative_candidate_preferred_ceiling`. Each class follows a design check run on the first
  replicate's design at every information level before this entry
  (`validation/scripts/screening_design_check.py`, `reports/design_check.json`): the weak
  exponent's joint standard error at the truth is at least half of it at every level (0.46, 0.46,
  0.26, 0.25, 0.17), so its class is declared everywhere; the strong exponent's is at 12 x 6 alone
  (0.47 against 0.375), so that class is declared there and the scenario is recoverable elsewhere;
  the weak occasion SD's logarithm has a joint standard error below 0.3 at every level (0.28, 0.19,
  0.17, 0.13, 0.09), so no class is declared and the scenario is recoverable; a loop and a
  peripheral are one law under a change of parameters, so their class is declared at every level
  by construction; the censored design censors 19 to 25% of observation records. Every new
  scenario but the recirculation negative challenge is in the smoke tier too (its loop
  candidate's walk to the boundary on one-compartment data is the slow part, as the first
  negative challenge's three-compartment candidate's is). No existing scenario's limits, no policy, seed or request
  setting changed.
- **2026-10-22, eleventh.** Graduation's false-certainty condition is every scenario's
  preregistered false-certainty ceiling, which the counted limits already hold, in place of a
  false certainty no higher than `objective_only/1`'s on every scenario; that comparison stays
  reported beside it (`graduation.criterion.false_certainty: preregistered_ceilings`,
  `false_certainty_reported_against: objective_only/1`). Chosen by the project owner after the
  eighth full run, and stated so: `objective_only/1` has no parsimony rule and never prefers a
  nested subset, so on a scenario whose extension is weak the clause compared a policy that may
  keep the subset with one that cannot make that error, and tested the rule set rather than the
  operating characteristic the ceilings bound. On the eighth run version 3 would still not
  graduate under it (it misses the V-variance scenario's recovery floor and false-certainty
  ceiling and the strong weight effect's recovery floor). Issue #50's done-when reads the
  campaign's targets through this criterion; the deep peripheral's 72 h envelope, met by no
  evaluated policy, stays evaluated, reported and missed. Recorded as `changed: {graduation:
  {criterion, note}}`. No limit, ceiling, tier, seed or request setting changed.

- **2026-10-22, twelfth.** A pilot of `population_screening_policy/4` (`docs/model-screening.md`,
  "Version 4", at the commit that adds this entry) is declared on seeds of its own, disjoint from
  the campaign's and the version 3 pilot's (tier `pilot_v4`: five replicates at the full tier's
  information levels over its eighteen scenarios), to fix the one setting version 4 adds,
  `policy.stability_arm_rule`, before version 4 is preregistered for the campaign. The three
  candidates, `scaled_margin`, `contradiction_only` and `scaled_margin_and_contradiction_only`,
  are decided on the same screenings. The rule, applied by
  `validation/scripts/screening_pilot_v4_decision.py` to `reports/pilot_v4.json`: the candidate
  under which version 4 meets the most of the full tier's limits on the pilot's cells under the
  graduation criterion (the limits some policy evaluated on the pilot meets, the false-certainty
  ceilings among them); a tie goes to the lowest false certainty summed over the pilot's cells, then
  to `scaled_margin`, `contradiction_only` and `scaled_margin_and_contradiction_only` in that order
  (the one that changes version 3 least first). Stated in advance: a rule that counts fewer
  stability transitions turns indeterminate replicates into preferred ones, the false ones among
  them, so it may raise false certainty on the nested scenarios with a weak extension; the pilot is
  where that is measured. Recorded as `tiers_added: [pilot_v4]`. No limit, seed or request setting
  of the campaign changed.
- **2026-10-22, thirteenth.** `population_screening_policy/4` added to the policies evaluated, and
  named the campaign's main policy, before its own first full run: its rules are
  `docs/model-screening.md`, "Version 4", at the commit that adds this entry, and its rule,
  `policy.stability_arm_rule`, is `contradiction_only`. This departs from the twelfth amendment's
  selection rule, and is recorded so: on the pilot's own seeds all three candidates met 84 of the 85
  counted limits with a false certainty of 1 summed over the pilot's cells, as version 3 did, so the
  rule's tie order chose `scaled_margin`; `scaled_margin` recovered the truth in 235 of the pilot's
  cell-replicates and was falsely indeterminate in 113 (version 3: 243 and 105),
  `contradiction_only` in 265 and 83, both together in 263 and 85, at the same false certainty.
  Scaling the margin made a fold more decisive, and a fold that prefers another candidate is a
  contradiction. The project owner chose `contradiction_only` after reading those counts, on the
  pilot's seeds alone; the campaign's seeds were not read. Stated in advance: version 4 keeps
  preferences that a half of the subjects only weakens, so it may raise false certainty where a weak
  nested extension is kept out (`iiv_v_vs_proportional_sparse` at 24 x 6, where version 3 is
  already at 0.15 against its ceiling of 0.10); such a result stays checked in. Recorded as
  `request: {stability_arm_rule: {from: null, to: contradiction_only}}` and `policies_added`. No
  limit, tier, seed or other request setting changed.
- **2026-10-22, fourteenth.** `population_screening_policy/5` (`docs/model-screening.md`,
  "Version 5", at the commit that adds this entry) is declared, with a pilot on seeds of its own to
  fix the one setting it adds, `policy.nested_extension_band`, before it is preregistered for the
  campaign. Version 5 is version 4 with two changes to the nested-parsimony rules, both aimed at
  the two false-certainty ceilings version 4 missed on the ninth full run
  (`iiv_v_vs_proportional_sparse` and `covariate_wt_on_cl`, 3 of 20 in one cell each against 2):
  - a passing extension ahead of its subset by at least the band, but not by the margin, and not
    separated from it, stays a competitor where version 4 calls it unsupported;
  - a gated extension whose first-order marginal law is separated from its subset's no longer
    supports the subset as uninformed.

  Both only withdraw preferences, never create one. The rules were shaped after the ninth run, and
  this is stated so. A diagnostic on seeds of its own (tier `diagnostic_v5`, 90001 to 90013, twenty
  replicates over the seventeen scenarios other than `recirculation_negative_1cmt`; the campaign's
  seeds were not read) dumped every version 4 false certainty on the two scenarios:
  - its V-variance false certainties had an extension gain of 0.79 to 2.93 and a separation of
    1.2 to 4.0;
  - two of its three covariate ones came from the uninformed-extension rule, at separations of
    13.7 and 212.

  On that tier version 4 met 80 of 83 counted limits with a false certainty of 10 summed over the
  cells. Version 5 met 82 of 83 at bands 0.5, 0.75 and 1 (false certainty 1, 1 and 2; recovery
  950, 960 and 964 against version 4's 978), and 81 at 1.5 and at 3.84. The tier is rerun on the
  clean tree as the record of what shaped the candidates (`reports/diagnostic_v5.json`).

  The pilot (tier `pilot_v5`, seeds 80001 to 80013, disjoint from every other tier's and the
  campaign's; twenty replicates over the same seventeen scenarios) decides version 5 at bands 0.5,
  0.75 and 1 on the same screenings. `recirculation_negative_1cmt` is left out of both tiers by
  name: its limits bound only preferences (the negative candidate's and any false one) and
  failures, which version 5 cannot raise, and its generic-ODE fits are nearly all of a run's time.
  The campaign still evaluates it.

  The band is chosen by the declared rule, applied by
  `validation/scripts/screening_pilot_v5_decision.py` to `reports/pilot_v5.json`: the band under
  which version 5 meets the most of the full tier's limits on the pilot's cells under the
  graduation criterion. A tie goes to the lowest false certainty summed over the pilot's cells,
  then to the highest recovery summed over them, then to the largest band.

  Stated in advance: a band that keeps more extensions competing lowers recovery where the truth
  is the subset, so it may cost a recovery floor that version 4 meets. On the diagnostic tier,
  no-IIV-on-Ka fell from 18 to between 14 and 16 of 20 at 48 x 6 (floor 10), and the proportional
  residual from 17 to between 13 and 15. Recorded as `tiers_added: [diagnostic_v5, pilot_v5]`. No
  limit, seed or request setting of the campaign changed.
- **2026-10-23, fifteenth.** `population_screening_policy/5` added to the policies evaluated, and
  named the campaign's main policy, before its own first full run: its rules are
  `docs/model-screening.md`, "Version 5", at the commit that adds this entry. Its band,
  `policy.nested_extension_band`, is the pilot's, by the fourteenth amendment's rule
  (`reports/pilot_v5.json`, `pilot_v5_decision.json`). Every candidate met 81 of the 82 counted
  limits at a false certainty of 4 summed over the pilot's cells, so the tie went to the highest
  recovery, band 1 (recovery 965, against 957 at 0.75 and 944 at 0.5; version 4 988).
  - On the pilot the V-variance scenario's false certainty fell from 4 of 20 in its worst cell to
    0 at every band.
  - The strong weight effect's stayed at 3 of 20 at 12 x 3 at every band, its one miss.

  Stated in advance:
  - On the campaign version 5 may miss `covariate_wt_on_cl`'s false-certainty ceiling at 12 x 3, as
    version 4 did (3 of 20). On the pilot's false certainties there the weight effect's fit gains
    under 0.2, and in 13 of the 20 replicates no candidate passes every gate, so a parsimony rule
    keeps the subset whatever its band.
  - Version 5 loses recovery where the truth is the subset. On the pilot, at 48 x 6, no-IIV-on-Ka
    fell from 20 to 17 of 20, the censored truth from 20 to 16 and the proportional residual from
    16 to 14.

  Such results stay checked in.

  A correction to the fourteenth amendment: its counts on the diagnostic tier (version 4 80 of 83,
  version 5 82 of 83 at bands 0.5 to 1, 81 at 1.5 and 3.84) are over every limit of the tier, the
  deep peripheral's envelope included, not over the counted limits as it says. Of the 82 counted,
  version 4 met 80 and version 5 82 at bands 0.5 to 1. Recorded as
  `request: {nested_extension_band: {from: null, to: 1.0}}` and `policies_added`. No limit, tier,
  seed or other request setting changed.

- **2026-10-23, sixteenth.** A screen tier, added after the tenth full run to predict a campaign
  before one is run (tier `screen`, seeds 100001 to 100013, disjoint from every other tier's and
  the campaign's; sixty replicates over the seventeen scenarios other than
  `recirculation_negative_1cmt`, at the full tier's five levels). It decides version 4 and version 5
  at bands 0.5, 0.75 and 1 on the same screenings (`reports/screen.json`).
  `validation/scripts/screening_predict.py` draws campaigns of twenty replicates a cell from it and
  scores them with the study's own limits and graduation rule, ported and first held to the
  report's own limit outcomes (`reports/screen_prediction.json`). Each policy's probability of
  graduating and of meeting each limit is given between two bounds:
  - an optimistic one, resampling whole replicates, in which an outcome the screen never saw never
    happens;
  - a pessimistic one, drawing every count from its Jeffreys posterior.

  Stated so, because it was added after the tenth run: the same prediction read from the tenth
  run's own twenty replicates gives version 5 at most a 0.16 probability of graduating on a fresh
  campaign (version 4 0.05). Its V-variance and strong-weight-effect false-certainty ceilings are
  met with probability 0.41 and 0.58 at best, so the tenth run's one counted miss is the policy's
  operating characteristic, not one unlucky replicate.

  A screen chooses nothing for the campaign by itself: a policy or setting it informs is
  preregistered by its own amendment before a full run. `recirculation_negative_1cmt` is left out
  by name, as from the pilots, and the prediction does not count its limits. No limit, seed or
  request setting of the campaign changed.

- **2026-10-23, seventeenth.** `population_screening_policy/6` (`docs/model-screening.md`,
  "Version 6", at the commit that adds this entry) is declared, with a pilot on seeds of its own
  to fix the one setting it adds, `policy.extension_equivalence` (a coefficient margin and a
  standard-deviation margin), before it is preregistered for the campaign. Version 6 is version 5
  with one more condition on nested parsimony: a subset is preferred over a nested extension
  within the margin only where every coefficient and random-effect variance the extension adds is
  shown negligible, its 95% interval within the declared margin. Otherwise a passing extension
  stays a competitor, and a gated one does not support its subset. It only withdraws preferences.
  A version 6 screening records every fitted candidate's parameter intervals in its report;
  earlier versions' reports are unchanged.

  Stated so, because the rule was shaped after the tenth full run on the screen tier's saved
  screenings (sixteenth amendment):
  - nearly every version 5 false certainty there was an extension ahead of its subset by 0.06 to
    0.62 nats, with the true model passing every gate;
  - on the strong weight effect the exponent the extension adds had an interval holding both no
    effect and the truth;
  - an offline approximation of the rule on those screenings put the predicted probability of
    graduating on a fresh twenty-replicate campaign at 0.19 to 0.50 (version 5: 0.11 to 0.38), flat
    in both margins from 0.2 to 0.3, with the two-compartment truth's recovery floor (met with
    probability 0.72 at best, set by the truth candidate's own gates, not by the policy) the
    largest remaining risk.

  The pilot (tier `pilot_v6`, seeds 110001 to 110013, disjoint from every other tier's and the
  campaign's; twenty replicates over the seventeen scenarios other than
  `recirculation_negative_1cmt`) decides version 6 at margins (0.2, 0.2), (0.2, 0.3), (0.3, 0.2)
  and (0.3, 0.3), with version 5 at band 1 beside them, on the same screenings. Chosen by the
  declared rule, applied by `validation/scripts/screening_pilot_v6_decision.py` to
  `reports/pilot_v6.json`: the margins under which version 6 meets the most of the full tier's
  limits on the pilot's cells under the graduation criterion; a tie goes to the lowest false
  certainty summed over the pilot's cells, then to the highest recovery summed over them, then to
  the larger coefficient margin and then the larger standard-deviation margin.

  After the pilot, and before any preregistration, version 6 at the chosen margins is re-decided on
  the screen tier's saved screenings (`MANTRA_SCREENING_STUDY_REDECIDE`, which reproduces the
  screen's own decisions exactly), and its predicted probability of graduating is reported to the
  project owner, who decides whether a full run follows.

  Stated in advance: a margin that withdraws more preferences lowers recovery where the truth is
  the subset, and the two-compartment truth's recovery floor is not something version 6 can
  change. No limit, seed or request setting of the campaign changed.
