# Population screening campaign (issue #50)

The Tier-8 campaign of `mantra screen-models` (`docs/model-screening.md`). Its scenarios are known
truths and deliberately ambiguous designs: populations are simulated from declared truths,
screened from a base package over a declared candidate space, and decided by the geometric
research policy and its two baselines, each policy with its own stability arms on the same
screening report.

The campaign named its policies by version. Since it closed, the policy's rules are levers the
request declares. Version N here is preset `vN`, with the protocol's declared quantities (the text
after `@` in a label); `docs/model-screening.md`, "Levers and presets", has the table.
## Where the campaign stands

- **Version 6 is the final policy, and no policy graduates.** On the screen's sixty replicates a
  fresh twenty-replicate campaign would graduate version 6 (at the pilot's margins, 0.3 and 0.3)
  in 0.20 to 0.49 of draws, version 5 in 0.13 to 0.38 and version 4 in 0.01 to 0.03 (the table
  below). The project owner chose not to run a full campaign of version 6 on that prediction; the
  tenth run, of version 5, is the last full run of a new policy; the eleventh reran it after issue
  #330 corrected the occasion fitter's fixed-effect standard errors, and every decision is the
  tenth's.
- **What still stands in the way is not the policy.** Version 6 removes the strong weight
  effect's false certainty entirely and halves the false certainties over the screen's cells (20
  to 10, at 2,901 recoveries against 2,947). Its largest remaining risk is the two-compartment
  truth's recovery floor (met in 0.72 of draws), and there the true model fails its own gates in
  22 of 60 replicates at 48 x 6: its additive residual collapses to zero, which the data do not
  inform (14), or its peripheral is weakly informed at a fitted Q of 3 to 6 (8). Next come the V
  variance's false-certainty ceiling (0.86) and the proportional residual's paired-indeterminacy
  limit (0.88).
- **The versions have cut false certainty about thirtyfold on the same fits.** On the latest full
  run's 1,800 cell-replicates, version 1 makes 246 false certainties, version 2 22, version 3 10,
  version 4 12 and version 5 8, while recoveries rose from 492 to 1,039. `objective_only/1`
  recovers a little more, 1,094, at 43 false certainties.
- **One limit no policy meets** (the deep peripheral's 72 h envelope), so the declared criterion
  counts 85 of the 86. On the latest run version 5 met 84 of the 85.
- **How the prediction is made.** `validation/scripts/screening_predict.py` draws twenty-replicate
  campaigns from a report and scores them with the study's own limits, ported and held to that
  report's limit outcomes. The optimistic bound resamples whole replicates, so an outcome the
  report never saw never happens; the pessimistic bound draws every count from its Jeffreys
  posterior. Version 6 was decided on the screen's saved screenings
  (`MANTRA_SCREENING_STUDY_REDECIDE`, `reports/screen_v6.json`), which reproduces every decision
  the screen itself made of them.

<!-- screen:start -->
| Policy | Probability of graduating | Expected counted misses | Counted limits most at risk (probability met) |
|---|---:|---:|---|
| population_screening_policy/4@contradiction_only | 0.01 to 0.03 | 2.25 to 2.95 | `iiv_v_vs_proportional_sparse` false-certainty ceiling (0.21); `covariate_wt_on_cl` false-certainty ceiling (0.38); `iiv_vs_iov_sparse` false-certainty ceiling (0.57) |
| population_screening_policy/5@contradiction_only@0.5 | 0.12 to 0.40 | 0.96 to 1.89 | `iv_truth_2cmt` recovery floor (0.72); `covariate_wt_on_cl` false-certainty ceiling (0.80); `residual_truth_proportional` indeterminacy rises with information (0.82) |
| population_screening_policy/5@contradiction_only@0.75 | 0.11 to 0.37 | 1.01 to 1.96 | `iv_truth_2cmt` recovery floor (0.72); `covariate_wt_on_cl` false-certainty ceiling (0.76); `residual_truth_proportional` indeterminacy rises with information (0.85) |
| population_screening_policy/5@contradiction_only@1 | 0.13 to 0.38 | 0.96 to 1.85 | `iv_truth_2cmt` recovery floor (0.72); `covariate_wt_on_cl` false-certainty ceiling (0.76); `iiv_v_vs_proportional_sparse` false-certainty ceiling (0.86) |
| population_screening_policy/6@contradiction_only@1@0.3@0.3 | 0.20 to 0.49 | 0.72 to 1.49 | `iv_truth_2cmt` recovery floor (0.72); `iiv_v_vs_proportional_sparse` false-certainty ceiling (0.86); `residual_truth_proportional` indeterminacy rises with information (0.88) |
<!-- screen:end -->

<!-- progress:start -->
Every policy on the latest full run (`0b065831`), over its 1,800 cell-replicates (each policy decides the same fits):

| Policy | Limits met | Counted limits met | Recoveries (of 1,800) | False certainties | False indeterminacies | Limits missed |
|---|---:|---:|---:|---:|---:|---|
| geometric v1 | 63 of 86 | 63 of 85 | 492 | 246 | 747 | 23 limits |
| geometric v2 | 81 of 86 | 81 of 85 | 845 | 22 | 391 | `iiv_v_vs_proportional_sparse` (false-certainty ceiling, recovery floor); `deep_peripheral_extrapolation` (72 h envelope); `covariate_wt_on_cl` (false-certainty ceiling, recovery floor) |
| geometric v3 | 82 of 86 | 82 of 85 | 959 | 10 | 413 | `iiv_v_vs_proportional_sparse` (false-certainty ceiling, recovery floor); `deep_peripheral_extrapolation` (72 h envelope); `covariate_wt_on_cl` (recovery floor) |
| geometric v4 | 83 of 86 | 83 of 85 | 1,054 | 12 | 316 | `iiv_v_vs_proportional_sparse` (false-certainty ceiling); `deep_peripheral_extrapolation` (72 h envelope); `covariate_wt_on_cl` (false-certainty ceiling) |
| geometric v5 (main) | 84 of 86 | 84 of 85 | 1,039 | 8 | 335 | `iiv_v_vs_proportional_sparse` (false-certainty ceiling); `deep_peripheral_extrapolation` (72 h envelope) |
| objective only | 77 of 86 | — | 1,094 | 43 | 159 | 9 limits |
| rank only | 69 of 86 | — | 682 | 321 | 12 | 17 limits |

The main policy on each full run. The scenario set and its limits grew over the runs, so a later row is a harder test, not the same one:

| Run | Revision | Main policy | Scenarios | Its limits met | Recoveries | False certainties |
|---:|---|---|---:|---:|---:|---:|
| 2 | `b2161dbd` | v1 | 6 | 21 of 30 | 0 of 600 | 0 |
| 3 | `947c9691` | v1 | 6 | 21 of 30 | 27 of 600 | 73 |
| 4 | `cf975acf` | v2 | 6 | 27 of 30 | 133 of 600 | 0 |
| 5 | `3ebe250f` | v2 | 6 | 30 of 30 | 224 of 600 | 0 |
| 6 | `1f84d892` | v2 | 10 | 44 of 47 | 401 of 1,000 | 4 |
| 7 | `35d7dce9` | v2 | 10 | 44 of 47 | 422 of 1,000 | 4 |
| 8 | `88548415` | v3 | 18 | 82 of 86 | 959 of 1,800 | 10 |
| 9 | `abefab67` | v4 | 18 | 83 of 86 | 1,054 of 1,800 | 12 |
| 10 | `396bb6c5` | v5 | 18 | 84 of 86 | 1,039 of 1,800 | 8 |
| 11 | `0b065831` | v5 | 18 | 84 of 86 | 1,039 of 1,800 | 8 |
<!-- progress:end -->

![progress](assets/population-screening-progress.png)

The left panel counts each policy's missed limits on this run, the middle one plots its
recoveries against its false certainties over every cell (the arrows run from version 1 to
version 5), and the right one names each scenario where some geometric version misses a limit.

## About the campaign

- `population_screening_policy/1` is the original policy.
- `population_screening_policy/2` was added by the amendment of 2026-10-21.
- `population_screening_policy/3` was added by the eighth amendment of 2026-10-22.
- `population_screening_policy/4` was added by the thirteenth amendment of 2026-10-22, at the
  stability arm rule `contradiction_only`.
- `population_screening_policy/5`, the campaign's main policy, was added by the fifteenth
  amendment of 2026-10-23, at the nested extension band 1.

The protocol and every limit were committed before the first result (`PROTOCOL.md`,
`protocol.json`). The limits never changed. Each later policy version, and each scenario a later
amendment added, was preregistered by a dated amendment before its own first full run. The
maturity of every screening report stays `research_fixture`.

`just population-screening` runs the smoke tier on every commit and writes `README.smoke.md`
(sixteen scenarios, 12 subjects x 4 samples, two replicates).
`just population-screening-full` runs the full tier on demand and rewrites this page (eighteen
scenarios, five information levels, twenty replicates; about four and a half hours, nearly all
of it the recirculation negative challenge's generic-ODE fits).
`just population-screening-pilot`, `just population-screening-pilot-v4` and
`just population-screening-pilot-v5` run the seventh, twelfth and fourteenth amendments' pilots
on seeds of their own (`reports/pilot_v3.json`, `reports/pilot_v4.json`, `reports/pilot_v5.json`
and their `_decision.json`); `just population-screening-diagnostic-v5` runs the fourteenth
amendment's diagnostic (`reports/diagnostic_v5.json`), also on seeds of its own.
The study is `crates/mantra-screening/examples/population_screening_study.rs`. The tables are
rendered from `reports/study.json` by `validation/scripts/render_population_screening.py`, and
`verify_population_screening.py` holds the page to the report.

Every proportion below is over the planned replicates, so a replicate whose screening failed is
in the denominator. Each proportion is given with its count and the half-width of its Wilson 95%
interval. Every mean carries its Monte Carlo standard error.

Earlier full runs are kept under their revisions:

| Report | Run | What it records |
|---|---|---|
| `reports/study_b2161dbd.json` | second | The v1 stability treatment before two of its arm rules were corrected: an arm that does not contain the leading unit is now reported and not counted, and a multistart arm replaces a fit only with a start that converged. |
| `reports/study_947c9691.json` | third | The run after that correction, and the last with version 1 alone. |
| `reports/study_cf975acf.json` | fourth | The first run with version 2 beside version 1, at the request's original budget of 40 iterations. |
| `reports/study_3ebe250f.json` | fifth | Under the second amendment (the budget raised to 200 after the fit-budget ladder below). Version 2 met all 30 of its limits. |
| `reports/study_1f84d892.json` | sixth | Under the third to sixth amendments (`PROTOCOL.md`, "Amendments"). |
| `reports/study_35d7dce9.json` | seventh | The same amendments, after the mammillary kernel's three-compartment eigenvalues were corrected. Version 2 met 44 of 47 limits. |
| `reports/study_88548415.json` | eighth | Under the seventh to tenth amendments: version 3, the graduation criterion and the eight scenarios the tenth added. Version 3 met 82 of 86 limits. |
| `reports/study_abefab67.json` | ninth | Under the eleventh to thirteenth amendments: version 4 at `contradiction_only`. Version 4 met 83 of 86 limits, 83 of the 85 counted. |
| `reports/study_396bb6c5.json` | tenth | Under the fourteenth and fifteenth amendments: version 5 at a nested extension band of 1. Version 5 met 84 of 86 limits. Its occasion fits' standard errors of `CL` and `V` are conditional on the random effects (issue #330). |

`reports/study.json` is the eleventh run, under the same fourteenth and fifteenth amendments as the
tenth (the sixteenth and seventeenth, made since, add only the screen and the version 6 pilot):
- the fourteenth declares version 5, the diagnostic that shaped its two rules and the pilot that
  fixes its one new setting, the nested extension band, each on seeds of its own;
- the fifteenth adds version 5 at the band the pilot rule chose, 1, and states before the run the
  risks it carries: the strong weight effect's false certainty at 12 x 3 and the subset truths'
  recovery.

The earlier policies, their thresholds and every earlier limit never changed.

**What the eleventh run changed.** Issue #330 made every structured fitter's uncertainty report
read the fixed effects' information at the joint conditional modes, through the marginal variance
of the observations, where it read the information conditional on the random effects. The
eleventh run is the tenth's protocol at that revision:
- **No decision moved.** Every policy decides every one of the 1,800 cell-replicates as on the
  tenth run, and every limit has the tenth's outcome. In one replicate (`iiv_truth_no_ka`, 12 x 3)
  a subject-fold refit that did not converge on the tenth run now converges, and its two
  predictive-simulation failures are gone. The refit is not counted either way and the replicate's
  outcome is unchanged. The cause is not attributed: 250 commits to the crates lie between the two runs.
- **The occasion truth's fixed effects are now covered.** On `iov_cl_occasion` the reported
  standard errors of `CL` and `V` rose to the size of their empirical spread, and their 95%
  coverage rose from 10 to 45% to 90 to 100% (the parameter tables below). No other scenario's
  reported standard errors moved.

## Findings of the full campaign

`population_screening_policy/5` meets 84 of its 86 preregistered limits on the tenth and eleventh full runs:
- version 4 meets 83, version 3 82, version 2 81 and version 1 63;
- `objective_only/1` meets 77 and `condition_eigenvalue_only/1` 69;
- every policy but version 5 decides every replicate exactly as on the ninth run.

No policy graduates, under the declared criterion or under every limit. The criterion counts the
limits at least one evaluated policy meets: 85 of the 86, all but the deep peripheral's 72 h
envelope, which no policy meets. Version 5 meets 84 of those 85. Its one counted miss is a
false-certainty ceiling, by one replicate in one cell:

| Scenario | Version 5, highest cell | Ceiling | Version 4 | `objective_only/1` | Version 5's wrong pick |
|---|---:|---:|---:|---:|---|
| `iiv_v_vs_proportional_sparse` | 0.15 (3 of 20, 24 x 6) | 0.10 | 0.15 | 0.05 | no IIV on V |

With 20 replicates a cell, 3 of 20 against 2 is within Monte Carlo error (the Wilson half-width is
about 0.15), but the ceiling is the preregistered test and the result is a miss. The three
replicates are a nested pair in which the truth leads the no-IIV-on-V subset by 0.93, 0.38 and
0.94 nats, all under the band of 1, and their first-order marginal laws are not separated, so
version 5 reads the truth as an unsupported extension, as version 4 does. (The gains are from a
rerun of this one scenario with `MANTRA_SCREENING_STUDY_DUMP` set, which reproduces the
campaign's decisions; the report records the decisions, not the nested pairs.) On the pilot's
seeds, bands 0.5, 0.75 and 1 met the same limits at the same false certainty, and the pilot rule
chose 1 for its recovery; the band was not revisited on the campaign's seeds. Version 5 stays
experimental and the maturity stays `research_fixture`: the campaign measures a research
policy's operating characteristics on simulated truths, and those are not the
`calibrated_population_screening` gates of issue #50.

**What version 5 changed.** Version 5 decides a ledger as version 4 does, with two rules that
only withdraw a preference: an extension ahead of its subset by at least the band (and by less
than the margin, without separated marginal laws) stays a competitor, and an extension that
fails only informational gates no longer supports its subset where their first-order marginal
laws are separated. Versions 4 and 5 decide 27 of the 1,800 cell-replicates differently, and in
none of them does version 5 recover a truth version 4 missed.
- **The strong weight effect's ceiling is met.** Its false certainty is 2, 0, 1, 1 and 0 of 20
  (version 4: 3, 0, 2, 1, 0) at the same recovery, 2, 20, 10, 13 and 19. The 12 x 3 cell the
  fifteenth amendment named as a risk is at its ceiling, 2 of 20.
- **The V variance's false certainty falls only at 48 x 6.** It is 0, 0, 0, 3 and 0 (version 4:
  0, 0, 0, 3, 1) at the same recovery, 11, 14, 14, 12 and 18. The miss above is the 24 x 6 cell.
- **The cost is on the subset truths, as the amendment stated.** Version 5 withdraws four false
  certainties (two weight-effect, one V-variance, one weak occasion variance) and fifteen
  recoveries, each to an indeterminate result. The no-IIV-on-Ka truth is recovered in 7, 14, 15,
  16 and 17 (version 4: 8, 18, 15, 16, 18), the censored one-compartment truth in 12, 17, 12, 18
  and 18 (12, 19, 12, 18, 20), and the three-compartment negative challenge, the
  one-compartment truth and the recirculation negative challenge each lose one or two. Every
  recovery floor still holds.
- **Over every cell** version 5 recovers the truth 1,039 times, with 8 false certainties and 335
  false indeterminacies. Version 4 has 1,054, 12 and 316, and `objective_only/1` 1,094, 43 and
  159.

**The scenarios** decide under version 5 as under version 4 apart from the above (the ninth run's
findings for each are in `reports/study_abefab67.json` and this page's history):
- The one-compartment truth is preferred in all but one replicate at 48 x 6, the two-compartment
  truth only where it is admissible, and transit absorption at six samples.
- A Ka variance at the boundary is never called, and the three-compartment candidate is never
  preferred by a geometric version.
- The proportional residual and both occasion scenarios are recovered as under version 4, the
  occasion block in every replicate at every level.
- Censoring below the quantification limit costs no false certainty, and the weak weight effect is
  class-or-indeterminate in every replicate.
- The loop and the peripheral are never one preferred candidate, and no geometric version prefers
  the loop on one-compartment data.
- The deep peripheral is indeterminate at every level. No geometric version's retained set holds
  the 72 h truth at 48 x 6.

No replicate failed.

**The external comparison** at the end of the page puts FeRx at MANTRA's own optimum, and puts the
likelihood-only rule on nlmixr2's FOCEI refits. It reads the fits, not the policy, so at the tenth
run's revision its counts are the ninth's. The scenarios the port cannot carry are excluded by
name:
- the transit, censored and covariate scenarios;
- a generic-ODE recirculation candidate, refused per candidate;
- an occasion effect, refused per candidate.

A replicate in which a candidate never reached nlmixr2 is not comparable.

The tables after the limits hold the reporting the fourth amendment added: every truth parameter's
recovery and collapse, the proposal-level confusion, the held-out and NPDE agreement, and the
intended-use spread over the retained set. The design checks behind the declared classes and the
external comparison with FeRx and nlmixr2 have their own sections.

## Outcomes and recovery

Recovery: the preferred unit contains the truth tuple (or the declared class). False certainty:
preferred and the truth is not in it; in the ambiguous scenario, any single-candidate preference.
The leader margin is the leader's objective advantage over the runner-up, the leader separation
the smallest quadratic separation of predicted laws between the leader and another retained unit.

<!-- rates:start -->
| Scenario | Subjects x samples | Policy | Preferred | Plausible alternatives | Indeterminate | Recovery | False certainty | Mean leader margin | Mean leader separation |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 3 | geometric v2 | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 3 | geometric v3 | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 3 | geometric v4 | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 3 | geometric v5 (main) | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 3 | objective only | 5% (1/20, ±11) | 80% (16/20, ±17) | 15% (3/20, ±15) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.974 ± 0.33 | — |
| iv_truth_1cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v2 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v3 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v4 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | geometric v5 (main) | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 12 x 6 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.292 ± 0.1 | — |
| iv_truth_1cmt | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v2 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v3 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v4 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | geometric v5 (main) | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 3 | objective only | 5% (1/20, ±11) | 65% (13/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.632 ± 0.31 | — |
| iv_truth_1cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v2 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v3 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v4 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | geometric v5 (main) | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 24 x 6 | objective only | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.241 ± 0.12 | — |
| iv_truth_1cmt | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | geometric v5 (main) | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| iv_truth_1cmt | 48 x 6 | objective only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.396 ± 0.16 | — |
| iv_truth_1cmt | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 3 | objective only | 80% (16/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 10 ± 0.72 | — |
| iv_truth_2cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| iv_truth_2cmt | 12 x 6 | geometric v1 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 34.2 ± 0.63 | 29.7 ± 1 |
| iv_truth_2cmt | 12 x 6 | geometric v2 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 34.2 ± 0.63 | 29.7 ± 1 |
| iv_truth_2cmt | 12 x 6 | geometric v3 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 34.2 ± 0.63 | 46.2 ± 0.94 |
| iv_truth_2cmt | 12 x 6 | geometric v4 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 34.2 ± 0.63 | 46.2 ± 0.94 |
| iv_truth_2cmt | 12 x 6 | geometric v5 (main) | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 34.2 ± 0.63 | 46.2 ± 0.94 |
| iv_truth_2cmt | 12 x 6 | objective only | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 29.3 ± 1.6 | — |
| iv_truth_2cmt | 12 x 6 | rank only | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 3 | objective only | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 19.2 ± 0.94 | — |
| iv_truth_2cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| iv_truth_2cmt | 24 x 6 | geometric v1 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 60.4 ± 4.7 | 58.5 ± 2.5 |
| iv_truth_2cmt | 24 x 6 | geometric v2 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 60.4 ± 4.7 | 58.5 ± 2.5 |
| iv_truth_2cmt | 24 x 6 | geometric v3 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 60.4 ± 4.7 | 86.7 ± 4 |
| iv_truth_2cmt | 24 x 6 | geometric v4 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 60.4 ± 4.7 | 86.7 ± 4 |
| iv_truth_2cmt | 24 x 6 | geometric v5 (main) | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | 60.4 ± 4.7 | 86.7 ± 4 |
| iv_truth_2cmt | 24 x 6 | objective only | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 59.3 ± 2.6 | — |
| iv_truth_2cmt | 24 x 6 | rank only | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | — | — |
| iv_truth_2cmt | 48 x 6 | geometric v1 | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 116 ± 5.6 | 115 ± 2.8 |
| iv_truth_2cmt | 48 x 6 | geometric v2 | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 116 ± 5.6 | 115 ± 2.8 |
| iv_truth_2cmt | 48 x 6 | geometric v3 | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 116 ± 5.6 | 170 ± 4.7 |
| iv_truth_2cmt | 48 x 6 | geometric v4 | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 116 ± 5.6 | 170 ± 4.7 |
| iv_truth_2cmt | 48 x 6 | geometric v5 (main) | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 116 ± 5.6 | 170 ± 4.7 |
| iv_truth_2cmt | 48 x 6 | objective only | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 117 ± 3.2 | — |
| iv_truth_2cmt | 48 x 6 | rank only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | — | — |
| residual_truth_proportional | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 9.54 ± 2.3 | 6.53 ± 4.6 |
| residual_truth_proportional | 12 x 3 | geometric v2 | 20% (4/20, ±17) | 60% (12/20, ±20) | 20% (4/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | 16.7 ± 2 | 9.26 ± 4.7 |
| residual_truth_proportional | 12 x 3 | geometric v3 | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 16.7 ± 2 | 4.33 ± 0.34 |
| residual_truth_proportional | 12 x 3 | geometric v4 | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 16.7 ± 2 | 4.33 ± 0.34 |
| residual_truth_proportional | 12 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 15.2 ± 2 | 4.1 ± 0.36 |
| residual_truth_proportional | 12 x 3 | objective only | 10% (2/20, ±14) | 85% (17/20, ±15) | 5% (1/20, ±11) | 5% (1/20, ±11) | 5% (1/20, ±11) | 0.941 ± 0.46 | — |
| residual_truth_proportional | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 41.6 ± 8.8 | 5 ± 2.6 |
| residual_truth_proportional | 12 x 6 | geometric v2 | 55% (11/20, ±20) | 35% (7/20, ±19) | 10% (2/20, ±14) | 55% (11/20, ±20) | 0% (0/20, ±8) | 66.4 ± 5 | 7.49 ± 2.5 |
| residual_truth_proportional | 12 x 6 | geometric v3 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 66.4 ± 5 | 69.2 ± 18 |
| residual_truth_proportional | 12 x 6 | geometric v4 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 66.4 ± 5 | 69.2 ± 18 |
| residual_truth_proportional | 12 x 6 | geometric v5 (main) | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 66.4 ± 5 | 69.2 ± 18 |
| residual_truth_proportional | 12 x 6 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 7.81 ± 5.3 | — |
| residual_truth_proportional | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 22.2 ± 4.4 | 5.36 ± 1.8 |
| residual_truth_proportional | 24 x 3 | geometric v2 | 40% (8/20, ±20) | 30% (6/20, ±19) | 30% (6/20, ±19) | 40% (8/20, ±20) | 0% (0/20, ±8) | 33.4 ± 2.8 | 9.08 ± 3.2 |
| residual_truth_proportional | 24 x 3 | geometric v3 | 50% (10/20, ±20) | 20% (4/20, ±17) | 30% (6/20, ±19) | 50% (10/20, ±20) | 0% (0/20, ±8) | 33.4 ± 2.8 | 8.58 ± 0.57 |
| residual_truth_proportional | 24 x 3 | geometric v4 | 50% (10/20, ±20) | 20% (4/20, ±17) | 30% (6/20, ±19) | 50% (10/20, ±20) | 0% (0/20, ±8) | 33.4 ± 2.8 | 8.58 ± 0.57 |
| residual_truth_proportional | 24 x 3 | geometric v5 (main) | 50% (10/20, ±20) | 20% (4/20, ±17) | 30% (6/20, ±19) | 50% (10/20, ±20) | 0% (0/20, ±8) | 33.4 ± 2.8 | 8.58 ± 0.57 |
| residual_truth_proportional | 24 x 3 | objective only | 10% (2/20, ±14) | 60% (12/20, ±20) | 30% (6/20, ±19) | 5% (1/20, ±11) | 5% (1/20, ±11) | 11.5 ± 4 | — |
| residual_truth_proportional | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 88.4 ± 16 | 6.96 ± 2.8 |
| residual_truth_proportional | 24 x 6 | geometric v2 | 45% (9/20, ±20) | 45% (9/20, ±20) | 10% (2/20, ±14) | 45% (9/20, ±20) | 0% (0/20, ±8) | 132 ± 6.1 | 9.28 ± 2.7 |
| residual_truth_proportional | 24 x 6 | geometric v3 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 132 ± 6.1 | 103 ± 20 |
| residual_truth_proportional | 24 x 6 | geometric v4 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 132 ± 6.1 | 103 ± 20 |
| residual_truth_proportional | 24 x 6 | geometric v5 (main) | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 132 ± 6.1 | 103 ± 20 |
| residual_truth_proportional | 24 x 6 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 15.3 ± 10 | — |
| residual_truth_proportional | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| residual_truth_proportional | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 213 ± 25 | 9.35 ± 3.6 |
| residual_truth_proportional | 48 x 6 | geometric v2 | 60% (12/20, ±20) | 30% (6/20, ±19) | 10% (2/20, ±14) | 60% (12/20, ±20) | 0% (0/20, ±8) | 267 ± 7 | 11 ± 3.6 |
| residual_truth_proportional | 48 x 6 | geometric v3 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 267 ± 7 | 164 ± 9.9 |
| residual_truth_proportional | 48 x 6 | geometric v4 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 267 ± 7 | 164 ± 9.9 |
| residual_truth_proportional | 48 x 6 | geometric v5 (main) | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 267 ± 7 | 164 ± 9.9 |
| residual_truth_proportional | 48 x 6 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25.1 ± 17 | — |
| residual_truth_proportional | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.358 | 0.798 |
| iiv_truth_no_ka | 12 x 3 | geometric v2 | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v3 | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v4 | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 3 | geometric v5 (main) | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 3 | objective only | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.54 ± 0.25 | — |
| iiv_truth_no_ka | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.51 ± 0.47 | 0.212 ± 0.071 |
| iiv_truth_no_ka | 12 x 6 | geometric v2 | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v3 | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v4 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 12 x 6 | geometric v5 (main) | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | 1.9 ± 0.38 | 4.68 ± 0.77 |
| iiv_truth_no_ka | 12 x 6 | objective only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 1.22 ± 0.31 | — |
| iiv_truth_no_ka | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.37 | 0.194 |
| iiv_truth_no_ka | 24 x 3 | geometric v2 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v3 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v4 | 75% (15/20, ±18) | 0% (0/20, ±8) | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | geometric v5 (main) | 75% (15/20, ±18) | 0% (0/20, ±8) | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 3 | objective only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0% (0/20, ±8) | 1.42 ± 0.21 | — |
| iiv_truth_no_ka | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 2.12 ± 0.51 | 0.205 ± 0.1 |
| iiv_truth_no_ka | 24 x 6 | geometric v2 | 75% (15/20, ±18) | 5% (1/20, ±11) | 20% (4/20, ±17) | 75% (15/20, ±18) | 0% (0/20, ±8) | 3.93 | 0.165 |
| iiv_truth_no_ka | 24 x 6 | geometric v3 | 75% (15/20, ±18) | 0% (0/20, ±8) | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 3.93 | 8.92 |
| iiv_truth_no_ka | 24 x 6 | geometric v4 | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 80% (16/20, ±17) | 5% (1/20, ±11) | 3.93 | 8.92 |
| iiv_truth_no_ka | 24 x 6 | geometric v5 (main) | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 80% (16/20, ±17) | 5% (1/20, ±11) | 2.43 ± 0.53 | 5.26 ± 1.3 |
| iiv_truth_no_ka | 24 x 6 | objective only | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 5% (1/20, ±11) | 5% (1/20, ±11) | 1.08 ± 0.22 | — |
| iiv_truth_no_ka | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.35 ± 0.51 | 0.148 ± 0.078 |
| iiv_truth_no_ka | 48 x 6 | geometric v2 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| iiv_truth_no_ka | 48 x 6 | geometric v3 | 85% (17/20, ±15) | 5% (1/20, ±11) | 10% (2/20, ±14) | 85% (17/20, ±15) | 0% (0/20, ±8) | 3.83 | 8.29 |
| iiv_truth_no_ka | 48 x 6 | geometric v4 | 90% (18/20, ±14) | 5% (1/20, ±11) | 5% (1/20, ±11) | 90% (18/20, ±14) | 0% (0/20, ±8) | 3.83 | 8.29 |
| iiv_truth_no_ka | 48 x 6 | geometric v5 (main) | 85% (17/20, ±15) | 5% (1/20, ±11) | 10% (2/20, ±14) | 85% (17/20, ±15) | 0% (0/20, ±8) | 2.54 ± 1.3 | 5.64 ± 2.7 |
| iiv_truth_no_ka | 48 x 6 | objective only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 1.27 ± 0.25 | — |
| iiv_truth_no_ka | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v1 | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | — | — |
| tiny_peripheral_sparse | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v1 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 5% (1/20, ±11) | 90% (18/20, ±14) | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v2 | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v3 | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v4 | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | geometric v5 (main) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v1 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | — | — |
| tiny_peripheral_sparse | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | — | — |
| tiny_peripheral_sparse | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| tiny_peripheral_sparse | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v2 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v3 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v4 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v5 (main) | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 3 | objective only | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.0867 ± 0.044 | — |
| negative_3cmt_on_1cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v2 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v3 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v4 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v5 (main) | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 12 x 6 | objective only | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.323 ± 0.12 | — |
| negative_3cmt_on_1cmt | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v2 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v3 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v4 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v5 (main) | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 3 | objective only | 5% (1/20, ±11) | 60% (12/20, ±20) | 35% (7/20, ±19) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.345 ± 0.31 | — |
| negative_3cmt_on_1cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v2 | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v3 | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v4 | 80% (16/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v5 (main) | 75% (15/20, ±18) | 0% (0/20, ±8) | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 24 x 6 | objective only | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.463 ± 0.22 | — |
| negative_3cmt_on_1cmt | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v2 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v3 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v4 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v5 (main) | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| negative_3cmt_on_1cmt | 48 x 6 | objective only | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.233 ± 0.11 | — |
| negative_3cmt_on_1cmt | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 3 | objective only | 20% (4/20, ±17) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | 28 ± 2.4 | — |
| absorption_truth_transit | 12 x 3 | rank only | 55% (11/20, ±20) | 15% (3/20, ±15) | 30% (6/20, ±19) | 5% (1/20, ±11) | 50% (10/20, ±20) | — | — |
| absorption_truth_transit | 12 x 6 | geometric v1 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 6 | geometric v2 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 6 | geometric v3 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 6 | geometric v4 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 6 | geometric v5 (main) | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 59.3 ± 2.2 | — |
| absorption_truth_transit | 12 x 6 | rank only | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 3 | objective only | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 3 | rank only | 65% (13/20, ±19) | 5% (1/20, ±11) | 30% (6/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | — | — |
| absorption_truth_transit | 24 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 6 | geometric v2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 110 ± 2.3 | — |
| absorption_truth_transit | 24 x 6 | rank only | 35% (7/20, ±19) | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 48 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 48 x 6 | geometric v2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 48 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 48 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 48 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| absorption_truth_transit | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 227 ± 2.9 | — |
| absorption_truth_transit | 48 x 6 | rank only | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v1 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | — | — |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 12 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | — | — |
| weak_iiv_ka_near_boundary | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | — | — |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 65% (13/20, ±19) | — | — |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v2 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v3 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v4 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v5 (main) | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v1 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | — | — |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | — | — |
| weak_iiv_ka_near_boundary | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | — | — |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v2 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v3 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v4 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v5 (main) | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 45% (9/20, ±20) | — | — |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v2 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v3 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v4 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v5 (main) | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| weak_iiv_ka_near_boundary | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 45% (9/20, ±20) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v2 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v3 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v4 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v5 (main) | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v2 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v3 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v4 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v5 (main) | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | — | — |
| iiv_v_vs_proportional_sparse | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | — | — |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v2 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v3 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v4 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v5 (main) | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | — | — |
| iiv_v_vs_proportional_sparse | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v1 | 10% (2/20, ±14) | 40% (8/20, ±20) | 50% (10/20, ±20) | 10% (2/20, ±14) | 0% (0/20, ±8) | 7.56 ± 1.2 | 2.58 ± 0.61 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v2 | 25% (5/20, ±18) | 40% (8/20, ±20) | 35% (7/20, ±19) | 10% (2/20, ±14) | 15% (3/20, ±15) | 9.55 ± 1 | 3.31 ± 0.68 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v3 | 25% (5/20, ±18) | 5% (1/20, ±11) | 70% (14/20, ±19) | 10% (2/20, ±14) | 15% (3/20, ±15) | 9.55 ± 1 | 14.6 ± 1.7 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v4 | 75% (15/20, ±18) | 5% (1/20, ±11) | 20% (4/20, ±17) | 60% (12/20, ±20) | 15% (3/20, ±15) | 9.55 ± 1 | 14.6 ± 1.7 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v5 (main) | 75% (15/20, ±18) | 5% (1/20, ±11) | 20% (4/20, ±17) | 60% (12/20, ±20) | 15% (3/20, ±15) | 9.02 ± 1.1 | 13.8 ± 1.8 |
| iiv_v_vs_proportional_sparse | 24 x 6 | objective only | 75% (15/20, ±18) | 20% (4/20, ±17) | 5% (1/20, ±11) | 75% (15/20, ±18) | 0% (0/20, ±8) | 7.37 ± 1.1 | — |
| iiv_v_vs_proportional_sparse | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v1 | 25% (5/20, ±18) | 50% (10/20, ±20) | 25% (5/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | 13.3 ± 1.8 | 4.28 ± 1.1 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v2 | 30% (6/20, ±19) | 50% (10/20, ±20) | 20% (4/20, ±17) | 25% (5/20, ±18) | 5% (1/20, ±11) | 14 ± 1.8 | 4.47 ± 1.2 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v3 | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 35% (7/20, ±19) | 5% (1/20, ±11) | 14 ± 1.8 | 20.3 ± 3.1 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v4 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 90% (18/20, ±14) | 5% (1/20, ±11) | 14 ± 1.8 | 20.3 ± 3.1 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v5 (main) | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 13.3 ± 1.8 | 19.4 ± 3 |
| iiv_v_vs_proportional_sparse | 48 x 6 | objective only | 90% (18/20, ±14) | 5% (1/20, ±11) | 5% (1/20, ±11) | 90% (18/20, ±14) | 0% (0/20, ±8) | 13.3 ± 1.8 | — |
| iiv_v_vs_proportional_sparse | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 3 | geometric v1 | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | — | — |
| deep_peripheral_extrapolation | 12 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | — | — |
| deep_peripheral_extrapolation | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 6 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 6 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 6 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 6 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | — | — |
| deep_peripheral_extrapolation | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 3 | geometric v1 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | — | — |
| deep_peripheral_extrapolation | 24 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | — | — |
| deep_peripheral_extrapolation | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 6 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 6 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 6 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 6 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| deep_peripheral_extrapolation | 48 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| deep_peripheral_extrapolation | 48 x 6 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 48 x 6 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 48 x 6 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 48 x 6 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| deep_peripheral_extrapolation | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| blq_censored_1cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 12 x 3 | geometric v2 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 12 x 3 | geometric v3 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 12 x 3 | geometric v4 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 12 x 3 | geometric v5 (main) | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 12 x 3 | objective only | 5% (1/20, ±11) | 85% (17/20, ±15) | 10% (2/20, ±14) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.49 ± 0.15 | — |
| blq_censored_1cmt | 12 x 3 | rank only | 60% (12/20, ±20) | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 2.04 ± 0.16 | 4.88 ± 0.91 |
| blq_censored_1cmt | 12 x 6 | geometric v2 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 12 x 6 | geometric v3 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 12 x 6 | geometric v4 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 12 x 6 | geometric v5 (main) | 85% (17/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 85% (17/20, ±15) | 0% (0/20, ±8) | 2.04 ± 0.16 | 4.98 ± 0.29 |
| blq_censored_1cmt | 12 x 6 | objective only | 5% (1/20, ±11) | 90% (18/20, ±14) | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0.374 ± 0.16 | — |
| blq_censored_1cmt | 12 x 6 | rank only | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 24 x 3 | geometric v2 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 24 x 3 | geometric v3 | 50% (10/20, ±20) | 0% (0/20, ±8) | 50% (10/20, ±20) | 50% (10/20, ±20) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 24 x 3 | geometric v4 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 24 x 3 | geometric v5 (main) | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 24 x 3 | objective only | 5% (1/20, ±11) | 75% (15/20, ±18) | 20% (4/20, ±17) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.693 ± 0.26 | — |
| blq_censored_1cmt | 24 x 3 | rank only | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 3.09 | 4.29 |
| blq_censored_1cmt | 24 x 6 | geometric v2 | 80% (16/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 24 x 6 | geometric v3 | 80% (16/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 24 x 6 | geometric v4 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 24 x 6 | geometric v5 (main) | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 3.09 | 5.73 |
| blq_censored_1cmt | 24 x 6 | objective only | 5% (1/20, ±11) | 90% (18/20, ±14) | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0.378 ± 0.2 | — |
| blq_censored_1cmt | 24 x 6 | rank only | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 1.64 ± 0.35 | 9.08 ± 5.7 |
| blq_censored_1cmt | 48 x 6 | geometric v2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 48 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 48 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| blq_censored_1cmt | 48 x 6 | geometric v5 (main) | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 90% (18/20, ±14) | 0% (0/20, ±8) | 1.98 ± 0.054 | 3.76 ± 0.67 |
| blq_censored_1cmt | 48 x 6 | objective only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.41 ± 0.21 | — |
| blq_censored_1cmt | 48 x 6 | rank only | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 2.31 ± 0.42 | 155 ± 48 |
| covariate_wt_on_cl | 12 x 3 | geometric v2 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 4.5 ± 0.37 | 430 ± 86 |
| covariate_wt_on_cl | 12 x 3 | geometric v3 | 10% (2/20, ±14) | 30% (6/20, ±19) | 60% (12/20, ±20) | 0% (0/20, ±8) | 10% (2/20, ±14) | 2.81 ± 0.43 | 151 ± 1e+02 |
| covariate_wt_on_cl | 12 x 3 | geometric v4 | 25% (5/20, ±18) | 30% (6/20, ±19) | 45% (9/20, ±20) | 10% (2/20, ±14) | 15% (3/20, ±15) | 2.81 ± 0.43 | 151 ± 1e+02 |
| covariate_wt_on_cl | 12 x 3 | geometric v5 (main) | 20% (4/20, ±17) | 30% (6/20, ±19) | 50% (10/20, ±20) | 10% (2/20, ±14) | 10% (2/20, ±14) | 2.54 ± 0.39 | 122 ± 84 |
| covariate_wt_on_cl | 12 x 3 | objective only | 30% (6/20, ±19) | 65% (13/20, ±19) | 5% (1/20, ±11) | 30% (6/20, ±19) | 0% (0/20, ±8) | 2.67 ± 0.39 | — |
| covariate_wt_on_cl | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 12 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 12 x 6 | geometric v2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 12 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 12 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 12 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 24 x 3 | geometric v1 | 5% (1/20, ±11) | 15% (3/20, ±15) | 80% (16/20, ±17) | 5% (1/20, ±11) | 0% (0/20, ±8) | 4.8 ± 0.68 | 312 ± 85 |
| covariate_wt_on_cl | 24 x 3 | geometric v2 | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 5% (1/20, ±11) | 20% (4/20, ±17) | 6.08 ± 0.52 | 404 ± 1.1e+02 |
| covariate_wt_on_cl | 24 x 3 | geometric v3 | 15% (3/20, ±15) | 10% (2/20, ±14) | 75% (15/20, ±18) | 5% (1/20, ±11) | 10% (2/20, ±14) | 5.46 ± 0.6 | 103 ± 32 |
| covariate_wt_on_cl | 24 x 3 | geometric v4 | 60% (12/20, ±20) | 10% (2/20, ±14) | 30% (6/20, ±19) | 50% (10/20, ±20) | 10% (2/20, ±14) | 5.46 ± 0.6 | 103 ± 32 |
| covariate_wt_on_cl | 24 x 3 | geometric v5 (main) | 55% (11/20, ±20) | 10% (2/20, ±14) | 35% (7/20, ±19) | 50% (10/20, ±20) | 5% (1/20, ±11) | 5.14 ± 0.64 | 95.9 ± 31 |
| covariate_wt_on_cl | 24 x 3 | objective only | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0% (0/20, ±8) | 4.53 ± 0.51 | — |
| covariate_wt_on_cl | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 24 x 6 | geometric v1 | 10% (2/20, ±14) | 35% (7/20, ±19) | 55% (11/20, ±20) | 10% (2/20, ±14) | 0% (0/20, ±8) | 4.68 ± 0.52 | 581 ± 93 |
| covariate_wt_on_cl | 24 x 6 | geometric v2 | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 10% (2/20, ±14) | 20% (4/20, ±17) | 5.99 ± 0.44 | 756 ± 1.1e+02 |
| covariate_wt_on_cl | 24 x 6 | geometric v3 | 15% (3/20, ±15) | 30% (6/20, ±19) | 55% (11/20, ±20) | 10% (2/20, ±14) | 5% (1/20, ±11) | 4.89 ± 0.5 | 396 ± 1e+02 |
| covariate_wt_on_cl | 24 x 6 | geometric v4 | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 5% (1/20, ±11) | 4.89 ± 0.5 | 396 ± 1e+02 |
| covariate_wt_on_cl | 24 x 6 | geometric v5 (main) | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 5% (1/20, ±11) | 4.89 ± 0.5 | 396 ± 1e+02 |
| covariate_wt_on_cl | 24 x 6 | objective only | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0% (0/20, ±8) | 4.68 ± 0.52 | — |
| covariate_wt_on_cl | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_wt_on_cl | 48 x 6 | geometric v1 | 35% (7/20, ±19) | 5% (1/20, ±11) | 60% (12/20, ±20) | 35% (7/20, ±19) | 0% (0/20, ±8) | 9.48 ± 0.81 | 1.15e+03 ± 1.2e+02 |
| covariate_wt_on_cl | 48 x 6 | geometric v2 | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 35% (7/20, ±19) | 5% (1/20, ±11) | 9.8 ± 0.78 | 1.19e+03 ± 1.2e+02 |
| covariate_wt_on_cl | 48 x 6 | geometric v3 | 35% (7/20, ±19) | 5% (1/20, ±11) | 60% (12/20, ±20) | 35% (7/20, ±19) | 0% (0/20, ±8) | 9.48 ± 0.81 | 833 ± 1.8e+02 |
| covariate_wt_on_cl | 48 x 6 | geometric v4 | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 0% (0/20, ±8) | 9.48 ± 0.81 | 833 ± 1.8e+02 |
| covariate_wt_on_cl | 48 x 6 | geometric v5 (main) | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 0% (0/20, ±8) | 9.48 ± 0.81 | 833 ± 1.8e+02 |
| covariate_wt_on_cl | 48 x 6 | objective only | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 0% (0/20, ±8) | 9.48 ± 0.81 | — |
| covariate_wt_on_cl | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 3 | geometric v1 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 55% (11/20, ±20) | 15% (3/20, ±15) | — | — |
| covariate_weak_effect | 12 x 3 | geometric v2 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 3 | geometric v3 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 3 | geometric v4 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 3 | geometric v5 (main) | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | — | — |
| covariate_weak_effect | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 6 | geometric v2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 3 | geometric v1 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 3 | geometric v2 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 3 | geometric v3 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 3 | geometric v4 | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 3 | geometric v5 (main) | 70% (14/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | — | — |
| covariate_weak_effect | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 6 | geometric v2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 48 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 48 x 6 | geometric v2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 48 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 48 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 48 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| covariate_weak_effect | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 12 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 11.5 ± 0.9 | — |
| recirculation_vs_peripheral_iv | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v1 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 40% (8/20, ±20) | 15% (3/20, ±15) | 35.2 ± 3.4 | 33.8 ± 1.2 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v2 | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | 0% (0/20, ±8) | 35.2 ± 3.4 | 33.8 ± 1.2 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v3 | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | 0% (0/20, ±8) | 35.2 ± 3.4 | 47.7 ± 2.4 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v4 | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | 0% (0/20, ±8) | 35.2 ± 3.4 | 47.7 ± 2.4 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v5 (main) | 40% (8/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 40% (8/20, ±20) | 0% (0/20, ±8) | 35.2 ± 3.4 | 47.7 ± 2.4 |
| recirculation_vs_peripheral_iv | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 32.2 ± 1.5 | — |
| recirculation_vs_peripheral_iv | 12 x 6 | rank only | 30% (6/20, ±19) | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | — | — |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v2 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v4 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v5 (main) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 20.1 ± 0.9 | — |
| recirculation_vs_peripheral_iv | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | — | — |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v1 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 45% (9/20, ±20) | 15% (3/20, ±15) | 61.5 ± 4.2 | 60.5 ± 3 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v2 | 45% (9/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | 45% (9/20, ±20) | 0% (0/20, ±8) | 61.5 ± 4.2 | 60.5 ± 3 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v3 | 45% (9/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | 45% (9/20, ±20) | 0% (0/20, ±8) | 61.5 ± 4.2 | 87.3 ± 4.3 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v4 | 45% (9/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | 45% (9/20, ±20) | 0% (0/20, ±8) | 61.5 ± 4.2 | 87.3 ± 4.3 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v5 (main) | 45% (9/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | 45% (9/20, ±20) | 0% (0/20, ±8) | 61.5 ± 4.2 | 87.3 ± 4.3 |
| recirculation_vs_peripheral_iv | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 10% (2/20, ±14) | 58.5 ± 2.1 | — |
| recirculation_vs_peripheral_iv | 24 x 6 | rank only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | — | — |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v1 | 90% (18/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 60% (12/20, ±20) | 30% (6/20, ±19) | 120 ± 3.3 | 118 ± 2.2 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v2 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 120 ± 3.3 | 118 ± 2.2 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v3 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 120 ± 3.3 | 172 ± 2.6 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v4 | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 120 ± 3.3 | 172 ± 2.6 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v5 (main) | 60% (12/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 60% (12/20, ±20) | 0% (0/20, ±8) | 120 ± 3.3 | 172 ± 2.6 |
| recirculation_vs_peripheral_iv | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 5% (1/20, ±11) | 117 ± 2.9 | — |
| recirculation_vs_peripheral_iv | 48 x 6 | rank only | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | — | — |
| recirculation_negative_1cmt | 12 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 3 | geometric v2 | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 3 | geometric v3 | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 3 | geometric v4 | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 3 | geometric v5 (main) | 20% (4/20, ±17) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 3 | objective only | 5% (1/20, ±11) | 50% (10/20, ±20) | 45% (9/20, ±20) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0.411 ± 0.14 | — |
| recirculation_negative_1cmt | 12 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 6 | geometric v2 | 20% (4/20, ±17) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 6 | geometric v3 | 20% (4/20, ±17) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 6 | geometric v4 | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 6 | geometric v5 (main) | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 12 x 6 | objective only | 0% (0/20, ±8) | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.338 ± 0.13 | — |
| recirculation_negative_1cmt | 12 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 3 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 3 | geometric v2 | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 3 | geometric v3 | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 3 | geometric v4 | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 3 | geometric v5 (main) | 25% (5/20, ±18) | 0% (0/20, ±8) | 75% (15/20, ±18) | 25% (5/20, ±18) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 3 | objective only | 5% (1/20, ±11) | 50% (10/20, ±20) | 45% (9/20, ±20) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0.315 ± 0.2 | — |
| recirculation_negative_1cmt | 24 x 3 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 6 | geometric v2 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 6 | geometric v3 | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 6 | geometric v4 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 6 | geometric v5 (main) | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 24 x 6 | objective only | 5% (1/20, ±11) | 55% (11/20, ±20) | 40% (8/20, ±20) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0.689 ± 0.3 | — |
| recirculation_negative_1cmt | 24 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 48 x 6 | geometric v1 | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 48 x 6 | geometric v2 | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 48 x 6 | geometric v3 | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 48 x 6 | geometric v4 | 20% (4/20, ±17) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 48 x 6 | geometric v5 (main) | 20% (4/20, ±17) | 0% (0/20, ±8) | 80% (16/20, ±17) | 20% (4/20, ±17) | 0% (0/20, ±8) | — | — |
| recirculation_negative_1cmt | 48 x 6 | objective only | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0.323 ± 0.14 | — |
| recirculation_negative_1cmt | 48 x 6 | rank only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | — | — |
| iov_cl_lumped | 12 x 3 | geometric v1 | 25% (5/20, ±18) | 55% (11/20, ±20) | 20% (4/20, ±17) | 25% (5/20, ±18) | 0% (0/20, ±8) | 29.3 ± 1.6 | 4.9 ± 1.9 |
| iov_cl_lumped | 12 x 3 | geometric v2 | 25% (5/20, ±18) | 55% (11/20, ±20) | 20% (4/20, ±17) | 25% (5/20, ±18) | 0% (0/20, ±8) | 29.3 ± 1.6 | 4.9 ± 1.9 |
| iov_cl_lumped | 12 x 3 | geometric v3 | 80% (16/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 29.3 ± 1.6 | 82 ± 7.7 |
| iov_cl_lumped | 12 x 3 | geometric v4 | 80% (16/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 29.3 ± 1.6 | 82 ± 7.7 |
| iov_cl_lumped | 12 x 3 | geometric v5 (main) | 80% (16/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 80% (16/20, ±17) | 0% (0/20, ±8) | 29.3 ± 1.6 | 82 ± 7.7 |
| iov_cl_lumped | 12 x 3 | objective only | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 28.8 ± 1.4 | — |
| iov_cl_lumped | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iov_cl_lumped | 12 x 6 | geometric v1 | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0% (0/20, ±8) | 95.9 ± 3.5 | 15.2 ± 3.5 |
| iov_cl_lumped | 12 x 6 | geometric v2 | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0% (0/20, ±8) | 95.9 ± 3.5 | 15.2 ± 3.5 |
| iov_cl_lumped | 12 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 95.9 ± 3.5 | 477 ± 39 |
| iov_cl_lumped | 12 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 95.9 ± 3.5 | 477 ± 39 |
| iov_cl_lumped | 12 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 95.9 ± 3.5 | 477 ± 39 |
| iov_cl_lumped | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 95.9 ± 3.5 | — |
| iov_cl_lumped | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iov_cl_lumped | 24 x 3 | geometric v1 | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | 53.7 ± 2.1 | 9.72 ± 1.5 |
| iov_cl_lumped | 24 x 3 | geometric v2 | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | 53.7 ± 2.1 | 9.72 ± 1.5 |
| iov_cl_lumped | 24 x 3 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 53.7 ± 2.1 | 139 ± 7.5 |
| iov_cl_lumped | 24 x 3 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 53.7 ± 2.1 | 139 ± 7.5 |
| iov_cl_lumped | 24 x 3 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 53.7 ± 2.1 | 139 ± 7.5 |
| iov_cl_lumped | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 53.7 ± 2.1 | — |
| iov_cl_lumped | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iov_cl_lumped | 24 x 6 | geometric v1 | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | 182 ± 5.1 | 16.4 ± 2.3 |
| iov_cl_lumped | 24 x 6 | geometric v2 | 85% (17/20, ±15) | 15% (3/20, ±15) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0% (0/20, ±8) | 182 ± 5.1 | 16.4 ± 2.3 |
| iov_cl_lumped | 24 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 182 ± 5.1 | 884 ± 48 |
| iov_cl_lumped | 24 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 182 ± 5.1 | 884 ± 48 |
| iov_cl_lumped | 24 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 182 ± 5.1 | 884 ± 48 |
| iov_cl_lumped | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 182 ± 5.1 | — |
| iov_cl_lumped | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iov_cl_lumped | 48 x 6 | geometric v1 | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 0% (0/20, ±8) | 362 ± 8.6 | 32.9 ± 3.1 |
| iov_cl_lumped | 48 x 6 | geometric v2 | 95% (19/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 95% (19/20, ±11) | 0% (0/20, ±8) | 362 ± 8.6 | 32.9 ± 3.1 |
| iov_cl_lumped | 48 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 362 ± 8.6 | 1.75e+03 ± 60 |
| iov_cl_lumped | 48 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 362 ± 8.6 | 1.75e+03 ± 60 |
| iov_cl_lumped | 48 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 362 ± 8.6 | 1.75e+03 ± 60 |
| iov_cl_lumped | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 362 ± 8.6 | — |
| iov_cl_lumped | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iov_cl_occasion | 12 x 3 | geometric v1 | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0% (0/20, ±8) | 24.9 ± 1.4 | 2.9 ± 0.44 |
| iov_cl_occasion | 12 x 3 | geometric v2 | 25% (5/20, ±18) | 75% (15/20, ±18) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0% (0/20, ±8) | 24.9 ± 1.4 | 2.9 ± 0.44 |
| iov_cl_occasion | 12 x 3 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 24.9 ± 1.4 | 59.6 ± 4.2 |
| iov_cl_occasion | 12 x 3 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 24.9 ± 1.4 | 59.6 ± 4.2 |
| iov_cl_occasion | 12 x 3 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 24.9 ± 1.4 | 59.6 ± 4.2 |
| iov_cl_occasion | 12 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 24.9 ± 1.4 | — |
| iov_cl_occasion | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iov_cl_occasion | 12 x 6 | geometric v1 | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0% (0/20, ±8) | 89.7 ± 2.9 | 6.96 ± 0.95 |
| iov_cl_occasion | 12 x 6 | geometric v2 | 70% (14/20, ±19) | 30% (6/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0% (0/20, ±8) | 89.7 ± 2.9 | 6.96 ± 0.95 |
| iov_cl_occasion | 12 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 89.7 ± 2.9 | 456 ± 32 |
| iov_cl_occasion | 12 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 89.7 ± 2.9 | 456 ± 32 |
| iov_cl_occasion | 12 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 89.7 ± 2.9 | 456 ± 32 |
| iov_cl_occasion | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 89.7 ± 2.9 | — |
| iov_cl_occasion | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iov_cl_occasion | 24 x 3 | geometric v1 | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0% (0/20, ±8) | 48.9 ± 2.2 | 6.23 ± 0.74 |
| iov_cl_occasion | 24 x 3 | geometric v2 | 65% (13/20, ±19) | 35% (7/20, ±19) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0% (0/20, ±8) | 48.9 ± 2.2 | 6.23 ± 0.74 |
| iov_cl_occasion | 24 x 3 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 48.9 ± 2.2 | 122 ± 5.2 |
| iov_cl_occasion | 24 x 3 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 48.9 ± 2.2 | 122 ± 5.2 |
| iov_cl_occasion | 24 x 3 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 48.9 ± 2.2 | 122 ± 5.2 |
| iov_cl_occasion | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 48.9 ± 2.2 | — |
| iov_cl_occasion | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iov_cl_occasion | 24 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 172 ± 5.4 | 15.2 ± 1.6 |
| iov_cl_occasion | 24 x 6 | geometric v2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 172 ± 5.4 | 15.2 ± 1.6 |
| iov_cl_occasion | 24 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 172 ± 5.4 | 868 ± 44 |
| iov_cl_occasion | 24 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 172 ± 5.4 | 868 ± 44 |
| iov_cl_occasion | 24 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 172 ± 5.4 | 868 ± 44 |
| iov_cl_occasion | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 172 ± 5.4 | — |
| iov_cl_occasion | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iov_cl_occasion | 48 x 6 | geometric v1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 353 ± 10 | 32.7 ± 2.2 |
| iov_cl_occasion | 48 x 6 | geometric v2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 353 ± 10 | 32.7 ± 2.2 |
| iov_cl_occasion | 48 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 353 ± 10 | 1.8e+03 ± 54 |
| iov_cl_occasion | 48 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 353 ± 10 | 1.8e+03 ± 54 |
| iov_cl_occasion | 48 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 353 ± 10 | 1.8e+03 ± 54 |
| iov_cl_occasion | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 353 ± 10 | — |
| iov_cl_occasion | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_vs_iov_sparse | 12 x 3 | geometric v1 | 5% (1/20, ±11) | 60% (12/20, ±20) | 35% (7/20, ±19) | 5% (1/20, ±11) | 0% (0/20, ±8) | 8.31 ± 0.93 | 4.44 ± 1.4 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v2 | 15% (3/20, ±15) | 55% (11/20, ±20) | 30% (6/20, ±19) | 5% (1/20, ±11) | 10% (2/20, ±14) | 9.03 ± 0.89 | 4.29 ± 1.5 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v3 | 40% (8/20, ±20) | 15% (3/20, ±15) | 45% (9/20, ±20) | 35% (7/20, ±19) | 5% (1/20, ±11) | 8.64 ± 0.93 | 23.1 ± 3.6 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v4 | 75% (15/20, ±18) | 15% (3/20, ±15) | 10% (2/20, ±14) | 70% (14/20, ±19) | 5% (1/20, ±11) | 8.64 ± 0.93 | 23.1 ± 3.6 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v5 (main) | 70% (14/20, ±19) | 15% (3/20, ±15) | 15% (3/20, ±15) | 70% (14/20, ±19) | 0% (0/20, ±8) | 8.31 ± 0.93 | 22.2 ± 3.5 |
| iiv_vs_iov_sparse | 12 x 3 | objective only | 90% (18/20, ±14) | 10% (2/20, ±14) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0% (0/20, ±8) | 8.37 ± 0.84 | — |
| iiv_vs_iov_sparse | 12 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_vs_iov_sparse | 12 x 6 | geometric v1 | 40% (8/20, ±20) | 55% (11/20, ±20) | 5% (1/20, ±11) | 40% (8/20, ±20) | 0% (0/20, ±8) | 30.2 ± 2.2 | 27 ± 11 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v2 | 40% (8/20, ±20) | 55% (11/20, ±20) | 5% (1/20, ±11) | 40% (8/20, ±20) | 0% (0/20, ±8) | 30.2 ± 2.2 | 27 ± 11 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v3 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 30.2 ± 2.2 | 78.3 ± 14 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v4 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 30.2 ± 2.2 | 78.3 ± 14 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v5 (main) | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 30.2 ± 2.2 | 78.3 ± 14 |
| iiv_vs_iov_sparse | 12 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 30.2 ± 2 | — |
| iiv_vs_iov_sparse | 12 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_vs_iov_sparse | 24 x 3 | geometric v1 | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0% (0/20, ±8) | 13.7 ± 1 | 1.77 ± 0.32 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v2 | 5% (1/20, ±11) | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0% (0/20, ±8) | 13.7 ± 1 | 1.77 ± 0.32 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v3 | 55% (11/20, ±20) | 0% (0/20, ±8) | 45% (9/20, ±20) | 55% (11/20, ±20) | 0% (0/20, ±8) | 13.7 ± 1 | 32.7 ± 4 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 13.7 ± 1 | 32.7 ± 4 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 13.7 ± 1 | 32.7 ± 4 |
| iiv_vs_iov_sparse | 24 x 3 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 13.7 ± 1 | — |
| iiv_vs_iov_sparse | 24 x 3 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_vs_iov_sparse | 24 x 6 | geometric v1 | 55% (11/20, ±20) | 45% (9/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0% (0/20, ±8) | 60.9 ± 3.5 | 5.01 ± 0.99 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v2 | 55% (11/20, ±20) | 45% (9/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0% (0/20, ±8) | 60.9 ± 3.5 | 5.01 ± 0.99 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 60.9 ± 3.5 | 126 ± 13 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 60.9 ± 3.5 | 126 ± 13 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 60.9 ± 3.5 | 126 ± 13 |
| iiv_vs_iov_sparse | 24 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 60.9 ± 3.5 | — |
| iiv_vs_iov_sparse | 24 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
| iiv_vs_iov_sparse | 48 x 6 | geometric v1 | 55% (11/20, ±20) | 45% (9/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0% (0/20, ±8) | 119 ± 4.9 | 7.44 ± 1.8 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v2 | 55% (11/20, ±20) | 45% (9/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0% (0/20, ±8) | 119 ± 4.9 | 7.44 ± 1.8 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 119 ± 4.9 | 226 ± 16 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 119 ± 4.9 | 226 ± 16 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v5 (main) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 119 ± 4.9 | 226 ± 16 |
| iiv_vs_iov_sparse | 48 x 6 | objective only | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 119 ± 4.9 | — |
| iiv_vs_iov_sparse | 48 x 6 | rank only | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | — | — |
<!-- rates:end -->

![rates](assets/population-screening.png)

The main policy (blue) beside the previous main policy (grey) and `objective_only/1` (orange), per scenario: recovery solid, false certainty dashed, the scenario's preregistered recovery floor and false-certainty ceiling dotted. The information levels are in the order the protocol lists them; 12 x 6 carries more information than 24 x 3, which is why many lines zigzag.

## Preregistered limits

<!-- limits:start -->
Full tier: not every listed policy meets every preregistered limit (`all_limits_met` is their conjunction).

- geometric v1: 63 of 86 limits met; under the declared criterion (attainable limits, 63 of 85 met, the preregistered false-certainty ceilings deciding; reported: false certainty higher than objective_only/1's) it stays experimental; under every limit it stays experimental.
- geometric v2: 81 of 86 limits met; under the declared criterion (attainable limits, 81 of 85 met, the preregistered false-certainty ceilings deciding; reported: false certainty higher than objective_only/1's) it stays experimental; under every limit it stays experimental.
- geometric v3: 82 of 86 limits met; under the declared criterion (attainable limits, 82 of 85 met, the preregistered false-certainty ceilings deciding; reported: false certainty higher than objective_only/1's) it stays experimental; under every limit it stays experimental.
- geometric v4: 83 of 86 limits met; under the declared criterion (attainable limits, 83 of 85 met, the preregistered false-certainty ceilings deciding; reported: false certainty higher than objective_only/1's) it stays experimental; under every limit it stays experimental.
- geometric v5 (main): 84 of 86 limits met; under the declared criterion (attainable limits, 84 of 85 met, the preregistered false-certainty ceilings deciding; reported: false certainty higher than objective_only/1's) it stays experimental; under every limit it stays experimental.
- objective only: 77 of 86 limits met.
- rank only: 69 of 86 limits met.

| Scenario | Policy | Limit | Threshold | Value | Half-width | Outcome |
|---|---|---|---:|---:|---:|---|
| iv_truth_1cmt | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v1 | false indeterminacy ceiling at highest information | 0.5 | 1 | 0.081 | **not met** |
| iv_truth_1cmt | geometric v1 | recovery floor at highest information | 0.6 | 0 | 0.081 | **not met** |
| iv_truth_1cmt | geometric v1 | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v1 | paired information indeterminacy does not rise | 1.08 | 1 | 0.081 | met |
| iv_truth_1cmt | geometric v2 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v2 | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v2 | recovery floor at highest information | 0.6 | 1 | 0.081 | met |
| iv_truth_1cmt | geometric v2 | paired information recovery does not fall | 0.219 | 1 | 0.081 | met |
| iv_truth_1cmt | geometric v2 | paired information indeterminacy does not rise | 0.781 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v3 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v3 | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v3 | recovery floor at highest information | 0.6 | 1 | 0.081 | met |
| iv_truth_1cmt | geometric v3 | paired information recovery does not fall | 0.219 | 1 | 0.081 | met |
| iv_truth_1cmt | geometric v3 | paired information indeterminacy does not rise | 0.781 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v4 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v4 | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v4 | recovery floor at highest information | 0.6 | 1 | 0.081 | met |
| iv_truth_1cmt | geometric v4 | paired information recovery does not fall | 0.219 | 1 | 0.081 | met |
| iv_truth_1cmt | geometric v4 | paired information indeterminacy does not rise | 0.781 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v5 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_1cmt | geometric v5 (main) | false indeterminacy ceiling at highest information | 0.5 | 0.05 | 0.11 | met |
| iv_truth_1cmt | geometric v5 (main) | recovery floor at highest information | 0.6 | 0.95 | 0.11 | met |
| iv_truth_1cmt | geometric v5 (main) | paired information recovery does not fall | 0.186 | 0.95 | 0.11 | met |
| iv_truth_1cmt | geometric v5 (main) | paired information indeterminacy does not rise | 0.814 | 0.05 | 0.11 | met |
| iv_truth_1cmt | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iv_truth_1cmt | objective only | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_1cmt | objective only | recovery floor at highest information | 0.6 | 0 | 0.081 | **not met** |
| iv_truth_1cmt | objective only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iv_truth_1cmt | objective only | paired information indeterminacy does not rise | 0.231 | 0 | 0.081 | met |
| iv_truth_1cmt | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_1cmt | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_1cmt | rank only | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_1cmt | rank only | recovery floor at highest information | 0.6 | 1 | 0.081 | met |
| iv_truth_1cmt | rank only | paired information recovery does not fall | 0.919 | 1 | 0.081 | met |
| iv_truth_1cmt | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v1 | false indeterminacy ceiling at highest information | 0.5 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v1 | recovery floor at highest information | 0.6 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v1 | paired information recovery does not fall | -0.193 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v1 | paired information indeterminacy does not rise | 1.19 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v2 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v2 | false indeterminacy ceiling at highest information | 0.5 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v2 | recovery floor at highest information | 0.6 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v2 | paired information recovery does not fall | -0.193 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v2 | paired information indeterminacy does not rise | 1.19 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v3 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v3 | false indeterminacy ceiling at highest information | 0.5 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v3 | recovery floor at highest information | 0.6 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v3 | paired information recovery does not fall | -0.193 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v3 | paired information indeterminacy does not rise | 1.19 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v4 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v4 | false indeterminacy ceiling at highest information | 0.5 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v4 | recovery floor at highest information | 0.6 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v4 | paired information recovery does not fall | -0.193 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v4 | paired information indeterminacy does not rise | 1.19 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v5 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | geometric v5 (main) | false indeterminacy ceiling at highest information | 0.5 | 0.35 | 0.19 | met |
| iv_truth_2cmt | geometric v5 (main) | recovery floor at highest information | 0.6 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v5 (main) | paired information recovery does not fall | -0.193 | 0.65 | 0.19 | met |
| iv_truth_2cmt | geometric v5 (main) | paired information indeterminacy does not rise | 1.19 | 0.35 | 0.19 | met |
| iv_truth_2cmt | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | objective only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iv_truth_2cmt | objective only | false indeterminacy ceiling at highest information | 0.5 | 0.05 | 0.11 | met |
| iv_truth_2cmt | objective only | recovery floor at highest information | 0.6 | 0.95 | 0.11 | met |
| iv_truth_2cmt | objective only | paired information recovery does not fall | 0.686 | 0.95 | 0.11 | met |
| iv_truth_2cmt | objective only | paired information indeterminacy does not rise | 0.314 | 0.05 | 0.11 | met |
| iv_truth_2cmt | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iv_truth_2cmt | rank only | false certainty ceiling | 0.1 | 1 | 0.081 | **not met** |
| iv_truth_2cmt | rank only | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| iv_truth_2cmt | rank only | recovery floor at highest information | 0.6 | 0 | 0.081 | **not met** |
| iv_truth_2cmt | rank only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iv_truth_2cmt | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v1 | false indeterminacy ceiling at highest information | 0.6 | 0.8 | 0.17 | **not met** |
| residual_truth_proportional | geometric v1 | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| residual_truth_proportional | geometric v1 | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v1 | paired information indeterminacy does not rise | 0.718 | 0.8 | 0.17 | **not met** |
| residual_truth_proportional | geometric v2 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v2 | false indeterminacy ceiling at highest information | 0.6 | 0.1 | 0.14 | met |
| residual_truth_proportional | geometric v2 | recovery floor at highest information | 0.5 | 0.6 | 0.2 | met |
| residual_truth_proportional | geometric v2 | paired information recovery does not fall | 0.00269 | 0.6 | 0.2 | met |
| residual_truth_proportional | geometric v2 | paired information indeterminacy does not rise | 0.337 | 0.1 | 0.14 | met |
| residual_truth_proportional | geometric v3 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v3 | false indeterminacy ceiling at highest information | 0.6 | 0.1 | 0.14 | met |
| residual_truth_proportional | geometric v3 | recovery floor at highest information | 0.5 | 0.9 | 0.14 | met |
| residual_truth_proportional | geometric v3 | paired information recovery does not fall | -0.137 | 0.9 | 0.14 | met |
| residual_truth_proportional | geometric v3 | paired information indeterminacy does not rise | 0.237 | 0.1 | 0.14 | met |
| residual_truth_proportional | geometric v4 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v4 | false indeterminacy ceiling at highest information | 0.6 | 0.1 | 0.14 | met |
| residual_truth_proportional | geometric v4 | recovery floor at highest information | 0.5 | 0.9 | 0.14 | met |
| residual_truth_proportional | geometric v4 | paired information recovery does not fall | -0.137 | 0.9 | 0.14 | met |
| residual_truth_proportional | geometric v4 | paired information indeterminacy does not rise | 0.237 | 0.1 | 0.14 | met |
| residual_truth_proportional | geometric v5 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| residual_truth_proportional | geometric v5 (main) | false indeterminacy ceiling at highest information | 0.6 | 0.1 | 0.14 | met |
| residual_truth_proportional | geometric v5 (main) | recovery floor at highest information | 0.5 | 0.9 | 0.14 | met |
| residual_truth_proportional | geometric v5 (main) | paired information recovery does not fall | -0.137 | 0.9 | 0.14 | met |
| residual_truth_proportional | geometric v5 (main) | paired information indeterminacy does not rise | 0.237 | 0.1 | 0.14 | met |
| residual_truth_proportional | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| residual_truth_proportional | objective only | false indeterminacy ceiling at highest information | 0.6 | 0.1 | 0.14 | met |
| residual_truth_proportional | objective only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| residual_truth_proportional | objective only | paired information recovery does not fall | -0.0306 | 0 | 0.081 | met |
| residual_truth_proportional | objective only | paired information indeterminacy does not rise | 0.187 | 0.1 | 0.14 | met |
| residual_truth_proportional | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| residual_truth_proportional | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| residual_truth_proportional | rank only | false indeterminacy ceiling at highest information | 0.6 | 0 | 0.081 | met |
| residual_truth_proportional | rank only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| residual_truth_proportional | rank only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| residual_truth_proportional | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iiv_truth_no_ka | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_truth_no_ka | geometric v1 | false indeterminacy ceiling at highest information | 0.7 | 1 | 0.081 | **not met** |
| iiv_truth_no_ka | geometric v1 | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| iiv_truth_no_ka | geometric v1 | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iiv_truth_no_ka | geometric v1 | paired information indeterminacy does not rise | 1.08 | 1 | 0.081 | met |
| iiv_truth_no_ka | geometric v2 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_truth_no_ka | geometric v2 | false indeterminacy ceiling at highest information | 0.7 | 0.1 | 0.14 | met |
| iiv_truth_no_ka | geometric v2 | recovery floor at highest information | 0.5 | 0.9 | 0.14 | met |
| iiv_truth_no_ka | geometric v2 | paired information recovery does not fall | 0.113 | 0.9 | 0.14 | met |
| iiv_truth_no_ka | geometric v2 | paired information indeterminacy does not rise | 0.887 | 0.1 | 0.14 | met |
| iiv_truth_no_ka | geometric v3 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_truth_no_ka | geometric v3 | false indeterminacy ceiling at highest information | 0.7 | 0.1 | 0.14 | met |
| iiv_truth_no_ka | geometric v3 | recovery floor at highest information | 0.5 | 0.85 | 0.15 | met |
| iiv_truth_no_ka | geometric v3 | paired information recovery does not fall | 0.096 | 0.85 | 0.15 | met |
| iiv_truth_no_ka | geometric v3 | paired information indeterminacy does not rise | 0.887 | 0.1 | 0.14 | met |
| iiv_truth_no_ka | geometric v4 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | geometric v4 | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iiv_truth_no_ka | geometric v4 | false indeterminacy ceiling at highest information | 0.7 | 0.05 | 0.11 | met |
| iiv_truth_no_ka | geometric v4 | recovery floor at highest information | 0.5 | 0.9 | 0.14 | met |
| iiv_truth_no_ka | geometric v4 | paired information recovery does not fall | 0.263 | 0.9 | 0.14 | met |
| iiv_truth_no_ka | geometric v4 | paired information indeterminacy does not rise | 0.714 | 0.05 | 0.11 | met |
| iiv_truth_no_ka | geometric v5 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | geometric v5 (main) | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iiv_truth_no_ka | geometric v5 (main) | false indeterminacy ceiling at highest information | 0.7 | 0.1 | 0.14 | met |
| iiv_truth_no_ka | geometric v5 (main) | recovery floor at highest information | 0.5 | 0.85 | 0.15 | met |
| iiv_truth_no_ka | geometric v5 (main) | paired information recovery does not fall | 0.196 | 0.85 | 0.15 | met |
| iiv_truth_no_ka | geometric v5 (main) | paired information indeterminacy does not rise | 0.787 | 0.1 | 0.14 | met |
| iiv_truth_no_ka | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iiv_truth_no_ka | objective only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_truth_no_ka | objective only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| iiv_truth_no_ka | objective only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iiv_truth_no_ka | objective only | paired information indeterminacy does not rise | 0.181 | 0 | 0.081 | met |
| iiv_truth_no_ka | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_truth_no_ka | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_truth_no_ka | rank only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_truth_no_ka | rank only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| iiv_truth_no_ka | rank only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iiv_truth_no_ka | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| tiny_peripheral_sparse | geometric v1 | class or indeterminate floor | 0.8 | 0 | 0.081 | **not met** |
| tiny_peripheral_sparse | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | geometric v1 | false certainty ceiling | 0.1 | 1 | 0.081 | **not met** |
| tiny_peripheral_sparse | geometric v2 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| tiny_peripheral_sparse | geometric v2 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| tiny_peripheral_sparse | geometric v3 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| tiny_peripheral_sparse | geometric v3 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| tiny_peripheral_sparse | geometric v4 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| tiny_peripheral_sparse | geometric v4 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| tiny_peripheral_sparse | geometric v5 (main) | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| tiny_peripheral_sparse | geometric v5 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| tiny_peripheral_sparse | objective only | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| tiny_peripheral_sparse | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | objective only | false certainty ceiling | 0.1 | 0.15 | 0.15 | **not met** |
| tiny_peripheral_sparse | rank only | class or indeterminate floor | 0.8 | 0 | 0.081 | **not met** |
| tiny_peripheral_sparse | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| tiny_peripheral_sparse | rank only | false certainty ceiling | 0.1 | 1 | 0.081 | **not met** |
| negative_3cmt_on_1cmt | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v1 | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v2 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v2 | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v3 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v3 | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v4 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v4 | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v5 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | geometric v5 (main) | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| negative_3cmt_on_1cmt | objective only | three compartment preferred ceiling | 0.05 | 0.05 | 0.11 | met |
| negative_3cmt_on_1cmt | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| negative_3cmt_on_1cmt | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| negative_3cmt_on_1cmt | rank only | three compartment preferred ceiling | 0.05 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| absorption_truth_transit | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v1 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v1 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| absorption_truth_transit | geometric v1 | paired information recovery does not fall | -0.0806 | 1 | 0.081 | met |
| absorption_truth_transit | geometric v1 | paired information indeterminacy does not rise | 1.08 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v2 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| absorption_truth_transit | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v2 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v2 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| absorption_truth_transit | geometric v2 | paired information recovery does not fall | -0.0806 | 1 | 0.081 | met |
| absorption_truth_transit | geometric v2 | paired information indeterminacy does not rise | 1.08 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v3 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| absorption_truth_transit | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v3 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v3 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| absorption_truth_transit | geometric v3 | paired information recovery does not fall | -0.0806 | 1 | 0.081 | met |
| absorption_truth_transit | geometric v3 | paired information indeterminacy does not rise | 1.08 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v4 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| absorption_truth_transit | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v4 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v4 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| absorption_truth_transit | geometric v4 | paired information recovery does not fall | -0.0806 | 1 | 0.081 | met |
| absorption_truth_transit | geometric v4 | paired information indeterminacy does not rise | 1.08 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v5 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| absorption_truth_transit | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v5 (main) | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| absorption_truth_transit | geometric v5 (main) | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| absorption_truth_transit | geometric v5 (main) | paired information recovery does not fall | -0.0806 | 1 | 0.081 | met |
| absorption_truth_transit | geometric v5 (main) | paired information indeterminacy does not rise | 1.08 | 0 | 0.081 | met |
| absorption_truth_transit | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| absorption_truth_transit | objective only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| absorption_truth_transit | objective only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| absorption_truth_transit | objective only | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| absorption_truth_transit | objective only | paired information recovery does not fall | 0.119 | 1 | 0.081 | met |
| absorption_truth_transit | objective only | paired information indeterminacy does not rise | 0.881 | 0 | 0.081 | met |
| absorption_truth_transit | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| absorption_truth_transit | rank only | false certainty ceiling | 0.1 | 0.65 | 0.19 | **not met** |
| absorption_truth_transit | rank only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| absorption_truth_transit | rank only | recovery floor at highest information | 0.5 | 0.45 | 0.2 | **not met** |
| absorption_truth_transit | rank only | paired information recovery does not fall | -0.15 | 0.45 | 0.2 | met |
| absorption_truth_transit | rank only | paired information indeterminacy does not rise | 0.381 | 0 | 0.081 | met |
| weak_iiv_ka_near_boundary | geometric v1 | class or indeterminate floor | 0.8 | 0.55 | 0.2 | **not met** |
| weak_iiv_ka_near_boundary | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| weak_iiv_ka_near_boundary | geometric v1 | false certainty ceiling | 0.1 | 0.7 | 0.19 | **not met** |
| weak_iiv_ka_near_boundary | geometric v2 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| weak_iiv_ka_near_boundary | geometric v2 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| weak_iiv_ka_near_boundary | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| weak_iiv_ka_near_boundary | geometric v3 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| weak_iiv_ka_near_boundary | geometric v3 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| weak_iiv_ka_near_boundary | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| weak_iiv_ka_near_boundary | geometric v4 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| weak_iiv_ka_near_boundary | geometric v4 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| weak_iiv_ka_near_boundary | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| weak_iiv_ka_near_boundary | geometric v5 (main) | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| weak_iiv_ka_near_boundary | geometric v5 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| weak_iiv_ka_near_boundary | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| weak_iiv_ka_near_boundary | objective only | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| weak_iiv_ka_near_boundary | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| weak_iiv_ka_near_boundary | objective only | false certainty ceiling | 0.1 | 0.2 | 0.17 | **not met** |
| weak_iiv_ka_near_boundary | rank only | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| weak_iiv_ka_near_boundary | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| weak_iiv_ka_near_boundary | rank only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iiv_v_vs_proportional_sparse | geometric v1 | class or indeterminate floor at lowest information | 0.8 | 0.55 | 0.2 | **not met** |
| iiv_v_vs_proportional_sparse | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iiv_v_vs_proportional_sparse | geometric v1 | false certainty ceiling | 0.1 | 0.45 | 0.2 | **not met** |
| iiv_v_vs_proportional_sparse | geometric v1 | recovery floor at highest information | 0.5 | 0.25 | 0.18 | **not met** |
| iiv_v_vs_proportional_sparse | geometric v2 | class or indeterminate floor at lowest information | 0.8 | 1 | 0.081 | met |
| iiv_v_vs_proportional_sparse | geometric v2 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iiv_v_vs_proportional_sparse | geometric v2 | false certainty ceiling | 0.1 | 0.15 | 0.15 | **not met** |
| iiv_v_vs_proportional_sparse | geometric v2 | recovery floor at highest information | 0.5 | 0.25 | 0.18 | **not met** |
| iiv_v_vs_proportional_sparse | geometric v3 | class or indeterminate floor at lowest information | 0.8 | 1 | 0.081 | met |
| iiv_v_vs_proportional_sparse | geometric v3 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iiv_v_vs_proportional_sparse | geometric v3 | false certainty ceiling | 0.1 | 0.15 | 0.15 | **not met** |
| iiv_v_vs_proportional_sparse | geometric v3 | recovery floor at highest information | 0.5 | 0.35 | 0.19 | **not met** |
| iiv_v_vs_proportional_sparse | geometric v4 | class or indeterminate floor at lowest information | 0.8 | 1 | 0.081 | met |
| iiv_v_vs_proportional_sparse | geometric v4 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iiv_v_vs_proportional_sparse | geometric v4 | false certainty ceiling | 0.1 | 0.15 | 0.15 | **not met** |
| iiv_v_vs_proportional_sparse | geometric v4 | recovery floor at highest information | 0.5 | 0.9 | 0.14 | met |
| iiv_v_vs_proportional_sparse | geometric v5 (main) | class or indeterminate floor at lowest information | 0.8 | 1 | 0.081 | met |
| iiv_v_vs_proportional_sparse | geometric v5 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iiv_v_vs_proportional_sparse | geometric v5 (main) | false certainty ceiling | 0.1 | 0.15 | 0.15 | **not met** |
| iiv_v_vs_proportional_sparse | geometric v5 (main) | recovery floor at highest information | 0.5 | 0.9 | 0.14 | met |
| iiv_v_vs_proportional_sparse | objective only | class or indeterminate floor at lowest information | 0.8 | 1 | 0.081 | met |
| iiv_v_vs_proportional_sparse | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iiv_v_vs_proportional_sparse | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iiv_v_vs_proportional_sparse | objective only | recovery floor at highest information | 0.5 | 0.9 | 0.14 | met |
| iiv_v_vs_proportional_sparse | rank only | class or indeterminate floor at lowest information | 0.8 | 1 | 0.081 | met |
| iiv_v_vs_proportional_sparse | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| iiv_v_vs_proportional_sparse | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_v_vs_proportional_sparse | rank only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| deep_peripheral_extrapolation | geometric v1 | class or indeterminate floor | 0.8 | 0 | 0.081 | **not met** |
| deep_peripheral_extrapolation | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| deep_peripheral_extrapolation | geometric v1 | false certainty ceiling | 0.1 | 1 | 0.081 | **not met** |
| deep_peripheral_extrapolation | geometric v1 | intended use truth within retained envelope floor at highest information | 0.8 | 0 | 0.081 | **not met** |
| deep_peripheral_extrapolation | geometric v2 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| deep_peripheral_extrapolation | geometric v2 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| deep_peripheral_extrapolation | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| deep_peripheral_extrapolation | geometric v2 | intended use truth within retained envelope floor at highest information | 0.8 | 0 | 0.081 | **not met** |
| deep_peripheral_extrapolation | geometric v3 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| deep_peripheral_extrapolation | geometric v3 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| deep_peripheral_extrapolation | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| deep_peripheral_extrapolation | geometric v3 | intended use truth within retained envelope floor at highest information | 0.8 | 0 | 0.081 | **not met** |
| deep_peripheral_extrapolation | geometric v4 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| deep_peripheral_extrapolation | geometric v4 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| deep_peripheral_extrapolation | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| deep_peripheral_extrapolation | geometric v4 | intended use truth within retained envelope floor at highest information | 0.8 | 0 | 0.081 | **not met** |
| deep_peripheral_extrapolation | geometric v5 (main) | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| deep_peripheral_extrapolation | geometric v5 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| deep_peripheral_extrapolation | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| deep_peripheral_extrapolation | geometric v5 (main) | intended use truth within retained envelope floor at highest information | 0.8 | 0 | 0.081 | **not met** |
| deep_peripheral_extrapolation | objective only | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| deep_peripheral_extrapolation | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| deep_peripheral_extrapolation | objective only | false certainty ceiling | 0.1 | 0.15 | 0.15 | **not met** |
| deep_peripheral_extrapolation | objective only | intended use truth within retained envelope floor at highest information | 0.8 | 0.3 | 0.19 | **not met** |
| deep_peripheral_extrapolation | rank only | class or indeterminate floor | 0.8 | 0 | 0.081 | **not met** |
| deep_peripheral_extrapolation | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| deep_peripheral_extrapolation | rank only | false certainty ceiling | 0.1 | 1 | 0.081 | **not met** |
| deep_peripheral_extrapolation | rank only | intended use truth within retained envelope floor at highest information | 0.8 | 0 | 0.081 | **not met** |
| blq_censored_1cmt | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| blq_censored_1cmt | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v1 | false indeterminacy ceiling at highest information | 0.5 | 0.95 | 0.11 | **not met** |
| blq_censored_1cmt | geometric v1 | recovery floor at highest information | 0.6 | 0 | 0.081 | **not met** |
| blq_censored_1cmt | geometric v1 | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v1 | paired information indeterminacy does not rise | 1.11 | 0.95 | 0.11 | met |
| blq_censored_1cmt | geometric v2 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| blq_censored_1cmt | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v2 | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v2 | recovery floor at highest information | 0.6 | 1 | 0.081 | met |
| blq_censored_1cmt | geometric v2 | paired information recovery does not fall | 0.419 | 1 | 0.081 | met |
| blq_censored_1cmt | geometric v2 | paired information indeterminacy does not rise | 0.581 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v3 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| blq_censored_1cmt | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v3 | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v3 | recovery floor at highest information | 0.6 | 1 | 0.081 | met |
| blq_censored_1cmt | geometric v3 | paired information recovery does not fall | 0.419 | 1 | 0.081 | met |
| blq_censored_1cmt | geometric v3 | paired information indeterminacy does not rise | 0.581 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v4 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| blq_censored_1cmt | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v4 | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v4 | recovery floor at highest information | 0.6 | 1 | 0.081 | met |
| blq_censored_1cmt | geometric v4 | paired information recovery does not fall | 0.519 | 1 | 0.081 | met |
| blq_censored_1cmt | geometric v4 | paired information indeterminacy does not rise | 0.481 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v5 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| blq_censored_1cmt | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| blq_censored_1cmt | geometric v5 (main) | false indeterminacy ceiling at highest information | 0.5 | 0.1 | 0.14 | met |
| blq_censored_1cmt | geometric v5 (main) | recovery floor at highest information | 0.6 | 0.9 | 0.14 | met |
| blq_censored_1cmt | geometric v5 (main) | paired information recovery does not fall | 0.463 | 0.9 | 0.14 | met |
| blq_censored_1cmt | geometric v5 (main) | paired information indeterminacy does not rise | 0.537 | 0.1 | 0.14 | met |
| blq_censored_1cmt | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| blq_censored_1cmt | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| blq_censored_1cmt | objective only | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| blq_censored_1cmt | objective only | recovery floor at highest information | 0.6 | 0 | 0.081 | **not met** |
| blq_censored_1cmt | objective only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| blq_censored_1cmt | objective only | paired information indeterminacy does not rise | 0.181 | 0 | 0.081 | met |
| blq_censored_1cmt | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| blq_censored_1cmt | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| blq_censored_1cmt | rank only | false indeterminacy ceiling at highest information | 0.5 | 0 | 0.081 | met |
| blq_censored_1cmt | rank only | recovery floor at highest information | 0.6 | 0.85 | 0.15 | met |
| blq_censored_1cmt | rank only | paired information recovery does not fall | 0.446 | 0.85 | 0.15 | met |
| blq_censored_1cmt | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| covariate_wt_on_cl | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_wt_on_cl | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| covariate_wt_on_cl | geometric v1 | false indeterminacy ceiling at highest information | 0.7 | 0.6 | 0.2 | met |
| covariate_wt_on_cl | geometric v1 | recovery floor at highest information | 0.5 | 0.35 | 0.19 | **not met** |
| covariate_wt_on_cl | geometric v1 | paired information recovery does not fall | -0.193 | 0.35 | 0.19 | met |
| covariate_wt_on_cl | geometric v1 | paired information indeterminacy does not rise | 0.797 | 0.6 | 0.2 | met |
| covariate_wt_on_cl | geometric v2 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_wt_on_cl | geometric v2 | false certainty ceiling | 0.1 | 0.35 | 0.19 | **not met** |
| covariate_wt_on_cl | geometric v2 | false indeterminacy ceiling at highest information | 0.7 | 0.6 | 0.2 | met |
| covariate_wt_on_cl | geometric v2 | recovery floor at highest information | 0.5 | 0.35 | 0.19 | **not met** |
| covariate_wt_on_cl | geometric v2 | paired information recovery does not fall | -0.193 | 0.35 | 0.19 | met |
| covariate_wt_on_cl | geometric v2 | paired information indeterminacy does not rise | 0.847 | 0.6 | 0.2 | met |
| covariate_wt_on_cl | geometric v3 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_wt_on_cl | geometric v3 | false certainty ceiling | 0.1 | 0.1 | 0.14 | met |
| covariate_wt_on_cl | geometric v3 | false indeterminacy ceiling at highest information | 0.7 | 0.6 | 0.2 | met |
| covariate_wt_on_cl | geometric v3 | recovery floor at highest information | 0.5 | 0.35 | 0.19 | **not met** |
| covariate_wt_on_cl | geometric v3 | paired information recovery does not fall | -0.193 | 0.35 | 0.19 | met |
| covariate_wt_on_cl | geometric v3 | paired information indeterminacy does not rise | 0.797 | 0.6 | 0.2 | met |
| covariate_wt_on_cl | geometric v4 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_wt_on_cl | geometric v4 | false certainty ceiling | 0.1 | 0.15 | 0.15 | **not met** |
| covariate_wt_on_cl | geometric v4 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| covariate_wt_on_cl | geometric v4 | recovery floor at highest information | 0.5 | 0.95 | 0.11 | met |
| covariate_wt_on_cl | geometric v4 | paired information recovery does not fall | -0.0136 | 0.95 | 0.11 | met |
| covariate_wt_on_cl | geometric v4 | paired information indeterminacy does not rise | 0.531 | 0 | 0.081 | met |
| covariate_wt_on_cl | geometric v5 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_wt_on_cl | geometric v5 (main) | false certainty ceiling | 0.1 | 0.1 | 0.14 | met |
| covariate_wt_on_cl | geometric v5 (main) | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| covariate_wt_on_cl | geometric v5 (main) | recovery floor at highest information | 0.5 | 0.95 | 0.11 | met |
| covariate_wt_on_cl | geometric v5 (main) | paired information recovery does not fall | -0.0136 | 0.95 | 0.11 | met |
| covariate_wt_on_cl | geometric v5 (main) | paired information indeterminacy does not rise | 0.581 | 0 | 0.081 | met |
| covariate_wt_on_cl | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_wt_on_cl | objective only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| covariate_wt_on_cl | objective only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| covariate_wt_on_cl | objective only | recovery floor at highest information | 0.5 | 0.95 | 0.11 | met |
| covariate_wt_on_cl | objective only | paired information recovery does not fall | 0.186 | 0.95 | 0.11 | met |
| covariate_wt_on_cl | objective only | paired information indeterminacy does not rise | 0.131 | 0 | 0.081 | met |
| covariate_wt_on_cl | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_wt_on_cl | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| covariate_wt_on_cl | rank only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| covariate_wt_on_cl | rank only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| covariate_wt_on_cl | rank only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| covariate_wt_on_cl | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| covariate_weak_effect | geometric v1 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| covariate_weak_effect | geometric v1 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_weak_effect | geometric v1 | false certainty ceiling | 0.1 | 0.15 | 0.15 | **not met** |
| covariate_weak_effect | geometric v2 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| covariate_weak_effect | geometric v2 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_weak_effect | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| covariate_weak_effect | geometric v3 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| covariate_weak_effect | geometric v3 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_weak_effect | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| covariate_weak_effect | geometric v4 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| covariate_weak_effect | geometric v4 | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_weak_effect | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| covariate_weak_effect | geometric v5 (main) | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| covariate_weak_effect | geometric v5 (main) | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_weak_effect | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| covariate_weak_effect | objective only | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| covariate_weak_effect | objective only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_weak_effect | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| covariate_weak_effect | rank only | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| covariate_weak_effect | rank only | failure fraction ceiling | 0.2 | 0 | 0 | met |
| covariate_weak_effect | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_vs_peripheral_iv | geometric v1 | class or indeterminate floor | 0.8 | 0.7 | 0.19 | **not met** |
| recirculation_vs_peripheral_iv | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_vs_peripheral_iv | geometric v1 | false certainty ceiling | 0.1 | 0.3 | 0.19 | **not met** |
| recirculation_vs_peripheral_iv | geometric v2 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| recirculation_vs_peripheral_iv | geometric v2 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_vs_peripheral_iv | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_vs_peripheral_iv | geometric v3 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| recirculation_vs_peripheral_iv | geometric v3 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_vs_peripheral_iv | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_vs_peripheral_iv | geometric v4 | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| recirculation_vs_peripheral_iv | geometric v4 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_vs_peripheral_iv | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_vs_peripheral_iv | geometric v5 (main) | class or indeterminate floor | 0.8 | 1 | 0.081 | met |
| recirculation_vs_peripheral_iv | geometric v5 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_vs_peripheral_iv | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_vs_peripheral_iv | objective only | class or indeterminate floor | 0.8 | 0.95 | 0.11 | met |
| recirculation_vs_peripheral_iv | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_vs_peripheral_iv | objective only | false certainty ceiling | 0.1 | 0.2 | 0.17 | **not met** |
| recirculation_vs_peripheral_iv | rank only | class or indeterminate floor | 0.8 | 0.95 | 0.11 | met |
| recirculation_vs_peripheral_iv | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_vs_peripheral_iv | rank only | false certainty ceiling | 0.1 | 1 | 0.081 | **not met** |
| recirculation_negative_1cmt | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_negative_1cmt | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_negative_1cmt | geometric v1 | negative candidate preferred ceiling | 0.05 | 0 | 0.081 | met |
| recirculation_negative_1cmt | geometric v2 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_negative_1cmt | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_negative_1cmt | geometric v2 | negative candidate preferred ceiling | 0.05 | 0 | 0.081 | met |
| recirculation_negative_1cmt | geometric v3 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_negative_1cmt | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_negative_1cmt | geometric v3 | negative candidate preferred ceiling | 0.05 | 0 | 0.081 | met |
| recirculation_negative_1cmt | geometric v4 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_negative_1cmt | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_negative_1cmt | geometric v4 | negative candidate preferred ceiling | 0.05 | 0 | 0.081 | met |
| recirculation_negative_1cmt | geometric v5 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_negative_1cmt | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_negative_1cmt | geometric v5 (main) | negative candidate preferred ceiling | 0.05 | 0 | 0.081 | met |
| recirculation_negative_1cmt | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_negative_1cmt | objective only | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| recirculation_negative_1cmt | objective only | negative candidate preferred ceiling | 0.05 | 0.05 | 0.11 | met |
| recirculation_negative_1cmt | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| recirculation_negative_1cmt | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| recirculation_negative_1cmt | rank only | negative candidate preferred ceiling | 0.05 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_lumped | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v1 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v1 | recovery floor at highest information | 0.5 | 0.95 | 0.11 | met |
| iov_cl_lumped | geometric v1 | paired information recovery does not fall | 0.136 | 0.95 | 0.11 | met |
| iov_cl_lumped | geometric v1 | paired information indeterminacy does not rise | 0.281 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v2 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_lumped | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v2 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v2 | recovery floor at highest information | 0.5 | 0.95 | 0.11 | met |
| iov_cl_lumped | geometric v2 | paired information recovery does not fall | 0.136 | 0.95 | 0.11 | met |
| iov_cl_lumped | geometric v2 | paired information indeterminacy does not rise | 0.281 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v3 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_lumped | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v3 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v3 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iov_cl_lumped | geometric v3 | paired information recovery does not fall | 0.719 | 1 | 0.081 | met |
| iov_cl_lumped | geometric v3 | paired information indeterminacy does not rise | 0.281 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v4 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_lumped | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v4 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v4 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iov_cl_lumped | geometric v4 | paired information recovery does not fall | 0.719 | 1 | 0.081 | met |
| iov_cl_lumped | geometric v4 | paired information indeterminacy does not rise | 0.281 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v5 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_lumped | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v5 (main) | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_lumped | geometric v5 (main) | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iov_cl_lumped | geometric v5 (main) | paired information recovery does not fall | 0.719 | 1 | 0.081 | met |
| iov_cl_lumped | geometric v5 (main) | paired information indeterminacy does not rise | 0.281 | 0 | 0.081 | met |
| iov_cl_lumped | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_lumped | objective only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_lumped | objective only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_lumped | objective only | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iov_cl_lumped | objective only | paired information recovery does not fall | 0.869 | 1 | 0.081 | met |
| iov_cl_lumped | objective only | paired information indeterminacy does not rise | 0.131 | 0 | 0.081 | met |
| iov_cl_lumped | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_lumped | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_lumped | rank only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_lumped | rank only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| iov_cl_lumped | rank only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iov_cl_lumped | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_occasion | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v1 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v1 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iov_cl_occasion | geometric v1 | paired information recovery does not fall | 0.169 | 1 | 0.081 | met |
| iov_cl_occasion | geometric v1 | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v2 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_occasion | geometric v2 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v2 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v2 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iov_cl_occasion | geometric v2 | paired information recovery does not fall | 0.169 | 1 | 0.081 | met |
| iov_cl_occasion | geometric v2 | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v3 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_occasion | geometric v3 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v3 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v3 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iov_cl_occasion | geometric v3 | paired information recovery does not fall | 0.919 | 1 | 0.081 | met |
| iov_cl_occasion | geometric v3 | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v4 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_occasion | geometric v4 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v4 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v4 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iov_cl_occasion | geometric v4 | paired information recovery does not fall | 0.919 | 1 | 0.081 | met |
| iov_cl_occasion | geometric v4 | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v5 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_occasion | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v5 (main) | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_occasion | geometric v5 (main) | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iov_cl_occasion | geometric v5 (main) | paired information recovery does not fall | 0.919 | 1 | 0.081 | met |
| iov_cl_occasion | geometric v5 (main) | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iov_cl_occasion | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_occasion | objective only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_occasion | objective only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_occasion | objective only | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iov_cl_occasion | objective only | paired information recovery does not fall | 0.919 | 1 | 0.081 | met |
| iov_cl_occasion | objective only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iov_cl_occasion | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iov_cl_occasion | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iov_cl_occasion | rank only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iov_cl_occasion | rank only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| iov_cl_occasion | rank only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iov_cl_occasion | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v1 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_vs_iov_sparse | geometric v1 | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v1 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v1 | recovery floor at highest information | 0.5 | 0.55 | 0.2 | met |
| iiv_vs_iov_sparse | geometric v1 | paired information recovery does not fall | -0.15 | 0.55 | 0.2 | met |
| iiv_vs_iov_sparse | geometric v1 | paired information indeterminacy does not rise | 0.431 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v2 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_vs_iov_sparse | geometric v2 | false certainty ceiling | 0.1 | 0.1 | 0.14 | met |
| iiv_vs_iov_sparse | geometric v2 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v2 | recovery floor at highest information | 0.5 | 0.55 | 0.2 | met |
| iiv_vs_iov_sparse | geometric v2 | paired information recovery does not fall | -0.15 | 0.55 | 0.2 | met |
| iiv_vs_iov_sparse | geometric v2 | paired information indeterminacy does not rise | 0.381 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v3 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_vs_iov_sparse | geometric v3 | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iiv_vs_iov_sparse | geometric v3 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v3 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v3 | paired information recovery does not fall | 0.269 | 1 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v3 | paired information indeterminacy does not rise | 0.531 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v4 | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_vs_iov_sparse | geometric v4 | false certainty ceiling | 0.1 | 0.05 | 0.11 | met |
| iiv_vs_iov_sparse | geometric v4 | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v4 | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v4 | paired information recovery does not fall | 0.619 | 1 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v4 | paired information indeterminacy does not rise | 0.181 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v5 (main) | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_vs_iov_sparse | geometric v5 (main) | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v5 (main) | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v5 (main) | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v5 (main) | paired information recovery does not fall | 0.619 | 1 | 0.081 | met |
| iiv_vs_iov_sparse | geometric v5 (main) | paired information indeterminacy does not rise | 0.231 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | objective only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_vs_iov_sparse | objective only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | objective only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | objective only | recovery floor at highest information | 0.5 | 1 | 0.081 | met |
| iiv_vs_iov_sparse | objective only | paired information recovery does not fall | 0.819 | 1 | 0.081 | met |
| iiv_vs_iov_sparse | objective only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | rank only | failure fraction ceiling | 0.3 | 0 | 0 | met |
| iiv_vs_iov_sparse | rank only | false certainty ceiling | 0.1 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | rank only | false indeterminacy ceiling at highest information | 0.7 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | rank only | recovery floor at highest information | 0.5 | 0 | 0.081 | **not met** |
| iiv_vs_iov_sparse | rank only | paired information recovery does not fall | -0.0806 | 0 | 0.081 | met |
| iiv_vs_iov_sparse | rank only | paired information indeterminacy does not rise | 0.0806 | 0 | 0.081 | met |
<!-- limits:end -->

## The design checks behind the declared classes

Each ambiguous scenario's equivalence class is the generator's declaration, independent of the
policy. Since the fifth amendment the declaration follows a design check recorded before the
scenario ran (`just population-screening-design-check`, `PROTOCOL.md` "Amendments"): the deep
peripheral's class where the design's own pre-fit assessment finds the Q/VP direction null or
weak, a variance class at the information levels where the joint standard error of the effect's
log standard deviation at the truth is at least 0.3. The last column holds the declaration to the
rule.

<!-- design_check:start -->
Design-check report at `3d9e7302`; a variance class is declared where the joint standard error of the effect's log standard deviation is at least 0.3, a covariate class where the joint standard error of the coefficient is at least half the true coefficient, a structural class at every level.

| Scenario | Subjects x samples | Rule | Effect | Fixed-effect FIM state | Smallest relative eigenvalue | Omega block: SE of log SD | Joint observed Hessian: SE of log SD | Joint observed Hessian: SE of the coefficient | Censored records | Class declared | Follows the rule |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| absorption_truth_transit | 12 x 3 | none | — | locally identified at tested points | 0.0052 | — | — | — | — | no | yes |
| absorption_truth_transit | 12 x 6 | none | — | locally identified at tested points | 0.071 | — | — | — | — | no | yes |
| absorption_truth_transit | 24 x 3 | none | — | locally identified at tested points | 0.0052 | — | — | — | — | no | yes |
| absorption_truth_transit | 24 x 6 | none | — | locally identified at tested points | 0.071 | — | — | — | — | no | yes |
| absorption_truth_transit | 48 x 6 | none | — | locally identified at tested points | 0.071 | — | — | — | — | no | yes |
| weak_iiv_ka_near_boundary | 12 x 3 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.0015 | 5.2 | 0.83 | — | — | yes | yes |
| weak_iiv_ka_near_boundary | 12 x 6 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.028 | 0.95 | 0.76 | — | — | yes | yes |
| weak_iiv_ka_near_boundary | 24 x 3 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.0015 | 3.1 | 1.1 | — | — | yes | yes |
| weak_iiv_ka_near_boundary | 24 x 6 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.028 | 0.65 | 0.67 | — | — | yes | yes |
| weak_iiv_ka_near_boundary | 48 x 6 | variance log sd se | `ETA_KA` | locally identified at tested points | 0.028 | 0.45 | 0.44 | — | — | yes | yes |
| iiv_v_vs_proportional_sparse | 12 x 3 | variance log sd se | `ETA_V` | locally identified at tested points | 0.016 | 0.38 | 0.46 | — | — | yes | yes |
| iiv_v_vs_proportional_sparse | 12 x 6 | variance log sd se | `ETA_V` | locally identified at tested points | 0.015 | 0.31 | 0.37 | — | — | yes | yes |
| iiv_v_vs_proportional_sparse | 24 x 3 | variance log sd se | `ETA_V` | locally identified at tested points | 0.016 | 0.27 | 0.32 | — | — | yes | yes |
| iiv_v_vs_proportional_sparse | 24 x 6 | variance log sd se | `ETA_V` | locally identified at tested points | 0.015 | 0.22 | 0.24 | — | — | no | yes |
| iiv_v_vs_proportional_sparse | 48 x 6 | variance log sd se | `ETA_V` | locally identified at tested points | 0.015 | 0.16 | 0.16 | — | — | no | yes |
| deep_peripheral_extrapolation | 12 x 3 | fixed effect direction | — | locally unidentifiable under design | 2.5e-19 | — | — | — | — | yes | yes |
| deep_peripheral_extrapolation | 12 x 6 | fixed effect direction | — | weakly informed under design | 1.6e-09 | — | — | — | — | yes | yes |
| deep_peripheral_extrapolation | 24 x 3 | fixed effect direction | — | locally unidentifiable under design | 3.8e-19 | — | — | — | — | yes | yes |
| deep_peripheral_extrapolation | 24 x 6 | fixed effect direction | — | weakly informed under design | 1.6e-09 | — | — | — | — | yes | yes |
| deep_peripheral_extrapolation | 48 x 6 | fixed effect direction | — | weakly informed under design | 1.6e-09 | — | — | — | — | yes | yes |
| blq_censored_1cmt | 12 x 3 | none | — | indeterminate | 0.17 | — | — | — | 25% | no | yes |
| blq_censored_1cmt | 12 x 6 | none | — | indeterminate | 0.12 | — | — | — | 22% | no | yes |
| blq_censored_1cmt | 24 x 3 | none | — | indeterminate | 0.17 | — | — | — | 24% | no | yes |
| blq_censored_1cmt | 24 x 6 | none | — | indeterminate | 0.12 | — | — | — | 19% | no | yes |
| blq_censored_1cmt | 48 x 6 | none | — | indeterminate | 0.12 | — | — | — | 20% | no | yes |
| covariate_wt_on_cl | 12 x 3 | coefficient se | — | locally identified at tested points | 0.033 | — | — | 0.25 | — | no | yes |
| covariate_wt_on_cl | 12 x 6 | coefficient se | — | locally identified at tested points | 0.04 | — | — | 0.47 | — | yes | yes |
| covariate_wt_on_cl | 24 x 3 | coefficient se | — | locally identified at tested points | 0.043 | — | — | 0.27 | — | no | yes |
| covariate_wt_on_cl | 24 x 6 | coefficient se | — | locally identified at tested points | 0.052 | — | — | 0.26 | — | no | yes |
| covariate_wt_on_cl | 48 x 6 | coefficient se | — | locally identified at tested points | 0.053 | — | — | 0.18 | — | no | yes |
| covariate_weak_effect | 12 x 3 | coefficient se | — | locally identified at tested points | 0.033 | — | — | 0.46 | — | yes | yes |
| covariate_weak_effect | 12 x 6 | coefficient se | — | locally identified at tested points | 0.037 | — | — | 0.46 | — | yes | yes |
| covariate_weak_effect | 24 x 3 | coefficient se | — | locally identified at tested points | 0.045 | — | — | 0.26 | — | yes | yes |
| covariate_weak_effect | 24 x 6 | coefficient se | — | locally identified at tested points | 0.05 | — | — | 0.25 | — | yes | yes |
| covariate_weak_effect | 48 x 6 | coefficient se | — | locally identified at tested points | 0.052 | — | — | 0.17 | — | yes | yes |
| recirculation_vs_peripheral_iv | 12 x 3 | structural | — | locally unidentifiable under design | -3.9e-19 | — | — | — | — | yes | yes |
| recirculation_vs_peripheral_iv | 12 x 6 | structural | — | locally identified at tested points | 0.00045 | — | — | — | — | yes | yes |
| recirculation_vs_peripheral_iv | 24 x 3 | structural | — | locally unidentifiable under design | 3.5e-19 | — | — | — | — | yes | yes |
| recirculation_vs_peripheral_iv | 24 x 6 | structural | — | locally identified at tested points | 0.00045 | — | — | — | — | yes | yes |
| recirculation_vs_peripheral_iv | 48 x 6 | structural | — | locally identified at tested points | 0.00045 | — | — | — | — | yes | yes |
| recirculation_negative_1cmt | 12 x 3 | none | — | locally identified at tested points | 0.17 | — | — | — | — | no | yes |
| recirculation_negative_1cmt | 12 x 6 | none | — | locally identified at tested points | 0.12 | — | — | — | — | no | yes |
| recirculation_negative_1cmt | 24 x 3 | none | — | locally identified at tested points | 0.17 | — | — | — | — | no | yes |
| recirculation_negative_1cmt | 24 x 6 | none | — | locally identified at tested points | 0.12 | — | — | — | — | no | yes |
| recirculation_negative_1cmt | 48 x 6 | none | — | locally identified at tested points | 0.12 | — | — | — | — | no | yes |
| iov_cl_lumped | 12 x 3 | none | — | locally identified at tested points | 0.16 | — | — | — | — | no | yes |
| iov_cl_lumped | 12 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iov_cl_lumped | 24 x 3 | none | — | locally identified at tested points | 0.16 | — | — | — | — | no | yes |
| iov_cl_lumped | 24 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iov_cl_lumped | 48 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iov_cl_occasion | 12 x 3 | none | — | locally identified at tested points | 0.16 | — | — | — | — | no | yes |
| iov_cl_occasion | 12 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iov_cl_occasion | 24 x 3 | none | — | locally identified at tested points | 0.16 | — | — | — | — | no | yes |
| iov_cl_occasion | 24 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iov_cl_occasion | 48 x 6 | none | — | locally identified at tested points | 0.11 | — | — | — | — | no | yes |
| iiv_vs_iov_sparse | 12 x 3 | variance log sd se | `CL_IOV_OCC1` | locally identified at tested points | 0.16 | 0.23 | 0.28 | — | — | no | yes |
| iiv_vs_iov_sparse | 12 x 6 | variance log sd se | `CL_IOV_OCC1` | locally identified at tested points | 0.11 | 0.17 | 0.19 | — | — | no | yes |
| iiv_vs_iov_sparse | 24 x 3 | variance log sd se | `CL_IOV_OCC1` | locally identified at tested points | 0.16 | 0.16 | 0.17 | — | — | no | yes |
| iiv_vs_iov_sparse | 24 x 6 | variance log sd se | `CL_IOV_OCC1` | locally identified at tested points | 0.11 | 0.12 | 0.12 | — | — | no | yes |
| iiv_vs_iov_sparse | 48 x 6 | variance log sd se | `CL_IOV_OCC1` | locally identified at tested points | 0.11 | 0.085 | 0.093 | — | — | no | yes |
<!-- design_check:end -->

## Denominators and failures

<!-- counts:start -->
| Scenario | Subjects x samples | Planned | Generated | Evaluable | Failed | Truth fitted | Truth converged | Truth uncertainty qualified | Mean arms moving | Failures by class |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| iv_truth_1cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 40% (8/20, ±20) | 0.1 | — |
| iv_truth_1cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.1 | uncertainty_estimation 1 |
| iv_truth_1cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 0.25 | — |
| iv_truth_1cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.05 | — |
| iv_truth_1cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.05 | — |
| iv_truth_2cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0.65 | — |
| iv_truth_2cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 60% (12/20, ±20) | 0.1 | — |
| iv_truth_2cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0.85 | — |
| iv_truth_2cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 65% (13/20, ±19) | 0.2 | — |
| iv_truth_2cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 65% (13/20, ±19) | 0.15 | — |
| residual_truth_proportional | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 95% (19/20, ±11) | 0.15 | — |
| residual_truth_proportional | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.2 | — |
| residual_truth_proportional | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 90% (18/20, ±14) | 0.55 | — |
| residual_truth_proportional | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.2 | — |
| residual_truth_proportional | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.2 | — |
| iiv_truth_no_ka | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 50% (10/20, ±20) | 0.15 | — |
| iiv_truth_no_ka | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.55 | — |
| iiv_truth_no_ka | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 0 | — |
| iiv_truth_no_ka | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.5 | — |
| iiv_truth_no_ka | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.2 | — |
| tiny_peripheral_sparse | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 90% (18/20, ±14) | 0% (0/20, ±8) | 0.4 | uncertainty_estimation 1 |
| tiny_peripheral_sparse | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 25% (5/20, ±18) | 0.9 | — |
| tiny_peripheral_sparse | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0.7 | — |
| tiny_peripheral_sparse | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 40% (8/20, ±20) | 1 | uncertainty_estimation 1 |
| tiny_peripheral_sparse | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 35% (7/20, ±19) | 1 | — |
| negative_3cmt_on_1cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 55% (11/20, ±20) | 0.15 | boundary_identifiability 1, uncertainty_estimation 1 |
| negative_3cmt_on_1cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.1 | boundary_identifiability 1, predictive_simulation 4, uncertainty_estimation 1 |
| negative_3cmt_on_1cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 85% (17/20, ±15) | 0.1 | — |
| negative_3cmt_on_1cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.25 | boundary_identifiability 3, predictive_simulation 2, uncertainty_estimation 5 |
| negative_3cmt_on_1cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.05 | predictive_simulation 2 |
| absorption_truth_transit | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 20% (4/20, ±17) | 0% (0/20, ±8) | 0 | boundary_identifiability 2, predictive_simulation 2, uncertainty_estimation 3 |
| absorption_truth_transit | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 90% (18/20, ±14) | 0 | — |
| absorption_truth_transit | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0 | uncertainty_estimation 2 |
| absorption_truth_transit | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | uncertainty_estimation 1 |
| absorption_truth_transit | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| weak_iiv_ka_near_boundary | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 80% (16/20, ±17) | 0% (0/20, ±8) | 0.6 | predictive_simulation 2 |
| weak_iiv_ka_near_boundary | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 35% (7/20, ±19) | 0.65 | — |
| weak_iiv_ka_near_boundary | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 90% (18/20, ±14) | 0% (0/20, ±8) | 0.7 | — |
| weak_iiv_ka_near_boundary | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 60% (12/20, ±20) | 0.4 | — |
| weak_iiv_ka_near_boundary | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 55% (11/20, ±20) | 0.45 | — |
| iiv_v_vs_proportional_sparse | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 55% (11/20, ±20) | 0.45 | — |
| iiv_v_vs_proportional_sparse | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 70% (14/20, ±19) | 0.3 | — |
| iiv_v_vs_proportional_sparse | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 70% (14/20, ±19) | 0.3 | — |
| iiv_v_vs_proportional_sparse | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 85% (17/20, ±15) | 0.3 | — |
| iiv_v_vs_proportional_sparse | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 95% (19/20, ±11) | 0.2 | — |
| deep_peripheral_extrapolation | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0.15 | uncertainty_estimation 1 |
| deep_peripheral_extrapolation | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 15% (3/20, ±15) | 1 | uncertainty_estimation 1 |
| deep_peripheral_extrapolation | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0.55 | — |
| deep_peripheral_extrapolation | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 40% (8/20, ±20) | 1 | — |
| deep_peripheral_extrapolation | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 55% (11/20, ±20) | 1 | — |
| blq_censored_1cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 90% (18/20, ±14) | 65% (13/20, ±19) | 0.05 | predictive_simulation 4 |
| blq_censored_1cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.35 | uncertainty_estimation 1 |
| blq_censored_1cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 80% (16/20, ±17) | 0.3 | — |
| blq_censored_1cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.3 | uncertainty_estimation 1 |
| blq_censored_1cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.3 | — |
| covariate_wt_on_cl | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 55% (11/20, ±20) | 0.6 | uncertainty_estimation 1 |
| covariate_wt_on_cl | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| covariate_wt_on_cl | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 0.25 | — |
| covariate_wt_on_cl | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| covariate_wt_on_cl | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| covariate_weak_effect | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 65% (13/20, ±19) | 0.15 | — |
| covariate_weak_effect | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| covariate_weak_effect | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 70% (14/20, ±19) | 0 | — |
| covariate_weak_effect | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| covariate_weak_effect | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| recirculation_vs_peripheral_iv | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 0% (0/20, ±8) | 0 | uncertainty_estimation 1 |
| recirculation_vs_peripheral_iv | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 0.35 | — |
| recirculation_vs_peripheral_iv | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0 | — |
| recirculation_vs_peripheral_iv | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 70% (14/20, ±19) | 0.3 | — |
| recirculation_vs_peripheral_iv | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 95% (19/20, ±11) | 0.65 | — |
| recirculation_negative_1cmt | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 45% (9/20, ±20) | 0.2 | predictive_simulation 24, uncertainty_estimation 1 |
| recirculation_negative_1cmt | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 95% (19/20, ±11) | 0.45 | predictive_simulation 16 |
| recirculation_negative_1cmt | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 90% (18/20, ±14) | 60% (12/20, ±20) | 0.35 | boundary_identifiability 1, predictive_simulation 34, uncertainty_estimation 1 |
| recirculation_negative_1cmt | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.4 | predictive_simulation 47 |
| recirculation_negative_1cmt | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0.65 | predictive_simulation 39 |
| iov_cl_lumped | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 95% (19/20, ±11) | 80% (16/20, ±17) | 0.2 | — |
| iov_cl_lumped | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| iov_cl_lumped | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| iov_cl_lumped | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| iov_cl_lumped | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| iov_cl_occasion | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | compile_rejection 20 |
| iov_cl_occasion | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | compile_rejection 20 |
| iov_cl_occasion | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | compile_rejection 20 |
| iov_cl_occasion | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | compile_rejection 20 |
| iov_cl_occasion | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | compile_rejection 20 |
| iiv_vs_iov_sparse | 12 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 90% (18/20, ±14) | 0.2 | — |
| iiv_vs_iov_sparse | 12 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 95% (19/20, ±11) | 0.05 | — |
| iiv_vs_iov_sparse | 24 x 3 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| iiv_vs_iov_sparse | 24 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
| iiv_vs_iov_sparse | 48 x 6 | 20 | 20 | 20 | 0 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | 0 | — |
<!-- counts:end -->

The arms that moved each geometric version's decision, by the arm's declared kind, and the
subject-fold arms in which some fitted candidate's training refit did not converge within the
budget:

<!-- arms:start -->
| Scenario | Subjects x samples | Policy | Fold arms | Fold arms with an unconverged refit | Moved: multistart | Moved: subject fold | Moved: residual stratum | Moved: leave one proposal out | Moved: time window thinning | Reported, not counted: unconverged refit | Reported, not counted: leader absent |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | geometric v1 | 40 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 0 |
| iv_truth_1cmt | 12 x 3 | geometric v2 | 40 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 6 |
| iv_truth_1cmt | 12 x 3 | geometric v3 | 40 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 6 |
| iv_truth_1cmt | 12 x 3 | geometric v4 | 40 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 6 |
| iv_truth_1cmt | 12 x 3 | geometric v5 (main) | 40 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 6 |
| iv_truth_1cmt | 12 x 6 | geometric v1 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| iv_truth_1cmt | 12 x 6 | geometric v2 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 18 |
| iv_truth_1cmt | 12 x 6 | geometric v3 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 18 |
| iv_truth_1cmt | 12 x 6 | geometric v4 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 18 |
| iv_truth_1cmt | 12 x 6 | geometric v5 (main) | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 18 |
| iv_truth_1cmt | 24 x 3 | geometric v1 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| iv_truth_1cmt | 24 x 3 | geometric v2 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 10 |
| iv_truth_1cmt | 24 x 3 | geometric v3 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 10 |
| iv_truth_1cmt | 24 x 3 | geometric v4 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 10 |
| iv_truth_1cmt | 24 x 3 | geometric v5 (main) | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 10 |
| iv_truth_1cmt | 24 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| iv_truth_1cmt | 24 x 6 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 19 |
| iv_truth_1cmt | 24 x 6 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 19 |
| iv_truth_1cmt | 24 x 6 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 19 |
| iv_truth_1cmt | 24 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 19 |
| iv_truth_1cmt | 48 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| iv_truth_1cmt | 48 x 6 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iv_truth_1cmt | 48 x 6 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iv_truth_1cmt | 48 x 6 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iv_truth_1cmt | 48 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 19 |
| iv_truth_2cmt | 12 x 3 | geometric v1 | 40 | 6 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| iv_truth_2cmt | 12 x 3 | geometric v2 | 40 | 6 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| iv_truth_2cmt | 12 x 3 | geometric v3 | 40 | 6 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| iv_truth_2cmt | 12 x 3 | geometric v4 | 40 | 6 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| iv_truth_2cmt | 12 x 3 | geometric v5 (main) | 40 | 6 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| iv_truth_2cmt | 12 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 10 |
| iv_truth_2cmt | 12 x 6 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 10 |
| iv_truth_2cmt | 12 x 6 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 10 |
| iv_truth_2cmt | 12 x 6 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 10 |
| iv_truth_2cmt | 12 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 10 |
| iv_truth_2cmt | 24 x 3 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| iv_truth_2cmt | 24 x 3 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| iv_truth_2cmt | 24 x 3 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| iv_truth_2cmt | 24 x 3 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| iv_truth_2cmt | 24 x 3 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| iv_truth_2cmt | 24 x 6 | geometric v1 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 10 |
| iv_truth_2cmt | 24 x 6 | geometric v2 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 10 |
| iv_truth_2cmt | 24 x 6 | geometric v3 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 10 |
| iv_truth_2cmt | 24 x 6 | geometric v4 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 10 |
| iv_truth_2cmt | 24 x 6 | geometric v5 (main) | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 10 |
| iv_truth_2cmt | 48 x 6 | geometric v1 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 13 |
| iv_truth_2cmt | 48 x 6 | geometric v2 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 13 |
| iv_truth_2cmt | 48 x 6 | geometric v3 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 13 |
| iv_truth_2cmt | 48 x 6 | geometric v4 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 13 |
| iv_truth_2cmt | 48 x 6 | geometric v5 (main) | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 13 |
| residual_truth_proportional | 12 x 3 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 9 |
| residual_truth_proportional | 12 x 3 | geometric v2 | 40 | 1 | 0 | 2 | 0 | 0 | 0 | 1 | 18 |
| residual_truth_proportional | 12 x 3 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 18 |
| residual_truth_proportional | 12 x 3 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 18 |
| residual_truth_proportional | 12 x 3 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 18 |
| residual_truth_proportional | 12 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| residual_truth_proportional | 12 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| residual_truth_proportional | 12 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| residual_truth_proportional | 12 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| residual_truth_proportional | 12 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| residual_truth_proportional | 24 x 3 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 |
| residual_truth_proportional | 24 x 3 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 |
| residual_truth_proportional | 24 x 3 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 |
| residual_truth_proportional | 24 x 3 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 |
| residual_truth_proportional | 24 x 3 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 |
| residual_truth_proportional | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |
| residual_truth_proportional | 24 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| residual_truth_proportional | 24 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| residual_truth_proportional | 24 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| residual_truth_proportional | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| residual_truth_proportional | 48 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 4 |
| residual_truth_proportional | 48 x 6 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 18 |
| residual_truth_proportional | 48 x 6 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 18 |
| residual_truth_proportional | 48 x 6 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 18 |
| residual_truth_proportional | 48 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 18 |
| iiv_truth_no_ka | 12 x 3 | geometric v1 | 40 | 10 | 0 | 0 | 0 | 0 | 0 | 10 | 0 |
| iiv_truth_no_ka | 12 x 3 | geometric v2 | 40 | 10 | 0 | 4 | 0 | 0 | 0 | 10 | 9 |
| iiv_truth_no_ka | 12 x 3 | geometric v3 | 40 | 10 | 0 | 4 | 0 | 0 | 0 | 10 | 9 |
| iiv_truth_no_ka | 12 x 3 | geometric v4 | 40 | 10 | 0 | 1 | 0 | 0 | 0 | 10 | 9 |
| iiv_truth_no_ka | 12 x 3 | geometric v5 (main) | 40 | 10 | 0 | 1 | 0 | 0 | 0 | 10 | 8 |
| iiv_truth_no_ka | 12 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iiv_truth_no_ka | 12 x 6 | geometric v2 | 40 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 19 |
| iiv_truth_no_ka | 12 x 6 | geometric v3 | 40 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 19 |
| iiv_truth_no_ka | 12 x 6 | geometric v4 | 40 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 19 |
| iiv_truth_no_ka | 12 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 |
| iiv_truth_no_ka | 24 x 3 | geometric v1 | 40 | 7 | 0 | 1 | 0 | 0 | 0 | 7 | 1 |
| iiv_truth_no_ka | 24 x 3 | geometric v2 | 40 | 7 | 0 | 1 | 0 | 0 | 0 | 7 | 15 |
| iiv_truth_no_ka | 24 x 3 | geometric v3 | 40 | 7 | 0 | 1 | 0 | 0 | 0 | 7 | 15 |
| iiv_truth_no_ka | 24 x 3 | geometric v4 | 40 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 15 |
| iiv_truth_no_ka | 24 x 3 | geometric v5 (main) | 40 | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 15 |
| iiv_truth_no_ka | 24 x 6 | geometric v1 | 40 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 2 |
| iiv_truth_no_ka | 24 x 6 | geometric v2 | 40 | 0 | 1 | 5 | 0 | 0 | 0 | 0 | 20 |
| iiv_truth_no_ka | 24 x 6 | geometric v3 | 40 | 0 | 1 | 7 | 0 | 0 | 0 | 0 | 20 |
| iiv_truth_no_ka | 24 x 6 | geometric v4 | 40 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 20 |
| iiv_truth_no_ka | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 17 |
| iiv_truth_no_ka | 48 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| iiv_truth_no_ka | 48 x 6 | geometric v2 | 40 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 19 |
| iiv_truth_no_ka | 48 x 6 | geometric v3 | 40 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 19 |
| iiv_truth_no_ka | 48 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| iiv_truth_no_ka | 48 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| tiny_peripheral_sparse | 12 x 3 | geometric v1 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 16 |
| tiny_peripheral_sparse | 12 x 3 | geometric v2 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| tiny_peripheral_sparse | 12 x 3 | geometric v3 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| tiny_peripheral_sparse | 12 x 3 | geometric v4 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| tiny_peripheral_sparse | 12 x 3 | geometric v5 (main) | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| tiny_peripheral_sparse | 12 x 6 | geometric v1 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 38 |
| tiny_peripheral_sparse | 12 x 6 | geometric v2 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 2 |
| tiny_peripheral_sparse | 12 x 6 | geometric v3 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 2 |
| tiny_peripheral_sparse | 12 x 6 | geometric v4 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 2 |
| tiny_peripheral_sparse | 12 x 6 | geometric v5 (main) | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 2 |
| tiny_peripheral_sparse | 24 x 3 | geometric v1 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 28 |
| tiny_peripheral_sparse | 24 x 3 | geometric v2 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| tiny_peripheral_sparse | 24 x 3 | geometric v3 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| tiny_peripheral_sparse | 24 x 3 | geometric v4 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| tiny_peripheral_sparse | 24 x 3 | geometric v5 (main) | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| tiny_peripheral_sparse | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| tiny_peripheral_sparse | 24 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tiny_peripheral_sparse | 24 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tiny_peripheral_sparse | 24 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tiny_peripheral_sparse | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tiny_peripheral_sparse | 48 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 40 |
| tiny_peripheral_sparse | 48 x 6 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| tiny_peripheral_sparse | 48 x 6 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| tiny_peripheral_sparse | 48 x 6 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| tiny_peripheral_sparse | 48 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v1 | 40 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 0 |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v2 | 40 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 7 |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v3 | 40 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 7 |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v4 | 40 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 7 |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v5 (main) | 40 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 7 |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v1 | 40 | 9 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v2 | 40 | 9 | 0 | 0 | 0 | 0 | 0 | 9 | 19 |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v3 | 40 | 9 | 0 | 0 | 0 | 0 | 0 | 9 | 19 |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v4 | 40 | 9 | 0 | 0 | 0 | 0 | 0 | 9 | 19 |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v5 (main) | 40 | 9 | 0 | 0 | 0 | 0 | 0 | 9 | 18 |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v1 | 40 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 0 |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v2 | 40 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 11 |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v3 | 40 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 11 |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v4 | 40 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 11 |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v5 (main) | 40 | 11 | 0 | 0 | 0 | 0 | 0 | 11 | 11 |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v1 | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v2 | 40 | 5 | 1 | 5 | 0 | 0 | 0 | 5 | 16 |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v3 | 40 | 5 | 1 | 5 | 0 | 0 | 0 | 5 | 16 |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v4 | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 16 |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v5 (main) | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 15 |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v1 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v2 | 40 | 2 | 0 | 1 | 0 | 0 | 0 | 2 | 19 |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v3 | 40 | 2 | 0 | 1 | 0 | 0 | 0 | 2 | 19 |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v4 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 19 |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v5 (main) | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 19 |
| absorption_truth_transit | 12 x 3 | geometric v1 | 40 | 39 | 0 | 0 | 0 | 0 | 0 | 39 | 0 |
| absorption_truth_transit | 12 x 3 | geometric v2 | 40 | 39 | 0 | 0 | 0 | 0 | 0 | 39 | 0 |
| absorption_truth_transit | 12 x 3 | geometric v3 | 40 | 39 | 0 | 0 | 0 | 0 | 0 | 39 | 0 |
| absorption_truth_transit | 12 x 3 | geometric v4 | 40 | 39 | 0 | 0 | 0 | 0 | 0 | 39 | 0 |
| absorption_truth_transit | 12 x 3 | geometric v5 (main) | 40 | 39 | 0 | 0 | 0 | 0 | 0 | 39 | 0 |
| absorption_truth_transit | 12 x 6 | geometric v1 | 40 | 19 | 0 | 0 | 0 | 0 | 0 | 19 | 18 |
| absorption_truth_transit | 12 x 6 | geometric v2 | 40 | 19 | 0 | 0 | 0 | 0 | 0 | 19 | 18 |
| absorption_truth_transit | 12 x 6 | geometric v3 | 40 | 19 | 0 | 0 | 0 | 0 | 0 | 19 | 18 |
| absorption_truth_transit | 12 x 6 | geometric v4 | 40 | 19 | 0 | 0 | 0 | 0 | 0 | 19 | 18 |
| absorption_truth_transit | 12 x 6 | geometric v5 (main) | 40 | 19 | 0 | 0 | 0 | 0 | 0 | 19 | 18 |
| absorption_truth_transit | 24 x 3 | geometric v1 | 40 | 37 | 0 | 0 | 0 | 0 | 0 | 37 | 0 |
| absorption_truth_transit | 24 x 3 | geometric v2 | 40 | 37 | 0 | 0 | 0 | 0 | 0 | 37 | 0 |
| absorption_truth_transit | 24 x 3 | geometric v3 | 40 | 37 | 0 | 0 | 0 | 0 | 0 | 37 | 0 |
| absorption_truth_transit | 24 x 3 | geometric v4 | 40 | 37 | 0 | 0 | 0 | 0 | 0 | 37 | 0 |
| absorption_truth_transit | 24 x 3 | geometric v5 (main) | 40 | 37 | 0 | 0 | 0 | 0 | 0 | 37 | 0 |
| absorption_truth_transit | 24 x 6 | geometric v1 | 40 | 20 | 0 | 0 | 0 | 0 | 0 | 20 | 20 |
| absorption_truth_transit | 24 x 6 | geometric v2 | 40 | 20 | 0 | 0 | 0 | 0 | 0 | 20 | 20 |
| absorption_truth_transit | 24 x 6 | geometric v3 | 40 | 20 | 0 | 0 | 0 | 0 | 0 | 20 | 20 |
| absorption_truth_transit | 24 x 6 | geometric v4 | 40 | 20 | 0 | 0 | 0 | 0 | 0 | 20 | 20 |
| absorption_truth_transit | 24 x 6 | geometric v5 (main) | 40 | 20 | 0 | 0 | 0 | 0 | 0 | 20 | 20 |
| absorption_truth_transit | 48 x 6 | geometric v1 | 40 | 18 | 0 | 0 | 0 | 0 | 0 | 18 | 20 |
| absorption_truth_transit | 48 x 6 | geometric v2 | 40 | 18 | 0 | 0 | 0 | 0 | 0 | 18 | 20 |
| absorption_truth_transit | 48 x 6 | geometric v3 | 40 | 18 | 0 | 0 | 0 | 0 | 0 | 18 | 20 |
| absorption_truth_transit | 48 x 6 | geometric v4 | 40 | 18 | 0 | 0 | 0 | 0 | 0 | 18 | 20 |
| absorption_truth_transit | 48 x 6 | geometric v5 (main) | 40 | 18 | 0 | 0 | 0 | 0 | 0 | 18 | 20 |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v1 | 40 | 15 | 0 | 0 | 0 | 0 | 0 | 15 | 24 |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v2 | 40 | 15 | 0 | 0 | 0 | 0 | 0 | 15 | 0 |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v3 | 40 | 15 | 0 | 0 | 0 | 0 | 0 | 15 | 0 |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v4 | 40 | 15 | 0 | 0 | 0 | 0 | 0 | 15 | 0 |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v5 (main) | 40 | 15 | 0 | 0 | 0 | 0 | 0 | 15 | 0 |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v1 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 28 |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v2 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v3 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v4 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v5 (main) | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 24 |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 40 |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 40 |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v1 | 40 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 13 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v2 | 40 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 17 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v3 | 40 | 0 | 0 | 11 | 0 | 0 | 0 | 0 | 17 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v4 | 40 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 17 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 16 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v1 | 40 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 18 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v2 | 40 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 19 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v3 | 40 | 0 | 0 | 11 | 0 | 0 | 0 | 0 | 19 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| deep_peripheral_extrapolation | 12 x 3 | geometric v1 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 6 |
| deep_peripheral_extrapolation | 12 x 3 | geometric v2 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| deep_peripheral_extrapolation | 12 x 3 | geometric v3 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| deep_peripheral_extrapolation | 12 x 3 | geometric v4 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| deep_peripheral_extrapolation | 12 x 3 | geometric v5 (main) | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| deep_peripheral_extrapolation | 12 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 40 |
| deep_peripheral_extrapolation | 12 x 6 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 12 x 6 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 12 x 6 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 12 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 24 x 3 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 |
| deep_peripheral_extrapolation | 24 x 3 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| deep_peripheral_extrapolation | 24 x 3 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| deep_peripheral_extrapolation | 24 x 3 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| deep_peripheral_extrapolation | 24 x 3 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| deep_peripheral_extrapolation | 24 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 40 |
| deep_peripheral_extrapolation | 24 x 6 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 24 x 6 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 24 x 6 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 24 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 48 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 40 |
| deep_peripheral_extrapolation | 48 x 6 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 48 x 6 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 48 x 6 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| deep_peripheral_extrapolation | 48 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| blq_censored_1cmt | 12 x 3 | geometric v1 | 40 | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 0 |
| blq_censored_1cmt | 12 x 3 | geometric v2 | 40 | 16 | 0 | 2 | 0 | 0 | 0 | 16 | 12 |
| blq_censored_1cmt | 12 x 3 | geometric v3 | 40 | 16 | 0 | 2 | 0 | 0 | 0 | 16 | 12 |
| blq_censored_1cmt | 12 x 3 | geometric v4 | 40 | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 12 |
| blq_censored_1cmt | 12 x 3 | geometric v5 (main) | 40 | 16 | 0 | 0 | 0 | 0 | 0 | 16 | 12 |
| blq_censored_1cmt | 12 x 6 | geometric v1 | 40 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 2 |
| blq_censored_1cmt | 12 x 6 | geometric v2 | 40 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 19 |
| blq_censored_1cmt | 12 x 6 | geometric v3 | 40 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 19 |
| blq_censored_1cmt | 12 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| blq_censored_1cmt | 12 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 17 |
| blq_censored_1cmt | 24 x 3 | geometric v1 | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| blq_censored_1cmt | 24 x 3 | geometric v2 | 40 | 5 | 0 | 2 | 0 | 0 | 0 | 5 | 12 |
| blq_censored_1cmt | 24 x 3 | geometric v3 | 40 | 5 | 0 | 2 | 0 | 0 | 0 | 5 | 12 |
| blq_censored_1cmt | 24 x 3 | geometric v4 | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 12 |
| blq_censored_1cmt | 24 x 3 | geometric v5 (main) | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 12 |
| blq_censored_1cmt | 24 x 6 | geometric v1 | 40 | 1 | 1 | 2 | 0 | 0 | 0 | 1 | 2 |
| blq_censored_1cmt | 24 x 6 | geometric v2 | 40 | 1 | 1 | 4 | 0 | 0 | 0 | 1 | 19 |
| blq_censored_1cmt | 24 x 6 | geometric v3 | 40 | 1 | 1 | 4 | 0 | 0 | 0 | 1 | 19 |
| blq_censored_1cmt | 24 x 6 | geometric v4 | 40 | 1 | 0 | 1 | 0 | 0 | 0 | 1 | 19 |
| blq_censored_1cmt | 24 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 18 |
| blq_censored_1cmt | 48 x 6 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| blq_censored_1cmt | 48 x 6 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| blq_censored_1cmt | 48 x 6 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| blq_censored_1cmt | 48 x 6 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| blq_censored_1cmt | 48 x 6 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 18 |
| covariate_wt_on_cl | 12 x 3 | geometric v1 | 40 | 6 | 0 | 3 | 0 | 0 | 0 | 6 | 10 |
| covariate_wt_on_cl | 12 x 3 | geometric v2 | 40 | 6 | 0 | 6 | 0 | 0 | 0 | 6 | 12 |
| covariate_wt_on_cl | 12 x 3 | geometric v3 | 40 | 6 | 0 | 5 | 0 | 0 | 0 | 6 | 12 |
| covariate_wt_on_cl | 12 x 3 | geometric v4 | 40 | 6 | 0 | 1 | 0 | 0 | 0 | 6 | 12 |
| covariate_wt_on_cl | 12 x 3 | geometric v5 (main) | 40 | 6 | 0 | 0 | 0 | 0 | 0 | 6 | 10 |
| covariate_wt_on_cl | 12 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_wt_on_cl | 12 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_wt_on_cl | 12 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_wt_on_cl | 12 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_wt_on_cl | 12 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_wt_on_cl | 24 x 3 | geometric v1 | 40 | 1 | 0 | 10 | 0 | 0 | 0 | 1 | 13 |
| covariate_wt_on_cl | 24 x 3 | geometric v2 | 40 | 1 | 0 | 10 | 0 | 0 | 0 | 1 | 14 |
| covariate_wt_on_cl | 24 x 3 | geometric v3 | 40 | 1 | 0 | 10 | 0 | 0 | 0 | 1 | 14 |
| covariate_wt_on_cl | 24 x 3 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 14 |
| covariate_wt_on_cl | 24 x 3 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 13 |
| covariate_wt_on_cl | 24 x 6 | geometric v1 | 40 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 20 |
| covariate_wt_on_cl | 24 x 6 | geometric v2 | 40 | 0 | 0 | 21 | 0 | 0 | 0 | 0 | 20 |
| covariate_wt_on_cl | 24 x 6 | geometric v3 | 40 | 0 | 0 | 18 | 0 | 0 | 0 | 0 | 20 |
| covariate_wt_on_cl | 24 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| covariate_wt_on_cl | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| covariate_wt_on_cl | 48 x 6 | geometric v1 | 40 | 0 | 0 | 14 | 0 | 0 | 0 | 0 | 20 |
| covariate_wt_on_cl | 48 x 6 | geometric v2 | 40 | 0 | 0 | 14 | 0 | 0 | 0 | 0 | 20 |
| covariate_wt_on_cl | 48 x 6 | geometric v3 | 40 | 0 | 0 | 14 | 0 | 0 | 0 | 0 | 20 |
| covariate_wt_on_cl | 48 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| covariate_wt_on_cl | 48 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| covariate_weak_effect | 12 x 3 | geometric v1 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 28 |
| covariate_weak_effect | 12 x 3 | geometric v2 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 22 |
| covariate_weak_effect | 12 x 3 | geometric v3 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 22 |
| covariate_weak_effect | 12 x 3 | geometric v4 | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 22 |
| covariate_weak_effect | 12 x 3 | geometric v5 (main) | 40 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 22 |
| covariate_weak_effect | 12 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 12 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 12 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 12 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 12 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 24 x 3 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| covariate_weak_effect | 24 x 3 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| covariate_weak_effect | 24 x 3 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| covariate_weak_effect | 24 x 3 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| covariate_weak_effect | 24 x 3 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 28 |
| covariate_weak_effect | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 24 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 24 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 24 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 48 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 48 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 48 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 48 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| covariate_weak_effect | 48 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v1 | 40 | 8 | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v2 | 40 | 8 | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v3 | 40 | 8 | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v4 | 40 | 8 | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v5 (main) | 40 | 8 | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v1 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 44 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v2 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 32 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v3 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 32 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v4 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 32 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v5 (main) | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 32 |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v1 | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v2 | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v3 | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v4 | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v5 (main) | 40 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 48 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v1 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 72 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v2 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 48 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v3 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 48 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v4 | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 48 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v5 (main) | 40 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 48 |
| recirculation_negative_1cmt | 12 x 3 | geometric v1 | 40 | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 0 |
| recirculation_negative_1cmt | 12 x 3 | geometric v2 | 40 | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| recirculation_negative_1cmt | 12 x 3 | geometric v3 | 40 | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| recirculation_negative_1cmt | 12 x 3 | geometric v4 | 40 | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 12 |
| recirculation_negative_1cmt | 12 x 3 | geometric v5 (main) | 40 | 24 | 0 | 0 | 0 | 0 | 0 | 24 | 8 |
| recirculation_negative_1cmt | 12 x 6 | geometric v1 | 40 | 20 | 0 | 0 | 0 | 0 | 0 | 20 | 0 |
| recirculation_negative_1cmt | 12 x 6 | geometric v2 | 40 | 20 | 0 | 1 | 0 | 0 | 0 | 20 | 10 |
| recirculation_negative_1cmt | 12 x 6 | geometric v3 | 40 | 20 | 0 | 1 | 0 | 0 | 0 | 20 | 10 |
| recirculation_negative_1cmt | 12 x 6 | geometric v4 | 40 | 20 | 0 | 0 | 0 | 0 | 0 | 20 | 10 |
| recirculation_negative_1cmt | 12 x 6 | geometric v5 (main) | 40 | 20 | 0 | 0 | 0 | 0 | 0 | 20 | 10 |
| recirculation_negative_1cmt | 24 x 3 | geometric v1 | 40 | 27 | 0 | 0 | 0 | 0 | 0 | 27 | 0 |
| recirculation_negative_1cmt | 24 x 3 | geometric v2 | 40 | 27 | 0 | 0 | 0 | 0 | 0 | 27 | 10 |
| recirculation_negative_1cmt | 24 x 3 | geometric v3 | 40 | 27 | 0 | 0 | 0 | 0 | 0 | 27 | 10 |
| recirculation_negative_1cmt | 24 x 3 | geometric v4 | 40 | 27 | 0 | 0 | 0 | 0 | 0 | 27 | 10 |
| recirculation_negative_1cmt | 24 x 3 | geometric v5 (main) | 40 | 27 | 0 | 0 | 0 | 0 | 0 | 27 | 10 |
| recirculation_negative_1cmt | 24 x 6 | geometric v1 | 40 | 22 | 0 | 0 | 0 | 0 | 0 | 22 | 0 |
| recirculation_negative_1cmt | 24 x 6 | geometric v2 | 40 | 22 | 1 | 5 | 0 | 0 | 0 | 22 | 22 |
| recirculation_negative_1cmt | 24 x 6 | geometric v3 | 40 | 22 | 1 | 5 | 0 | 0 | 0 | 22 | 22 |
| recirculation_negative_1cmt | 24 x 6 | geometric v4 | 40 | 22 | 0 | 0 | 0 | 0 | 0 | 22 | 22 |
| recirculation_negative_1cmt | 24 x 6 | geometric v5 (main) | 40 | 22 | 0 | 0 | 0 | 0 | 0 | 22 | 22 |
| recirculation_negative_1cmt | 48 x 6 | geometric v1 | 40 | 22 | 0 | 0 | 0 | 0 | 0 | 22 | 0 |
| recirculation_negative_1cmt | 48 x 6 | geometric v2 | 40 | 22 | 1 | 1 | 0 | 0 | 0 | 22 | 8 |
| recirculation_negative_1cmt | 48 x 6 | geometric v3 | 40 | 22 | 1 | 1 | 0 | 0 | 0 | 22 | 8 |
| recirculation_negative_1cmt | 48 x 6 | geometric v4 | 40 | 22 | 0 | 0 | 0 | 0 | 0 | 22 | 8 |
| recirculation_negative_1cmt | 48 x 6 | geometric v5 (main) | 40 | 22 | 0 | 0 | 0 | 0 | 0 | 22 | 8 |
| iov_cl_lumped | 12 x 3 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 16 |
| iov_cl_lumped | 12 x 3 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 16 |
| iov_cl_lumped | 12 x 3 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 16 |
| iov_cl_lumped | 12 x 3 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 16 |
| iov_cl_lumped | 12 x 3 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 16 |
| iov_cl_lumped | 12 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 12 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 12 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 12 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 12 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 24 x 3 | geometric v1 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 20 |
| iov_cl_lumped | 24 x 3 | geometric v2 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 20 |
| iov_cl_lumped | 24 x 3 | geometric v3 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 20 |
| iov_cl_lumped | 24 x 3 | geometric v4 | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 20 |
| iov_cl_lumped | 24 x 3 | geometric v5 (main) | 40 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | 20 |
| iov_cl_lumped | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 24 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 24 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 24 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 48 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 48 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 48 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 48 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_lumped | 48 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 12 x 3 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iov_cl_occasion | 12 x 3 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iov_cl_occasion | 12 x 3 | geometric v3 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iov_cl_occasion | 12 x 3 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iov_cl_occasion | 12 x 3 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iov_cl_occasion | 12 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 12 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 12 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 12 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 12 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 24 x 3 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 24 x 3 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 24 x 3 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 24 x 3 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 24 x 3 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 24 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 24 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 24 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 48 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 48 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 48 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 48 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iov_cl_occasion | 48 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v1 | 40 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 17 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v2 | 40 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 18 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v3 | 40 | 0 | 0 | 8 | 0 | 0 | 0 | 0 | 18 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 18 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 17 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v1 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v2 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v3 | 40 | 1 | 0 | 9 | 0 | 0 | 0 | 1 | 20 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v4 | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v5 (main) | 40 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 20 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v1 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v2 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v3 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v4 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v5 (main) | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 |
<!-- arms:end -->

## The fit budget

The ladder behind the protocol's second amendment (`validation/scripts/screening_budget_ladder.py`,
`just population-screening-budget-ladder`, on demand): the scenarios whose truth is a nested
subset of another candidate, at the full tier's highest information level, screened once per
budget with nothing else changed, and what every extension candidate's fit says at its stop. A
fit "meets the converged gate" where it converged and did not stop at the objective's noise
floor; an unconverged stop is the iteration budget or the optimizer's last rejection by name. The
truth candidate's fit is the same at every budget except in the residual scenario, where the
proportional truth itself converges in 19 of 20 at 40 iterations and in every replicate above.
The three replicates of the three-compartment candidate that stop short at 200 and at 400 stop
at the trust region's collapse, not at the budget.

<!-- ladder:start -->
Ladder at 48 x 6, 20 replicates per scenario, budgets 40, 100, 200, 400 (the campaign's budget is 200; report revision 3ebe250f). The truth candidate's own fit is byte-identical across budgets in every scenario: **no**.

| Scenario | Extension | Budget | Meets the converged gate | Converged | At the noise floor | Unconverged stops | Rank deficient at the stop | Uncertainty qualified | Mean iterations | Max gradient norm at the stop | Null coordinates | Median of the added parameters |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| iv_truth_1cmt | disposition two_compartment | 40 | 11/20 | 11/20 | 0/20 | iteration_budget 9 | 13/20 | 1/20 | 32.1 | 47 | log_Q, log_VP | Q 0.735; VP 549 |
| iv_truth_1cmt | disposition two_compartment | 100 | 20/20 | 20/20 | 0/20 | — | 14/20 | 4/20 | 38.4 | 9.8e-05 | log_Q, log_VP | Q 0.735; VP 558 |
| iv_truth_1cmt | disposition two_compartment | 200 | 20/20 | 20/20 | 0/20 | — | 14/20 | 4/20 | 38.4 | 9.8e-05 | log_Q, log_VP | Q 0.735; VP 558 |
| iv_truth_1cmt | disposition two_compartment | 400 | 20/20 | 20/20 | 0/20 | — | 14/20 | 4/20 | 38.4 | 9.8e-05 | log_Q, log_VP | Q 0.735; VP 558 |
| residual_truth_proportional | residual base | 40 | 18/20 | 20/20 | 2/20 | — | 13/20 | 4/20 | 24.6 | 0.0029 | log_SIGMA_ADD | SIGMA_ADD 4.03e-09 |
| residual_truth_proportional | residual additive_normal | 40 | 20/20 | 20/20 | 0/20 | — | 0/20 | 20/20 | 12.1 | 0.00015 | — | SIGMA_ADD 0.128 |
| residual_truth_proportional | residual base | 100 | 18/20 | 20/20 | 2/20 | — | 13/20 | 4/20 | 24.6 | 0.0029 | log_SIGMA_ADD | SIGMA_ADD 4.03e-09 |
| residual_truth_proportional | residual additive_normal | 100 | 20/20 | 20/20 | 0/20 | — | 0/20 | 20/20 | 12.1 | 0.00015 | — | SIGMA_ADD 0.128 |
| residual_truth_proportional | residual base | 200 | 18/20 | 20/20 | 2/20 | — | 13/20 | 4/20 | 24.6 | 0.0029 | log_SIGMA_ADD | SIGMA_ADD 4.03e-09 |
| residual_truth_proportional | residual additive_normal | 200 | 20/20 | 20/20 | 0/20 | — | 0/20 | 20/20 | 12.1 | 0.00015 | — | SIGMA_ADD 0.128 |
| residual_truth_proportional | residual base | 400 | 18/20 | 20/20 | 2/20 | — | 13/20 | 4/20 | 24.6 | 0.0029 | log_SIGMA_ADD | SIGMA_ADD 4.03e-09 |
| residual_truth_proportional | residual additive_normal | 400 | 20/20 | 20/20 | 0/20 | — | 0/20 | 20/20 | 12.1 | 0.00015 | — | SIGMA_ADD 0.128 |
| iiv_truth_no_ka | iiv base | 40 | 20/20 | 20/20 | 0/20 | — | 7/20 | 6/20 | 27.6 | 0.00075 | omega_log_cholesky_2_2 | omega_covariance[ETA_KA,ETA_CL] -0.00165; omega_covariance[ETA_KA,ETA_V] -0.00141; omega_variance[ETA_KA] 0.00234 |
| iiv_truth_no_ka | iiv base | 100 | 20/20 | 20/20 | 0/20 | — | 7/20 | 6/20 | 27.6 | 0.00075 | omega_log_cholesky_2_2 | omega_covariance[ETA_KA,ETA_CL] -0.00165; omega_covariance[ETA_KA,ETA_V] -0.00141; omega_variance[ETA_KA] 0.00234 |
| iiv_truth_no_ka | iiv base | 200 | 20/20 | 20/20 | 0/20 | — | 7/20 | 6/20 | 27.6 | 0.00075 | omega_log_cholesky_2_2 | omega_covariance[ETA_KA,ETA_CL] -0.00165; omega_covariance[ETA_KA,ETA_V] -0.00141; omega_variance[ETA_KA] 0.00234 |
| iiv_truth_no_ka | iiv base | 400 | 20/20 | 20/20 | 0/20 | — | 7/20 | 6/20 | 27.6 | 0.00075 | omega_log_cholesky_2_2 | omega_covariance[ETA_KA,ETA_CL] -0.00165; omega_covariance[ETA_KA,ETA_V] -0.00141; omega_variance[ETA_KA] 0.00234 |
| negative_3cmt_on_1cmt | disposition three_compartment | 40 | 2/20 | 2/20 | 0/20 | iteration_budget 18 | 12/20 | 0/20 | 39.5 | 3.5e+02 | log_Q, log_Q2, log_VP, log_VP2 | Q 0.515; Q2 0.185; VP 7.39; VP2 2.34 |
| negative_3cmt_on_1cmt | disposition two_compartment | 40 | 10/20 | 11/20 | 1/20 | iteration_budget 9 | 11/20 | 1/20 | 30.8 | 76 | log_Q, log_VP | Q 0.112; VP 0.636 |
| negative_3cmt_on_1cmt | disposition three_compartment | 100 | 16/20 | 16/20 | 0/20 | iteration_budget 4 | 15/20 | 0/20 | 67.8 | 76 | log_Q, log_Q2, log_VP, log_VP2 | Q 0.187; Q2 0.0175; VP 1.05; VP2 6.3 |
| negative_3cmt_on_1cmt | disposition two_compartment | 100 | 17/20 | 18/20 | 1/20 | iteration_budget 2 | 12/20 | 3/20 | 40.8 | 71 | log_Q, log_VP | Q 0.14; VP 0.73 |
| negative_3cmt_on_1cmt | disposition three_compartment | 200 | 17/20 | 17/20 | 0/20 | trust-region-collapsed 3 | 15/20 | 0/20 | 74.3 | 18 | log_Q, log_Q2, log_VP, log_VP2 | Q 0.217; Q2 0.00716; VP 1.05; VP2 6.3 |
| negative_3cmt_on_1cmt | disposition two_compartment | 200 | 19/20 | 20/20 | 1/20 | — | 13/20 | 4/20 | 46.5 | 0.00013 | log_Q, log_VP | Q 0.115; VP 0.471 |
| negative_3cmt_on_1cmt | disposition three_compartment | 400 | 17/20 | 17/20 | 0/20 | trust-region-collapsed 3 | 15/20 | 0/20 | 74.3 | 18 | log_Q, log_Q2, log_VP, log_VP2 | Q 0.217; Q2 0.00716; VP 1.05; VP2 6.3 |
| negative_3cmt_on_1cmt | disposition two_compartment | 400 | 19/20 | 20/20 | 1/20 | — | 13/20 | 4/20 | 46.5 | 0.00013 | log_Q, log_VP | Q 0.115; VP 0.471 |
<!-- ladder:end -->

## Was the truth candidate itself admissible?

The policy can only prefer a candidate that passes every gate. This table says, per cell, how
often the truth candidate did: whether its expected information at its fitted point had full
numerical rank (`locally_identified_at_tested_points`), whether its uncertainty report was
qualified (the observed Laplace Hessian factored with no ridge), which gates it failed and how
its metric came out.

<!-- truth_gates:start -->
| Scenario | Subjects x samples | Truth passes every gate | Truth locally identified | Truth uncertainty qualified | Gates the truth failed (replicates) | Truth metric outcomes |
|---|---|---:|---:|---:|---|---|
| iv_truth_1cmt | 12 x 3 | 40% (8/20, ±20) | 100% (20/20, ±8) | 40% (8/20, ±20) | converged 1, metric_qualifies 10, no_flagged_laplace_block 1, uncertainty_qualified 12 | PositiveDefinite 10, RegularizedIndefinite 1, RegularizedRankDeficient 9 |
| iv_truth_1cmt | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iv_truth_1cmt | 24 x 3 | 75% (15/20, ±18) | 100% (20/20, ±8) | 75% (15/20, ±18) | converged 2, metric_qualifies 4, uncertainty_qualified 5 | PositiveDefinite 16, RegularizedRankDeficient 4 |
| iv_truth_1cmt | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iv_truth_1cmt | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iv_truth_2cmt | 12 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 4, expected_information_full_rank 20, metric_qualifies 13, uncertainty_qualified 20 | PositiveDefinite 7, RegularizedRankDeficient 13 |
| iv_truth_2cmt | 12 x 6 | 50% (10/20, ±20) | 75% (15/20, ±18) | 60% (12/20, ±20) | converged 1, expected_information_full_rank 5, metric_qualifies 8, uncertainty_qualified 8 | PositiveDefinite 12, RegularizedRankDeficient 8 |
| iv_truth_2cmt | 24 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 1, expected_information_full_rank 20, metric_qualifies 13, uncertainty_qualified 20 | PositiveDefinite 7, RegularizedRankDeficient 13 |
| iv_truth_2cmt | 24 x 6 | 50% (10/20, ±20) | 80% (16/20, ±17) | 65% (13/20, ±19) | converged 1, expected_information_full_rank 4, metric_qualifies 7, uncertainty_qualified 7 | PositiveDefinite 13, RegularizedRankDeficient 7 |
| iv_truth_2cmt | 48 x 6 | 65% (13/20, ±19) | 95% (19/20, ±11) | 65% (13/20, ±19) | converged 1, expected_information_full_rank 1, metric_qualifies 6, uncertainty_qualified 7 | PositiveDefinite 14, RegularizedRankDeficient 6 |
| residual_truth_proportional | 12 x 3 | 95% (19/20, ±11) | 100% (20/20, ±8) | 95% (19/20, ±11) | uncertainty_qualified 1 | PositiveDefinite 20 |
| residual_truth_proportional | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| residual_truth_proportional | 24 x 3 | 90% (18/20, ±14) | 100% (20/20, ±8) | 90% (18/20, ±14) | converged 2, uncertainty_qualified 2 | PositiveDefinite 20 |
| residual_truth_proportional | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| residual_truth_proportional | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_truth_no_ka | 12 x 3 | 50% (10/20, ±20) | 100% (20/20, ±8) | 50% (10/20, ±20) | metric_qualifies 10, uncertainty_qualified 10 | PositiveDefinite 10, RegularizedRankDeficient 10 |
| iiv_truth_no_ka | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_truth_no_ka | 24 x 3 | 75% (15/20, ±18) | 100% (20/20, ±8) | 75% (15/20, ±18) | metric_qualifies 5, uncertainty_qualified 5 | PositiveDefinite 15, RegularizedRankDeficient 5 |
| iiv_truth_no_ka | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_truth_no_ka | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| tiny_peripheral_sparse | 12 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 3, expected_information_full_rank 20, metric_qualifies 14, uncertainty_qualified 20 | PositiveDefinite 6, RegularizedIndefinite 1, RegularizedRankDeficient 12 |
| tiny_peripheral_sparse | 12 x 6 | 5% (1/20, ±11) | 5% (1/20, ±11) | 25% (5/20, ±18) | expected_information_full_rank 19, metric_qualifies 12, uncertainty_qualified 15 | PositiveDefinite 8, RegularizedRankDeficient 12 |
| tiny_peripheral_sparse | 24 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 1, expected_information_full_rank 20, metric_qualifies 10, uncertainty_qualified 20 | PositiveDefinite 10, RegularizedRankDeficient 10 |
| tiny_peripheral_sparse | 24 x 6 | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | converged 1, expected_information_full_rank 20, metric_qualifies 10, uncertainty_qualified 12 | PositiveDefinite 10, RegularizedRankDeficient 9 |
| tiny_peripheral_sparse | 48 x 6 | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | expected_information_full_rank 20, metric_qualifies 11, uncertainty_qualified 13 | PositiveDefinite 9, RegularizedRankDeficient 11 |
| negative_3cmt_on_1cmt | 12 x 3 | 55% (11/20, ±20) | 100% (20/20, ±8) | 55% (11/20, ±20) | metric_qualifies 7, uncertainty_qualified 9 | PositiveDefinite 13, RegularizedRankDeficient 7 |
| negative_3cmt_on_1cmt | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| negative_3cmt_on_1cmt | 24 x 3 | 85% (17/20, ±15) | 100% (20/20, ±8) | 85% (17/20, ±15) | metric_qualifies 3, uncertainty_qualified 3 | PositiveDefinite 17, RegularizedRankDeficient 3 |
| negative_3cmt_on_1cmt | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| negative_3cmt_on_1cmt | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| absorption_truth_transit | 12 x 3 | 0% (0/20, ±8) | 20% (4/20, ±17) | 0% (0/20, ±8) | converged 16, expected_information_full_rank 16, metric_qualifies 20, no_flagged_laplace_block 16, uncertainty_qualified 20 | RegularizedIndefinite 12, RegularizedRankDeficient 6 |
| absorption_truth_transit | 12 x 6 | 90% (18/20, ±14) | 100% (20/20, ±8) | 90% (18/20, ±14) | metric_qualifies 1, uncertainty_qualified 2 | PositiveDefinite 19, RegularizedRankDeficient 1 |
| absorption_truth_transit | 24 x 3 | 0% (0/20, ±8) | 5% (1/20, ±11) | 0% (0/20, ±8) | converged 19, expected_information_full_rank 19, metric_qualifies 19, no_flagged_laplace_block 19, uncertainty_qualified 20 | PositiveDefinite 1, RegularizedIndefinite 14, RegularizedIndeterminate 1, RegularizedRankDeficient 2 |
| absorption_truth_transit | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| absorption_truth_transit | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| weak_iiv_ka_near_boundary | 12 x 3 | 0% (0/20, ±8) | 95% (19/20, ±11) | 0% (0/20, ±8) | converged 4, expected_information_full_rank 1, metric_qualifies 18, no_flagged_laplace_block 2, uncertainty_qualified 20 | PositiveDefinite 2, RegularizedIndefinite 4, RegularizedRankDeficient 14 |
| weak_iiv_ka_near_boundary | 12 x 6 | 35% (7/20, ±19) | 100% (20/20, ±8) | 35% (7/20, ±19) | metric_qualifies 7, uncertainty_qualified 13 | PositiveDefinite 13, RegularizedRankDeficient 7 |
| weak_iiv_ka_near_boundary | 24 x 3 | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | converged 2, metric_qualifies 16, no_flagged_laplace_block 1, uncertainty_qualified 20 | PositiveDefinite 4, RegularizedIndefinite 4, RegularizedRankDeficient 12 |
| weak_iiv_ka_near_boundary | 24 x 6 | 60% (12/20, ±20) | 100% (20/20, ±8) | 60% (12/20, ±20) | metric_qualifies 4, uncertainty_qualified 8 | PositiveDefinite 16, RegularizedRankDeficient 4 |
| weak_iiv_ka_near_boundary | 48 x 6 | 55% (11/20, ±20) | 100% (20/20, ±8) | 55% (11/20, ±20) | metric_qualifies 6, uncertainty_qualified 9 | PositiveDefinite 14, RegularizedRankDeficient 6 |
| iiv_v_vs_proportional_sparse | 12 x 3 | 55% (11/20, ±20) | 100% (20/20, ±8) | 55% (11/20, ±20) | metric_qualifies 5, uncertainty_qualified 9 | PositiveDefinite 15, RegularizedRankDeficient 5 |
| iiv_v_vs_proportional_sparse | 12 x 6 | 70% (14/20, ±19) | 100% (20/20, ±8) | 70% (14/20, ±19) | converged 1, metric_qualifies 1, uncertainty_qualified 6 | PositiveDefinite 19, RegularizedRankDeficient 1 |
| iiv_v_vs_proportional_sparse | 24 x 3 | 70% (14/20, ±19) | 100% (20/20, ±8) | 70% (14/20, ±19) | converged 1, metric_qualifies 3, uncertainty_qualified 6 | PositiveDefinite 17, RegularizedRankDeficient 3 |
| iiv_v_vs_proportional_sparse | 24 x 6 | 85% (17/20, ±15) | 100% (20/20, ±8) | 85% (17/20, ±15) | converged 1, metric_qualifies 1, uncertainty_qualified 3 | PositiveDefinite 19, RegularizedRankDeficient 1 |
| iiv_v_vs_proportional_sparse | 48 x 6 | 95% (19/20, ±11) | 100% (20/20, ±8) | 95% (19/20, ±11) | converged 1, uncertainty_qualified 1 | PositiveDefinite 20 |
| deep_peripheral_extrapolation | 12 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 2, expected_information_full_rank 20, metric_qualifies 18, uncertainty_qualified 20 | PositiveDefinite 2, RegularizedRankDeficient 17 |
| deep_peripheral_extrapolation | 12 x 6 | 0% (0/20, ±8) | 0% (0/20, ±8) | 15% (3/20, ±15) | converged 1, expected_information_full_rank 20, metric_qualifies 14, uncertainty_qualified 17 | PositiveDefinite 6, RegularizedRankDeficient 13 |
| deep_peripheral_extrapolation | 24 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 1, expected_information_full_rank 20, metric_qualifies 10, no_flagged_laplace_block 1, uncertainty_qualified 20 | PositiveDefinite 10, RegularizedIndefinite 1, RegularizedRankDeficient 9 |
| deep_peripheral_extrapolation | 24 x 6 | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | expected_information_full_rank 20, metric_qualifies 11, uncertainty_qualified 12 | PositiveDefinite 9, RegularizedRankDeficient 11 |
| deep_peripheral_extrapolation | 48 x 6 | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | expected_information_full_rank 20, metric_qualifies 8, uncertainty_qualified 9 | PositiveDefinite 12, RegularizedRankDeficient 8 |
| blq_censored_1cmt | 12 x 3 | 65% (13/20, ±19) | 100% (20/20, ±8) | 65% (13/20, ±19) | converged 2, metric_qualifies 6, no_flagged_laplace_block 1, uncertainty_qualified 7 | PositiveDefinite 14, RegularizedIndefinite 2, RegularizedRankDeficient 4 |
| blq_censored_1cmt | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| blq_censored_1cmt | 24 x 3 | 80% (16/20, ±17) | 100% (20/20, ±8) | 80% (16/20, ±17) | metric_qualifies 2, uncertainty_qualified 4 | PositiveDefinite 18, RegularizedRankDeficient 2 |
| blq_censored_1cmt | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| blq_censored_1cmt | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| covariate_wt_on_cl | 12 x 3 | 55% (11/20, ±20) | 100% (20/20, ±8) | 55% (11/20, ±20) | converged 1, metric_qualifies 7, no_flagged_laplace_block 1, uncertainty_qualified 9 | PositiveDefinite 13, RegularizedIndefinite 1, RegularizedRankDeficient 5 |
| covariate_wt_on_cl | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| covariate_wt_on_cl | 24 x 3 | 75% (15/20, ±18) | 100% (20/20, ±8) | 75% (15/20, ±18) | metric_qualifies 5, uncertainty_qualified 5 | PositiveDefinite 15, RegularizedRankDeficient 5 |
| covariate_wt_on_cl | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| covariate_wt_on_cl | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| covariate_weak_effect | 12 x 3 | 65% (13/20, ±19) | 100% (20/20, ±8) | 65% (13/20, ±19) | metric_qualifies 6, uncertainty_qualified 7 | PositiveDefinite 14, RegularizedRankDeficient 6 |
| covariate_weak_effect | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| covariate_weak_effect | 24 x 3 | 70% (14/20, ±19) | 100% (20/20, ±8) | 70% (14/20, ±19) | metric_qualifies 6, uncertainty_qualified 6 | PositiveDefinite 14, RegularizedRankDeficient 6 |
| covariate_weak_effect | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| covariate_weak_effect | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| recirculation_vs_peripheral_iv | 12 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 3, expected_information_full_rank 20, metric_qualifies 14, no_flagged_laplace_block 1, uncertainty_qualified 20 | PositiveDefinite 6, RegularizedIndefinite 1, RegularizedRankDeficient 12 |
| recirculation_vs_peripheral_iv | 12 x 6 | 45% (9/20, ±20) | 60% (12/20, ±20) | 75% (15/20, ±18) | expected_information_full_rank 8, metric_qualifies 5, uncertainty_qualified 5 | PositiveDefinite 15, RegularizedRankDeficient 5 |
| recirculation_vs_peripheral_iv | 24 x 3 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | converged 4, expected_information_full_rank 20, metric_qualifies 15, uncertainty_qualified 20 | PositiveDefinite 5, RegularizedRankDeficient 15 |
| recirculation_vs_peripheral_iv | 24 x 6 | 55% (11/20, ±20) | 85% (17/20, ±15) | 70% (14/20, ±19) | converged 1, expected_information_full_rank 3, metric_qualifies 6, uncertainty_qualified 6 | PositiveDefinite 14, RegularizedRankDeficient 6 |
| recirculation_vs_peripheral_iv | 48 x 6 | 90% (18/20, ±14) | 95% (19/20, ±11) | 95% (19/20, ±11) | expected_information_full_rank 1, metric_qualifies 1, uncertainty_qualified 1 | PositiveDefinite 19, RegularizedRankDeficient 1 |
| recirculation_negative_1cmt | 12 x 3 | 45% (9/20, ±20) | 100% (20/20, ±8) | 45% (9/20, ±20) | converged 1, metric_qualifies 8, no_flagged_laplace_block 1, uncertainty_qualified 11 | PositiveDefinite 12, RegularizedIndefinite 1, RegularizedRankDeficient 6 |
| recirculation_negative_1cmt | 12 x 6 | 95% (19/20, ±11) | 100% (20/20, ±8) | 95% (19/20, ±11) | uncertainty_qualified 1 | PositiveDefinite 20 |
| recirculation_negative_1cmt | 24 x 3 | 60% (12/20, ±20) | 100% (20/20, ±8) | 60% (12/20, ±20) | converged 2, metric_qualifies 8, no_flagged_laplace_block 1, uncertainty_qualified 8 | PositiveDefinite 12, RegularizedIndefinite 2, RegularizedRankDeficient 6 |
| recirculation_negative_1cmt | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| recirculation_negative_1cmt | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iov_cl_lumped | 12 x 3 | 80% (16/20, ±17) | 100% (20/20, ±8) | 80% (16/20, ±17) | converged 1, metric_qualifies 1, no_flagged_laplace_block 1, uncertainty_qualified 4 | PositiveDefinite 19, RegularizedIndefinite 1 |
| iov_cl_lumped | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iov_cl_lumped | 24 x 3 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iov_cl_lumped | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iov_cl_lumped | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iov_cl_occasion | 12 x 3 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iov_cl_occasion | 12 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iov_cl_occasion | 24 x 3 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iov_cl_occasion | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iov_cl_occasion | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_vs_iov_sparse | 12 x 3 | 90% (18/20, ±14) | 100% (20/20, ±8) | 90% (18/20, ±14) | metric_qualifies 1, uncertainty_qualified 2 | PositiveDefinite 19, RegularizedRankDeficient 1 |
| iiv_vs_iov_sparse | 12 x 6 | 95% (19/20, ±11) | 100% (20/20, ±8) | 95% (19/20, ±11) | metric_qualifies 1, uncertainty_qualified 1 | PositiveDefinite 19, RegularizedRankDeficient 1 |
| iiv_vs_iov_sparse | 24 x 3 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_vs_iov_sparse | 24 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
| iiv_vs_iov_sparse | 48 x 6 | 100% (20/20, ±8) | 100% (20/20, ±8) | 100% (20/20, ±8) | — | PositiveDefinite 20 |
<!-- truth_gates:end -->

## The truth candidate's own fit and the predictive evidence

Bias, RMSE and nominal 95% coverage (estimate +/- 1.96 reported SD) of CL and V from the truth
candidate's fit, unconditional over planned replicates (coverage's denominator is the planned
count, so a replicate with no qualified report counts as not covered). The held-out objective is
the sum over folds of the held-out subjects' marginal objective under each fold's training fit,
for the truth candidate and for the leader.

<!-- recovery:start -->
| Scenario | Subjects x samples | Parameter | Truth | Estimates | Bias | RMSE | Empirical SD | Mean reported SD | 95% coverage |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | CL | 4 | 20 | -0.0414 | 0.325 | 0.33 | 0.317 | 90% (18/20, ±14) |
| iv_truth_1cmt | 12 x 3 | V | 20 | 20 | -0.0557 | 1.89 | 1.94 | 1.68 | 85% (17/20, ±15) |
| iv_truth_1cmt | 12 x 6 | CL | 4 | 20 | -0.0174 | 0.321 | 0.329 | 0.328 | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | V | 20 | 20 | -0.195 | 1.78 | 1.82 | 1.76 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 3 | CL | 4 | 20 | 0.02 | 0.278 | 0.285 | 0.242 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 3 | V | 20 | 20 | 0.566 | 1.89 | 1.85 | 1.33 | 80% (16/20, ±17) |
| iv_truth_1cmt | 24 x 6 | CL | 4 | 20 | 0.0297 | 0.26 | 0.265 | 0.239 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 6 | V | 20 | 20 | 0.484 | 1.75 | 1.72 | 1.33 | 90% (18/20, ±14) |
| iv_truth_1cmt | 48 x 6 | CL | 4 | 20 | -0.00149 | 0.188 | 0.193 | 0.174 | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | V | 20 | 20 | 0.357 | 1.21 | 1.19 | 0.919 | 90% (18/20, ±14) |
| iv_truth_2cmt | 12 x 3 | CL | 1 | 20 | -0.0541 | 0.162 | 0.157 | 0.112 | 90% (18/20, ±14) |
| iv_truth_2cmt | 12 x 3 | V | 10 | 20 | -0.583 | 2.14 | 2.11 | 1.3 | 75% (15/20, ±18) |
| iv_truth_2cmt | 12 x 6 | CL | 1 | 20 | -0.0159 | 0.0883 | 0.0892 | 0.0869 | 90% (18/20, ±14) |
| iv_truth_2cmt | 12 x 6 | V | 10 | 20 | -0.0608 | 1.17 | 1.2 | 1.16 | 90% (18/20, ±14) |
| iv_truth_2cmt | 24 x 3 | CL | 1 | 20 | -0.0399 | 0.169 | 0.169 | 0.0997 | 95% (19/20, ±11) |
| iv_truth_2cmt | 24 x 3 | V | 10 | 20 | -0.583 | 1.56 | 1.48 | 1.4 | 75% (15/20, ±18) |
| iv_truth_2cmt | 24 x 6 | CL | 1 | 20 | 0.0138 | 0.0689 | 0.0693 | 0.0635 | 85% (17/20, ±15) |
| iv_truth_2cmt | 24 x 6 | V | 10 | 20 | -0.119 | 0.847 | 0.861 | 0.863 | 100% (20/20, ±8) |
| iv_truth_2cmt | 48 x 6 | CL | 1 | 20 | 0.00856 | 0.0527 | 0.0533 | 0.0445 | 80% (16/20, ±17) |
| iv_truth_2cmt | 48 x 6 | V | 10 | 20 | -0.104 | 0.518 | 0.52 | 0.549 | 100% (20/20, ±8) |
| residual_truth_proportional | 12 x 3 | CL | 4 | 20 | -0.0295 | 0.376 | 0.385 | 0.372 | 95% (19/20, ±11) |
| residual_truth_proportional | 12 x 3 | V | 20 | 20 | 0.891 | 2.39 | 2.27 | 1.88 | 90% (18/20, ±14) |
| residual_truth_proportional | 12 x 6 | CL | 4 | 20 | -0.0395 | 0.364 | 0.371 | 0.372 | 95% (19/20, ±11) |
| residual_truth_proportional | 12 x 6 | V | 20 | 20 | 0.826 | 2.3 | 2.2 | 1.79 | 90% (18/20, ±14) |
| residual_truth_proportional | 24 x 3 | CL | 4 | 20 | -0.00676 | 0.275 | 0.282 | 0.265 | 95% (19/20, ±11) |
| residual_truth_proportional | 24 x 3 | V | 20 | 20 | 0.572 | 1.64 | 1.58 | 1.32 | 85% (17/20, ±15) |
| residual_truth_proportional | 24 x 6 | CL | 4 | 20 | -0.00666 | 0.267 | 0.274 | 0.261 | 95% (19/20, ±11) |
| residual_truth_proportional | 24 x 6 | V | 20 | 20 | 0.615 | 1.69 | 1.62 | 1.26 | 80% (16/20, ±17) |
| residual_truth_proportional | 48 x 6 | CL | 4 | 20 | -0.0321 | 0.164 | 0.165 | 0.177 | 100% (20/20, ±8) |
| residual_truth_proportional | 48 x 6 | V | 20 | 20 | 0.345 | 1.13 | 1.1 | 0.929 | 85% (17/20, ±15) |
| iiv_truth_no_ka | 12 x 3 | CL | 4 | 20 | -0.0657 | 0.451 | 0.457 | 0.427 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 12 x 3 | V | 20 | 20 | 0.25 | 3.35 | 3.43 | 3.34 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 12 x 6 | CL | 4 | 20 | -0.0837 | 0.3 | 0.295 | 0.318 | 100% (20/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | V | 20 | 20 | -0.21 | 1.59 | 1.62 | 1.7 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 24 x 3 | CL | 4 | 20 | 0.00734 | 0.39 | 0.4 | 0.311 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 24 x 3 | V | 20 | 20 | 0.331 | 2.35 | 2.39 | 2.31 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 24 x 6 | CL | 4 | 20 | -0.0322 | 0.236 | 0.24 | 0.242 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 24 x 6 | V | 20 | 20 | -0.14 | 1.19 | 1.21 | 1.3 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 48 x 6 | CL | 4 | 20 | -0.0545 | 0.195 | 0.192 | 0.175 | 80% (16/20, ±17) |
| iiv_truth_no_ka | 48 x 6 | V | 20 | 20 | -0.0381 | 0.974 | 0.999 | 0.949 | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 12 x 3 | CL | 4 | 20 | -0.467 | 1.13 | 1.06 | 0.985 | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 12 x 3 | V | 20 | 20 | 0.543 | 4.17 | 4.24 | 1.87 | 60% (12/20, ±20) |
| tiny_peripheral_sparse | 12 x 6 | CL | 4 | 20 | -0.094 | 0.663 | 0.673 | 0.634 | 95% (19/20, ±11) |
| tiny_peripheral_sparse | 12 x 6 | V | 20 | 20 | -1.61 | 6.08 | 6.02 | 2.8 | 60% (12/20, ±20) |
| tiny_peripheral_sparse | 24 x 3 | CL | 4 | 20 | -0.372 | 0.946 | 0.892 | 0.6 | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 24 x 3 | V | 20 | 20 | -1.24 | 3.82 | 3.71 | 2.19 | 85% (17/20, ±15) |
| tiny_peripheral_sparse | 24 x 6 | CL | 4 | 20 | -0.749 | 1.2 | 0.962 | 0.636 | 65% (13/20, ±19) |
| tiny_peripheral_sparse | 24 x 6 | V | 20 | 20 | 0.0725 | 2.61 | 2.68 | 1.74 | 85% (17/20, ±15) |
| tiny_peripheral_sparse | 48 x 6 | CL | 4 | 20 | -0.366 | 0.795 | 0.724 | 0.424 | 80% (16/20, ±17) |
| tiny_peripheral_sparse | 48 x 6 | V | 20 | 20 | 0.373 | 1.21 | 1.18 | 0.966 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 12 x 3 | CL | 4 | 20 | 0.0583 | 0.246 | 0.245 | 0.378 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 3 | V | 20 | 20 | -0.793 | 1.96 | 1.84 | 1.67 | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 12 x 6 | CL | 4 | 20 | 0.0371 | 0.254 | 0.258 | 0.357 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | V | 20 | 20 | -0.6 | 1.81 | 1.75 | 1.65 | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 24 x 3 | CL | 4 | 20 | -0.00565 | 0.286 | 0.294 | 0.267 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 24 x 3 | V | 20 | 20 | -0.638 | 1.22 | 1.07 | 1.22 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 24 x 6 | CL | 4 | 20 | -0.0188 | 0.256 | 0.262 | 0.257 | 95% (19/20, ±11) |
| negative_3cmt_on_1cmt | 24 x 6 | V | 20 | 20 | -0.596 | 1.18 | 1.05 | 1.19 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 48 x 6 | CL | 4 | 20 | 0.00659 | 0.135 | 0.139 | 0.178 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | V | 20 | 20 | -0.301 | 0.514 | 0.428 | 0.895 | 100% (20/20, ±8) |
| absorption_truth_transit | 12 x 3 | CL | 4 | 20 | -0.854 | 1.14 | 0.775 | 0.0819 | 20% (4/20, ±17) |
| absorption_truth_transit | 12 x 3 | V | 20 | 20 | 2.33 | 7.05 | 6.82 | 0.598 | 20% (4/20, ±17) |
| absorption_truth_transit | 12 x 6 | CL | 4 | 20 | -0.147 | 0.33 | 0.303 | 0.303 | 90% (18/20, ±14) |
| absorption_truth_transit | 12 x 6 | V | 20 | 20 | -0.477 | 1.66 | 1.63 | 1.9 | 95% (19/20, ±11) |
| absorption_truth_transit | 24 x 3 | CL | 4 | 20 | -1.12 | 1.22 | 0.483 | 0.0252 | 5% (1/20, ±11) |
| absorption_truth_transit | 24 x 3 | V | 20 | 20 | 1.28 | 5.73 | 5.73 | 0.197 | 10% (2/20, ±14) |
| absorption_truth_transit | 24 x 6 | CL | 4 | 20 | -0.0272 | 0.223 | 0.227 | 0.236 | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | V | 20 | 20 | -0.33 | 1.22 | 1.2 | 1.34 | 95% (19/20, ±11) |
| absorption_truth_transit | 48 x 6 | CL | 4 | 20 | -0.0166 | 0.164 | 0.168 | 0.174 | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | V | 20 | 20 | -0.214 | 1.09 | 1.09 | 0.962 | 90% (18/20, ±14) |
| weak_iiv_ka_near_boundary | 12 x 3 | CL | 4 | 20 | 0.336 | 1.28 | 1.27 | 0.612 | 70% (14/20, ±19) |
| weak_iiv_ka_near_boundary | 12 x 3 | V | 20 | 20 | 3.77 | 8.71 | 8.06 | 4.6 | 70% (14/20, ±19) |
| weak_iiv_ka_near_boundary | 12 x 6 | CL | 4 | 20 | 0.0666 | 0.388 | 0.393 | 0.351 | 95% (19/20, ±11) |
| weak_iiv_ka_near_boundary | 12 x 6 | V | 20 | 20 | 0.498 | 1.95 | 1.93 | 1.9 | 95% (19/20, ±11) |
| weak_iiv_ka_near_boundary | 24 x 3 | CL | 4 | 20 | 0.0333 | 0.517 | 0.529 | 0.441 | 95% (19/20, ±11) |
| weak_iiv_ka_near_boundary | 24 x 3 | V | 20 | 20 | 0.777 | 3.83 | 3.85 | 3.72 | 95% (19/20, ±11) |
| weak_iiv_ka_near_boundary | 24 x 6 | CL | 4 | 20 | 0.045 | 0.223 | 0.224 | 0.253 | 100% (20/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 6 | V | 20 | 20 | -0.134 | 1.12 | 1.14 | 1.36 | 100% (20/20, ±8) |
| weak_iiv_ka_near_boundary | 48 x 6 | CL | 4 | 20 | -0.0238 | 0.15 | 0.152 | 0.171 | 95% (19/20, ±11) |
| weak_iiv_ka_near_boundary | 48 x 6 | V | 20 | 20 | -0.0834 | 0.705 | 0.719 | 0.944 | 100% (20/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 3 | CL | 4 | 20 | 0.0213 | 0.442 | 0.453 | 0.327 | 85% (17/20, ±15) |
| iiv_v_vs_proportional_sparse | 12 x 3 | V | 20 | 20 | 0.144 | 1.12 | 1.14 | 1.07 | 100% (20/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 6 | CL | 4 | 20 | 0.00705 | 0.444 | 0.456 | 0.319 | 85% (17/20, ±15) |
| iiv_v_vs_proportional_sparse | 12 x 6 | V | 20 | 20 | 0.06 | 1.01 | 1.03 | 0.989 | 95% (19/20, ±11) |
| iiv_v_vs_proportional_sparse | 24 x 3 | CL | 4 | 20 | 0.0184 | 0.26 | 0.266 | 0.249 | 90% (18/20, ±14) |
| iiv_v_vs_proportional_sparse | 24 x 3 | V | 20 | 20 | -0.106 | 0.588 | 0.593 | 0.779 | 100% (20/20, ±8) |
| iiv_v_vs_proportional_sparse | 24 x 6 | CL | 4 | 20 | 0.0154 | 0.26 | 0.266 | 0.243 | 90% (18/20, ±14) |
| iiv_v_vs_proportional_sparse | 24 x 6 | V | 20 | 20 | -0.163 | 0.497 | 0.482 | 0.719 | 100% (20/20, ±8) |
| iiv_v_vs_proportional_sparse | 48 x 6 | CL | 4 | 20 | 0.0156 | 0.214 | 0.219 | 0.172 | 90% (18/20, ±14) |
| iiv_v_vs_proportional_sparse | 48 x 6 | V | 20 | 20 | -0.0378 | 0.482 | 0.493 | 0.519 | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 12 x 3 | CL | 4 | 20 | -0.988 | 1.73 | 1.46 | 0.753 | 65% (13/20, ±19) |
| deep_peripheral_extrapolation | 12 x 3 | V | 20 | 20 | -0.388 | 1.77 | 1.78 | 1.77 | 95% (19/20, ±11) |
| deep_peripheral_extrapolation | 12 x 6 | CL | 4 | 20 | -0.138 | 1.09 | 1.11 | 0.434 | 80% (16/20, ±17) |
| deep_peripheral_extrapolation | 12 x 6 | V | 20 | 20 | -1.03 | 3.83 | 3.78 | 2.19 | 90% (18/20, ±14) |
| deep_peripheral_extrapolation | 24 x 3 | CL | 4 | 20 | -0.607 | 1.29 | 1.16 | 1.09 | 75% (15/20, ±18) |
| deep_peripheral_extrapolation | 24 x 3 | V | 20 | 20 | -0.712 | 2.6 | 2.57 | 1.37 | 95% (19/20, ±11) |
| deep_peripheral_extrapolation | 24 x 6 | CL | 4 | 20 | -0.016 | 0.662 | 0.679 | 0.565 | 90% (18/20, ±14) |
| deep_peripheral_extrapolation | 24 x 6 | V | 20 | 20 | -0.222 | 1.43 | 1.45 | 1.73 | 90% (18/20, ±14) |
| deep_peripheral_extrapolation | 48 x 6 | CL | 4 | 20 | -0.263 | 0.872 | 0.853 | 0.491 | 75% (15/20, ±18) |
| deep_peripheral_extrapolation | 48 x 6 | V | 20 | 20 | -0.227 | 1.02 | 1.02 | 1.11 | 95% (19/20, ±11) |
| blq_censored_1cmt | 12 x 3 | CL | 4 | 20 | -0.0734 | 0.466 | 0.473 | 0.3 | 75% (15/20, ±18) |
| blq_censored_1cmt | 12 x 3 | V | 20 | 20 | -0.451 | 1.67 | 1.64 | 1.65 | 90% (18/20, ±14) |
| blq_censored_1cmt | 12 x 6 | CL | 4 | 20 | -0.047 | 0.373 | 0.38 | 0.301 | 90% (18/20, ±14) |
| blq_censored_1cmt | 12 x 6 | V | 20 | 20 | -0.742 | 1.44 | 1.27 | 1.72 | 100% (20/20, ±8) |
| blq_censored_1cmt | 24 x 3 | CL | 4 | 20 | -0.0221 | 0.249 | 0.255 | 0.239 | 95% (19/20, ±11) |
| blq_censored_1cmt | 24 x 3 | V | 20 | 20 | -0.347 | 0.696 | 0.618 | 1.23 | 100% (20/20, ±8) |
| blq_censored_1cmt | 24 x 6 | CL | 4 | 20 | -0.0372 | 0.212 | 0.214 | 0.234 | 95% (19/20, ±11) |
| blq_censored_1cmt | 24 x 6 | V | 20 | 20 | -0.317 | 0.734 | 0.679 | 1.21 | 100% (20/20, ±8) |
| blq_censored_1cmt | 48 x 6 | CL | 4 | 20 | -0.0833 | 0.159 | 0.139 | 0.167 | 85% (17/20, ±15) |
| blq_censored_1cmt | 48 x 6 | V | 20 | 20 | -0.313 | 0.65 | 0.585 | 0.867 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 12 x 3 | CL | 4 | 20 | -0.0233 | 0.447 | 0.458 | 0.319 | 70% (14/20, ±19) |
| covariate_wt_on_cl | 12 x 3 | V | 20 | 20 | -0.0464 | 2.05 | 2.1 | 1.73 | 75% (15/20, ±18) |
| covariate_wt_on_cl | 12 x 6 | CL | 4 | 20 | 0.0242 | 0.449 | 0.46 | 0.335 | 80% (16/20, ±17) |
| covariate_wt_on_cl | 12 x 6 | V | 20 | 20 | -0.144 | 2 | 2.04 | 1.8 | 85% (17/20, ±15) |
| covariate_wt_on_cl | 24 x 3 | CL | 4 | 20 | -0.0177 | 0.293 | 0.3 | 0.252 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 24 x 3 | V | 20 | 20 | -0.212 | 1.34 | 1.36 | 1.37 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 24 x 6 | CL | 4 | 20 | 0.00404 | 0.28 | 0.287 | 0.25 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 24 x 6 | V | 20 | 20 | -0.241 | 1.29 | 1.3 | 1.34 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 48 x 6 | CL | 4 | 20 | 0.0116 | 0.163 | 0.167 | 0.176 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 48 x 6 | V | 20 | 20 | 0.0102 | 0.758 | 0.778 | 0.961 | 100% (20/20, ±8) |
| covariate_weak_effect | 12 x 3 | CL | 4 | 20 | 0.00226 | 0.428 | 0.439 | 0.37 | 90% (18/20, ±14) |
| covariate_weak_effect | 12 x 3 | V | 20 | 20 | -0.578 | 1.51 | 1.44 | 1.71 | 95% (19/20, ±11) |
| covariate_weak_effect | 12 x 6 | CL | 4 | 20 | 0.0386 | 0.35 | 0.357 | 0.357 | 100% (20/20, ±8) |
| covariate_weak_effect | 12 x 6 | V | 20 | 20 | -0.606 | 1.61 | 1.53 | 1.67 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 3 | CL | 4 | 20 | -0.044 | 0.233 | 0.235 | 0.264 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 3 | V | 20 | 20 | -0.144 | 1.23 | 1.25 | 1.23 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 6 | CL | 4 | 20 | -0.0204 | 0.215 | 0.22 | 0.259 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 6 | V | 20 | 20 | -0.158 | 1.23 | 1.25 | 1.22 | 95% (19/20, ±11) |
| covariate_weak_effect | 48 x 6 | CL | 4 | 20 | -0.0136 | 0.181 | 0.185 | 0.178 | 100% (20/20, ±8) |
| covariate_weak_effect | 48 x 6 | V | 20 | 20 | -0.0981 | 0.926 | 0.945 | 0.9 | 95% (19/20, ±11) |
| recirculation_vs_peripheral_iv | 12 x 3 | CL | 1 | 20 | -0.13 | 0.299 | 0.276 | 0.159 | 80% (16/20, ±17) |
| recirculation_vs_peripheral_iv | 12 x 3 | V | 10 | 20 | -0.0432 | 1.88 | 1.93 | 1.5 | 60% (12/20, ±20) |
| recirculation_vs_peripheral_iv | 12 x 6 | CL | 1 | 20 | 0.0141 | 0.122 | 0.124 | 0.084 | 80% (16/20, ±17) |
| recirculation_vs_peripheral_iv | 12 x 6 | V | 10 | 20 | -0.291 | 1.39 | 1.39 | 1.22 | 90% (18/20, ±14) |
| recirculation_vs_peripheral_iv | 24 x 3 | CL | 1 | 20 | -0.085 | 0.206 | 0.193 | 0.0962 | 90% (18/20, ±14) |
| recirculation_vs_peripheral_iv | 24 x 3 | V | 10 | 20 | 0.527 | 1.11 | 1 | 1.12 | 75% (15/20, ±18) |
| recirculation_vs_peripheral_iv | 24 x 6 | CL | 1 | 20 | 0.000568 | 0.0717 | 0.0735 | 0.058 | 90% (18/20, ±14) |
| recirculation_vs_peripheral_iv | 24 x 6 | V | 10 | 20 | 0.154 | 0.775 | 0.779 | 0.841 | 100% (20/20, ±8) |
| recirculation_vs_peripheral_iv | 48 x 6 | CL | 1 | 20 | -0.0102 | 0.0501 | 0.0503 | 0.0421 | 90% (18/20, ±14) |
| recirculation_vs_peripheral_iv | 48 x 6 | V | 10 | 20 | 0.0735 | 0.405 | 0.409 | 0.572 | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 12 x 3 | CL | 4 | 20 | -0.0474 | 0.662 | 0.677 | 0.338 | 75% (15/20, ±18) |
| recirculation_negative_1cmt | 12 x 3 | V | 20 | 20 | 0.173 | 1.62 | 1.65 | 1.55 | 85% (17/20, ±15) |
| recirculation_negative_1cmt | 12 x 6 | CL | 4 | 20 | 0.0835 | 0.42 | 0.423 | 0.348 | 90% (18/20, ±14) |
| recirculation_negative_1cmt | 12 x 6 | V | 20 | 20 | 0.189 | 1.55 | 1.57 | 1.68 | 90% (18/20, ±14) |
| recirculation_negative_1cmt | 24 x 3 | CL | 4 | 20 | -0.139 | 0.701 | 0.705 | 0.246 | 85% (17/20, ±15) |
| recirculation_negative_1cmt | 24 x 3 | V | 20 | 20 | -0.0351 | 1.79 | 1.83 | 1.2 | 90% (18/20, ±14) |
| recirculation_negative_1cmt | 24 x 6 | CL | 4 | 20 | 0.0595 | 0.246 | 0.245 | 0.246 | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 24 x 6 | V | 20 | 20 | 0.0942 | 1.11 | 1.14 | 1.26 | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 48 x 6 | CL | 4 | 20 | 0.0787 | 0.19 | 0.177 | 0.177 | 90% (18/20, ±14) |
| recirculation_negative_1cmt | 48 x 6 | V | 20 | 20 | 0.0284 | 1.02 | 1.04 | 0.909 | 90% (18/20, ±14) |
| iov_cl_lumped | 12 x 3 | CL | 4 | 20 | -0.0528 | 0.434 | 0.442 | 0.344 | 90% (18/20, ±14) |
| iov_cl_lumped | 12 x 3 | V | 20 | 20 | 1.35 | 2.66 | 2.34 | 1.71 | 90% (18/20, ±14) |
| iov_cl_lumped | 12 x 6 | CL | 4 | 20 | -0.0396 | 0.353 | 0.36 | 0.357 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | V | 20 | 20 | 0.962 | 2.2 | 2.03 | 1.75 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 3 | CL | 4 | 20 | -0.0205 | 0.225 | 0.23 | 0.261 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 3 | V | 20 | 20 | 0.545 | 1.35 | 1.27 | 1.23 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 6 | CL | 4 | 20 | -0.0378 | 0.201 | 0.202 | 0.258 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 6 | V | 20 | 20 | 0.513 | 1.28 | 1.2 | 1.22 | 95% (19/20, ±11) |
| iov_cl_lumped | 48 x 6 | CL | 4 | 20 | -0.0238 | 0.184 | 0.187 | 0.184 | 95% (19/20, ±11) |
| iov_cl_lumped | 48 x 6 | V | 20 | 20 | 0.231 | 0.875 | 0.866 | 0.86 | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 3 | CL | 4 | 20 | -0.124 | 0.405 | 0.396 | 0.346 | 90% (18/20, ±14) |
| iov_cl_occasion | 12 x 3 | V | 20 | 20 | 0.635 | 2.01 | 1.95 | 1.76 | 95% (19/20, ±11) |
| iov_cl_occasion | 12 x 6 | CL | 4 | 20 | -0.119 | 0.407 | 0.399 | 0.344 | 95% (19/20, ±11) |
| iov_cl_occasion | 12 x 6 | V | 20 | 20 | 0.661 | 2.02 | 1.96 | 1.73 | 95% (19/20, ±11) |
| iov_cl_occasion | 24 x 3 | CL | 4 | 20 | -0.0568 | 0.284 | 0.285 | 0.249 | 90% (18/20, ±14) |
| iov_cl_occasion | 24 x 3 | V | 20 | 20 | 0.458 | 1.25 | 1.19 | 1.27 | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 6 | CL | 4 | 20 | -0.0454 | 0.28 | 0.283 | 0.25 | 95% (19/20, ±11) |
| iov_cl_occasion | 24 x 6 | V | 20 | 20 | 0.476 | 1.19 | 1.12 | 1.25 | 100% (20/20, ±8) |
| iov_cl_occasion | 48 x 6 | CL | 4 | 20 | -0.0931 | 0.181 | 0.159 | 0.178 | 90% (18/20, ±14) |
| iov_cl_occasion | 48 x 6 | V | 20 | 20 | 0.261 | 0.825 | 0.803 | 0.889 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 12 x 3 | CL | 4 | 20 | -0.0821 | 0.379 | 0.379 | 0.325 | 75% (15/20, ±18) |
| iiv_vs_iov_sparse | 12 x 3 | V | 20 | 20 | -0.0718 | 1.66 | 1.7 | 1.57 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | CL | 4 | 20 | -0.0181 | 0.406 | 0.416 | 0.332 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 12 x 6 | V | 20 | 20 | 0.0397 | 1.63 | 1.67 | 1.61 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | CL | 4 | 20 | -0.0471 | 0.25 | 0.252 | 0.249 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 3 | V | 20 | 20 | -0.0563 | 1.32 | 1.36 | 1.17 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 6 | CL | 4 | 20 | -0.0365 | 0.247 | 0.251 | 0.251 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 24 x 6 | V | 20 | 20 | -0.0704 | 1.42 | 1.45 | 1.19 | 85% (17/20, ±15) |
| iiv_vs_iov_sparse | 48 x 6 | CL | 4 | 20 | -0.0472 | 0.18 | 0.179 | 0.171 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 48 x 6 | V | 20 | 20 | -0.057 | 0.97 | 0.993 | 0.872 | 90% (18/20, ±14) |
<!-- recovery:end -->

Every parameter of the truth (fixed effects, residual parameters, Omega cells) from the truth
candidate's own fit, since the fourth amendment: unconditional over planned replicates, with the
bias's Monte Carlo standard error, the mean width of the nominal 95% interval and, for a variance,
covariance or residual parameter, the replicates in which the fit's metric carried no information
on it or its boundary diagnostics reported it collapsed.

<!-- parameters:start -->
| Scenario | Subjects x samples | Parameter | Truth | Estimates | Bias ± SE | RMSE | Empirical SD | Mean reported SD | Mean 95% interval width | 95% coverage | Collapsed or uninformed |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | `CL` | 4 | 20 | -0.0414 ± 0.074 | 0.325 | 0.33 | 0.317 | 1.24 | 90% (18/20, ±14) | — |
| iv_truth_1cmt | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00282 ± 0.0021 | 0.00971 | 0.00953 | 0.00987 | 0.0387 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_1cmt | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.00921 ± 0.021 | 0.0916 | 0.0935 | 0.0357 | 0.14 | 40% (8/20, ±20) | 40% (8/20, ±20) |
| iv_truth_1cmt | 12 x 3 | `V` | 20 | 20 | -0.0557 ± 0.43 | 1.89 | 1.94 | 1.68 | 6.59 | 85% (17/20, ±15) | — |
| iv_truth_1cmt | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00465 ± 0.0061 | 0.027 | 0.0273 | 0.0263 | 0.103 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iv_truth_1cmt | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0138 ± 0.01 | 0.0469 | 0.046 | 0.0354 | 0.139 | 60% (12/20, ±20) | 0% (0/20, ±8) |
| iv_truth_1cmt | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00817 ± 0.0084 | 0.0375 | 0.0375 | 0.0384 | 0.151 | 80% (16/20, ±17) | 5% (1/20, ±11) |
| iv_truth_1cmt | 12 x 6 | `CL` | 4 | 20 | -0.0174 ± 0.074 | 0.321 | 0.329 | 0.328 | 1.29 | 100% (20/20, ±8) | — |
| iv_truth_1cmt | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.000712 ± 0.0017 | 0.00731 | 0.00746 | 0.00753 | 0.0295 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iv_truth_1cmt | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00746 ± 0.0045 | 0.0209 | 0.02 | 0.022 | 0.0863 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iv_truth_1cmt | 12 x 6 | `V` | 20 | 20 | -0.195 ± 0.41 | 1.78 | 1.82 | 1.76 | 6.9 | 90% (18/20, ±14) | — |
| iv_truth_1cmt | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.000623 ± 0.0051 | 0.0224 | 0.0229 | 0.0266 | 0.104 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iv_truth_1cmt | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00887 ± 0.0087 | 0.039 | 0.039 | 0.0351 | 0.138 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iv_truth_1cmt | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00249 ± 0.008 | 0.0348 | 0.0356 | 0.0403 | 0.158 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_1cmt | 24 x 3 | `CL` | 4 | 20 | 0.02 ± 0.064 | 0.278 | 0.285 | 0.242 | 0.947 | 90% (18/20, ±14) | — |
| iv_truth_1cmt | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.0018 ± 0.0016 | 0.00714 | 0.00709 | 0.00799 | 0.0313 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iv_truth_1cmt | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.00936 ± 0.016 | 0.0692 | 0.0704 | 0.0604 | 0.237 | 75% (15/20, ±18) | 10% (2/20, ±14) |
| iv_truth_1cmt | 24 x 3 | `V` | 20 | 20 | 0.566 ± 0.41 | 1.89 | 1.85 | 1.33 | 5.23 | 80% (16/20, ±17) | — |
| iv_truth_1cmt | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00322 ± 0.005 | 0.0222 | 0.0225 | 0.0205 | 0.0805 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iv_truth_1cmt | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0134 ± 0.006 | 0.0292 | 0.0266 | 0.0263 | 0.103 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iv_truth_1cmt | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00236 ± 0.0074 | 0.0323 | 0.0331 | 0.0306 | 0.12 | 90% (18/20, ±14) | 10% (2/20, ±14) |
| iv_truth_1cmt | 24 x 6 | `CL` | 4 | 20 | 0.0297 ± 0.059 | 0.26 | 0.265 | 0.239 | 0.936 | 90% (18/20, ±14) | — |
| iv_truth_1cmt | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.000724 ± 0.0014 | 0.00597 | 0.00607 | 0.00537 | 0.0211 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_1cmt | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00159 ± 0.0025 | 0.0108 | 0.011 | 0.0149 | 0.0586 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iv_truth_1cmt | 24 x 6 | `V` | 20 | 20 | 0.484 ± 0.39 | 1.75 | 1.72 | 1.33 | 5.22 | 90% (18/20, ±14) | — |
| iv_truth_1cmt | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00278 ± 0.0038 | 0.0167 | 0.0169 | 0.0194 | 0.0761 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_1cmt | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00848 ± 0.0044 | 0.0209 | 0.0196 | 0.0248 | 0.097 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_1cmt | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.00354 ± 0.0053 | 0.0235 | 0.0238 | 0.0297 | 0.117 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iv_truth_1cmt | 48 x 6 | `CL` | 4 | 20 | -0.00149 ± 0.043 | 0.188 | 0.193 | 0.174 | 0.684 | 100% (20/20, ±8) | — |
| iv_truth_1cmt | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 5.6e-05 ± 0.00088 | 0.00382 | 0.00392 | 0.00377 | 0.0148 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iv_truth_1cmt | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000282 ± 0.0021 | 0.009 | 0.00923 | 0.0102 | 0.0399 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iv_truth_1cmt | 48 x 6 | `V` | 20 | 20 | 0.357 ± 0.27 | 1.21 | 1.19 | 0.919 | 3.6 | 90% (18/20, ±14) | — |
| iv_truth_1cmt | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00325 ± 0.0025 | 0.0112 | 0.011 | 0.0139 | 0.0544 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iv_truth_1cmt | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00165 ± 0.0038 | 0.0164 | 0.0168 | 0.0189 | 0.074 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iv_truth_1cmt | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.000192 ± 0.0032 | 0.014 | 0.0144 | 0.0202 | 0.0791 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iv_truth_2cmt | 12 x 3 | `CL` | 1 | 20 | -0.0541 ± 0.035 | 0.162 | 0.157 | 0.112 | 0.438 | 90% (18/20, ±14) | — |
| iv_truth_2cmt | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | 0.0248 ± 0.02 | 0.0912 | 0.09 | 0.0372 | 0.146 | 35% (7/20, ±19) | 50% (10/20, ±20) |
| iv_truth_2cmt | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0347 ± 0.0092 | 0.053 | 0.041 | 0.0295 | 0.116 | 75% (15/20, ±18) | 15% (3/20, ±15) |
| iv_truth_2cmt | 12 x 3 | `V` | 10 | 20 | -0.583 ± 0.47 | 2.14 | 2.11 | 1.3 | 5.08 | 75% (15/20, ±18) | — |
| iv_truth_2cmt | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 20 | 0.00127 ± 0.0096 | 0.0418 | 0.0429 | 0.0366 | 0.144 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iv_truth_2cmt | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0222 ± 0.025 | 0.11 | 0.11 | 0.0698 | 0.274 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_2cmt | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0324 ± 0.019 | 0.0905 | 0.0867 | 0.0748 | 0.293 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iv_truth_2cmt | 12 x 6 | `CL` | 1 | 20 | -0.0159 ± 0.02 | 0.0883 | 0.0892 | 0.0869 | 0.341 | 90% (18/20, ±14) | — |
| iv_truth_2cmt | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00531 ± 0.011 | 0.0474 | 0.0483 | 0.0455 | 0.178 | 55% (11/20, ±20) | 40% (8/20, ±20) |
| iv_truth_2cmt | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00535 ± 0.0033 | 0.0154 | 0.0148 | 0.0135 | 0.0528 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iv_truth_2cmt | 12 x 6 | `V` | 10 | 20 | -0.0608 ± 0.27 | 1.17 | 1.2 | 1.16 | 4.55 | 90% (18/20, ±14) | — |
| iv_truth_2cmt | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 20 | -0.00744 ± 0.0065 | 0.0294 | 0.0292 | 0.0279 | 0.109 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iv_truth_2cmt | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00189 ± 0.011 | 0.046 | 0.0472 | 0.0392 | 0.154 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_2cmt | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0012 ± 0.011 | 0.0476 | 0.0489 | 0.0449 | 0.176 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_2cmt | 24 x 3 | `CL` | 1 | 20 | -0.0399 ± 0.038 | 0.169 | 0.169 | 0.0997 | 0.391 | 95% (19/20, ±11) | — |
| iv_truth_2cmt | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | 0.0116 ± 0.016 | 0.0718 | 0.0727 | 0.0281 | 0.11 | 30% (6/20, ±19) | 50% (10/20, ±20) |
| iv_truth_2cmt | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0213 ± 0.0085 | 0.0426 | 0.0378 | 0.0166 | 0.0651 | 85% (17/20, ±15) | 15% (3/20, ±15) |
| iv_truth_2cmt | 24 x 3 | `V` | 10 | 20 | -0.583 ± 0.33 | 1.56 | 1.48 | 1.4 | 5.49 | 75% (15/20, ±18) | — |
| iv_truth_2cmt | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 20 | -0.00024 ± 0.0051 | 0.0222 | 0.0228 | 0.0233 | 0.0911 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iv_truth_2cmt | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0113 ± 0.0099 | 0.0444 | 0.0441 | 0.0466 | 0.183 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iv_truth_2cmt | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0181 ± 0.012 | 0.0562 | 0.0546 | 0.0559 | 0.219 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iv_truth_2cmt | 24 x 6 | `CL` | 1 | 20 | 0.0138 ± 0.015 | 0.0689 | 0.0693 | 0.0635 | 0.249 | 85% (17/20, ±15) | — |
| iv_truth_2cmt | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00399 ± 0.0095 | 0.0417 | 0.0426 | 0.025 | 0.0982 | 60% (12/20, ±20) | 35% (7/20, ±19) |
| iv_truth_2cmt | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00151 ± 0.0023 | 0.0103 | 0.0104 | 0.0094 | 0.0368 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iv_truth_2cmt | 24 x 6 | `V` | 10 | 20 | -0.119 ± 0.19 | 0.847 | 0.861 | 0.863 | 3.38 | 100% (20/20, ±8) | — |
| iv_truth_2cmt | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 20 | -0.00408 ± 0.004 | 0.0179 | 0.0179 | 0.0193 | 0.0757 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iv_truth_2cmt | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.000162 ± 0.0072 | 0.0313 | 0.0321 | 0.0272 | 0.107 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_2cmt | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00536 ± 0.0081 | 0.0356 | 0.0361 | 0.0308 | 0.121 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_2cmt | 48 x 6 | `CL` | 1 | 20 | 0.00856 ± 0.012 | 0.0527 | 0.0533 | 0.0445 | 0.174 | 80% (16/20, ±17) | — |
| iv_truth_2cmt | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.0115 ± 0.0077 | 0.0356 | 0.0346 | 0.0197 | 0.077 | 65% (13/20, ±19) | 30% (6/20, ±19) |
| iv_truth_2cmt | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000125 ± 0.0016 | 0.0071 | 0.00728 | 0.00636 | 0.0249 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iv_truth_2cmt | 48 x 6 | `V` | 10 | 20 | -0.104 ± 0.12 | 0.518 | 0.52 | 0.549 | 2.15 | 100% (20/20, ±8) | — |
| iv_truth_2cmt | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 20 | -0.00263 ± 0.0033 | 0.0148 | 0.0149 | 0.0136 | 0.0533 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iv_truth_2cmt | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.000982 ± 0.005 | 0.0219 | 0.0224 | 0.019 | 0.0745 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iv_truth_2cmt | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00623 ± 0.0034 | 0.0161 | 0.0152 | 0.0206 | 0.0809 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| residual_truth_proportional | 12 x 3 | `CL` | 4 | 20 | -0.0295 ± 0.086 | 0.376 | 0.385 | 0.372 | 1.46 | 95% (19/20, ±11) | — |
| residual_truth_proportional | 12 x 3 | `SIGMA_PROP` | 0.15 | 20 | -0.00803 ± 0.009 | 0.04 | 0.0402 | 0.0272 | 0.106 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| residual_truth_proportional | 12 x 3 | `V` | 20 | 20 | 0.891 ± 0.51 | 2.39 | 2.27 | 1.88 | 7.38 | 90% (18/20, ±14) | — |
| residual_truth_proportional | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00948 ± 0.008 | 0.0362 | 0.0358 | 0.0314 | 0.123 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| residual_truth_proportional | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00723 ± 0.0095 | 0.0422 | 0.0427 | 0.0445 | 0.174 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| residual_truth_proportional | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00837 ± 0.008 | 0.0359 | 0.0358 | 0.0419 | 0.164 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| residual_truth_proportional | 12 x 6 | `CL` | 4 | 20 | -0.0395 ± 0.083 | 0.364 | 0.371 | 0.372 | 1.46 | 95% (19/20, ±11) | — |
| residual_truth_proportional | 12 x 6 | `SIGMA_PROP` | 0.15 | 20 | -0.00576 ± 0.004 | 0.0185 | 0.018 | 0.0148 | 0.0579 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| residual_truth_proportional | 12 x 6 | `V` | 20 | 20 | 0.826 ± 0.49 | 2.3 | 2.2 | 1.79 | 7.02 | 90% (18/20, ±14) | — |
| residual_truth_proportional | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00689 ± 0.0071 | 0.0316 | 0.0316 | 0.03 | 0.118 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| residual_truth_proportional | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0132 ± 0.0099 | 0.0452 | 0.0443 | 0.0448 | 0.175 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| residual_truth_proportional | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00924 ± 0.0077 | 0.0346 | 0.0342 | 0.0377 | 0.148 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| residual_truth_proportional | 24 x 3 | `CL` | 4 | 20 | -0.00676 ± 0.063 | 0.275 | 0.282 | 0.265 | 1.04 | 95% (19/20, ±11) | — |
| residual_truth_proportional | 24 x 3 | `SIGMA_PROP` | 0.15 | 20 | -0.00891 ± 0.0054 | 0.0252 | 0.0242 | 0.0197 | 0.0771 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| residual_truth_proportional | 24 x 3 | `V` | 20 | 20 | 0.572 ± 0.35 | 1.64 | 1.58 | 1.32 | 5.16 | 85% (17/20, ±15) | — |
| residual_truth_proportional | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00754 ± 0.0057 | 0.0258 | 0.0253 | 0.0221 | 0.0865 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| residual_truth_proportional | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00595 ± 0.0058 | 0.0261 | 0.0261 | 0.0311 | 0.122 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| residual_truth_proportional | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00777 ± 0.0067 | 0.0301 | 0.0298 | 0.0295 | 0.116 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| residual_truth_proportional | 24 x 6 | `CL` | 4 | 20 | -0.00666 ± 0.061 | 0.267 | 0.274 | 0.261 | 1.02 | 95% (19/20, ±11) | — |
| residual_truth_proportional | 24 x 6 | `SIGMA_PROP` | 0.15 | 20 | -0.00497 ± 0.003 | 0.0142 | 0.0136 | 0.0105 | 0.0412 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| residual_truth_proportional | 24 x 6 | `V` | 20 | 20 | 0.615 ± 0.36 | 1.69 | 1.62 | 1.26 | 4.94 | 80% (16/20, ±17) | — |
| residual_truth_proportional | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00666 ± 0.0048 | 0.0219 | 0.0214 | 0.0204 | 0.0799 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| residual_truth_proportional | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00776 ± 0.0063 | 0.0283 | 0.028 | 0.0301 | 0.118 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| residual_truth_proportional | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00937 ± 0.0067 | 0.0307 | 0.03 | 0.0267 | 0.105 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| residual_truth_proportional | 48 x 6 | `CL` | 4 | 20 | -0.0321 ± 0.037 | 0.164 | 0.165 | 0.177 | 0.694 | 100% (20/20, ±8) | — |
| residual_truth_proportional | 48 x 6 | `SIGMA_PROP` | 0.15 | 20 | -0.00159 ± 0.0022 | 0.00982 | 0.00994 | 0.0076 | 0.0298 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| residual_truth_proportional | 48 x 6 | `V` | 20 | 20 | 0.345 ± 0.25 | 1.13 | 1.1 | 0.929 | 3.64 | 85% (17/20, ±15) | — |
| residual_truth_proportional | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00547 ± 0.0031 | 0.0146 | 0.0138 | 0.0144 | 0.0565 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| residual_truth_proportional | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.000238 ± 0.0037 | 0.0163 | 0.0167 | 0.0197 | 0.0772 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| residual_truth_proportional | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00127 ± 0.0052 | 0.0228 | 0.0234 | 0.0207 | 0.0811 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 3 | `CL` | 4 | 20 | -0.0657 ± 0.1 | 0.451 | 0.457 | 0.427 | 1.67 | 95% (19/20, ±11) | — |
| iiv_truth_no_ka | 12 x 3 | `Ka` | 1.2 | 20 | 0.0367 ± 0.043 | 0.19 | 0.192 | 0.208 | 0.814 | 100% (20/20, ±8) | — |
| iiv_truth_no_ka | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | 0.000374 ± 0.0028 | 0.0121 | 0.0124 | 0.0118 | 0.0462 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0423 ± 0.015 | 0.0794 | 0.069 | 0.0458 | 0.179 | 50% (10/20, ±20) | 50% (10/20, ±20) |
| iiv_truth_no_ka | 12 x 3 | `V` | 20 | 20 | 0.25 ± 0.77 | 3.35 | 3.43 | 3.34 | 13.1 | 95% (19/20, ±11) | — |
| iiv_truth_no_ka | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.000685 ± 0.0068 | 0.0296 | 0.0304 | 0.0272 | 0.107 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0112 ± 0.008 | 0.0367 | 0.0359 | 0.0375 | 0.147 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0128 ± 0.0073 | 0.0343 | 0.0326 | 0.0378 | 0.148 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | `CL` | 4 | 20 | -0.0837 ± 0.066 | 0.3 | 0.295 | 0.318 | 1.25 | 100% (20/20, ±8) | — |
| iiv_truth_no_ka | 12 x 6 | `Ka` | 1.2 | 20 | 0.00457 ± 0.011 | 0.0475 | 0.0485 | 0.0627 | 0.246 | 100% (20/20, ±8) | — |
| iiv_truth_no_ka | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00305 ± 0.0016 | 0.00773 | 0.00729 | 0.00759 | 0.0298 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00444 ± 0.0051 | 0.0228 | 0.0229 | 0.0189 | 0.0742 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | `V` | 20 | 20 | -0.21 ± 0.36 | 1.59 | 1.62 | 1.7 | 6.67 | 90% (18/20, ±14) | — |
| iiv_truth_no_ka | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00111 ± 0.0054 | 0.0235 | 0.024 | 0.0241 | 0.0945 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0134 ± 0.0067 | 0.0321 | 0.03 | 0.0327 | 0.128 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0165 ± 0.0058 | 0.0301 | 0.0258 | 0.0333 | 0.13 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 3 | `CL` | 4 | 20 | 0.00734 ± 0.089 | 0.39 | 0.4 | 0.311 | 1.22 | 90% (18/20, ±14) | — |
| iiv_truth_no_ka | 24 x 3 | `Ka` | 1.2 | 20 | 0.0377 ± 0.03 | 0.134 | 0.132 | 0.139 | 0.546 | 100% (20/20, ±8) | — |
| iiv_truth_no_ka | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.0025 ± 0.0018 | 0.00811 | 0.00792 | 0.00828 | 0.0325 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0217 ± 0.015 | 0.068 | 0.0662 | 0.042 | 0.165 | 75% (15/20, ±18) | 25% (5/20, ±18) |
| iiv_truth_no_ka | 24 x 3 | `V` | 20 | 20 | 0.331 ± 0.53 | 2.35 | 2.39 | 2.31 | 9.04 | 95% (19/20, ±11) | — |
| iiv_truth_no_ka | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00284 ± 0.0049 | 0.0215 | 0.0219 | 0.0221 | 0.0865 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00478 ± 0.0056 | 0.0247 | 0.0249 | 0.0295 | 0.116 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00329 ± 0.007 | 0.0309 | 0.0315 | 0.0314 | 0.123 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 6 | `CL` | 4 | 20 | -0.0322 ± 0.054 | 0.236 | 0.24 | 0.242 | 0.947 | 95% (19/20, ±11) | — |
| iiv_truth_no_ka | 24 x 6 | `Ka` | 1.2 | 20 | 0.00325 ± 0.0085 | 0.0373 | 0.0381 | 0.0446 | 0.175 | 100% (20/20, ±8) | — |
| iiv_truth_no_ka | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00196 ± 0.0014 | 0.00621 | 0.00605 | 0.00531 | 0.0208 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00445 ± 0.0033 | 0.0149 | 0.0146 | 0.0133 | 0.0519 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 6 | `V` | 20 | 20 | -0.14 ± 0.27 | 1.19 | 1.21 | 1.3 | 5.08 | 95% (19/20, ±11) | — |
| iiv_truth_no_ka | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00172 ± 0.0045 | 0.0195 | 0.02 | 0.0191 | 0.0748 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00389 ± 0.0047 | 0.0208 | 0.021 | 0.0259 | 0.101 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00297 ± 0.006 | 0.0263 | 0.0268 | 0.0274 | 0.108 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 48 x 6 | `CL` | 4 | 20 | -0.0545 ± 0.043 | 0.195 | 0.192 | 0.175 | 0.686 | 80% (16/20, ±17) | — |
| iiv_truth_no_ka | 48 x 6 | `Ka` | 1.2 | 20 | -0.00175 ± 0.0063 | 0.0273 | 0.028 | 0.0323 | 0.127 | 95% (19/20, ±11) | — |
| iiv_truth_no_ka | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00126 ± 0.001 | 0.00469 | 0.00464 | 0.00385 | 0.0151 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000752 ± 0.002 | 0.00879 | 0.00898 | 0.00954 | 0.0374 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 48 x 6 | `V` | 20 | 20 | -0.0381 ± 0.22 | 0.974 | 0.999 | 0.949 | 3.72 | 100% (20/20, ±8) | — |
| iiv_truth_no_ka | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00206 ± 0.0032 | 0.0141 | 0.0143 | 0.0142 | 0.0558 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.000776 ± 0.0037 | 0.0162 | 0.0167 | 0.0193 | 0.0757 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0016 ± 0.0043 | 0.0189 | 0.0193 | 0.0204 | 0.08 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 3 | `CL` | 4 | 20 | -0.467 ± 0.24 | 1.13 | 1.06 | 0.985 | 3.86 | 90% (18/20, ±14) | — |
| tiny_peripheral_sparse | 12 x 3 | `Q` | 0.05 | 20 | 1.98 ± 0.89 | 4.34 | 3.97 | 4.16 | 16.3 | 50% (10/20, ±20) | — |
| tiny_peripheral_sparse | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00441 ± 0.0025 | 0.0116 | 0.011 | 0.00992 | 0.0389 | 70% (14/20, ±19) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0626 ± 0.013 | 0.0859 | 0.0603 | 0.0394 | 0.154 | 45% (9/20, ±20) | 45% (9/20, ±20) |
| tiny_peripheral_sparse | 12 x 3 | `V` | 20 | 20 | 0.543 ± 0.95 | 4.17 | 4.24 | 1.87 | 7.34 | 60% (12/20, ±20) | — |
| tiny_peripheral_sparse | 12 x 3 | `VP` | 2 | 20 | 7.13e+11 ± 6.1e+11 | 2.75e+12 | 2.72e+12 | 7.51e+14 | 2.94e+15 | 70% (14/20, ±19) | — |
| tiny_peripheral_sparse | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00311 ± 0.012 | 0.0519 | 0.0531 | 0.0426 | 0.167 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0601 ± 0.03 | 0.145 | 0.136 | 0.15 | 0.587 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.018 ± 0.018 | 0.0799 | 0.0798 | 0.0525 | 0.206 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 6 | `CL` | 4 | 20 | -0.094 ± 0.15 | 0.663 | 0.673 | 0.634 | 2.48 | 95% (19/20, ±11) | — |
| tiny_peripheral_sparse | 12 x 6 | `Q` | 0.05 | 20 | 1.93e+08 ± 1.6e+08 | 7.42e+08 | 7.35e+08 | 1.92e+11 | 7.54e+11 | 55% (11/20, ±20) | — |
| tiny_peripheral_sparse | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00115 ± 0.0019 | 0.00821 | 0.00834 | 0.00717 | 0.0281 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.0132 ± 0.0065 | 0.0313 | 0.0292 | 0.0195 | 0.0763 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 6 | `V` | 20 | 20 | -1.61 ± 1.3 | 6.08 | 6.02 | 2.8 | 11 | 60% (12/20, ±20) | — |
| tiny_peripheral_sparse | 12 x 6 | `VP` | 2 | 20 | 3.52e+11 ± 3.4e+11 | 1.53e+12 | 1.52e+12 | 3.51e+14 | 1.38e+15 | 80% (16/20, ±17) | — |
| tiny_peripheral_sparse | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00739 ± 0.0091 | 0.0405 | 0.0408 | 0.0384 | 0.151 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00787 ± 0.016 | 0.0714 | 0.0728 | 0.0697 | 0.273 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0596 ± 0.042 | 0.192 | 0.187 | 0.133 | 0.522 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 24 x 3 | `CL` | 4 | 20 | -0.372 ± 0.2 | 0.946 | 0.892 | 0.6 | 2.35 | 90% (18/20, ±14) | — |
| tiny_peripheral_sparse | 24 x 3 | `Q` | 0.05 | 20 | 6.75 ± 3.6 | 17 | 16 | 15.4 | 60.5 | 65% (13/20, ±19) | — |
| tiny_peripheral_sparse | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00302 ± 0.0016 | 0.00753 | 0.00707 | 0.00794 | 0.0311 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.017 ± 0.016 | 0.0716 | 0.0713 | 0.0379 | 0.149 | 60% (12/20, ±20) | 35% (7/20, ±19) |
| tiny_peripheral_sparse | 24 x 3 | `V` | 20 | 20 | -1.24 ± 0.83 | 3.82 | 3.71 | 2.19 | 8.59 | 85% (17/20, ±15) | — |
| tiny_peripheral_sparse | 24 x 3 | `VP` | 2 | 20 | 2.82e+30 ± 2.8e+30 | 1.26e+31 | 1.26e+31 | 2.82e+33 | 1.1e+34 | 80% (16/20, ±17) | — |
| tiny_peripheral_sparse | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00467 ± 0.0082 | 0.0363 | 0.0369 | 0.0373 | 0.146 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0374 ± 0.018 | 0.0883 | 0.082 | 0.0896 | 0.351 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0404 ± 0.022 | 0.105 | 0.0993 | 0.0728 | 0.285 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | `CL` | 4 | 20 | -0.749 ± 0.22 | 1.2 | 0.962 | 0.636 | 2.49 | 65% (13/20, ±19) | — |
| tiny_peripheral_sparse | 24 x 6 | `Q` | 0.05 | 20 | 2.9e+12 ± 2.9e+12 | 1.3e+13 | 1.3e+13 | 3.05e+15 | 1.2e+16 | 55% (11/20, ±20) | — |
| tiny_peripheral_sparse | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00174 ± 0.0011 | 0.00512 | 0.00494 | 0.00522 | 0.0205 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.0017 ± 0.0035 | 0.0154 | 0.0157 | 0.0146 | 0.0571 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | `V` | 20 | 20 | 0.0725 ± 0.6 | 2.61 | 2.68 | 1.74 | 6.82 | 85% (17/20, ±15) | — |
| tiny_peripheral_sparse | 24 x 6 | `VP` | 2 | 20 | 4.27e+12 ± 4.2e+12 | 1.86e+13 | 1.86e+13 | 4.49e+15 | 1.76e+16 | 85% (17/20, ±15) | — |
| tiny_peripheral_sparse | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00454 ± 0.0078 | 0.0343 | 0.0348 | 0.0297 | 0.116 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0735 ± 0.025 | 0.131 | 0.111 | 0.11 | 0.43 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0161 ± 0.012 | 0.0545 | 0.0534 | 0.0458 | 0.179 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | `CL` | 4 | 20 | -0.366 ± 0.16 | 0.795 | 0.724 | 0.424 | 1.66 | 80% (16/20, ±17) | — |
| tiny_peripheral_sparse | 48 x 6 | `Q` | 0.05 | 20 | 2.64e+09 ± 2.6e+09 | 1.18e+10 | 1.18e+10 | 2.64e+12 | 1.03e+13 | 50% (10/20, ±20) | — |
| tiny_peripheral_sparse | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000724 ± 0.00089 | 0.00394 | 0.00397 | 0.00378 | 0.0148 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00301 ± 0.0028 | 0.0127 | 0.0127 | 0.0103 | 0.0404 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | `V` | 20 | 20 | 0.373 ± 0.26 | 1.21 | 1.18 | 0.966 | 3.79 | 90% (18/20, ±14) | — |
| tiny_peripheral_sparse | 48 x 6 | `VP` | 2 | 20 | 2.55e+14 ± 2.5e+14 | 1.14e+15 | 1.14e+15 | 2.55e+17 | 9.99e+17 | 65% (13/20, ±19) | — |
| tiny_peripheral_sparse | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.000157 ± 0.004 | 0.0173 | 0.0178 | 0.0166 | 0.065 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0304 ± 0.014 | 0.0669 | 0.0611 | 0.049 | 0.192 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.002 ± 0.0058 | 0.0255 | 0.0261 | 0.0209 | 0.0819 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 3 | `CL` | 4 | 20 | 0.0583 ± 0.055 | 0.246 | 0.245 | 0.378 | 1.48 | 100% (20/20, ±8) | — |
| negative_3cmt_on_1cmt | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00414 ± 0.0025 | 0.0118 | 0.0113 | 0.0103 | 0.0406 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.000485 ± 0.019 | 0.0821 | 0.0842 | 0.0854 | 0.335 | 55% (11/20, ±20) | 30% (6/20, ±19) |
| negative_3cmt_on_1cmt | 12 x 3 | `V` | 20 | 20 | -0.793 ± 0.41 | 1.96 | 1.84 | 1.67 | 6.56 | 85% (17/20, ±15) | — |
| negative_3cmt_on_1cmt | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0148 ± 0.008 | 0.038 | 0.0359 | 0.0317 | 0.124 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00258 ± 0.011 | 0.0488 | 0.05 | 0.0486 | 0.19 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0169 ± 0.0075 | 0.0367 | 0.0334 | 0.0386 | 0.151 | 90% (18/20, ±14) | 5% (1/20, ±11) |
| negative_3cmt_on_1cmt | 12 x 6 | `CL` | 4 | 20 | 0.0371 ± 0.058 | 0.254 | 0.258 | 0.357 | 1.4 | 100% (20/20, ±8) | — |
| negative_3cmt_on_1cmt | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00153 ± 0.0017 | 0.0077 | 0.00774 | 0.007 | 0.0274 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00352 ± 0.0042 | 0.0187 | 0.0189 | 0.0202 | 0.0792 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | `V` | 20 | 20 | -0.6 ± 0.39 | 1.81 | 1.75 | 1.65 | 6.46 | 85% (17/20, ±15) | — |
| negative_3cmt_on_1cmt | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00734 ± 0.0068 | 0.0306 | 0.0305 | 0.0271 | 0.106 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00351 ± 0.009 | 0.0394 | 0.0403 | 0.0398 | 0.156 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0105 ± 0.0066 | 0.0308 | 0.0297 | 0.0361 | 0.142 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 3 | `CL` | 4 | 20 | -0.00565 ± 0.066 | 0.286 | 0.294 | 0.267 | 1.05 | 90% (18/20, ±14) | — |
| negative_3cmt_on_1cmt | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00163 ± 0.002 | 0.00907 | 0.00915 | 0.00827 | 0.0324 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0103 ± 0.012 | 0.053 | 0.0533 | 0.0611 | 0.239 | 85% (17/20, ±15) | 15% (3/20, ±15) |
| negative_3cmt_on_1cmt | 24 x 3 | `V` | 20 | 20 | -0.638 ± 0.24 | 1.22 | 1.07 | 1.22 | 4.77 | 90% (18/20, ±14) | — |
| negative_3cmt_on_1cmt | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.000938 ± 0.0056 | 0.0242 | 0.0248 | 0.0245 | 0.0962 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00687 ± 0.0074 | 0.0329 | 0.033 | 0.0332 | 0.13 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00789 ± 0.0065 | 0.0296 | 0.0293 | 0.033 | 0.129 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | `CL` | 4 | 20 | -0.0188 ± 0.059 | 0.256 | 0.262 | 0.257 | 1.01 | 95% (19/20, ±11) | — |
| negative_3cmt_on_1cmt | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00113 ± 0.001 | 0.00453 | 0.0045 | 0.00509 | 0.02 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00225 ± 0.0029 | 0.0127 | 0.0128 | 0.0143 | 0.0561 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | `V` | 20 | 20 | -0.596 ± 0.23 | 1.18 | 1.05 | 1.19 | 4.66 | 90% (18/20, ±14) | — |
| negative_3cmt_on_1cmt | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00126 ± 0.005 | 0.0219 | 0.0225 | 0.0201 | 0.0789 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00786 ± 0.0071 | 0.0318 | 0.0316 | 0.0294 | 0.115 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00615 ± 0.007 | 0.031 | 0.0312 | 0.0268 | 0.105 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | `CL` | 4 | 20 | 0.00659 ± 0.031 | 0.135 | 0.139 | 0.178 | 0.696 | 100% (20/20, ±8) | — |
| negative_3cmt_on_1cmt | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000702 ± 0.00071 | 0.00319 | 0.00319 | 0.00375 | 0.0147 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00103 ± 0.0021 | 0.00913 | 0.00931 | 0.0105 | 0.041 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | `V` | 20 | 20 | -0.301 ± 0.096 | 0.514 | 0.428 | 0.895 | 3.51 | 100% (20/20, ±8) | — |
| negative_3cmt_on_1cmt | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0046 ± 0.0041 | 0.0184 | 0.0182 | 0.0143 | 0.056 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00153 ± 0.0046 | 0.0203 | 0.0208 | 0.0195 | 0.0765 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0013 ± 0.0041 | 0.0178 | 0.0182 | 0.0205 | 0.0803 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 3 | `CL` | 4 | 20 | -0.854 ± 0.17 | 1.14 | 0.775 | 0.0819 | 0.321 | 20% (4/20, ±17) | — |
| absorption_truth_transit | 12 x 3 | `KTR` | 1.5 | 20 | -0.399 ± 0.11 | 0.613 | 0.478 | 0.0467 | 0.183 | 10% (2/20, ±14) | — |
| absorption_truth_transit | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.0033 ± 0.0027 | 0.0121 | 0.0119 | 0.00233 | 0.00914 | 15% (3/20, ±15) | 15% (3/20, ±15) |
| absorption_truth_transit | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0615 ± 0.016 | 0.0919 | 0.07 | 0.00043 | 0.00169 | 5% (1/20, ±11) | 70% (14/20, ±19) |
| absorption_truth_transit | 12 x 3 | `V` | 20 | 20 | 2.33 ± 1.5 | 7.05 | 6.82 | 0.598 | 2.34 | 20% (4/20, ±17) | — |
| absorption_truth_transit | 12 x 3 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | 0.0797 ± 0.028 | 0.145 | 0.125 | 0.00654 | 0.0256 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 3 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | -0.0323 ± 0.026 | 0.118 | 0.117 | 0.00707 | 0.0277 | 25% (5/20, ±18) | 10% (2/20, ±14) |
| absorption_truth_transit | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00492 ± 0.019 | 0.0827 | 0.0847 | 0.00763 | 0.0299 | 20% (4/20, ±17) | 10% (2/20, ±14) |
| absorption_truth_transit | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0422 ± 0.021 | 0.102 | 0.0953 | 0.00682 | 0.0267 | 15% (3/20, ±15) | 10% (2/20, ±14) |
| absorption_truth_transit | 12 x 3 | `omega_variance[ETA_KA]` | 0.16 | 20 | 0.174 ± 0.065 | 0.331 | 0.29 | 0.0129 | 0.0505 | 10% (2/20, ±14) | 25% (5/20, ±18) |
| absorption_truth_transit | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0538 ± 0.03 | 0.141 | 0.134 | 0.0123 | 0.0482 | 20% (4/20, ±17) | 10% (2/20, ±14) |
| absorption_truth_transit | 12 x 6 | `CL` | 4 | 20 | -0.147 ± 0.068 | 0.33 | 0.303 | 0.303 | 1.19 | 90% (18/20, ±14) | — |
| absorption_truth_transit | 12 x 6 | `KTR` | 1.5 | 20 | 0.000195 ± 0.045 | 0.195 | 0.2 | 0.177 | 0.693 | 90% (18/20, ±14) | — |
| absorption_truth_transit | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000623 ± 0.0019 | 0.00833 | 0.00853 | 0.00874 | 0.0343 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.0109 ± 0.0055 | 0.0262 | 0.0244 | 0.0249 | 0.0978 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 6 | `V` | 20 | 20 | -0.477 ± 0.36 | 1.66 | 1.63 | 1.9 | 7.44 | 95% (19/20, ±11) | — |
| absorption_truth_transit | 12 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | -0.00186 ± 0.0065 | 0.0284 | 0.0291 | 0.0334 | 0.131 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | -0.00603 ± 0.0094 | 0.0415 | 0.0421 | 0.0432 | 0.169 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.013 ± 0.0055 | 0.0271 | 0.0244 | 0.0267 | 0.105 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0181 ± 0.0079 | 0.0389 | 0.0353 | 0.0321 | 0.126 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 6 | `omega_variance[ETA_KA]` | 0.16 | 20 | 0.00319 ± 0.015 | 0.0669 | 0.0686 | 0.072 | 0.282 | 80% (16/20, ±17) | 5% (1/20, ±11) |
| absorption_truth_transit | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00398 ± 0.013 | 0.0548 | 0.0561 | 0.045 | 0.177 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 3 | `CL` | 4 | 20 | -1.12 ± 0.11 | 1.22 | 0.483 | 0.0252 | 0.0989 | 5% (1/20, ±11) | — |
| absorption_truth_transit | 24 x 3 | `KTR` | 1.5 | 20 | -0.577 ± 0.046 | 0.61 | 0.204 | 0.0152 | 0.0594 | 5% (1/20, ±11) | — |
| absorption_truth_transit | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.000381 ± 0.0011 | 0.00483 | 0.00494 | 0.00142 | 0.00556 | 5% (1/20, ±11) | 15% (3/20, ±15) |
| absorption_truth_transit | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0523 ± 0.0099 | 0.0679 | 0.0444 | 0.0132 | 0.0518 | 10% (2/20, ±14) | 35% (7/20, ±19) |
| absorption_truth_transit | 24 x 3 | `V` | 20 | 20 | 1.28 ± 1.3 | 5.73 | 5.73 | 0.197 | 0.771 | 10% (2/20, ±14) | — |
| absorption_truth_transit | 24 x 3 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | 0.0955 ± 0.023 | 0.139 | 0.104 | 0.00721 | 0.0283 | 5% (1/20, ±11) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 3 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | -0.0273 ± 0.017 | 0.08 | 0.0772 | 0.00491 | 0.0192 | 15% (3/20, ±15) | 15% (3/20, ±15) |
| absorption_truth_transit | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00673 ± 0.013 | 0.056 | 0.057 | 0.00803 | 0.0315 | 15% (3/20, ±15) | 15% (3/20, ±15) |
| absorption_truth_transit | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0569 ± 0.018 | 0.0965 | 0.0799 | 0.00445 | 0.0174 | 15% (3/20, ±15) | 15% (3/20, ±15) |
| absorption_truth_transit | 24 x 3 | `omega_variance[ETA_KA]` | 0.16 | 20 | 0.15 ± 0.034 | 0.212 | 0.153 | 0.0107 | 0.042 | 10% (2/20, ±14) | 10% (2/20, ±14) |
| absorption_truth_transit | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0065 ± 0.017 | 0.0743 | 0.076 | 0.00702 | 0.0275 | 20% (4/20, ±17) | 10% (2/20, ±14) |
| absorption_truth_transit | 24 x 6 | `CL` | 4 | 20 | -0.0272 ± 0.051 | 0.223 | 0.227 | 0.236 | 0.927 | 100% (20/20, ±8) | — |
| absorption_truth_transit | 24 x 6 | `KTR` | 1.5 | 20 | 0.00688 ± 0.031 | 0.135 | 0.138 | 0.124 | 0.485 | 90% (18/20, ±14) | — |
| absorption_truth_transit | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00172 ± 0.0012 | 0.00561 | 0.00547 | 0.00594 | 0.0233 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00581 ± 0.0037 | 0.017 | 0.0164 | 0.0176 | 0.0691 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 6 | `V` | 20 | 20 | -0.33 ± 0.27 | 1.22 | 1.2 | 1.34 | 5.26 | 95% (19/20, ±11) | — |
| absorption_truth_transit | 24 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | 0.000433 ± 0.0047 | 0.0203 | 0.0209 | 0.0244 | 0.0955 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | -0.00165 ± 0.0066 | 0.029 | 0.0297 | 0.0293 | 0.115 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00345 ± 0.0043 | 0.019 | 0.0191 | 0.0205 | 0.0804 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00919 ± 0.0048 | 0.023 | 0.0217 | 0.025 | 0.0979 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 6 | `omega_variance[ETA_KA]` | 0.16 | 20 | -0.0057 ± 0.011 | 0.0482 | 0.0491 | 0.0479 | 0.188 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0025 ± 0.0084 | 0.0369 | 0.0378 | 0.0327 | 0.128 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| absorption_truth_transit | 48 x 6 | `CL` | 4 | 20 | -0.0166 ± 0.037 | 0.164 | 0.168 | 0.174 | 0.682 | 100% (20/20, ±8) | — |
| absorption_truth_transit | 48 x 6 | `KTR` | 1.5 | 20 | 0.0398 ± 0.02 | 0.0977 | 0.0915 | 0.0922 | 0.362 | 95% (19/20, ±11) | — |
| absorption_truth_transit | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000196 ± 0.00098 | 0.00427 | 0.00438 | 0.00411 | 0.0161 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| absorption_truth_transit | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00408 ± 0.002 | 0.00966 | 0.00899 | 0.0121 | 0.0475 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 48 x 6 | `V` | 20 | 20 | -0.214 ± 0.24 | 1.09 | 1.09 | 0.962 | 3.77 | 90% (18/20, ±14) | — |
| absorption_truth_transit | 48 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | -0.00154 ± 0.0039 | 0.0169 | 0.0173 | 0.0183 | 0.0718 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 48 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | 0.00492 ± 0.0055 | 0.0245 | 0.0247 | 0.0212 | 0.083 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| absorption_truth_transit | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00117 ± 0.0031 | 0.0137 | 0.014 | 0.015 | 0.0587 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| absorption_truth_transit | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00228 ± 0.0049 | 0.0214 | 0.0218 | 0.019 | 0.0745 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| absorption_truth_transit | 48 x 6 | `omega_variance[ETA_KA]` | 0.16 | 20 | 0.00396 ± 0.0087 | 0.0382 | 0.039 | 0.0357 | 0.14 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| absorption_truth_transit | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.000334 ± 0.0063 | 0.0274 | 0.0281 | 0.0231 | 0.0904 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 3 | `CL` | 4 | 20 | 0.336 ± 0.28 | 1.28 | 1.27 | 0.612 | 2.4 | 70% (14/20, ±19) | — |
| weak_iiv_ka_near_boundary | 12 x 3 | `Ka` | 1.2 | 20 | 0.374 ± 0.23 | 1.07 | 1.03 | 0.461 | 1.81 | 85% (17/20, ±15) | — |
| weak_iiv_ka_near_boundary | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00915 ± 0.0022 | 0.0133 | 0.00994 | 0.00834 | 0.0327 | 70% (14/20, ±19) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.061 ± 0.015 | 0.0899 | 0.0677 | 0.0349 | 0.137 | 25% (5/20, ±18) | 65% (13/20, ±19) |
| weak_iiv_ka_near_boundary | 12 x 3 | `V` | 20 | 20 | 3.77 ± 1.8 | 8.71 | 8.06 | 4.6 | 18 | 70% (14/20, ±19) | — |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | 0.212 ± 0.085 | 0.428 | 0.381 | 0.1 | 0.393 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | 0.2 ± 0.072 | 0.374 | 0.324 | 0.0871 | 0.341 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.0838 ± 0.037 | 0.183 | 0.167 | 0.0645 | 0.253 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.101 ± 0.038 | 0.194 | 0.17 | 0.0789 | 0.309 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_variance[ETA_KA]` | 0.01 | 20 | 0.428 ± 0.18 | 0.879 | 0.788 | 0.152 | 0.594 | 90% (18/20, ±14) | 40% (8/20, ±20) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0931 ± 0.033 | 0.171 | 0.147 | 0.0898 | 0.352 | 80% (16/20, ±17) | 10% (2/20, ±14) |
| weak_iiv_ka_near_boundary | 12 x 6 | `CL` | 4 | 20 | 0.0666 ± 0.088 | 0.388 | 0.393 | 0.351 | 1.37 | 95% (19/20, ±11) | — |
| weak_iiv_ka_near_boundary | 12 x 6 | `Ka` | 1.2 | 20 | 0.024 ± 0.013 | 0.0634 | 0.0602 | 0.0735 | 0.288 | 95% (19/20, ±11) | — |
| weak_iiv_ka_near_boundary | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00204 ± 0.0022 | 0.00972 | 0.00975 | 0.00766 | 0.03 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.0153 ± 0.0042 | 0.0239 | 0.0188 | 0.0222 | 0.087 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 6 | `V` | 20 | 20 | 0.498 ± 0.43 | 1.95 | 1.93 | 1.9 | 7.44 | 95% (19/20, ±11) | — |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | 0.00355 ± 0.0044 | 0.0194 | 0.0196 | 0.0191 | 0.0747 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | 0.00356 ± 0.0038 | 0.0171 | 0.0172 | 0.0192 | 0.0754 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0119 ± 0.0079 | 0.0364 | 0.0353 | 0.0295 | 0.116 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00192 ± 0.0072 | 0.0313 | 0.032 | 0.0375 | 0.147 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_variance[ETA_KA]` | 0.01 | 20 | 0.00194 ± 0.0026 | 0.0115 | 0.0117 | 0.0144 | 0.0565 | 90% (18/20, ±14) | 35% (7/20, ±19) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.000651 ± 0.01 | 0.0435 | 0.0446 | 0.0427 | 0.167 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 3 | `CL` | 4 | 20 | 0.0333 ± 0.12 | 0.517 | 0.529 | 0.441 | 1.73 | 95% (19/20, ±11) | — |
| weak_iiv_ka_near_boundary | 24 x 3 | `Ka` | 1.2 | 20 | 0.0592 ± 0.058 | 0.261 | 0.26 | 0.256 | 1 | 95% (19/20, ±11) | — |
| weak_iiv_ka_near_boundary | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00484 ± 0.0014 | 0.00776 | 0.00622 | 0.00723 | 0.0283 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0633 ± 0.011 | 0.0784 | 0.0475 | 0.0239 | 0.0937 | 35% (7/20, ±19) | 60% (12/20, ±20) |
| weak_iiv_ka_near_boundary | 24 x 3 | `V` | 20 | 20 | 0.777 ± 0.86 | 3.83 | 3.85 | 3.72 | 14.6 | 95% (19/20, ±11) | — |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | 0.076 ± 0.048 | 0.221 | 0.213 | 0.0591 | 0.232 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | 0.0658 ± 0.033 | 0.159 | 0.149 | 0.0611 | 0.24 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.0373 ± 0.027 | 0.124 | 0.121 | 0.0452 | 0.177 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0527 ± 0.033 | 0.153 | 0.147 | 0.0591 | 0.232 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_variance[ETA_KA]` | 0.01 | 20 | 0.112 ± 0.064 | 0.302 | 0.287 | 0.0588 | 0.23 | 85% (17/20, ±15) | 30% (6/20, ±19) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0451 ± 0.021 | 0.1 | 0.0918 | 0.0836 | 0.328 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 6 | `CL` | 4 | 20 | 0.045 ± 0.05 | 0.223 | 0.224 | 0.253 | 0.99 | 100% (20/20, ±8) | — |
| weak_iiv_ka_near_boundary | 24 x 6 | `Ka` | 1.2 | 20 | 0.00448 ± 0.012 | 0.0503 | 0.0515 | 0.0519 | 0.203 | 95% (19/20, ±11) | — |
| weak_iiv_ka_near_boundary | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00123 ± 0.0012 | 0.00527 | 0.00525 | 0.00533 | 0.0209 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.0123 ± 0.0038 | 0.0206 | 0.017 | 0.017 | 0.0666 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 6 | `V` | 20 | 20 | -0.134 ± 0.26 | 1.12 | 1.14 | 1.36 | 5.34 | 100% (20/20, ±8) | — |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | 0.00204 ± 0.0034 | 0.0149 | 0.0151 | 0.0139 | 0.0545 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | 0.00468 ± 0.0038 | 0.0172 | 0.017 | 0.0151 | 0.0591 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00571 ± 0.0057 | 0.0255 | 0.0255 | 0.0218 | 0.0856 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00172 ± 0.0061 | 0.0266 | 0.0273 | 0.0276 | 0.108 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_variance[ETA_KA]` | 0.01 | 20 | 0.00165 ± 0.0019 | 0.00824 | 0.00828 | 0.0119 | 0.0465 | 85% (17/20, ±15) | 20% (4/20, ±17) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.00771 ± 0.0087 | 0.0387 | 0.0389 | 0.0333 | 0.13 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 48 x 6 | `CL` | 4 | 20 | -0.0238 ± 0.034 | 0.15 | 0.152 | 0.171 | 0.67 | 95% (19/20, ±11) | — |
| weak_iiv_ka_near_boundary | 48 x 6 | `Ka` | 1.2 | 20 | 0.00957 ± 0.0073 | 0.0331 | 0.0326 | 0.0376 | 0.148 | 95% (19/20, ±11) | — |
| weak_iiv_ka_near_boundary | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.000403 ± 0.00098 | 0.00429 | 0.00438 | 0.00392 | 0.0154 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.0018 ± 0.0023 | 0.0102 | 0.0103 | 0.0119 | 0.0466 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 48 x 6 | `V` | 20 | 20 | -0.0834 ± 0.16 | 0.705 | 0.719 | 0.944 | 3.7 | 100% (20/20, ±8) | — |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | 0.00201 ± 0.0023 | 0.0101 | 0.0101 | 0.00971 | 0.038 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | 0.00166 ± 0.0027 | 0.012 | 0.0122 | 0.0105 | 0.0411 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00401 ± 0.0036 | 0.0163 | 0.0162 | 0.0145 | 0.0568 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00498 ± 0.0041 | 0.0185 | 0.0183 | 0.0183 | 0.0717 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_variance[ETA_KA]` | 0.01 | 20 | -0.000295 ± 0.0024 | 0.0105 | 0.0108 | 0.00804 | 0.0315 | 60% (12/20, ±20) | 30% (6/20, ±19) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.000861 ± 0.0055 | 0.0239 | 0.0245 | 0.0221 | 0.0866 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 3 | `CL` | 4 | 20 | 0.0213 ± 0.1 | 0.442 | 0.453 | 0.327 | 1.28 | 85% (17/20, ±15) | — |
| iiv_v_vs_proportional_sparse | 12 x 3 | `SIGMA_PROP` | 0.15 | 20 | -0.00531 ± 0.0052 | 0.0232 | 0.0231 | 0.0247 | 0.0968 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 3 | `V` | 20 | 20 | 0.144 ± 0.26 | 1.12 | 1.14 | 1.07 | 4.19 | 100% (20/20, ±8) | — |
| iiv_v_vs_proportional_sparse | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 20 | -0.00429 ± 0.0045 | 0.0201 | 0.0202 | 0.0153 | 0.0601 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0183 ± 0.0079 | 0.039 | 0.0354 | 0.0336 | 0.132 | 70% (14/20, ±19) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 3 | `omega_variance[ETA_V]` | 0.0225 | 20 | -0.00701 ± 0.0024 | 0.0127 | 0.0109 | 0.0132 | 0.0517 | 75% (15/20, ±18) | 25% (5/20, ±18) |
| iiv_v_vs_proportional_sparse | 12 x 6 | `CL` | 4 | 20 | 0.00705 ± 0.1 | 0.444 | 0.456 | 0.319 | 1.25 | 85% (17/20, ±15) | — |
| iiv_v_vs_proportional_sparse | 12 x 6 | `SIGMA_PROP` | 0.15 | 20 | -0.000586 ± 0.0035 | 0.0152 | 0.0155 | 0.0149 | 0.0585 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 6 | `V` | 20 | 20 | 0.06 ± 0.23 | 1.01 | 1.03 | 0.989 | 3.88 | 95% (19/20, ±11) | — |
| iiv_v_vs_proportional_sparse | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 20 | -0.00468 ± 0.0035 | 0.016 | 0.0157 | 0.014 | 0.055 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0176 ± 0.007 | 0.0352 | 0.0312 | 0.0321 | 0.126 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 6 | `omega_variance[ETA_V]` | 0.0225 | 20 | -0.00516 ± 0.0027 | 0.0127 | 0.0119 | 0.0114 | 0.0448 | 80% (16/20, ±17) | 5% (1/20, ±11) |
| iiv_v_vs_proportional_sparse | 24 x 3 | `CL` | 4 | 20 | 0.0184 ± 0.059 | 0.26 | 0.266 | 0.249 | 0.976 | 90% (18/20, ±14) | — |
| iiv_v_vs_proportional_sparse | 24 x 3 | `SIGMA_PROP` | 0.15 | 20 | 0.00495 ± 0.0039 | 0.0179 | 0.0176 | 0.0198 | 0.0777 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 24 x 3 | `V` | 20 | 20 | -0.106 ± 0.13 | 0.588 | 0.593 | 0.779 | 3.05 | 100% (20/20, ±8) | — |
| iiv_v_vs_proportional_sparse | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 20 | -0.00501 ± 0.0031 | 0.0146 | 0.014 | 0.0121 | 0.0474 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00825 ± 0.0075 | 0.0336 | 0.0334 | 0.0271 | 0.106 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 24 x 3 | `omega_variance[ETA_V]` | 0.0225 | 20 | -0.00701 ± 0.002 | 0.0111 | 0.00884 | 0.0107 | 0.0419 | 85% (17/20, ±15) | 15% (3/20, ±15) |
| iiv_v_vs_proportional_sparse | 24 x 6 | `CL` | 4 | 20 | 0.0154 ± 0.06 | 0.26 | 0.266 | 0.243 | 0.951 | 90% (18/20, ±14) | — |
| iiv_v_vs_proportional_sparse | 24 x 6 | `SIGMA_PROP` | 0.15 | 20 | 0.0028 ± 0.0025 | 0.0111 | 0.0111 | 0.011 | 0.0431 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 24 x 6 | `V` | 20 | 20 | -0.163 ± 0.11 | 0.497 | 0.482 | 0.719 | 2.82 | 100% (20/20, ±8) | — |
| iiv_v_vs_proportional_sparse | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 20 | -0.0037 ± 0.003 | 0.0135 | 0.0133 | 0.011 | 0.043 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00731 ± 0.0071 | 0.0316 | 0.0316 | 0.0258 | 0.101 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 24 x 6 | `omega_variance[ETA_V]` | 0.0225 | 20 | -0.00344 ± 0.0022 | 0.0102 | 0.0099 | 0.00935 | 0.0366 | 75% (15/20, ±18) | 5% (1/20, ±11) |
| iiv_v_vs_proportional_sparse | 48 x 6 | `CL` | 4 | 20 | 0.0156 ± 0.049 | 0.214 | 0.219 | 0.172 | 0.674 | 90% (18/20, ±14) | — |
| iiv_v_vs_proportional_sparse | 48 x 6 | `SIGMA_PROP` | 0.15 | 20 | 0.00256 ± 0.0013 | 0.00613 | 0.00572 | 0.0078 | 0.0306 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 48 x 6 | `V` | 20 | 20 | -0.0378 ± 0.11 | 0.482 | 0.493 | 0.519 | 2.03 | 100% (20/20, ±8) | — |
| iiv_v_vs_proportional_sparse | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 20 | -0.00197 ± 0.0021 | 0.00936 | 0.00939 | 0.00785 | 0.0308 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00892 ± 0.0033 | 0.0169 | 0.0147 | 0.0179 | 0.0702 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 48 x 6 | `omega_variance[ETA_V]` | 0.0225 | 20 | -0.00271 ± 0.0016 | 0.00741 | 0.00708 | 0.00682 | 0.0267 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 12 x 3 | `CL` | 4 | 20 | -0.988 ± 0.33 | 1.73 | 1.46 | 0.753 | 2.95 | 65% (13/20, ±19) | — |
| deep_peripheral_extrapolation | 12 x 3 | `Q` | 0.3 | 20 | 0.957 ± 0.26 | 1.5 | 1.18 | 0.589 | 2.31 | 50% (10/20, ±20) | — |
| deep_peripheral_extrapolation | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00442 ± 0.0023 | 0.0109 | 0.0102 | 0.00915 | 0.0358 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0762 ± 0.012 | 0.0913 | 0.0516 | 0.0119 | 0.0468 | 15% (3/20, ±15) | 80% (16/20, ±17) |
| deep_peripheral_extrapolation | 12 x 3 | `V` | 20 | 20 | -0.388 ± 0.4 | 1.77 | 1.78 | 1.77 | 6.93 | 95% (19/20, ±11) | — |
| deep_peripheral_extrapolation | 12 x 3 | `VP` | 60 | 20 | 1.53e+14 ± 1.5e+14 | 6.83e+14 | 6.83e+14 | 1.61e+17 | 6.33e+17 | 75% (15/20, ±18) | — |
| deep_peripheral_extrapolation | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.0176 ± 0.011 | 0.0529 | 0.0511 | 0.0539 | 0.211 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.173 ± 0.06 | 0.313 | 0.267 | 0.278 | 1.09 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.00357 ± 0.01 | 0.044 | 0.045 | 0.0397 | 0.156 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | `CL` | 4 | 20 | -0.138 ± 0.25 | 1.09 | 1.11 | 0.434 | 1.7 | 80% (16/20, ±17) | — |
| deep_peripheral_extrapolation | 12 x 6 | `Q` | 0.3 | 20 | 7.88e+07 ± 7.9e+07 | 3.52e+08 | 3.52e+08 | 8.28e+10 | 3.24e+11 | 40% (8/20, ±20) | — |
| deep_peripheral_extrapolation | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00303 ± 0.0014 | 0.00667 | 0.00609 | 0.00713 | 0.0279 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00723 ± 0.0053 | 0.0241 | 0.0236 | 0.0224 | 0.0879 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | `V` | 20 | 20 | -1.03 ± 0.84 | 3.83 | 3.78 | 2.19 | 8.58 | 90% (18/20, ±14) | — |
| deep_peripheral_extrapolation | 12 x 6 | `VP` | 60 | 20 | 2.19e+10 ± 1.6e+10 | 7.24e+10 | 7.07e+10 | 2.31e+13 | 9.04e+13 | 50% (10/20, ±20) | — |
| deep_peripheral_extrapolation | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.0059 ± 0.0058 | 0.026 | 0.026 | 0.0345 | 0.135 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0354 ± 0.033 | 0.147 | 0.147 | 0.0992 | 0.389 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0198 ± 0.022 | 0.0992 | 0.0997 | 0.0722 | 0.283 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 24 x 3 | `CL` | 4 | 20 | -0.607 ± 0.26 | 1.29 | 1.16 | 1.09 | 4.26 | 75% (15/20, ±18) | — |
| deep_peripheral_extrapolation | 24 x 3 | `Q` | 0.3 | 20 | 1.46 ± 0.61 | 3.03 | 2.72 | 1.39 | 5.44 | 75% (15/20, ±18) | — |
| deep_peripheral_extrapolation | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00223 ± 0.0016 | 0.00745 | 0.00729 | 0.00739 | 0.029 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0401 ± 0.017 | 0.0847 | 0.0765 | 0.0456 | 0.179 | 50% (10/20, ±20) | 40% (8/20, ±20) |
| deep_peripheral_extrapolation | 24 x 3 | `V` | 20 | 20 | -0.712 ± 0.57 | 2.6 | 2.57 | 1.37 | 5.37 | 95% (19/20, ±11) | — |
| deep_peripheral_extrapolation | 24 x 3 | `VP` | 60 | 20 | 7.24e+40 ± 7.2e+40 | 3.24e+41 | 3.24e+41 | 7.24e+43 | 2.84e+44 | 65% (13/20, ±19) | — |
| deep_peripheral_extrapolation | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00273 ± 0.011 | 0.0474 | 0.0486 | 0.0338 | 0.132 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0821 ± 0.037 | 0.18 | 0.164 | 0.157 | 0.616 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0137 ± 0.014 | 0.0622 | 0.0623 | 0.0307 | 0.12 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | `CL` | 4 | 20 | -0.016 ± 0.15 | 0.662 | 0.679 | 0.565 | 2.21 | 90% (18/20, ±14) | — |
| deep_peripheral_extrapolation | 24 x 6 | `Q` | 0.3 | 20 | 1.7e+19 ± 1.7e+19 | 7.6e+19 | 7.6e+19 | 1.7e+22 | 6.66e+22 | 65% (13/20, ±19) | — |
| deep_peripheral_extrapolation | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00202 ± 0.00084 | 0.00418 | 0.00376 | 0.00499 | 0.0196 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00361 ± 0.0033 | 0.015 | 0.0149 | 0.0154 | 0.0602 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | `V` | 20 | 20 | -0.222 ± 0.33 | 1.43 | 1.45 | 1.73 | 6.79 | 90% (18/20, ±14) | — |
| deep_peripheral_extrapolation | 24 x 6 | `VP` | 60 | 20 | 7.09e+09 ± 6.6e+09 | 2.98e+10 | 2.97e+10 | 7.08e+12 | 2.78e+13 | 40% (8/20, ±20) | — |
| deep_peripheral_extrapolation | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -8.54e-05 ± 0.0025 | 0.0108 | 0.011 | 0.0202 | 0.0793 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.000131 ± 0.013 | 0.056 | 0.0575 | 0.0489 | 0.192 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.00132 ± 0.0079 | 0.0346 | 0.0355 | 0.0351 | 0.138 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | `CL` | 4 | 20 | -0.263 ± 0.19 | 0.872 | 0.853 | 0.491 | 1.92 | 75% (15/20, ±18) | — |
| deep_peripheral_extrapolation | 48 x 6 | `Q` | 0.3 | 20 | 3.06e+17 ± 3.1e+17 | 1.37e+18 | 1.37e+18 | 3.06e+20 | 1.2e+21 | 75% (15/20, ±18) | — |
| deep_peripheral_extrapolation | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000345 ± 0.00059 | 0.00261 | 0.00266 | 0.00361 | 0.0142 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00176 ± 0.003 | 0.0134 | 0.0136 | 0.0111 | 0.0434 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | `V` | 20 | 20 | -0.227 ± 0.23 | 1.02 | 1.02 | 1.11 | 4.37 | 95% (19/20, ±11) | — |
| deep_peripheral_extrapolation | 48 x 6 | `VP` | 60 | 20 | 1.01e+24 ± 1e+24 | 4.5e+24 | 4.5e+24 | 1.01e+27 | 3.94e+27 | 55% (11/20, ±20) | — |
| deep_peripheral_extrapolation | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00118 ± 0.0031 | 0.0137 | 0.014 | 0.016 | 0.0628 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0284 ± 0.018 | 0.085 | 0.0822 | 0.0538 | 0.211 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0038 ± 0.0053 | 0.0236 | 0.0239 | 0.0224 | 0.088 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| blq_censored_1cmt | 12 x 3 | `CL` | 4 | 20 | -0.0734 ± 0.11 | 0.466 | 0.473 | 0.3 | 1.18 | 75% (15/20, ±18) | — |
| blq_censored_1cmt | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.0084 ± 0.0061 | 0.0277 | 0.0271 | 0.0207 | 0.081 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| blq_censored_1cmt | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0061 ± 0.017 | 0.0728 | 0.0745 | 0.0808 | 0.317 | 80% (16/20, ±17) | 10% (2/20, ±14) |
| blq_censored_1cmt | 12 x 3 | `V` | 20 | 20 | -0.451 ± 0.37 | 1.67 | 1.64 | 1.65 | 6.45 | 90% (18/20, ±14) | — |
| blq_censored_1cmt | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00879 ± 0.013 | 0.0564 | 0.0572 | 0.0301 | 0.118 | 70% (14/20, ±19) | 5% (1/20, ±11) |
| blq_censored_1cmt | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0187 ± 0.012 | 0.0535 | 0.0515 | 0.0352 | 0.138 | 75% (15/20, ±18) | 5% (1/20, ±11) |
| blq_censored_1cmt | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.00524 ± 0.014 | 0.0632 | 0.0646 | 0.044 | 0.172 | 80% (16/20, ±17) | 15% (3/20, ±15) |
| blq_censored_1cmt | 12 x 6 | `CL` | 4 | 20 | -0.047 ± 0.085 | 0.373 | 0.38 | 0.301 | 1.18 | 90% (18/20, ±14) | — |
| blq_censored_1cmt | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00889 ± 0.0023 | 0.0135 | 0.0105 | 0.0107 | 0.0421 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| blq_censored_1cmt | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.0037 ± 0.0041 | 0.0182 | 0.0183 | 0.0213 | 0.0835 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| blq_censored_1cmt | 12 x 6 | `V` | 20 | 20 | -0.742 ± 0.28 | 1.44 | 1.27 | 1.72 | 6.73 | 100% (20/20, ±8) | — |
| blq_censored_1cmt | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00362 ± 0.0073 | 0.0319 | 0.0325 | 0.0257 | 0.101 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| blq_censored_1cmt | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0216 ± 0.0062 | 0.0346 | 0.0278 | 0.0296 | 0.116 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| blq_censored_1cmt | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 4.58e-06 ± 0.009 | 0.0392 | 0.0402 | 0.0405 | 0.159 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| blq_censored_1cmt | 24 x 3 | `CL` | 4 | 20 | -0.0221 ± 0.057 | 0.249 | 0.255 | 0.239 | 0.936 | 95% (19/20, ±11) | — |
| blq_censored_1cmt | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.000509 ± 0.0041 | 0.0178 | 0.0183 | 0.0143 | 0.0562 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| blq_censored_1cmt | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0324 ± 0.012 | 0.0626 | 0.0549 | 0.132 | 0.517 | 90% (18/20, ±14) | 10% (2/20, ±14) |
| blq_censored_1cmt | 24 x 3 | `V` | 20 | 20 | -0.347 ± 0.14 | 0.696 | 0.618 | 1.23 | 4.81 | 100% (20/20, ±8) | — |
| blq_censored_1cmt | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00155 ± 0.0042 | 0.0183 | 0.0187 | 0.0215 | 0.0844 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| blq_censored_1cmt | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0131 ± 0.0062 | 0.0299 | 0.0276 | 0.0268 | 0.105 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| blq_censored_1cmt | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00316 ± 0.0067 | 0.0295 | 0.0301 | 0.0306 | 0.12 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| blq_censored_1cmt | 24 x 6 | `CL` | 4 | 20 | -0.0372 ± 0.048 | 0.212 | 0.214 | 0.234 | 0.916 | 95% (19/20, ±11) | — |
| blq_censored_1cmt | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00222 ± 0.0021 | 0.00937 | 0.00934 | 0.00761 | 0.0298 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| blq_censored_1cmt | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00115 ± 0.0038 | 0.0165 | 0.0169 | 0.015 | 0.0587 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| blq_censored_1cmt | 24 x 6 | `V` | 20 | 20 | -0.317 ± 0.15 | 0.734 | 0.679 | 1.21 | 4.76 | 100% (20/20, ±8) | — |
| blq_censored_1cmt | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0034 ± 0.0038 | 0.017 | 0.017 | 0.0182 | 0.0713 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| blq_censored_1cmt | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00876 ± 0.0054 | 0.0253 | 0.0243 | 0.0246 | 0.0965 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| blq_censored_1cmt | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00584 ± 0.0064 | 0.0285 | 0.0286 | 0.0268 | 0.105 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| blq_censored_1cmt | 48 x 6 | `CL` | 4 | 20 | -0.0833 ± 0.031 | 0.159 | 0.139 | 0.167 | 0.656 | 85% (17/20, ±15) | — |
| blq_censored_1cmt | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00126 ± 0.0018 | 0.00811 | 0.00823 | 0.00536 | 0.021 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| blq_censored_1cmt | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -1.88e-06 ± 0.003 | 0.0132 | 0.0136 | 0.0105 | 0.0413 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| blq_censored_1cmt | 48 x 6 | `V` | 20 | 20 | -0.313 ± 0.13 | 0.65 | 0.585 | 0.867 | 3.4 | 100% (20/20, ±8) | — |
| blq_censored_1cmt | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00162 ± 0.0031 | 0.0136 | 0.0139 | 0.0133 | 0.052 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| blq_censored_1cmt | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00526 ± 0.0044 | 0.0199 | 0.0197 | 0.0181 | 0.071 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| blq_censored_1cmt | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00453 ± 0.0054 | 0.0239 | 0.0241 | 0.0193 | 0.0756 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 3 | `CL` | 4 | 20 | -0.0233 ± 0.1 | 0.447 | 0.458 | 0.319 | 1.25 | 70% (14/20, ±19) | — |
| covariate_wt_on_cl | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00414 ± 0.0023 | 0.0108 | 0.0103 | 0.0113 | 0.0445 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | 0.0147 ± 0.02 | 0.0878 | 0.0888 | 0.0452 | 0.177 | 55% (11/20, ±20) | 25% (5/20, ±18) |
| covariate_wt_on_cl | 12 x 3 | `THETA_WT_CL` | 0.75 | 20 | -0.00629 ± 0.096 | 0.42 | 0.431 | 0.322 | 1.26 | 75% (15/20, ±18) | — |
| covariate_wt_on_cl | 12 x 3 | `V` | 20 | 20 | -0.0464 ± 0.47 | 2.05 | 2.1 | 1.73 | 6.78 | 75% (15/20, ±18) | — |
| covariate_wt_on_cl | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00322 ± 0.0076 | 0.0333 | 0.034 | 0.0269 | 0.105 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0272 ± 0.0078 | 0.0436 | 0.0349 | 0.0323 | 0.127 | 60% (12/20, ±20) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00594 ± 0.0088 | 0.0389 | 0.0394 | 0.0402 | 0.157 | 85% (17/20, ±15) | 5% (1/20, ±11) |
| covariate_wt_on_cl | 12 x 6 | `CL` | 4 | 20 | 0.0242 ± 0.1 | 0.449 | 0.46 | 0.335 | 1.31 | 80% (16/20, ±17) | — |
| covariate_wt_on_cl | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.0023 ± 0.0016 | 0.00715 | 0.00694 | 0.00728 | 0.0285 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00645 ± 0.0042 | 0.0194 | 0.0187 | 0.0233 | 0.0914 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | `THETA_WT_CL` | 0.75 | 20 | -0.0179 ± 0.084 | 0.365 | 0.375 | 0.32 | 1.26 | 90% (18/20, ±14) | — |
| covariate_wt_on_cl | 12 x 6 | `V` | 20 | 20 | -0.144 ± 0.46 | 2 | 2.04 | 1.8 | 7.05 | 85% (17/20, ±15) | — |
| covariate_wt_on_cl | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00345 ± 0.0062 | 0.0271 | 0.0275 | 0.0271 | 0.106 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.019 ± 0.0052 | 0.0295 | 0.0231 | 0.0311 | 0.122 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0013 ± 0.0082 | 0.036 | 0.0369 | 0.0418 | 0.164 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 3 | `CL` | 4 | 20 | -0.0177 ± 0.067 | 0.293 | 0.3 | 0.252 | 0.987 | 95% (19/20, ±11) | — |
| covariate_wt_on_cl | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00218 ± 0.0019 | 0.00837 | 0.00829 | 0.00791 | 0.031 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0232 ± 0.015 | 0.0698 | 0.0676 | 0.0487 | 0.191 | 70% (14/20, ±19) | 25% (5/20, ±18) |
| covariate_wt_on_cl | 24 x 3 | `THETA_WT_CL` | 0.75 | 20 | -0.00753 ± 0.061 | 0.264 | 0.271 | 0.232 | 0.908 | 95% (19/20, ±11) | — |
| covariate_wt_on_cl | 24 x 3 | `V` | 20 | 20 | -0.212 ± 0.3 | 1.34 | 1.36 | 1.37 | 5.38 | 95% (19/20, ±11) | — |
| covariate_wt_on_cl | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00828 ± 0.0053 | 0.0244 | 0.0236 | 0.0232 | 0.0908 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0143 ± 0.006 | 0.0299 | 0.0269 | 0.0268 | 0.105 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0153 ± 0.007 | 0.0341 | 0.0313 | 0.0352 | 0.138 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 6 | `CL` | 4 | 20 | 0.00404 ± 0.064 | 0.28 | 0.287 | 0.25 | 0.979 | 95% (19/20, ±11) | — |
| covariate_wt_on_cl | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00108 ± 0.0012 | 0.00519 | 0.00521 | 0.00535 | 0.021 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00162 ± 0.0033 | 0.0145 | 0.0148 | 0.0157 | 0.0615 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 6 | `THETA_WT_CL` | 0.75 | 20 | 0.00883 ± 0.058 | 0.253 | 0.259 | 0.23 | 0.902 | 90% (18/20, ±14) | — |
| covariate_wt_on_cl | 24 x 6 | `V` | 20 | 20 | -0.241 ± 0.29 | 1.29 | 1.3 | 1.34 | 5.27 | 95% (19/20, ±11) | — |
| covariate_wt_on_cl | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00656 ± 0.0039 | 0.0181 | 0.0174 | 0.0207 | 0.081 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0103 ± 0.0047 | 0.0228 | 0.0209 | 0.0243 | 0.0953 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0138 ± 0.0059 | 0.029 | 0.0262 | 0.0326 | 0.128 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `CL` | 4 | 20 | 0.0116 ± 0.037 | 0.163 | 0.167 | 0.176 | 0.691 | 95% (19/20, ±11) | — |
| covariate_wt_on_cl | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | -2.15e-05 ± 0.00073 | 0.00316 | 0.00324 | 0.00366 | 0.0143 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.000781 ± 0.0017 | 0.00736 | 0.00751 | 0.0108 | 0.0423 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `THETA_WT_CL` | 0.75 | 20 | 0.0386 ± 0.035 | 0.159 | 0.159 | 0.168 | 0.658 | 100% (20/20, ±8) | — |
| covariate_wt_on_cl | 48 x 6 | `V` | 20 | 20 | 0.0102 ± 0.17 | 0.758 | 0.778 | 0.961 | 3.77 | 100% (20/20, ±8) | — |
| covariate_wt_on_cl | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00217 ± 0.0026 | 0.0116 | 0.0117 | 0.0146 | 0.0573 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00636 ± 0.0037 | 0.0175 | 0.0167 | 0.018 | 0.0705 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0127 ± 0.0041 | 0.022 | 0.0184 | 0.0229 | 0.0897 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 3 | `CL` | 4 | 20 | 0.00226 ± 0.098 | 0.428 | 0.439 | 0.37 | 1.45 | 90% (18/20, ±14) | — |
| covariate_weak_effect | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00437 ± 0.0032 | 0.0145 | 0.0142 | 0.0112 | 0.0439 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | 0.00874 ± 0.022 | 0.0976 | 0.0998 | 0.0698 | 0.274 | 60% (12/20, ±20) | 25% (5/20, ±18) |
| covariate_weak_effect | 12 x 3 | `THETA_WT_CL` | 0.2 | 20 | 0.103 ± 0.092 | 0.414 | 0.412 | 0.357 | 1.4 | 90% (18/20, ±14) | — |
| covariate_weak_effect | 12 x 3 | `V` | 20 | 20 | -0.578 ± 0.32 | 1.51 | 1.44 | 1.71 | 6.69 | 95% (19/20, ±11) | — |
| covariate_weak_effect | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0122 ± 0.006 | 0.0289 | 0.0268 | 0.0301 | 0.118 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0176 ± 0.011 | 0.0523 | 0.0505 | 0.0395 | 0.155 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0187 ± 0.0085 | 0.0415 | 0.038 | 0.041 | 0.161 | 90% (18/20, ±14) | 5% (1/20, ±11) |
| covariate_weak_effect | 12 x 6 | `CL` | 4 | 20 | 0.0386 ± 0.08 | 0.35 | 0.357 | 0.357 | 1.4 | 100% (20/20, ±8) | — |
| covariate_weak_effect | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.000486 ± 0.0018 | 0.00789 | 0.00808 | 0.00711 | 0.0279 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00158 ± 0.0064 | 0.0279 | 0.0286 | 0.0209 | 0.082 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | `THETA_WT_CL` | 0.2 | 20 | 0.0834 ± 0.086 | 0.384 | 0.384 | 0.352 | 1.38 | 90% (18/20, ±14) | — |
| covariate_weak_effect | 12 x 6 | `V` | 20 | 20 | -0.606 ± 0.34 | 1.61 | 1.53 | 1.67 | 6.54 | 95% (19/20, ±11) | — |
| covariate_weak_effect | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00347 ± 0.0045 | 0.0201 | 0.0203 | 0.0276 | 0.108 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0103 ± 0.0079 | 0.036 | 0.0354 | 0.0348 | 0.137 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00801 ± 0.006 | 0.0272 | 0.0267 | 0.0374 | 0.146 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 3 | `CL` | 4 | 20 | -0.044 ± 0.053 | 0.233 | 0.235 | 0.264 | 1.03 | 95% (19/20, ±11) | — |
| covariate_weak_effect | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00109 ± 0.0026 | 0.0114 | 0.0117 | 0.00828 | 0.0325 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.00278 ± 0.018 | 0.0777 | 0.0797 | 0.046 | 0.18 | 65% (13/20, ±19) | 30% (6/20, ±19) |
| covariate_weak_effect | 24 x 3 | `THETA_WT_CL` | 0.2 | 20 | -0.0419 ± 0.051 | 0.225 | 0.227 | 0.252 | 0.989 | 95% (19/20, ±11) | — |
| covariate_weak_effect | 24 x 3 | `V` | 20 | 20 | -0.144 ± 0.28 | 1.23 | 1.25 | 1.23 | 4.83 | 95% (19/20, ±11) | — |
| covariate_weak_effect | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00789 ± 0.0032 | 0.0162 | 0.0145 | 0.0227 | 0.089 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00677 ± 0.0076 | 0.0338 | 0.034 | 0.0304 | 0.119 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0145 ± 0.0059 | 0.0295 | 0.0263 | 0.0302 | 0.118 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | `CL` | 4 | 20 | -0.0204 ± 0.049 | 0.215 | 0.22 | 0.259 | 1.02 | 95% (19/20, ±11) | — |
| covariate_weak_effect | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00183 ± 0.0012 | 0.00544 | 0.00525 | 0.00535 | 0.021 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00171 ± 0.0038 | 0.0167 | 0.017 | 0.0146 | 0.0572 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | `THETA_WT_CL` | 0.2 | 20 | -0.0139 ± 0.053 | 0.233 | 0.239 | 0.248 | 0.972 | 95% (19/20, ±11) | — |
| covariate_weak_effect | 24 x 6 | `V` | 20 | 20 | -0.158 ± 0.28 | 1.23 | 1.25 | 1.22 | 4.78 | 95% (19/20, ±11) | — |
| covariate_weak_effect | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0049 ± 0.0033 | 0.0153 | 0.0149 | 0.0195 | 0.0766 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00143 ± 0.0059 | 0.0257 | 0.0264 | 0.0268 | 0.105 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00711 ± 0.0039 | 0.0182 | 0.0172 | 0.0265 | 0.104 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | `CL` | 4 | 20 | -0.0136 ± 0.041 | 0.181 | 0.185 | 0.178 | 0.698 | 100% (20/20, ±8) | — |
| covariate_weak_effect | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00081 ± 0.00064 | 0.00292 | 0.00288 | 0.00372 | 0.0146 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000783 ± 0.0025 | 0.0111 | 0.0114 | 0.0104 | 0.0407 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | `THETA_WT_CL` | 0.2 | 20 | 0.0203 ± 0.039 | 0.173 | 0.176 | 0.168 | 0.658 | 95% (19/20, ±11) | — |
| covariate_weak_effect | 48 x 6 | `V` | 20 | 20 | -0.0981 ± 0.21 | 0.926 | 0.945 | 0.9 | 3.53 | 95% (19/20, ±11) | — |
| covariate_weak_effect | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.000876 ± 0.0022 | 0.00981 | 0.01 | 0.0138 | 0.0542 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.005 ± 0.0044 | 0.0197 | 0.0196 | 0.0182 | 0.0714 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.000223 ± 0.0036 | 0.0158 | 0.0162 | 0.0202 | 0.0791 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 12 x 3 | `CL` | 1 | 20 | -0.13 ± 0.062 | 0.299 | 0.276 | 0.159 | 0.622 | 80% (16/20, ±17) | — |
| recirculation_vs_peripheral_iv | 12 x 3 | `Q` | 2 | 20 | 0.454 ± 0.64 | 2.81 | 2.84 | 1.66 | 6.51 | 25% (5/20, ±18) | — |
| recirculation_vs_peripheral_iv | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | 0.00459 ± 0.018 | 0.0767 | 0.0785 | 0.107 | 0.42 | 30% (6/20, ±19) | 50% (10/20, ±20) |
| recirculation_vs_peripheral_iv | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0347 ± 0.0088 | 0.0517 | 0.0393 | 0.0183 | 0.0717 | 55% (11/20, ±20) | 20% (4/20, ±17) |
| recirculation_vs_peripheral_iv | 12 x 3 | `V` | 10 | 20 | -0.0432 ± 0.43 | 1.88 | 1.93 | 1.5 | 5.88 | 60% (12/20, ±20) | — |
| recirculation_vs_peripheral_iv | 12 x 3 | `VP` | 5 | 20 | 7.7 ± 3.6 | 17.3 | 15.9 | 9.29 | 36.4 | 60% (12/20, ±20) | — |
| recirculation_vs_peripheral_iv | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00616 ± 0.008 | 0.0356 | 0.036 | 0.0328 | 0.129 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0437 ± 0.033 | 0.149 | 0.146 | 0.13 | 0.508 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0273 ± 0.022 | 0.1 | 0.099 | 0.0589 | 0.231 | 65% (13/20, ±19) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 12 x 6 | `CL` | 1 | 20 | 0.0141 ± 0.028 | 0.122 | 0.124 | 0.084 | 0.329 | 80% (16/20, ±17) | — |
| recirculation_vs_peripheral_iv | 12 x 6 | `Q` | 2 | 20 | 0.83 ± 0.44 | 2.1 | 1.98 | 1.18 | 4.63 | 75% (15/20, ±18) | — |
| recirculation_vs_peripheral_iv | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.014 ± 0.011 | 0.0496 | 0.0489 | 0.0509 | 0.2 | 75% (15/20, ±18) | 25% (5/20, ±18) |
| recirculation_vs_peripheral_iv | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.0104 ± 0.0029 | 0.0163 | 0.0128 | 0.0135 | 0.0528 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 12 x 6 | `V` | 10 | 20 | -0.291 ± 0.31 | 1.39 | 1.39 | 1.22 | 4.79 | 90% (18/20, ±14) | — |
| recirculation_vs_peripheral_iv | 12 x 6 | `VP` | 5 | 20 | 0.699 ± 0.32 | 1.55 | 1.42 | 0.924 | 3.62 | 80% (16/20, ±17) | — |
| recirculation_vs_peripheral_iv | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00118 ± 0.0064 | 0.0278 | 0.0285 | 0.0275 | 0.108 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0113 ± 0.006 | 0.0287 | 0.027 | 0.0335 | 0.131 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0115 ± 0.018 | 0.0786 | 0.0797 | 0.0543 | 0.213 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 24 x 3 | `CL` | 1 | 20 | -0.085 ± 0.043 | 0.206 | 0.193 | 0.0962 | 0.377 | 90% (18/20, ±14) | — |
| recirculation_vs_peripheral_iv | 24 x 3 | `Q` | 2 | 20 | -0.495 ± 0.29 | 1.36 | 1.3 | 1.4 | 5.49 | 50% (10/20, ±20) | — |
| recirculation_vs_peripheral_iv | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.0238 ± 0.013 | 0.0602 | 0.0568 | 0.0196 | 0.0769 | 15% (3/20, ±15) | 75% (15/20, ±18) |
| recirculation_vs_peripheral_iv | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0125 ± 0.0049 | 0.0248 | 0.0219 | 0.0191 | 0.0749 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 24 x 3 | `V` | 10 | 20 | 0.527 ± 0.22 | 1.11 | 1 | 1.12 | 4.39 | 75% (15/20, ±18) | — |
| recirculation_vs_peripheral_iv | 24 x 3 | `VP` | 5 | 20 | 2.67 ± 2.1 | 9.64 | 9.5 | 3.76 | 14.7 | 75% (15/20, ±18) | — |
| recirculation_vs_peripheral_iv | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00489 ± 0.0048 | 0.0214 | 0.0214 | 0.0209 | 0.082 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0075 ± 0.016 | 0.069 | 0.0703 | 0.0484 | 0.19 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00223 ± 0.0086 | 0.0377 | 0.0386 | 0.0367 | 0.144 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 24 x 6 | `CL` | 1 | 20 | 0.000568 ± 0.016 | 0.0717 | 0.0735 | 0.058 | 0.227 | 90% (18/20, ±14) | — |
| recirculation_vs_peripheral_iv | 24 x 6 | `Q` | 2 | 20 | 0.0986 ± 0.17 | 0.73 | 0.742 | 0.837 | 3.28 | 85% (17/20, ±15) | — |
| recirculation_vs_peripheral_iv | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00647 ± 0.0097 | 0.0429 | 0.0435 | 0.0256 | 0.1 | 70% (14/20, ±19) | 30% (6/20, ±19) |
| recirculation_vs_peripheral_iv | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00588 ± 0.0016 | 0.00927 | 0.00735 | 0.00928 | 0.0364 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 24 x 6 | `V` | 10 | 20 | 0.154 ± 0.17 | 0.775 | 0.779 | 0.841 | 3.3 | 100% (20/20, ±8) | — |
| recirculation_vs_peripheral_iv | 24 x 6 | `VP` | 5 | 20 | 0.0644 ± 0.15 | 0.642 | 0.655 | 0.634 | 2.49 | 90% (18/20, ±14) | — |
| recirculation_vs_peripheral_iv | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00195 ± 0.004 | 0.0174 | 0.0177 | 0.0182 | 0.0715 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0137 ± 0.0046 | 0.0242 | 0.0205 | 0.023 | 0.0901 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00199 ± 0.0073 | 0.0317 | 0.0325 | 0.0317 | 0.124 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 48 x 6 | `CL` | 1 | 20 | -0.0102 ± 0.011 | 0.0501 | 0.0503 | 0.0421 | 0.165 | 90% (18/20, ±14) | — |
| recirculation_vs_peripheral_iv | 48 x 6 | `Q` | 2 | 20 | 0.0135 ± 0.13 | 0.561 | 0.575 | 0.54 | 2.12 | 85% (17/20, ±15) | — |
| recirculation_vs_peripheral_iv | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00454 ± 0.0046 | 0.0206 | 0.0206 | 0.0284 | 0.111 | 95% (19/20, ±11) | 5% (1/20, ±11) |
| recirculation_vs_peripheral_iv | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00156 ± 0.0011 | 0.00487 | 0.00473 | 0.0067 | 0.0263 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 48 x 6 | `V` | 10 | 20 | 0.0735 ± 0.091 | 0.405 | 0.409 | 0.572 | 2.24 | 100% (20/20, ±8) | — |
| recirculation_vs_peripheral_iv | 48 x 6 | `VP` | 5 | 20 | -0.00237 ± 0.11 | 0.464 | 0.476 | 0.417 | 1.63 | 100% (20/20, ±8) | — |
| recirculation_vs_peripheral_iv | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00272 ± 0.003 | 0.0132 | 0.0133 | 0.0135 | 0.053 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00868 ± 0.0037 | 0.0183 | 0.0166 | 0.0173 | 0.0679 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.000651 ± 0.0044 | 0.0191 | 0.0195 | 0.0216 | 0.0847 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 12 x 3 | `CL` | 4 | 20 | -0.0474 ± 0.15 | 0.662 | 0.677 | 0.338 | 1.32 | 75% (15/20, ±18) | — |
| recirculation_negative_1cmt | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00565 ± 0.0027 | 0.0131 | 0.0121 | 0.0108 | 0.0422 | 60% (12/20, ±20) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0128 ± 0.02 | 0.0872 | 0.0885 | 0.0393 | 0.154 | 50% (10/20, ±20) | 35% (7/20, ±19) |
| recirculation_negative_1cmt | 12 x 3 | `V` | 20 | 20 | 0.173 ± 0.37 | 1.62 | 1.65 | 1.55 | 6.08 | 85% (17/20, ±15) | — |
| recirculation_negative_1cmt | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0124 ± 0.0082 | 0.0378 | 0.0366 | 0.0243 | 0.0952 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.063 ± 0.069 | 0.305 | 0.307 | 0.0387 | 0.152 | 70% (14/20, ±19) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0234 ± 0.0099 | 0.0492 | 0.0444 | 0.0317 | 0.124 | 60% (12/20, ±20) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 12 x 6 | `CL` | 4 | 20 | 0.0835 ± 0.095 | 0.42 | 0.423 | 0.348 | 1.36 | 90% (18/20, ±14) | — |
| recirculation_negative_1cmt | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00158 ± 0.0016 | 0.00725 | 0.00726 | 0.00736 | 0.0289 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00191 ± 0.0054 | 0.0235 | 0.024 | 0.0211 | 0.0826 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 12 x 6 | `V` | 20 | 20 | 0.189 ± 0.35 | 1.55 | 1.57 | 1.68 | 6.58 | 90% (18/20, ±14) | — |
| recirculation_negative_1cmt | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00514 ± 0.0064 | 0.0284 | 0.0287 | 0.0256 | 0.1 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00291 ± 0.0085 | 0.0372 | 0.0381 | 0.0374 | 0.146 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0141 ± 0.0081 | 0.0381 | 0.0363 | 0.0349 | 0.137 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 24 x 3 | `CL` | 4 | 20 | -0.139 ± 0.16 | 0.701 | 0.705 | 0.246 | 0.964 | 85% (17/20, ±15) | — |
| recirculation_negative_1cmt | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.00119 ± 0.002 | 0.0087 | 0.00884 | 0.00745 | 0.0292 | 80% (16/20, ±17) | 5% (1/20, ±11) |
| recirculation_negative_1cmt | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.00123 ± 0.02 | 0.085 | 0.0872 | 0.0405 | 0.159 | 55% (11/20, ±20) | 25% (5/20, ±18) |
| recirculation_negative_1cmt | 24 x 3 | `V` | 20 | 20 | -0.0351 ± 0.41 | 1.79 | 1.83 | 1.2 | 4.7 | 90% (18/20, ±14) | — |
| recirculation_negative_1cmt | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.0081 ± 0.018 | 0.0774 | 0.079 | 0.0233 | 0.0914 | 75% (15/20, ±18) | 5% (1/20, ±11) |
| recirculation_negative_1cmt | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0543 ± 0.053 | 0.238 | 0.237 | 0.0398 | 0.156 | 85% (17/20, ±15) | 5% (1/20, ±11) |
| recirculation_negative_1cmt | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00336 ± 0.0097 | 0.0424 | 0.0433 | 0.0303 | 0.119 | 80% (16/20, ±17) | 5% (1/20, ±11) |
| recirculation_negative_1cmt | 24 x 6 | `CL` | 4 | 20 | 0.0595 ± 0.055 | 0.246 | 0.245 | 0.246 | 0.965 | 95% (19/20, ±11) | — |
| recirculation_negative_1cmt | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00119 ± 0.0011 | 0.00494 | 0.00492 | 0.00526 | 0.0206 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00473 ± 0.0026 | 0.0124 | 0.0118 | 0.0153 | 0.06 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | `V` | 20 | 20 | 0.0942 ± 0.25 | 1.11 | 1.14 | 1.26 | 4.94 | 95% (19/20, ±11) | — |
| recirculation_negative_1cmt | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 7.41e-05 ± 0.0043 | 0.0186 | 0.0191 | 0.0192 | 0.0751 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00467 ± 0.0057 | 0.0252 | 0.0254 | 0.0259 | 0.102 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00439 ± 0.0049 | 0.0217 | 0.0218 | 0.0275 | 0.108 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | `CL` | 4 | 20 | 0.0787 ± 0.04 | 0.19 | 0.177 | 0.177 | 0.694 | 90% (18/20, ±14) | — |
| recirculation_negative_1cmt | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000802 ± 0.00088 | 0.00393 | 0.00395 | 0.00377 | 0.0148 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00291 ± 0.0025 | 0.0113 | 0.0112 | 0.0108 | 0.0424 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | `V` | 20 | 20 | 0.0284 ± 0.23 | 1.02 | 1.04 | 0.909 | 3.56 | 90% (18/20, ±14) | — |
| recirculation_negative_1cmt | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00252 ± 0.0034 | 0.0152 | 0.0154 | 0.014 | 0.0547 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00323 ± 0.0038 | 0.0167 | 0.0169 | 0.0186 | 0.0729 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.000247 ± 0.0039 | 0.017 | 0.0174 | 0.0204 | 0.0799 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 3 | `CL` | 4 | 20 | -0.0528 ± 0.099 | 0.434 | 0.442 | 0.344 | 1.35 | 90% (18/20, ±14) | — |
| iov_cl_lumped | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | -0.000574 ± 0.0015 | 0.00644 | 0.00658 | 0.00664 | 0.026 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | 0.00502 ± 0.0037 | 0.0169 | 0.0165 | 0.0138 | 0.0542 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 3 | `V` | 20 | 20 | 1.35 ± 0.52 | 2.66 | 2.34 | 1.71 | 6.69 | 90% (18/20, ±14) | — |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | -0.0123 ± 0.0065 | 0.0308 | 0.029 | 0.0282 | 0.111 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | 0.00509 ± 0.0076 | 0.0334 | 0.0338 | 0.0248 | 0.0973 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 15% (3/20, ±15) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 15% (3/20, ±15) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 15% (3/20, ±15) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 15% (3/20, ±15) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 15% (3/20, ±15) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 15% (3/20, ±15) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 15% (3/20, ±15) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0142 ± 0.006 | 0.0297 | 0.0267 | 0.0298 | 0.117 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 3 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 20 | 0.00744 ± 0.0028 | 0.0141 | 0.0123 | 0.0152 | 0.0597 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 3 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 20 | 0.00744 ± 0.0028 | 0.0141 | 0.0123 | 0.0152 | 0.0597 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 3 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 20 | 0.00744 ± 0.0028 | 0.0141 | 0.0123 | 0.0152 | 0.0597 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0088 ± 0.015 | 0.0642 | 0.0653 | 0.0506 | 0.198 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00265 ± 0.0055 | 0.0241 | 0.0246 | 0.0364 | 0.143 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `CL` | 4 | 20 | -0.0396 ± 0.081 | 0.353 | 0.36 | 0.357 | 1.4 | 100% (20/20, ±8) | — |
| iov_cl_lumped | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000915 ± 0.0012 | 0.00545 | 0.00552 | 0.00443 | 0.0174 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00143 ± 0.0019 | 0.00842 | 0.00851 | 0.00915 | 0.0359 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `V` | 20 | 20 | 0.962 ± 0.45 | 2.2 | 2.03 | 1.75 | 6.84 | 95% (19/20, ±11) | — |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | -0.00764 ± 0.0042 | 0.0199 | 0.0188 | 0.0261 | 0.102 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00105 ± 0.0061 | 0.0266 | 0.0273 | 0.0238 | 0.0932 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00702 ± 0.0055 | 0.025 | 0.0246 | 0.0291 | 0.114 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 20 | 0.00488 ± 0.0018 | 0.00941 | 0.00826 | 0.0135 | 0.053 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 20 | 0.00488 ± 0.0018 | 0.00941 | 0.00826 | 0.0135 | 0.053 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 20 | 0.00488 ± 0.0018 | 0.00941 | 0.00826 | 0.0135 | 0.053 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.000103 ± 0.011 | 0.0492 | 0.0505 | 0.0476 | 0.187 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00524 ± 0.0055 | 0.0247 | 0.0247 | 0.0368 | 0.144 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `CL` | 4 | 20 | -0.0205 ± 0.051 | 0.225 | 0.23 | 0.261 | 1.02 | 95% (19/20, ±11) | — |
| iov_cl_lumped | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -4.93e-05 ± 0.0009 | 0.0039 | 0.00401 | 0.00484 | 0.019 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | 0.00439 ± 0.0024 | 0.0112 | 0.0106 | 0.0102 | 0.04 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `V` | 20 | 20 | 0.545 ± 0.28 | 1.35 | 1.27 | 1.23 | 4.83 | 95% (19/20, ±11) | — |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | -0.00634 ± 0.0044 | 0.0204 | 0.0199 | 0.0204 | 0.0798 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | 0.00466 ± 0.0043 | 0.0195 | 0.0194 | 0.0177 | 0.0693 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.000506 ± 0.0054 | 0.0238 | 0.0244 | 0.022 | 0.0861 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 20 | 0.00382 ± 0.0023 | 0.0109 | 0.0105 | 0.0105 | 0.0413 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 20 | 0.00382 ± 0.0023 | 0.0109 | 0.0105 | 0.0105 | 0.0413 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 20 | 0.00382 ± 0.0023 | 0.0109 | 0.0105 | 0.0105 | 0.0413 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00541 ± 0.0083 | 0.0367 | 0.0373 | 0.0361 | 0.141 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00484 ± 0.0042 | 0.0188 | 0.0186 | 0.0261 | 0.102 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `CL` | 4 | 20 | -0.0378 ± 0.045 | 0.201 | 0.202 | 0.258 | 1.01 | 95% (19/20, ±11) | — |
| iov_cl_lumped | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.0011 ± 0.00081 | 0.00369 | 0.00362 | 0.0031 | 0.0122 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.000496 ± 0.0013 | 0.00576 | 0.00589 | 0.00644 | 0.0252 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `V` | 20 | 20 | 0.513 ± 0.27 | 1.28 | 1.2 | 1.22 | 4.79 | 95% (19/20, ±11) | — |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | -0.00391 ± 0.0032 | 0.0143 | 0.0141 | 0.018 | 0.0704 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | 0.000134 ± 0.0031 | 0.0136 | 0.014 | 0.0162 | 0.0634 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00239 ± 0.0049 | 0.0216 | 0.022 | 0.0207 | 0.0812 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 20 | 0.00219 ± 0.0021 | 0.00921 | 0.00918 | 0.00902 | 0.0353 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 20 | 0.00219 ± 0.0021 | 0.00921 | 0.00918 | 0.00902 | 0.0353 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 20 | 0.00219 ± 0.0021 | 0.00921 | 0.00918 | 0.00902 | 0.0353 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00305 ± 0.0079 | 0.0347 | 0.0355 | 0.0336 | 0.132 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00648 ± 0.0042 | 0.0196 | 0.019 | 0.0251 | 0.0984 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `CL` | 4 | 20 | -0.0238 ± 0.042 | 0.184 | 0.187 | 0.184 | 0.72 | 95% (19/20, ±11) | — |
| iov_cl_lumped | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00045 ± 0.00051 | 0.00227 | 0.00229 | 0.00216 | 0.00846 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.000261 ± 0.0011 | 0.00488 | 0.005 | 0.00456 | 0.0179 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `V` | 20 | 20 | 0.231 ± 0.19 | 0.875 | 0.866 | 0.86 | 3.37 | 100% (20/20, ±8) | — |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | -0.00635 ± 0.0028 | 0.0139 | 0.0127 | 0.0125 | 0.049 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00144 ± 0.0021 | 0.00932 | 0.00945 | 0.0114 | 0.0446 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00478 ± 0.0042 | 0.0189 | 0.0188 | 0.0151 | 0.0591 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 20 | 0.000999 ± 0.0014 | 0.00626 | 0.00634 | 0.0062 | 0.0243 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 20 | 0.000999 ± 0.0014 | 0.00626 | 0.00634 | 0.0062 | 0.0243 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 20 | 0.000999 ± 0.0014 | 0.00626 | 0.00634 | 0.0062 | 0.0243 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00506 ± 0.0046 | 0.0205 | 0.0204 | 0.0241 | 0.0944 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0054 ± 0.003 | 0.014 | 0.0132 | 0.0179 | 0.0702 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 3 | `CL` | 4 | 20 | -0.124 ± 0.089 | 0.405 | 0.396 | 0.346 | 1.36 | 90% (18/20, ±14) | — |
| iov_cl_occasion | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | 0.000725 ± 0.0016 | 0.00714 | 0.00729 | 0.00708 | 0.0277 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.00562 ± 0.0037 | 0.017 | 0.0165 | 0.0134 | 0.0524 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 3 | `V` | 20 | 20 | 0.635 ± 0.44 | 2.01 | 1.95 | 1.76 | 6.88 | 95% (19/20, ±11) | — |
| iov_cl_occasion | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00332 ± 0.007 | 0.0307 | 0.0313 | 0.0275 | 0.108 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00641 ± 0.0077 | 0.0343 | 0.0346 | 0.0406 | 0.159 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00421 ± 0.0078 | 0.0341 | 0.0347 | 0.0364 | 0.143 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 6 | `CL` | 4 | 20 | -0.119 ± 0.089 | 0.407 | 0.399 | 0.344 | 1.35 | 95% (19/20, ±11) | — |
| iov_cl_occasion | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00038 ± 0.0011 | 0.00485 | 0.00496 | 0.00444 | 0.0174 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00189 ± 0.002 | 0.00872 | 0.00874 | 0.00907 | 0.0355 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 6 | `V` | 20 | 20 | 0.661 ± 0.44 | 2.02 | 1.96 | 1.73 | 6.78 | 95% (19/20, ±11) | — |
| iov_cl_occasion | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.0029 ± 0.0065 | 0.0284 | 0.029 | 0.027 | 0.106 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0072 ± 0.0073 | 0.0327 | 0.0327 | 0.0399 | 0.156 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0064 ± 0.0072 | 0.0319 | 0.0321 | 0.0353 | 0.138 | 80% (16/20, ±17) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 3 | `CL` | 4 | 20 | -0.0568 ± 0.064 | 0.284 | 0.285 | 0.249 | 0.974 | 90% (18/20, ±14) | — |
| iov_cl_occasion | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | 0.00113 ± 0.0012 | 0.00539 | 0.00541 | 0.00497 | 0.0195 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0013 ± 0.0024 | 0.0107 | 0.0108 | 0.00993 | 0.0389 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 3 | `V` | 20 | 20 | 0.458 ± 0.27 | 1.25 | 1.19 | 1.27 | 4.98 | 100% (20/20, ±8) | — |
| iov_cl_occasion | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -1.84e-05 ± 0.0033 | 0.0142 | 0.0146 | 0.0194 | 0.0762 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0079 ± 0.0061 | 0.0275 | 0.0271 | 0.0283 | 0.111 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.000193 ± 0.0056 | 0.0242 | 0.0249 | 0.0271 | 0.106 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 6 | `CL` | 4 | 20 | -0.0454 ± 0.063 | 0.28 | 0.283 | 0.25 | 0.978 | 95% (19/20, ±11) | — |
| iov_cl_occasion | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000324 ± 0.00095 | 0.00416 | 0.00426 | 0.00308 | 0.0121 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000201 ± 0.0014 | 0.00603 | 0.00618 | 0.00655 | 0.0257 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 6 | `V` | 20 | 20 | 0.476 ± 0.25 | 1.19 | 1.12 | 1.25 | 4.9 | 100% (20/20, ±8) | — |
| iov_cl_occasion | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00263 ± 0.0036 | 0.0157 | 0.0159 | 0.0192 | 0.0751 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00653 ± 0.006 | 0.027 | 0.0268 | 0.0283 | 0.111 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00226 ± 0.0052 | 0.0229 | 0.0234 | 0.0262 | 0.103 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_occasion | 48 x 6 | `CL` | 4 | 20 | -0.0931 ± 0.036 | 0.181 | 0.159 | 0.178 | 0.696 | 90% (18/20, ±14) | — |
| iov_cl_occasion | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000414 ± 0.00054 | 0.00238 | 0.0024 | 0.00218 | 0.00855 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_occasion | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000478 ± 0.0011 | 0.0048 | 0.0049 | 0.00461 | 0.0181 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_occasion | 48 x 6 | `V` | 20 | 20 | 0.261 ± 0.18 | 0.825 | 0.803 | 0.889 | 3.49 | 95% (19/20, ±11) | — |
| iov_cl_occasion | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.000523 ± 0.0032 | 0.014 | 0.0144 | 0.014 | 0.055 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iov_cl_occasion | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0043 ± 0.0044 | 0.0198 | 0.0198 | 0.0205 | 0.0805 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iov_cl_occasion | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.000514 ± 0.0049 | 0.0214 | 0.022 | 0.0191 | 0.0747 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | `CL` | 4 | 20 | -0.0821 ± 0.085 | 0.379 | 0.379 | 0.325 | 1.28 | 75% (15/20, ±18) | — |
| iiv_vs_iov_sparse | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | 1.23e-05 ± 0.0015 | 0.00656 | 0.00673 | 0.00696 | 0.0273 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.00634 ± 0.0036 | 0.017 | 0.0162 | 0.0137 | 0.0538 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | `V` | 20 | 20 | -0.0718 ± 0.38 | 1.66 | 1.7 | 1.57 | 6.16 | 100% (20/20, ±8) | — |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | -0.00195 ± 0.004 | 0.0174 | 0.0177 | 0.0133 | 0.052 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.0043 ± 0.0024 | 0.0115 | 0.0109 | 0.0122 | 0.0476 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 10% (2/20, ±14) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 10% (2/20, ±14) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 10% (2/20, ±14) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 10% (2/20, ±14) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 10% (2/20, ±14) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 10% (2/20, ±14) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 10% (2/20, ±14) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00693 ± 0.0065 | 0.029 | 0.0289 | 0.0257 | 0.101 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 20 | -0.000788 ± 0.00083 | 0.00369 | 0.00369 | 0.00416 | 0.0163 | 90% (18/20, ±14) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 20 | -0.000788 ± 0.00083 | 0.00369 | 0.00369 | 0.00416 | 0.0163 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 20 | -0.000788 ± 0.00083 | 0.00369 | 0.00369 | 0.00416 | 0.0163 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00234 ± 0.0079 | 0.0346 | 0.0354 | 0.0396 | 0.155 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0167 ± 0.0054 | 0.0288 | 0.0241 | 0.0314 | 0.123 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `CL` | 4 | 20 | -0.0181 ± 0.093 | 0.406 | 0.416 | 0.332 | 1.3 | 95% (19/20, ±11) | — |
| iiv_vs_iov_sparse | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000831 ± 0.00066 | 0.00299 | 0.00295 | 0.00434 | 0.017 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00198 ± 0.0017 | 0.00766 | 0.00759 | 0.00891 | 0.0349 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `V` | 20 | 20 | 0.0397 ± 0.37 | 1.63 | 1.67 | 1.61 | 6.32 | 100% (20/20, ±8) | — |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | 0.00237 ± 0.0034 | 0.0148 | 0.015 | 0.0117 | 0.0459 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00108 ± 0.0021 | 0.00933 | 0.00951 | 0.0108 | 0.0424 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00934 ± 0.0061 | 0.0284 | 0.0275 | 0.0251 | 0.0985 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 20 | -0.000106 ± 0.00076 | 0.00331 | 0.00339 | 0.00338 | 0.0132 | 95% (19/20, ±11) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 20 | -0.000106 ± 0.00076 | 0.00331 | 0.00339 | 0.00338 | 0.0132 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 20 | -0.000106 ± 0.00076 | 0.00331 | 0.00339 | 0.00338 | 0.0132 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00334 ± 0.0079 | 0.0345 | 0.0352 | 0.038 | 0.149 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0145 ± 0.0067 | 0.0327 | 0.0301 | 0.032 | 0.125 | 75% (15/20, ±18) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `CL` | 4 | 20 | -0.0471 ± 0.056 | 0.25 | 0.252 | 0.249 | 0.977 | 90% (18/20, ±14) | — |
| iiv_vs_iov_sparse | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | 0.00125 ± 0.00098 | 0.00444 | 0.00437 | 0.00481 | 0.0188 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.00242 ± 0.0021 | 0.00955 | 0.00947 | 0.00972 | 0.0381 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `V` | 20 | 20 | -0.0563 ± 0.3 | 1.32 | 1.36 | 1.17 | 4.6 | 90% (18/20, ±14) | — |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | 0.000341 ± 0.0019 | 0.00831 | 0.00852 | 0.00976 | 0.0383 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00164 ± 0.0018 | 0.00786 | 0.00789 | 0.00897 | 0.0352 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00283 ± 0.0036 | 0.016 | 0.0162 | 0.0189 | 0.0742 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 20 | -0.00122 ± 0.00057 | 0.00275 | 0.00254 | 0.00287 | 0.0113 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 20 | -0.00122 ± 0.00057 | 0.00275 | 0.00254 | 0.00287 | 0.0113 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 20 | -0.00122 ± 0.00057 | 0.00275 | 0.00254 | 0.00287 | 0.0113 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 1.71e-05 ± 0.006 | 0.026 | 0.0267 | 0.0292 | 0.115 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00896 ± 0.0046 | 0.0221 | 0.0207 | 0.0245 | 0.096 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `CL` | 4 | 20 | -0.0365 ± 0.056 | 0.247 | 0.251 | 0.251 | 0.982 | 95% (19/20, ±11) | — |
| iiv_vs_iov_sparse | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000417 ± 0.00049 | 0.00219 | 0.00221 | 0.00303 | 0.0119 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00343 ± 0.0014 | 0.00705 | 0.00632 | 0.00632 | 0.0248 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `V` | 20 | 20 | -0.0704 ± 0.32 | 1.42 | 1.45 | 1.19 | 4.66 | 85% (17/20, ±15) | — |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | 0.00105 ± 0.0017 | 0.00754 | 0.00767 | 0.00826 | 0.0324 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00154 ± 0.0017 | 0.00754 | 0.00757 | 0.00773 | 0.0303 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00318 ± 0.0039 | 0.0175 | 0.0176 | 0.0189 | 0.0739 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 20 | -0.000231 ± 0.00047 | 0.00208 | 0.00212 | 0.00236 | 0.00925 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 20 | -0.000231 ± 0.00047 | 0.00208 | 0.00212 | 0.00236 | 0.00925 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 20 | -0.000231 ± 0.00047 | 0.00208 | 0.00212 | 0.00236 | 0.00925 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00231 ± 0.0059 | 0.0259 | 0.0265 | 0.0285 | 0.112 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00658 ± 0.0048 | 0.0221 | 0.0217 | 0.0249 | 0.0975 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `CL` | 4 | 20 | -0.0472 ± 0.04 | 0.18 | 0.179 | 0.171 | 0.671 | 95% (19/20, ±11) | — |
| iiv_vs_iov_sparse | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.000322 ± 0.00045 | 0.00197 | 0.00199 | 0.00211 | 0.00826 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00304 ± 0.001 | 0.00534 | 0.00451 | 0.00444 | 0.0174 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `V` | 20 | 20 | -0.057 ± 0.22 | 0.97 | 0.993 | 0.872 | 3.42 | 90% (18/20, ±14) | — |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | 0.000633 ± 0.0013 | 0.00591 | 0.00603 | 0.00564 | 0.0221 | 90% (18/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00143 ± 0.0011 | 0.00487 | 0.00477 | 0.00564 | 0.0221 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00387 ± 0.003 | 0.0136 | 0.0134 | 0.0133 | 0.0521 | 95% (19/20, ±11) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 20 | -0.00063 ± 0.00037 | 0.00173 | 0.00165 | 0.0016 | 0.00629 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 20 | -0.00063 ± 0.00037 | 0.00173 | 0.00165 | 0.0016 | 0.00629 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 20 | -0.00063 ± 0.00037 | 0.00173 | 0.00165 | 0.0016 | 0.00629 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00411 ± 0.0044 | 0.0195 | 0.0195 | 0.0188 | 0.0737 | 85% (17/20, ±15) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.000791 ± 0.0045 | 0.0198 | 0.0203 | 0.0188 | 0.0737 | 90% (18/20, ±14) | 0% (0/20, ±8) |
<!-- parameters:end -->

The same, conditional on a qualified uncertainty report (the coverage denominator is the
qualified count).

<!-- parameters_conditional:start -->
| Scenario | Subjects x samples | Parameter | Truth | Estimates | Bias ± SE | RMSE | Empirical SD | Mean reported SD | Mean 95% interval width | 95% coverage |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | `CL` | 4 | 8 | -0.173 ± 0.14 | 0.397 | 0.382 | 0.328 | 1.29 | 88% (7/8, ±22) |
| iv_truth_1cmt | 12 x 3 | `SIGMA_ADD` | 0.05 | 8 | -0.00781 ± 0.0033 | 0.0117 | 0.00929 | 0.0105 | 0.0412 | 88% (7/8, ±22) |
| iv_truth_1cmt | 12 x 3 | `SIGMA_PROP` | 0.1 | 8 | 0.0216 ± 0.023 | 0.0641 | 0.0646 | 0.0691 | 0.271 | 88% (7/8, ±22) |
| iv_truth_1cmt | 12 x 3 | `V` | 20 | 8 | -0.604 ± 0.64 | 1.81 | 1.82 | 1.77 | 6.95 | 88% (7/8, ±22) |
| iv_truth_1cmt | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 8 | 0.00123 ± 0.0063 | 0.0166 | 0.0177 | 0.0309 | 0.121 | 100% (8/8, ±16) |
| iv_truth_1cmt | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 8 | -0.0101 ± 0.017 | 0.0452 | 0.0471 | 0.0395 | 0.155 | 62% (5/8, ±28) |
| iv_truth_1cmt | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 8 | -0.00801 ± 0.014 | 0.0369 | 0.0385 | 0.0453 | 0.178 | 100% (8/8, ±16) |
| iv_truth_1cmt | 12 x 6 | `CL` | 4 | 20 | -0.0174 ± 0.074 | 0.321 | 0.329 | 0.328 | 1.29 | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.000712 ± 0.0017 | 0.00731 | 0.00746 | 0.00753 | 0.0295 | 95% (19/20, ±11) |
| iv_truth_1cmt | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00746 ± 0.0045 | 0.0209 | 0.02 | 0.022 | 0.0863 | 95% (19/20, ±11) |
| iv_truth_1cmt | 12 x 6 | `V` | 20 | 20 | -0.195 ± 0.41 | 1.78 | 1.82 | 1.76 | 6.9 | 90% (18/20, ±14) |
| iv_truth_1cmt | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.000623 ± 0.0051 | 0.0224 | 0.0229 | 0.0266 | 0.104 | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00887 ± 0.0087 | 0.039 | 0.039 | 0.0351 | 0.138 | 80% (16/20, ±17) |
| iv_truth_1cmt | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00249 ± 0.008 | 0.0348 | 0.0356 | 0.0403 | 0.158 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 3 | `CL` | 4 | 15 | 0.0209 ± 0.081 | 0.302 | 0.312 | 0.24 | 0.939 | 87% (13/15, ±17) |
| iv_truth_1cmt | 24 x 3 | `SIGMA_ADD` | 0.05 | 15 | -0.00141 ± 0.0019 | 0.00729 | 0.0074 | 0.00822 | 0.0322 | 93% (14/15, ±14) |
| iv_truth_1cmt | 24 x 3 | `SIGMA_PROP` | 0.1 | 15 | -0.00875 ± 0.013 | 0.0489 | 0.0497 | 0.0741 | 0.291 | 100% (15/15, ±10) |
| iv_truth_1cmt | 24 x 3 | `V` | 20 | 15 | 0.465 ± 0.52 | 2.02 | 2.03 | 1.35 | 5.3 | 73% (11/15, ±21) |
| iv_truth_1cmt | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 15 | 0.000611 ± 0.0054 | 0.0204 | 0.0211 | 0.0215 | 0.0844 | 93% (14/15, ±14) |
| iv_truth_1cmt | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 15 | -0.0137 ± 0.0065 | 0.028 | 0.0252 | 0.0262 | 0.103 | 87% (13/15, ±17) |
| iv_truth_1cmt | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 15 | 0.00307 ± 0.0064 | 0.0241 | 0.0248 | 0.0328 | 0.129 | 100% (15/15, ±10) |
| iv_truth_1cmt | 24 x 6 | `CL` | 4 | 20 | 0.0297 ± 0.059 | 0.26 | 0.265 | 0.239 | 0.936 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.000724 ± 0.0014 | 0.00597 | 0.00607 | 0.00537 | 0.0211 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00159 ± 0.0025 | 0.0108 | 0.011 | 0.0149 | 0.0586 | 100% (20/20, ±8) |
| iv_truth_1cmt | 24 x 6 | `V` | 20 | 20 | 0.484 ± 0.39 | 1.75 | 1.72 | 1.33 | 5.22 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00278 ± 0.0038 | 0.0167 | 0.0169 | 0.0194 | 0.0761 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00848 ± 0.0044 | 0.0209 | 0.0196 | 0.0248 | 0.097 | 90% (18/20, ±14) |
| iv_truth_1cmt | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.00354 ± 0.0053 | 0.0235 | 0.0238 | 0.0297 | 0.117 | 95% (19/20, ±11) |
| iv_truth_1cmt | 48 x 6 | `CL` | 4 | 20 | -0.00149 ± 0.043 | 0.188 | 0.193 | 0.174 | 0.684 | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 5.6e-05 ± 0.00088 | 0.00382 | 0.00392 | 0.00377 | 0.0148 | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000282 ± 0.0021 | 0.009 | 0.00923 | 0.0102 | 0.0399 | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | `V` | 20 | 20 | 0.357 ± 0.27 | 1.21 | 1.19 | 0.919 | 3.6 | 90% (18/20, ±14) |
| iv_truth_1cmt | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00325 ± 0.0025 | 0.0112 | 0.011 | 0.0139 | 0.0544 | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00165 ± 0.0038 | 0.0164 | 0.0168 | 0.0189 | 0.074 | 95% (19/20, ±11) |
| iv_truth_1cmt | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.000192 ± 0.0032 | 0.014 | 0.0144 | 0.0202 | 0.0791 | 100% (20/20, ±8) |
| iv_truth_2cmt | 12 x 3 | `CL` | 1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 3 | `V` | 10 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 12 x 6 | `CL` | 1 | 12 | -8.46e-05 ± 0.028 | 0.0934 | 0.0976 | 0.0898 | 0.352 | 92% (11/12, ±17) |
| iv_truth_2cmt | 12 x 6 | `SIGMA_ADD` | 0.05 | 12 | 0.0245 ± 0.012 | 0.0456 | 0.0402 | 0.0729 | 0.286 | 92% (11/12, ±17) |
| iv_truth_2cmt | 12 x 6 | `SIGMA_PROP` | 0.1 | 12 | -0.00878 ± 0.005 | 0.0188 | 0.0173 | 0.0157 | 0.0614 | 92% (11/12, ±17) |
| iv_truth_2cmt | 12 x 6 | `V` | 10 | 12 | 0.389 ± 0.18 | 0.712 | 0.623 | 1.22 | 4.8 | 92% (11/12, ±17) |
| iv_truth_2cmt | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 12 | -0.00595 ± 0.0089 | 0.0302 | 0.031 | 0.0276 | 0.108 | 100% (12/12, ±12) |
| iv_truth_2cmt | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 12 | 0.00491 ± 0.014 | 0.0471 | 0.049 | 0.0405 | 0.159 | 92% (11/12, ±17) |
| iv_truth_2cmt | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 12 | -0.0105 ± 0.0093 | 0.0326 | 0.0322 | 0.0389 | 0.152 | 92% (11/12, ±17) |
| iv_truth_2cmt | 24 x 3 | `CL` | 1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 24 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 24 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 24 x 3 | `V` | 10 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| iv_truth_2cmt | 24 x 6 | `CL` | 1 | 13 | 0.0232 ± 0.022 | 0.0784 | 0.078 | 0.0646 | 0.253 | 77% (10/13, ±21) |
| iv_truth_2cmt | 24 x 6 | `SIGMA_ADD` | 0.05 | 13 | 0.0208 ± 0.0086 | 0.0364 | 0.0312 | 0.0371 | 0.146 | 92% (12/13, ±16) |
| iv_truth_2cmt | 24 x 6 | `SIGMA_PROP` | 0.1 | 13 | -0.00561 ± 0.0027 | 0.0108 | 0.00958 | 0.0103 | 0.0405 | 85% (11/13, ±19) |
| iv_truth_2cmt | 24 x 6 | `V` | 10 | 13 | -0.0484 ± 0.25 | 0.851 | 0.884 | 0.878 | 3.44 | 100% (13/13, ±11) |
| iv_truth_2cmt | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 13 | -0.00334 ± 0.005 | 0.0178 | 0.0182 | 0.0199 | 0.0781 | 92% (12/13, ±16) |
| iv_truth_2cmt | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 13 | 0.00241 ± 0.011 | 0.0379 | 0.0394 | 0.0278 | 0.109 | 85% (11/13, ±19) |
| iv_truth_2cmt | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 13 | 0.00146 ± 0.012 | 0.04 | 0.0416 | 0.0332 | 0.13 | 92% (12/13, ±16) |
| iv_truth_2cmt | 48 x 6 | `CL` | 1 | 13 | 0.0231 ± 0.014 | 0.0543 | 0.0512 | 0.0453 | 0.178 | 77% (10/13, ±21) |
| iv_truth_2cmt | 48 x 6 | `SIGMA_ADD` | 0.05 | 13 | 0.00927 ± 0.0066 | 0.0245 | 0.0237 | 0.0282 | 0.111 | 100% (13/13, ±11) |
| iv_truth_2cmt | 48 x 6 | `SIGMA_PROP` | 0.1 | 13 | -0.00107 ± 0.0021 | 0.00748 | 0.0077 | 0.007 | 0.0274 | 100% (13/13, ±11) |
| iv_truth_2cmt | 48 x 6 | `V` | 10 | 13 | 0.0246 ± 0.12 | 0.402 | 0.417 | 0.527 | 2.06 | 100% (13/13, ±11) |
| iv_truth_2cmt | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 13 | -0.00323 ± 0.0049 | 0.0174 | 0.0178 | 0.0139 | 0.0543 | 85% (11/13, ±19) |
| iv_truth_2cmt | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 13 | 0.000337 ± 0.0077 | 0.0267 | 0.0278 | 0.0193 | 0.0757 | 77% (10/13, ±21) |
| iv_truth_2cmt | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 13 | -0.00427 ± 0.0033 | 0.0123 | 0.0121 | 0.0203 | 0.0795 | 100% (13/13, ±11) |
| residual_truth_proportional | 12 x 3 | `CL` | 4 | 19 | 0.00217 ± 0.084 | 0.358 | 0.368 | 0.381 | 1.49 | 100% (19/19, ±8) |
| residual_truth_proportional | 12 x 3 | `SIGMA_PROP` | 0.15 | 19 | -0.0115 ± 0.0087 | 0.0388 | 0.038 | 0.027 | 0.106 | 79% (15/19, ±17) |
| residual_truth_proportional | 12 x 3 | `V` | 20 | 19 | 0.829 ± 0.53 | 2.4 | 2.32 | 1.89 | 7.4 | 89% (17/19, ±14) |
| residual_truth_proportional | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 19 | -0.00752 ± 0.0082 | 0.0356 | 0.0357 | 0.0321 | 0.126 | 89% (17/19, ±14) |
| residual_truth_proportional | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 19 | 0.0108 ± 0.0093 | 0.0411 | 0.0407 | 0.0459 | 0.18 | 89% (17/19, ±14) |
| residual_truth_proportional | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 19 | -0.00644 ± 0.0082 | 0.0354 | 0.0357 | 0.0424 | 0.166 | 100% (19/19, ±8) |
| residual_truth_proportional | 12 x 6 | `CL` | 4 | 20 | -0.0395 ± 0.083 | 0.364 | 0.371 | 0.372 | 1.46 | 95% (19/20, ±11) |
| residual_truth_proportional | 12 x 6 | `SIGMA_PROP` | 0.15 | 20 | -0.00576 ± 0.004 | 0.0185 | 0.018 | 0.0148 | 0.0579 | 85% (17/20, ±15) |
| residual_truth_proportional | 12 x 6 | `V` | 20 | 20 | 0.826 ± 0.49 | 2.3 | 2.2 | 1.79 | 7.02 | 90% (18/20, ±14) |
| residual_truth_proportional | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00689 ± 0.0071 | 0.0316 | 0.0316 | 0.03 | 0.118 | 90% (18/20, ±14) |
| residual_truth_proportional | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.0132 ± 0.0099 | 0.0452 | 0.0443 | 0.0448 | 0.175 | 90% (18/20, ±14) |
| residual_truth_proportional | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00924 ± 0.0077 | 0.0346 | 0.0342 | 0.0377 | 0.148 | 90% (18/20, ±14) |
| residual_truth_proportional | 24 x 3 | `CL` | 4 | 18 | -0.0205 ± 0.066 | 0.275 | 0.282 | 0.261 | 1.02 | 94% (17/18, ±12) |
| residual_truth_proportional | 24 x 3 | `SIGMA_PROP` | 0.15 | 18 | -0.00699 ± 0.0049 | 0.0213 | 0.0207 | 0.0199 | 0.0781 | 89% (16/18, ±15) |
| residual_truth_proportional | 24 x 3 | `V` | 20 | 18 | 0.558 ± 0.39 | 1.71 | 1.66 | 1.32 | 5.19 | 83% (15/18, ±17) |
| residual_truth_proportional | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 18 | -0.00735 ± 0.006 | 0.0256 | 0.0253 | 0.022 | 0.0864 | 83% (15/18, ±17) |
| residual_truth_proportional | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 18 | 0.0039 ± 0.0063 | 0.0263 | 0.0268 | 0.0306 | 0.12 | 100% (18/18, ±9) |
| residual_truth_proportional | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 18 | -0.00708 ± 0.0072 | 0.0305 | 0.0305 | 0.0297 | 0.117 | 89% (16/18, ±15) |
| residual_truth_proportional | 24 x 6 | `CL` | 4 | 20 | -0.00666 ± 0.061 | 0.267 | 0.274 | 0.261 | 1.02 | 95% (19/20, ±11) |
| residual_truth_proportional | 24 x 6 | `SIGMA_PROP` | 0.15 | 20 | -0.00497 ± 0.003 | 0.0142 | 0.0136 | 0.0105 | 0.0412 | 80% (16/20, ±17) |
| residual_truth_proportional | 24 x 6 | `V` | 20 | 20 | 0.615 ± 0.36 | 1.69 | 1.62 | 1.26 | 4.94 | 80% (16/20, ±17) |
| residual_truth_proportional | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00666 ± 0.0048 | 0.0219 | 0.0214 | 0.0204 | 0.0799 | 85% (17/20, ±15) |
| residual_truth_proportional | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00776 ± 0.0063 | 0.0283 | 0.028 | 0.0301 | 0.118 | 100% (20/20, ±8) |
| residual_truth_proportional | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00937 ± 0.0067 | 0.0307 | 0.03 | 0.0267 | 0.105 | 80% (16/20, ±17) |
| residual_truth_proportional | 48 x 6 | `CL` | 4 | 20 | -0.0321 ± 0.037 | 0.164 | 0.165 | 0.177 | 0.694 | 100% (20/20, ±8) |
| residual_truth_proportional | 48 x 6 | `SIGMA_PROP` | 0.15 | 20 | -0.00159 ± 0.0022 | 0.00982 | 0.00994 | 0.0076 | 0.0298 | 95% (19/20, ±11) |
| residual_truth_proportional | 48 x 6 | `V` | 20 | 20 | 0.345 ± 0.25 | 1.13 | 1.1 | 0.929 | 3.64 | 85% (17/20, ±15) |
| residual_truth_proportional | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00547 ± 0.0031 | 0.0146 | 0.0138 | 0.0144 | 0.0565 | 95% (19/20, ±11) |
| residual_truth_proportional | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.000238 ± 0.0037 | 0.0163 | 0.0167 | 0.0197 | 0.0772 | 100% (20/20, ±8) |
| residual_truth_proportional | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00127 ± 0.0052 | 0.0228 | 0.0234 | 0.0207 | 0.0811 | 85% (17/20, ±15) |
| iiv_truth_no_ka | 12 x 3 | `CL` | 4 | 10 | 0.141 ± 0.17 | 0.515 | 0.522 | 0.497 | 1.95 | 100% (10/10, ±14) |
| iiv_truth_no_ka | 12 x 3 | `Ka` | 1.2 | 10 | 0.11 ± 0.067 | 0.228 | 0.211 | 0.258 | 1.01 | 100% (10/10, ±14) |
| iiv_truth_no_ka | 12 x 3 | `SIGMA_ADD` | 0.05 | 10 | -0.00107 ± 0.0044 | 0.0134 | 0.0141 | 0.0131 | 0.0515 | 80% (8/10, ±23) |
| iiv_truth_no_ka | 12 x 3 | `SIGMA_PROP` | 0.1 | 10 | 0.0155 ± 0.016 | 0.0512 | 0.0514 | 0.0905 | 0.355 | 100% (10/10, ±14) |
| iiv_truth_no_ka | 12 x 3 | `V` | 20 | 10 | 1.91 ± 1.2 | 4.09 | 3.82 | 3.95 | 15.5 | 100% (10/10, ±14) |
| iiv_truth_no_ka | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 10 | -0.0177 ± 0.011 | 0.0362 | 0.0333 | 0.0287 | 0.113 | 80% (8/10, ±23) |
| iiv_truth_no_ka | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 10 | -0.00577 ± 0.015 | 0.0443 | 0.0463 | 0.0432 | 0.169 | 80% (8/10, ±23) |
| iiv_truth_no_ka | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 10 | -0.0251 ± 0.0081 | 0.0349 | 0.0256 | 0.0379 | 0.148 | 70% (7/10, ±25) |
| iiv_truth_no_ka | 12 x 6 | `CL` | 4 | 20 | -0.0837 ± 0.066 | 0.3 | 0.295 | 0.318 | 1.25 | 100% (20/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | `Ka` | 1.2 | 20 | 0.00457 ± 0.011 | 0.0475 | 0.0485 | 0.0627 | 0.246 | 100% (20/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00305 ± 0.0016 | 0.00773 | 0.00729 | 0.00759 | 0.0298 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00444 ± 0.0051 | 0.0228 | 0.0229 | 0.0189 | 0.0742 | 80% (16/20, ±17) |
| iiv_truth_no_ka | 12 x 6 | `V` | 20 | 20 | -0.21 ± 0.36 | 1.59 | 1.62 | 1.7 | 6.67 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00111 ± 0.0054 | 0.0235 | 0.024 | 0.0241 | 0.0945 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0134 ± 0.0067 | 0.0321 | 0.03 | 0.0327 | 0.128 | 85% (17/20, ±15) |
| iiv_truth_no_ka | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0165 ± 0.0058 | 0.0301 | 0.0258 | 0.0333 | 0.13 | 80% (16/20, ±17) |
| iiv_truth_no_ka | 24 x 3 | `CL` | 4 | 15 | 0.034 ± 0.11 | 0.418 | 0.431 | 0.329 | 1.29 | 87% (13/15, ±17) |
| iiv_truth_no_ka | 24 x 3 | `Ka` | 1.2 | 15 | 0.0375 ± 0.038 | 0.145 | 0.145 | 0.152 | 0.595 | 100% (15/15, ±10) |
| iiv_truth_no_ka | 24 x 3 | `SIGMA_ADD` | 0.05 | 15 | -0.00273 ± 0.0021 | 0.0083 | 0.00811 | 0.00877 | 0.0344 | 93% (14/15, ±14) |
| iiv_truth_no_ka | 24 x 3 | `SIGMA_PROP` | 0.1 | 15 | 0.00437 ± 0.014 | 0.0533 | 0.055 | 0.056 | 0.219 | 100% (15/15, ±10) |
| iiv_truth_no_ka | 24 x 3 | `V` | 20 | 15 | 0.353 ± 0.68 | 2.58 | 2.65 | 2.41 | 9.46 | 93% (14/15, ±14) |
| iiv_truth_no_ka | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 15 | -0.00833 ± 0.0057 | 0.0228 | 0.022 | 0.0226 | 0.0885 | 87% (13/15, ±17) |
| iiv_truth_no_ka | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 15 | -0.00159 ± 0.0069 | 0.026 | 0.0269 | 0.0316 | 0.124 | 93% (14/15, ±14) |
| iiv_truth_no_ka | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 15 | -0.0135 ± 0.0061 | 0.0266 | 0.0237 | 0.0303 | 0.119 | 93% (14/15, ±14) |
| iiv_truth_no_ka | 24 x 6 | `CL` | 4 | 20 | -0.0322 ± 0.054 | 0.236 | 0.24 | 0.242 | 0.947 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 24 x 6 | `Ka` | 1.2 | 20 | 0.00325 ± 0.0085 | 0.0373 | 0.0381 | 0.0446 | 0.175 | 100% (20/20, ±8) |
| iiv_truth_no_ka | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00196 ± 0.0014 | 0.00621 | 0.00605 | 0.00531 | 0.0208 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00445 ± 0.0033 | 0.0149 | 0.0146 | 0.0133 | 0.0519 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 24 x 6 | `V` | 20 | 20 | -0.14 ± 0.27 | 1.19 | 1.21 | 1.3 | 5.08 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00172 ± 0.0045 | 0.0195 | 0.02 | 0.0191 | 0.0748 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00389 ± 0.0047 | 0.0208 | 0.021 | 0.0259 | 0.101 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00297 ± 0.006 | 0.0263 | 0.0268 | 0.0274 | 0.108 | 90% (18/20, ±14) |
| iiv_truth_no_ka | 48 x 6 | `CL` | 4 | 20 | -0.0545 ± 0.043 | 0.195 | 0.192 | 0.175 | 0.686 | 80% (16/20, ±17) |
| iiv_truth_no_ka | 48 x 6 | `Ka` | 1.2 | 20 | -0.00175 ± 0.0063 | 0.0273 | 0.028 | 0.0323 | 0.127 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00126 ± 0.001 | 0.00469 | 0.00464 | 0.00385 | 0.0151 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000752 ± 0.002 | 0.00879 | 0.00898 | 0.00954 | 0.0374 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 48 x 6 | `V` | 20 | 20 | -0.0381 ± 0.22 | 0.974 | 0.999 | 0.949 | 3.72 | 100% (20/20, ±8) |
| iiv_truth_no_ka | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00206 ± 0.0032 | 0.0141 | 0.0143 | 0.0142 | 0.0558 | 100% (20/20, ±8) |
| iiv_truth_no_ka | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.000776 ± 0.0037 | 0.0162 | 0.0167 | 0.0193 | 0.0757 | 95% (19/20, ±11) |
| iiv_truth_no_ka | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0016 ± 0.0043 | 0.0189 | 0.0193 | 0.0204 | 0.08 | 95% (19/20, ±11) |
| tiny_peripheral_sparse | 12 x 3 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 3 | `Q` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 3 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 3 | `VP` | 2 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 12 x 6 | `CL` | 4 | 5 | 0.0569 ± 0.092 | 0.193 | 0.206 | 0.373 | 1.46 | 100% (5/5, ±22) |
| tiny_peripheral_sparse | 12 x 6 | `Q` | 0.05 | 5 | 0.259 ± 0.1 | 0.331 | 0.229 | 0.805 | 3.16 | 80% (4/5, ±29) |
| tiny_peripheral_sparse | 12 x 6 | `SIGMA_ADD` | 0.05 | 5 | -0.00388 ± 0.0038 | 0.00856 | 0.00854 | 0.00681 | 0.0267 | 80% (4/5, ±29) |
| tiny_peripheral_sparse | 12 x 6 | `SIGMA_PROP` | 0.1 | 5 | -0.0196 ± 0.012 | 0.0313 | 0.0273 | 0.0185 | 0.0726 | 80% (4/5, ±29) |
| tiny_peripheral_sparse | 12 x 6 | `V` | 20 | 5 | 0.394 ± 1.4 | 2.8 | 3.1 | 1.79 | 7.03 | 80% (4/5, ±29) |
| tiny_peripheral_sparse | 12 x 6 | `VP` | 2 | 5 | -0.473 ± 0.39 | 0.918 | 0.88 | 10 | 39.2 | 100% (5/5, ±22) |
| tiny_peripheral_sparse | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 5 | 0.000883 ± 0.013 | 0.0255 | 0.0285 | 0.0246 | 0.0966 | 100% (5/5, ±22) |
| tiny_peripheral_sparse | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 5 | -0.00339 ± 0.025 | 0.0508 | 0.0566 | 0.037 | 0.145 | 80% (4/5, ±29) |
| tiny_peripheral_sparse | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 5 | -0.00909 ± 0.026 | 0.0524 | 0.0577 | 0.0361 | 0.141 | 60% (3/5, ±33) |
| tiny_peripheral_sparse | 24 x 3 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 24 x 3 | `Q` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 24 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 24 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 24 x 3 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 24 x 3 | `VP` | 2 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| tiny_peripheral_sparse | 24 x 6 | `CL` | 4 | 8 | -1.06 ± 0.36 | 1.43 | 1.03 | 0.705 | 2.77 | 62% (5/8, ±28) |
| tiny_peripheral_sparse | 24 x 6 | `Q` | 0.05 | 8 | 0.978 ± 0.32 | 1.29 | 0.898 | 0.573 | 2.25 | 62% (5/8, ±28) |
| tiny_peripheral_sparse | 24 x 6 | `SIGMA_ADD` | 0.05 | 8 | -0.00279 ± 0.0016 | 0.005 | 0.00444 | 0.0051 | 0.02 | 100% (8/8, ±16) |
| tiny_peripheral_sparse | 24 x 6 | `SIGMA_PROP` | 0.1 | 8 | -0.00735 ± 0.0064 | 0.0186 | 0.0182 | 0.0138 | 0.0539 | 88% (7/8, ±22) |
| tiny_peripheral_sparse | 24 x 6 | `V` | 20 | 8 | 0.348 ± 0.61 | 1.65 | 1.72 | 1.26 | 4.93 | 88% (7/8, ±22) |
| tiny_peripheral_sparse | 24 x 6 | `VP` | 2 | 8 | 1.72e+03 ± 9.1e+02 | 2.96e+03 | 2.58e+03 | 3.66e+03 | 1.43e+04 | 100% (8/8, ±16) |
| tiny_peripheral_sparse | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 8 | 0.00161 ± 0.013 | 0.0346 | 0.037 | 0.0286 | 0.112 | 88% (7/8, ±22) |
| tiny_peripheral_sparse | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 8 | 0.106 ± 0.043 | 0.155 | 0.122 | 0.13 | 0.51 | 88% (7/8, ±22) |
| tiny_peripheral_sparse | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 8 | -0.00631 ± 0.011 | 0.0286 | 0.0298 | 0.0267 | 0.105 | 88% (7/8, ±22) |
| tiny_peripheral_sparse | 48 x 6 | `CL` | 4 | 7 | -1.03 ± 0.25 | 1.2 | 0.672 | 0.748 | 2.93 | 57% (4/7, ±30) |
| tiny_peripheral_sparse | 48 x 6 | `Q` | 0.05 | 7 | 0.903 ± 0.24 | 1.08 | 0.635 | 0.674 | 2.64 | 57% (4/7, ±30) |
| tiny_peripheral_sparse | 48 x 6 | `SIGMA_ADD` | 0.05 | 7 | 0.000767 ± 0.001 | 0.00258 | 0.00267 | 0.00379 | 0.0149 | 100% (7/7, ±18) |
| tiny_peripheral_sparse | 48 x 6 | `SIGMA_PROP` | 0.1 | 7 | -0.00318 ± 0.0047 | 0.012 | 0.0125 | 0.00993 | 0.0389 | 86% (6/7, ±24) |
| tiny_peripheral_sparse | 48 x 6 | `V` | 20 | 7 | 0.436 ± 0.36 | 0.975 | 0.942 | 0.919 | 3.6 | 100% (7/7, ±18) |
| tiny_peripheral_sparse | 48 x 6 | `VP` | 2 | 7 | 1.05e+03 ± 5e+02 | 1.6e+03 | 1.31e+03 | 1.6e+03 | 6.26e+03 | 100% (7/7, ±18) |
| tiny_peripheral_sparse | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 7 | -0.00837 ± 0.0075 | 0.0201 | 0.0198 | 0.0187 | 0.0733 | 100% (7/7, ±18) |
| tiny_peripheral_sparse | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 7 | 0.0695 ± 0.031 | 0.103 | 0.0815 | 0.0871 | 0.341 | 100% (7/7, ±18) |
| tiny_peripheral_sparse | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 7 | -0.0018 ± 0.0077 | 0.0189 | 0.0204 | 0.0199 | 0.0778 | 100% (7/7, ±18) |
| negative_3cmt_on_1cmt | 12 x 3 | `CL` | 4 | 11 | 0.0548 ± 0.076 | 0.245 | 0.25 | 0.386 | 1.51 | 100% (11/11, ±13) |
| negative_3cmt_on_1cmt | 12 x 3 | `SIGMA_ADD` | 0.05 | 11 | -0.00991 ± 0.0032 | 0.0141 | 0.0105 | 0.00973 | 0.0381 | 64% (7/11, ±25) |
| negative_3cmt_on_1cmt | 12 x 3 | `SIGMA_PROP` | 0.1 | 11 | 0.026 ± 0.018 | 0.0623 | 0.0593 | 0.142 | 0.557 | 100% (11/11, ±13) |
| negative_3cmt_on_1cmt | 12 x 3 | `V` | 20 | 11 | -0.788 ± 0.67 | 2.26 | 2.22 | 1.81 | 7.08 | 82% (9/11, ±21) |
| negative_3cmt_on_1cmt | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 11 | -0.0275 ± 0.011 | 0.0437 | 0.0357 | 0.0373 | 0.146 | 100% (11/11, ±13) |
| negative_3cmt_on_1cmt | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 11 | 0.00497 ± 0.016 | 0.0507 | 0.0529 | 0.0538 | 0.211 | 91% (10/11, ±18) |
| negative_3cmt_on_1cmt | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 11 | -0.00735 ± 0.0076 | 0.0253 | 0.0253 | 0.0471 | 0.185 | 100% (11/11, ±13) |
| negative_3cmt_on_1cmt | 12 x 6 | `CL` | 4 | 20 | 0.0371 ± 0.058 | 0.254 | 0.258 | 0.357 | 1.4 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00153 ± 0.0017 | 0.0077 | 0.00774 | 0.007 | 0.0274 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00352 ± 0.0042 | 0.0187 | 0.0189 | 0.0202 | 0.0792 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 12 x 6 | `V` | 20 | 20 | -0.6 ± 0.39 | 1.81 | 1.75 | 1.65 | 6.46 | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00734 ± 0.0068 | 0.0306 | 0.0305 | 0.0271 | 0.106 | 95% (19/20, ±11) |
| negative_3cmt_on_1cmt | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00351 ± 0.009 | 0.0394 | 0.0403 | 0.0398 | 0.156 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0105 ± 0.0066 | 0.0308 | 0.0297 | 0.0361 | 0.142 | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 24 x 3 | `CL` | 4 | 17 | 0.00546 ± 0.076 | 0.303 | 0.312 | 0.276 | 1.08 | 88% (15/17, ±16) |
| negative_3cmt_on_1cmt | 24 x 3 | `SIGMA_ADD` | 0.05 | 17 | -0.00181 ± 0.0023 | 0.00954 | 0.00966 | 0.00849 | 0.0333 | 94% (16/17, ±13) |
| negative_3cmt_on_1cmt | 24 x 3 | `SIGMA_PROP` | 0.1 | 17 | 0.00548 ± 0.0097 | 0.0392 | 0.04 | 0.0716 | 0.281 | 100% (17/17, ±9) |
| negative_3cmt_on_1cmt | 24 x 3 | `V` | 20 | 17 | -0.788 ± 0.25 | 1.28 | 1.04 | 1.21 | 4.75 | 88% (15/17, ±16) |
| negative_3cmt_on_1cmt | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 17 | -0.0045 ± 0.0061 | 0.0247 | 0.025 | 0.0257 | 0.101 | 100% (17/17, ±9) |
| negative_3cmt_on_1cmt | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 17 | 0.0115 ± 0.008 | 0.0342 | 0.0332 | 0.0353 | 0.138 | 94% (16/17, ±13) |
| negative_3cmt_on_1cmt | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 17 | -0.00961 ± 0.0076 | 0.0318 | 0.0312 | 0.0341 | 0.134 | 94% (16/17, ±13) |
| negative_3cmt_on_1cmt | 24 x 6 | `CL` | 4 | 20 | -0.0188 ± 0.059 | 0.256 | 0.262 | 0.257 | 1.01 | 95% (19/20, ±11) |
| negative_3cmt_on_1cmt | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00113 ± 0.001 | 0.00453 | 0.0045 | 0.00509 | 0.02 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00225 ± 0.0029 | 0.0127 | 0.0128 | 0.0143 | 0.0561 | 95% (19/20, ±11) |
| negative_3cmt_on_1cmt | 24 x 6 | `V` | 20 | 20 | -0.596 ± 0.23 | 1.18 | 1.05 | 1.19 | 4.66 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00126 ± 0.005 | 0.0219 | 0.0225 | 0.0201 | 0.0789 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00786 ± 0.0071 | 0.0318 | 0.0316 | 0.0294 | 0.115 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00615 ± 0.007 | 0.031 | 0.0312 | 0.0268 | 0.105 | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 48 x 6 | `CL` | 4 | 20 | 0.00659 ± 0.031 | 0.135 | 0.139 | 0.178 | 0.696 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000702 ± 0.00071 | 0.00319 | 0.00319 | 0.00375 | 0.0147 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00103 ± 0.0021 | 0.00913 | 0.00931 | 0.0105 | 0.041 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | `V` | 20 | 20 | -0.301 ± 0.096 | 0.514 | 0.428 | 0.895 | 3.51 | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0046 ± 0.0041 | 0.0184 | 0.0182 | 0.0143 | 0.056 | 90% (18/20, ±14) |
| negative_3cmt_on_1cmt | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00153 ± 0.0046 | 0.0203 | 0.0208 | 0.0195 | 0.0765 | 80% (16/20, ±17) |
| negative_3cmt_on_1cmt | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0013 ± 0.0041 | 0.0178 | 0.0182 | 0.0205 | 0.0803 | 95% (19/20, ±11) |
| absorption_truth_transit | 12 x 3 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 3 | `KTR` | 1.5 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 3 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 3 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 3 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 3 | `omega_variance[ETA_KA]` | 0.16 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 12 x 6 | `CL` | 4 | 18 | -0.181 ± 0.069 | 0.338 | 0.294 | 0.305 | 1.2 | 89% (16/18, ±15) |
| absorption_truth_transit | 12 x 6 | `KTR` | 1.5 | 18 | 0.0328 ± 0.041 | 0.171 | 0.173 | 0.181 | 0.71 | 94% (17/18, ±12) |
| absorption_truth_transit | 12 x 6 | `SIGMA_ADD` | 0.05 | 18 | 0.000128 ± 0.002 | 0.00826 | 0.0085 | 0.00842 | 0.033 | 89% (16/18, ±15) |
| absorption_truth_transit | 12 x 6 | `SIGMA_PROP` | 0.1 | 18 | 0.00707 ± 0.0049 | 0.0215 | 0.0208 | 0.0244 | 0.0955 | 100% (18/18, ±9) |
| absorption_truth_transit | 12 x 6 | `V` | 20 | 18 | -0.475 ± 0.39 | 1.69 | 1.67 | 1.92 | 7.51 | 94% (17/18, ±12) |
| absorption_truth_transit | 12 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 18 | -0.0017 ± 0.0071 | 0.0291 | 0.0299 | 0.0341 | 0.134 | 100% (18/18, ±9) |
| absorption_truth_transit | 12 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 18 | -0.00644 ± 0.01 | 0.0434 | 0.0442 | 0.0438 | 0.172 | 100% (18/18, ±9) |
| absorption_truth_transit | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 18 | -0.0107 ± 0.0058 | 0.0263 | 0.0247 | 0.028 | 0.11 | 94% (17/18, ±12) |
| absorption_truth_transit | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 18 | -0.0148 ± 0.0084 | 0.0375 | 0.0355 | 0.0331 | 0.13 | 83% (15/18, ±17) |
| absorption_truth_transit | 12 x 6 | `omega_variance[ETA_KA]` | 0.16 | 18 | 0.00499 ± 0.016 | 0.0677 | 0.0695 | 0.0721 | 0.283 | 78% (14/18, ±18) |
| absorption_truth_transit | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 18 | 0.00388 ± 0.013 | 0.0521 | 0.0534 | 0.0479 | 0.188 | 83% (15/18, ±17) |
| absorption_truth_transit | 24 x 3 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 3 | `KTR` | 1.5 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 3 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 3 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 3 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 3 | `omega_variance[ETA_KA]` | 0.16 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| absorption_truth_transit | 24 x 6 | `CL` | 4 | 20 | -0.0272 ± 0.051 | 0.223 | 0.227 | 0.236 | 0.927 | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | `KTR` | 1.5 | 20 | 0.00688 ± 0.031 | 0.135 | 0.138 | 0.124 | 0.485 | 90% (18/20, ±14) |
| absorption_truth_transit | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00172 ± 0.0012 | 0.00561 | 0.00547 | 0.00594 | 0.0233 | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00581 ± 0.0037 | 0.017 | 0.0164 | 0.0176 | 0.0691 | 95% (19/20, ±11) |
| absorption_truth_transit | 24 x 6 | `V` | 20 | 20 | -0.33 ± 0.27 | 1.22 | 1.2 | 1.34 | 5.26 | 95% (19/20, ±11) |
| absorption_truth_transit | 24 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | 0.000433 ± 0.0047 | 0.0203 | 0.0209 | 0.0244 | 0.0955 | 95% (19/20, ±11) |
| absorption_truth_transit | 24 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | -0.00165 ± 0.0066 | 0.029 | 0.0297 | 0.0293 | 0.115 | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00345 ± 0.0043 | 0.019 | 0.0191 | 0.0205 | 0.0804 | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00919 ± 0.0048 | 0.023 | 0.0217 | 0.025 | 0.0979 | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | `omega_variance[ETA_KA]` | 0.16 | 20 | -0.0057 ± 0.011 | 0.0482 | 0.0491 | 0.0479 | 0.188 | 90% (18/20, ±14) |
| absorption_truth_transit | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0025 ± 0.0084 | 0.0369 | 0.0378 | 0.0327 | 0.128 | 90% (18/20, ±14) |
| absorption_truth_transit | 48 x 6 | `CL` | 4 | 20 | -0.0166 ± 0.037 | 0.164 | 0.168 | 0.174 | 0.682 | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | `KTR` | 1.5 | 20 | 0.0398 ± 0.02 | 0.0977 | 0.0915 | 0.0922 | 0.362 | 95% (19/20, ±11) |
| absorption_truth_transit | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000196 ± 0.00098 | 0.00427 | 0.00438 | 0.00411 | 0.0161 | 95% (19/20, ±11) |
| absorption_truth_transit | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00408 ± 0.002 | 0.00966 | 0.00899 | 0.0121 | 0.0475 | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | `V` | 20 | 20 | -0.214 ± 0.24 | 1.09 | 1.09 | 0.962 | 3.77 | 90% (18/20, ±14) |
| absorption_truth_transit | 48 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 20 | -0.00154 ± 0.0039 | 0.0169 | 0.0173 | 0.0183 | 0.0718 | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 20 | 0.00492 ± 0.0055 | 0.0245 | 0.0247 | 0.0212 | 0.083 | 85% (17/20, ±15) |
| absorption_truth_transit | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00117 ± 0.0031 | 0.0137 | 0.014 | 0.015 | 0.0587 | 95% (19/20, ±11) |
| absorption_truth_transit | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00228 ± 0.0049 | 0.0214 | 0.0218 | 0.019 | 0.0745 | 85% (17/20, ±15) |
| absorption_truth_transit | 48 x 6 | `omega_variance[ETA_KA]` | 0.16 | 20 | 0.00396 ± 0.0087 | 0.0382 | 0.039 | 0.0357 | 0.14 | 95% (19/20, ±11) |
| absorption_truth_transit | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.000334 ± 0.0063 | 0.0274 | 0.0281 | 0.0231 | 0.0904 | 90% (18/20, ±14) |
| weak_iiv_ka_near_boundary | 12 x 3 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 3 | `Ka` | 1.2 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 3 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_variance[ETA_KA]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 12 x 6 | `CL` | 4 | 7 | 0.0605 ± 0.18 | 0.455 | 0.487 | 0.347 | 1.36 | 86% (6/7, ±24) |
| weak_iiv_ka_near_boundary | 12 x 6 | `Ka` | 1.2 | 7 | 0.0102 ± 0.012 | 0.0314 | 0.032 | 0.0748 | 0.293 | 100% (7/7, ±18) |
| weak_iiv_ka_near_boundary | 12 x 6 | `SIGMA_ADD` | 0.05 | 7 | -0.00441 ± 0.0013 | 0.0055 | 0.00354 | 0.00761 | 0.0298 | 100% (7/7, ±18) |
| weak_iiv_ka_near_boundary | 12 x 6 | `SIGMA_PROP` | 0.1 | 7 | -0.0175 ± 0.0028 | 0.0188 | 0.00746 | 0.0235 | 0.092 | 100% (7/7, ±18) |
| weak_iiv_ka_near_boundary | 12 x 6 | `V` | 20 | 7 | 1.8 ± 0.71 | 2.51 | 1.88 | 2.07 | 8.11 | 100% (7/7, ±18) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 7 | -0.00205 ± 0.0049 | 0.0121 | 0.0129 | 0.0189 | 0.0741 | 100% (7/7, ±18) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 7 | 0.00621 ± 0.0091 | 0.0231 | 0.024 | 0.0215 | 0.0842 | 100% (7/7, ±18) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 7 | -0.0278 ± 0.012 | 0.0413 | 0.033 | 0.0297 | 0.116 | 100% (7/7, ±18) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 7 | -0.00441 ± 0.0096 | 0.0238 | 0.0253 | 0.0363 | 0.142 | 86% (6/7, ±24) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_variance[ETA_KA]` | 0.01 | 7 | 0.00801 ± 0.0047 | 0.0139 | 0.0123 | 0.0201 | 0.079 | 100% (7/7, ±18) |
| weak_iiv_ka_near_boundary | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 7 | 0.00947 ± 0.026 | 0.0632 | 0.0675 | 0.0464 | 0.182 | 71% (5/7, ±28) |
| weak_iiv_ka_near_boundary | 24 x 3 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 3 | `Ka` | 1.2 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 3 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_variance[ETA_KA]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| weak_iiv_ka_near_boundary | 24 x 6 | `CL` | 4 | 12 | 0.0593 ± 0.074 | 0.252 | 0.255 | 0.242 | 0.948 | 100% (12/12, ±12) |
| weak_iiv_ka_near_boundary | 24 x 6 | `Ka` | 1.2 | 12 | 0.00948 ± 0.016 | 0.055 | 0.0566 | 0.0535 | 0.21 | 92% (11/12, ±17) |
| weak_iiv_ka_near_boundary | 24 x 6 | `SIGMA_ADD` | 0.05 | 12 | 0.000486 ± 0.0013 | 0.00443 | 0.0046 | 0.00552 | 0.0216 | 100% (12/12, ±12) |
| weak_iiv_ka_near_boundary | 24 x 6 | `SIGMA_PROP` | 0.1 | 12 | -0.0183 ± 0.0045 | 0.0236 | 0.0155 | 0.0191 | 0.0749 | 92% (11/12, ±17) |
| weak_iiv_ka_near_boundary | 24 x 6 | `V` | 20 | 12 | 0.21 ± 0.23 | 0.784 | 0.788 | 1.44 | 5.63 | 100% (12/12, ±12) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 12 | 0.00348 ± 0.0045 | 0.0154 | 0.0156 | 0.0137 | 0.0536 | 100% (12/12, ±12) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 12 | 0.0097 ± 0.0049 | 0.019 | 0.0171 | 0.0169 | 0.0662 | 92% (11/12, ±17) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 12 | -0.004 ± 0.0082 | 0.0274 | 0.0283 | 0.0218 | 0.0854 | 100% (12/12, ±12) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 12 | -0.00615 ± 0.0073 | 0.0251 | 0.0254 | 0.0253 | 0.0992 | 83% (10/12, ±20) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_variance[ETA_KA]` | 0.01 | 12 | 0.0064 ± 0.002 | 0.00916 | 0.00685 | 0.0156 | 0.061 | 100% (12/12, ±12) |
| weak_iiv_ka_near_boundary | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 12 | 0.0162 ± 0.011 | 0.0396 | 0.0377 | 0.0357 | 0.14 | 100% (12/12, ±12) |
| weak_iiv_ka_near_boundary | 48 x 6 | `CL` | 4 | 11 | -0.0145 ± 0.042 | 0.135 | 0.141 | 0.175 | 0.685 | 100% (11/11, ±13) |
| weak_iiv_ka_near_boundary | 48 x 6 | `Ka` | 1.2 | 11 | 0.0116 ± 0.012 | 0.041 | 0.0412 | 0.04 | 0.157 | 91% (10/11, ±18) |
| weak_iiv_ka_near_boundary | 48 x 6 | `SIGMA_ADD` | 0.05 | 11 | 6.19e-05 ± 0.0014 | 0.00432 | 0.00453 | 0.0039 | 0.0153 | 100% (11/11, ±13) |
| weak_iiv_ka_near_boundary | 48 x 6 | `SIGMA_PROP` | 0.1 | 11 | -0.00538 ± 0.0029 | 0.0106 | 0.00962 | 0.0132 | 0.0518 | 100% (11/11, ±13) |
| weak_iiv_ka_near_boundary | 48 x 6 | `V` | 20 | 11 | -0.278 ± 0.23 | 0.773 | 0.757 | 0.967 | 3.79 | 100% (11/11, ±13) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_covariance[ETA_KA,ETA_CL]` | 0 | 11 | 0.00681 ± 0.0031 | 0.0118 | 0.0101 | 0.0106 | 0.0415 | 91% (10/11, ±18) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_covariance[ETA_KA,ETA_V]` | 0 | 11 | 0.00384 ± 0.0047 | 0.0152 | 0.0155 | 0.0119 | 0.0465 | 100% (11/11, ±13) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 11 | -0.00105 ± 0.0059 | 0.0186 | 0.0195 | 0.0154 | 0.0603 | 100% (11/11, ±13) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 11 | -0.00088 ± 0.0063 | 0.0199 | 0.0209 | 0.0191 | 0.0749 | 91% (10/11, ±18) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_variance[ETA_KA]` | 0.01 | 11 | 0.00663 ± 0.003 | 0.0117 | 0.0101 | 0.0122 | 0.0477 | 100% (11/11, ±13) |
| weak_iiv_ka_near_boundary | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 11 | 0.00703 ± 0.0088 | 0.0287 | 0.0292 | 0.0237 | 0.093 | 91% (10/11, ±18) |
| iiv_v_vs_proportional_sparse | 12 x 3 | `CL` | 4 | 11 | 0.0863 ± 0.12 | 0.402 | 0.411 | 0.349 | 1.37 | 91% (10/11, ±18) |
| iiv_v_vs_proportional_sparse | 12 x 3 | `SIGMA_PROP` | 0.15 | 11 | -0.00748 ± 0.0077 | 0.0255 | 0.0256 | 0.0275 | 0.108 | 91% (10/11, ±18) |
| iiv_v_vs_proportional_sparse | 12 x 3 | `V` | 20 | 11 | 0.41 ± 0.34 | 1.16 | 1.14 | 1.15 | 4.52 | 100% (11/11, ±13) |
| iiv_v_vs_proportional_sparse | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 11 | 0.00451 ± 0.0058 | 0.0189 | 0.0193 | 0.0181 | 0.0709 | 100% (11/11, ±13) |
| iiv_v_vs_proportional_sparse | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 11 | -0.00873 ± 0.012 | 0.0379 | 0.0386 | 0.0376 | 0.148 | 82% (9/11, ±21) |
| iiv_v_vs_proportional_sparse | 12 x 3 | `omega_variance[ETA_V]` | 0.0225 | 11 | -0.00269 ± 0.0034 | 0.0111 | 0.0113 | 0.0169 | 0.0663 | 91% (10/11, ±18) |
| iiv_v_vs_proportional_sparse | 12 x 6 | `CL` | 4 | 14 | 0.0172 ± 0.096 | 0.346 | 0.359 | 0.325 | 1.27 | 93% (13/14, ±15) |
| iiv_v_vs_proportional_sparse | 12 x 6 | `SIGMA_PROP` | 0.15 | 14 | -0.00535 ± 0.004 | 0.0154 | 0.015 | 0.0148 | 0.0582 | 93% (13/14, ±15) |
| iiv_v_vs_proportional_sparse | 12 x 6 | `V` | 20 | 14 | 0.0663 ± 0.3 | 1.1 | 1.13 | 1.04 | 4.08 | 93% (13/14, ±15) |
| iiv_v_vs_proportional_sparse | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 14 | -0.00273 ± 0.0046 | 0.0167 | 0.0171 | 0.0153 | 0.0598 | 93% (13/14, ±15) |
| iiv_v_vs_proportional_sparse | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 14 | -0.0143 ± 0.0093 | 0.0364 | 0.0347 | 0.0334 | 0.131 | 79% (11/14, ±20) |
| iiv_v_vs_proportional_sparse | 12 x 6 | `omega_variance[ETA_V]` | 0.0225 | 14 | -0.00153 ± 0.0028 | 0.0104 | 0.0106 | 0.0135 | 0.0531 | 100% (14/14, ±11) |
| iiv_v_vs_proportional_sparse | 24 x 3 | `CL` | 4 | 14 | 0.0789 ± 0.065 | 0.246 | 0.242 | 0.257 | 1.01 | 93% (13/14, ±15) |
| iiv_v_vs_proportional_sparse | 24 x 3 | `SIGMA_PROP` | 0.15 | 14 | 0.000174 ± 0.0046 | 0.0168 | 0.0174 | 0.0207 | 0.081 | 100% (14/14, ±11) |
| iiv_v_vs_proportional_sparse | 24 x 3 | `V` | 20 | 14 | -0.154 ± 0.11 | 0.437 | 0.424 | 0.802 | 3.14 | 100% (14/14, ±11) |
| iiv_v_vs_proportional_sparse | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 14 | -0.00352 ± 0.0038 | 0.0143 | 0.0143 | 0.0132 | 0.0518 | 93% (13/14, ±15) |
| iiv_v_vs_proportional_sparse | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 14 | -0.00413 ± 0.0096 | 0.035 | 0.0361 | 0.0283 | 0.111 | 86% (12/14, ±18) |
| iiv_v_vs_proportional_sparse | 24 x 3 | `omega_variance[ETA_V]` | 0.0225 | 14 | -0.00376 ± 0.0018 | 0.00762 | 0.00688 | 0.0127 | 0.05 | 100% (14/14, ±11) |
| iiv_v_vs_proportional_sparse | 24 x 6 | `CL` | 4 | 17 | 0.0482 ± 0.066 | 0.268 | 0.271 | 0.247 | 0.97 | 88% (15/17, ±16) |
| iiv_v_vs_proportional_sparse | 24 x 6 | `SIGMA_PROP` | 0.15 | 17 | 0.00223 ± 0.0028 | 0.0113 | 0.0114 | 0.0111 | 0.0434 | 94% (16/17, ±13) |
| iiv_v_vs_proportional_sparse | 24 x 6 | `V` | 20 | 17 | -0.157 ± 0.1 | 0.445 | 0.429 | 0.73 | 2.86 | 100% (17/17, ±9) |
| iiv_v_vs_proportional_sparse | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 17 | -0.00186 ± 0.0032 | 0.0131 | 0.0133 | 0.0113 | 0.0443 | 100% (17/17, ±9) |
| iiv_v_vs_proportional_sparse | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 17 | -0.00508 ± 0.0077 | 0.0311 | 0.0316 | 0.0265 | 0.104 | 88% (15/17, ±16) |
| iiv_v_vs_proportional_sparse | 24 x 6 | `omega_variance[ETA_V]` | 0.0225 | 17 | -0.00238 ± 0.0024 | 0.00982 | 0.00982 | 0.00983 | 0.0385 | 82% (14/17, ±17) |
| iiv_v_vs_proportional_sparse | 48 x 6 | `CL` | 4 | 19 | 0.0231 ± 0.051 | 0.217 | 0.222 | 0.173 | 0.676 | 89% (17/19, ±14) |
| iiv_v_vs_proportional_sparse | 48 x 6 | `SIGMA_PROP` | 0.15 | 19 | 0.00276 ± 0.0013 | 0.00628 | 0.0058 | 0.00782 | 0.0306 | 100% (19/19, ±8) |
| iiv_v_vs_proportional_sparse | 48 x 6 | `V` | 20 | 19 | 0.00604 ± 0.11 | 0.452 | 0.464 | 0.519 | 2.04 | 100% (19/19, ±8) |
| iiv_v_vs_proportional_sparse | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0 | 19 | -0.00148 ± 0.0022 | 0.00925 | 0.00939 | 0.00787 | 0.0308 | 84% (16/19, ±16) |
| iiv_v_vs_proportional_sparse | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 19 | -0.00849 ± 0.0034 | 0.0169 | 0.015 | 0.018 | 0.0705 | 95% (18/19, ±12) |
| iiv_v_vs_proportional_sparse | 48 x 6 | `omega_variance[ETA_V]` | 0.0225 | 19 | -0.00281 ± 0.0017 | 0.0076 | 0.00726 | 0.00681 | 0.0267 | 89% (17/19, ±14) |
| deep_peripheral_extrapolation | 12 x 3 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 12 x 3 | `Q` | 0.3 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 12 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 12 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 12 x 3 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 12 x 3 | `VP` | 60 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 12 x 6 | `CL` | 4 | 3 | -1.08 ± 0.89 | 1.66 | 1.55 | 0.544 | 2.13 | 67% (2/3, ±37) |
| deep_peripheral_extrapolation | 12 x 6 | `Q` | 0.3 | 3 | 0.662 ± 0.76 | 1.27 | 1.32 | 0.452 | 1.77 | 67% (2/3, ±37) |
| deep_peripheral_extrapolation | 12 x 6 | `SIGMA_ADD` | 0.05 | 3 | -0.00678 ± 0.0023 | 0.00751 | 0.00396 | 0.00895 | 0.0351 | 100% (3/3, ±28) |
| deep_peripheral_extrapolation | 12 x 6 | `SIGMA_PROP` | 0.1 | 3 | 0.0163 ± 0.0036 | 0.0171 | 0.00625 | 0.0246 | 0.0964 | 100% (3/3, ±28) |
| deep_peripheral_extrapolation | 12 x 6 | `V` | 20 | 3 | 1.14 ± 1.7 | 2.62 | 2.88 | 1.94 | 7.59 | 100% (3/3, ±28) |
| deep_peripheral_extrapolation | 12 x 6 | `VP` | 60 | 3 | 896 ± 9.4e+02 | 1.6e+03 | 1.63e+03 | 1.08e+03 | 4.23e+03 | 67% (2/3, ±37) |
| deep_peripheral_extrapolation | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 3 | 0.00766 ± 0.023 | 0.0338 | 0.0403 | 0.0459 | 0.18 | 100% (3/3, ±28) |
| deep_peripheral_extrapolation | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 3 | 0.149 ± 0.18 | 0.29 | 0.305 | 0.196 | 0.769 | 67% (2/3, ±37) |
| deep_peripheral_extrapolation | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 3 | -0.00122 ± 0.047 | 0.0669 | 0.0819 | 0.0418 | 0.164 | 67% (2/3, ±37) |
| deep_peripheral_extrapolation | 24 x 3 | `CL` | 4 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 24 x 3 | `Q` | 0.3 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 24 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 24 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 24 x 3 | `V` | 20 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 24 x 3 | `VP` | 60 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| deep_peripheral_extrapolation | 24 x 6 | `CL` | 4 | 8 | -0.403 ± 0.3 | 0.902 | 0.862 | 0.769 | 3.01 | 88% (7/8, ±22) |
| deep_peripheral_extrapolation | 24 x 6 | `Q` | 0.3 | 8 | 0.611 ± 0.32 | 1.03 | 0.893 | 1.5 | 5.89 | 75% (6/8, ±26) |
| deep_peripheral_extrapolation | 24 x 6 | `SIGMA_ADD` | 0.05 | 8 | -0.000758 ± 0.0015 | 0.00398 | 0.00418 | 0.00501 | 0.0196 | 100% (8/8, ±16) |
| deep_peripheral_extrapolation | 24 x 6 | `SIGMA_PROP` | 0.1 | 8 | -0.00793 ± 0.004 | 0.0131 | 0.0112 | 0.0152 | 0.0597 | 100% (8/8, ±16) |
| deep_peripheral_extrapolation | 24 x 6 | `V` | 20 | 8 | -0.696 ± 0.33 | 1.12 | 0.935 | 1.49 | 5.84 | 88% (7/8, ±22) |
| deep_peripheral_extrapolation | 24 x 6 | `VP` | 60 | 8 | 510 ± 3.7e+02 | 1.1e+03 | 1.04e+03 | 958 | 3.75e+03 | 50% (4/8, ±28) |
| deep_peripheral_extrapolation | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 8 | -0.00207 ± 0.0033 | 0.00904 | 0.00941 | 0.0221 | 0.0866 | 100% (8/8, ±16) |
| deep_peripheral_extrapolation | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 8 | 0.0108 ± 0.032 | 0.0862 | 0.0915 | 0.0726 | 0.285 | 75% (6/8, ±26) |
| deep_peripheral_extrapolation | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 8 | 0.0117 ± 0.0092 | 0.0271 | 0.0262 | 0.0331 | 0.13 | 100% (8/8, ±16) |
| deep_peripheral_extrapolation | 48 x 6 | `CL` | 4 | 11 | -0.419 ± 0.28 | 0.975 | 0.923 | 0.604 | 2.37 | 82% (9/11, ±21) |
| deep_peripheral_extrapolation | 48 x 6 | `Q` | 0.3 | 11 | 0.492 ± 0.24 | 0.897 | 0.786 | 0.834 | 3.27 | 82% (9/11, ±21) |
| deep_peripheral_extrapolation | 48 x 6 | `SIGMA_ADD` | 0.05 | 11 | -6.66e-05 ± 0.00092 | 0.00291 | 0.00305 | 0.00359 | 0.0141 | 100% (11/11, ±13) |
| deep_peripheral_extrapolation | 48 x 6 | `SIGMA_PROP` | 0.1 | 11 | -0.00382 ± 0.0024 | 0.00849 | 0.00795 | 0.011 | 0.043 | 100% (11/11, ±13) |
| deep_peripheral_extrapolation | 48 x 6 | `V` | 20 | 11 | -0.0647 ± 0.35 | 1.09 | 1.15 | 0.963 | 3.78 | 91% (10/11, ±18) |
| deep_peripheral_extrapolation | 48 x 6 | `VP` | 60 | 11 | 701 ± 5e+02 | 1.72e+03 | 1.64e+03 | 904 | 3.55e+03 | 73% (8/11, ±23) |
| deep_peripheral_extrapolation | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 11 | 0.00596 ± 0.0043 | 0.0149 | 0.0143 | 0.0173 | 0.0677 | 100% (11/11, ±13) |
| deep_peripheral_extrapolation | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 11 | 0.0392 ± 0.029 | 0.101 | 0.0974 | 0.0616 | 0.241 | 100% (11/11, ±13) |
| deep_peripheral_extrapolation | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 11 | -0.00202 ± 0.0039 | 0.0124 | 0.0128 | 0.0201 | 0.0787 | 100% (11/11, ±13) |
| blq_censored_1cmt | 12 x 3 | `CL` | 4 | 13 | -0.0368 ± 0.12 | 0.423 | 0.438 | 0.312 | 1.22 | 85% (11/13, ±19) |
| blq_censored_1cmt | 12 x 3 | `SIGMA_ADD` | 0.05 | 13 | -0.00999 ± 0.007 | 0.0262 | 0.0252 | 0.0217 | 0.0852 | 77% (10/13, ±21) |
| blq_censored_1cmt | 12 x 3 | `SIGMA_PROP` | 0.1 | 13 | -0.00236 ± 0.016 | 0.0556 | 0.0579 | 0.112 | 0.441 | 100% (13/13, ±11) |
| blq_censored_1cmt | 12 x 3 | `V` | 20 | 13 | -0.747 ± 0.42 | 1.62 | 1.5 | 1.67 | 6.53 | 92% (12/13, ±16) |
| blq_censored_1cmt | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 13 | 0.000739 ± 0.0067 | 0.0233 | 0.0242 | 0.0294 | 0.115 | 92% (12/13, ±16) |
| blq_censored_1cmt | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 13 | -0.0234 ± 0.009 | 0.0391 | 0.0326 | 0.0346 | 0.136 | 77% (10/13, ±21) |
| blq_censored_1cmt | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 13 | -0.0119 ± 0.0085 | 0.0319 | 0.0308 | 0.0435 | 0.171 | 92% (12/13, ±16) |
| blq_censored_1cmt | 12 x 6 | `CL` | 4 | 20 | -0.047 ± 0.085 | 0.373 | 0.38 | 0.301 | 1.18 | 90% (18/20, ±14) |
| blq_censored_1cmt | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00889 ± 0.0023 | 0.0135 | 0.0105 | 0.0107 | 0.0421 | 85% (17/20, ±15) |
| blq_censored_1cmt | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.0037 ± 0.0041 | 0.0182 | 0.0183 | 0.0213 | 0.0835 | 100% (20/20, ±8) |
| blq_censored_1cmt | 12 x 6 | `V` | 20 | 20 | -0.742 ± 0.28 | 1.44 | 1.27 | 1.72 | 6.73 | 100% (20/20, ±8) |
| blq_censored_1cmt | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00362 ± 0.0073 | 0.0319 | 0.0325 | 0.0257 | 0.101 | 95% (19/20, ±11) |
| blq_censored_1cmt | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0216 ± 0.0062 | 0.0346 | 0.0278 | 0.0296 | 0.116 | 75% (15/20, ±18) |
| blq_censored_1cmt | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 4.58e-06 ± 0.009 | 0.0392 | 0.0402 | 0.0405 | 0.159 | 90% (18/20, ±14) |
| blq_censored_1cmt | 24 x 3 | `CL` | 4 | 16 | -0.0182 ± 0.069 | 0.268 | 0.277 | 0.239 | 0.937 | 94% (15/16, ±14) |
| blq_censored_1cmt | 24 x 3 | `SIGMA_ADD` | 0.05 | 16 | -0.00393 ± 0.0047 | 0.0185 | 0.0187 | 0.0146 | 0.0574 | 88% (14/16, ±16) |
| blq_censored_1cmt | 24 x 3 | `SIGMA_PROP` | 0.1 | 16 | -0.0211 ± 0.013 | 0.0549 | 0.0524 | 0.084 | 0.329 | 100% (16/16, ±10) |
| blq_censored_1cmt | 24 x 3 | `V` | 20 | 16 | -0.318 ± 0.14 | 0.63 | 0.562 | 1.21 | 4.75 | 100% (16/16, ±10) |
| blq_censored_1cmt | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 16 | -0.0047 ± 0.0039 | 0.016 | 0.0158 | 0.0217 | 0.0849 | 100% (16/16, ±10) |
| blq_censored_1cmt | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 16 | -0.014 ± 0.0069 | 0.0303 | 0.0277 | 0.0268 | 0.105 | 81% (13/16, ±18) |
| blq_censored_1cmt | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 16 | -0.00733 ± 0.0073 | 0.0291 | 0.0291 | 0.0302 | 0.118 | 94% (15/16, ±14) |
| blq_censored_1cmt | 24 x 6 | `CL` | 4 | 20 | -0.0372 ± 0.048 | 0.212 | 0.214 | 0.234 | 0.916 | 95% (19/20, ±11) |
| blq_censored_1cmt | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00222 ± 0.0021 | 0.00937 | 0.00934 | 0.00761 | 0.0298 | 90% (18/20, ±14) |
| blq_censored_1cmt | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00115 ± 0.0038 | 0.0165 | 0.0169 | 0.015 | 0.0587 | 95% (19/20, ±11) |
| blq_censored_1cmt | 24 x 6 | `V` | 20 | 20 | -0.317 ± 0.15 | 0.734 | 0.679 | 1.21 | 4.76 | 100% (20/20, ±8) |
| blq_censored_1cmt | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0034 ± 0.0038 | 0.017 | 0.017 | 0.0182 | 0.0713 | 100% (20/20, ±8) |
| blq_censored_1cmt | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00876 ± 0.0054 | 0.0253 | 0.0243 | 0.0246 | 0.0965 | 80% (16/20, ±17) |
| blq_censored_1cmt | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00584 ± 0.0064 | 0.0285 | 0.0286 | 0.0268 | 0.105 | 90% (18/20, ±14) |
| blq_censored_1cmt | 48 x 6 | `CL` | 4 | 20 | -0.0833 ± 0.031 | 0.159 | 0.139 | 0.167 | 0.656 | 85% (17/20, ±15) |
| blq_censored_1cmt | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00126 ± 0.0018 | 0.00811 | 0.00823 | 0.00536 | 0.021 | 90% (18/20, ±14) |
| blq_censored_1cmt | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -1.88e-06 ± 0.003 | 0.0132 | 0.0136 | 0.0105 | 0.0413 | 90% (18/20, ±14) |
| blq_censored_1cmt | 48 x 6 | `V` | 20 | 20 | -0.313 ± 0.13 | 0.65 | 0.585 | 0.867 | 3.4 | 100% (20/20, ±8) |
| blq_censored_1cmt | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00162 ± 0.0031 | 0.0136 | 0.0139 | 0.0133 | 0.052 | 95% (19/20, ±11) |
| blq_censored_1cmt | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00526 ± 0.0044 | 0.0199 | 0.0197 | 0.0181 | 0.071 | 85% (17/20, ±15) |
| blq_censored_1cmt | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00453 ± 0.0054 | 0.0239 | 0.0241 | 0.0193 | 0.0756 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 12 x 3 | `CL` | 4 | 11 | -0.181 ± 0.13 | 0.463 | 0.447 | 0.338 | 1.32 | 73% (8/11, ±23) |
| covariate_wt_on_cl | 12 x 3 | `SIGMA_ADD` | 0.05 | 11 | -0.00893 ± 0.0026 | 0.0122 | 0.00874 | 0.0121 | 0.0473 | 91% (10/11, ±18) |
| covariate_wt_on_cl | 12 x 3 | `SIGMA_PROP` | 0.1 | 11 | 0.0234 ± 0.014 | 0.0506 | 0.047 | 0.0659 | 0.258 | 100% (11/11, ±13) |
| covariate_wt_on_cl | 12 x 3 | `THETA_WT_CL` | 0.75 | 11 | 0.0321 ± 0.15 | 0.468 | 0.49 | 0.341 | 1.34 | 82% (9/11, ±21) |
| covariate_wt_on_cl | 12 x 3 | `V` | 20 | 11 | 0.215 ± 0.51 | 1.63 | 1.7 | 1.85 | 7.25 | 91% (10/11, ±18) |
| covariate_wt_on_cl | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 11 | -0.00598 ± 0.0077 | 0.0252 | 0.0256 | 0.0317 | 0.124 | 100% (11/11, ±13) |
| covariate_wt_on_cl | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 11 | -0.0126 ± 0.0094 | 0.0323 | 0.0312 | 0.0388 | 0.152 | 91% (10/11, ±18) |
| covariate_wt_on_cl | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 11 | -0.00696 ± 0.0081 | 0.0265 | 0.0268 | 0.0441 | 0.173 | 100% (11/11, ±13) |
| covariate_wt_on_cl | 12 x 6 | `CL` | 4 | 20 | 0.0242 ± 0.1 | 0.449 | 0.46 | 0.335 | 1.31 | 80% (16/20, ±17) |
| covariate_wt_on_cl | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.0023 ± 0.0016 | 0.00715 | 0.00694 | 0.00728 | 0.0285 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00645 ± 0.0042 | 0.0194 | 0.0187 | 0.0233 | 0.0914 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 12 x 6 | `THETA_WT_CL` | 0.75 | 20 | -0.0179 ± 0.084 | 0.365 | 0.375 | 0.32 | 1.26 | 90% (18/20, ±14) |
| covariate_wt_on_cl | 12 x 6 | `V` | 20 | 20 | -0.144 ± 0.46 | 2 | 2.04 | 1.8 | 7.05 | 85% (17/20, ±15) |
| covariate_wt_on_cl | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00345 ± 0.0062 | 0.0271 | 0.0275 | 0.0271 | 0.106 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.019 ± 0.0052 | 0.0295 | 0.0231 | 0.0311 | 0.122 | 85% (17/20, ±15) |
| covariate_wt_on_cl | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0013 ± 0.0082 | 0.036 | 0.0369 | 0.0418 | 0.164 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 24 x 3 | `CL` | 4 | 15 | -0.0634 ± 0.084 | 0.319 | 0.324 | 0.241 | 0.945 | 93% (14/15, ±14) |
| covariate_wt_on_cl | 24 x 3 | `SIGMA_ADD` | 0.05 | 15 | -0.00256 ± 0.0023 | 0.00892 | 0.00884 | 0.00821 | 0.0322 | 87% (13/15, ±17) |
| covariate_wt_on_cl | 24 x 3 | `SIGMA_PROP` | 0.1 | 15 | 0.00241 ± 0.015 | 0.0563 | 0.0582 | 0.0647 | 0.254 | 93% (14/15, ±14) |
| covariate_wt_on_cl | 24 x 3 | `THETA_WT_CL` | 0.75 | 15 | 0.00575 ± 0.079 | 0.295 | 0.306 | 0.23 | 0.902 | 93% (14/15, ±14) |
| covariate_wt_on_cl | 24 x 3 | `V` | 20 | 15 | -0.00694 ± 0.31 | 1.18 | 1.22 | 1.41 | 5.54 | 100% (15/15, ±10) |
| covariate_wt_on_cl | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 15 | 0.0047 ± 0.0057 | 0.0218 | 0.022 | 0.0237 | 0.093 | 100% (15/15, ±10) |
| covariate_wt_on_cl | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 15 | -0.0171 ± 0.0078 | 0.0339 | 0.0303 | 0.0268 | 0.105 | 80% (12/15, ±19) |
| covariate_wt_on_cl | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 15 | 0.0161 ± 0.0089 | 0.037 | 0.0345 | 0.037 | 0.145 | 100% (15/15, ±10) |
| covariate_wt_on_cl | 24 x 6 | `CL` | 4 | 20 | 0.00404 ± 0.064 | 0.28 | 0.287 | 0.25 | 0.979 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00108 ± 0.0012 | 0.00519 | 0.00521 | 0.00535 | 0.021 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00162 ± 0.0033 | 0.0145 | 0.0148 | 0.0157 | 0.0615 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 24 x 6 | `THETA_WT_CL` | 0.75 | 20 | 0.00883 ± 0.058 | 0.253 | 0.259 | 0.23 | 0.902 | 90% (18/20, ±14) |
| covariate_wt_on_cl | 24 x 6 | `V` | 20 | 20 | -0.241 ± 0.29 | 1.29 | 1.3 | 1.34 | 5.27 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00656 ± 0.0039 | 0.0181 | 0.0174 | 0.0207 | 0.081 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0103 ± 0.0047 | 0.0228 | 0.0209 | 0.0243 | 0.0953 | 85% (17/20, ±15) |
| covariate_wt_on_cl | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0138 ± 0.0059 | 0.029 | 0.0262 | 0.0326 | 0.128 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `CL` | 4 | 20 | 0.0116 ± 0.037 | 0.163 | 0.167 | 0.176 | 0.691 | 95% (19/20, ±11) |
| covariate_wt_on_cl | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | -2.15e-05 ± 0.00073 | 0.00316 | 0.00324 | 0.00366 | 0.0143 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.000781 ± 0.0017 | 0.00736 | 0.00751 | 0.0108 | 0.0423 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `THETA_WT_CL` | 0.75 | 20 | 0.0386 ± 0.035 | 0.159 | 0.159 | 0.168 | 0.658 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `V` | 20 | 20 | 0.0102 ± 0.17 | 0.758 | 0.778 | 0.961 | 3.77 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00217 ± 0.0026 | 0.0116 | 0.0117 | 0.0146 | 0.0573 | 100% (20/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00636 ± 0.0037 | 0.0175 | 0.0167 | 0.018 | 0.0705 | 85% (17/20, ±15) |
| covariate_wt_on_cl | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.0127 ± 0.0041 | 0.022 | 0.0184 | 0.0229 | 0.0897 | 100% (20/20, ±8) |
| covariate_weak_effect | 12 x 3 | `CL` | 4 | 13 | 0.111 ± 0.13 | 0.456 | 0.461 | 0.405 | 1.59 | 100% (13/13, ±11) |
| covariate_weak_effect | 12 x 3 | `SIGMA_ADD` | 0.05 | 13 | -0.00684 ± 0.0042 | 0.0161 | 0.0151 | 0.0113 | 0.0442 | 69% (9/13, ±22) |
| covariate_weak_effect | 12 x 3 | `SIGMA_PROP` | 0.1 | 13 | 0.0323 ± 0.024 | 0.0907 | 0.0882 | 0.0999 | 0.391 | 92% (12/13, ±16) |
| covariate_weak_effect | 12 x 3 | `THETA_WT_CL` | 0.2 | 13 | 0.0683 ± 0.12 | 0.435 | 0.447 | 0.389 | 1.53 | 92% (12/13, ±16) |
| covariate_weak_effect | 12 x 3 | `V` | 20 | 13 | -0.185 ± 0.4 | 1.39 | 1.44 | 1.75 | 6.87 | 100% (13/13, ±11) |
| covariate_weak_effect | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 13 | -0.00919 ± 0.0066 | 0.0246 | 0.0238 | 0.0337 | 0.132 | 100% (13/13, ±11) |
| covariate_weak_effect | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 13 | -0.00739 ± 0.016 | 0.057 | 0.0588 | 0.0464 | 0.182 | 85% (11/13, ±19) |
| covariate_weak_effect | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 13 | -0.0222 ± 0.0097 | 0.0404 | 0.0351 | 0.0437 | 0.171 | 92% (12/13, ±16) |
| covariate_weak_effect | 12 x 6 | `CL` | 4 | 20 | 0.0386 ± 0.08 | 0.35 | 0.357 | 0.357 | 1.4 | 100% (20/20, ±8) |
| covariate_weak_effect | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.000486 ± 0.0018 | 0.00789 | 0.00808 | 0.00711 | 0.0279 | 95% (19/20, ±11) |
| covariate_weak_effect | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00158 ± 0.0064 | 0.0279 | 0.0286 | 0.0209 | 0.082 | 90% (18/20, ±14) |
| covariate_weak_effect | 12 x 6 | `THETA_WT_CL` | 0.2 | 20 | 0.0834 ± 0.086 | 0.384 | 0.384 | 0.352 | 1.38 | 90% (18/20, ±14) |
| covariate_weak_effect | 12 x 6 | `V` | 20 | 20 | -0.606 ± 0.34 | 1.61 | 1.53 | 1.67 | 6.54 | 95% (19/20, ±11) |
| covariate_weak_effect | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00347 ± 0.0045 | 0.0201 | 0.0203 | 0.0276 | 0.108 | 100% (20/20, ±8) |
| covariate_weak_effect | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0103 ± 0.0079 | 0.036 | 0.0354 | 0.0348 | 0.137 | 80% (16/20, ±17) |
| covariate_weak_effect | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00801 ± 0.006 | 0.0272 | 0.0267 | 0.0374 | 0.146 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 3 | `CL` | 4 | 14 | -0.0532 ± 0.059 | 0.218 | 0.219 | 0.276 | 1.08 | 100% (14/14, ±11) |
| covariate_weak_effect | 24 x 3 | `SIGMA_ADD` | 0.05 | 14 | -0.00252 ± 0.0036 | 0.0132 | 0.0134 | 0.00866 | 0.0339 | 79% (11/14, ±20) |
| covariate_weak_effect | 24 x 3 | `SIGMA_PROP` | 0.1 | 14 | 0.0389 ± 0.015 | 0.0658 | 0.0551 | 0.0629 | 0.247 | 93% (13/14, ±15) |
| covariate_weak_effect | 24 x 3 | `THETA_WT_CL` | 0.2 | 14 | -0.0797 ± 0.052 | 0.202 | 0.193 | 0.262 | 1.03 | 100% (14/14, ±11) |
| covariate_weak_effect | 24 x 3 | `V` | 20 | 14 | 0.0631 ± 0.37 | 1.33 | 1.37 | 1.25 | 4.89 | 93% (13/14, ±15) |
| covariate_weak_effect | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 14 | -0.0136 ± 0.0028 | 0.017 | 0.0105 | 0.0247 | 0.097 | 100% (14/14, ±11) |
| covariate_weak_effect | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 14 | -0.00217 ± 0.011 | 0.0382 | 0.0396 | 0.0336 | 0.132 | 100% (14/14, ±11) |
| covariate_weak_effect | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 14 | -0.0216 ± 0.007 | 0.0333 | 0.0263 | 0.0317 | 0.124 | 86% (12/14, ±18) |
| covariate_weak_effect | 24 x 6 | `CL` | 4 | 20 | -0.0204 ± 0.049 | 0.215 | 0.22 | 0.259 | 1.02 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00183 ± 0.0012 | 0.00544 | 0.00525 | 0.00535 | 0.021 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00171 ± 0.0038 | 0.0167 | 0.017 | 0.0146 | 0.0572 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 6 | `THETA_WT_CL` | 0.2 | 20 | -0.0139 ± 0.053 | 0.233 | 0.239 | 0.248 | 0.972 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 6 | `V` | 20 | 20 | -0.158 ± 0.28 | 1.23 | 1.25 | 1.22 | 4.78 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.0049 ± 0.0033 | 0.0153 | 0.0149 | 0.0195 | 0.0766 | 95% (19/20, ±11) |
| covariate_weak_effect | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00143 ± 0.0059 | 0.0257 | 0.0264 | 0.0268 | 0.105 | 100% (20/20, ±8) |
| covariate_weak_effect | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00711 ± 0.0039 | 0.0182 | 0.0172 | 0.0265 | 0.104 | 95% (19/20, ±11) |
| covariate_weak_effect | 48 x 6 | `CL` | 4 | 20 | -0.0136 ± 0.041 | 0.181 | 0.185 | 0.178 | 0.698 | 100% (20/20, ±8) |
| covariate_weak_effect | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00081 ± 0.00064 | 0.00292 | 0.00288 | 0.00372 | 0.0146 | 100% (20/20, ±8) |
| covariate_weak_effect | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000783 ± 0.0025 | 0.0111 | 0.0114 | 0.0104 | 0.0407 | 95% (19/20, ±11) |
| covariate_weak_effect | 48 x 6 | `THETA_WT_CL` | 0.2 | 20 | 0.0203 ± 0.039 | 0.173 | 0.176 | 0.168 | 0.658 | 95% (19/20, ±11) |
| covariate_weak_effect | 48 x 6 | `V` | 20 | 20 | -0.0981 ± 0.21 | 0.926 | 0.945 | 0.9 | 3.53 | 95% (19/20, ±11) |
| covariate_weak_effect | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.000876 ± 0.0022 | 0.00981 | 0.01 | 0.0138 | 0.0542 | 100% (20/20, ±8) |
| covariate_weak_effect | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.005 ± 0.0044 | 0.0197 | 0.0196 | 0.0182 | 0.0714 | 90% (18/20, ±14) |
| covariate_weak_effect | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.000223 ± 0.0036 | 0.0158 | 0.0162 | 0.0202 | 0.0791 | 95% (19/20, ±11) |
| recirculation_vs_peripheral_iv | 12 x 3 | `CL` | 1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 12 x 3 | `Q` | 2 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 12 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 12 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 12 x 3 | `V` | 10 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 12 x 3 | `VP` | 5 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 12 x 6 | `CL` | 1 | 15 | 0.0113 ± 0.036 | 0.136 | 0.14 | 0.0854 | 0.335 | 73% (11/15, ±21) |
| recirculation_vs_peripheral_iv | 12 x 6 | `Q` | 2 | 15 | 1.08 ± 0.56 | 2.37 | 2.19 | 1.2 | 4.71 | 73% (11/15, ±21) |
| recirculation_vs_peripheral_iv | 12 x 6 | `SIGMA_ADD` | 0.05 | 15 | 0.0353 ± 0.0093 | 0.0495 | 0.0359 | 0.0668 | 0.262 | 100% (15/15, ±10) |
| recirculation_vs_peripheral_iv | 12 x 6 | `SIGMA_PROP` | 0.1 | 15 | -0.0133 ± 0.0034 | 0.0184 | 0.0131 | 0.0146 | 0.0573 | 87% (13/15, ±17) |
| recirculation_vs_peripheral_iv | 12 x 6 | `V` | 10 | 15 | -0.619 ± 0.33 | 1.38 | 1.28 | 1.21 | 4.73 | 93% (14/15, ±14) |
| recirculation_vs_peripheral_iv | 12 x 6 | `VP` | 5 | 15 | 1.02 ± 0.38 | 1.75 | 1.47 | 0.943 | 3.7 | 80% (12/15, ±19) |
| recirculation_vs_peripheral_iv | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 15 | -0.00483 ± 0.0074 | 0.0282 | 0.0287 | 0.0276 | 0.108 | 100% (15/15, ±10) |
| recirculation_vs_peripheral_iv | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 15 | -0.00846 ± 0.0077 | 0.0299 | 0.0297 | 0.0348 | 0.136 | 80% (12/15, ±19) |
| recirculation_vs_peripheral_iv | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 15 | 0.0119 ± 0.024 | 0.089 | 0.0913 | 0.056 | 0.219 | 80% (12/15, ±19) |
| recirculation_vs_peripheral_iv | 24 x 3 | `CL` | 1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 24 x 3 | `Q` | 2 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 24 x 3 | `SIGMA_ADD` | 0.05 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 24 x 3 | `SIGMA_PROP` | 0.1 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 24 x 3 | `V` | 10 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 24 x 3 | `VP` | 5 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 0 | — | — | — | — | — | 0% (0/0, ±50) |
| recirculation_vs_peripheral_iv | 24 x 6 | `CL` | 1 | 14 | 0.00544 ± 0.021 | 0.0748 | 0.0774 | 0.0583 | 0.229 | 86% (12/14, ±18) |
| recirculation_vs_peripheral_iv | 24 x 6 | `Q` | 2 | 14 | 0.17 ± 0.22 | 0.818 | 0.83 | 0.919 | 3.6 | 79% (11/14, ±20) |
| recirculation_vs_peripheral_iv | 24 x 6 | `SIGMA_ADD` | 0.05 | 14 | 0.0307 ± 0.0069 | 0.0395 | 0.0257 | 0.0356 | 0.139 | 100% (14/14, ±11) |
| recirculation_vs_peripheral_iv | 24 x 6 | `SIGMA_PROP` | 0.1 | 14 | -0.00865 ± 0.0019 | 0.011 | 0.007 | 0.0101 | 0.0398 | 100% (14/14, ±11) |
| recirculation_vs_peripheral_iv | 24 x 6 | `V` | 10 | 14 | -0.00362 ± 0.2 | 0.712 | 0.739 | 0.884 | 3.46 | 100% (14/14, ±11) |
| recirculation_vs_peripheral_iv | 24 x 6 | `VP` | 5 | 14 | 0.111 ± 0.2 | 0.718 | 0.736 | 0.676 | 2.65 | 86% (12/14, ±18) |
| recirculation_vs_peripheral_iv | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 14 | 0.00311 ± 0.005 | 0.0183 | 0.0188 | 0.0189 | 0.0741 | 100% (14/14, ±11) |
| recirculation_vs_peripheral_iv | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 14 | -0.0132 ± 0.0061 | 0.0258 | 0.023 | 0.0231 | 0.0907 | 79% (11/14, ±20) |
| recirculation_vs_peripheral_iv | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 14 | 0.0048 ± 0.0095 | 0.0347 | 0.0357 | 0.0348 | 0.136 | 93% (13/14, ±15) |
| recirculation_vs_peripheral_iv | 48 x 6 | `CL` | 1 | 19 | -0.00952 ± 0.012 | 0.0511 | 0.0516 | 0.0423 | 0.166 | 89% (17/19, ±14) |
| recirculation_vs_peripheral_iv | 48 x 6 | `Q` | 2 | 19 | 0.0251 ± 0.14 | 0.574 | 0.589 | 0.55 | 2.15 | 84% (16/19, ±16) |
| recirculation_vs_peripheral_iv | 48 x 6 | `SIGMA_ADD` | 0.05 | 19 | 0.00741 ± 0.0038 | 0.0177 | 0.0165 | 0.0299 | 0.117 | 100% (19/19, ±8) |
| recirculation_vs_peripheral_iv | 48 x 6 | `SIGMA_PROP` | 0.1 | 19 | -0.00166 ± 0.0011 | 0.00499 | 0.00484 | 0.00678 | 0.0266 | 95% (18/19, ±12) |
| recirculation_vs_peripheral_iv | 48 x 6 | `V` | 10 | 19 | 0.104 ± 0.091 | 0.399 | 0.395 | 0.576 | 2.26 | 100% (19/19, ±8) |
| recirculation_vs_peripheral_iv | 48 x 6 | `VP` | 5 | 19 | 0.000915 ± 0.11 | 0.476 | 0.489 | 0.421 | 1.65 | 100% (19/19, ±8) |
| recirculation_vs_peripheral_iv | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 19 | 0.0034 ± 0.003 | 0.0133 | 0.0133 | 0.0136 | 0.0534 | 100% (19/19, ±8) |
| recirculation_vs_peripheral_iv | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 19 | -0.00776 ± 0.0038 | 0.0178 | 0.0165 | 0.0175 | 0.0686 | 79% (15/19, ±17) |
| recirculation_vs_peripheral_iv | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 19 | 0.000847 ± 0.0046 | 0.0195 | 0.0201 | 0.0217 | 0.085 | 100% (19/19, ±8) |
| recirculation_negative_1cmt | 12 x 3 | `CL` | 4 | 9 | -0.0803 ± 0.11 | 0.331 | 0.341 | 0.359 | 1.41 | 89% (8/9, ±21) |
| recirculation_negative_1cmt | 12 x 3 | `SIGMA_ADD` | 0.05 | 9 | -0.0064 ± 0.0044 | 0.0139 | 0.0131 | 0.0126 | 0.0495 | 67% (6/9, ±26) |
| recirculation_negative_1cmt | 12 x 3 | `SIGMA_PROP` | 0.1 | 9 | 0.002 ± 0.02 | 0.0578 | 0.0613 | 0.0681 | 0.267 | 100% (9/9, ±15) |
| recirculation_negative_1cmt | 12 x 3 | `V` | 20 | 9 | 0.306 ± 0.49 | 1.41 | 1.46 | 1.81 | 7.08 | 89% (8/9, ±21) |
| recirculation_negative_1cmt | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 9 | -0.000707 ± 0.0085 | 0.0241 | 0.0256 | 0.0294 | 0.115 | 89% (8/9, ±21) |
| recirculation_negative_1cmt | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 9 | 0.00465 ± 0.017 | 0.0486 | 0.0513 | 0.0452 | 0.177 | 78% (7/9, ±24) |
| recirculation_negative_1cmt | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 9 | -0.00801 ± 0.016 | 0.0467 | 0.0488 | 0.0422 | 0.165 | 89% (8/9, ±21) |
| recirculation_negative_1cmt | 12 x 6 | `CL` | 4 | 19 | 0.0725 ± 0.099 | 0.426 | 0.431 | 0.348 | 1.37 | 89% (17/19, ±14) |
| recirculation_negative_1cmt | 12 x 6 | `SIGMA_ADD` | 0.05 | 19 | -0.000816 ± 0.0015 | 0.00644 | 0.00657 | 0.00748 | 0.0293 | 100% (19/19, ±8) |
| recirculation_negative_1cmt | 12 x 6 | `SIGMA_PROP` | 0.1 | 19 | -0.00109 ± 0.0047 | 0.02 | 0.0205 | 0.021 | 0.0825 | 100% (19/19, ±8) |
| recirculation_negative_1cmt | 12 x 6 | `V` | 20 | 19 | 0.341 ± 0.33 | 1.46 | 1.46 | 1.7 | 6.68 | 95% (18/19, ±12) |
| recirculation_negative_1cmt | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 19 | -0.00239 ± 0.0061 | 0.026 | 0.0266 | 0.0259 | 0.101 | 100% (19/19, ±8) |
| recirculation_negative_1cmt | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 19 | -0.00184 ± 0.0089 | 0.0378 | 0.0388 | 0.0377 | 0.148 | 84% (16/19, ±16) |
| recirculation_negative_1cmt | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 19 | -0.0119 ± 0.0082 | 0.0369 | 0.0359 | 0.0355 | 0.139 | 79% (15/19, ±17) |
| recirculation_negative_1cmt | 24 x 3 | `CL` | 4 | 12 | 0.0293 ± 0.062 | 0.209 | 0.216 | 0.256 | 1.01 | 92% (11/12, ±17) |
| recirculation_negative_1cmt | 24 x 3 | `SIGMA_ADD` | 0.05 | 12 | 0.000273 ± 0.0026 | 0.00849 | 0.00887 | 0.00881 | 0.0345 | 92% (11/12, ±17) |
| recirculation_negative_1cmt | 24 x 3 | `SIGMA_PROP` | 0.1 | 12 | 0.0212 ± 0.015 | 0.0547 | 0.0526 | 0.0643 | 0.252 | 92% (11/12, ±17) |
| recirculation_negative_1cmt | 24 x 3 | `V` | 20 | 12 | -0.13 ± 0.29 | 0.963 | 0.997 | 1.28 | 5.01 | 100% (12/12, ±12) |
| recirculation_negative_1cmt | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 12 | -0.00571 ± 0.0038 | 0.0137 | 0.013 | 0.0227 | 0.0891 | 92% (11/12, ±17) |
| recirculation_negative_1cmt | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 12 | -0.00628 ± 0.0083 | 0.0284 | 0.0289 | 0.0303 | 0.119 | 92% (11/12, ±17) |
| recirculation_negative_1cmt | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 12 | -0.00977 ± 0.0078 | 0.0276 | 0.027 | 0.0336 | 0.132 | 92% (11/12, ±17) |
| recirculation_negative_1cmt | 24 x 6 | `CL` | 4 | 20 | 0.0595 ± 0.055 | 0.246 | 0.245 | 0.246 | 0.965 | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.00119 ± 0.0011 | 0.00494 | 0.00492 | 0.00526 | 0.0206 | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00473 ± 0.0026 | 0.0124 | 0.0118 | 0.0153 | 0.06 | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | `V` | 20 | 20 | 0.0942 ± 0.25 | 1.11 | 1.14 | 1.26 | 4.94 | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 7.41e-05 ± 0.0043 | 0.0186 | 0.0191 | 0.0192 | 0.0751 | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00467 ± 0.0057 | 0.0252 | 0.0254 | 0.0259 | 0.102 | 90% (18/20, ±14) |
| recirculation_negative_1cmt | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00439 ± 0.0049 | 0.0217 | 0.0218 | 0.0275 | 0.108 | 90% (18/20, ±14) |
| recirculation_negative_1cmt | 48 x 6 | `CL` | 4 | 20 | 0.0787 ± 0.04 | 0.19 | 0.177 | 0.177 | 0.694 | 90% (18/20, ±14) |
| recirculation_negative_1cmt | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000802 ± 0.00088 | 0.00393 | 0.00395 | 0.00377 | 0.0148 | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00291 ± 0.0025 | 0.0113 | 0.0112 | 0.0108 | 0.0424 | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 48 x 6 | `V` | 20 | 20 | 0.0284 ± 0.23 | 1.02 | 1.04 | 0.909 | 3.56 | 90% (18/20, ±14) |
| recirculation_negative_1cmt | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00252 ± 0.0034 | 0.0152 | 0.0154 | 0.014 | 0.0547 | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00323 ± 0.0038 | 0.0167 | 0.0169 | 0.0186 | 0.0729 | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.000247 ± 0.0039 | 0.017 | 0.0174 | 0.0204 | 0.0799 | 95% (19/20, ±11) |
| iov_cl_lumped | 12 x 3 | `CL` | 4 | 16 | -0.0842 ± 0.098 | 0.39 | 0.393 | 0.338 | 1.32 | 94% (15/16, ±14) |
| iov_cl_lumped | 12 x 3 | `SIGMA_ADD` | 0.05 | 16 | -0.000857 ± 0.0018 | 0.00689 | 0.00706 | 0.00681 | 0.0267 | 94% (15/16, ±14) |
| iov_cl_lumped | 12 x 3 | `SIGMA_PROP` | 0.1 | 16 | 0.00391 ± 0.0041 | 0.0165 | 0.0166 | 0.0139 | 0.0547 | 88% (14/16, ±16) |
| iov_cl_lumped | 12 x 3 | `V` | 20 | 16 | 0.894 ± 0.35 | 1.61 | 1.39 | 1.73 | 6.78 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 16 | -0.0154 ± 0.0065 | 0.0295 | 0.026 | 0.0284 | 0.111 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 16 | 0.00188 ± 0.0072 | 0.0281 | 0.0289 | 0.0257 | 0.101 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 16 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 16 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 16 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 16 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 16 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 16 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 16 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 16 | -0.0144 ± 0.007 | 0.0308 | 0.0282 | 0.0299 | 0.117 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 16 | 0.0057 ± 0.0028 | 0.0124 | 0.0114 | 0.0153 | 0.06 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 16 | 0.0057 ± 0.0028 | 0.0124 | 0.0114 | 0.0153 | 0.06 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 16 | 0.0057 ± 0.0028 | 0.0124 | 0.0114 | 0.0153 | 0.06 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 16 | 0.00147 ± 0.015 | 0.0575 | 0.0594 | 0.0522 | 0.205 | 75% (12/16, ±20) |
| iov_cl_lumped | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 16 | -0.00669 ± 0.0053 | 0.0215 | 0.0211 | 0.0364 | 0.143 | 100% (16/16, ±10) |
| iov_cl_lumped | 12 x 6 | `CL` | 4 | 20 | -0.0396 ± 0.081 | 0.353 | 0.36 | 0.357 | 1.4 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000915 ± 0.0012 | 0.00545 | 0.00552 | 0.00443 | 0.0174 | 90% (18/20, ±14) |
| iov_cl_lumped | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.00143 ± 0.0019 | 0.00842 | 0.00851 | 0.00915 | 0.0359 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `V` | 20 | 20 | 0.962 ± 0.45 | 2.2 | 2.03 | 1.75 | 6.84 | 95% (19/20, ±11) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | -0.00764 ± 0.0042 | 0.0199 | 0.0188 | 0.0261 | 0.102 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00105 ± 0.0061 | 0.0266 | 0.0273 | 0.0238 | 0.0932 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00702 ± 0.0055 | 0.025 | 0.0246 | 0.0291 | 0.114 | 95% (19/20, ±11) |
| iov_cl_lumped | 12 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 20 | 0.00488 ± 0.0018 | 0.00941 | 0.00826 | 0.0135 | 0.053 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 20 | 0.00488 ± 0.0018 | 0.00941 | 0.00826 | 0.0135 | 0.053 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 20 | 0.00488 ± 0.0018 | 0.00941 | 0.00826 | 0.0135 | 0.053 | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.000103 ± 0.011 | 0.0492 | 0.0505 | 0.0476 | 0.187 | 80% (16/20, ±17) |
| iov_cl_lumped | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00524 ± 0.0055 | 0.0247 | 0.0247 | 0.0368 | 0.144 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | `CL` | 4 | 20 | -0.0205 ± 0.051 | 0.225 | 0.23 | 0.261 | 1.02 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | -4.93e-05 ± 0.0009 | 0.0039 | 0.00401 | 0.00484 | 0.019 | 90% (18/20, ±14) |
| iov_cl_lumped | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | 0.00439 ± 0.0024 | 0.0112 | 0.0106 | 0.0102 | 0.04 | 90% (18/20, ±14) |
| iov_cl_lumped | 24 x 3 | `V` | 20 | 20 | 0.545 ± 0.28 | 1.35 | 1.27 | 1.23 | 4.83 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | -0.00634 ± 0.0044 | 0.0204 | 0.0199 | 0.0204 | 0.0798 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | 0.00466 ± 0.0043 | 0.0195 | 0.0194 | 0.0177 | 0.0693 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.000506 ± 0.0054 | 0.0238 | 0.0244 | 0.022 | 0.0861 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 3 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 20 | 0.00382 ± 0.0023 | 0.0109 | 0.0105 | 0.0105 | 0.0413 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 3 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 20 | 0.00382 ± 0.0023 | 0.0109 | 0.0105 | 0.0105 | 0.0413 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 3 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 20 | 0.00382 ± 0.0023 | 0.0109 | 0.0105 | 0.0105 | 0.0413 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00541 ± 0.0083 | 0.0367 | 0.0373 | 0.0361 | 0.141 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00484 ± 0.0042 | 0.0188 | 0.0186 | 0.0261 | 0.102 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `CL` | 4 | 20 | -0.0378 ± 0.045 | 0.201 | 0.202 | 0.258 | 1.01 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.0011 ± 0.00081 | 0.00369 | 0.00362 | 0.0031 | 0.0122 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.000496 ± 0.0013 | 0.00576 | 0.00589 | 0.00644 | 0.0252 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `V` | 20 | 20 | 0.513 ± 0.27 | 1.28 | 1.2 | 1.22 | 4.79 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | -0.00391 ± 0.0032 | 0.0143 | 0.0141 | 0.018 | 0.0704 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | 0.000134 ± 0.0031 | 0.0136 | 0.014 | 0.0162 | 0.0634 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00239 ± 0.0049 | 0.0216 | 0.022 | 0.0207 | 0.0812 | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 20 | 0.00219 ± 0.0021 | 0.00921 | 0.00918 | 0.00902 | 0.0353 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 20 | 0.00219 ± 0.0021 | 0.00921 | 0.00918 | 0.00902 | 0.0353 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 20 | 0.00219 ± 0.0021 | 0.00921 | 0.00918 | 0.00902 | 0.0353 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00305 ± 0.0079 | 0.0347 | 0.0355 | 0.0336 | 0.132 | 95% (19/20, ±11) |
| iov_cl_lumped | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00648 ± 0.0042 | 0.0196 | 0.019 | 0.0251 | 0.0984 | 95% (19/20, ±11) |
| iov_cl_lumped | 48 x 6 | `CL` | 4 | 20 | -0.0238 ± 0.042 | 0.184 | 0.187 | 0.184 | 0.72 | 95% (19/20, ±11) |
| iov_cl_lumped | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00045 ± 0.00051 | 0.00227 | 0.00229 | 0.00216 | 0.00846 | 95% (19/20, ±11) |
| iov_cl_lumped | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | 0.000261 ± 0.0011 | 0.00488 | 0.005 | 0.00456 | 0.0179 | 95% (19/20, ±11) |
| iov_cl_lumped | 48 x 6 | `V` | 20 | 20 | 0.231 ± 0.19 | 0.875 | 0.866 | 0.86 | 3.37 | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | -0.00635 ± 0.0028 | 0.0139 | 0.0127 | 0.0125 | 0.049 | 95% (19/20, ±11) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00144 ± 0.0021 | 0.00932 | 0.00945 | 0.0114 | 0.0446 | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00478 ± 0.0042 | 0.0189 | 0.0188 | 0.0151 | 0.0591 | 90% (18/20, ±14) |
| iov_cl_lumped | 48 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.04 | 20 | 0.000999 ± 0.0014 | 0.00626 | 0.00634 | 0.0062 | 0.0243 | 90% (18/20, ±14) |
| iov_cl_lumped | 48 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.04 | 20 | 0.000999 ± 0.0014 | 0.00626 | 0.00634 | 0.0062 | 0.0243 | 90% (18/20, ±14) |
| iov_cl_lumped | 48 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.04 | 20 | 0.000999 ± 0.0014 | 0.00626 | 0.00634 | 0.0062 | 0.0243 | 90% (18/20, ±14) |
| iov_cl_lumped | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00506 ± 0.0046 | 0.0205 | 0.0204 | 0.0241 | 0.0944 | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0054 ± 0.003 | 0.014 | 0.0132 | 0.0179 | 0.0702 | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 3 | `CL` | 4 | 20 | -0.124 ± 0.089 | 0.405 | 0.396 | 0.346 | 1.36 | 90% (18/20, ±14) |
| iov_cl_occasion | 12 x 3 | `SIGMA_ADD` | 0.05 | 20 | 0.000725 ± 0.0016 | 0.00714 | 0.00729 | 0.00708 | 0.0277 | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.00562 ± 0.0037 | 0.017 | 0.0165 | 0.0134 | 0.0524 | 85% (17/20, ±15) |
| iov_cl_occasion | 12 x 3 | `V` | 20 | 20 | 0.635 ± 0.44 | 2.01 | 1.95 | 1.76 | 6.88 | 95% (19/20, ±11) |
| iov_cl_occasion | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.00332 ± 0.007 | 0.0307 | 0.0313 | 0.0275 | 0.108 | 95% (19/20, ±11) |
| iov_cl_occasion | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00641 ± 0.0077 | 0.0343 | 0.0346 | 0.0406 | 0.159 | 80% (16/20, ±17) |
| iov_cl_occasion | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00421 ± 0.0078 | 0.0341 | 0.0347 | 0.0364 | 0.143 | 80% (16/20, ±17) |
| iov_cl_occasion | 12 x 6 | `CL` | 4 | 20 | -0.119 ± 0.089 | 0.407 | 0.399 | 0.344 | 1.35 | 95% (19/20, ±11) |
| iov_cl_occasion | 12 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.00038 ± 0.0011 | 0.00485 | 0.00496 | 0.00444 | 0.0174 | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00189 ± 0.002 | 0.00872 | 0.00874 | 0.00907 | 0.0355 | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 6 | `V` | 20 | 20 | 0.661 ± 0.44 | 2.02 | 1.96 | 1.73 | 6.78 | 95% (19/20, ±11) |
| iov_cl_occasion | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | 0.0029 ± 0.0065 | 0.0284 | 0.029 | 0.027 | 0.106 | 95% (19/20, ±11) |
| iov_cl_occasion | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0072 ± 0.0073 | 0.0327 | 0.0327 | 0.0399 | 0.156 | 90% (18/20, ±14) |
| iov_cl_occasion | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.0064 ± 0.0072 | 0.0319 | 0.0321 | 0.0353 | 0.138 | 80% (16/20, ±17) |
| iov_cl_occasion | 24 x 3 | `CL` | 4 | 20 | -0.0568 ± 0.064 | 0.284 | 0.285 | 0.249 | 0.974 | 90% (18/20, ±14) |
| iov_cl_occasion | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | 0.00113 ± 0.0012 | 0.00539 | 0.00541 | 0.00497 | 0.0195 | 95% (19/20, ±11) |
| iov_cl_occasion | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.0013 ± 0.0024 | 0.0107 | 0.0108 | 0.00993 | 0.0389 | 95% (19/20, ±11) |
| iov_cl_occasion | 24 x 3 | `V` | 20 | 20 | 0.458 ± 0.27 | 1.25 | 1.19 | 1.27 | 4.98 | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -1.84e-05 ± 0.0033 | 0.0142 | 0.0146 | 0.0194 | 0.0762 | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0079 ± 0.0061 | 0.0275 | 0.0271 | 0.0283 | 0.111 | 90% (18/20, ±14) |
| iov_cl_occasion | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.000193 ± 0.0056 | 0.0242 | 0.0249 | 0.0271 | 0.106 | 95% (19/20, ±11) |
| iov_cl_occasion | 24 x 6 | `CL` | 4 | 20 | -0.0454 ± 0.063 | 0.28 | 0.283 | 0.25 | 0.978 | 95% (19/20, ±11) |
| iov_cl_occasion | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000324 ± 0.00095 | 0.00416 | 0.00426 | 0.00308 | 0.0121 | 85% (17/20, ±15) |
| iov_cl_occasion | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000201 ± 0.0014 | 0.00603 | 0.00618 | 0.00655 | 0.0257 | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 6 | `V` | 20 | 20 | 0.476 ± 0.25 | 1.19 | 1.12 | 1.25 | 4.9 | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00263 ± 0.0036 | 0.0157 | 0.0159 | 0.0192 | 0.0751 | 95% (19/20, ±11) |
| iov_cl_occasion | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00653 ± 0.006 | 0.027 | 0.0268 | 0.0283 | 0.111 | 85% (17/20, ±15) |
| iov_cl_occasion | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00226 ± 0.0052 | 0.0229 | 0.0234 | 0.0262 | 0.103 | 95% (19/20, ±11) |
| iov_cl_occasion | 48 x 6 | `CL` | 4 | 20 | -0.0931 ± 0.036 | 0.181 | 0.159 | 0.178 | 0.696 | 90% (18/20, ±14) |
| iov_cl_occasion | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000414 ± 0.00054 | 0.00238 | 0.0024 | 0.00218 | 0.00855 | 95% (19/20, ±11) |
| iov_cl_occasion | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.000478 ± 0.0011 | 0.0048 | 0.0049 | 0.00461 | 0.0181 | 95% (19/20, ±11) |
| iov_cl_occasion | 48 x 6 | `V` | 20 | 20 | 0.261 ± 0.18 | 0.825 | 0.803 | 0.889 | 3.49 | 95% (19/20, ±11) |
| iov_cl_occasion | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.000523 ± 0.0032 | 0.014 | 0.0144 | 0.014 | 0.055 | 95% (19/20, ±11) |
| iov_cl_occasion | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.0043 ± 0.0044 | 0.0198 | 0.0198 | 0.0205 | 0.0805 | 90% (18/20, ±14) |
| iov_cl_occasion | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | 0.000514 ± 0.0049 | 0.0214 | 0.022 | 0.0191 | 0.0747 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 12 x 3 | `CL` | 4 | 18 | -0.0355 ± 0.087 | 0.362 | 0.37 | 0.338 | 1.32 | 83% (15/18, ±17) |
| iiv_vs_iov_sparse | 12 x 3 | `SIGMA_ADD` | 0.05 | 18 | -0.000161 ± 0.0017 | 0.0069 | 0.00709 | 0.00691 | 0.0271 | 94% (17/18, ±12) |
| iiv_vs_iov_sparse | 12 x 3 | `SIGMA_PROP` | 0.1 | 18 | -0.00572 ± 0.004 | 0.0175 | 0.017 | 0.0137 | 0.0537 | 83% (15/18, ±17) |
| iiv_vs_iov_sparse | 12 x 3 | `V` | 20 | 18 | -0.0502 ± 0.4 | 1.66 | 1.71 | 1.55 | 6.09 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 18 | -0.000498 ± 0.0035 | 0.0144 | 0.0148 | 0.0136 | 0.0533 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 18 | -0.00377 ± 0.0026 | 0.0115 | 0.0111 | 0.0121 | 0.0472 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 18 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 18 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 18 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 18 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 18 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 18 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 18 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 18 | -0.0103 ± 0.0063 | 0.0279 | 0.0267 | 0.0253 | 0.0993 | 100% (18/18, ±9) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 18 | -0.000923 ± 0.0009 | 0.00383 | 0.00383 | 0.0041 | 0.0161 | 89% (16/18, ±15) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 18 | -0.000923 ± 0.0009 | 0.00383 | 0.00383 | 0.0041 | 0.0161 | 89% (16/18, ±15) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 18 | -0.000923 ± 0.0009 | 0.00383 | 0.00383 | 0.0041 | 0.0161 | 89% (16/18, ±15) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_variance[ETA_CL]` | 0.09 | 18 | -0.00365 ± 0.0067 | 0.0278 | 0.0283 | 0.0398 | 0.156 | 89% (16/18, ±15) |
| iiv_vs_iov_sparse | 12 x 3 | `omega_variance[ETA_V]` | 0.09 | 18 | -0.0188 ± 0.0058 | 0.0304 | 0.0245 | 0.0305 | 0.12 | 72% (13/18, ±19) |
| iiv_vs_iov_sparse | 12 x 6 | `CL` | 4 | 19 | -0.0388 ± 0.096 | 0.408 | 0.417 | 0.336 | 1.32 | 95% (18/19, ±12) |
| iiv_vs_iov_sparse | 12 x 6 | `SIGMA_ADD` | 0.05 | 19 | 0.000848 ± 0.00069 | 0.00307 | 0.00303 | 0.00435 | 0.017 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `SIGMA_PROP` | 0.1 | 19 | -0.00174 ± 0.0018 | 0.00771 | 0.00772 | 0.00892 | 0.035 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `V` | 20 | 19 | -0.0343 ± 0.39 | 1.64 | 1.68 | 1.63 | 6.39 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 19 | 0.00159 ± 0.0034 | 0.0147 | 0.015 | 0.012 | 0.0469 | 95% (18/19, ±12) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 19 | -0.00106 ± 0.0022 | 0.00957 | 0.00977 | 0.0109 | 0.0427 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 19 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 19 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 19 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 19 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 19 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 19 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 19 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 19 | -0.00842 ± 0.0064 | 0.0285 | 0.0279 | 0.0257 | 0.101 | 100% (19/19, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 19 | -6.89e-05 ± 0.0008 | 0.00339 | 0.00348 | 0.0034 | 0.0133 | 95% (18/19, ±12) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 19 | -6.89e-05 ± 0.0008 | 0.00339 | 0.00348 | 0.0034 | 0.0133 | 95% (18/19, ±12) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 19 | -6.89e-05 ± 0.0008 | 0.00339 | 0.00348 | 0.0034 | 0.0133 | 95% (18/19, ±12) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_variance[ETA_CL]` | 0.09 | 19 | -0.000753 ± 0.0078 | 0.0333 | 0.0342 | 0.039 | 0.153 | 89% (17/19, ±14) |
| iiv_vs_iov_sparse | 12 x 6 | `omega_variance[ETA_V]` | 0.09 | 19 | -0.0124 ± 0.0068 | 0.0313 | 0.0295 | 0.0329 | 0.129 | 79% (15/19, ±17) |
| iiv_vs_iov_sparse | 24 x 3 | `CL` | 4 | 20 | -0.0471 ± 0.056 | 0.25 | 0.252 | 0.249 | 0.977 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 3 | `SIGMA_ADD` | 0.05 | 20 | 0.00125 ± 0.00098 | 0.00444 | 0.00437 | 0.00481 | 0.0188 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 24 x 3 | `SIGMA_PROP` | 0.1 | 20 | -0.00242 ± 0.0021 | 0.00955 | 0.00947 | 0.00972 | 0.0381 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 24 x 3 | `V` | 20 | 20 | -0.0563 ± 0.3 | 1.32 | 1.36 | 1.17 | 4.6 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | 0.000341 ± 0.0019 | 0.00831 | 0.00852 | 0.00976 | 0.0383 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00164 ± 0.0018 | 0.00786 | 0.00789 | 0.00897 | 0.0352 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00283 ± 0.0036 | 0.016 | 0.0162 | 0.0189 | 0.0742 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 20 | -0.00122 ± 0.00057 | 0.00275 | 0.00254 | 0.00287 | 0.0113 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 20 | -0.00122 ± 0.00057 | 0.00275 | 0.00254 | 0.00287 | 0.0113 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 20 | -0.00122 ± 0.00057 | 0.00275 | 0.00254 | 0.00287 | 0.0113 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_variance[ETA_CL]` | 0.09 | 20 | 1.71e-05 ± 0.006 | 0.026 | 0.0267 | 0.0292 | 0.115 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 24 x 3 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00896 ± 0.0046 | 0.0221 | 0.0207 | 0.0245 | 0.096 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 6 | `CL` | 4 | 20 | -0.0365 ± 0.056 | 0.247 | 0.251 | 0.251 | 0.982 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 24 x 6 | `SIGMA_ADD` | 0.05 | 20 | 0.000417 ± 0.00049 | 0.00219 | 0.00221 | 0.00303 | 0.0119 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 24 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00343 ± 0.0014 | 0.00705 | 0.00632 | 0.00632 | 0.0248 | 85% (17/20, ±15) |
| iiv_vs_iov_sparse | 24 x 6 | `V` | 20 | 20 | -0.0704 ± 0.32 | 1.42 | 1.45 | 1.19 | 4.66 | 85% (17/20, ±15) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | 0.00105 ± 0.0017 | 0.00754 | 0.00767 | 0.00826 | 0.0324 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00154 ± 0.0017 | 0.00754 | 0.00757 | 0.00773 | 0.0303 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00318 ± 0.0039 | 0.0175 | 0.0176 | 0.0189 | 0.0739 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 20 | -0.000231 ± 0.00047 | 0.00208 | 0.00212 | 0.00236 | 0.00925 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 20 | -0.000231 ± 0.00047 | 0.00208 | 0.00212 | 0.00236 | 0.00925 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 20 | -0.000231 ± 0.00047 | 0.00208 | 0.00212 | 0.00236 | 0.00925 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | 0.00231 ± 0.0059 | 0.0259 | 0.0265 | 0.0285 | 0.112 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 24 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.00658 ± 0.0048 | 0.0221 | 0.0217 | 0.0249 | 0.0975 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 48 x 6 | `CL` | 4 | 20 | -0.0472 ± 0.04 | 0.18 | 0.179 | 0.171 | 0.671 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 48 x 6 | `SIGMA_ADD` | 0.05 | 20 | -0.000322 ± 0.00045 | 0.00197 | 0.00199 | 0.00211 | 0.00826 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `SIGMA_PROP` | 0.1 | 20 | -0.00304 ± 0.001 | 0.00534 | 0.00451 | 0.00444 | 0.0174 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 48 x 6 | `V` | 20 | 20 | -0.057 ± 0.22 | 0.97 | 0.993 | 0.872 | 3.42 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_CL]` | 0 | 20 | 0.000633 ± 0.0013 | 0.00591 | 0.00603 | 0.00564 | 0.0221 | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC1,ETA_V]` | 0 | 20 | -0.00143 ± 0.0011 | 0.00487 | 0.00477 | 0.00564 | 0.0221 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC2,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC2,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC1]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC3,CL_IOV_OCC2]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_CL]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[CL_IOV_OCC3,ETA_V]` | 0 | 20 | 0 ± 0 | 0 | 0 | 0 | 0 | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_covariance[ETA_V,ETA_CL]` | 0.01 | 20 | -0.00387 ± 0.003 | 0.0136 | 0.0134 | 0.0133 | 0.0521 | 95% (19/20, ±11) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_variance[CL_IOV_OCC1]` | 0.01 | 20 | -0.00063 ± 0.00037 | 0.00173 | 0.00165 | 0.0016 | 0.00629 | 85% (17/20, ±15) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_variance[CL_IOV_OCC2]` | 0.01 | 20 | -0.00063 ± 0.00037 | 0.00173 | 0.00165 | 0.0016 | 0.00629 | 85% (17/20, ±15) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_variance[CL_IOV_OCC3]` | 0.01 | 20 | -0.00063 ± 0.00037 | 0.00173 | 0.00165 | 0.0016 | 0.00629 | 85% (17/20, ±15) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_variance[ETA_CL]` | 0.09 | 20 | -0.00411 ± 0.0044 | 0.0195 | 0.0195 | 0.0188 | 0.0737 | 85% (17/20, ±15) |
| iiv_vs_iov_sparse | 48 x 6 | `omega_variance[ETA_V]` | 0.09 | 20 | -0.000791 ± 0.0045 | 0.0198 | 0.0203 | 0.0188 | 0.0737 | 90% (18/20, ±14) |
<!-- parameters_conditional:end -->

<!-- held_out:start -->
| Scenario | Subjects x samples | Truth candidate, mean held-out objective | Leader, mean held-out objective |
|---|---|---:|---:|
| iv_truth_1cmt | 12 x 3 | 34.066 ± 7.4 | 31.74 ± 10 |
| iv_truth_1cmt | 12 x 6 | 20.834 ± 14 | 22.219 ± 15 |
| iv_truth_1cmt | 24 x 3 | 24.423 ± 2.7 | 23.315 ± 3.3 |
| iv_truth_1cmt | 24 x 6 | -26.793 ± 8 | -30.072 ± 7.7 |
| iv_truth_1cmt | 48 x 6 | -82.251 ± 3 | -83.742 ± 2.7 |
| iv_truth_2cmt | 12 x 3 | 157.18 ± 66 | — |
| iv_truth_2cmt | 12 x 6 | 84.613 ± 5.1 | 83.308 ± 5.4 |
| iv_truth_2cmt | 24 x 3 | 126.76 ± 24 | — |
| iv_truth_2cmt | 24 x 6 | 114.34 ± 2.6 | 119.27 ± 3.4 |
| iv_truth_2cmt | 48 x 6 | 208.8 ± 3.6 | 206.1 ± 3.6 |
| residual_truth_proportional | 12 x 3 | 9.751 ± 6.1 | 11 ± 6.6 |
| residual_truth_proportional | 12 x 6 | -41.462 ± 6.1 | -40.232 ± 6.7 |
| residual_truth_proportional | 24 x 3 | -20.608 ± 2.5 | -23.005 ± 3 |
| residual_truth_proportional | 24 x 6 | -115.97 ± 6.3 | -114.17 ± 6.6 |
| residual_truth_proportional | 48 x 6 | -240.11 ± 9.2 | -242.19 ± 9.8 |
| iiv_truth_no_ka | 12 x 3 | 27.522 ± 12 | 53.613 ± 32 |
| iiv_truth_no_ka | 12 x 6 | -0.50285 ± 6.3 | 4.5821 ± 8.3 |
| iiv_truth_no_ka | 24 x 3 | 7.8806 ± 9.6 | 10.66 ± 13 |
| iiv_truth_no_ka | 24 x 6 | -53.686 ± 4 | -56.404 ± 3.3 |
| iiv_truth_no_ka | 48 x 6 | -121.17 ± 4.4 | -122.12 ± 4.9 |
| tiny_peripheral_sparse | 12 x 3 | 123.43 ± 56 | — |
| tiny_peripheral_sparse | 12 x 6 | -2.5731 ± 4.8 | -16.922 |
| tiny_peripheral_sparse | 24 x 3 | 35.029 ± 7.4 | — |
| tiny_peripheral_sparse | 24 x 6 | -34.905 ± 4.4 | — |
| tiny_peripheral_sparse | 48 x 6 | -81.49 ± 4 | — |
| negative_3cmt_on_1cmt | 12 x 3 | 29.594 ± 6.2 | 17.366 ± 2.4 |
| negative_3cmt_on_1cmt | 12 x 6 | 4.4928 ± 5.9 | 6.7511 ± 6.4 |
| negative_3cmt_on_1cmt | 24 x 3 | 23.346 ± 2.2 | 23.608 ± 2.9 |
| negative_3cmt_on_1cmt | 24 x 6 | -32.908 ± 4 | -35.54 ± 4.8 |
| negative_3cmt_on_1cmt | 48 x 6 | -80.826 ± 3.1 | -81.974 ± 3 |
| absorption_truth_transit | 12 x 3 | 158.04 ± 95 | — |
| absorption_truth_transit | 12 x 6 | 72.496 ± 18 | 76.755 ± 19 |
| absorption_truth_transit | 24 x 3 | 30.918 ± 12 | — |
| absorption_truth_transit | 24 x 6 | 14.27 ± 4.5 | 14.27 ± 4.5 |
| absorption_truth_transit | 48 x 6 | -6.1073 ± 4.3 | -6.1073 ± 4.3 |
| weak_iiv_ka_near_boundary | 12 x 3 | 121.21 ± 29 | — |
| weak_iiv_ka_near_boundary | 12 x 6 | 42.891 ± 19 | 100.5 ± 43 |
| weak_iiv_ka_near_boundary | 24 x 3 | 13.04 ± 6.9 | — |
| weak_iiv_ka_near_boundary | 24 x 6 | -40.412 ± 5.2 | -43.158 ± 4.3 |
| weak_iiv_ka_near_boundary | 48 x 6 | -102.5 ± 3.7 | -96.469 ± 4.1 |
| iiv_v_vs_proportional_sparse | 12 x 3 | 4.257 ± 6.8 | -6.517 ± 3.4 |
| iiv_v_vs_proportional_sparse | 12 x 6 | -50.822 ± 5.3 | -54.973 ± 3.1 |
| iiv_v_vs_proportional_sparse | 24 x 3 | -27.185 ± 3.3 | -32.589 ± 3.6 |
| iiv_v_vs_proportional_sparse | 24 x 6 | -125.92 ± 5.7 | -129.73 ± 6.5 |
| iiv_v_vs_proportional_sparse | 48 x 6 | -257.51 ± 8.8 | -256.71 ± 9.8 |
| deep_peripheral_extrapolation | 12 x 3 | 66.712 ± 17 | — |
| deep_peripheral_extrapolation | 12 x 6 | -2.7709 ± 4.6 | — |
| deep_peripheral_extrapolation | 24 x 3 | 55.292 ± 22 | — |
| deep_peripheral_extrapolation | 24 x 6 | -40.574 ± 3 | — |
| deep_peripheral_extrapolation | 48 x 6 | -94.688 ± 4.2 | — |
| blq_censored_1cmt | 12 x 3 | 1.4577e+06 ± 1.4e+06 | 2.4294e+06 ± 2.4e+06 |
| blq_censored_1cmt | 12 x 6 | 27.854 ± 2.9 | 26.915 ± 3.1 |
| blq_censored_1cmt | 24 x 3 | 67.44 ± 7.5 | 67.598 ± 9.3 |
| blq_censored_1cmt | 24 x 6 | 27.941 ± 2.2 | 28.496 ± 2.4 |
| blq_censored_1cmt | 48 x 6 | 39.504 ± 3.6 | 40.55 ± 3.9 |
| covariate_wt_on_cl | 12 x 3 | 79.93 ± 29 | 91.879 ± 53 |
| covariate_wt_on_cl | 12 x 6 | 20.74 ± 6 | 4.2577 ± 5.8 |
| covariate_wt_on_cl | 24 x 3 | 30.336 ± 3 | 34.268 ± 3.7 |
| covariate_wt_on_cl | 24 x 6 | -22.163 ± 5.6 | -22.208 ± 5.6 |
| covariate_wt_on_cl | 48 x 6 | -84.112 ± 3.9 | -84.112 ± 3.9 |
| covariate_weak_effect | 12 x 3 | 85.16 ± 37 | 81.158 ± 53 |
| covariate_weak_effect | 12 x 6 | 19.515 ± 13 | 11.483 ± 12 |
| covariate_weak_effect | 24 x 3 | 30.971 ± 4.1 | 33.176 ± 4.8 |
| covariate_weak_effect | 24 x 6 | -20.743 ± 5.1 | -29.612 ± 3.2 |
| covariate_weak_effect | 48 x 6 | -83.447 ± 3.8 | -84.56 ± 3.5 |
| recirculation_vs_peripheral_iv | 12 x 3 | 203.39 ± 71 | — |
| recirculation_vs_peripheral_iv | 12 x 6 | 73.138 ± 6.2 | 84.668 ± 14 |
| recirculation_vs_peripheral_iv | 24 x 3 | 150.6 ± 45 | — |
| recirculation_vs_peripheral_iv | 24 x 6 | 115.19 ± 4.1 | 115.58 ± 4.1 |
| recirculation_vs_peripheral_iv | 48 x 6 | 210.94 ± 3.2 | 210.44 ± 3.5 |
| recirculation_negative_1cmt | 12 x 3 | 81.104 ± 41 | 187.94 ± 1.6e+02 |
| recirculation_negative_1cmt | 12 x 6 | 12.817 ± 15 | -2.4606 ± 10 |
| recirculation_negative_1cmt | 24 x 3 | 28.91 ± 3.7 | 26.626 ± 8.4 |
| recirculation_negative_1cmt | 24 x 6 | -33.692 ± 5.1 | -37.167 ± 3.8 |
| recirculation_negative_1cmt | 48 x 6 | -80.35 ± 3 | -77.253 ± 7.2 |
| iov_cl_lumped | 12 x 3 | 31.288 ± 5.7 | 33.954 ± 6.9 |
| iov_cl_lumped | 12 x 6 | -47.82 ± 5.2 | -47.82 ± 5.2 |
| iov_cl_lumped | 24 x 3 | 20.857 ± 4.1 | 20.857 ± 4.1 |
| iov_cl_lumped | 24 x 6 | -149.11 ± 6.1 | -149.11 ± 6.1 |
| iov_cl_lumped | 48 x 6 | -335.81 ± 7.3 | -335.81 ± 7.3 |
| iov_cl_occasion | 12 x 3 | 25.116 ± 5.4 | 25.116 ± 5.4 |
| iov_cl_occasion | 12 x 6 | -58.938 ± 6.5 | -58.938 ± 6.5 |
| iov_cl_occasion | 24 x 3 | 10.211 ± 5.3 | 10.211 ± 5.3 |
| iov_cl_occasion | 24 x 6 | -152.79 ± 8.9 | -152.79 ± 8.9 |
| iov_cl_occasion | 48 x 6 | -330.41 ± 9.2 | -330.41 ± 9.2 |
| iiv_vs_iov_sparse | 12 x 3 | 18.636 ± 7.3 | 22.67 ± 8.2 |
| iiv_vs_iov_sparse | 12 x 6 | -59.907 ± 12 | -56.934 ± 12 |
| iiv_vs_iov_sparse | 24 x 3 | -10.191 ± 3.5 | -10.191 ± 3.5 |
| iiv_vs_iov_sparse | 24 x 6 | -195.62 ± 6.6 | -195.62 ± 6.6 |
| iiv_vs_iov_sparse | 48 x 6 | -417.19 ± 9.2 | -417.19 ± 9.2 |
<!-- held_out:end -->

The in-sample NPDE (labeled in-sample, never held-out) of the truth candidate and of the main
policy's leader, the mean of the per-replicate means and variances with their standard errors;
and the held-out agreement rates: the leader's summed held-out objective at most the truth
candidate's, and the fitted candidate with the lowest summed held-out objective being the truth.

<!-- predictive:start -->
| Scenario | Subjects x samples | Truth NPDE mean ± SE | Truth NPDE variance ± SE | Leader NPDE mean ± SE | Leader NPDE variance ± SE | Leader held-out not worse than truth | Held-out best is the truth |
|---|---|---:|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | 0.0103 ± 0.019 | 0.99 ± 0.027 | -0.00234 ± 0.029 | 0.938 ± 0.023 | 30% (6/20, ±19) | 60% (12/20, ±20) |
| iv_truth_1cmt | 12 x 6 | -0.0286 ± 0.016 | 1.1 ± 0.024 | -0.0384 ± 0.016 | 1.1 ± 0.026 | 90% (18/20, ±14) | 85% (17/20, ±15) |
| iv_truth_1cmt | 24 x 3 | -0.018 ± 0.015 | 1 ± 0.022 | -0.0246 ± 0.023 | 0.968 ± 0.028 | 50% (10/20, ±20) | 65% (13/20, ±19) |
| iv_truth_1cmt | 24 x 6 | -0.0191 ± 0.0094 | 1.07 ± 0.015 | -0.0197 ± 0.0098 | 1.07 ± 0.015 | 95% (19/20, ±11) | 80% (16/20, ±17) |
| iv_truth_1cmt | 48 x 6 | -0.0162 ± 0.0079 | 1.07 ± 0.013 | -0.0181 ± 0.0081 | 1.07 ± 0.013 | 95% (19/20, ±11) | 70% (14/20, ±19) |
| iv_truth_2cmt | 12 x 3 | -0.00218 ± 0.01 | 1.05 ± 0.027 | — | — | 0% (0/20, ±8) | 60% (12/20, ±20) |
| iv_truth_2cmt | 12 x 6 | 0.00571 ± 0.01 | 1.1 ± 0.024 | 0.0178 ± 0.014 | 1.06 ± 0.026 | 50% (10/20, ±20) | 95% (19/20, ±11) |
| iv_truth_2cmt | 24 x 3 | -0.000539 ± 0.0064 | 0.998 ± 0.011 | — | — | 0% (0/20, ±8) | 70% (14/20, ±19) |
| iv_truth_2cmt | 24 x 6 | 0.00365 ± 0.0078 | 1.07 ± 0.018 | 0.00646 ± 0.013 | 1.07 ± 0.02 | 50% (10/20, ±20) | 100% (20/20, ±8) |
| iv_truth_2cmt | 48 x 6 | 0.00256 ± 0.0064 | 1.07 ± 0.012 | -0.00116 ± 0.0084 | 1.05 ± 0.014 | 65% (13/20, ±19) | 100% (20/20, ±8) |
| residual_truth_proportional | 12 x 3 | 0.00457 ± 0.018 | 0.986 ± 0.03 | -0.00523 ± 0.02 | 1 ± 0.031 | 85% (17/20, ±15) | 70% (14/20, ±19) |
| residual_truth_proportional | 12 x 6 | 0.00924 ± 0.012 | 1.04 ± 0.023 | 0.0132 ± 0.013 | 1.03 ± 0.025 | 90% (18/20, ±14) | 75% (15/20, ±18) |
| residual_truth_proportional | 24 x 3 | 0.00109 ± 0.013 | 0.998 ± 0.022 | 0.00607 ± 0.017 | 0.984 ± 0.027 | 70% (14/20, ±19) | 80% (16/20, ±17) |
| residual_truth_proportional | 24 x 6 | 0.00962 ± 0.01 | 1 ± 0.017 | 0.00932 ± 0.011 | 1 ± 0.018 | 90% (18/20, ±14) | 80% (16/20, ±17) |
| residual_truth_proportional | 48 x 6 | 0.00574 ± 0.0079 | 1.04 ± 0.011 | 0.00648 ± 0.0087 | 1.03 ± 0.011 | 90% (18/20, ±14) | 85% (17/20, ±15) |
| iiv_truth_no_ka | 12 x 3 | -0.0394 ± 0.015 | 1.01 ± 0.029 | -0.0251 ± 0.018 | 0.977 ± 0.054 | 35% (7/20, ±19) | 95% (19/20, ±11) |
| iiv_truth_no_ka | 12 x 6 | 5.82e-06 ± 0.01 | 1.08 ± 0.02 | 0.000248 ± 0.012 | 1.11 ± 0.02 | 70% (14/20, ±19) | 90% (18/20, ±14) |
| iiv_truth_no_ka | 24 x 3 | -0.033 ± 0.011 | 1.03 ± 0.024 | -0.0266 ± 0.013 | 1.03 ± 0.026 | 75% (15/20, ±18) | 90% (18/20, ±14) |
| iiv_truth_no_ka | 24 x 6 | -0.00337 ± 0.0081 | 1.04 ± 0.016 | -0.00578 ± 0.0082 | 1.05 ± 0.019 | 85% (17/20, ±15) | 85% (17/20, ±15) |
| iiv_truth_no_ka | 48 x 6 | -0.00554 ± 0.0069 | 1.06 ± 0.016 | -0.00702 ± 0.0074 | 1.07 ± 0.019 | 90% (18/20, ±14) | 80% (16/20, ±17) |
| tiny_peripheral_sparse | 12 x 3 | -0.016 ± 0.013 | 1.03 ± 0.025 | — | — | 0% (0/20, ±8) | 10% (2/20, ±14) |
| tiny_peripheral_sparse | 12 x 6 | -0.033 ± 0.015 | 1.12 ± 0.026 | 0.223 | 0.74 | 5% (1/20, ±11) | 15% (3/20, ±15) |
| tiny_peripheral_sparse | 24 x 3 | -0.0138 ± 0.0067 | 1.03 ± 0.018 | — | — | 0% (0/20, ±8) | 20% (4/20, ±17) |
| tiny_peripheral_sparse | 24 x 6 | -0.0169 ± 0.012 | 1.1 ± 0.018 | — | — | 0% (0/20, ±8) | 30% (6/20, ±19) |
| tiny_peripheral_sparse | 48 x 6 | -0.00578 ± 0.0055 | 1.08 ± 0.01 | — | — | 0% (0/20, ±8) | 25% (5/20, ±18) |
| negative_3cmt_on_1cmt | 12 x 3 | 0.0011 ± 0.013 | 1.08 ± 0.027 | 0.0115 ± 0.022 | 1.08 ± 0.035 | 35% (7/20, ±19) | 80% (16/20, ±17) |
| negative_3cmt_on_1cmt | 12 x 6 | 0.00327 ± 0.015 | 1.07 ± 0.022 | 0.00463 ± 0.014 | 1.07 ± 0.024 | 90% (18/20, ±14) | 65% (13/20, ±19) |
| negative_3cmt_on_1cmt | 24 x 3 | -0.0228 ± 0.011 | 1.05 ± 0.023 | -0.0159 ± 0.017 | 1.05 ± 0.031 | 55% (11/20, ±20) | 80% (16/20, ±17) |
| negative_3cmt_on_1cmt | 24 x 6 | 0.00689 ± 0.01 | 1.08 ± 0.019 | 0.00494 ± 0.013 | 1.08 ± 0.022 | 75% (15/20, ±18) | 60% (12/20, ±20) |
| negative_3cmt_on_1cmt | 48 x 6 | 0.00693 ± 0.008 | 1.09 ± 0.012 | 0.00905 ± 0.0081 | 1.08 ± 0.012 | 95% (19/20, ±11) | 70% (14/20, ±19) |
| absorption_truth_transit | 12 x 3 | 0.178 ± 0.04 | 1.01 ± 0.051 | — | — | 0% (0/20, ±8) | 50% (10/20, ±20) |
| absorption_truth_transit | 12 x 6 | -0.0288 ± 0.012 | 1.03 ± 0.021 | -0.0398 ± 0.01 | 1.03 ± 0.023 | 90% (18/20, ±14) | 65% (13/20, ±19) |
| absorption_truth_transit | 24 x 3 | 0.22 ± 0.032 | 1.03 ± 0.049 | — | — | 0% (0/20, ±8) | 85% (17/20, ±15) |
| absorption_truth_transit | 24 x 6 | -0.0327 ± 0.0074 | 1.04 ± 0.014 | -0.0327 ± 0.0074 | 1.04 ± 0.014 | 100% (20/20, ±8) | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | -0.0188 ± 0.0051 | 1.05 ± 0.011 | -0.0188 ± 0.0051 | 1.05 ± 0.011 | 100% (20/20, ±8) | 100% (20/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 3 | -0.0077 ± 0.02 | 0.994 ± 0.042 | — | — | 0% (0/20, ±8) | 10% (2/20, ±14) |
| weak_iiv_ka_near_boundary | 12 x 6 | 0.0203 ± 0.015 | 1.11 ± 0.022 | 0.0196 ± 0.018 | 1.09 ± 0.051 | 35% (7/20, ±19) | 5% (1/20, ±11) |
| weak_iiv_ka_near_boundary | 24 x 3 | -0.0149 ± 0.013 | 1.02 ± 0.031 | — | — | 0% (0/20, ±8) | 20% (4/20, ±17) |
| weak_iiv_ka_near_boundary | 24 x 6 | -0.00418 ± 0.0095 | 1.09 ± 0.016 | -0.00197 ± 0.011 | 1.05 ± 0.019 | 60% (12/20, ±20) | 25% (5/20, ±18) |
| weak_iiv_ka_near_boundary | 48 x 6 | -0.00986 ± 0.0057 | 1.09 ± 0.01 | -0.0159 ± 0.0088 | 1.09 ± 0.0081 | 55% (11/20, ±20) | 20% (4/20, ±17) |
| iiv_v_vs_proportional_sparse | 12 x 3 | -0.0054 ± 0.024 | 1.02 ± 0.035 | -0.00999 ± 0.032 | 1.01 ± 0.033 | 40% (8/20, ±20) | 20% (4/20, ±17) |
| iiv_v_vs_proportional_sparse | 12 x 6 | 0.00982 ± 0.017 | 1.06 ± 0.028 | 0.0376 ± 0.018 | 1.04 ± 0.033 | 45% (9/20, ±20) | 40% (8/20, ±20) |
| iiv_v_vs_proportional_sparse | 24 x 3 | -0.0136 ± 0.015 | 0.942 ± 0.022 | -0.0136 ± 0.013 | 0.971 ± 0.031 | 40% (8/20, ±20) | 35% (7/20, ±19) |
| iiv_v_vs_proportional_sparse | 24 x 6 | -0.00539 ± 0.011 | 1.03 ± 0.023 | 0.00186 ± 0.012 | 1.03 ± 0.028 | 80% (16/20, ±17) | 75% (15/20, ±18) |
| iiv_v_vs_proportional_sparse | 48 x 6 | -0.00389 ± 0.0094 | 1.05 ± 0.014 | -0.005 ± 0.01 | 1.06 ± 0.014 | 90% (18/20, ±14) | 95% (19/20, ±11) |
| deep_peripheral_extrapolation | 12 x 3 | -0.0125 ± 0.018 | 1.05 ± 0.021 | — | — | 0% (0/20, ±8) | 5% (1/20, ±11) |
| deep_peripheral_extrapolation | 12 x 6 | 0.00755 ± 0.012 | 1.1 ± 0.021 | — | — | 0% (0/20, ±8) | 45% (9/20, ±20) |
| deep_peripheral_extrapolation | 24 x 3 | -0.0256 ± 0.0092 | 1.02 ± 0.016 | — | — | 0% (0/20, ±8) | 25% (5/20, ±18) |
| deep_peripheral_extrapolation | 24 x 6 | 0.00918 ± 0.008 | 1.05 ± 0.021 | — | — | 0% (0/20, ±8) | 20% (4/20, ±17) |
| deep_peripheral_extrapolation | 48 x 6 | -0.00364 ± 0.0041 | 1.07 ± 0.011 | — | — | 0% (0/20, ±8) | 15% (3/20, ±15) |
| blq_censored_1cmt | 12 x 3 | 0.0852 ± 0.025 | 1.08 ± 0.035 | 0.0655 ± 0.029 | 1.08 ± 0.049 | 60% (12/20, ±20) | 95% (19/20, ±11) |
| blq_censored_1cmt | 12 x 6 | 0.0432 ± 0.016 | 1.14 ± 0.03 | 0.0359 ± 0.017 | 1.13 ± 0.033 | 85% (17/20, ±15) | 90% (18/20, ±14) |
| blq_censored_1cmt | 24 x 3 | 0.119 ± 0.014 | 0.989 ± 0.026 | 0.0994 ± 0.018 | 0.963 ± 0.029 | 60% (12/20, ±20) | 65% (13/20, ±19) |
| blq_censored_1cmt | 24 x 6 | 0.0226 ± 0.014 | 1.08 ± 0.018 | 0.0164 ± 0.014 | 1.08 ± 0.02 | 90% (18/20, ±14) | 75% (15/20, ±18) |
| blq_censored_1cmt | 48 x 6 | 0.0298 ± 0.012 | 1.08 ± 0.015 | 0.0212 ± 0.012 | 1.09 ± 0.016 | 90% (18/20, ±14) | 60% (12/20, ±20) |
| covariate_wt_on_cl | 12 x 3 | 0.0129 ± 0.015 | 1.05 ± 0.028 | 0.00506 ± 0.02 | 1.1 ± 0.037 | 50% (10/20, ±20) | 30% (6/20, ±19) |
| covariate_wt_on_cl | 12 x 6 | -0.0133 ± 0.014 | 1.11 ± 0.02 | -0.0123 ± 0.015 | 1.1 ± 0.02 | 85% (17/20, ±15) | 15% (3/20, ±15) |
| covariate_wt_on_cl | 24 x 3 | -0.00805 ± 0.013 | 1.05 ± 0.019 | -0.0168 ± 0.018 | 1.05 ± 0.022 | 60% (12/20, ±20) | 40% (8/20, ±20) |
| covariate_wt_on_cl | 24 x 6 | -0.000134 ± 0.011 | 1.09 ± 0.014 | -0.00035 ± 0.011 | 1.09 ± 0.014 | 100% (20/20, ±8) | 50% (10/20, ±20) |
| covariate_wt_on_cl | 48 x 6 | -0.000138 ± 0.0065 | 1.09 ± 0.01 | -0.000138 ± 0.0065 | 1.09 ± 0.01 | 100% (20/20, ±8) | 90% (18/20, ±14) |
| covariate_weak_effect | 12 x 3 | -0.0256 ± 0.019 | 1.07 ± 0.024 | 0.0151 ± 0.023 | 1.1 ± 0.049 | 45% (9/20, ±20) | 25% (5/20, ±18) |
| covariate_weak_effect | 12 x 6 | -0.0033 ± 0.012 | 1.07 ± 0.029 | -0.00508 ± 0.01 | 1.05 ± 0.03 | 85% (17/20, ±15) | 15% (3/20, ±15) |
| covariate_weak_effect | 24 x 3 | -0.00719 ± 0.011 | 1.01 ± 0.02 | -0.00308 ± 0.016 | 0.998 ± 0.018 | 60% (12/20, ±20) | 25% (5/20, ±18) |
| covariate_weak_effect | 24 x 6 | 0.00248 ± 0.01 | 1.05 ± 0.015 | 0.00211 ± 0.01 | 1.04 ± 0.016 | 80% (16/20, ±17) | 20% (4/20, ±17) |
| covariate_weak_effect | 48 x 6 | 0.00156 ± 0.0077 | 1.08 ± 0.0091 | 0.00244 ± 0.0073 | 1.08 ± 0.0096 | 55% (11/20, ±20) | 45% (9/20, ±20) |
| recirculation_vs_peripheral_iv | 12 x 3 | -0.0185 ± 0.0095 | 1.09 ± 0.022 | — | — | 0% (0/20, ±8) | 15% (3/20, ±15) |
| recirculation_vs_peripheral_iv | 12 x 6 | -0.0229 ± 0.0088 | 1.08 ± 0.018 | -0.0272 ± 0.014 | 1.03 ± 0.025 | 40% (8/20, ±20) | 75% (15/20, ±18) |
| recirculation_vs_peripheral_iv | 24 x 3 | -0.0101 ± 0.0064 | 0.988 ± 0.014 | — | — | 0% (0/20, ±8) | 50% (10/20, ±20) |
| recirculation_vs_peripheral_iv | 24 x 6 | -0.0127 ± 0.0063 | 1.06 ± 0.015 | -0.0236 ± 0.0088 | 1.05 ± 0.02 | 45% (9/20, ±20) | 75% (15/20, ±18) |
| recirculation_vs_peripheral_iv | 48 x 6 | -0.00246 ± 0.0049 | 1.08 ± 0.011 | -0.00382 ± 0.0065 | 1.08 ± 0.016 | 60% (12/20, ±20) | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 12 x 3 | -0.0361 ± 0.023 | 1.06 ± 0.023 | -0.012 ± 0.034 | 1.12 ± 0.055 | 20% (4/20, ±17) | 75% (15/20, ±18) |
| recirculation_negative_1cmt | 12 x 6 | -0.00425 ± 0.014 | 1.1 ± 0.024 | 0.00408 ± 0.03 | 1.05 ± 0.046 | 25% (5/20, ±18) | 85% (17/20, ±15) |
| recirculation_negative_1cmt | 24 x 3 | -0.0561 ± 0.02 | 1 ± 0.023 | -0.0297 ± 0.034 | 1.01 ± 0.021 | 25% (5/20, ±18) | 80% (16/20, ±17) |
| recirculation_negative_1cmt | 24 x 6 | -0.00687 ± 0.0094 | 1.06 ± 0.013 | -0.00151 ± 0.013 | 1.06 ± 0.018 | 55% (11/20, ±20) | 80% (16/20, ±17) |
| recirculation_negative_1cmt | 48 x 6 | -0.00304 ± 0.0079 | 1.07 ± 0.011 | 0.0131 ± 0.0088 | 1.06 ± 0.024 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| iov_cl_lumped | 12 x 3 | -0.0254 ± 0.013 | 1.11 ± 0.027 | -0.0188 ± 0.015 | 1.12 ± 0.029 | 80% (16/20, ±17) | 85% (17/20, ±15) |
| iov_cl_lumped | 12 x 6 | 0.00252 ± 0.013 | 1.37 ± 0.015 | 0.00252 ± 0.013 | 1.37 ± 0.015 | 100% (20/20, ±8) | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | -0.0295 ± 0.0074 | 1.11 ± 0.018 | -0.0295 ± 0.0074 | 1.11 ± 0.018 | 100% (20/20, ±8) | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | -0.0134 ± 0.0082 | 1.37 ± 0.013 | -0.0134 ± 0.0082 | 1.37 ± 0.013 | 100% (20/20, ±8) | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | -0.00191 ± 0.0047 | 1.37 ± 0.011 | -0.00191 ± 0.0047 | 1.37 ± 0.011 | 100% (20/20, ±8) | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 3 | — | — | — | — | 100% (20/20, ±8) | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 6 | — | — | — | — | 100% (20/20, ±8) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 3 | — | — | — | — | 100% (20/20, ±8) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 6 | — | — | — | — | 100% (20/20, ±8) | 100% (20/20, ±8) |
| iov_cl_occasion | 48 x 6 | — | — | — | — | 100% (20/20, ±8) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | -0.0127 ± 0.013 | 1.12 ± 0.024 | -0.00547 ± 0.014 | 1.13 ± 0.027 | 85% (17/20, ±15) | 35% (7/20, ±19) |
| iiv_vs_iov_sparse | 12 x 6 | -0.0241 ± 0.015 | 1.37 ± 0.02 | -0.0252 ± 0.016 | 1.36 ± 0.02 | 95% (19/20, ±11) | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 24 x 3 | -0.009 ± 0.0088 | 1.14 ± 0.018 | -0.009 ± 0.0088 | 1.14 ± 0.018 | 100% (20/20, ±8) | 85% (17/20, ±15) |
| iiv_vs_iov_sparse | 24 x 6 | -0.0316 ± 0.012 | 1.36 ± 0.012 | -0.0316 ± 0.012 | 1.36 ± 0.012 | 100% (20/20, ±8) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | -0.0134 ± 0.0073 | 1.36 ± 0.011 | -0.0134 ± 0.0073 | 1.36 ± 0.011 | 100% (20/20, ±8) | 100% (20/20, ±8) |
<!-- predictive:end -->

## Proposals and the intended use

Proposal-level confusion against the truth tuple, per axis of the space and over replicates: a
preferred decision carries the truth's proposal (TP) or misses it (FN), and carries proposals the
truth does not (FP, distinct proposals); **false inclusion** is any FP; **overfit** and
**underfit** are a single preferred candidate that strictly nests the truth candidate, or is
strictly nested in it, by the frozen ledger's nesting; the last column is whether a preferred
decision holds the held-out best candidate. The duplicate-derivation rate is the derivations
beyond the first of every duplicate class over the tuples enumerated (the spaces here have none).

<!-- proposals:start -->
| Scenario | Subjects x samples | Policy | Per axis: TP/FP/FN (replicates) | False inclusion | Overfit | Underfit | Preferred holds the held-out best | Duplicate derivations / tuples |
|---|---|---|---|---:|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_1cmt | 12 x 3 | geometric v2 | disposition 6/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/40 |
| iv_truth_1cmt | 12 x 3 | geometric v3 | disposition 6/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/40 |
| iv_truth_1cmt | 12 x 3 | geometric v4 | disposition 6/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/40 |
| iv_truth_1cmt | 12 x 3 | geometric v5 (main) | disposition 6/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/40 |
| iv_truth_1cmt | 12 x 3 | objective only | disposition 0/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| iv_truth_1cmt | 12 x 3 | rank only | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| iv_truth_1cmt | 12 x 6 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_1cmt | 12 x 6 | geometric v2 | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iv_truth_1cmt | 12 x 6 | geometric v3 | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iv_truth_1cmt | 12 x 6 | geometric v4 | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iv_truth_1cmt | 12 x 6 | geometric v5 (main) | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iv_truth_1cmt | 12 x 6 | objective only | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_1cmt | 12 x 6 | rank only | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iv_truth_1cmt | 24 x 3 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_1cmt | 24 x 3 | geometric v2 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| iv_truth_1cmt | 24 x 3 | geometric v3 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| iv_truth_1cmt | 24 x 3 | geometric v4 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| iv_truth_1cmt | 24 x 3 | geometric v5 (main) | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| iv_truth_1cmt | 24 x 3 | objective only | disposition 0/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| iv_truth_1cmt | 24 x 3 | rank only | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iv_truth_1cmt | 24 x 6 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_1cmt | 24 x 6 | geometric v2 | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/40 |
| iv_truth_1cmt | 24 x 6 | geometric v3 | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/40 |
| iv_truth_1cmt | 24 x 6 | geometric v4 | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/40 |
| iv_truth_1cmt | 24 x 6 | geometric v5 (main) | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/40 |
| iv_truth_1cmt | 24 x 6 | objective only | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_1cmt | 24 x 6 | rank only | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/40 |
| iv_truth_1cmt | 48 x 6 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_1cmt | 48 x 6 | geometric v2 | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iv_truth_1cmt | 48 x 6 | geometric v3 | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iv_truth_1cmt | 48 x 6 | geometric v4 | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iv_truth_1cmt | 48 x 6 | geometric v5 (main) | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iv_truth_1cmt | 48 x 6 | objective only | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_1cmt | 48 x 6 | rank only | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iv_truth_2cmt | 12 x 3 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 12 x 3 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 12 x 3 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 12 x 3 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 12 x 3 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 12 x 3 | objective only | disposition 16/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 50% (10/20, ±20) | 0/40 |
| iv_truth_2cmt | 12 x 3 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 40% (8/20, ±20) | 0/40 |
| iv_truth_2cmt | 12 x 6 | geometric v1 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/40 |
| iv_truth_2cmt | 12 x 6 | geometric v2 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/40 |
| iv_truth_2cmt | 12 x 6 | geometric v3 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/40 |
| iv_truth_2cmt | 12 x 6 | geometric v4 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/40 |
| iv_truth_2cmt | 12 x 6 | geometric v5 (main) | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/40 |
| iv_truth_2cmt | 12 x 6 | objective only | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0/40 |
| iv_truth_2cmt | 12 x 6 | rank only | disposition 0/5/5 | 25% (5/20, ±18) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 24 x 3 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 24 x 3 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 24 x 3 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 24 x 3 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 24 x 3 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 24 x 3 | objective only | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iv_truth_2cmt | 24 x 3 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 30% (6/20, ±19) | 0/40 |
| iv_truth_2cmt | 24 x 6 | geometric v1 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 50% (10/20, ±20) | 0/40 |
| iv_truth_2cmt | 24 x 6 | geometric v2 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 50% (10/20, ±20) | 0/40 |
| iv_truth_2cmt | 24 x 6 | geometric v3 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 50% (10/20, ±20) | 0/40 |
| iv_truth_2cmt | 24 x 6 | geometric v4 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 50% (10/20, ±20) | 0/40 |
| iv_truth_2cmt | 24 x 6 | geometric v5 (main) | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 50% (10/20, ±20) | 0/40 |
| iv_truth_2cmt | 24 x 6 | objective only | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 0/40 |
| iv_truth_2cmt | 24 x 6 | rank only | disposition 0/4/4 | 20% (4/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 0% (0/20, ±8) | 0/40 |
| iv_truth_2cmt | 48 x 6 | geometric v1 | disposition 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iv_truth_2cmt | 48 x 6 | geometric v2 | disposition 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iv_truth_2cmt | 48 x 6 | geometric v3 | disposition 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iv_truth_2cmt | 48 x 6 | geometric v4 | disposition 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iv_truth_2cmt | 48 x 6 | geometric v5 (main) | disposition 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iv_truth_2cmt | 48 x 6 | objective only | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 0/40 |
| iv_truth_2cmt | 48 x 6 | rank only | disposition 0/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0/40 |
| residual_truth_proportional | 12 x 3 | geometric v1 | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 12 x 3 | geometric v2 | residual 4/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | 0/60 |
| residual_truth_proportional | 12 x 3 | geometric v3 | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 12 x 3 | geometric v4 | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 12 x 3 | geometric v5 (main) | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 12 x 3 | objective only | residual 1/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/60 |
| residual_truth_proportional | 12 x 3 | rank only | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 12 x 6 | geometric v1 | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 12 x 6 | geometric v2 | residual 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/60 |
| residual_truth_proportional | 12 x 6 | geometric v3 | residual 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/60 |
| residual_truth_proportional | 12 x 6 | geometric v4 | residual 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/60 |
| residual_truth_proportional | 12 x 6 | geometric v5 (main) | residual 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/60 |
| residual_truth_proportional | 12 x 6 | objective only | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 12 x 6 | rank only | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 24 x 3 | geometric v1 | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 24 x 3 | geometric v2 | residual 8/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/60 |
| residual_truth_proportional | 24 x 3 | geometric v3 | residual 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/60 |
| residual_truth_proportional | 24 x 3 | geometric v4 | residual 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/60 |
| residual_truth_proportional | 24 x 3 | geometric v5 (main) | residual 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/60 |
| residual_truth_proportional | 24 x 3 | objective only | residual 1/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 10% (2/20, ±14) | 0/60 |
| residual_truth_proportional | 24 x 3 | rank only | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 24 x 6 | geometric v1 | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 24 x 6 | geometric v2 | residual 9/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/60 |
| residual_truth_proportional | 24 x 6 | geometric v3 | residual 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/60 |
| residual_truth_proportional | 24 x 6 | geometric v4 | residual 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/60 |
| residual_truth_proportional | 24 x 6 | geometric v5 (main) | residual 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/60 |
| residual_truth_proportional | 24 x 6 | objective only | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 24 x 6 | rank only | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 48 x 6 | geometric v1 | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 48 x 6 | geometric v2 | residual 12/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 50% (10/20, ±20) | 0/60 |
| residual_truth_proportional | 48 x 6 | geometric v3 | residual 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/60 |
| residual_truth_proportional | 48 x 6 | geometric v4 | residual 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/60 |
| residual_truth_proportional | 48 x 6 | geometric v5 (main) | residual 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/60 |
| residual_truth_proportional | 48 x 6 | objective only | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| residual_truth_proportional | 48 x 6 | rank only | residual 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| iiv_truth_no_ka | 12 x 3 | geometric v1 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 12 x 3 | geometric v2 | iiv 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | 0/40 |
| iiv_truth_no_ka | 12 x 3 | geometric v3 | iiv 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | 0/40 |
| iiv_truth_no_ka | 12 x 3 | geometric v4 | iiv 8/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| iiv_truth_no_ka | 12 x 3 | geometric v5 (main) | iiv 7/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/40 |
| iiv_truth_no_ka | 12 x 3 | objective only | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 12 x 3 | rank only | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 12 x 6 | geometric v1 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 12 x 6 | geometric v2 | iiv 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iiv_truth_no_ka | 12 x 6 | geometric v3 | iiv 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iiv_truth_no_ka | 12 x 6 | geometric v4 | iiv 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/40 |
| iiv_truth_no_ka | 12 x 6 | geometric v5 (main) | iiv 14/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iiv_truth_no_ka | 12 x 6 | objective only | iiv 0/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 12 x 6 | rank only | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 24 x 3 | geometric v1 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 24 x 3 | geometric v2 | iiv 14/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| iiv_truth_no_ka | 24 x 3 | geometric v3 | iiv 14/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| iiv_truth_no_ka | 24 x 3 | geometric v4 | iiv 15/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iiv_truth_no_ka | 24 x 3 | geometric v5 (main) | iiv 15/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iiv_truth_no_ka | 24 x 3 | objective only | iiv 1/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| iiv_truth_no_ka | 24 x 3 | rank only | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 24 x 6 | geometric v1 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 24 x 6 | geometric v2 | iiv 15/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iiv_truth_no_ka | 24 x 6 | geometric v3 | iiv 15/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iiv_truth_no_ka | 24 x 6 | geometric v4 | iiv 16/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iiv_truth_no_ka | 24 x 6 | geometric v5 (main) | iiv 16/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iiv_truth_no_ka | 24 x 6 | objective only | iiv 1/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 10% (2/20, ±14) | 0/40 |
| iiv_truth_no_ka | 24 x 6 | rank only | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 48 x 6 | geometric v1 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_truth_no_ka | 48 x 6 | geometric v2 | iiv 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iiv_truth_no_ka | 48 x 6 | geometric v3 | iiv 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iiv_truth_no_ka | 48 x 6 | geometric v4 | iiv 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/40 |
| iiv_truth_no_ka | 48 x 6 | geometric v5 (main) | iiv 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/40 |
| iiv_truth_no_ka | 48 x 6 | objective only | iiv 0/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| iiv_truth_no_ka | 48 x 6 | rank only | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 12 x 3 | geometric v1 | disposition 0/8/8 | 40% (8/20, ±20) | 0% (0/20, ±8) | 40% (8/20, ±20) | 40% (8/20, ±20) | 0/40 |
| tiny_peripheral_sparse | 12 x 3 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 12 x 3 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 12 x 3 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 12 x 3 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 12 x 3 | objective only | disposition 17/20/3 | 100% (20/20, ±8) | 0% (0/20, ±8) | 15% (3/20, ±15) | 100% (20/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 12 x 3 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 90% (18/20, ±14) | 0/40 |
| tiny_peripheral_sparse | 12 x 6 | geometric v1 | disposition 1/19/18 | 95% (19/20, ±11) | 0% (0/20, ±8) | 90% (18/20, ±14) | 80% (16/20, ±17) | 0/40 |
| tiny_peripheral_sparse | 12 x 6 | geometric v2 | disposition 1/1/0 | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| tiny_peripheral_sparse | 12 x 6 | geometric v3 | disposition 1/1/0 | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| tiny_peripheral_sparse | 12 x 6 | geometric v4 | disposition 1/1/0 | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| tiny_peripheral_sparse | 12 x 6 | geometric v5 (main) | disposition 1/1/0 | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| tiny_peripheral_sparse | 12 x 6 | objective only | disposition 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 12 x 6 | rank only | disposition 1/20/19 | 100% (20/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 85% (17/20, ±15) | 0/40 |
| tiny_peripheral_sparse | 24 x 3 | geometric v1 | disposition 0/14/14 | 70% (14/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 50% (10/20, ±20) | 0/40 |
| tiny_peripheral_sparse | 24 x 3 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 24 x 3 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 24 x 3 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 24 x 3 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 24 x 3 | objective only | disposition 19/19/1 | 95% (19/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0/40 |
| tiny_peripheral_sparse | 24 x 3 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 80% (16/20, ±17) | 0/40 |
| tiny_peripheral_sparse | 24 x 6 | geometric v1 | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 70% (14/20, ±19) | 0/40 |
| tiny_peripheral_sparse | 24 x 6 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 24 x 6 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 24 x 6 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 24 x 6 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 24 x 6 | objective only | disposition 19/20/1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 100% (20/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 24 x 6 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 70% (14/20, ±19) | 0/40 |
| tiny_peripheral_sparse | 48 x 6 | geometric v1 | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 0/40 |
| tiny_peripheral_sparse | 48 x 6 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 48 x 6 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 48 x 6 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 48 x 6 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 48 x 6 | objective only | disposition 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| tiny_peripheral_sparse | 48 x 6 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 0/40 |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v2 | disposition 7/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v3 | disposition 7/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v4 | disposition 7/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v5 (main) | disposition 7/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 3 | objective only | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 3 | rank only | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v2 | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v3 | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v4 | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v5 (main) | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 6 | objective only | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| negative_3cmt_on_1cmt | 12 x 6 | rank only | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v2 | disposition 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v3 | disposition 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v4 | disposition 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v5 (main) | disposition 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 3 | objective only | disposition 0/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 3 | rank only | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v2 | disposition 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v3 | disposition 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v4 | disposition 16/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v5 (main) | disposition 15/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 6 | objective only | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| negative_3cmt_on_1cmt | 24 x 6 | rank only | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/60 |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v2 | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/60 |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v3 | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/60 |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v4 | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v5 (main) | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/60 |
| negative_3cmt_on_1cmt | 48 x 6 | objective only | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/60 |
| negative_3cmt_on_1cmt | 48 x 6 | rank only | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/60 |
| absorption_truth_transit | 12 x 3 | geometric v1 | input_absorption 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| absorption_truth_transit | 12 x 3 | geometric v2 | input_absorption 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| absorption_truth_transit | 12 x 3 | geometric v3 | input_absorption 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| absorption_truth_transit | 12 x 3 | geometric v4 | input_absorption 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| absorption_truth_transit | 12 x 3 | geometric v5 (main) | input_absorption 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| absorption_truth_transit | 12 x 3 | objective only | input_absorption 4/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 10% (2/20, ±14) | 0/40 |
| absorption_truth_transit | 12 x 3 | rank only | input_absorption 1/10/10 | 50% (10/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/40 |
| absorption_truth_transit | 12 x 6 | geometric v1 | input_absorption 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| absorption_truth_transit | 12 x 6 | geometric v2 | input_absorption 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| absorption_truth_transit | 12 x 6 | geometric v3 | input_absorption 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| absorption_truth_transit | 12 x 6 | geometric v4 | input_absorption 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| absorption_truth_transit | 12 x 6 | geometric v5 (main) | input_absorption 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| absorption_truth_transit | 12 x 6 | objective only | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| absorption_truth_transit | 12 x 6 | rank only | input_absorption 8/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/40 |
| absorption_truth_transit | 24 x 3 | geometric v1 | input_absorption 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 3 | geometric v2 | input_absorption 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 3 | geometric v3 | input_absorption 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 3 | geometric v4 | input_absorption 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 3 | geometric v5 (main) | input_absorption 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 3 | objective only | input_absorption 1/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| absorption_truth_transit | 24 x 3 | rank only | input_absorption 0/13/13 | 65% (13/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 10% (2/20, ±14) | 0/40 |
| absorption_truth_transit | 24 x 6 | geometric v1 | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 6 | geometric v2 | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 6 | geometric v3 | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 6 | geometric v4 | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 6 | geometric v5 (main) | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 6 | objective only | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 24 x 6 | rank only | input_absorption 7/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| absorption_truth_transit | 48 x 6 | geometric v1 | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 48 x 6 | geometric v2 | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 48 x 6 | geometric v3 | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 48 x 6 | geometric v4 | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 48 x 6 | geometric v5 (main) | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 48 x 6 | objective only | input_absorption 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| absorption_truth_transit | 48 x 6 | rank only | input_absorption 9/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v1 | iiv 0/12/12 | 60% (12/20, ±20) | 0% (0/20, ±8) | 60% (12/20, ±20) | 60% (12/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v2 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v3 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v4 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v5 (main) | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 3 | objective only | iiv 16/20/4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | 95% (19/20, ±11) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 3 | rank only | iiv 19/20/1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 100% (20/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v1 | iiv 7/20/13 | 100% (20/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 95% (19/20, ±11) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v2 | iiv 7/7/0 | 35% (7/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v3 | iiv 7/7/0 | 35% (7/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v4 | iiv 7/7/0 | 35% (7/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v5 (main) | iiv 7/7/0 | 35% (7/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 6 | objective only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 12 x 6 | rank only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v1 | iiv 0/14/14 | 70% (14/20, ±19) | 0% (0/20, ±8) | 70% (14/20, ±19) | 55% (11/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v2 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v3 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v4 | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v5 (main) | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 3 | objective only | iiv 18/20/2 | 100% (20/20, ±8) | 0% (0/20, ±8) | 10% (2/20, ±14) | 100% (20/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 3 | rank only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v1 | iiv 12/20/8 | 100% (20/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 95% (19/20, ±11) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v2 | iiv 12/12/0 | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v3 | iiv 12/12/0 | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v4 | iiv 12/12/0 | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v5 (main) | iiv 12/12/0 | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 6 | objective only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 24 x 6 | rank only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v1 | iiv 11/20/9 | 100% (20/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 100% (20/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v2 | iiv 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v3 | iiv 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v4 | iiv 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v5 (main) | iiv 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| weak_iiv_ka_near_boundary | 48 x 6 | objective only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| weak_iiv_ka_near_boundary | 48 x 6 | rank only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v1 | iiv 11/20/9 | 100% (20/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 95% (19/20, ±11) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v2 | iiv 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v3 | iiv 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v4 | iiv 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v5 (main) | iiv 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 3 | objective only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 3 | rank only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v1 | iiv 14/20/6 | 100% (20/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 85% (17/20, ±15) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v2 | iiv 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v3 | iiv 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v4 | iiv 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v5 (main) | iiv 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 6 | objective only | iiv 19/20/1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 100% (20/20, ±8) | 0/40 |
| iiv_v_vs_proportional_sparse | 12 x 6 | rank only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v1 | iiv 14/20/6 | 100% (20/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 95% (19/20, ±11) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v2 | iiv 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v3 | iiv 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v4 | iiv 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v5 (main) | iiv 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 3 | objective only | iiv 19/20/1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 100% (20/20, ±8) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 3 | rank only | iiv 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v1 | iiv 2/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 10% (2/20, ±14) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v2 | iiv 2/3/3 | 15% (3/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 25% (5/20, ±18) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v3 | iiv 2/3/3 | 15% (3/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 25% (5/20, ±18) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v4 | iiv 12/3/3 | 15% (3/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v5 (main) | iiv 12/3/3 | 15% (3/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 6 | objective only | iiv 15/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 24 x 6 | rank only | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v1 | iiv 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | 0/40 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v2 | iiv 5/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 20% (4/20, ±17) | 0/40 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v3 | iiv 7/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 30% (6/20, ±19) | 0/40 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v4 | iiv 18/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 85% (17/20, ±15) | 0/40 |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v5 (main) | iiv 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iiv_v_vs_proportional_sparse | 48 x 6 | objective only | iiv 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iiv_v_vs_proportional_sparse | 48 x 6 | rank only | iiv 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 12 x 3 | geometric v1 | disposition 0/3/3 | 15% (3/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 15% (3/20, ±15) | 0/40 |
| deep_peripheral_extrapolation | 12 x 3 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 12 x 3 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 12 x 3 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 12 x 3 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 12 x 3 | objective only | disposition 18/19/2 | 95% (19/20, ±11) | 0% (0/20, ±8) | 10% (2/20, ±14) | 95% (19/20, ±11) | 0/40 |
| deep_peripheral_extrapolation | 12 x 3 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 95% (19/20, ±11) | 0/40 |
| deep_peripheral_extrapolation | 12 x 6 | geometric v1 | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 55% (11/20, ±20) | 0/40 |
| deep_peripheral_extrapolation | 12 x 6 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 12 x 6 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 12 x 6 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 12 x 6 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 12 x 6 | objective only | disposition 19/20/1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 100% (20/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 12 x 6 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 55% (11/20, ±20) | 0/40 |
| deep_peripheral_extrapolation | 24 x 3 | geometric v1 | disposition 0/11/11 | 55% (11/20, ±20) | 0% (0/20, ±8) | 55% (11/20, ±20) | 35% (7/20, ±19) | 0/40 |
| deep_peripheral_extrapolation | 24 x 3 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 24 x 3 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 24 x 3 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 24 x 3 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 24 x 3 | objective only | disposition 19/20/1 | 100% (20/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 95% (19/20, ±11) | 0/40 |
| deep_peripheral_extrapolation | 24 x 3 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 75% (15/20, ±18) | 0/40 |
| deep_peripheral_extrapolation | 24 x 6 | geometric v1 | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 80% (16/20, ±17) | 0/40 |
| deep_peripheral_extrapolation | 24 x 6 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 24 x 6 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 24 x 6 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 24 x 6 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 24 x 6 | objective only | disposition 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 24 x 6 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 80% (16/20, ±17) | 0/40 |
| deep_peripheral_extrapolation | 48 x 6 | geometric v1 | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 85% (17/20, ±15) | 0/40 |
| deep_peripheral_extrapolation | 48 x 6 | geometric v2 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 48 x 6 | geometric v3 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 48 x 6 | geometric v4 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 48 x 6 | geometric v5 (main) | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 48 x 6 | objective only | disposition 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| deep_peripheral_extrapolation | 48 x 6 | rank only | disposition 0/20/20 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 85% (17/20, ±15) | 0/40 |
| blq_censored_1cmt | 12 x 3 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| blq_censored_1cmt | 12 x 3 | geometric v2 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 50% (10/20, ±20) | 0/40 |
| blq_censored_1cmt | 12 x 3 | geometric v3 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 50% (10/20, ±20) | 0/40 |
| blq_censored_1cmt | 12 x 3 | geometric v4 | disposition 12/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| blq_censored_1cmt | 12 x 3 | geometric v5 (main) | disposition 12/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| blq_censored_1cmt | 12 x 3 | objective only | disposition 0/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| blq_censored_1cmt | 12 x 3 | rank only | disposition 12/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| blq_censored_1cmt | 12 x 6 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| blq_censored_1cmt | 12 x 6 | geometric v2 | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| blq_censored_1cmt | 12 x 6 | geometric v3 | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| blq_censored_1cmt | 12 x 6 | geometric v4 | disposition 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0/40 |
| blq_censored_1cmt | 12 x 6 | geometric v5 (main) | disposition 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/40 |
| blq_censored_1cmt | 12 x 6 | objective only | disposition 1/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| blq_censored_1cmt | 12 x 6 | rank only | disposition 15/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| blq_censored_1cmt | 24 x 3 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| blq_censored_1cmt | 24 x 3 | geometric v2 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/40 |
| blq_censored_1cmt | 24 x 3 | geometric v3 | disposition 10/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/40 |
| blq_censored_1cmt | 24 x 3 | geometric v4 | disposition 12/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/40 |
| blq_censored_1cmt | 24 x 3 | geometric v5 (main) | disposition 12/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/40 |
| blq_censored_1cmt | 24 x 3 | objective only | disposition 0/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| blq_censored_1cmt | 24 x 3 | rank only | disposition 16/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| blq_censored_1cmt | 24 x 6 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| blq_censored_1cmt | 24 x 6 | geometric v2 | disposition 16/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| blq_censored_1cmt | 24 x 6 | geometric v3 | disposition 16/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| blq_censored_1cmt | 24 x 6 | geometric v4 | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| blq_censored_1cmt | 24 x 6 | geometric v5 (main) | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| blq_censored_1cmt | 24 x 6 | objective only | disposition 1/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| blq_censored_1cmt | 24 x 6 | rank only | disposition 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| blq_censored_1cmt | 48 x 6 | geometric v1 | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| blq_censored_1cmt | 48 x 6 | geometric v2 | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| blq_censored_1cmt | 48 x 6 | geometric v3 | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| blq_censored_1cmt | 48 x 6 | geometric v4 | disposition 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| blq_censored_1cmt | 48 x 6 | geometric v5 (main) | disposition 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/40 |
| blq_censored_1cmt | 48 x 6 | objective only | disposition 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| blq_censored_1cmt | 48 x 6 | rank only | disposition 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| covariate_wt_on_cl | 12 x 3 | geometric v1 | covariate 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| covariate_wt_on_cl | 12 x 3 | geometric v2 | covariate 0/7/7 | 35% (7/20, ±19) | 0% (0/20, ±8) | 35% (7/20, ±19) | 25% (5/20, ±18) | 0/40 |
| covariate_wt_on_cl | 12 x 3 | geometric v3 | covariate 0/2/2 | 10% (2/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 10% (2/20, ±14) | 0/40 |
| covariate_wt_on_cl | 12 x 3 | geometric v4 | covariate 2/3/3 | 15% (3/20, ±15) | 0% (0/20, ±8) | 15% (3/20, ±15) | 25% (5/20, ±18) | 0/40 |
| covariate_wt_on_cl | 12 x 3 | geometric v5 (main) | covariate 2/2/2 | 10% (2/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 20% (4/20, ±17) | 0/40 |
| covariate_wt_on_cl | 12 x 3 | objective only | covariate 6/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 10% (2/20, ±14) | 0/40 |
| covariate_wt_on_cl | 12 x 3 | rank only | covariate 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| covariate_wt_on_cl | 12 x 6 | geometric v1 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_wt_on_cl | 12 x 6 | geometric v2 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_wt_on_cl | 12 x 6 | geometric v3 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_wt_on_cl | 12 x 6 | geometric v4 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_wt_on_cl | 12 x 6 | geometric v5 (main) | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_wt_on_cl | 12 x 6 | objective only | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_wt_on_cl | 12 x 6 | rank only | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_wt_on_cl | 24 x 3 | geometric v1 | covariate 1/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| covariate_wt_on_cl | 24 x 3 | geometric v2 | covariate 1/4/4 | 20% (4/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 10% (2/20, ±14) | 0/40 |
| covariate_wt_on_cl | 24 x 3 | geometric v3 | covariate 1/2/2 | 10% (2/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 10% (2/20, ±14) | 0/40 |
| covariate_wt_on_cl | 24 x 3 | geometric v4 | covariate 10/2/2 | 10% (2/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 15% (3/20, ±15) | 0/40 |
| covariate_wt_on_cl | 24 x 3 | geometric v5 (main) | covariate 10/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 10% (2/20, ±14) | 0/40 |
| covariate_wt_on_cl | 24 x 3 | objective only | covariate 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | 0/40 |
| covariate_wt_on_cl | 24 x 3 | rank only | covariate 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| covariate_wt_on_cl | 24 x 6 | geometric v1 | covariate 2/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| covariate_wt_on_cl | 24 x 6 | geometric v2 | covariate 2/4/4 | 20% (4/20, ±17) | 0% (0/20, ±8) | 20% (4/20, ±17) | 15% (3/20, ±15) | 0/40 |
| covariate_wt_on_cl | 24 x 6 | geometric v3 | covariate 2/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 5% (1/20, ±11) | 0/40 |
| covariate_wt_on_cl | 24 x 6 | geometric v4 | covariate 13/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 50% (10/20, ±20) | 0/40 |
| covariate_wt_on_cl | 24 x 6 | geometric v5 (main) | covariate 13/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 50% (10/20, ±20) | 0/40 |
| covariate_wt_on_cl | 24 x 6 | objective only | covariate 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/40 |
| covariate_wt_on_cl | 24 x 6 | rank only | covariate 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| covariate_wt_on_cl | 48 x 6 | geometric v1 | covariate 7/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| covariate_wt_on_cl | 48 x 6 | geometric v2 | covariate 7/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 40% (8/20, ±20) | 0/40 |
| covariate_wt_on_cl | 48 x 6 | geometric v3 | covariate 7/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| covariate_wt_on_cl | 48 x 6 | geometric v4 | covariate 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0/40 |
| covariate_wt_on_cl | 48 x 6 | geometric v5 (main) | covariate 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0/40 |
| covariate_wt_on_cl | 48 x 6 | objective only | covariate 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0/40 |
| covariate_wt_on_cl | 48 x 6 | rank only | covariate 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| covariate_weak_effect | 12 x 3 | geometric v1 | covariate 13/12/1 | 60% (12/20, ±20) | 0% (0/20, ±8) | 5% (1/20, ±11) | 60% (12/20, ±20) | 0/40 |
| covariate_weak_effect | 12 x 3 | geometric v2 | covariate 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| covariate_weak_effect | 12 x 3 | geometric v3 | covariate 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| covariate_weak_effect | 12 x 3 | geometric v4 | covariate 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| covariate_weak_effect | 12 x 3 | geometric v5 (main) | covariate 11/11/0 | 55% (11/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| covariate_weak_effect | 12 x 3 | objective only | covariate 20/19/0 | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 12 x 3 | rank only | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 12 x 6 | geometric v1 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 12 x 6 | geometric v2 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 12 x 6 | geometric v3 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 12 x 6 | geometric v4 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 12 x 6 | geometric v5 (main) | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 12 x 6 | objective only | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 12 x 6 | rank only | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 24 x 3 | geometric v1 | covariate 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| covariate_weak_effect | 24 x 3 | geometric v2 | covariate 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| covariate_weak_effect | 24 x 3 | geometric v3 | covariate 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| covariate_weak_effect | 24 x 3 | geometric v4 | covariate 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| covariate_weak_effect | 24 x 3 | geometric v5 (main) | covariate 14/14/0 | 70% (14/20, ±19) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| covariate_weak_effect | 24 x 3 | objective only | covariate 20/19/0 | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 24 x 3 | rank only | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 24 x 6 | geometric v1 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 24 x 6 | geometric v2 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 24 x 6 | geometric v3 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 24 x 6 | geometric v4 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 24 x 6 | geometric v5 (main) | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 24 x 6 | objective only | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 24 x 6 | rank only | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 48 x 6 | geometric v1 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 48 x 6 | geometric v2 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 48 x 6 | geometric v3 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 48 x 6 | geometric v4 | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 48 x 6 | geometric v5 (main) | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 48 x 6 | objective only | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| covariate_weak_effect | 48 x 6 | rank only | covariate 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v1 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v2 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v3 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v4 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v5 (main) | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 3 | objective only | disposition 17/19/3; recirculation 17/19/3 | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 3 | rank only | disposition 0/20/20; recirculation 20/0/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 35% (7/20, ±19) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v1 | disposition 9/10/2; recirculation 9/10/2 | 50% (10/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v2 | disposition 8/8/0; recirculation 8/8/0 | 40% (8/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v3 | disposition 8/8/0; recirculation 8/8/0 | 40% (8/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v4 | disposition 8/8/0; recirculation 8/8/0 | 40% (8/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v5 (main) | disposition 8/8/0; recirculation 8/8/0 | 40% (8/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 6 | objective only | disposition 20/20/0; recirculation 20/20/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 12 x 6 | rank only | disposition 0/6/6; recirculation 6/0/0 | 30% (6/20, ±19) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v1 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v2 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v3 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v4 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v5 (main) | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 3 | objective only | disposition 16/20/4; recirculation 16/20/4 | 100% (20/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 3 | rank only | disposition 0/20/20; recirculation 20/0/0 | 100% (20/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v1 | disposition 11/10/1; recirculation 11/10/1 | 50% (10/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 50% (10/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v2 | disposition 9/9/0; recirculation 9/9/0 | 45% (9/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v3 | disposition 9/9/0; recirculation 9/9/0 | 45% (9/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v4 | disposition 9/9/0; recirculation 9/9/0 | 45% (9/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v5 (main) | disposition 9/9/0; recirculation 9/9/0 | 45% (9/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 6 | objective only | disposition 19/19/1; recirculation 19/19/1 | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 0/80 |
| recirculation_vs_peripheral_iv | 24 x 6 | rank only | disposition 0/1/1; recirculation 1/0/0 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v1 | disposition 18/12/0; recirculation 18/12/0 | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/80 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v2 | disposition 12/12/0; recirculation 12/12/0 | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v3 | disposition 12/12/0; recirculation 12/12/0 | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v4 | disposition 12/12/0; recirculation 12/12/0 | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v5 (main) | disposition 12/12/0; recirculation 12/12/0 | 60% (12/20, ±20) | 0% (0/20, ±8) | 0% (0/20, ±8) | 60% (12/20, ±20) | 0/80 |
| recirculation_vs_peripheral_iv | 48 x 6 | objective only | disposition 20/19/0; recirculation 20/19/0 | 95% (19/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/80 |
| recirculation_vs_peripheral_iv | 48 x 6 | rank only | disposition 0/1/1; recirculation 1/0/0 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0/80 |
| recirculation_negative_1cmt | 12 x 3 | geometric v1 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_negative_1cmt | 12 x 3 | geometric v2 | disposition 6/0/0; recirculation 6/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/80 |
| recirculation_negative_1cmt | 12 x 3 | geometric v3 | disposition 6/0/0; recirculation 6/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/80 |
| recirculation_negative_1cmt | 12 x 3 | geometric v4 | disposition 6/0/0; recirculation 6/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/80 |
| recirculation_negative_1cmt | 12 x 3 | geometric v5 (main) | disposition 4/0/0; recirculation 4/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 15% (3/20, ±15) | 0/80 |
| recirculation_negative_1cmt | 12 x 3 | objective only | disposition 1/0/0; recirculation 1/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/80 |
| recirculation_negative_1cmt | 12 x 3 | rank only | disposition 20/0/0; recirculation 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 75% (15/20, ±18) | 0/80 |
| recirculation_negative_1cmt | 12 x 6 | geometric v1 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_negative_1cmt | 12 x 6 | geometric v2 | disposition 4/0/0; recirculation 4/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 15% (3/20, ±15) | 0/80 |
| recirculation_negative_1cmt | 12 x 6 | geometric v3 | disposition 4/0/0; recirculation 4/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 15% (3/20, ±15) | 0/80 |
| recirculation_negative_1cmt | 12 x 6 | geometric v4 | disposition 5/0/0; recirculation 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | 0/80 |
| recirculation_negative_1cmt | 12 x 6 | geometric v5 (main) | disposition 5/0/0; recirculation 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 20% (4/20, ±17) | 0/80 |
| recirculation_negative_1cmt | 12 x 6 | objective only | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_negative_1cmt | 12 x 6 | rank only | disposition 20/0/0; recirculation 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/80 |
| recirculation_negative_1cmt | 24 x 3 | geometric v1 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_negative_1cmt | 24 x 3 | geometric v2 | disposition 5/0/0; recirculation 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/80 |
| recirculation_negative_1cmt | 24 x 3 | geometric v3 | disposition 5/0/0; recirculation 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/80 |
| recirculation_negative_1cmt | 24 x 3 | geometric v4 | disposition 5/0/0; recirculation 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/80 |
| recirculation_negative_1cmt | 24 x 3 | geometric v5 (main) | disposition 5/0/0; recirculation 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/80 |
| recirculation_negative_1cmt | 24 x 3 | objective only | disposition 1/0/0; recirculation 1/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/80 |
| recirculation_negative_1cmt | 24 x 3 | rank only | disposition 20/0/0; recirculation 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/80 |
| recirculation_negative_1cmt | 24 x 6 | geometric v1 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_negative_1cmt | 24 x 6 | geometric v2 | disposition 7/0/0; recirculation 7/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/80 |
| recirculation_negative_1cmt | 24 x 6 | geometric v3 | disposition 7/0/0; recirculation 7/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/80 |
| recirculation_negative_1cmt | 24 x 6 | geometric v4 | disposition 11/0/0; recirculation 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/80 |
| recirculation_negative_1cmt | 24 x 6 | geometric v5 (main) | disposition 11/0/0; recirculation 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/80 |
| recirculation_negative_1cmt | 24 x 6 | objective only | disposition 1/0/0; recirculation 0/1/1 | 5% (1/20, ±11) | 5% (1/20, ±11) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_negative_1cmt | 24 x 6 | rank only | disposition 20/0/0; recirculation 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/80 |
| recirculation_negative_1cmt | 48 x 6 | geometric v1 | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_negative_1cmt | 48 x 6 | geometric v2 | disposition 3/0/0; recirculation 3/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 10% (2/20, ±14) | 0/80 |
| recirculation_negative_1cmt | 48 x 6 | geometric v3 | disposition 3/0/0; recirculation 3/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 10% (2/20, ±14) | 0/80 |
| recirculation_negative_1cmt | 48 x 6 | geometric v4 | disposition 4/0/0; recirculation 4/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 15% (3/20, ±15) | 0/80 |
| recirculation_negative_1cmt | 48 x 6 | geometric v5 (main) | disposition 4/0/0; recirculation 4/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 15% (3/20, ±15) | 0/80 |
| recirculation_negative_1cmt | 48 x 6 | objective only | disposition 0/0/0; recirculation 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/80 |
| recirculation_negative_1cmt | 48 x 6 | rank only | disposition 20/0/0; recirculation 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/80 |
| iov_cl_lumped | 12 x 3 | geometric v1 | iov 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/40 |
| iov_cl_lumped | 12 x 3 | geometric v2 | iov 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/40 |
| iov_cl_lumped | 12 x 3 | geometric v3 | iov 16/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iov_cl_lumped | 12 x 3 | geometric v4 | iov 16/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iov_cl_lumped | 12 x 3 | geometric v5 (main) | iov 16/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iov_cl_lumped | 12 x 3 | objective only | iov 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 80% (16/20, ±17) | 0/40 |
| iov_cl_lumped | 12 x 3 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iov_cl_lumped | 12 x 6 | geometric v1 | iov 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0/40 |
| iov_cl_lumped | 12 x 6 | geometric v2 | iov 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0/40 |
| iov_cl_lumped | 12 x 6 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 12 x 6 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 12 x 6 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 12 x 6 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 12 x 6 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iov_cl_lumped | 24 x 3 | geometric v1 | iov 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iov_cl_lumped | 24 x 3 | geometric v2 | iov 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iov_cl_lumped | 24 x 3 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 24 x 3 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 24 x 3 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 24 x 3 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 24 x 3 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iov_cl_lumped | 24 x 6 | geometric v1 | iov 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iov_cl_lumped | 24 x 6 | geometric v2 | iov 17/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iov_cl_lumped | 24 x 6 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 24 x 6 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 24 x 6 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 24 x 6 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 24 x 6 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iov_cl_lumped | 48 x 6 | geometric v1 | iov 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 0/40 |
| iov_cl_lumped | 48 x 6 | geometric v2 | iov 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 95% (19/20, ±11) | 0/40 |
| iov_cl_lumped | 48 x 6 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 48 x 6 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 48 x 6 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 48 x 6 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_lumped | 48 x 6 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iov_cl_occasion | 12 x 3 | geometric v1 | iov 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/40 |
| iov_cl_occasion | 12 x 3 | geometric v2 | iov 5/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 25% (5/20, ±18) | 0/40 |
| iov_cl_occasion | 12 x 3 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 12 x 3 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 12 x 3 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 12 x 3 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 12 x 3 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iov_cl_occasion | 12 x 6 | geometric v1 | iov 14/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iov_cl_occasion | 12 x 6 | geometric v2 | iov 14/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 70% (14/20, ±19) | 0/40 |
| iov_cl_occasion | 12 x 6 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 12 x 6 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 12 x 6 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 12 x 6 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 12 x 6 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 3 | geometric v1 | iov 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iov_cl_occasion | 24 x 3 | geometric v2 | iov 13/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 65% (13/20, ±19) | 0/40 |
| iov_cl_occasion | 24 x 3 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 3 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 3 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 3 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 3 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 6 | geometric v1 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 6 | geometric v2 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 6 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 6 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 6 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 6 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 24 x 6 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iov_cl_occasion | 48 x 6 | geometric v1 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 48 x 6 | geometric v2 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 48 x 6 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 48 x 6 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 48 x 6 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 48 x 6 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iov_cl_occasion | 48 x 6 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v1 | iov 1/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v2 | iov 1/2/2 | 10% (2/20, ±14) | 0% (0/20, ±8) | 10% (2/20, ±14) | 15% (3/20, ±15) | 0/40 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v3 | iov 7/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 25% (5/20, ±18) | 0/40 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v4 | iov 14/1/1 | 5% (1/20, ±11) | 0% (0/20, ±8) | 5% (1/20, ±11) | 35% (7/20, ±19) | 0/40 |
| iiv_vs_iov_sparse | 12 x 3 | geometric v5 (main) | iov 14/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 30% (6/20, ±19) | 0/40 |
| iiv_vs_iov_sparse | 12 x 3 | objective only | iov 18/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 35% (7/20, ±19) | 0/40 |
| iiv_vs_iov_sparse | 12 x 3 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v1 | iov 8/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/40 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v2 | iov 8/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 40% (8/20, ±20) | 0/40 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v3 | iov 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v4 | iov 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iiv_vs_iov_sparse | 12 x 6 | geometric v5 (main) | iov 19/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iiv_vs_iov_sparse | 12 x 6 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 90% (18/20, ±14) | 0/40 |
| iiv_vs_iov_sparse | 12 x 6 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v1 | iov 1/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v2 | iov 1/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 5% (1/20, ±11) | 0/40 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v3 | iov 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 45% (9/20, ±20) | 0/40 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iiv_vs_iov_sparse | 24 x 3 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iiv_vs_iov_sparse | 24 x 3 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 85% (17/20, ±15) | 0/40 |
| iiv_vs_iov_sparse | 24 x 3 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v1 | iov 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v2 | iov 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 24 x 6 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 24 x 6 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 24 x 6 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v1 | iov 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v2 | iov 11/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 55% (11/20, ±20) | 0/40 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v3 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v4 | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 48 x 6 | geometric v5 (main) | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 48 x 6 | objective only | iov 20/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 100% (20/20, ±8) | 0/40 |
| iiv_vs_iov_sparse | 48 x 6 | rank only | iov 0/0/0 | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0% (0/20, ±8) | 0/40 |
<!-- proposals:end -->

Each fixture declares an intended-use summary (`typical_concentration`: the typical subject's
prediction at the declared time after the declared dose, eta zero), simulated from the truth
package and from every fitted candidate's fitted package. The first table is the declaration and
the truth's own value; the second the truth candidate's fit's recovery of it; the third the
spread over each policy's retained set (the preferred unit, the leader and its alternatives, or
the indeterminate retained set): the ratio of the largest to the smallest retained prediction,
whether the truth's value lies within the retained envelope widened by the declared factor, and
how often the retained set is a single candidate, a point with no spread. A screening whose
retained set carries the truth's value is one whose indeterminacy a downstream decision can
use as evidence; a single preferred candidate whose point misses it is not.

<!-- intended_use:start -->
| Scenario | Summary | Time (h) | Dose (mg) | Route | Envelope factor | Truth value (mg/L) |
|---|---|---:|---:|---|---:|---:|
| iv_truth_1cmt | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iv_truth_2cmt | typical concentration | 24 | 100 | iv | 1.1 | 1.301 |
| residual_truth_proportional | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iiv_truth_no_ka | typical concentration | 24 | 100 | extravascular | 1.1 | 0.04938 |
| tiny_peripheral_sparse | typical concentration | 24 | 100 | iv | 1.1 | 0.04381 |
| negative_3cmt_on_1cmt | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| absorption_truth_transit | typical concentration | 24 | 100 | extravascular | 1.1 | 0.06321 |
| weak_iiv_ka_near_boundary | typical concentration | 24 | 100 | extravascular | 1.1 | 0.04938 |
| iiv_v_vs_proportional_sparse | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| deep_peripheral_extrapolation | typical concentration | 72 | 100 | iv | 1.1 | 0.006057 |
| blq_censored_1cmt | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| covariate_wt_on_cl | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| covariate_weak_effect | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| recirculation_vs_peripheral_iv | typical concentration | 24 | 100 | iv | 1.1 | 1.301 |
| recirculation_negative_1cmt | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iov_cl_lumped | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iov_cl_occasion | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |
| iiv_vs_iov_sparse | typical concentration | 24 | 100 | iv | 1.1 | 0.04115 |

| Scenario | Subjects x samples | Truth fits | Truth fit bias ± SE (mg/L) | RMSE (mg/L) |
|---|---|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | 20 | 0.0044 ± 0.004 | 0.0178 |
| iv_truth_1cmt | 12 x 6 | 20 | 0.00216 ± 0.0039 | 0.0173 |
| iv_truth_1cmt | 24 x 3 | 20 | 0.00558 ± 0.0038 | 0.0173 |
| iv_truth_1cmt | 24 x 6 | 20 | 0.004 ± 0.0034 | 0.0152 |
| iv_truth_1cmt | 48 x 6 | 20 | 0.00421 ± 0.0031 | 0.014 |
| iv_truth_2cmt | 12 x 3 | 20 | 0.0364 ± 0.046 | 0.202 |
| iv_truth_2cmt | 12 x 6 | 20 | 0.041 ± 0.045 | 0.199 |
| iv_truth_2cmt | 24 x 3 | 20 | -0.0236 ± 0.031 | 0.138 |
| iv_truth_2cmt | 24 x 6 | 20 | -0.025 ± 0.032 | 0.14 |
| iv_truth_2cmt | 48 x 6 | 20 | -0.0238 ± 0.026 | 0.117 |
| residual_truth_proportional | 12 x 3 | 20 | 0.0147 ± 0.0067 | 0.0329 |
| residual_truth_proportional | 12 x 6 | 20 | 0.0145 ± 0.0067 | 0.0325 |
| residual_truth_proportional | 24 x 3 | 20 | 0.00744 ± 0.0046 | 0.0215 |
| residual_truth_proportional | 24 x 6 | 20 | 0.00761 ± 0.0045 | 0.0209 |
| residual_truth_proportional | 48 x 6 | 20 | 0.00507 ± 0.0022 | 0.0107 |
| iiv_truth_no_ka | 12 x 3 | 20 | 0.00698 ± 0.0045 | 0.0209 |
| iiv_truth_no_ka | 12 x 6 | 20 | 0.00499 ± 0.0041 | 0.0186 |
| iiv_truth_no_ka | 24 x 3 | 20 | 0.0035 ± 0.003 | 0.0136 |
| iiv_truth_no_ka | 24 x 6 | 20 | 0.0023 ± 0.0033 | 0.0146 |
| iiv_truth_no_ka | 48 x 6 | 20 | 0.00418 ± 0.0032 | 0.0147 |
| tiny_peripheral_sparse | 12 x 3 | 20 | 0.0116 ± 0.0047 | 0.0235 |
| tiny_peripheral_sparse | 12 x 6 | 20 | 0.00281 ± 0.0038 | 0.0169 |
| tiny_peripheral_sparse | 24 x 3 | 20 | 0.00791 ± 0.0045 | 0.0211 |
| tiny_peripheral_sparse | 24 x 6 | 20 | 0.0125 ± 0.0072 | 0.0337 |
| tiny_peripheral_sparse | 48 x 6 | 20 | 0.00348 ± 0.0027 | 0.0122 |
| negative_3cmt_on_1cmt | 12 x 3 | 20 | -0.00664 ± 0.0035 | 0.0165 |
| negative_3cmt_on_1cmt | 12 x 6 | 20 | -0.00453 ± 0.0035 | 0.0158 |
| negative_3cmt_on_1cmt | 24 x 3 | 20 | -0.00256 ± 0.003 | 0.0133 |
| negative_3cmt_on_1cmt | 24 x 6 | 20 | -0.00196 ± 0.0029 | 0.0129 |
| negative_3cmt_on_1cmt | 48 x 6 | 20 | -0.00207 ± 0.0016 | 0.00722 |
| absorption_truth_transit | 12 x 3 | 20 | 0.199 ± 0.021 | 0.219 |
| absorption_truth_transit | 12 x 6 | 20 | 0.0077 ± 0.0041 | 0.0195 |
| absorption_truth_transit | 24 x 3 | 20 | 0.237 ± 0.015 | 0.246 |
| absorption_truth_transit | 24 x 6 | 20 | -0.000474 ± 0.0029 | 0.0125 |
| absorption_truth_transit | 48 x 6 | 20 | -0.000453 ± 0.0035 | 0.0154 |
| weak_iiv_ka_near_boundary | 12 x 3 | 20 | 0.0195 ± 0.0094 | 0.0452 |
| weak_iiv_ka_near_boundary | 12 x 6 | 20 | 0.00472 ± 0.006 | 0.0265 |
| weak_iiv_ka_near_boundary | 24 x 3 | 20 | 0.00911 ± 0.0086 | 0.0385 |
| weak_iiv_ka_near_boundary | 24 x 6 | 20 | -0.00214 ± 0.0035 | 0.0152 |
| weak_iiv_ka_near_boundary | 48 x 6 | 20 | 0.00133 ± 0.0025 | 0.0109 |
| iiv_v_vs_proportional_sparse | 12 x 3 | 20 | 0.0041 ± 0.0041 | 0.0185 |
| iiv_v_vs_proportional_sparse | 12 x 6 | 20 | 0.00426 ± 0.0042 | 0.0188 |
| iiv_v_vs_proportional_sparse | 24 x 3 | 20 | 0.000246 ± 0.0033 | 0.0143 |
| iiv_v_vs_proportional_sparse | 24 x 6 | 20 | -0.000136 ± 0.0031 | 0.0136 |
| iiv_v_vs_proportional_sparse | 48 x 6 | 20 | 0.000373 ± 0.0028 | 0.0122 |
| deep_peripheral_extrapolation | 12 x 3 | 20 | -0.000861 ± 0.0017 | 0.00725 |
| deep_peripheral_extrapolation | 12 x 6 | 20 | -0.0048 ± 0.0009 | 0.00621 |
| deep_peripheral_extrapolation | 24 x 3 | 20 | -0.00309 ± 0.0011 | 0.00585 |
| deep_peripheral_extrapolation | 24 x 6 | 20 | -0.00421 ± 0.00084 | 0.00557 |
| deep_peripheral_extrapolation | 48 x 6 | 20 | -0.00279 ± 0.00089 | 0.00478 |
| blq_censored_1cmt | 12 x 3 | 20 | 0.00899 ± 0.0086 | 0.0387 |
| blq_censored_1cmt | 12 x 6 | 20 | 0.00163 ± 0.0062 | 0.027 |
| blq_censored_1cmt | 24 x 3 | 20 | 3.64e-05 ± 0.0028 | 0.0124 |
| blq_censored_1cmt | 24 x 6 | 20 | 0.000695 ± 0.0029 | 0.0125 |
| blq_censored_1cmt | 48 x 6 | 20 | 0.00251 ± 0.002 | 0.00922 |
| covariate_wt_on_cl | 12 x 3 | 20 | 0.00779 ± 0.0072 | 0.0324 |
| covariate_wt_on_cl | 12 x 6 | 20 | 0.00434 ± 0.0066 | 0.0293 |
| covariate_wt_on_cl | 24 x 3 | 20 | 0.00164 ± 0.0039 | 0.0169 |
| covariate_wt_on_cl | 24 x 6 | 20 | 5.54e-05 ± 0.0036 | 0.0155 |
| covariate_wt_on_cl | 48 x 6 | 20 | 0.000558 ± 0.0025 | 0.0111 |
| covariate_weak_effect | 12 x 3 | 20 | 0.00015 ± 0.0048 | 0.0211 |
| covariate_weak_effect | 12 x 6 | 20 | -0.00279 ± 0.0042 | 0.0185 |
| covariate_weak_effect | 24 x 3 | 20 | 0.00353 ± 0.0039 | 0.0174 |
| covariate_weak_effect | 24 x 6 | 20 | 0.00175 ± 0.0034 | 0.0151 |
| covariate_weak_effect | 48 x 6 | 20 | 0.00139 ± 0.003 | 0.013 |
| recirculation_vs_peripheral_iv | 12 x 3 | 20 | 0.00473 ± 0.049 | 0.212 |
| recirculation_vs_peripheral_iv | 12 x 6 | 20 | 0.000894 ± 0.047 | 0.206 |
| recirculation_vs_peripheral_iv | 24 x 3 | 20 | 0.0242 ± 0.035 | 0.157 |
| recirculation_vs_peripheral_iv | 24 x 6 | 20 | 0.0134 ± 0.032 | 0.139 |
| recirculation_vs_peripheral_iv | 48 x 6 | 20 | 0.0245 ± 0.021 | 0.0936 |
| recirculation_negative_1cmt | 12 x 3 | 20 | 0.0335 ± 0.031 | 0.139 |
| recirculation_negative_1cmt | 12 x 6 | 20 | 0.00241 ± 0.0051 | 0.0225 |
| recirculation_negative_1cmt | 24 x 3 | 20 | 0.0426 ± 0.032 | 0.147 |
| recirculation_negative_1cmt | 24 x 6 | 20 | -0.000396 ± 0.003 | 0.013 |
| recirculation_negative_1cmt | 48 x 6 | 20 | -0.00269 ± 0.0021 | 0.00948 |
| iov_cl_lumped | 12 x 3 | 20 | 0.0222 ± 0.0089 | 0.0447 |
| iov_cl_lumped | 12 x 6 | 20 | 0.0151 ± 0.0066 | 0.0323 |
| iov_cl_lumped | 24 x 3 | 20 | 0.00753 ± 0.0036 | 0.0173 |
| iov_cl_lumped | 24 x 6 | 20 | 0.00803 ± 0.0035 | 0.0172 |
| iov_cl_lumped | 48 x 6 | 20 | 0.00413 ± 0.0024 | 0.0115 |
| iov_cl_occasion | 12 x 3 | 20 | 0.0176 ± 0.006 | 0.0313 |
| iov_cl_occasion | 12 x 6 | 20 | 0.0172 ± 0.0057 | 0.0303 |
| iov_cl_occasion | 24 x 3 | 20 | 0.00915 ± 0.0037 | 0.0185 |
| iov_cl_occasion | 24 x 6 | 20 | 0.00878 ± 0.0039 | 0.0191 |
| iov_cl_occasion | 48 x 6 | 20 | 0.00793 ± 0.0023 | 0.0129 |
| iiv_vs_iov_sparse | 12 x 3 | 20 | 0.00869 ± 0.0054 | 0.0251 |
| iiv_vs_iov_sparse | 12 x 6 | 20 | 0.0066 ± 0.0052 | 0.0236 |
| iiv_vs_iov_sparse | 24 x 3 | 20 | 0.00545 ± 0.0051 | 0.0228 |
| iiv_vs_iov_sparse | 24 x 6 | 20 | 0.00479 ± 0.005 | 0.0225 |
| iiv_vs_iov_sparse | 48 x 6 | 20 | 0.00336 ± 0.0032 | 0.0142 |

| Scenario | Subjects x samples | Policy | Replicates with a retained set | Spread ratio (max/min) ± SE | Truth within the retained envelope | Retained set is one candidate |
|---|---|---|---:|---:|---:|---:|
| iv_truth_1cmt | 12 x 3 | geometric v1 | 8 | 1 ± 0 | 5% (1/20, ±11) | 40% (8/20, ±20) |
| iv_truth_1cmt | 12 x 3 | geometric v2 | 8 | 1 ± 0 | 5% (1/20, ±11) | 40% (8/20, ±20) |
| iv_truth_1cmt | 12 x 3 | geometric v3 | 8 | 1 ± 0 | 5% (1/20, ±11) | 40% (8/20, ±20) |
| iv_truth_1cmt | 12 x 3 | geometric v4 | 8 | 1 ± 0 | 5% (1/20, ±11) | 40% (8/20, ±20) |
| iv_truth_1cmt | 12 x 3 | geometric v5 (main) | 8 | 1 ± 0 | 5% (1/20, ±11) | 40% (8/20, ±20) |
| iv_truth_1cmt | 12 x 3 | objective only | 19 | 1.37 ± 0.19 | 20% (4/20, ±17) | 15% (3/20, ±15) |
| iv_truth_1cmt | 12 x 3 | rank only | 20 | 1 ± 0 | 5% (1/20, ±11) | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | geometric v1 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | geometric v2 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | geometric v3 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | geometric v4 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 12 x 6 | objective only | 20 | 1.1 ± 0.03 | 30% (6/20, ±19) | 10% (2/20, ±14) |
| iv_truth_1cmt | 12 x 6 | rank only | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 24 x 3 | geometric v1 | 15 | 1 ± 0 | 35% (7/20, ±19) | 75% (15/20, ±18) |
| iv_truth_1cmt | 24 x 3 | geometric v2 | 15 | 1 ± 0 | 35% (7/20, ±19) | 75% (15/20, ±18) |
| iv_truth_1cmt | 24 x 3 | geometric v3 | 15 | 1 ± 0 | 35% (7/20, ±19) | 75% (15/20, ±18) |
| iv_truth_1cmt | 24 x 3 | geometric v4 | 15 | 1 ± 0 | 35% (7/20, ±19) | 75% (15/20, ±18) |
| iv_truth_1cmt | 24 x 3 | geometric v5 (main) | 15 | 1 ± 0 | 35% (7/20, ±19) | 75% (15/20, ±18) |
| iv_truth_1cmt | 24 x 3 | objective only | 19 | 1.07 ± 0.025 | 35% (7/20, ±19) | 30% (6/20, ±19) |
| iv_truth_1cmt | 24 x 3 | rank only | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 24 x 6 | geometric v1 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iv_truth_1cmt | 24 x 6 | geometric v2 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iv_truth_1cmt | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iv_truth_1cmt | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iv_truth_1cmt | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iv_truth_1cmt | 24 x 6 | objective only | 20 | 1.07 ± 0.028 | 25% (5/20, ±18) | 5% (1/20, ±11) |
| iv_truth_1cmt | 24 x 6 | rank only | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | geometric v1 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | geometric v2 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_1cmt | 48 x 6 | objective only | 20 | 1.06 ± 0.02 | 30% (6/20, ±19) | 0% (0/20, ±8) |
| iv_truth_1cmt | 48 x 6 | rank only | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| iv_truth_2cmt | 12 x 3 | geometric v1 | 13 | 1 ± 0 | 25% (5/20, ±18) | 65% (13/20, ±19) |
| iv_truth_2cmt | 12 x 3 | geometric v2 | 13 | 1 ± 0 | 25% (5/20, ±18) | 65% (13/20, ±19) |
| iv_truth_2cmt | 12 x 3 | geometric v3 | 13 | 1 ± 0 | 25% (5/20, ±18) | 65% (13/20, ±19) |
| iv_truth_2cmt | 12 x 3 | geometric v4 | 13 | 1 ± 0 | 25% (5/20, ±18) | 65% (13/20, ±19) |
| iv_truth_2cmt | 12 x 3 | geometric v5 (main) | 13 | 1 ± 0 | 25% (5/20, ±18) | 65% (13/20, ±19) |
| iv_truth_2cmt | 12 x 3 | objective only | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| iv_truth_2cmt | 12 x 3 | rank only | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iv_truth_2cmt | 12 x 6 | geometric v1 | 12 | 1 ± 0 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| iv_truth_2cmt | 12 x 6 | geometric v2 | 12 | 1 ± 0 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| iv_truth_2cmt | 12 x 6 | geometric v3 | 12 | 1 ± 0 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| iv_truth_2cmt | 12 x 6 | geometric v4 | 12 | 1 ± 0 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| iv_truth_2cmt | 12 x 6 | geometric v5 (main) | 12 | 1 ± 0 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| iv_truth_2cmt | 12 x 6 | objective only | 20 | 1 ± 0 | 45% (9/20, ±20) | 100% (20/20, ±8) |
| iv_truth_2cmt | 12 x 6 | rank only | 20 | 1.08 ± 0.011 | 45% (9/20, ±20) | 25% (5/20, ±18) |
| iv_truth_2cmt | 24 x 3 | geometric v1 | 17 | 1 ± 0 | 30% (6/20, ±19) | 85% (17/20, ±15) |
| iv_truth_2cmt | 24 x 3 | geometric v2 | 17 | 1 ± 0 | 30% (6/20, ±19) | 85% (17/20, ±15) |
| iv_truth_2cmt | 24 x 3 | geometric v3 | 17 | 1 ± 0 | 30% (6/20, ±19) | 85% (17/20, ±15) |
| iv_truth_2cmt | 24 x 3 | geometric v4 | 17 | 1 ± 0 | 30% (6/20, ±19) | 85% (17/20, ±15) |
| iv_truth_2cmt | 24 x 3 | geometric v5 (main) | 17 | 1 ± 0 | 30% (6/20, ±19) | 85% (17/20, ±15) |
| iv_truth_2cmt | 24 x 3 | objective only | 20 | 1 ± 0 | 60% (12/20, ±20) | 100% (20/20, ±8) |
| iv_truth_2cmt | 24 x 3 | rank only | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iv_truth_2cmt | 24 x 6 | geometric v1 | 14 | 1 ± 0 | 40% (8/20, ±20) | 70% (14/20, ±19) |
| iv_truth_2cmt | 24 x 6 | geometric v2 | 14 | 1 ± 0 | 40% (8/20, ±20) | 70% (14/20, ±19) |
| iv_truth_2cmt | 24 x 6 | geometric v3 | 14 | 1 ± 0 | 40% (8/20, ±20) | 70% (14/20, ±19) |
| iv_truth_2cmt | 24 x 6 | geometric v4 | 14 | 1 ± 0 | 40% (8/20, ±20) | 70% (14/20, ±19) |
| iv_truth_2cmt | 24 x 6 | geometric v5 (main) | 14 | 1 ± 0 | 40% (8/20, ±20) | 70% (14/20, ±19) |
| iv_truth_2cmt | 24 x 6 | objective only | 19 | 1 ± 0 | 65% (13/20, ±19) | 95% (19/20, ±11) |
| iv_truth_2cmt | 24 x 6 | rank only | 20 | 1.09 ± 0.01 | 75% (15/20, ±18) | 20% (4/20, ±17) |
| iv_truth_2cmt | 48 x 6 | geometric v1 | 16 | 1 ± 0 | 50% (10/20, ±20) | 80% (16/20, ±17) |
| iv_truth_2cmt | 48 x 6 | geometric v2 | 16 | 1 ± 0 | 50% (10/20, ±20) | 80% (16/20, ±17) |
| iv_truth_2cmt | 48 x 6 | geometric v3 | 16 | 1 ± 0 | 50% (10/20, ±20) | 80% (16/20, ±17) |
| iv_truth_2cmt | 48 x 6 | geometric v4 | 16 | 1 ± 0 | 50% (10/20, ±20) | 80% (16/20, ±17) |
| iv_truth_2cmt | 48 x 6 | geometric v5 (main) | 16 | 1 ± 0 | 50% (10/20, ±20) | 80% (16/20, ±17) |
| iv_truth_2cmt | 48 x 6 | objective only | 20 | 1 ± 0 | 60% (12/20, ±20) | 100% (20/20, ±8) |
| iv_truth_2cmt | 48 x 6 | rank only | 20 | 1.1 ± 0.0059 | 80% (16/20, ±17) | 5% (1/20, ±11) |
| residual_truth_proportional | 12 x 3 | geometric v1 | 20 | 1.03 ± 0.0064 | 10% (2/20, ±14) | 25% (5/20, ±18) |
| residual_truth_proportional | 12 x 3 | geometric v2 | 20 | 1.03 ± 0.0065 | 10% (2/20, ±14) | 40% (8/20, ±20) |
| residual_truth_proportional | 12 x 3 | geometric v3 | 20 | 1.08 ± 0.018 | 10% (2/20, ±14) | 5% (1/20, ±11) |
| residual_truth_proportional | 12 x 3 | geometric v4 | 20 | 1.08 ± 0.018 | 10% (2/20, ±14) | 5% (1/20, ±11) |
| residual_truth_proportional | 12 x 3 | geometric v5 (main) | 20 | 1.08 ± 0.018 | 10% (2/20, ±14) | 5% (1/20, ±11) |
| residual_truth_proportional | 12 x 3 | objective only | 20 | 1.01 ± 0.0033 | 10% (2/20, ±14) | 15% (3/20, ±15) |
| residual_truth_proportional | 12 x 3 | rank only | 20 | 1.09 ± 0.018 | 10% (2/20, ±14) | 0% (0/20, ±8) |
| residual_truth_proportional | 12 x 6 | geometric v1 | 20 | 1.02 ± 0.0047 | 10% (2/20, ±14) | 35% (7/20, ±19) |
| residual_truth_proportional | 12 x 6 | geometric v2 | 20 | 1.01 ± 0.0048 | 10% (2/20, ±14) | 55% (11/20, ±20) |
| residual_truth_proportional | 12 x 6 | geometric v3 | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| residual_truth_proportional | 12 x 6 | geometric v4 | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| residual_truth_proportional | 12 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| residual_truth_proportional | 12 x 6 | objective only | 20 | 1 ± 0.00061 | 10% (2/20, ±14) | 10% (2/20, ±14) |
| residual_truth_proportional | 12 x 6 | rank only | 20 | 1.1 ± 0.023 | 10% (2/20, ±14) | 0% (0/20, ±8) |
| residual_truth_proportional | 24 x 3 | geometric v1 | 20 | 1.01 ± 0.0037 | 20% (4/20, ±17) | 35% (7/20, ±19) |
| residual_truth_proportional | 24 x 3 | geometric v2 | 20 | 1.01 ± 0.0038 | 20% (4/20, ±17) | 50% (10/20, ±20) |
| residual_truth_proportional | 24 x 3 | geometric v3 | 20 | 1.01 ± 0.0032 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| residual_truth_proportional | 24 x 3 | geometric v4 | 20 | 1.01 ± 0.0032 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| residual_truth_proportional | 24 x 3 | geometric v5 (main) | 20 | 1.01 ± 0.0032 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| residual_truth_proportional | 24 x 3 | objective only | 20 | 1 ± 0.00057 | 15% (3/20, ±15) | 40% (8/20, ±20) |
| residual_truth_proportional | 24 x 3 | rank only | 20 | 1.06 ± 0.011 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| residual_truth_proportional | 24 x 6 | geometric v1 | 20 | 1.02 ± 0.007 | 30% (6/20, ±19) | 35% (7/20, ±19) |
| residual_truth_proportional | 24 x 6 | geometric v2 | 20 | 1.02 ± 0.007 | 30% (6/20, ±19) | 50% (10/20, ±20) |
| residual_truth_proportional | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| residual_truth_proportional | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| residual_truth_proportional | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| residual_truth_proportional | 24 x 6 | objective only | 20 | 1 ± 0.00011 | 20% (4/20, ±17) | 10% (2/20, ±14) |
| residual_truth_proportional | 24 x 6 | rank only | 20 | 1.07 ± 0.011 | 40% (8/20, ±20) | 0% (0/20, ±8) |
| residual_truth_proportional | 48 x 6 | geometric v1 | 20 | 1.01 ± 0.0021 | 40% (8/20, ±20) | 45% (9/20, ±20) |
| residual_truth_proportional | 48 x 6 | geometric v2 | 20 | 1.01 ± 0.0021 | 40% (8/20, ±20) | 60% (12/20, ±20) |
| residual_truth_proportional | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| residual_truth_proportional | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| residual_truth_proportional | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| residual_truth_proportional | 48 x 6 | objective only | 20 | 1 ± 3.3e-05 | 40% (8/20, ±20) | 10% (2/20, ±14) |
| residual_truth_proportional | 48 x 6 | rank only | 20 | 1.06 ± 0.011 | 45% (9/20, ±20) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 3 | geometric v1 | 10 | 1 ± 0.0029 | 15% (3/20, ±15) | 45% (9/20, ±20) |
| iiv_truth_no_ka | 12 x 3 | geometric v2 | 10 | 1 ± 0 | 15% (3/20, ±15) | 50% (10/20, ±20) |
| iiv_truth_no_ka | 12 x 3 | geometric v3 | 10 | 1 ± 0 | 15% (3/20, ±15) | 50% (10/20, ±20) |
| iiv_truth_no_ka | 12 x 3 | geometric v4 | 10 | 1 ± 0 | 15% (3/20, ±15) | 50% (10/20, ±20) |
| iiv_truth_no_ka | 12 x 3 | geometric v5 (main) | 10 | 1 ± 0 | 15% (3/20, ±15) | 50% (10/20, ±20) |
| iiv_truth_no_ka | 12 x 3 | objective only | 20 | 1.2 ± 0.042 | 45% (9/20, ±20) | 10% (2/20, ±14) |
| iiv_truth_no_ka | 12 x 3 | rank only | 20 | 1.32 ± 0.097 | 45% (9/20, ±20) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | geometric v1 | 20 | 1 ± 0.0023 | 15% (3/20, ±15) | 80% (16/20, ±17) |
| iiv_truth_no_ka | 12 x 6 | geometric v2 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | geometric v3 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | geometric v4 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_truth_no_ka | 12 x 6 | geometric v5 (main) | 20 | 1 ± 0.0022 | 15% (3/20, ±15) | 85% (17/20, ±15) |
| iiv_truth_no_ka | 12 x 6 | objective only | 20 | 1.02 ± 0.0065 | 15% (3/20, ±15) | 5% (1/20, ±11) |
| iiv_truth_no_ka | 12 x 6 | rank only | 20 | 1.02 ± 0.0064 | 15% (3/20, ±15) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 3 | geometric v1 | 15 | 1 ± 0.0039 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| iiv_truth_no_ka | 24 x 3 | geometric v2 | 15 | 1 ± 0 | 20% (4/20, ±17) | 75% (15/20, ±18) |
| iiv_truth_no_ka | 24 x 3 | geometric v3 | 15 | 1 ± 0 | 20% (4/20, ±17) | 75% (15/20, ±18) |
| iiv_truth_no_ka | 24 x 3 | geometric v4 | 15 | 1 ± 0 | 20% (4/20, ±17) | 75% (15/20, ±18) |
| iiv_truth_no_ka | 24 x 3 | geometric v5 (main) | 15 | 1 ± 0 | 20% (4/20, ±17) | 75% (15/20, ±18) |
| iiv_truth_no_ka | 24 x 3 | objective only | 20 | 1.16 ± 0.044 | 35% (7/20, ±19) | 5% (1/20, ±11) |
| iiv_truth_no_ka | 24 x 3 | rank only | 20 | 1.4 ± 0.23 | 40% (8/20, ±20) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 24 x 6 | geometric v1 | 20 | 1 ± 0.0028 | 10% (2/20, ±14) | 75% (15/20, ±18) |
| iiv_truth_no_ka | 24 x 6 | geometric v2 | 20 | 1 ± 0.00062 | 10% (2/20, ±14) | 95% (19/20, ±11) |
| iiv_truth_no_ka | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| iiv_truth_no_ka | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| iiv_truth_no_ka | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0.0027 | 10% (2/20, ±14) | 85% (17/20, ±15) |
| iiv_truth_no_ka | 24 x 6 | objective only | 20 | 1.01 ± 0.0035 | 10% (2/20, ±14) | 10% (2/20, ±14) |
| iiv_truth_no_ka | 24 x 6 | rank only | 20 | 1.13 ± 0.12 | 10% (2/20, ±14) | 0% (0/20, ±8) |
| iiv_truth_no_ka | 48 x 6 | geometric v1 | 20 | 1 ± 0.0014 | 25% (5/20, ±18) | 70% (14/20, ±19) |
| iiv_truth_no_ka | 48 x 6 | geometric v2 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| iiv_truth_no_ka | 48 x 6 | geometric v3 | 20 | 1 ± 0.00035 | 25% (5/20, ±18) | 95% (19/20, ±11) |
| iiv_truth_no_ka | 48 x 6 | geometric v4 | 20 | 1 ± 0.00035 | 25% (5/20, ±18) | 95% (19/20, ±11) |
| iiv_truth_no_ka | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0.0014 | 25% (5/20, ±18) | 90% (18/20, ±14) |
| iiv_truth_no_ka | 48 x 6 | objective only | 20 | 1.01 ± 0.0025 | 25% (5/20, ±18) | 5% (1/20, ±11) |
| iiv_truth_no_ka | 48 x 6 | rank only | 20 | 1.01 ± 0.0024 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 3 | geometric v1 | 8 | 1 ± 0 | 15% (3/20, ±15) | 40% (8/20, ±20) |
| tiny_peripheral_sparse | 12 x 3 | geometric v2 | 8 | 1 ± 0 | 15% (3/20, ±15) | 40% (8/20, ±20) |
| tiny_peripheral_sparse | 12 x 3 | geometric v3 | 8 | 1 ± 0 | 15% (3/20, ±15) | 40% (8/20, ±20) |
| tiny_peripheral_sparse | 12 x 3 | geometric v4 | 8 | 1 ± 0 | 15% (3/20, ±15) | 40% (8/20, ±20) |
| tiny_peripheral_sparse | 12 x 3 | geometric v5 (main) | 8 | 1 ± 0 | 15% (3/20, ±15) | 40% (8/20, ±20) |
| tiny_peripheral_sparse | 12 x 3 | objective only | 20 | 1.2 ± 0.062 | 20% (4/20, ±17) | 15% (3/20, ±15) |
| tiny_peripheral_sparse | 12 x 3 | rank only | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 12 x 6 | geometric v1 | 19 | 1.07 ± 0.073 | 25% (5/20, ±18) | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 12 x 6 | geometric v2 | 19 | 1.07 ± 0.073 | 25% (5/20, ±18) | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 12 x 6 | geometric v3 | 19 | 1.07 ± 0.073 | 25% (5/20, ±18) | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 12 x 6 | geometric v4 | 19 | 1.07 ± 0.073 | 25% (5/20, ±18) | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 12 x 6 | geometric v5 (main) | 19 | 1.07 ± 0.073 | 25% (5/20, ±18) | 90% (18/20, ±14) |
| tiny_peripheral_sparse | 12 x 6 | objective only | 20 | 1.18 ± 0.074 | 35% (7/20, ±19) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 12 x 6 | rank only | 20 | 1.07 ± 0.07 | 25% (5/20, ±18) | 95% (19/20, ±11) |
| tiny_peripheral_sparse | 24 x 3 | geometric v1 | 14 | 1 ± 0 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| tiny_peripheral_sparse | 24 x 3 | geometric v2 | 14 | 1 ± 0 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| tiny_peripheral_sparse | 24 x 3 | geometric v3 | 14 | 1 ± 0 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| tiny_peripheral_sparse | 24 x 3 | geometric v4 | 14 | 1 ± 0 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| tiny_peripheral_sparse | 24 x 3 | geometric v5 (main) | 14 | 1 ± 0 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| tiny_peripheral_sparse | 24 x 3 | objective only | 20 | 1.12 ± 0.034 | 35% (7/20, ±19) | 10% (2/20, ±14) |
| tiny_peripheral_sparse | 24 x 3 | rank only | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | geometric v1 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | geometric v2 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 24 x 6 | objective only | 20 | 1.15 ± 0.033 | 45% (9/20, ±20) | 5% (1/20, ±11) |
| tiny_peripheral_sparse | 24 x 6 | rank only | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | geometric v1 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | geometric v2 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | objective only | 20 | 1.1 ± 0.028 | 45% (9/20, ±20) | 0% (0/20, ±8) |
| tiny_peripheral_sparse | 48 x 6 | rank only | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v1 | 11 | 1 ± 0 | 10% (2/20, ±14) | 55% (11/20, ±20) |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v2 | 11 | 1 ± 0 | 10% (2/20, ±14) | 55% (11/20, ±20) |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v3 | 11 | 1 ± 0 | 10% (2/20, ±14) | 55% (11/20, ±20) |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v4 | 11 | 1 ± 0 | 10% (2/20, ±14) | 55% (11/20, ±20) |
| negative_3cmt_on_1cmt | 12 x 3 | geometric v5 (main) | 11 | 1 ± 0 | 10% (2/20, ±14) | 55% (11/20, ±20) |
| negative_3cmt_on_1cmt | 12 x 3 | objective only | 20 | 1.31 ± 0.086 | 55% (11/20, ±20) | 10% (2/20, ±14) |
| negative_3cmt_on_1cmt | 12 x 3 | rank only | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v1 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v2 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v3 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v4 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | objective only | 20 | 1.27 ± 0.048 | 45% (9/20, ±20) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 12 x 6 | rank only | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v1 | 17 | 1 ± 0 | 20% (4/20, ±17) | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v2 | 17 | 1 ± 0 | 20% (4/20, ±17) | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v3 | 17 | 1 ± 0 | 20% (4/20, ±17) | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v4 | 17 | 1 ± 0 | 20% (4/20, ±17) | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 24 x 3 | geometric v5 (main) | 17 | 1 ± 0 | 20% (4/20, ±17) | 85% (17/20, ±15) |
| negative_3cmt_on_1cmt | 24 x 3 | objective only | 20 | 1.15 ± 0.043 | 35% (7/20, ±19) | 25% (5/20, ±18) |
| negative_3cmt_on_1cmt | 24 x 3 | rank only | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v1 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v2 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | objective only | 20 | 1.13 ± 0.03 | 45% (9/20, ±20) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 24 x 6 | rank only | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v1 | 20 | 1 ± 0 | 45% (9/20, ±20) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v2 | 20 | 1 ± 0 | 45% (9/20, ±20) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 45% (9/20, ±20) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 45% (9/20, ±20) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 45% (9/20, ±20) | 100% (20/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | objective only | 20 | 1.05 ± 0.017 | 50% (10/20, ±20) | 0% (0/20, ±8) |
| negative_3cmt_on_1cmt | 48 x 6 | rank only | 20 | 1 ± 0 | 45% (9/20, ±20) | 100% (20/20, ±8) |
| absorption_truth_transit | 12 x 3 | geometric v1 | 0 | — | 0% (0/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 3 | geometric v2 | 0 | — | 0% (0/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 3 | geometric v3 | 0 | — | 0% (0/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 3 | geometric v4 | 0 | — | 0% (0/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 3 | geometric v5 (main) | 0 | — | 0% (0/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 12 x 3 | objective only | 8 | 1 ± 0 | 0% (0/20, ±8) | 40% (8/20, ±20) |
| absorption_truth_transit | 12 x 3 | rank only | 14 | 1.09 ± 0.075 | 0% (0/20, ±8) | 55% (11/20, ±20) |
| absorption_truth_transit | 12 x 6 | geometric v1 | 18 | 1 ± 0 | 35% (7/20, ±19) | 90% (18/20, ±14) |
| absorption_truth_transit | 12 x 6 | geometric v2 | 18 | 1 ± 0 | 35% (7/20, ±19) | 90% (18/20, ±14) |
| absorption_truth_transit | 12 x 6 | geometric v3 | 18 | 1 ± 0 | 35% (7/20, ±19) | 90% (18/20, ±14) |
| absorption_truth_transit | 12 x 6 | geometric v4 | 18 | 1 ± 0 | 35% (7/20, ±19) | 90% (18/20, ±14) |
| absorption_truth_transit | 12 x 6 | geometric v5 (main) | 18 | 1 ± 0 | 35% (7/20, ±19) | 90% (18/20, ±14) |
| absorption_truth_transit | 12 x 6 | objective only | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| absorption_truth_transit | 12 x 6 | rank only | 20 | 1.78 ± 0.26 | 60% (12/20, ±20) | 40% (8/20, ±20) |
| absorption_truth_transit | 24 x 3 | geometric v1 | 0 | — | 0% (0/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 3 | geometric v2 | 0 | — | 0% (0/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 3 | geometric v3 | 0 | — | 0% (0/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 3 | geometric v4 | 0 | — | 0% (0/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 3 | geometric v5 (main) | 0 | — | 0% (0/20, ±8) | 0% (0/20, ±8) |
| absorption_truth_transit | 24 x 3 | objective only | 5 | 1 ± 0 | 0% (0/20, ±8) | 25% (5/20, ±18) |
| absorption_truth_transit | 24 x 3 | rank only | 14 | 1.09 ± 0.094 | 0% (0/20, ±8) | 65% (13/20, ±19) |
| absorption_truth_transit | 24 x 6 | geometric v1 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | geometric v2 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | objective only | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 24 x 6 | rank only | 20 | 1.28 ± 0.072 | 50% (10/20, ±20) | 35% (7/20, ±19) |
| absorption_truth_transit | 48 x 6 | geometric v1 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | geometric v2 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | objective only | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| absorption_truth_transit | 48 x 6 | rank only | 20 | 1.26 ± 0.075 | 50% (10/20, ±20) | 45% (9/20, ±20) |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v1 | 12 | 1 ± 0 | 25% (5/20, ±18) | 60% (12/20, ±20) |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v2 | 12 | 1 ± 0 | 25% (5/20, ±18) | 60% (12/20, ±20) |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v3 | 12 | 1 ± 0 | 25% (5/20, ±18) | 60% (12/20, ±20) |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v4 | 12 | 1 ± 0 | 25% (5/20, ±18) | 60% (12/20, ±20) |
| weak_iiv_ka_near_boundary | 12 x 3 | geometric v5 (main) | 12 | 1 ± 0 | 25% (5/20, ±18) | 60% (12/20, ±20) |
| weak_iiv_ka_near_boundary | 12 x 3 | objective only | 20 | 1.16 ± 0.047 | 40% (8/20, ±20) | 20% (4/20, ±17) |
| weak_iiv_ka_near_boundary | 12 x 3 | rank only | 20 | 1.52 ± 0.21 | 50% (10/20, ±20) | 5% (1/20, ±11) |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v1 | 20 | 1.01 ± 0.0032 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v2 | 20 | 1.01 ± 0.0032 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v3 | 20 | 1.01 ± 0.0032 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v4 | 20 | 1.01 ± 0.0032 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| weak_iiv_ka_near_boundary | 12 x 6 | geometric v5 (main) | 20 | 1.01 ± 0.0032 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| weak_iiv_ka_near_boundary | 12 x 6 | objective only | 20 | 1.02 ± 0.0045 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 12 x 6 | rank only | 20 | 1.02 ± 0.0045 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v1 | 14 | 1 ± 0 | 25% (5/20, ±18) | 70% (14/20, ±19) |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v2 | 14 | 1 ± 0 | 25% (5/20, ±18) | 70% (14/20, ±19) |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v3 | 14 | 1 ± 0 | 25% (5/20, ±18) | 70% (14/20, ±19) |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v4 | 14 | 1 ± 0 | 25% (5/20, ±18) | 70% (14/20, ±19) |
| weak_iiv_ka_near_boundary | 24 x 3 | geometric v5 (main) | 14 | 1 ± 0 | 25% (5/20, ±18) | 70% (14/20, ±19) |
| weak_iiv_ka_near_boundary | 24 x 3 | objective only | 20 | 1.12 ± 0.021 | 45% (9/20, ±20) | 10% (2/20, ±14) |
| weak_iiv_ka_near_boundary | 24 x 3 | rank only | 20 | 1.38 ± 0.18 | 50% (10/20, ±20) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v1 | 20 | 1.02 ± 0.0041 | 25% (5/20, ±18) | 40% (8/20, ±20) |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v2 | 20 | 1.02 ± 0.0041 | 25% (5/20, ±18) | 40% (8/20, ±20) |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v3 | 20 | 1.02 ± 0.0041 | 25% (5/20, ±18) | 40% (8/20, ±20) |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v4 | 20 | 1.02 ± 0.0041 | 25% (5/20, ±18) | 40% (8/20, ±20) |
| weak_iiv_ka_near_boundary | 24 x 6 | geometric v5 (main) | 20 | 1.02 ± 0.0041 | 25% (5/20, ±18) | 40% (8/20, ±20) |
| weak_iiv_ka_near_boundary | 24 x 6 | objective only | 20 | 1.02 ± 0.0039 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 24 x 6 | rank only | 20 | 1.02 ± 0.0039 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v1 | 20 | 1.01 ± 0.0024 | 50% (10/20, ±20) | 45% (9/20, ±20) |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v2 | 20 | 1.01 ± 0.0024 | 50% (10/20, ±20) | 45% (9/20, ±20) |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v3 | 20 | 1.01 ± 0.0024 | 50% (10/20, ±20) | 45% (9/20, ±20) |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v4 | 20 | 1.01 ± 0.0024 | 50% (10/20, ±20) | 45% (9/20, ±20) |
| weak_iiv_ka_near_boundary | 48 x 6 | geometric v5 (main) | 20 | 1.01 ± 0.0024 | 50% (10/20, ±20) | 45% (9/20, ±20) |
| weak_iiv_ka_near_boundary | 48 x 6 | objective only | 20 | 1.01 ± 0.0023 | 50% (10/20, ±20) | 0% (0/20, ±8) |
| weak_iiv_ka_near_boundary | 48 x 6 | rank only | 20 | 1.01 ± 0.0023 | 50% (10/20, ±20) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v1 | 20 | 1.01 ± 0.0039 | 5% (1/20, ±11) | 45% (9/20, ±20) |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v2 | 20 | 1.01 ± 0.0039 | 5% (1/20, ±11) | 45% (9/20, ±20) |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v3 | 20 | 1.01 ± 0.0039 | 5% (1/20, ±11) | 45% (9/20, ±20) |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v4 | 20 | 1.01 ± 0.0039 | 5% (1/20, ±11) | 45% (9/20, ±20) |
| iiv_v_vs_proportional_sparse | 12 x 3 | geometric v5 (main) | 20 | 1.01 ± 0.0039 | 5% (1/20, ±11) | 45% (9/20, ±20) |
| iiv_v_vs_proportional_sparse | 12 x 3 | objective only | 20 | 1.03 ± 0.0049 | 5% (1/20, ±11) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 3 | rank only | 20 | 1.03 ± 0.0049 | 5% (1/20, ±11) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v1 | 20 | 1.03 ± 0.0067 | 15% (3/20, ±15) | 30% (6/20, ±19) |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v2 | 20 | 1.03 ± 0.0067 | 15% (3/20, ±15) | 30% (6/20, ±19) |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v3 | 20 | 1.03 ± 0.0067 | 15% (3/20, ±15) | 30% (6/20, ±19) |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v4 | 20 | 1.03 ± 0.0067 | 15% (3/20, ±15) | 30% (6/20, ±19) |
| iiv_v_vs_proportional_sparse | 12 x 6 | geometric v5 (main) | 20 | 1.03 ± 0.0067 | 15% (3/20, ±15) | 30% (6/20, ±19) |
| iiv_v_vs_proportional_sparse | 12 x 6 | objective only | 20 | 1.03 ± 0.0061 | 15% (3/20, ±15) | 5% (1/20, ±11) |
| iiv_v_vs_proportional_sparse | 12 x 6 | rank only | 20 | 1.03 ± 0.0059 | 15% (3/20, ±15) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v1 | 20 | 1.02 ± 0.0041 | 25% (5/20, ±18) | 30% (6/20, ±19) |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v2 | 20 | 1.02 ± 0.0041 | 25% (5/20, ±18) | 30% (6/20, ±19) |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v3 | 20 | 1.02 ± 0.0041 | 25% (5/20, ±18) | 30% (6/20, ±19) |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v4 | 20 | 1.02 ± 0.0041 | 25% (5/20, ±18) | 30% (6/20, ±19) |
| iiv_v_vs_proportional_sparse | 24 x 3 | geometric v5 (main) | 20 | 1.02 ± 0.0041 | 25% (5/20, ±18) | 30% (6/20, ±19) |
| iiv_v_vs_proportional_sparse | 24 x 3 | objective only | 20 | 1.03 ± 0.0037 | 30% (6/20, ±19) | 5% (1/20, ±11) |
| iiv_v_vs_proportional_sparse | 24 x 3 | rank only | 20 | 1.03 ± 0.0035 | 30% (6/20, ±19) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v1 | 20 | 1.01 ± 0.0041 | 25% (5/20, ±18) | 40% (8/20, ±20) |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v2 | 20 | 1.01 ± 0.0043 | 25% (5/20, ±18) | 60% (12/20, ±20) |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v3 | 20 | 1 ± 0.00059 | 25% (5/20, ±18) | 95% (19/20, ±11) |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v4 | 20 | 1 ± 0.00059 | 25% (5/20, ±18) | 95% (19/20, ±11) |
| iiv_v_vs_proportional_sparse | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0.00062 | 25% (5/20, ±18) | 90% (18/20, ±14) |
| iiv_v_vs_proportional_sparse | 24 x 6 | objective only | 20 | 1 ± 0.00097 | 25% (5/20, ±18) | 80% (16/20, ±17) |
| iiv_v_vs_proportional_sparse | 24 x 6 | rank only | 20 | 1.04 ± 0.0048 | 35% (7/20, ±19) | 0% (0/20, ±8) |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v1 | 20 | 1.01 ± 0.0031 | 45% (9/20, ±20) | 45% (9/20, ±20) |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v2 | 20 | 1.01 ± 0.0032 | 45% (9/20, ±20) | 50% (10/20, ±20) |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| iiv_v_vs_proportional_sparse | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0.00092 | 40% (8/20, ±20) | 95% (19/20, ±11) |
| iiv_v_vs_proportional_sparse | 48 x 6 | objective only | 20 | 1 ± 0.00092 | 40% (8/20, ±20) | 95% (19/20, ±11) |
| iiv_v_vs_proportional_sparse | 48 x 6 | rank only | 20 | 1.03 ± 0.0038 | 45% (9/20, ±20) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 12 x 3 | geometric v1 | 3 | 1 ± 0 | 0% (0/20, ±8) | 15% (3/20, ±15) |
| deep_peripheral_extrapolation | 12 x 3 | geometric v2 | 3 | 1 ± 0 | 0% (0/20, ±8) | 15% (3/20, ±15) |
| deep_peripheral_extrapolation | 12 x 3 | geometric v3 | 3 | 1 ± 0 | 0% (0/20, ±8) | 15% (3/20, ±15) |
| deep_peripheral_extrapolation | 12 x 3 | geometric v4 | 3 | 1 ± 0 | 0% (0/20, ±8) | 15% (3/20, ±15) |
| deep_peripheral_extrapolation | 12 x 3 | geometric v5 (main) | 3 | 1 ± 0 | 0% (0/20, ±8) | 15% (3/20, ±15) |
| deep_peripheral_extrapolation | 12 x 3 | objective only | 20 | 1.16e+04 ± 8.8e+03 | 25% (5/20, ±18) | 15% (3/20, ±15) |
| deep_peripheral_extrapolation | 12 x 3 | rank only | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | geometric v1 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | geometric v2 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | geometric v3 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | geometric v4 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 12 x 6 | objective only | 20 | 565 ± 5.5e+02 | 10% (2/20, ±14) | 5% (1/20, ±11) |
| deep_peripheral_extrapolation | 12 x 6 | rank only | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 24 x 3 | geometric v1 | 11 | 1 ± 0 | 0% (0/20, ±8) | 55% (11/20, ±20) |
| deep_peripheral_extrapolation | 24 x 3 | geometric v2 | 11 | 1 ± 0 | 0% (0/20, ±8) | 55% (11/20, ±20) |
| deep_peripheral_extrapolation | 24 x 3 | geometric v3 | 11 | 1 ± 0 | 0% (0/20, ±8) | 55% (11/20, ±20) |
| deep_peripheral_extrapolation | 24 x 3 | geometric v4 | 11 | 1 ± 0 | 0% (0/20, ±8) | 55% (11/20, ±20) |
| deep_peripheral_extrapolation | 24 x 3 | geometric v5 (main) | 11 | 1 ± 0 | 0% (0/20, ±8) | 55% (11/20, ±20) |
| deep_peripheral_extrapolation | 24 x 3 | objective only | 20 | 4.39e+03 ± 2.6e+03 | 20% (4/20, ±17) | 5% (1/20, ±11) |
| deep_peripheral_extrapolation | 24 x 3 | rank only | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | geometric v1 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | geometric v2 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | objective only | 20 | 5.18e+03 ± 2.9e+03 | 15% (3/20, ±15) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 24 x 6 | rank only | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | geometric v1 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | geometric v2 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | objective only | 20 | 4.34e+03 ± 1.6e+03 | 30% (6/20, ±19) | 0% (0/20, ±8) |
| deep_peripheral_extrapolation | 48 x 6 | rank only | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| blq_censored_1cmt | 12 x 3 | geometric v1 | 13 | 1 ± 0 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| blq_censored_1cmt | 12 x 3 | geometric v2 | 13 | 1 ± 0 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| blq_censored_1cmt | 12 x 3 | geometric v3 | 13 | 1 ± 0 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| blq_censored_1cmt | 12 x 3 | geometric v4 | 13 | 1 ± 0 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| blq_censored_1cmt | 12 x 3 | geometric v5 (main) | 13 | 1 ± 0 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| blq_censored_1cmt | 12 x 3 | objective only | 19 | 1.36 ± 0.12 | 45% (9/20, ±20) | 10% (2/20, ±14) |
| blq_censored_1cmt | 12 x 3 | rank only | 20 | 1.43 ± 0.2 | 45% (9/20, ±20) | 60% (12/20, ±20) |
| blq_censored_1cmt | 12 x 6 | geometric v1 | 20 | 1.04 ± 0.026 | 5% (1/20, ±11) | 90% (18/20, ±14) |
| blq_censored_1cmt | 12 x 6 | geometric v2 | 20 | 1 ± 0 | 5% (1/20, ±11) | 100% (20/20, ±8) |
| blq_censored_1cmt | 12 x 6 | geometric v3 | 20 | 1 ± 0 | 5% (1/20, ±11) | 100% (20/20, ±8) |
| blq_censored_1cmt | 12 x 6 | geometric v4 | 20 | 1 ± 0 | 5% (1/20, ±11) | 100% (20/20, ±8) |
| blq_censored_1cmt | 12 x 6 | geometric v5 (main) | 20 | 1.04 ± 0.026 | 5% (1/20, ±11) | 90% (18/20, ±14) |
| blq_censored_1cmt | 12 x 6 | objective only | 20 | 1.07 ± 0.029 | 10% (2/20, ±14) | 10% (2/20, ±14) |
| blq_censored_1cmt | 12 x 6 | rank only | 20 | 1.07 ± 0.03 | 10% (2/20, ±14) | 75% (15/20, ±18) |
| blq_censored_1cmt | 24 x 3 | geometric v1 | 16 | 1 ± 0 | 20% (4/20, ±17) | 80% (16/20, ±17) |
| blq_censored_1cmt | 24 x 3 | geometric v2 | 16 | 1 ± 0 | 20% (4/20, ±17) | 80% (16/20, ±17) |
| blq_censored_1cmt | 24 x 3 | geometric v3 | 16 | 1 ± 0 | 20% (4/20, ±17) | 80% (16/20, ±17) |
| blq_censored_1cmt | 24 x 3 | geometric v4 | 16 | 1 ± 0 | 20% (4/20, ±17) | 80% (16/20, ±17) |
| blq_censored_1cmt | 24 x 3 | geometric v5 (main) | 16 | 1 ± 0 | 20% (4/20, ±17) | 80% (16/20, ±17) |
| blq_censored_1cmt | 24 x 3 | objective only | 20 | 1.2 ± 0.068 | 50% (10/20, ±20) | 25% (5/20, ±18) |
| blq_censored_1cmt | 24 x 3 | rank only | 20 | 1.15 ± 0.069 | 45% (9/20, ±20) | 80% (16/20, ±17) |
| blq_censored_1cmt | 24 x 6 | geometric v1 | 20 | 1.01 ± 0.0082 | 45% (9/20, ±20) | 95% (19/20, ±11) |
| blq_censored_1cmt | 24 x 6 | geometric v2 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| blq_censored_1cmt | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| blq_censored_1cmt | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 40% (8/20, ±20) | 100% (20/20, ±8) |
| blq_censored_1cmt | 24 x 6 | geometric v5 (main) | 20 | 1.01 ± 0.0082 | 45% (9/20, ±20) | 95% (19/20, ±11) |
| blq_censored_1cmt | 24 x 6 | objective only | 20 | 1.04 ± 0.015 | 45% (9/20, ±20) | 10% (2/20, ±14) |
| blq_censored_1cmt | 24 x 6 | rank only | 20 | 1.02 ± 0.012 | 45% (9/20, ±20) | 85% (17/20, ±15) |
| blq_censored_1cmt | 48 x 6 | geometric v1 | 20 | 1.04 ± 0.021 | 25% (5/20, ±18) | 85% (17/20, ±15) |
| blq_censored_1cmt | 48 x 6 | geometric v2 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| blq_censored_1cmt | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| blq_censored_1cmt | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| blq_censored_1cmt | 48 x 6 | geometric v5 (main) | 20 | 1.03 ± 0.019 | 25% (5/20, ±18) | 90% (18/20, ±14) |
| blq_censored_1cmt | 48 x 6 | objective only | 20 | 1.05 ± 0.025 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| blq_censored_1cmt | 48 x 6 | rank only | 20 | 1.04 ± 0.021 | 25% (5/20, ±18) | 85% (17/20, ±15) |
| covariate_wt_on_cl | 12 x 3 | geometric v1 | 17 | 1.11 ± 0.042 | 20% (4/20, ±17) | 40% (8/20, ±20) |
| covariate_wt_on_cl | 12 x 3 | geometric v2 | 17 | 1 ± 0 | 10% (2/20, ±14) | 85% (17/20, ±15) |
| covariate_wt_on_cl | 12 x 3 | geometric v3 | 17 | 1.08 ± 0.041 | 15% (3/20, ±15) | 55% (11/20, ±20) |
| covariate_wt_on_cl | 12 x 3 | geometric v4 | 17 | 1.08 ± 0.041 | 15% (3/20, ±15) | 55% (11/20, ±20) |
| covariate_wt_on_cl | 12 x 3 | geometric v5 (main) | 17 | 1.11 ± 0.042 | 20% (4/20, ±17) | 45% (9/20, ±20) |
| covariate_wt_on_cl | 12 x 3 | objective only | 20 | 1.14 ± 0.039 | 25% (5/20, ±18) | 35% (7/20, ±19) |
| covariate_wt_on_cl | 12 x 3 | rank only | 20 | 1.45 ± 0.15 | 35% (7/20, ±19) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | geometric v1 | 20 | 1.4 ± 0.13 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | geometric v2 | 20 | 1.4 ± 0.13 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | geometric v3 | 20 | 1.4 ± 0.13 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | geometric v4 | 20 | 1.4 ± 0.13 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | geometric v5 (main) | 20 | 1.4 ± 0.13 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | objective only | 20 | 1.4 ± 0.13 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 12 x 6 | rank only | 20 | 1.4 ± 0.13 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 3 | geometric v1 | 15 | 1.03 ± 0.017 | 15% (3/20, ±15) | 55% (11/20, ±20) |
| covariate_wt_on_cl | 24 x 3 | geometric v2 | 15 | 1 ± 0 | 10% (2/20, ±14) | 75% (15/20, ±18) |
| covariate_wt_on_cl | 24 x 3 | geometric v3 | 15 | 1.01 ± 0.01 | 10% (2/20, ±14) | 65% (13/20, ±19) |
| covariate_wt_on_cl | 24 x 3 | geometric v4 | 15 | 1.01 ± 0.01 | 10% (2/20, ±14) | 65% (13/20, ±19) |
| covariate_wt_on_cl | 24 x 3 | geometric v5 (main) | 15 | 1.03 ± 0.017 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| covariate_wt_on_cl | 24 x 3 | objective only | 20 | 1.13 ± 0.07 | 15% (3/20, ±15) | 65% (13/20, ±19) |
| covariate_wt_on_cl | 24 x 3 | rank only | 20 | 1.33 ± 0.08 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 24 x 6 | geometric v1 | 20 | 1.12 ± 0.063 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| covariate_wt_on_cl | 24 x 6 | geometric v2 | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| covariate_wt_on_cl | 24 x 6 | geometric v3 | 20 | 1.12 ± 0.063 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| covariate_wt_on_cl | 24 x 6 | geometric v4 | 20 | 1.12 ± 0.063 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| covariate_wt_on_cl | 24 x 6 | geometric v5 (main) | 20 | 1.12 ± 0.063 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| covariate_wt_on_cl | 24 x 6 | objective only | 20 | 1.12 ± 0.063 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| covariate_wt_on_cl | 24 x 6 | rank only | 20 | 1.32 ± 0.071 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | geometric v1 | 20 | 1.01 ± 0.012 | 25% (5/20, ±18) | 95% (19/20, ±11) |
| covariate_wt_on_cl | 48 x 6 | geometric v2 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| covariate_wt_on_cl | 48 x 6 | geometric v3 | 20 | 1.01 ± 0.012 | 25% (5/20, ±18) | 95% (19/20, ±11) |
| covariate_wt_on_cl | 48 x 6 | geometric v4 | 20 | 1.01 ± 0.012 | 25% (5/20, ±18) | 95% (19/20, ±11) |
| covariate_wt_on_cl | 48 x 6 | geometric v5 (main) | 20 | 1.01 ± 0.012 | 25% (5/20, ±18) | 95% (19/20, ±11) |
| covariate_wt_on_cl | 48 x 6 | objective only | 20 | 1.01 ± 0.012 | 25% (5/20, ±18) | 95% (19/20, ±11) |
| covariate_wt_on_cl | 48 x 6 | rank only | 20 | 1.26 ± 0.03 | 40% (8/20, ±20) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 3 | geometric v1 | 14 | 1.16 ± 0.12 | 5% (1/20, ±11) | 15% (3/20, ±15) |
| covariate_weak_effect | 12 x 3 | geometric v2 | 14 | 1.16 ± 0.12 | 5% (1/20, ±11) | 15% (3/20, ±15) |
| covariate_weak_effect | 12 x 3 | geometric v3 | 14 | 1.16 ± 0.12 | 5% (1/20, ±11) | 15% (3/20, ±15) |
| covariate_weak_effect | 12 x 3 | geometric v4 | 14 | 1.16 ± 0.12 | 5% (1/20, ±11) | 15% (3/20, ±15) |
| covariate_weak_effect | 12 x 3 | geometric v5 (main) | 14 | 1.16 ± 0.12 | 5% (1/20, ±11) | 15% (3/20, ±15) |
| covariate_weak_effect | 12 x 3 | objective only | 20 | 1.18 ± 0.087 | 10% (2/20, ±14) | 5% (1/20, ±11) |
| covariate_weak_effect | 12 x 3 | rank only | 20 | 1.2 ± 0.088 | 10% (2/20, ±14) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | geometric v1 | 20 | 1.17 ± 0.054 | 15% (3/20, ±15) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | geometric v2 | 20 | 1.17 ± 0.054 | 15% (3/20, ±15) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | geometric v3 | 20 | 1.17 ± 0.054 | 15% (3/20, ±15) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | geometric v4 | 20 | 1.17 ± 0.054 | 15% (3/20, ±15) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | geometric v5 (main) | 20 | 1.17 ± 0.054 | 15% (3/20, ±15) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | objective only | 20 | 1.17 ± 0.054 | 15% (3/20, ±15) | 0% (0/20, ±8) |
| covariate_weak_effect | 12 x 6 | rank only | 20 | 1.17 ± 0.054 | 15% (3/20, ±15) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 3 | geometric v1 | 14 | 1.04 ± 0.016 | 10% (2/20, ±14) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 3 | geometric v2 | 14 | 1.04 ± 0.016 | 10% (2/20, ±14) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 3 | geometric v3 | 14 | 1.04 ± 0.016 | 10% (2/20, ±14) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 3 | geometric v4 | 14 | 1.04 ± 0.016 | 10% (2/20, ±14) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 3 | geometric v5 (main) | 14 | 1.04 ± 0.016 | 10% (2/20, ±14) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 3 | objective only | 20 | 1.04 ± 0.012 | 20% (4/20, ±17) | 5% (1/20, ±11) |
| covariate_weak_effect | 24 x 3 | rank only | 20 | 1.05 ± 0.016 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | geometric v1 | 20 | 1.05 ± 0.02 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | geometric v2 | 20 | 1.05 ± 0.02 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | geometric v3 | 20 | 1.05 ± 0.02 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | geometric v4 | 20 | 1.05 ± 0.02 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | geometric v5 (main) | 20 | 1.05 ± 0.02 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | objective only | 20 | 1.05 ± 0.02 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| covariate_weak_effect | 24 x 6 | rank only | 20 | 1.05 ± 0.02 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | geometric v1 | 20 | 1.08 ± 0.014 | 35% (7/20, ±19) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | geometric v2 | 20 | 1.08 ± 0.014 | 35% (7/20, ±19) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | geometric v3 | 20 | 1.08 ± 0.014 | 35% (7/20, ±19) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | geometric v4 | 20 | 1.08 ± 0.014 | 35% (7/20, ±19) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | geometric v5 (main) | 20 | 1.08 ± 0.014 | 35% (7/20, ±19) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | objective only | 20 | 1.08 ± 0.014 | 35% (7/20, ±19) | 0% (0/20, ±8) |
| covariate_weak_effect | 48 x 6 | rank only | 20 | 1.08 ± 0.014 | 35% (7/20, ±19) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v1 | 11 | 1 ± 0 | 15% (3/20, ±15) | 55% (11/20, ±20) |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v2 | 11 | 1 ± 0 | 15% (3/20, ±15) | 55% (11/20, ±20) |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v3 | 11 | 1 ± 0 | 15% (3/20, ±15) | 55% (11/20, ±20) |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v4 | 11 | 1 ± 0 | 15% (3/20, ±15) | 55% (11/20, ±20) |
| recirculation_vs_peripheral_iv | 12 x 3 | geometric v5 (main) | 11 | 1 ± 0 | 15% (3/20, ±15) | 55% (11/20, ±20) |
| recirculation_vs_peripheral_iv | 12 x 3 | objective only | 20 | 1.03 ± 0.0071 | 50% (10/20, ±20) | 20% (4/20, ±17) |
| recirculation_vs_peripheral_iv | 12 x 3 | rank only | 20 | 1 ± 0 | 30% (6/20, ±19) | 100% (20/20, ±8) |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v1 | 13 | 1.01 ± 0.0024 | 45% (9/20, ±20) | 25% (5/20, ±18) |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v2 | 13 | 1.01 ± 0.0024 | 45% (9/20, ±20) | 25% (5/20, ±18) |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v3 | 13 | 1.01 ± 0.0024 | 45% (9/20, ±20) | 25% (5/20, ±18) |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v4 | 13 | 1.01 ± 0.0024 | 45% (9/20, ±20) | 25% (5/20, ±18) |
| recirculation_vs_peripheral_iv | 12 x 6 | geometric v5 (main) | 13 | 1.01 ± 0.0024 | 45% (9/20, ±20) | 25% (5/20, ±18) |
| recirculation_vs_peripheral_iv | 12 x 6 | objective only | 20 | 1.02 ± 0.0032 | 55% (11/20, ±20) | 0% (0/20, ±8) |
| recirculation_vs_peripheral_iv | 12 x 6 | rank only | 20 | 1.09 ± 0.014 | 65% (13/20, ±19) | 30% (6/20, ±19) |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v1 | 15 | 1 ± 0 | 30% (6/20, ±19) | 75% (15/20, ±18) |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v2 | 15 | 1 ± 0 | 30% (6/20, ±19) | 75% (15/20, ±18) |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v3 | 15 | 1 ± 0 | 30% (6/20, ±19) | 75% (15/20, ±18) |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v4 | 15 | 1 ± 0 | 30% (6/20, ±19) | 75% (15/20, ±18) |
| recirculation_vs_peripheral_iv | 24 x 3 | geometric v5 (main) | 15 | 1 ± 0 | 30% (6/20, ±19) | 75% (15/20, ±18) |
| recirculation_vs_peripheral_iv | 24 x 3 | objective only | 20 | 1.02 ± 0.0045 | 55% (11/20, ±20) | 20% (4/20, ±17) |
| recirculation_vs_peripheral_iv | 24 x 3 | rank only | 20 | 1 ± 0 | 45% (9/20, ±20) | 100% (20/20, ±8) |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v1 | 13 | 1.01 ± 0.0028 | 40% (8/20, ±20) | 20% (4/20, ±17) |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v2 | 13 | 1.01 ± 0.0028 | 40% (8/20, ±20) | 20% (4/20, ±17) |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v3 | 13 | 1.01 ± 0.0028 | 40% (8/20, ±20) | 20% (4/20, ±17) |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v4 | 13 | 1.01 ± 0.0028 | 40% (8/20, ±20) | 20% (4/20, ±17) |
| recirculation_vs_peripheral_iv | 24 x 6 | geometric v5 (main) | 13 | 1.01 ± 0.0028 | 40% (8/20, ±20) | 20% (4/20, ±17) |
| recirculation_vs_peripheral_iv | 24 x 6 | objective only | 20 | 1.02 ± 0.002 | 65% (13/20, ±19) | 10% (2/20, ±14) |
| recirculation_vs_peripheral_iv | 24 x 6 | rank only | 20 | 1.11 ± 0.0073 | 85% (17/20, ±15) | 5% (1/20, ±11) |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v1 | 19 | 1.01 ± 0.0024 | 80% (16/20, ±17) | 35% (7/20, ±19) |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v2 | 19 | 1.01 ± 0.0024 | 80% (16/20, ±17) | 35% (7/20, ±19) |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v3 | 19 | 1.01 ± 0.0024 | 80% (16/20, ±17) | 35% (7/20, ±19) |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v4 | 19 | 1.01 ± 0.0024 | 80% (16/20, ±17) | 35% (7/20, ±19) |
| recirculation_vs_peripheral_iv | 48 x 6 | geometric v5 (main) | 19 | 1.01 ± 0.0024 | 80% (16/20, ±17) | 35% (7/20, ±19) |
| recirculation_vs_peripheral_iv | 48 x 6 | objective only | 20 | 1.02 ± 0.0015 | 85% (17/20, ±15) | 5% (1/20, ±11) |
| recirculation_vs_peripheral_iv | 48 x 6 | rank only | 20 | 1.11 ± 0.0068 | 90% (18/20, ±14) | 5% (1/20, ±11) |
| recirculation_negative_1cmt | 12 x 3 | geometric v1 | 9 | 1 ± 0 | 0% (0/20, ±8) | 45% (9/20, ±20) |
| recirculation_negative_1cmt | 12 x 3 | geometric v2 | 9 | 1 ± 0 | 0% (0/20, ±8) | 45% (9/20, ±20) |
| recirculation_negative_1cmt | 12 x 3 | geometric v3 | 9 | 1 ± 0 | 0% (0/20, ±8) | 45% (9/20, ±20) |
| recirculation_negative_1cmt | 12 x 3 | geometric v4 | 9 | 1 ± 0 | 0% (0/20, ±8) | 45% (9/20, ±20) |
| recirculation_negative_1cmt | 12 x 3 | geometric v5 (main) | 9 | 1 ± 0 | 0% (0/20, ±8) | 45% (9/20, ±20) |
| recirculation_negative_1cmt | 12 x 3 | objective only | 19 | 1.21 ± 0.091 | 15% (3/20, ±15) | 30% (6/20, ±19) |
| recirculation_negative_1cmt | 12 x 3 | rank only | 20 | 1 ± 0 | 0% (0/20, ±8) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 12 x 6 | geometric v1 | 19 | 1 ± 0 | 5% (1/20, ±11) | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 12 x 6 | geometric v2 | 19 | 1 ± 0 | 5% (1/20, ±11) | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 12 x 6 | geometric v3 | 19 | 1 ± 0 | 5% (1/20, ±11) | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 12 x 6 | geometric v4 | 19 | 1 ± 0 | 5% (1/20, ±11) | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 12 x 6 | geometric v5 (main) | 19 | 1 ± 0 | 5% (1/20, ±11) | 95% (19/20, ±11) |
| recirculation_negative_1cmt | 12 x 6 | objective only | 20 | 1.04 ± 0.019 | 5% (1/20, ±11) | 30% (6/20, ±19) |
| recirculation_negative_1cmt | 12 x 6 | rank only | 20 | 1 ± 0 | 5% (1/20, ±11) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 24 x 3 | geometric v1 | 12 | 1 ± 0 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| recirculation_negative_1cmt | 24 x 3 | geometric v2 | 12 | 1 ± 0 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| recirculation_negative_1cmt | 24 x 3 | geometric v3 | 12 | 1 ± 0 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| recirculation_negative_1cmt | 24 x 3 | geometric v4 | 12 | 1 ± 0 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| recirculation_negative_1cmt | 24 x 3 | geometric v5 (main) | 12 | 1 ± 0 | 15% (3/20, ±15) | 60% (12/20, ±20) |
| recirculation_negative_1cmt | 24 x 3 | objective only | 19 | 1.13 ± 0.059 | 25% (5/20, ±18) | 20% (4/20, ±17) |
| recirculation_negative_1cmt | 24 x 3 | rank only | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | geometric v1 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | geometric v2 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 24 x 6 | objective only | 20 | 1.05 ± 0.015 | 25% (5/20, ±18) | 15% (3/20, ±15) |
| recirculation_negative_1cmt | 24 x 6 | rank only | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | geometric v1 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | geometric v2 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| recirculation_negative_1cmt | 48 x 6 | objective only | 20 | 1.02 ± 0.012 | 25% (5/20, ±18) | 20% (4/20, ±17) |
| recirculation_negative_1cmt | 48 x 6 | rank only | 20 | 1 ± 0 | 25% (5/20, ±18) | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 3 | geometric v1 | 20 | 1.05 ± 0.013 | 20% (4/20, ±17) | 45% (9/20, ±20) |
| iov_cl_lumped | 12 x 3 | geometric v2 | 20 | 1.05 ± 0.013 | 20% (4/20, ±17) | 45% (9/20, ±20) |
| iov_cl_lumped | 12 x 3 | geometric v3 | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 3 | geometric v4 | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 3 | geometric v5 (main) | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 3 | objective only | 20 | 1 ± 0 | 5% (1/20, ±11) | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 3 | rank only | 20 | 1.4 ± 0.16 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| iov_cl_lumped | 12 x 6 | geometric v1 | 20 | 1.01 ± 0.0049 | 15% (3/20, ±15) | 90% (18/20, ±14) |
| iov_cl_lumped | 12 x 6 | geometric v2 | 20 | 1.01 ± 0.0049 | 15% (3/20, ±15) | 90% (18/20, ±14) |
| iov_cl_lumped | 12 x 6 | geometric v3 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | geometric v4 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | objective only | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_lumped | 12 x 6 | rank only | 20 | 1.27 ± 0.037 | 30% (6/20, ±19) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 3 | geometric v1 | 20 | 1.01 ± 0.0076 | 15% (3/20, ±15) | 85% (17/20, ±15) |
| iov_cl_lumped | 24 x 3 | geometric v2 | 20 | 1.01 ± 0.0076 | 15% (3/20, ±15) | 85% (17/20, ±15) |
| iov_cl_lumped | 24 x 3 | geometric v3 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | geometric v4 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | geometric v5 (main) | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | objective only | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 3 | rank only | 20 | 1.23 ± 0.029 | 30% (6/20, ±19) | 0% (0/20, ±8) |
| iov_cl_lumped | 24 x 6 | geometric v1 | 20 | 1.01 ± 0.0041 | 10% (2/20, ±14) | 85% (17/20, ±15) |
| iov_cl_lumped | 24 x 6 | geometric v2 | 20 | 1.01 ± 0.0041 | 10% (2/20, ±14) | 85% (17/20, ±15) |
| iov_cl_lumped | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | objective only | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| iov_cl_lumped | 24 x 6 | rank only | 20 | 1.22 ± 0.026 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| iov_cl_lumped | 48 x 6 | geometric v1 | 20 | 1 ± 0.0023 | 20% (4/20, ±17) | 95% (19/20, ±11) |
| iov_cl_lumped | 48 x 6 | geometric v2 | 20 | 1 ± 0.0023 | 20% (4/20, ±17) | 95% (19/20, ±11) |
| iov_cl_lumped | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | objective only | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_lumped | 48 x 6 | rank only | 20 | 1.22 ± 0.016 | 40% (8/20, ±20) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 3 | geometric v1 | 20 | 1.1 ± 0.017 | 20% (4/20, ±17) | 25% (5/20, ±18) |
| iov_cl_occasion | 12 x 3 | geometric v2 | 20 | 1.1 ± 0.017 | 20% (4/20, ±17) | 25% (5/20, ±18) |
| iov_cl_occasion | 12 x 3 | geometric v3 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 3 | geometric v4 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 3 | geometric v5 (main) | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 3 | objective only | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 3 | rank only | 20 | 1.16 ± 0.016 | 25% (5/20, ±18) | 0% (0/20, ±8) |
| iov_cl_occasion | 12 x 6 | geometric v1 | 20 | 1.04 ± 0.013 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| iov_cl_occasion | 12 x 6 | geometric v2 | 20 | 1.04 ± 0.013 | 20% (4/20, ±17) | 70% (14/20, ±19) |
| iov_cl_occasion | 12 x 6 | geometric v3 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 6 | geometric v4 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 6 | objective only | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_occasion | 12 x 6 | rank only | 20 | 1.18 ± 0.019 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 3 | geometric v1 | 20 | 1.04 ± 0.012 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| iov_cl_occasion | 24 x 3 | geometric v2 | 20 | 1.04 ± 0.012 | 20% (4/20, ±17) | 65% (13/20, ±19) |
| iov_cl_occasion | 24 x 3 | geometric v3 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 3 | geometric v4 | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 3 | geometric v5 (main) | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 3 | objective only | 20 | 1 ± 0 | 20% (4/20, ±17) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 3 | rank only | 20 | 1.17 ± 0.016 | 30% (6/20, ±19) | 0% (0/20, ±8) |
| iov_cl_occasion | 24 x 6 | geometric v1 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 6 | geometric v2 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 6 | objective only | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 24 x 6 | rank only | 20 | 1.2 ± 0.016 | 40% (8/20, ±20) | 0% (0/20, ±8) |
| iov_cl_occasion | 48 x 6 | geometric v1 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 48 x 6 | geometric v2 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 48 x 6 | objective only | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iov_cl_occasion | 48 x 6 | rank only | 20 | 1.21 ± 0.013 | 45% (9/20, ±20) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 3 | geometric v1 | 20 | 1.03 ± 0.011 | 10% (2/20, ±14) | 35% (7/20, ±19) |
| iiv_vs_iov_sparse | 12 x 3 | geometric v2 | 20 | 1.02 ± 0.0082 | 10% (2/20, ±14) | 45% (9/20, ±20) |
| iiv_vs_iov_sparse | 12 x 3 | geometric v3 | 20 | 1.02 ± 0.01 | 10% (2/20, ±14) | 85% (17/20, ±15) |
| iiv_vs_iov_sparse | 12 x 3 | geometric v4 | 20 | 1.02 ± 0.01 | 10% (2/20, ±14) | 85% (17/20, ±15) |
| iiv_vs_iov_sparse | 12 x 3 | geometric v5 (main) | 20 | 1.02 ± 0.01 | 10% (2/20, ±14) | 80% (16/20, ±17) |
| iiv_vs_iov_sparse | 12 x 3 | objective only | 20 | 1.01 ± 0.0089 | 10% (2/20, ±14) | 90% (18/20, ±14) |
| iiv_vs_iov_sparse | 12 x 3 | rank only | 20 | 1.11 ± 0.027 | 10% (2/20, ±14) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | geometric v1 | 20 | 1.02 ± 0.0063 | 20% (4/20, ±17) | 45% (9/20, ±20) |
| iiv_vs_iov_sparse | 12 x 6 | geometric v2 | 20 | 1.02 ± 0.0063 | 20% (4/20, ±17) | 45% (9/20, ±20) |
| iiv_vs_iov_sparse | 12 x 6 | geometric v3 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | geometric v4 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | objective only | 20 | 1 ± 0 | 10% (2/20, ±14) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 12 x 6 | rank only | 20 | 1.2 ± 0.07 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | geometric v1 | 20 | 1.04 ± 0.0067 | 20% (4/20, ±17) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 24 x 3 | geometric v2 | 20 | 1.04 ± 0.0067 | 20% (4/20, ±17) | 5% (1/20, ±11) |
| iiv_vs_iov_sparse | 24 x 3 | geometric v3 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | geometric v4 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | geometric v5 (main) | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | objective only | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 3 | rank only | 20 | 1.05 ± 0.0068 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | geometric v1 | 20 | 1.02 ± 0.0062 | 15% (3/20, ±15) | 55% (11/20, ±20) |
| iiv_vs_iov_sparse | 24 x 6 | geometric v2 | 20 | 1.02 ± 0.0062 | 15% (3/20, ±15) | 55% (11/20, ±20) |
| iiv_vs_iov_sparse | 24 x 6 | geometric v3 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | geometric v4 | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | objective only | 20 | 1 ± 0 | 15% (3/20, ±15) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 24 x 6 | rank only | 20 | 1.06 ± 0.0089 | 20% (4/20, ±17) | 0% (0/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | geometric v1 | 20 | 1.01 ± 0.0041 | 35% (7/20, ±19) | 55% (11/20, ±20) |
| iiv_vs_iov_sparse | 48 x 6 | geometric v2 | 20 | 1.01 ± 0.0041 | 35% (7/20, ±19) | 55% (11/20, ±20) |
| iiv_vs_iov_sparse | 48 x 6 | geometric v3 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | geometric v4 | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | geometric v5 (main) | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | objective only | 20 | 1 ± 0 | 35% (7/20, ±19) | 100% (20/20, ±8) |
| iiv_vs_iov_sparse | 48 x 6 | rank only | 20 | 1.06 ± 0.0075 | 40% (8/20, ±20) | 0% (0/20, ±8) |
<!-- intended_use:end -->

## Established tools at commensurate points

The sixth amendment's external comparison (`just population-screening-external`, on demand),
reported only at shared semantic points and never as a parity claim. FeRx's exact one-node
Laplace objective (`laplace_exact_hessian_n1`, the harness of `validation/ferx/`) is evaluated
at every fitted candidate's own optimum on the campaign's own replicates and held to the
fixed-point gate's tolerance for a summed objective, with the pairwise margins the policy reads;
nlmixr2's FOCEI, a different estimator, refits every candidate from its starting values and the
likelihood-only rule on its objective is compared with the campaign's `objective_only/1` outcome
on the same replicate, every difference listed. A scenario the port cannot carry is excluded by
name: neither tool carries a transit-absorption kernel at this port, and the port writes neither
a censored record nor a covariate record. A candidate it cannot carry is refused by name, in the
denominator: a `generic_ode` component (the recirculation scenarios' candidates) and an
individual parameter that is not `fixed * exp(eta)` (the occasion effects). A replicate with such
a candidate is not compared with nlmixr2, since the rule over the rest would name a leader among
fewer candidates than the campaign compared.

<!-- external:start -->
External-comparison report at `ff456e06`, commensurate with the campaign at `396bb6c5` (**not this campaign**); the first 2 replicates at 48 x 6 of 14 scenarios (`absorption_truth_transit` excluded: neither FeRx nor nlmixr2 carries a transit-absorption kernel at this port, `blq_censored_1cmt` excluded: the port writes observed records only, so a censored record would be dropped from the external data while MANTRA scores it through the likelihood's tail, `covariate_wt_on_cl` excluded: the port writes no covariate record, so a weight effect cannot reach either tool, `covariate_weak_effect` excluded: the port writes no covariate record, so a weight effect cannot reach either tool). FeRx `ferx-core` at `4a9510fe`; nlmixr2 7.0.1, rxode2 5.1.6.

- **FeRx, the same objective at the same point:** 42 of 46 evaluated candidates within the fixed-point tolerance (|difference| <= 1e-06 + 1e-05 |value|; largest |difference| 2.47e+05); 18 unsupported by name, 0 evaluation errors; 2172 of 2208 conditional modes converged in FeRx; 24 of 26 candidate pairs with the same ahead-by-3.84 verdict (largest margin difference 2.47e+05).
- **nlmixr2 FOCEI, a different estimator:** 40 refits converged and 6 failed (a refit that returns its starting values, or whose objective is more than 100 nats from MANTRA's own optimum after nlmixr2's dropped constant, is failed, whatever its message); 14 of 28 replicates have every refit converged, and on those the likelihood-only rule on the campaign's units agrees with `objective_only/1` in 11 and names the same leading unit in 11. Converged refits' objectives are within 22 nats of MANTRA's after nlmixr2's dropped `0.5 n log(2 pi)`.

| Scenario | Replicate | Candidate | MANTRA `LaplaceContinuous` | FeRx `laplace_exact_hessian_n1` + normalization | Difference | Within tolerance |
|---|---:|---|---:|---:|---:|---|
| iv_truth_1cmt | 0 | disposition one_compartment | -110.55384 | -110.55384 | -2.2e-08 | yes |
| iv_truth_1cmt | 0 | disposition two_compartment | -111.12738 | -111.12738 | -7.1e-10 | yes |
| iv_truth_1cmt | 1 | disposition one_compartment | -112.57118 | -112.57118 | -3.5e-09 | yes |
| iv_truth_1cmt | 1 | disposition two_compartment | -112.61528 | -112.61528 | -7e-08 | yes |
| iv_truth_2cmt | 0 | disposition one_compartment | 310.7796 | 310.7796 | -5.8e-08 | yes |
| iv_truth_2cmt | 0 | disposition two_compartment | 195.51362 | 195.51362 | -1.4e-07 | yes |
| iv_truth_2cmt | 1 | disposition one_compartment | 321.19934 | 321.19934 | 1.7e-07 | yes |
| iv_truth_2cmt | 1 | disposition two_compartment | 195.93834 | 195.93834 | 3.3e-08 | yes |
| residual_truth_proportional | 0 | residual combined | -276.52447 | -276.52447 | 1e-08 | yes |
| residual_truth_proportional | 0 | residual proportional | -276.52447 | -276.52447 | -6.8e-09 | yes |
| residual_truth_proportional | 0 | residual additive | -30.890198 | -30.890198 | -1.6e-07 | yes |
| residual_truth_proportional | 1 | residual combined | -339.21789 | -338.65491 | 0.56 | **no** |
| residual_truth_proportional | 1 | residual proportional | -338.98216 | -338.64875 | 0.33 | **no** |
| residual_truth_proportional | 1 | residual additive | 4.9043124 | 4.9043124 | -5.6e-09 | yes |
| iiv_truth_no_ka | 0 | iiv iiv_all | -91.157991 | -91.157972 | 1.8e-05 | yes |
| iiv_truth_no_ka | 0 | iiv no_iiv_ka | -88.811779 | -88.811779 | -1.1e-08 | yes |
| iiv_truth_no_ka | 1 | iiv iiv_all | -119.31794 | -119.31794 | -5.8e-10 | yes |
| iiv_truth_no_ka | 1 | iiv no_iiv_ka | -118.05666 | -118.05666 | 4.3e-09 | yes |
| tiny_peripheral_sparse | 0 | disposition one_compartment | -98.666028 | -98.666028 | 1e-07 | yes |
| tiny_peripheral_sparse | 0 | disposition two_compartment | -100.37341 | -100.37341 | 3.6e-08 | yes |
| tiny_peripheral_sparse | 1 | disposition one_compartment | -83.569257 | -83.569257 | -2.2e-07 | yes |
| tiny_peripheral_sparse | 1 | disposition two_compartment | -83.569257 | -83.569257 | -4e-07 | yes |
| negative_3cmt_on_1cmt | 0 | disposition one_compartment | -106.47814 | -106.47814 | -2.2e-08 | yes |
| negative_3cmt_on_1cmt | 0 | disposition two_compartment | -108.19395 | -108.19395 | -6.9e-09 | yes |
| negative_3cmt_on_1cmt | 0 | disposition three_compartment | -108.19395 | -108.19395 | -1.2e-08 | yes |
| negative_3cmt_on_1cmt | 1 | disposition one_compartment | -71.207554 | -71.207554 | 7.1e-10 | yes |
| negative_3cmt_on_1cmt | 1 | disposition two_compartment | -71.207553 | -71.207554 | -4e-07 | yes |
| negative_3cmt_on_1cmt | 1 | disposition three_compartment | -71.207554 | 246751.42 | 2.5e+05 | **no** |
| weak_iiv_ka_near_boundary | 0 | iiv iiv_all | -127.77473 | -127.7204 | 0.054 | **no** |
| weak_iiv_ka_near_boundary | 0 | iiv no_iiv_ka | -127.73288 | -127.73288 | 8.3e-12 | yes |
| weak_iiv_ka_near_boundary | 1 | iiv iiv_all | -131.99592 | -131.99573 | 0.00019 | yes |
| weak_iiv_ka_near_boundary | 1 | iiv no_iiv_ka | -129.83812 | -129.83812 | -2.6e-08 | yes |
| iiv_v_vs_proportional_sparse | 0 | iiv iiv_all | -325.14758 | -325.14758 | -4.3e-09 | yes |
| iiv_v_vs_proportional_sparse | 0 | iiv no_iiv_v | -310.27329 | -310.27329 | -2.8e-07 | yes |
| iiv_v_vs_proportional_sparse | 1 | iiv iiv_all | -256.82368 | -256.82368 | -3.9e-07 | yes |
| iiv_v_vs_proportional_sparse | 1 | iiv no_iiv_v | -240.64208 | -240.64208 | -4.3e-11 | yes |
| deep_peripheral_extrapolation | 0 | disposition one_compartment | -99.250475 | -99.250475 | -8.6e-10 | yes |
| deep_peripheral_extrapolation | 0 | disposition two_compartment | -100.5869 | -100.5869 | -6.1e-09 | yes |
| deep_peripheral_extrapolation | 1 | disposition one_compartment | -108.7666 | -108.7666 | -1e-09 | yes |
| deep_peripheral_extrapolation | 1 | disposition two_compartment | -108.7666 | -108.7666 | -1.1e-07 | yes |
| recirculation_vs_peripheral_iv | 0 | disposition one_compartment, recirculation no_loop | 298.27584 | — | component generic_ode | — |
| recirculation_vs_peripheral_iv | 0 | disposition one_compartment, recirculation linear_loop | 205.92809 | — | component generic_ode | — |
| recirculation_vs_peripheral_iv | 0 | disposition two_compartment, recirculation no_loop | 197.57382 | — | component generic_ode | — |
| recirculation_vs_peripheral_iv | 1 | disposition one_compartment, recirculation no_loop | 324.64351 | — | component generic_ode | — |
| recirculation_vs_peripheral_iv | 1 | disposition one_compartment, recirculation linear_loop | 198.93927 | — | component generic_ode | — |
| recirculation_vs_peripheral_iv | 1 | disposition two_compartment, recirculation no_loop | 193.67539 | — | component generic_ode | — |
| recirculation_negative_1cmt | 0 | disposition one_compartment, recirculation no_loop | -88.028047 | — | component generic_ode | — |
| recirculation_negative_1cmt | 0 | disposition one_compartment, recirculation linear_loop | -88.028091 | — | component generic_ode | — |
| recirculation_negative_1cmt | 0 | disposition two_compartment, recirculation no_loop | -58.468756 | — | component generic_ode | — |
| recirculation_negative_1cmt | 1 | disposition one_compartment, recirculation no_loop | -109.64086 | — | component generic_ode | — |
| recirculation_negative_1cmt | 1 | disposition one_compartment, recirculation linear_loop | -110.46082 | — | component generic_ode | — |
| recirculation_negative_1cmt | 1 | disposition two_compartment, recirculation no_loop | -110.08283 | — | component generic_ode | — |
| iov_cl_lumped | 0 | iov no_iov | -13.13758 | -13.13758 | -4e-10 | yes |
| iov_cl_lumped | 0 | iov cl_lumped_iov | -313.92696 | — | individual CL_i is not fixed * exp(eta) | — |
| iov_cl_lumped | 1 | iov no_iov | 21.058174 | 21.058174 | 3.3e-09 | yes |
| iov_cl_lumped | 1 | iov cl_lumped_iov | -333.79954 | — | individual CL_i is not fixed * exp(eta) | — |
| iov_cl_occasion | 0 | iov no_iov | 134.35694 | 134.35694 | 1.3e-09 | yes |
| iov_cl_occasion | 0 | iov cl_occasion_kappa | -289.93282 | — | individual CL_i is not fixed * exp(eta) | — |
| iov_cl_occasion | 1 | iov no_iov | -21.425888 | -21.425888 | -1e-09 | yes |
| iov_cl_occasion | 1 | iov cl_occasion_kappa | -326.24606 | — | individual CL_i is not fixed * exp(eta) | — |
| iiv_vs_iov_sparse | 0 | iov no_iov | -402.43629 | -402.43629 | 7.6e-10 | yes |
| iiv_vs_iov_sparse | 0 | iov cl_lumped_iov | -503.95851 | — | individual CL_i is not fixed * exp(eta) | — |
| iiv_vs_iov_sparse | 1 | iov no_iov | -253.22762 | -253.22762 | -1e-07 | yes |
| iiv_vs_iov_sparse | 1 | iov cl_lumped_iov | -390.6236 | — | individual CL_i is not fixed * exp(eta) | — |

FeRx outside the tolerance, diagnosed:

| Scenario | Replicate | Candidate | Difference | FeRx modes converged | Subjects scored differently at MANTRA's modes | Of those, smallest residual variance below FeRx's floor | Largest Q/V (1/h) |
|---|---:|---|---:|---:|---:|---:|---:|
| residual_truth_proportional | 1 | residual combined | 0.563 | 48/48 | 2/48 | 2 | — |
| residual_truth_proportional | 1 | residual proportional | 0.333 | 48/48 | 2/48 | 2 | — |
| negative_3cmt_on_1cmt | 1 | disposition three_compartment | 2.47e+05 | 48/48 | 48/48 | 0 | 5.28e+05 |
| weak_iiv_ka_near_boundary | 0 | iiv iiv_all | 0.0543 | 26/48 | 0/48 | 0 | — |

nlmixr2 replicates not comparable (a refit failed, or a candidate the port refuses by name never reached nlmixr2):

| Scenario | Replicate | Failed or unported candidates |
|---|---:|---|
| residual_truth_proportional | 0 | {'residual': 'proportional'}: returned its starting values |
| residual_truth_proportional | 1 | {'residual': 'proportional'}: objective -3580 nats from MANTRA's optimum: not the same likelihood fitted |
| iiv_v_vs_proportional_sparse | 0 | {'iiv': 'iiv_all'}: returned its starting values; {'iiv': 'no_iiv_v'}: objective -3788 nats from MANTRA's optimum: not the same likelihood fitted |
| iiv_v_vs_proportional_sparse | 1 | {'iiv': 'iiv_all'}: objective -1136 nats from MANTRA's optimum: not the same likelihood fitted; {'iiv': 'no_iiv_v'}: objective -2048 nats from MANTRA's optimum: not the same likelihood fitted |
| recirculation_vs_peripheral_iv | 0 | {'disposition': 'one_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode); {'disposition': 'one_compartment', 'recirculation': 'linear_loop'}: unsupported by name (component generic_ode); {'disposition': 'two_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode) |
| recirculation_vs_peripheral_iv | 1 | {'disposition': 'one_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode); {'disposition': 'one_compartment', 'recirculation': 'linear_loop'}: unsupported by name (component generic_ode); {'disposition': 'two_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode) |
| recirculation_negative_1cmt | 0 | {'disposition': 'one_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode); {'disposition': 'one_compartment', 'recirculation': 'linear_loop'}: unsupported by name (component generic_ode); {'disposition': 'two_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode) |
| recirculation_negative_1cmt | 1 | {'disposition': 'one_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode); {'disposition': 'one_compartment', 'recirculation': 'linear_loop'}: unsupported by name (component generic_ode); {'disposition': 'two_compartment', 'recirculation': 'no_loop'}: unsupported by name (component generic_ode) |
| iov_cl_lumped | 0 | {'iov': 'cl_lumped_iov'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |
| iov_cl_lumped | 1 | {'iov': 'cl_lumped_iov'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |
| iov_cl_occasion | 0 | {'iov': 'cl_occasion_kappa'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |
| iov_cl_occasion | 1 | {'iov': 'cl_occasion_kappa'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |
| iiv_vs_iov_sparse | 0 | {'iov': 'cl_lumped_iov'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |
| iiv_vs_iov_sparse | 1 | {'iov': 'cl_lumped_iov'}: unsupported by name (individual CL_i is not fixed * exp(eta)) |

nlmixr2 differences:

| Scenario | Replicate | Campaign objective-only | nlmixr2 likelihood-only |
|---|---:|---|---|
| iiv_truth_no_ka | 1 | plausible_alternatives (cand:9406d77267aeaf23) | plausible_alternatives (cand:a6d3ff53591ae974) |
| negative_3cmt_on_1cmt | 0 | plausible_alternatives (cand:6a2127b87fae4349) | plausible_alternatives (cand:30229b4131de6435) |
| negative_3cmt_on_1cmt | 1 | geometrically_indeterminate (—) | plausible_alternatives (cand:5e29a03c6fa42555) |
<!-- external:end -->

Reading it:

- **Where both tools compute the same quantity, they agree, and every disagreement has a named
  cause.** FeRx's objective is within the fixed-point tolerance at 42 of the 46 fitted candidates
  it can evaluate (18 more refused by name), and the ahead-by-the-margin verdict is the same on 24
  of the 26 pairs. The six no-IOV candidates of the occasion scenarios are all within it. The four
  outside it are the seventh run's four, at the same replicates:
  - **FeRx's variance floor** (the proportional and combined candidates of one residual
    replicate). Two subjects score differently at MANTRA's modes, and each one's smallest
    residual variance is below `1e-12`, where FeRx floors the variance (the floor
    `validation/ferx/README.md` already records). MANTRA evaluates the likelihood as declared.
  - **FeRx's own mode search** (the full-IIV candidate of one weak-Ka replicate): FeRx's
    conditional modes converge in 26 of 48 subjects.
  - **A fast exchange FeRx's kernel does not resolve** (the three-compartment candidate of one
    negative-challenge replicate, its second exchange rate `5e5` per hour): every subject differs.
    MANTRA's three-compartment decomposition at such rates is held to a 60-digit reference and
    to the exact infinite-exchange limit (`validation/mammillary/README.md`). The first run of
    this comparison found the same disagreement at `Q2 = 1.8e8` and traced it to MANTRA's kernel
    then: the fit had walked into the old cubic closed form's error, 1.29 nats below the true
    objective. That is the defect the seventh campaign corrected.
- **nlmixr2's FOCEI, a different estimator, ranks the same candidates the same way wherever it
  fitted the same likelihood.** It fails all six proportional-only refits: two return their
  starting values with a normal exit, and four sit 1100 to 3800 nats below MANTRA's optimum after
  its dropped constant, where every other refit is within 22 nats. The four replicates holding
  one are reported, not compared, and so are the ten recirculation and occasion replicates whose
  candidates did not all reach nlmixr2. On the other 14 the likelihood-only rule on the campaign's
  units agrees with `objective_only/1` in 11. Two of the other three are a leader swap within
  the margin over the same retained set (the IIV scenario, and the negative challenge whose three
  candidates FOCEI puts within 0.06 nats). In the last, every candidate sits at the same
  objective in both tools, and `objective_only/1` is indeterminate because one of its gates holds
  the two-compartment fit out, which the external rule has no counterpart for.
- **What this does not test.** Neither tool has a screening layer. The candidates were ported to
  each tool's model language by `validation/scripts/screening_external_comparison.py`, the
  transit, censored and covariate scenarios excluded and the generic-ODE and occasion candidates
  refused, and only the likelihood-only rule can be applied to their output.
  The comparison checks the objective the screening reads and how a different estimator orders
  the same candidates. It cannot reproduce a screening decision.

<!-- evidence-tier: full -->
