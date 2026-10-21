# Population-aware model screening (issue #50)

`mantra screen-models MODEL EVENTS --request REQUEST [--dry-run] [--resume DIR] [--output F]
[--bundle DIR]` enumerates a bounded compositional space of candidate model packages from a base
package, evaluates every candidate through named evidence stages, and decides by a versioned
policy whose inputs, thresholds and calculations are all in the report. It is a research
fixture: every report says `maturity: research_fixture`, and nothing in it is a calibrated
operating characteristic until the Tier-8 campaign of `validation/population_screening/` meets
its predeclared targets.

| artifact | schema |
|---|---|
| request | `mantra.screening-request/v1alpha1` |
| mechanism catalog | `mantra.screening-catalog/v1alpha1` (shipped, `crates/mantra-screening/catalog/v1.json`) |
| candidate graph (dry run) | `mantra.screening-candidate-graph/v1alpha1` |
| report | `mantra.screening-report/v1alpha1` |

The library entry points are `mantra_screening::dry_run` and `mantra_screening::screen`; the CLI
runs them and the R function `mantra_screen_models()` runs the CLI's own command in process
(issue #43). Four artifacts stay separate: the model package (and the compiled plan every
candidate runs through), the data binding (the canonical event document, pinned by fingerprint),
the screening request (an analysis request, hashed without its `runtime` reference) and the
runtime policy (the command's `--threads`, `--numerical-mode` and solver flags, never part of the
request's identity).

## The model space

A request declares **proposals** on eight axes in a fixed enumeration order: `administration`,
`input_absorption`, `disposition`, `elimination`, `recirculation`, `residual`, `iiv` and `iov`.
Each proposal names a mechanism of the shipped catalog on its axis, its rationale, whether it was
prespecified, and how it is built: `base` (the base package unchanged on that axis), a list of
typed authoring operations (`docs/model-authoring.md`; `json_patch` is refused by name) or a
model composition with its child packages inline (`docs/model-composition.md`, at most one per
candidate, on the disposition axis). The catalog states, as data, which operations a mechanism
may use and which mechanisms the grammar makes incompatible (a Michaelis-Menten kernel has no
peripheral compartment; a depot takes an extravascular dose); a proposal may add its own
`requires`/`excludes` constraints and the data support it needs (a route, a subject count,
observed records per subject, an endpoint, a covariate, no censored record). The v1 catalog lists
no recirculation mechanism (the grammar has no such kernel) and no IOV mechanism: an IOV proposal
loads, and every candidate carrying one is `unsupported` by name, in the denominators.

Candidates are the Cartesian product of the axes, enumerated with the last axis fastest. Each
tuple is checked against the constraints (a violation is an `infeasible` candidate, nothing is
materialized), then built by applying the chosen proposals' operations in axis order to the base
package under the authoring layer's load gate, hashed (`ModelPackage::semantic_hash`) and
compiled. Candidates are deduplicated by semantic hash with every derivation kept, so the ledger
shows which tuples reached the same package. A no-op transform and an operation the authoring
layer refuses are candidate outcomes too. The candidate id is `cand:` and the first sixteen hex
digits of the semantic hash. `--dry-run` writes this graph with its counts and a resource
estimate (fits on the full data, held-out refits, multistart refits, information evaluations)
and fits nothing. A `bounded` search plan refuses a space larger than `max_candidates`; its
`beam` keeps the first `beam` feasible candidates in canonical order and lists the rest as
`not_run: beam_pruned` (a truncation, never an evidence-driven search).

## The evidence stages

The report numbers the stages as the issue does; they execute per candidate in the order a fit
allows, and every record names its evaluation point.

1. **Feasibility** (`stages.feasibility`): record counts by state (observed, censored, aggregate,
   excluded, missing, doses), the dose shapes admitted by the compiled route table (the same
   table and shapes the kernels use), the random-effect levels declared, compilation notices,
   and each declared data-support check. An occasion, period, group or lumped-IOV declaration, a
   population mixture or a residual-effect binding is `unsupported` by name; a dose the table
   does not admit or an unmet data requirement is `failed`.
2. **Local geometry** (`stages.local_geometry`): the individual-law expected Fisher information
   at the zero random effect of the initial plan (`individual_expected_fim_at_eta_zero`,
   declared `level: individual`, never called population information) and the request's pre-fit
   identifiability assessment (issue #61).
3. **Population geometry** (`stages.population_geometry`, at `fitted`, optionally also at
   `initial`): the post-fit identifiability assessment of the request's expected-information
   operator (its state is the policy's rank gate) and the geometry report with its weak-direction
   and profile probes (issues #48 and #47). An observed-Hessian kind keeps its own name. The
   embedded geometry report's copy of the runtime policy has its thread and lane counts cleared,
   so the screening report is byte-identical across thread counts.
4. **Objective, uncertainty and predictive evidence** (`stages.objective`): the fit under the
   request's named objective (`LaplaceContinuous`, or `AdaptiveGaussHermiteContinuous` with its
   node count) and optimizer, with its convergence, boundary diagnostics and conditional-Hessian
   audit (issue #271); the uncertainty report's qualification and metric spectrum (issue #106);
   what the project comparison reads of the fit (estimates, spectrum, audit, subject terms;
   issue #290), unchanged; and two predictive protocols under their own names:
   `held_out_leave_subjects_out` (K folds assigned by a keyed draw over the sorted subject ids;
   each fold's training refit from the candidate's initial values, and the held-out fold's
   marginal objective under it) and `in_sample_npde` (the NPDE of the population diagnostics at
   the fitted point, labeled in-sample, never held-out). Fold assignment depends on the request
   hash and the seed, not on enumeration order or thread scheduling.
5. **Stability** (`stages.stability` per candidate, `stability` arms per screening): the
   multistart refits from perturbed starts (uniform within `chart_radius` in the free
   fixed-effect chart, keyed per candidate and start), the refit on the thinned schedule (every
   `keep_every`-th observation of each subject from a keyed offset), and the arms: one per
   multistart start, one per subject fold (the training fits' objectives), one per residual
   stratum, one per proposal left out, one for the thinning. Each arm re-decides the main
   policy on a ledger that differs from the main one in exactly the declared way, and records
   every classification transition, whether the leader moved, whether the retained set
   changed and whether the main decision's leading unit is in the arm at all
   (`leader_in_arm`). A multistart arm replaces a candidate's fit by a perturbed start only
   where that start converged: a start that did not converge within the budget, failed or was
   not run is no evidence of another optimum, and the candidate keeps the main fit's values
   (`multistart_arm_value`). No arm removes a candidate from the universe.
6. **Policy** (`decisions`): see below.

The **comparison** (`comparison`) is the project comparison's body (`docs/project-contract.md`
§14) over the fitted candidates with the policy's reference first: the seven checks as the values
they compared, the ranking and uncertainty verdicts, every compared result and the per-subject
differences. The likelihood-treatment check compares treatment *classes*, so a proportional and a
combined residual error rank as two models under one treatment. Under `--record-run` the project
computes the same comparison over the recorded attempts with its own loader.

The **separation** (`separations`, one per pair of fitted candidates) is the local Fisher-Rao
quadratic separation of two predicted laws: the sum over observed records of
`(mu_A - mu_B)^2 / Var(y | mu)`, each candidate's prediction at the zero random effect of its
fitted plan and the variance under the declared candidate's residual model, computed under each
law and reported as both with their minimum. It is a quadratic form in the observation-mean chart
of the named built-in normal law, not a distance (no path) and not a population information (the
random effects are held at zero). A pair with a law outside the built-in normal family is
`unsupported` by name.

## The policy

`population_screening_policy/1` is a pure function of the frozen ledger and the request's
thresholds (`objective_margin` in objective units, `separation_threshold` in the separation's own
units; neither is defaulted), recomputable from the report alone (`mantra_screening::decide` on
`decisions.ledger`, `decide_all` on the report). Every gate, margin and separation it used is in
the decision.

- **Gates**, per candidate: compiles; feasible; fitted; converged and not stopped at the noise
  floor; no flagged conditional-Hessian block; no stopped-short block evaluation; uncertainty
  qualified; metric outcome qualifies (positive definite, no ridge); commensurate with the
  reference on the ranking-gated checks; the named expected-information operator has full
  numerical rank at the fitted point (`locally_identified_at_tested_points`).
- **Units**: a predeclared equivalence class is one unit (its passing members' best objective;
  its separation from an outsider the minimum over its members); every other candidate is its
  own unit.
- **Leader**: the passing unit with the lowest objective (ties on the id). A unit is *ahead* of
  another when its objective is lower by at least the margin, *separated* when the pair's
  minimum separation is at least the threshold.
- `preferred`: the leader is ahead of and separated from every other passing unit, no
  indeterminacy reason applies, and every stability arm that holds the leading unit keeps its
  leader, its retained set and its outcome. An arm built without the leading unit (the
  leave-one-proposal-out arm for a proposal the leader carries) cannot test whether the
  preference holds: it is reported in `stability` and named in the rationale, never counted as
  a transition. `plausible_alternative`: a passing unit within the margin or the threshold of the
  leader. `not_retained`: a passing unit behind by the margin and separated. `gated`: a fitted
  candidate failing a gate. A gated candidate *within the margin* of the leader makes the
  decision `geometrically_indeterminate` with the reason of its gate (`rank_deficient_information`,
  `uncertainty_unqualified`, `fit_not_converged`, `no_commensurate_pair`); one behind the leader
  by the margin does not block. Other typed reasons: `no_candidate_passed_gates`,
  `separation_unsupported`, `separation_below_threshold_everywhere` (nothing ahead and nothing
  separated: the data do not distinguish the laws) and `stability_transition`.
- A candidate whose fit failed is `not_evaluated`: it is in the denominators and the failures,
  and "not selected" is never evidence that its mechanism is absent.

Two baselines are decided beside the main policy and reported with it: `objective_only/1`
(the gates short of the rank gate, and the margin; no geometry) and `condition_eigenvalue_only/1`
(the rank gate alone: exactly one passing unit is preferred, several are plausible alternatives
with no leader, none is indeterminate). The campaign compares the three.

## Failures and denominators

Every failure is a `FailureRecord` naming the candidate, the stage, the objective or operator,
a stable code (`fit_error`, `route_not_admitted`, `data_support_unmet`, `held_out_fold_failed`,
`npde_failed`, `local_information_failed`, ...), the class (`data_generation`,
`compile_rejection`, `initialization`, `conditional_mode_or_objective_evaluation`,
`optimization_nonconvergence`, `boundary_identifiability`, `uncertainty_estimation`,
`predictive_simulation`, `policy_eligibility`), the fallback attempted and whether a partial
quantity remains usable. `denominators` count the planned tuples, the infeasible, unmaterialized
and non-compiling ones, the compiled, feasible, unsupported, beam-pruned, fitted, converged,
uncertainty-qualified and predictive-complete candidates, and the failures by class.

## Checkpoints and determinism

`--resume DIR` writes each completed candidate's evaluation whole under `DIR/<request hash>/`
(temporary file, sync, rename) and reads it back on a later run with the same request, so an
interrupted run evaluates no completed candidate twice; `--stop-after-candidates N` evaluates the
first `N` in canonical order, checkpoints them and stops with an error naming the count. What was
reused is written beside the checkpoints and said on stderr, never in the report: a resumed report
is byte-identical to a fresh one. Candidates and separations run on the execution layer's
candidate axis in canonical order; a strict-mode report is byte-identical across thread counts and
carries no thread count (the bundle's `runtime-policy.json` does); a relaxed run names its mode in
`provenance.numerical_mode`.

## Bundles and projects

`--bundle DIR` writes a verified run bundle (`command: screen-models`) with `screening.json`
(`screening_report`), `screening-request.json` (`screening_request`, which enters a project
analysis's fingerprint), `candidate-graph.json`, `catalog.json` and, per candidate,
`candidates/<id>.model.json`, `.fitted.model.json`, `.fit.json` and `.diagnostics.json`. Under
`--record-run PROJECT --attempt ID` (the hidden flags a project submission injects) the bundle is
published as the attempt's run record and, in addition, every fitted candidate is registered as a
model revision `transformed_from` the base revision by its typed operations, a `fit` analysis
over the screening's view, a run record of its fit and a completed attempt
(`screen-<candidate hash>-<date>-<time>-<hex>`); the project's comparison over those attempts and
a decision from the main policy's outcome are recorded (a preferred equivalence class, plausible
alternatives or an indeterminate result record an `indeterminate` project decision whose
rationale names the screening's outcome and reasons, since a project decision selects one
attempt).

## Limits

Single-level (subject-level) random effects only; occasion, group and lumped-IOV candidates are
named `unsupported`. The separation is defined for the five built-in normal residual kinds. The
multistart perturbs the free fixed effects only. The policy's thresholds are the request's, in
the units stated above; no repository-wide tolerance is assumed, and no claim of
NONMEM/FOCEI compatibility, of a universal geometric information criterion or of global
identifiability is made.
