# Code harmonization survey (G3)

Issue #339 surveys which crate or module owns each cross-cutting contract, where other code
re-expresses that contract, and whether each repetition is meant to be there. Its scope is the whole
repository's code and contracts. The optimizer × model-support matrix belongs to #308, and the
findings that concern it are linked there rather than repeated here.

Harmonizing code does not mean having fewer copies of an algorithm. Production and reference
paths may share types, fixtures and wire contracts, but never the algorithm being checked. A
specialized path stays when its mathematics or its cost needs it. "Fewer lines" is never offered
here as evidence that anything is correct.

## Evidence boundary

- **Census.** `validation/scripts/code_harmonization_census.py` reads the source.
  [`classification.json`](../validation/code_harmonization/classification.json) holds the
  hand-written classification. [`inventory.json`](../validation/code_harmonization/reports/inventory.json)
  is the census output, stamped with the revision it read. The tables below render from those two
  files (`render_code_harmonization.py`, run by `just check-renders`), so this page cannot state
  something the files do not.
- **Inventory revision.** The routing matrix names the revision the inventory was read at. The
  baseline census read `9f979c4d`, a clean tree, which is `3484a9e1` plus the census itself. A rerun
  after the children land replaces the inventory and keeps the baseline under its revision's name.
- **Covered.** Every workspace crate's `src`, minus test modules and `#[cfg(test)]` items. The CLI
  command inventory, through `command_spec`. Schemas, through `mantra schema` and the committed
  `schemas/`. The validation index. The optimizer, approximation, objective and latent-structure
  catalogs.
- **Not covered, and why.**
  - `adapters/pharmpy` and `bindings/r` are inspected only through the generators and gates that
    tie them to the workspace (`adapter-check`, `generate-commands.R --check`, `r-cli-parity`).
    Their own code lives in other repositories.
  - `publication/` is not code.
  - `crates/support` is shared test source, not a crate.
- **Fan-out method.** Change fan-out counts the files touched by the commits whose message names
  the issue. Commits that do not name their issue are missed. For example, most of #304's
  commits name a workstream, not the issue, so #304 is not in the fan-out table.

## The six questions, answered

1. **One owner per stable contract.** The ownership table names one owner per family. Each place
   another crate re-expresses a contract is a finding. The main ones:
   - objective names (F01, F02);
   - fit and stage-result reading (F04);
   - the conditional-Hessian audit rule (F07);
   - numerical primitives (F13 to F16).
2. **Mechanical, independent or accidental.**
   - Mechanical orchestration: the structured fitters' result tails (F05) and the CLI's objective
     lists (F03).
   - Intentional independent algorithms: the reference oracles, each objective's own algorithm, and
     the per-structure fitters' mathematics (intentional-duplication register).
   - Accidental semantic duplication: the payload readers (F04) and the audit rule (F07).
3. **Hand-maintained lists that a new member must reach.**
   - A new objective: the CLI flag lists, the `population_objective_of` else-chain, `ObjectiveSupport`
     and the objective-name builders (F02, F03).
   - A new stage payload: three refusal tables and the readers that bypass them (F04).
   - A new latent structure: four result tails (F05) and wildcard routing (F09).
   - A new record state: seven wildcard arms (F09).
   - A new command: `FREM_COMMANDS`, `MODEL_EVENT_COMMANDS` and the TUI command table (F12).
4. **What can drift without a failure.**
   - Before this survey: every item in question 3, the docs catalog tables, the validation scripts'
     optimizer lists, the TUI's lenient `FitResult` mirror, the run-bundle schema held by two
     constants (F17), and the repo map.
   - After it: `just check` runs the census `--check`, which fails on each of these. The children add
     tests for the rest.
5. **Abstractions in the wrong place.**
   - The audit rule lives in `mantra-fit` but is needed in `mantra-information`, so it moves down to
     `mantra-engine` (F07).
   - Numerical primitives sit in the crate that first needed them (F14, F16).
   - The TUI mirrors `FitResult` instead of reading it (F04).
   - `mantra_model::AnalysisRequest` was never used (F19).
   - No abstraction was found to be too broad. Following #166's precedent, no new framework or
     context object is proposed: every boundary below moves an existing proven owner.
6. **What cuts G3 fan-out without weakening auditability.**
   - One fit-or-stage document reader (#344). The stochastic, importance and sampling stages of
     #54 and #304 each added a refusal arm in three places.
   - Objective identity in one place (#343).
   - The structured result tail (#345). New hierarchies (#308) multiply it otherwise.
   - Exhaustive routing with a gate (#347).

   None of these renames an objective, merges an estimand or changes a result's meaning.

## Ownership

<!-- ownership:start -->
| Contract family | Defining owner | Serialization | Validation | Consumer crates (census) | Known mirrors | Drift gate | Intentional duplication |
|---|---|---|---|---|---|---|---|
| Core types and wire identity | mantra-types (ids, units, status, execution policy, errors); mantra-model (canonical hashing: ModelPackage::semantic_hash, scientific_model_semantic_hash; migrations v1alpha1-4 -> v1alpha5) | each type's crate through serde + schemars; `mantra schema` writes schemas/*.json | schema_cli.rs (committed schemas byte for byte), just schemas-check, semantic_hash_golden | authoring, benchmark, causal-er, cli, data, design, engine, exec, explore, fit, frem, geometry, identifiability, information, interop, manifolds, model, project, reference, screening, tui, types | schema identifiers as string constants: one per identifier except mantra.run-bundle/v1alpha1 (F17) | schema_cli.rs byte test; semantic_hash_golden; census --check on duplicate schema constants | none intentional |
| Typed data and record states | mantra-data (EventDocument, DataBindingProfile, binding, replication); mantra-engine::PredictionRecordState (Observed, Censored, Aggregate, Missing, Excluded) | mantra-data (events/binding documents); mantra-engine (prediction records) | mantra-data tests; information dispatch_and_refusals; validation/error-handling, validation/events | benchmark, causal-er, cli, data, engine, fit, identifiability, information, model, plot, predictive-check, reference, screening, tui, types | PredictionRecordState wildcard arms in engine and predictive-check (F09); mantra-model's vestigial package-level DataBindingProfile, never populated in 450 committed model files (F18) | census --check (no unreasoned wildcard over PredictionRecordState); artifact lineage test | mantra-model's DataBindingProfile is a grammar field of v1alpha5, kept until the next grammar version (F18) |
| Model grammar and compiled plan | mantra-model (v1alpha5 grammar, compiler, ExecutableModelPlan, held parameters, parameter relations, prior factors); mantra-authoring (operation vocabulary) | mantra-model | mantra-model tests, semantic_hash_golden, validation/model_ir and the per-feature layers | authoring, benchmark, causal-er, cli, design, engine, explore, fit, frem, geometry, identifiability, information, manifolds, model, predictive-check, project, screening, tui, tuning | the PharmPy adapter's capability list (inspected through its certificate gate only); mantra_model::AnalysisRequest, an unused bootstrap placeholder (F19) | semantic_hash_golden; adapter-check on demand | none intentional |
| Execution and numerical policy | mantra-exec (scope/map/map_outer, reduce::Accumulator, backend); mantra-types::NumericalMode/ExecutionPolicy; mantra-model::RuntimePolicy; mantra-engine::rng::KeyedRng | mantra-model (RuntimePolicy), mantra-types (ExecutionPolicy) | check_execution_layer.py; just execution-invariance; stochastic_parallel_invariance.rs | benchmark, causal-er, cli, design, engine, exec, explore, fit, frem, geometry, identifiability, information, model, predictive-check, project, screening, tui, tuning, types | a bootstrap index computed with `% n` in mantra-explore (F16) | check_execution_layer.py (rayon only in mantra-exec); invariance smokes | none intentional |
| Objective and information contracts | mantra-model::quadrature (MarginalApproximation, ApproximationKind, objective-name constants); mantra-information (InformationKind, closures, block_evaluations); mantra-fit::first_order::PopulationObjective | mantra-model (approximation), mantra-fit (objective), mantra-information (information reports) | validation/agq, validation/lower_laplace, validation/first_order_recovery, block_evaluation_census.py | benchmark, cli, design, engine, explore, fit, geometry, identifiability, information, model, screening, tuning | objective names built in six places (F02) and 27 literals (F01); the conditional-Hessian audit rule in design information (F07) | census --check (objective literals, catalog wildcards); validate_population_objective golden matrix (#343) | each objective's algorithm is distinct by design (never relabelled LaplaceContinuous) |
| Geometry and linear algebra | mantra-manifolds (charts, Jacobi eigen, transports); mantra-model::cholesky and factor_with_damping_floor; mantra-engine::prior_whitening; mantra-information::moving_basis; mantra-fit::chart_units, metric_spectrum | mantra-fit (metric spectrum record), mantra-geometry (reports) | validation/positive_definiteness, validation/omega_conditioning, manifolds tests | causal-er, design, engine, fit, geometry, information, manifolds, screening | inverse-from-Cholesky copies, nalgebra Cholesky and eigen beside the owners (F14, F15) | #348 moves each to its owner; the drift gate shows any numerical move | mantra-reference keeps independent copies by rule |
| Estimation and stage protocol | mantra-fit (catalog, FitRunContext, any_fit, stage.rs StageResult/StagePayload, pipeline, expectation_maximization, finalize); mantra_model::estimate_transfer | mantra-fit | catalog tests, require_accounted_for, structured_optimizers.rs, validation/fit_pipeline | benchmark, causal-er, cli, design, engine, fit, project, screening, tuning | three StagePayload refusal tables and bypassing readers (F04); structured result tails (F05); EM decomposition block (F05) | census --check; FitDocument/NotAMarginalFit tests (#344); artifact lineage test | per-structure fitters are specialized paths with a common entry (any_fit) and tail (#345) |
| Higher-level analyses | mantra-design, mantra-explore, mantra-identifiability, mantra-screening, mantra-frem, mantra-causal-er, mantra-predictive-check | each crate's report type | validation/design_*, surface_exploration, identifiability, model_screening, frem, causal_er, vpc | cli, explore, plot | Type-7 quantile copies (F13); failure-denominator types under different names (F11); screening's own record_uncertainty_for (F10) | conservation tests (#345); census --check on AnyFitResult routing | each analysis's estimand is its own |
| User and orchestration surfaces | mantra-cli (command_spec, Frontend, bundle writing), bindings/r (generated), mantra-project, mantra-jobs, mantra-tui, mantra-sites | mantra-cli (command_spec), mantra-interop (bundle manifest), mantra-project (manifests) | check-r (generate-commands.R --check), r-cli-parity, tui tests | cli, interop, project, tui | hand-kept CLI objective lists (F03); FREM_COMMANDS/MODEL_EVENT_COMMANDS (F12); the TUI's FitResult mirror (F04) and command table (F12) | generated objective lists (#343); subcommand tests (#347) | none intentional |
| Presentation and interoperability | mantra-plot-spec (spec and themes), mantra-plot (builders), mantra-plot-render, mantra-interop (bundles, rebinding) | mantra-plot-spec, mantra-interop | validation/plotting, validation/plotsets, interop tests | plot, plot-spec, tui | uncertainty_unavailable read untyped in plot_cli (F04) | typed reader (#344) | none intentional |
| Independent evidence | mantra-reference (oracles), crates/*/tests, validation/ generators and verifiers | each study's report | just validation drift gate, check-renders, evidence tiers, provenance | n/a | optimizer lists in four validation scripts (study selections; F12) | subset-of-catalog assertions (#347) | mantra-reference never calls the production algorithm it checks |
<!-- ownership:end -->

## Finding register

<!-- findings:start -->
| ID | Finding | Classification | Evidence | Risk if it drifts | Boundary | Child |
|---|---|---|---|---|---|---|
| F01 | Objective names written as literals | semantic mirror | 27 production literals equal to an objective name outside the owning constant (census) | a renamed objective is spelled two ways across fit, engine, explore, identifiability, geometry and the TUI | the constants in mantra-model::quadrature and each objective's module | #343 |
| F02 | Objective identity derived in six places, three AGQ label formats | semantic mirror | any_fit::objective_name, comparison.rs, covariate_score/null.rs, tui open.rs, benchmark run.rs, cli preview.rs, population_prior record.rs | comparison eligibility, screening and the TUI disagree on which objective a fit optimized | ApproximationKind::declared_objective_name; PopulationObjective::declared_name | #343 |
| F03 | CLI objective lists kept by hand, else-chain fallback | semantic mirror | FIT_POPULATION_OBJECTIVES, POPULATION_OBJECTIVES, *_OBJECTIVE_FLAG, population_objective_of's final else is IterativeTwoStageGaussian | a new objective flag falls into the ITS branch | PopulationObjectiveChoice::ALL/flag/from_flag | #343 |
| F04 | Fit and stage-result documents classified by several readers | semantic mirror / mechanical protocol | cli read_any_fit_result, project fit_estimates_of, decomposition_cli; score screen NullFit::from_json bypasses; bundle lookup by name vs kind; prior from-fit bundle branch; TUI lenient FitResult mirror; untyped uncertainty_unavailable | a new stage kind is refused in different words, or not refused by name; the TUI shows structured and stage fits as empty | mantra-fit FitDocument/StageKind/NotAMarginalFit; mantra-interop fit_artifact; mantra-cli read_fit_bundle | #344 |
| F05 | Structured result tails and EM decomposition repeated | mechanical protocol | occasion_fit, group_fit, group_occasion_fit, group_chain_fit tails; saem/fit.rs and iterative_two_stage/fit.rs decomposition | a new diagnostic reaches one structure and not the others | mantra-fit finalize.rs helpers | #345 |
| F06 | Non-convergence sentence written five times | diagnostic wording | finalize.rs and the four structured fitters | wording or counting changes reach one fitter | finalize::non_converged_modes_line | #345 |
| F07 | Conditional-Hessian audit rule reimplemented | diagnostic rule mirror | fit conditional_hessian_audit::audit_blocks (canonical); information laplace_expected.rs (no PD or log-determinant test); saddle_audit/population.rs | the same block gets different verdicts by reader | mantra-engine prior_whitened_curvature::BlockAuditVerdict | #346 |
| F08 | Non-convergence line reads 'N of 0 subjects' | defect | finalize.rs boundary_diagnostics_under: failed subjects never in the denominator | a failed population is reported against an empty denominator | the evaluated-plus-failed total | #349 |
| F09 | Routing through wildcard arms over catalog enums | semantic mirror | 32 sites (census): AnyFitResult, OptimizerKind, LatentStructure, PredictionRecordState, InformationKind, GaussianLaw, MarginalApproximation, StagePayload | a new variant silently takes an existing branch | exhaustive matches; census --check allowlist with reasons | #347 |
| F10 | Screening reimplements record_uncertainty_for | specialized path that should share the helper | screening stages/objective.rs ends in unreachable!; any_fit::record_uncertainty_for is the shared one | a new structure or clearing rule does not reach screening | any_fit::record_uncertainty_for | #347 |
| F11 | Failure-denominator types share a shape under different names | mechanical protocol (no-change decision on the wire) | DrawCounts, SirCandidateCounts, causal-er StageCount, design Denominators | a conservation rule (requested = succeeded + failed) breaks in one tool | conservation tests per type; wire names kept | #345 |
| F12 | Hand-maintained mirrors without a gate | semantic mirror | FREM_COMMANDS, MODEL_EVENT_COMMANDS, docs catalog tables, validation-script optimizer lists, TUI command table, CLAUDE.md repo map (mantra-explore missing) | a renamed command or new optimizer leaves a stale list | tests and census checks per mirror | #347 |
| F13 | Type-7 quantile and shrinkage percentiles reimplemented | shared primitive | about eight copies beside mantra_types::quantile; group shrinkage nearest-rank vs occasion linear | the same percentile differs by report | mantra_types::quantile (owner decision: Type 7 for both shrinkage reports) | #348 |
| F14 | Inverse-from-Cholesky copies | shared primitive | engine agq.rs and prior_whitening.rs identical; information agq_closure inverse_spd identical; others differ in rounding | a fix to one copy misses the others | mantra_engine::prior_whitening::inverse_from_cholesky; mantra_model::quadrature::inverse_of_lower | #348 |
| F15 | nalgebra Cholesky and eigen beside the owners | shared primitive | design, explore, engine variability.rs and prior_whitened_curvature.rs | positive definiteness decided by two rules | mantra_model::cholesky (relative pivot); mantra_model::eigen (Jacobi, moved down from mantra-manifolds, which re-exports it); mantra_engine::dense for nalgebra callers; mantra_model::gauss_hermite for every Gauss-Hermite rule | #348 |
| F16 | erf, normal quantile, logsumexp and bootstrap index copies | shared primitive | engine hidden_markov_decoding erf; population_prior bisection quantile; four logsumexp copies; explore sensitivity `% n` | edge cases (inf/NaN, tails, modulo bias) differ by site | mantra_model::special::erf; mantra_engine::diagnostics::refined_standard_normal_quantile; mantra_types::math::log_sum_exp (NaN in gives NaN, +inf gives +inf, none or all -inf give -inf); mantra_data::replication::bootstrap_indices | #348 |
| F17 | Run-bundle schema held by two constants | semantic mirror | mantra-interop RUN_BUNDLE_SCHEMA and mantra-project BUNDLE_ADAPTER | a bundle version bump leaves the project registrar on the old name | mantra-interop RUN_BUNDLE_SCHEMA | #344 |
| F18 | Package-level data_bindings is a vestige | proven specialized path (retained with reason) | ModelPackage.data_bindings: Vec<mantra_model::DataBindingProfile>, empty in all 450 committed model files; bindings are mantra-data's separate artifact | a reader mistakes the empty grammar field for the binding | retained: removing a v1alpha5 field changes the grammar; recorded for the next grammar version | none |
| F19 | mantra_model::AnalysisRequest is unused | dead/superseded path | no reference in crates, schemas, adapters or bindings since 10c8743b (bootstrap) | a reader takes it for the analysis-request contract | removed | #347 |
| F20 | Occasion schedule report reads the source graph | proven specialized path (retained with reason) | mantra-engine occasions::build_occasion_schedule_report(&ScientificModel), called by `mantra occasions`; every other production read of ScientificModel outside mantra-model and mantra-authoring is a fitted model carried in a result | a compile-time rewrite of the occasion rule would not reach the report | retained: it reads only the occasion rule (keys, triggers, sharing), which compilation does not rewrite | none |
<!-- findings:end -->

## Routing matrix

How each catalog enum is matched in production code:
- **Exhaustive:** every variant is named, so a new one fails to compile.
- **Accessor:** one variant arm plus a wildcard returning `None`; safe.
- **Allowlisted wildcard:** the reason is in the classification file.
- **`matches!` predicate:** counted but not gated, since a predicate names what it tests.

<!-- routing:start -->
Read at `9f979c4d77` from 658 production files (555,439 lines).

| Catalog enum | Matches | Exhaustive | Accessors | Allowlisted wildcards | Unlisted wildcards | `matches!` predicates | Crates |
|---|---:|---:|---:|---:|---:|---:|---|
| `ApproximationKind` | 11 | 11 | 0 | 0 | 0 | 1 | engine, explore, fit, geometry, identifiability, model |
| `MarginalApproximation` | 8 | 6 | 0 | 2 | 0 | 1 | information, model, screening, tuning |
| `PopulationObjective` | 3 | 3 | 0 | 0 | 0 | 1 | fit |
| `PopulationObjectiveChoice` | 0 | 0 | 0 | 0 | 0 | 0 | none |
| `ObjectiveSupport` | 1 | 1 | 0 | 0 | 0 | 0 | fit |
| `GaussianLaw` | 9 | 6 | 1 | 2 | 0 | 0 | fit, information |
| `StagePayload` | 14 | 4 | 9 | 1 | 0 | 1 | cli, fit, project |
| `StageKind` | 0 | 0 | 0 | 0 | 0 | 0 | none |
| `AnyFitResult` | 24 | 12 | 3 | 9 | 0 | 0 | benchmark, fit, project, screening |
| `OptimizerKind` | 10 | 4 | 0 | 6 | 0 | 9 | fit |
| `LatentStructure` | 14 | 10 | 0 | 4 | 0 | 1 | benchmark, engine, fit |
| `PredictionRecordState` | 23 | 15 | 1 | 7 | 0 | 20 | engine, information, plot, predictive-check, screening, tui |
| `InformationKind` | 3 | 2 | 0 | 1 | 0 | 7 | geometry, information |
| `MetricOperator` | 1 | 1 | 0 | 0 | 0 | 1 | fit |
| `NumericalMode` | 2 | 2 | 0 | 0 | 0 | 0 | benchmark, types |
<!-- routing:end -->

## Artifact lineage

<!-- lineage:start -->
| Source artifact | Representations | Fields at risk | Guard |
|---|---|---|---|
| model package (v1alpha5) | authoring diff -> ExecutableModelPlan -> fitted model in FitResult -> bundle model.json + semantic hash -> project revision -> TUI model view | compilation notices; held/relation tags | semantic_hash_golden; artifact lineage test |
| events / bound CSV | binding report -> canonical events -> PredictionRecordState per record -> diagnostics/VPC records -> bundle | missing/censored/excluded/aggregate kept apart from observed; doses not predictions | artifact lineage test (state counts) |
| analysis request (FitConfig, approximation, objective, prior) | FitResult objective/approximation -> FittedEstimates.objective -> project run table and comparison -> TUI | objective name and AGQ declaration | artifact lineage test (one name at every surface); #343 |
| stage result (non-marginal objectives) | StageResult -> bundle fit_stage_result -> project attempt -> readers | read as a marginal fit | FitDocument/NotAMarginalFit (#344); artifact lineage test |
| failures (subjects, draws, blocks) | PopulationEvaluation failed_subjects/failures -> FitResult -> bundle partial state -> project -> TUI | denominators | artifact lineage test; conservation tests (#345) |
| runtime policy | RuntimePolicy -> manifest runtime digest -> project fingerprint | thread count must not change a result | artifact lineage test (1 vs 4 threads); execution-invariance |
<!-- lineage:end -->

The end-to-end test that holds these is `crates/mantra-cli/tests/artifact_lineage_cli.rs`, with its
TUI half in `crates/mantra-tui/tests/artifact_lineage.rs`.

## Intentional duplication

<!-- intentional:start -->
| Path | Independence or necessity rule | How it is held |
|---|---|---|
| mantra-reference oracles (analytical, ODE, Laplace, EM, SAEM, NPAG, causal-er, model events) | never calls the production algorithm it checks; shares types, fixtures and wire contracts only | mantra-reference depends only on mantra-model and mantra-types; each oracle's comparison test in its validation layer |
| ObjectiveSupport groups the three Gaussian laws | optimizer-side support is one class for the first-order, conditional and prior-moment laws | PopulationObjective::support() is exhaustive (#343) |
| per-structure fitters (occasion, group, group-occasion, group-chain) | each structure's latent elimination and metric blocks are its own mathematics | one entry (any_fit) and one result tail (#345); structured_optimizers.rs |
| dual-number Cholesky and logsumexp (information first_order_marginal, frem report, hidden_markov, distributions mixed) | generic over the AD algebra; an f64 owner cannot serve them | their derivative tests |
| engine A&S normal CDF in the PDE path | documented PDE-only approximation | its PDE tests |
| mantra_model::gauss_hermite's Golub-Welsch eigenproblem on nalgebra's tridiagonal solver | the rule has one owner (the variability report's QL routine and the design worlds' copy now read it); moving the owner's own eigensolver to Jacobi would move the last bits of every AGQ and cohort result for no gain in accuracy | gauss_hermite tests: known nodes, weights summing to one |
| global_search gage.rs quantile_type7 | the global-start oracle replays every GAGE update in NumPy's linear quantile, whose arithmetic (p(n-1), its fractional part) this copy matches bit for bit; mantra_types' Type 7 adds one before taking the fraction and could flip a crossover comparison | the_type_seven_quantile_is_rs; verify_global_start_oracle.py |
| posterior_sampling nuts.rs two-argument log_sum_exp | Stan's ln(e^a + e^b) through ln_1p, the tree-building form NUTS replays; the slice reduction mantra_types::math::log_sum_exp is a different expression | the NUTS sampler tests and validation/posterior_stan on demand |
<!-- intentional:end -->

## Scientific drift audit

What each repository invariant looked like at the baseline:

- **Exhaustive routing.** All of these route through exhaustive matches: `ApproximationKind`,
  `PopulationObjective`, `ObjectiveSupport`, `MetricOperator` and `NumericalMode`, and the
  `model_events_support` table. `AnyFitResult`, `OptimizerKind`, `LatentStructure`,
  `PredictionRecordState`, `InformationKind`, `GaussianLaw`, `MarginalApproximation` and `StagePayload`
  had wildcard arms that route (F09, #347).
- **No relabelling as `LaplaceContinuous`.** `any_fit::objective_name` returns `LaplaceContinuous` for
  every structured fit. That is right only because all four structured fitters refuse every other
  approximation at entry; #343 makes the match exhaustive, so this is stated rather than assumed. Every
  stage objective carries its own constant. No path was found that relabels an objective, but six
  places build the name and three AGQ label formats exist (F02).
- **Separate artifacts.** Model, data binding, analysis request, fitted result and runtime policy
  are separate types and documents. Two vestiges remain: the package's empty `data_bindings`, kept
  until the next grammar version (F18), and an unused `AnalysisRequest`, removed (F19).
- **Production reads `ExecutableModelPlan`.** Outside `mantra-model` and `mantra-authoring`, every
  production read of `ScientificModel` is a fitted model carried in a result. The one exception is the
  occasion schedule report, which reads only the occasion rule (F20).
- **One numerical owner per meaning.** Covariance factors, prior whitening, the moving basis, chart
  units, the factorization floor and the damping schedule each have one owner. Inverse-from-Cholesky,
  Cholesky, the symmetric eigen solver and the quantile functions did not (F13 to F15, #348).
- **Record states.** They stay distinct through every higher-level tool that matches them
  exhaustively. Seven wildcard arms over `PredictionRecordState` are each decided under #347.
- **Failures in denominators.** One defect: the non-convergence line's denominator excludes failed
  subjects and reads "N of 0" when every subject failed (F08, #349). The denominator types of the
  stochastic and resampling tools keep their wire names and gain conservation tests (F11).
- **Estimate transfer.** Only `mantra-fit`, `mantra-model` and `mantra-project` write estimates into a
  package, all through `mantra_model::estimate_transfer`. A stage result cannot be read as a marginal
  fit by any reader, but the refusal was written three times (F04, #344).
- **Shared execution policy.** Every parallel region goes through `mantra-exec`
  (`check_execution_layer.py`) and every random stream is keyed by `KeyedRng`. Explore's bootstrap
  index draws from a keyed stream but maps it with `% n` (F16, #348).
- **Reference independence.** `mantra-reference` depends only on `mantra-model` and `mantra-types`
  (crate graph).

None of these breaks a delivered contract except F08, which is filed at G1.

## Sequenced plan

<!-- plan:start -->
| Order | Item | Issue | Tier | Byte-identical | Validation | Depends on | Status |
|---:|---|---|---|---|---|---|---|
| 1 | Artifact lineage test | #339 | G3-critical | adds tests only | cargo test (mantra-cli, mantra-tui) | none | done (127d1c66) |
| 2 | Objective identity and generated objective lists | #343 | G3-critical | yes, except the comparison/TUI AGQ label (stated evidence move) | golden validate_population_objective matrix; schema_cli; just validation | none | done (0ccc9afb, 5c829363) |
| 3 | One fit and stage-result document reader | #344 | G3-critical | wire and evidence yes; refusal wording unified | StageKind refusal tests; lineage test; just validation | #343 | done (5469663d, cc064b95) |
| 4 | Structured result tail, non-convergence line, denominator conservation | #345 | G3-critical | yes | just check-heavy; just validation | #344 | done (78830cc3) |
| 5 | 'N of 0 subjects' denominator | #349 | G1 defect | no: the diagnostic line moves where it applies | all-failed and partly failed tests; drift gate | #345 | done (0ca8a2cc) |
| 6 | One conditional-Hessian audit verdict | #346 | G3-critical | part a yes; part b where every block is positive definite | verdict unit tests; design evidence through the drift gate | none | done (6d9c166f) |
| 7 | Exhaustive routing and mirror gates; AnalysisRequest removed | #347 | later hardening | yes | census --check allowlist; subcommand and catalog tests | #343, #344 | done (cadce512) |
| 8 | Numerical primitives held by their owners | #348 | later hardening | part a yes; part b measured per item | just validation per item; execution-invariance | none | done (7fe96d33 to cab994b4) |
| 9 | Package-level data_bindings retained | none | no change | n/a | recorded for the next grammar version (F18) | none | decided |
| 10 | Failure-denominator wire names kept | #345 | no change | n/a | conservation tests instead of renames (F11) | none | decided |
<!-- plan:end -->

## Change fan-out of recent features

<!-- fan-out:start -->
| Issue | Commits naming it | Source files | Crates | Crates touched |
|---|---:|---:|---:|---|
| #87 | 29 | 95 | 14 | api, cli, engine, fit, information, interop, model, plot, plot-render, plot-spec, predictive-check, project, tui, types |
| #98 | 11 | 69 | 7 | authoring, cli, design, engine, fit, information, model |
| #202 | 16 | 64 | 6 | cli, fit, model, project, reference, screening |
| #225 | 10 | 47 | 5 | cli, engine, fit, information, model |
| #303 | 21 | 100 | 13 | authoring, cli, data, design, engine, fit, frem, identifiability, information, model, plot, reference, tui |
| #312 | 4 | 23 | 7 | cli, engine, fit, identifiability, information, model, reference |
| #314 | 4 | 30 | 4 | cli, fit, information, screening |
| #315 | 4 | 19 | 5 | cli, engine, fit, information, project |
| #323 | 2 | 20 | 5 | cli, fit, project, screening, tui |
| #325 | 22 | 48 | 5 | cli, fit, information, manifolds, model |
| #326 | 25 | 50 | 7 | authoring, cli, engine, fit, information, model, reference |
| #330 | 15 | 12 | 2 | fit, information |
<!-- fan-out:end -->

A feature that reaches a dozen crates is not wrong in itself: clocks (#303) and plotting (#87)
are cross-cutting by nature. The fan-out the children remove is the part that repeats itself:
- a new stage payload reaches three refusal tables (#344);
- a new objective reaches the flag lists and the name builders (#343);
- a new structure reaches the result tails (#345).

## Gates this survey adds

- **`code_harmonization_census.py --check`, in `just check`.** It fails on:
  - a wildcard arm over a catalog enum that is not an accessor and not allowlisted with a reason;
  - an objective literal outside its owning constant;
  - a schema identifier held by two constants;
  - a workspace crate missing from the repo map;
  - any allowlist entry whose site count the code no longer matches.
- **The artifact lineage test.**
- **The children's own tests.** Each child's acceptance list names them.

## Resolution and evidence moves

All six children and the G1 defect were resolved in this issue's work (the Status column of the
sequenced plan names the commits). These gates were run locally; there is no CI (#13):
- `just check` on every commit;
- `just check-heavy` and `just schemas-check`;
- `just check-r`: 616 passed, none failed;
- `just stochastic-invariance-smoke`;
- `just execution-invariance 3484a9e1` over the byte-identical batch (the lineage test, #343 to #347
  and #348 part a): 371 of 371 cases identical;
- one `just validation` at `cad39398`, which ran 365 commands. Its drift gate named 121 files moved in
  substance.

Every move comes from one of two causes: #343's AGQ label (`e3917599`) or #348's part b
(`298a84c3`). Nothing else moved:
- #349's line appears in no committed evidence;
- #346 part b changed no design evidence beyond what #348 moved;
- N1 (group and occasion percentiles), N2 (the other Type 7 copies), N5, N6 and N7 moved no
  committed number.

| Study | What moved | Cause | Size |
|---|---|---|---|
| `tuning` | the incompatible-objective rationale's AGQ name | #343: `AdaptiveGaussHermiteContinuous (3 nodes per dimension)`, the declared name, replaces the comparison's own format | wording |
| `design_*` | see the design row in the explanations below | #348 N3/N4: the design criteria's eigenvalues, factors, inverses and log-determinants through `mantra_engine::dense`; the worlds' Gauss-Hermite rule through `mantra_model::gauss_hermite` | criterion values to about `1e-14` relative; selected times to about `2e-7` h |
| `identifiability_design` | the probe's LM iteration and evaluation counts | #348 N3: `mantra_explore::minimize`'s damped step through `dense::Factor` | counts; the README's last column moves from `8.7e-15` to `7.5e-15` |
| `bounded_variability`, `multi_endpoint`, `multi_endpoint_likelihood_contributions` | SHASH variability diagnostics | #348 N3: `variability.rs` takes the Gauss-Hermite rule from its owner and its damped step and covariance from `mantra_model::cholesky` | `3e-4` relative in an SD of order `1e-6`; one convergence order in the third digit |
| `plotting`, `vpc`, `run-bundle`, `derived_events`, `global_start` | digests of fits and diagnostics that carry those variability diagnostics; the fitted-density layer of `random_effects` | the same | digests; densities to `1e-8` relative. No VPC statistic, EBE or estimate moved. `global_start` is still identical across 1 and 4 threads |

The routing matrix after the children, from the census rerun on demand
(`just on-demand code-harmonization-census`; the survey's table above is
`inventory_9f979c4d.json`):

<!-- routing-resolved:start -->
Read at a working tree based at `d4b154248c` with uncommitted changes to the code from 1128 production files (885,594 lines).

| Catalog enum | Matches | Exhaustive | Accessors | Allowlisted wildcards | Unlisted wildcards | `matches!` predicates | Crates |
|---|---:|---:|---:|---:|---:|---:|---|
| `ApproximationKind` | 12 | 12 | 0 | 0 | 0 | 1 | engine, explore, fit, identifiability, model |
| `MarginalApproximation` | 8 | 6 | 0 | 2 | 0 | 1 | information, model, tuning |
| `PopulationObjective` | 4 | 4 | 0 | 0 | 0 | 1 | fit |
| `PopulationObjectiveChoice` | 4 | 4 | 0 | 0 | 0 | 0 | fit |
| `ObjectiveSupport` | 1 | 1 | 0 | 0 | 0 | 3 | fit |
| `GaussianLaw` | 12 | 10 | 1 | 1 | 0 | 0 | fit, information, model |
| `StagePayload` | 19 | 10 | 9 | 0 | 0 | 0 | cli, fit, tui |
| `StageKind` | 4 | 4 | 0 | 0 | 0 | 0 | fit, tui |
| `AnyFitResult` | 28 | 24 | 3 | 1 | 0 | 0 | benchmark, fit, project, screening |
| `OptimizerKind` | 11 | 8 | 0 | 3 | 0 | 11 | fit |
| `LatentStructure` | 15 | 15 | 0 | 0 | 0 | 1 | aggregation, benchmark, engine, fit |
| `PredictionRecordState` | 29 | 24 | 1 | 4 | 0 | 22 | engine, fit, information, plot, predictive-check, screening, tui |
| `InformationKind` | 3 | 3 | 0 | 0 | 0 | 7 | geometry, information |
| `MetricOperator` | 2 | 2 | 0 | 0 | 0 | 1 | fit |
| `NumericalMode` | 2 | 2 | 0 | 0 | 0 | 0 | benchmark, types |
<!-- routing-resolved:end -->

Explanations of the moves:
- **Design searches.**
  - **What moved:** optimizer traces, evaluation counts, start stop reasons and the selected start.
  - **The `c_auc` start.** The flag in `design_criteria`'s `c_auc` case went from converged to not
    converged. Starts 1, 3, 4 and 7 agree on the criterion to one ulp. The selected value is
    `-2.3241739677901596`, bit for bit the old selected value. The search keeps the first start of
    greatest value. That is now a start whose trust region collapsed at the plateau, not the start
    that stopped on it, so the flag records which start won a one-ulp tie.
  - **The `local`/`d_full`/`base` start.** It now stops on the objective plateau rather than on a
    collapsed radius.
  - **The `misspecified` smoke.** In its `reference:bayesian_narrow` design, `boundary_or_runaway` went
    from 4 to 3 of 6. Replicate 5's `omega_log_cholesky_2_2` is a collapsing variance (standard error
    about 1000). Its objective agrees to `1.7e-8`. The replicate stops on either side of the 10-nat
    runaway threshold along that flat direction.
  - **The `two_samples_non_evaluable` refusal.** It is unchanged; its eigenvalue ratio moved from
    `-9.6e-17` to `-5.7e-18`, both below the `1e-12` floor.

After the gate, the moved golden run bundles carry new `bundle_id`s:
- The committed project store fixture was rebuilt from them (`just project-fixtures`, `aba6e279`).
- The tests that named a golden run id now read it from the bundle's manifest.
- The plotting study's `comparison_estimates` and `comparison_subjects` figures read that store. They
  were rerun through the gate on the clean tree and committed (`59435c01`). Only their source
  comparison id and the figure digests that cover it moved.
- `just check` and `just check-r` (616 passed) were run again at `59435c01`.

One `just coverage` ran at `59435c01`, in one pass with nothing patched: 93.21% of lines
workspace-wide, and every test passed. Twelve floors were raised. Two crates were below their floors;
both are explained in `validation/coverage/README.md` (History, 2026-11-20):
- **mantra-manifolds** shrank when `eigen.rs` moved to `mantra-model`; its floor was lowered by hand
  to what it measures.
- **mantra-tui**'s new stage-result display was uncovered. A test for it was added after the run, and
  the floor was kept.
