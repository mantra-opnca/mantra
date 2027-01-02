# CLAUDE.md

Guidance for Claude Code sessions working in this repository.

## Required reading before you edit

**This file is an index, not the rules.** Most of what a change must respect is not here. The detail lives in the
files below. Open the matching file with the Read tool **before your first edit** in an area, every
session, even when the task looks small: a one-line entry here usually stands for a paragraph of
refusals, named invariants and past defects that the entry does not state.

| If the task touches | Read first, in full |
| --- | --- |
| Any code under `crates/` that scores, fits, samples, differentiates or reports uncertainty (`mantra-engine`, `mantra-information`, `mantra-fit`, `mantra-geometry`, `mantra-manifolds`) | `AGENTS.md`, then `docs/agent-context/scientific-constraints.md` |
| The grammar, compiler, plan, a component kind, a likelihood kind, events, clocks, FREM, composition, authoring, networks (`mantra-model`, `mantra-authoring`, `mantra-data`, `schemas/`, `fixtures/`) | `docs/agent-context/grammar-boundary.md`, then `docs/model-ir.md` |
| An objective, estimator, sampler, pipeline stage, population prior, or any capability named under "What MANTRA is" | that capability's paragraph in `docs/agent-context/capabilities.md`, then the doc it names |
| A crate you have not worked in this session, a new module, or a new CLI command | that crate's entry in `docs/agent-context/repo-map.md` |
| A QSP protocol, measurement set, calibration request or `mantra qsp` command (#329) | `docs/qsp.md` |

A project hook enforces the first, second and fourth rows (`.claude/settings.json`,
`.claude/hooks/agent_context.py`): an edit under `crates/`, `schemas/` or `fixtures/`, in this
checkout or a worktree, is denied until the area's file was read in full in this session. Each agent
reads for itself, and its own compaction resets it. So is a shell command that would write there, by
itself or by a script it runs from outside the repository: an edit made by a script is an edit. A
command it could not read is answered afterwards, with the files that changed; then do what it asks.
The third row has no path to key on, so it is yours to keep.

Rules for using them:

- If you are about to write code and have not read the matching file in this session, stop and
  read it. Do not infer a contract from this file's one-line entry or from the code alone.
- When a one-line entry here and the long form seem to disagree, the long form and `AGENTS.md` win.
- If you plan a change, say in the plan which of these files you read.
- When you add or change a capability, update its paragraph in the long form in the same commit
  and keep its line here to one line.

## What MANTRA is

MANTRA (Manifold Analysis and NLME Transport Runtime Architecture) is a geometry-first population
PK/NLME runtime. The organizing idea is a **portable model package**: one scientific model
definition supports simulation, likelihood evaluation, information analysis, fitting and language
bindings without being rebuilt per task, and without numerical policy or dataset bindings leaking
into the model.

Roadmap G0 is complete at the baseline recorded in `AGENTS.md`; G1 (population geometry and
commutability) is the active release tier. Do not describe MANTRA as NONMEM/FOCEI-compatible: the
population objective is named `LaplaceContinuous` deliberately to avoid that claim.

Rules that hold for every objective and analysis below:

- An objective, approximation or estimator is always **named and declared**. It is an analysis
  request (`FitConfig`, a request document), never part of a model package or runtime policy.
- A result of one named law is never called an estimate of another. Only a final marginal-integral
  stage that meets its own convergence rule is authoritative in a pipeline.
- A reader that was not taught an objective or result type **refuses it by name**; nothing falls
  back silently.
- Failures stay in denominators and reports. Stochastic paths are keyed per draw and bitwise
  thread-invariant (`just stochastic-invariance-smoke`).

Objectives and stages (each: name, issue, doc). Each line stands for a paragraph in
`docs/agent-context/capabilities.md`; read that paragraph before changing or calling the capability:

- `LaplaceContinuous`: the production marginal objective.
- `FixedEffectsLikelihood` (#389, `docs/model-ir.md`): every approximation of a plan with no random
  effect; single-level only; the samplers and the importance evaluation run, other stages refuse it.
- `AdaptiveGaussHermiteContinuous` (#252, `docs/agq.md`); `LaplaceExpectedCurvatureContinuous`
  (#222, `docs/lower-laplace.md`). Sites route by `MarginalApproximation::kind()` exhaustively.
- `FirstOrderGaussianContinuous` (#305, `docs/first-order-recovery.md`),
  `FirstOrderConditionalGaussianContinuous` and the research pilot `PriorMomentGaussianContinuous`
  (#222): separately declared Gaussian laws of the records (`FitConfig::population_objective`).
- `mantra fit-pipeline` (`docs/fit-pipeline.md`, #315): ordered stages over the shared estimate
  transfer; a stage not defined for the plan's latent structure is refused before any stage runs.
- `IterativeTwoStageGaussian` (#307, `docs/iterative-two-stage.md`): an EM recovery stage; its
  M-step (`mantra-fit`'s `expectation_maximization/`) is shared unchanged by SAEM and importance EM.
- `StochasticApproximationEm` (#54, `docs/saem.md`): an opt-in reference stage, never the
  production estimator; the Louis information (`complete_data_louis`) is never qualified.
- `ImportanceSamplingContinuous` (#54) evaluates and moves no parameter; `ImportanceSamplingEm`
  (#304, `docs/importance-em.md`).
- `GaussianVariationalBound` (#55, #177, research, `docs/variational.md`): variational EM, a Gaussian
  posterior per subject; a bound, never a marginal likelihood, and never ranked against one.
  With `amortization`, one encoder gives the posteriors: `AmortizedGaussianVariationalBound`; a frozen read (#488) has no objective.
- `FiniteFeatureGpOdeELBO` (#337, research, library only, `docs/gp-flow-geometry.md`): one uncertain ODE
  correction shared by the population; a bound, read by no reader of a fit.
- `BayesianJointContinuous` (#304, `docs/posterior-sampling.md`): optimizers `nuts` and
  `metropolis-gibbs`, a required population prior, a `PosteriorSample` payload that is never
  converged or authoritative.
- `DiscreteMixingContinuous` (#304, `docs/nonparametric.md`): NPAG.
- The first-order path's cost work (#341, #362, `docs/execution-contract.md`) changes cost, never
  bits; `first_order_allocations` holds a sampler gradient's allocation count. So do kernel
  programs (#425, research, `kernel_program.rs`): one subject at many latent vectors, refused by name;
  compiled code (`mantra-kernel-jit`) holds the same bits and runs only in the `mantra` binary.
  `--device cuda` (#425, #88, #480, `validation/accelerator_g3/`): ODE batches, closed forms' items, `nuts` gradients and Laplace fits by the contracted adjoint, same bytes, opt-in.
  The factored joint pass (#434, #476) is what `--joint-pass auto`, the default, takes where it covers
  the plan: same derivative to rounding, named in the result; `direct` keeps the older bytes.
  The explicit jet steppers' flat drive and their lane loop at a subject's points (#437) hold
  bits; `vern7_jet` and `--generic-ode-backend affine_split` (#437, a feed-forward affine block
  in closed form) are declared.
  The contracted adjoint (#455, `--ode-gradient contracted_adjoint`) is declared: the Laplace
  gradient, and its Hessian by tangents, by one backward sweep per subject, for many weights;
  any number of random effects (#502, `validation/contracted_adjoint_width/`), none refused.

Analysis requests and research capabilities:

- **Population priors** (#202, `docs/population-priors.md`): `mantra.population-prior/v1alpha1`,
  every factor on a declared measure; a fit under one is `map(<objective>)`; #383: `analysis_prior`, `prior policy`.
- **Segmented IOV** (#293, `docs/segmented-iov.md`): `SegmentedIovMixtureLaplace`; Stage 3 declined.
- **Held covariance cells and correlations** (#209, #325, `docs/model-ir.md` "Held parameters").
- **Parameter relations** (#98, `docs/model-ir.md` "Parameter relations"): part of a package.
- **Bayesian covariate search** (#379, research, `docs/bayesian-covariate-search.md`,
  `validation/covariates_bayesian/`): grouped regularized horseshoe and Bayesian group LASSO as
  hierarchical prior factors that only the two samplers read (`population_prior/shrinkage.rs`,
  `refuse_hierarchical`); `mantra held-out-density`; `postre export` (needs no bank) and `postre
  decide`. `postre export` writes the variances' priors `flat`; with few subjects replace them by
  proper factors, or a large variance stands in for the covariates (Stan agrees on that posterior:
  `just on-demand covariates-bayesian-stan`). Neither route is promoted.
- **Group LASSO as a catalog optimizer** (#368, `docs/group-lasso.md`): `--optimizer group-lasso`;
  `FitResult::penalized()`, and every marginal-fit reader refuses it (`refuse_penalized`).
- **Composite item scores** (#422, `docs/composite-scores.md`, `mantra score`): a typed score DAG
  over item endpoints; exact laws, never the plug-in `g(E[s])`; read by metrics, VPCs, decisions.
- **Model-integrated-evidence bioequivalence** (#237, `docs/mie-bioequivalence.md`, `mantra mie-be`,
  `mantra design-mie-be`).
- **Model Master File evidence** (#328, `docs/mmf.md`, `mantra mmf`): criteria pinned before the
  results, a ledger read from runs, a packet that verifies offline; never a regulatory claim.
- **Shortest-distance residuals** (#501, research, `docs/geometric-residuals.md`,
  `mantra geometric-residuals`): distances to the whole predicted curve in time and response; a
  minimum-distance fit is a loss, never a likelihood, and `geometric_distance` is its normalized law.
- **Model averaging** (#322, `docs/model-averaging.md`, `mantra average-models`): one target from a
  frozen set of fits, mixed under fixed, AIC-relative or bootstrap-selection weights; never averages
  parameters, intervals or decisions.
- **Information for discrete, count and event-time data** (#57, `docs/likelihood-library.md`,
  `validation/discrete_geometry/`): `event_time_expected_information_at_eta_zero`; a conditional operator overstates
  such data, Laplace fails on rare events (fit by quadrature), and metric curvature adds nothing.
- **Aggregate contributions** (#207, research, `docs/aggregate-integration.md`, `mantra aggregate`):
  `AggregateMomentGaussianNestedQuadrature`, never a marginal likelihood.
- **Sparse-library effect proposals** (#227, research, `docs/effect-discovery.md`,
  `mantra propose-effect`): never called SINDy.
- **Programmed networks** (#447, research, `docs/neural-networks.md`, `mantra model apply-network`,
  `mantra propose-effect replay`): a stated network as one checked edit, and a scripted replay.
- **Calibrated model discrimination** (#238, research, `docs/model-discrimination.md`,
  `mantra discriminate`).
- **Conventional trust region** (#413, `docs/conventional-trust-region.md`): `rtr`'s declared
  Coleman-Li step over a box (`--trust-region-step conventional`); `rtr`'s own step unchanged.
- **Tuning sweeps** (#176, `docs/tuning.md`, `mantra project tune`).
- **Document authoring** (#384, `docs/document-authoring.md`, `mantra document`): every contract
  shown, checked by layer and built by typed operations or guided entry; never run, never defaulted.
- **Models as text** (#503, `docs/model-text.md`, `mantra dsl`): `.mantra` documents to and
  from an ordinary package, a build, a fit or a run's bundle; an undeclared name is an error, an export is read back or
  refused; `Build` sections select requests, recipes and settings by name or a declared default, never by order; a new
  request, operation or command needs a place in `dsl_coverage.rs`. #516: a `Plot` document is a figure, and `After fit`
  rows of a build are drawn beside its run, never in it.
- **CDISC ADPPK import** (#428, `docs/adppk-import.md`, `mantra bind-data --adppk-request`): a declared
  request expanded into an ordinary binding; states by one table; conformance never evaluated.
- **A diagnostics report for every model** (#512, `validation/diagnostics/README.md`): what a model does
  not define is named in `unavailable_sections` with a command that supplies it, never an error for the rest.
- **Virtual population events** (#470, `docs/virtual-population-events.md`, `mantra generate-events`):
  arms, dosing, sampling and covariate sources to an ordinary event document; draws keyed per subject.
- **Method credits** (#427, `docs/references/README.md`, `mantra references`): a new or changed
  method updates `docs/references/methods.json` and `bibliography.json` in the same commit; only
  credits checked in the text are shown, and `tests/attribution.rs` fails on an unmapped surface.
- **Coordinates by declared id** (#507 to #511, `docs/model-authoring.md`, `mantra model coordinates`): a
  request names a parameter or effect with a stated scale, never a label; the listing previews its limits.
- **Command catalog** (#430, `mantra commands`, `mantra.command-spec/v1alpha1`): the parser's own
  listing that R generates its functions from.
- **QSP calibration** (#329, `docs/qsp.md`, `mantra qsp`): a protocol's experiments as
  one compiled event document; `DeterministicMechanisticLikelihood` (the `FixedEffectsLikelihood`
  fit, unchanged; known SDs as record values) or `WeightedResidualCost`, each named and refused by
  every marginal-fit reader. Slice 3: reactions proved `N v`, state assignments, `integrate` or
  root equilibration with a certificate, SBML, PEtab v2 and OMEX (`docs/exchange.md`). Slice 4
  (`docs/qsp-vpop.md`): VP cohorts, prevalence-weighted VPops, Morris and Sobol' of an output.
  Slice 5: the checkpointed adjoint (`--ode-gradient`) and sparse LU (`--generic-ode-linear-solver`),
  both declared; `mantra structural-identifiability` (`docs/structural-identifiability.md`);
  research `qsp surrogate-cohort` and `qsp abc` (`docs/qsp-sbi.md`). #450: `qsp posterior`
  (`DeterministicMechanisticPosterior`) and `qsp pareto` (costs held apart, never a posterior).
- **Nondominated dosing archives** (#350, `docs/decision-analysis.md`, `mantra design`
  `pareto_optimize`, `mantra plot decision`): objectives held apart; never a certified front.
- **Population model reduction** (#446, research, `docs/nlme-model-reduction.md`, library only): MBAM
  over the first-order Gaussian law of a new subject's records; no marginal-law geodesic.
- **Model reduction** (#445, `docs/model-reduction.md`, `mantra reduce trace|limit`): MBAM over a
  QSP protocol's QoIs; a declared limit's child is accepted only on held-out gates.
- Two capability groups (#281 with #338, and #342 with #496 to #498) and their two crates are indexed
  only in the long forms: `docs/agent-context/capabilities.md` and `docs/agent-context/repo-map.md`.
  Read their paragraphs there before touching them.

## Scientific constraints

The authoritative, tool-agnostic list of invariants is [`AGENTS.md`](AGENTS.md). Read it, and then
`docs/agent-context/scientific-constraints.md`, before touching model, engine, information, fit or
geometry code: the bullets below are headings for rules stated there, not the rules. In short:

- An id carries no meaning: nothing is read from how a name is spelled, and no user types a name MANTRA built (#507).
- A quantity like "the FIM" always states its expectation, chart and random-effect treatment.
- Missing, censored, excluded, dose and observed are distinct record states, never merged or dropped.
- Model, data binding, analysis request and runtime policy are separate artifacts.
- Lossy model translation is an explicit error unless the caller opts in.
- Estimator and simulation failures stay in denominators and reports.
- Production and reference code may share types, never the scientific algorithm being checked.

Numerical rules that have each cost a defect (issue; evidence under `validation/`):

- **Conditional-Hessian audit** (#271, `laplace_curvature`): every fitter audits its Laplace blocks
  at the point it reports and names a nearly singular one. No Laplace term is read from a shifted
  factor (#276); a block with no Cholesky factor at its mode fails by name. Every reader of a
  Laplace evaluation reports blocks whose search stopped short (#283, `block_evaluations`).
- **Zero residual variance** (#312): a record with zero variance has no density and is refused by
  name; `--exclude-zero-variance-records` is the declared way out, decided once at the start.
- **Whitened bases** (#280, #278, #282; `omega_conditioning`, `positive_definiteness`): random
  effects are handled in `x = L z`, never through `Omega^-1`; single-level closures use the moving
  basis `eta = B(c) w`. A covariance is carried by its factor. `mantra_model::cholesky` tests each
  pivot against its own diagonal, so positive definiteness does not depend on units; an `Ok` is
  never a rank decision.
- **Chart units** (#278): every chart coordinate has a unit, metric floors are applied in those
  units, and a collapsed variance is reported from the metric, never from a threshold on its number.
- **Expected-information metrics** carry the random effects' variance in the fixed block (#330) and
  count a censored record as a reported value: such a report names it and is unqualified (#53), unless
  the request declares the assay's limits (#51, `docs/observation-limits.md`; also a design's `lloq`).
- **Uncertainty** (#106, #297, `uncertainty_failure`): every provider factors its metric with no
  ridge first and reports `metric_spectrum`; only a full-rank metric is qualified. A fit is never
  lost to its uncertainty (#323): the fit is kept with `uncertainty_unavailable`.
- **Small populations** (#502): a fit with fewer subjects than Omega has free coordinates is refused
  by name; `--allow-fewer-subjects-than-omega-coordinates` is the declared way on, named in the
  result's boundary diagnostics, its uncertainty never qualified.
- **Line search**: `armijo_c1` defaults to `1e-2`; a quasi-Newton state with no pair steps at most
  one chart unit (#331).
- **Saddle audit** (#286, `docs/saddle-audit.md`): opt-in, byte-identical when off.
- **Objective decomposition** (#225, `docs/objective-decomposition.md`): terms named at their
  level, never apportioned; an endpoint term is its conditional NLL at the joint mode.
- **Population searches** (#306, `docs/global-start.md`: `gage`, `cma-es`, `multistart`; `ess`
  experimental, #418, with opt-in cooperating workers, #453) test no gradient and are converged only on a declared stop test.

## The grammar boundary

The portable model boundary is `mantra.model-package/v1alpha5` ([`docs/model-ir.md`](docs/model-ir.md),
[`docs/architecture.md`](docs/architecture.md)): a typed JSON graph, not embedded source or a DSL.
Before changing anything a package can express, read `docs/agent-context/grammar-boundary.md`: each
feature below has refusals and derivative contracts that only the long form states.

- Compilation resolves the graph into an `ExecutableModelPlan`. Every production algorithm consumes
  the plan, never hard-coded CL/V/Ka fields or the source graph.
- The executable subset is **one structural component** with one or more continuous endpoints
  (#46). The compiler rejects several components; it never drops one. Every path selects a record's
  error model with `plan.endpoint_residual(prediction.endpoint)`.
- Component kinds: analytical one-compartment and mammillary kernels, Michaelis-Menten and
  zero-order elimination, transit absorption, linear matrix-exponential systems and `generic_ode`.
  An authored component and its backend are separate (#92, #139): the plan reports the backend it
  inferred as a compilation notice, chosen structurally, never from a numerical failure.
- A dose's route is a property of the **event** (#259); acceptance is decided in the compiled
  `RouteTable`, and an undeclared route or shape is an error, never a coercion. Complex
  administration: #171.
- Steady state (#495, `docs/model-ir.md` "Steady-state resets"): a regimen on the **reset**, never a
  field on a dose; `nonmem-codes/v1` is a named set of source codes, never a default.
- Likelihoods: built-in continuous and censored kinds, the `distribution` library (#82,
  `docs/likelihood-library.md`), `mixed_likelihood`, `observed_lag_likelihood`,
  `hidden_markov_likelihood` (and chains shared by several endpoints, #386), `time_to_event` (#387, a hazard along the solve; #401, delayed entry under a declared `--entry-law`, recurrence, assessments, causes), `transform_both_sides`, `sample_size_scaled` and aggregate records
  (#188, #206, `validation/mbma`), declared per-record values (`record_value`, #329), and typed
  `custom` expressions with an optional declared `support` (#415). Each carries a typed
  `LikelihoodFamily` and declares its `ExpectedInformationSupport`. No arbitrary callbacks.
- `v1alpha1` to `v1alpha4` are read-only migration inputs; new output is always v1alpha5.
- Other grammar features, each with its section in the long form: `bounded_variability` (#109),
  model composition (#34, #317, `docs/model-composition.md`), authoring commands (`mantra model`,
  #59, #336, `docs/model-authoring.md`; every likelihood and model-event rule as text, #396) and the model map (#223, #334, `docs/model-map.md`), FREM
  with trajectories and categorical covariates (#212, #216, #302, `docs/frem.md`), clocks (#303),
  model-triggered events (#194, #326, `docs/model-events.md`), declared unit definitions (#240),
  state-dependent dosing (#197) and feed-forward networks: covariate effects and neural ODEs (#56, #103, `docs/neural-networks.md`).
- Beyond the ODE (#22, `docs/differential-equation-classes.md`): index-one `algebraic` variables, `delayed`
  states, `process_noise` (exact Kalman law, `--sde-step`), 1D `spatial_fields`; none combine.
- Lua model-structure macros (#19, `docs/model-macros.md`, `mantra model expand`): modules return typed
  operations and the result is an ordinary package; `--model-source` keeps them in a bundle.
- Arbitrary user code in a package is unsupported. Do not add partial
  shortcuts: implement the full capability and derivative contract or keep the rejection.

## Repo map

One line per crate. Before working in a crate, read its entry in
`docs/agent-context/repo-map.md`, which names its modules, commands, contracts and evidence.

```text
crates/
  mantra-types             shared primitive types, error types, quantiles
  mantra-exec              the execution layer (#17): the only crate that depends on rayon
  mantra-model             v1alpha5 grammar, compiler, ExecutableModelPlan, canonical hashing
  mantra-authoring         the typed model-editing operations (#59), status, explain, review
  mantra-model-text        `.mantra` documents to and from a package, diagnostics with ranges, formatter (#503)
  mantra-data              canonical event/data types, replication and bootstrap indices
  mantra-engine            kernels, likelihood, mode searches, simulation, diagnostics, derived metrics
  mantra-kernel-jit        optional: recorded kernel programs compiled by Cranelift (#425, research); fenced out of mantra-api and R
  mantra-kernel-cuda       optional: recorded kernel programs on a CUDA device (#425, #88, research); fenced like the JIT
  mantra-reference         independent scientific oracles; shares contracts, not algorithms
  mantra-manifolds         parameter charts, retractions, transports
  mantra-information       declared dense/Monte Carlo/matrix-free information operators
  mantra-geometry          spectra, rank, contribution, boundary and curvature reports
  mantra-identifiability   pre-/post-fit identifiability of a named information operator (#61)
  mantra-explore           slices, profiles and local sensitivity (#65)
  mantra-design            decision analysis (#66) and experimental design (#45, #49)
  mantra-frem              the FREM workflow: construct, report, simulate (#212)
  mantra-fit               optimizers, the one fit for every latent structure, uncertainty, samplers
  mantra-interop           rebinding and atomic, hash-verified run bundles
  mantra-jobs              the job contract and directory operations (#189, #289)
  mantra-lua               the one Lua sandbox (#19, #189); reached only by mantra-sites, mantra-macros and the CLI
  mantra-sites             remote execution profiles (JSON or Lua) and lifecycle (docs/remote-execution.md)
  mantra-macros            model macros (#19): a source document and Lua modules expanded to an ordinary package
  mantra-project           modeling projects: store, comparisons, decisions, figures, gc (#274)
  mantra-plot-spec         mantra.plot-spec/v1alpha2 and themes (#87); no model or renderer dependency
  mantra-plot              figure builders from typed artifacts (#87, #361, #363, #380), grouping (#441)
  mantra-predictive-check  VPC and NCA checks (docs/vpc.md, docs/nca-check.md)
  mantra-plot-render       SVG, PNG and HTML rendering, 3-D scenes
  mantra-tuning            tuning sweeps (#176)
  mantra-screening         model screening (#50), covariate score screen (#85), covariate search (#318, #365)
  mantra-postre            likelihood-surface covariate identification, draw bank (#318, docs/postre.md)
  mantra-evidence          model-integrated-evidence bioequivalence (#237)
  mantra-averaging         model averaging over a frozen set of fitted models (#322)
  mantra-geometric-residuals  shortest-distance residuals and the minimum-distance fit (#501, research)
  mantra-mmf               Model Master File evidence assembly: plan, ledger, packet (#328)
  mantra-effect-discovery  sparse-library effect proposals (#227, research)
  mantra-aggregation       aggregate contributions from an individual model (#207, research)
  mantra-discrimination    calibrated discrimination of a model pair (#238, research)
  mantra-qsp               QSP calibration across a protocol's experiments: contracts and compile path (#329)
  mantra-exchange          SBML import and export of a model package with a translation certificate (#329 slice 3)
  mantra-benchmark         mantra benchmark-fit, a strong-scaling probe (#86)
  mantra-document          the document catalog, layered checks, drafts and guided entry (#384)
  mantra-api               assembles the supported library surface
  mantra-cli               the mantra binary, a lib+bin writing through a Frontend; mantra project
  mantra-tui               the mantra-ui executable (#189, docs/tui.md); depends on mantra-cli, never the reverse
  support                  shared test source included by tests, not a crate
adapters/pharmpy/    git submodule (repo mantra-pharmpy): PharmPy adapter (`just check-pharmpy`)
agents/              git submodule (repo mantra-agents): the workspace agents and mantra-mcp (#335, #311; `just check-agents`)
bindings/r/          git submodule (repo mantra-r): R package, one function per CLI subcommand
publication/         git submodule (private repo mantra-pub): manuscript scaffold
schemas/             generated Draft 2020-12 JSON schemas
fixtures/            small canonical model/event inputs
examples/            the curated model example library (#236); a regression check, never validation evidence
validation/          checked-in machine-readable validation evidence, layered by scientific invariant
```

Dependency direction is acyclic. `mantra-types` is the base (`mantra-exec` sits directly on it;
`mantra-reference` never depends on it). `mantra-model`, `mantra-data` and `mantra-reference`
establish the scientific contracts; engine, manifold, information, fit, geometry and interop crates
build on them; `mantra-api` assembles the library and `mantra-cli` is the executable edge.

## Dev workflow

```sh
just check           # per-change gate: fmt, clippy -D warnings, cargo test --workspace, script checks.
                      # 6.5 min after an engine change; keep it cheaper than `just validation`
just schemas          # regenerate type-derived JSON schemas under schemas/
just schemas-check    # meta-validate schemas, detect drift, validate fixtures
just validation       # regenerate validation/ evidence (~16 min warm), then a gate that fails on any
                      # change a rerun makes to it; the project example needs the R package (`just check-r`)
just on-demand RECIPE # run an on-demand study on a clean committed tree and stamp what it wrote
just render           # re-render every README table from its reports (`just check-renders` checks them)
just coverage         # per-crate coverage and its ratchet (#174; slow, not in check)
just check-heavy      # recovery/uncertainty tests over ~10 s (the `heavy` profile, #313)
just examples-check   # the example library's quick regression tier (#236; not in check)
just check-agents     # the agents hub's offline tests against this tree's binaries and schemas (#335)
```

Try the CLI directly:

```sh
cargo run -p mantra-cli -- inspect-model fixtures/one_compartment_oral.model.json
cargo run -p mantra-cli -- simulate fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- fit validation/basic/fixtures/simple_initial.model.json validation/basic/fixtures/simple_population.events.json
```

- Before calling a change to `mantra-model`, `mantra-engine`, `mantra-information`, `mantra-fit`,
  `mantra-geometry` or the schemas done, run `just check`; if it touches the grammar, wire format or
  fixtures, also `just schemas-check` and `just validation`.
- `just check` stays a quick tier. A test over ~10 s in a debug build is `#[ignore = "heavy: run
  with just check-heavy"]`; any other ignored test is `#[ignore = "on demand: run with just
  <recipe>"]` and named `on_demand_*`. `check_test_rules.py` enforces this and that no doc comment
  holds a doctest. Run `check-heavy` before closing work on the paths it covers.
- A change to a CLI subcommand or flag reaches R through `just check-r` (not run by this repository's CI): it fails when
  `R/commands.R` was not regenerated, and every subcommand needs a parity case
  (`validation/r_cli_parity/`) unless it is `interactive` or writes a project store.
- `just check` runs the code-harmonization census (#339, `docs/code-harmonization-g3.md`). It fails
  on an unallowlisted wildcard arm over a catalog enum, an objective name written as a literal
  outside its owning constant, a prefix or suffix test for a naming convention, a schema identifier held by two constants, a crate missing from the
  repo map above and its long form, and a script optimizer list the catalog does not accept.
- A new on-demand recipe needs a class in `validation/on_demand.json`.
- Never edit `validation/dag.json` by hand (#499). After adding, removing or moving a line of
  `validation-serial`, run `run_validation.py . --update-plan`, with `--new LINE LAYERS` for a new one.
- If `just check` suddenly takes many minutes with high system CPU, look at `target/` first
  (`find target/debug -type f | wc -l`; healthy is ~10k files) and `cargo clean --profile dev`.

Each numerical primitive has one owner; reuse it:

- `mantra_model::cholesky` decides positive definiteness;
  `mantra_engine::prior_whitening::inverse_from_cholesky` inverts.
- `mantra_model::eigen` is the Jacobi eigensolver; `mantra_engine::dense` serves nalgebra callers.
- `mantra_model::gauss_hermite` builds every Gauss-Hermite rule.
- `mantra_types::quantile` gives quantiles (Type 7 by default).
- `mantra_types::math::log_sum_exp`, `mantra_model::special::erf` and
  `mantra_engine::diagnostics::refined_standard_normal_quantile` cover their functions.
- `mantra_data::replication` provides bootstrap indices.

CI is narrow (`docs/ci.md`): a pull request gets format, consistency, Clippy and a smoke run, and no
tests. `just check`, `just validation` and the other gates are local; don't assume one ran unless you
ran it. Release runs bill paid runners: ask the owner before starting one.

`main` here and in the other `mantra-opnca` repositories takes changes only through a pull request
(no approval required); a direct push is rejected. Work on a branch.

## Issue and roadmap hygiene

Work is tracked against the G0-G4/X roadmap tiers (`AGENTS.md`,
`docs/fim_riemannian_nlme_engine_scientific_development_spec.md` section 6) and the "MANTRA
Development" project (`gh project view 4 --owner jprybylski`).

- Every issue carries exactly one generation label (`gen:G0`, `gen:G1`, `gen:G2`, `gen:G3`, `gen:G4`, `gen:X`
  or `roadmap:unscheduled`) and one type label (`type:capability`, `type:validation`, `type:infra`,
  `type:research`, `type:docs`). New issues go on project #4 with matching field values.
- A defect that invalidates a delivered G0 contract or its evidence is `gen:G0`, and G0 is not
  complete while it is open. Other work belongs to the earliest tier it blocks.
- **Side discoveries**: file a tangential bug, open question or scope gap as a real issue in the
  moment. If unsure of its labels, apply `needs-triage`, add it to the project anyway and say so in
  the session's summary.
- Don't reclassify an issue's generation label without a trace (a comment or commit message).

## Testing philosophy

From [`validation/README.md`](validation/README.md): validation is a shipped artifact. A test must
fail under the plausible wrong implementation it targets; a finite/no-panic assertion is not
evidence for a scientific kernel. Evidence lives under `validation/`, layered by invariant.

- **Evidence tiers (#273)**: a study with smoke and full modes writes smoke output only to
  smoke-marked files (`reports/<stem>_smoke.json`, `assets/<stem>-smoke.<ext>`, `README.smoke.md`).
  Name outputs through `validation/scripts/evidence_tier.py`; `check_evidence_tiers.py` enforces it.
- **On-demand evidence (#279)**: commit the code, run the study on the clean tree with
  `just on-demand RECIPE` (it stamps `head` and `working_tree_dirty`), then commit the report. A
  study's README tables are rendered from its report by a script with a `--check`, and its verify
  script asserts what the prose states. `just evidence-age` lists reports by commits behind.
- **The drift gate (#174, #321)**: `just validation` ends in `compare_validation_reports.py --gate`,
  which fails on any substantive change the rerun made to committed evidence. Commit a change it
  shows (`just render` after it) or fix its cause. Don't run git while it runs.
- **Pinned environment**: every recipe's `python3` is `.venv` (`uv sync --frozen`). Run a script by
  hand as `uv run python3 ...` under the justfile's settings (`SOURCE_DATE_EPOCH`, one BLAS thread,
  `validation/matplotlibrc`).
- **Coverage (#174, #324)**: every crate holds at least 90% of its lines (`just coverage`,
  `coverage_ratchet.py`), or is listed under `needs_a_device` with the reason; raise a floor with
  `--update`, never lower one silently. Run it before closing work that adds a crate or a large module.
- **Optimizer benchmarks**: when an optimizer or preconditioner is added or made faster, update
  `validation/parallel/` and `validation/large_scale/`, confirm bitwise invariance between one and
  many threads, and rerun `verify_parallel_scaling.py` and `plot_parallel_scaling.py`.

## Conventions

- `adapters/pharmpy`, `agents`, `bindings/r` and `publication` are git submodules under `mantra-opnca`; `publication` is private.
  Don't assume they are checked out or current; change them in their own working trees.
- Commit messages are short, imperative-mood subjects with no body padding (e.g. `Introduce
  executable v1alpha2 model grammar`).
- Don't add unsupported-feature shortcuts; an explicit rejection is correct where the grammar
  document says a feature is unsupported.
- The Rust toolchain is pinned in `rust-toolchain.toml` (1.98.0); crate versions and shared
  dependencies are centralized in the root `Cargo.toml`.
