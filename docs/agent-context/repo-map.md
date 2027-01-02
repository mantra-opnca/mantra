# Repo map in detail

The long form of a section of [`CLAUDE.md`](../../CLAUDE.md), which holds the short one. Read this
before changing the code it describes; when a capability is added, record it here and add one line
to `CLAUDE.md`.

```text
crates/
  mantra-types        shared primitive types, error types
  mantra-exec         the execution layer (#17): the only crate that depends on rayon (`just check`
                       enforces it). `scope` runs a parallel region under a thread request (a nested
                       region inherits the enclosing pool); `map`/`try_map` run a leaf axis in index
                       order (`try_map` reports the lowest failing index); `map_outer` runs an outer
                       axis of tasks that fan out in turn (replicates, draws, points, candidates) on
                       independent workers. Thread counts are runtime policy and never change a result.
                       `reduce::Accumulator` is the one function a population's contributions are summed
                       through, in the order the policy's numerical mode declares (`strict`: left fold;
                       opt-in `relaxed`: fixed pairwise tree, last bits differ, named in the result), and
                       `backend` is the typed batch boundary a device backend would implement
                       (`docs/execution-contract.md`). `progress` is the live-status observer (#76), a
                       task context: a finalized `FitIteration` reports through `run_context::stamped`,
                       `map_outer` counts its tasks and silences what they report, and a few long serial
                       or flattened loops tick a `Counter`; nothing reads it back, so no result moves.
                       A population search reports its generations, run stops and polishes
                       (`SearchEvent`), a library call its stages (`stage`), and a shared core
                       names its iterations by its caller's `named_loop` (#417).
                       `recording` counts one run's work (#174): a `Recording` (and the engine's
                       `telemetry::Recorder`, `record`) is task context, so it reaches every worker the
                       run fans out to and nothing else; there is no process-global counting switch,
                       and no test takes a process-wide lock (`check_execution_layer.py`).
                       `split` (#480) prints where a run's batches spend their time, under
                       `MANTRA_BATCH_SPLIT`; a device is waited for between parts only then.
                       `background::spawn_service` is the one way library code starts a thread of its
                       own (#425): a named service outside every run, with no task context, that no
                       result depends on (the engine's background program compilers)
  mantra-model        v1alpha5 grammar, compiler, ExecutableModelPlan, canonical hashing;
                       `chart_coordinate.rs` (#507) is the one owner of what a fit's coordinate is: its
                       target by declared ids (`CoordinateTarget`), its chart with an exact inverse, the
                       stated scales a request writes (`CoordinateRange`, `ScaledValue`) and the refusal
                       of an old label, which prints the target to write instead
  mantra-authoring    model authoring (#59): the one typed operation vocabulary (`TransformOperation`,
                       moved from mantra-project), `apply_operations` under a `Gate` (`Compile` for a
                       project revision, `Load` for a file edit, which reports whether the result
                       compiles instead of refusing it), the structural diff and RFC 6902; `spec_text`
                       (#396) parses and prints the specs the declaration leaves take (structure,
                       imputation, level and occasion rule), which `show` prints; `grammar_text`
                       (#396) the schema-driven text form of a likelihood, a shared hidden chain and
                       a model-event rule; `review` (#336, v1alpha2 #407): the intent review, with
                       `review/references.rs` (the one reference walk: typed readers, completeness),
                       `review/law.rs` (each endpoint's law from its likelihood's parts),
                       `review/ledger.rs` (the coverage ledger) and `review/v1alpha1.rs` (legacy)
  mantra-model-text    models as text (#503, docs/model-text.md, `mantra dsl check|build|builds|fmt|export|
                       reference`): `syntax.rs` (lines, headings and rows with byte ranges; never fails),
                       `vocabulary.rs` (the headings; field names and words are computed from the grammar's),
                       `rows.rs` (one row through `grammar_text`'s per-field functions), `spellings.rs`
                       (the table of readable rows, each beside the fragment it means), `forms.rs` (reads
                       and writes by a line of it), `kinds.rs` (what a hole holds), `assemble/` (names first,
                       then the package as JSON with a map from model path to range; a file per group of
                       sections), `analysis.rs`
                       (`analyze`, the one entry point; the compiler's refusal placed by the draft status's
                       path), `format.rs` (source to source, only space moves), `export.rs` (read back to
                       the same canonical digest, or refused by path), `check.rs` (the report both forms of
                       `dsl check` print) and `reference.rs`, which writes
                       docs/model-text-reference.md from the table and `diagnostic.rs`'s `CODES`;
                       `tests/guide.rs` holds both pages to the reader. Beside the model:
                       `accessory_rows.rs` (the rows of requests, recipes and `Build`),
                       `settings.rs` (every `Fit settings` row beside its flag, held to the parser by a
                       test of `mantra-cli`, and the one order the values are resolved in),
                       `assemble/accessories.rs` (what they say, their findings kept apart from the
                       model's) and `builds.rs` (the targets, the one selection rule, running a build;
                       a prior's check, the macro expander and the FREM construction are asked of a
                       `Host`). `assemble/composition.rs` reads a `Composition` document and
                       `composition.rs` puts its models together through `mantra-model`'s `flatten`, each
                       read by the `Host`; `mantra-cli`'s `dsl_compose.rs` exports one with its models.
                       `extension.rs` (docs/model-text-extensions.md) is a heading a Lua module adds: its
                       registration, the rows a call stands for, and the map from each generated row back
                       to the cell it came from; the modules, `mantra.lua` and `mantra.lock` are
                       `mantra-cli`'s `dsl_extensions.rs`, with the three bundled modules beside it.
                       `plot/` (#516) reads a document that begins with `Plot` into a figure: `read.rs`
                       (rows), `tables.rs` (inline values, CSV cells, a report's rows), `layers.rs`,
                       `schema.rs` (a part of the figure format read field by field), `reports.rs` (the closed
                       list of a fit's tables), `reference.rs` and `examples.rs` (a document a geometry); what
                       it reads beside the text is a `PlotHost`'s, `mantra-cli`'s `dsl_plot.rs`.
                       `after_fit.rs` is what the `After fit` rows of a `Build` say; `mantra-cli`'s
                       `dsl_after_fit.rs` plans, draws and reports them, and is `mantra dsl figures`.
                       Depends on `mantra-authoring`, `mantra-model`, `mantra-plot-spec` and `mantra-types`
                       alone; the host is `mantra-cli`'s `dsl_build.rs`, which also writes a build's
                       directory and `manifest.json`. `dsl_fit.rs` is `mantra dsl fit`: the build,
                       then the fit command it prints, run as typed. `dsl_bundle.rs` is the way back from a run
                       (`dsl export --bundle`, `dsl restore`; `export/beside.rs` here writes the sections),
                       `build_record.rs` what a bundle keeps of the build (`--build-record`, `--keep-source`),
                       and `dsl_coverage.rs` the inventory docs/model-text-coverage.md is printed from.
                       `validation/model_text/` is the evidence
  mantra-data          canonical event/data types built on mantra-types
                       and the CSV binding (docs/data-binding.md); `dataset_codes.rs` (#495): what a source's
                       steady-state, rate and missing codes mean, and the named convention set; `adppk/` (#428, docs/adppk-import.md): a
                       declared CDISC ADPPK request expanded once into an ordinary profile and a
                       normalized table (`expand.rs`, `rows.rs`), then `bind_csv_with_definitions`
                       unchanged: never a second binder. `state.rs` is the one total state table and
                       `rules.rs` names every rule with its guide section; a new reading is a rule
                       there, never a branch elsewhere. A below-limit row marked missing is censored
                       only by a declared rule, and a repeated amount is never a dose. ADaM conformance
                       is never evaluated or claimed. `validation/adppk_binding/` is the evidence
  mantra-engine        analytical/matrix/ODE kernels, likelihood, modes, simulation, diagnostics;
                       `geometric.rs` (#501): a curve from its knots with its own error, the nearest
                       point by branch and bound with a stated gap, and the law `exp(-d^2 / 2 s^2) / Z`
                       with moving panel edges on every carrier; `geometric/records.rs` adds the knots
                       to a subject and scores its records; `geometric/measure.rs` (#512) gives a
                       record's distance and probability, for `diagnostics` and
                       `mantra-geometric-residuals` alike;
                       `diagnostics/` (#512): one report for every model. `availability.rs` says from the
                       plan what a model does not define, `units.rs` what is independent (a subject, a
                       group), `residuals.rs` PRED to CWRES and NPDE over a unit, `single_level.rs` and
                       `structured.rs` the two evaluations it reads, `joined.rs` the one builder, and
                       `scored_together.rs`, `mixture.rs` and `frem.rs` the sections of the models
                       whose records have no residual of their own;
                       `effect_variability.rs` (#508): an effect's variability on the natural scale, read
                       from the model's declarations and never from an effect's id, else unavailable with why;
                       `steady_state.rs` (#495): the periodic state a steady-state reset sets, on every
                       carrier, and the refusals of what has none (`mantra-reference`'s is the oracle);
                       `derived_metrics` (#64, #255; docs/derived-metrics.md): request v1alpha2 (v1alpha1
                       read losslessly), declared series, typed outputs (indicator, count, censored event
                       time, series, episodes), exact tails, EBE sources; `validation/derived_events`
                       `kernel_program` (#425, research, docs/execution-contract.md): one subject at
                       many latent vectors, bit for bit the per-subject functions (`ValueProgram`,
                       `FirstOrderProgram`, `SecondOrderProgram`, `SubjectValue`, a named
                       `ProgramRefusal`); `step_program`, `staging` and `compiled` are the recorded
                       one-compartment step, its two stages and the driver a `ProgramBackend` runs
                       (`tape_program`: a `generic_ode` tape run as its recorded program inside
                       a solve, for work run in a `TapePrograms`, at first and second order;
                       `higher_order_steps` and `higher_order_tapes`: the third- and fourth-order
                       closed-form steps and tapes, compiled on a background thread once a process
                       installs a back end; the `mantra` binary installs both; a tape with network
                       calls as loops over the weights, `mantra-model`'s `tape_loops` recording and
                       `lanes::looped` fold);
                       `virtual_population` (#470, docs/virtual-population-events.md): the events of a declared
                       request's arms and covariates, every draw keyed `(seed, subject, covariate)`, and
                       its report; `mantra generate-events` (not `mantra-qsp`'s VPops);
                       `residual_term` (#448): a subject's records differentiated in the residual
                       parameters alone at held predictions, the M-step's where nothing else moves, and
                       (`HeldPredictions`, #480) its value there, Gibbs' residual walks';
                       `moved_pass` (#480): a draw's observation term over the fixed effects the
                       M-step's surrogate moves, the joint pass's own bits, or the joint pass itself;
                       `contracted_adjoint` (#455): the declared contracted-adjoint pass of one subject,
                       its refusals by name (`refusal`), over `mantra-model`'s `tape_contracted`, and with no
                       direction the checkpointed adjoint on the explicit steppers (`ExplicitAdjoint`, #55);
                       `factored_joint` (#434): the declared factored joint pass, its refusals by
                       name (`refusal`) and its composition through the individual values;
                       `rodas4_jet_sparse` (#165): `rodas4_jet`'s stage matrix over the compiled
                       pattern of the state Jacobian, the dense route's bits; `rodas4_jet`'s
                       `drive_values` (#425) is its value-only solve, the first-order one's bits;
                       `tsit45_jet` (#434): the declared explicit Tsitouras 5(4) stepper over the
                       physical jets, every step decided by the state's value alone, and its
                       entry points for `vern7_jet` (#437); `explicit_flat` (#437): the explicit
                       pairs' drive over the jets' flat entries (the carrier drive's bits where a
                       recorded program is in force), the Verner 7(6) tableau and the lane drive
                       (`drive_lanes`: a subject's points, each lane its own steps and its own
                       scalar bits, reached from `ode::simulate_subject_ode_forward_second_order_lanes`
                       and `lane_passes::joint_gradient_hessians_at` under `--lanes`)
  mantra-kernel-jit    optional (#425, research): recorded scalar programs compiled by Cranelift
                       (`CompiledProgram`, `loops.rs` for a program with loops, the `Cranelift` back end
                       of the engine's kernel programs), held to the interpreter's bits. The only crate
                       with a code generator among its dependencies; nothing `mantra-api`,
                       `mantra-cli`'s library or the R package
                       reaches depends on it (`check_optional_backends.py`, in `just check`). The
                       `mantra` binary links it (default feature `kernel-jit`) and runs it wherever it
                       holds the engine's bits; `MANTRA_KERNEL_JIT=off|stats`. Its heavy tests hold
                       every order to the walk's bits; `validation/kernel_program/` is its measurement
  mantra-kernel-cuda   optional (#425, #88, research): recorded scalar programs on a CUDA device.
                       `emit.rs` writes a program as text that is both C and CUDA C++, one statement per
                       operation; `math.h` is the pinned `libm`'s functions ported operation for
                       operation (a change of that pin is a change here); `device.rs` compiles with
                       NVRTC (`fmad=false`) and runs it over many points. The runtime is found when a
                       program runs, so the crate builds anywhere and refuses by name without a device.
                       The contract is the interpreter's bits or a refusal: `tests/host_bits.rs` holds the
                       text compiled by the host's C compiler, `examples/gate.rs` the device. The only
                       crate that may name `cudarc` (`check_optional_backends.py`).
                       `ode.rs`, `ode_drive.h` and `ode_lanes.rs` are the explicit `generic_ode`
                       stepper around a generated right-hand side, `DeviceOdeSolver` its back end of
                       `mantra-engine`'s `ode_batch.rs` (`--device cuda`; `tests/installed.rs` holds
                       each workload to the engine's bytes); `sweep.rs`, `sweep.h`, `gradient*.rs`
                       and `gradient_drive.h` are the checkpointed adjoint's backward pass (#484,
                       `tests/host_sweep.rs`, `tests/host_gradient.rs`);
                       `nvrtc.rs` finds the compiler of any
                       toolkit from 11.0 on. `value.rs`, `value_drive.h` and `value_device.rs` (#480)
                       are the back end of `mantra-engine`'s `value_batch.rs`: whole items, random
                       effects in and the observation term out, over records uploaded once; a new
                       residual law or kernel is recorded from the engine there, never written here
                       (every closed-form kernel but transit absorption, #504; a simulation's
                       predictions too). `effects.rs`, `effects_drive.h` and `effects_device.rs` (#480)
                       are the contracted adjoint's pass over the random effects, a subject a lane,
                       resets swept: the back end of `mantra-engine`'s
                       `contracted_adjoint/batch/effects.rs`, which a `LaplaceContinuous` fit by
                       `lbfgs` or `bfgs` takes (`tests/host_effects.rs`).
                       `mantra-engine`'s `ode_batch/terms.rs` (`batched_terms`) is how the commands
                       whose items are observation terms reach it, `tests/installed_values.rs` holds
                       each to the engine's bytes, and `--device cuda` installs both back ends on
                       one device (`Installed::with_values`);
                       `records.h` (#480) scores a `generic_ode` lane's records where its solves reach
                       them, one number back an item: `ode_batch/records.rs` makes the table and the
                       scoring (a residual law's term, `mantra-model`'s `read_out.rs` for an output),
                       `observation_nll_at_eta` asks for the answer, and a set of records is trusted
                       only after its first item had the engine's bits. `conditional_sampler`'s
                       `sweep_together` is SAEM's and Gibbs' sweeps in such batches (Gibbs' chains in
                       step there, `run_chains_in_step`, and its population blocks' readings of
                       every subject, `mantra-fit`'s `gibbs.rs`, `read_populations`)
  mantra-reference     independent scientific oracles; shares contracts, not algorithms;
                       `reported_information.rs` (#51) integrates it over every reported pattern under a limit;
                       `marginal_information.rs` (#53) is the exact marginal's value, score and observed
                       information over any stacked latent vector, by quadrature and by importance sampling;
                       `population_reduction.rs` (#446) is a linear mixed model's law, score, information
                       and divergence in closed form, and a scalar record's marginal law on a grid;
                       `gp_flow.rs` (#337) is a linear law with one shared Gaussian field: posterior, evidence,
                       mean-field gap and nuisance-adjusted information by dense algebra
  mantra-manifolds     parameter charts, retractions, transports, manifold primitives; `second_order_path.rs`
                       (#445): the adaptive Dormand-Prince path of `x'' = a(x, x')`;
                       `tangent_geodesic.rs` (#446): the geodesic equation's forcing from a field of
                       tangent rows `T` with `G = T'T`, by a stencil with its own error
  mantra-information   declared dense/Monte Carlo/matrix-free information operators;
                       `checkpointed_adjoint.rs` (#329 slice 5): a fixed-effects plan's records'
                       gradient by one backward solve per subject, summed in the policy's order
                       (`--ode-gradient checkpointed_adjoint`, docs/execution-contract.md);
                       `contracted_adjoint.rs` (#455): the Laplace gradient's terms from one
                       forward solve and one backward sweep (`--ode-gradient contracted_adjoint`);
                       `declared_limits.rs` (#51, docs/observation-limits.md): the expected information of
                       records reported under declared lower limits, by the Laplace closure's virtual
                       subjects or adaptive Gauss-Hermite quadrature (designs) or a batched score outer
                       product (every fit's report), with the shift its scores' mean gives an estimate;
                       `event_time_information.rs` (#57): the expected information of an event time given
                       the random effects, by quadrature along the solve; `kind_support.rs` (#512): which
                       kinds a model has a value of, decided before a solve and listed by a refusal
  mantra-geometry      spectra, rank, contribution, boundary and curvature reports; `laplace_adequacy.rs`
                       (#252) and its opt-in `laplace_information.rs` (#53)
  mantra-identifiability  pre-/post-fit identifiability (#61): null/weak/informed directions of a
                       *named* information operator, point audit, bounded alternative-solution
                       probe; never an unqualified "identifiable"; `structural.rs` (#329 slice 5,
                       `mantra structural-identifiability`, docs/structural-identifiability.md):
                       Sedoglavic's exact rank test over a prime field, the noise-free question,
                       its own report and algorithm
  mantra-explore       parameter-space surface exploration (#65, docs/surface-exploration.md): slices and
                       nuisance profiles over a declared, named evaluand (`mantra explore`), and local
                       parametric sensitivity (`mantra explore-sensitivity`); a plan with no random
                       effect is explored as `FixedEffectsLikelihood` (#410), and a caller's own
                       objective is the `supplied_objective` evaluand, and a caller's own scalar the
                       `supplied_quantity` evaluand, never minimized, both run only through
                       `explore_surface` (#329); Morris elementary effects (`morris.rs`, the `morris`
                       design, trajectory or radial, and its summary, slice 4)
  mantra-design        decision analysis (#66): choose dose/interval/banded policy against criteria;
                       decisions bind into event scenarios, never into model parameters;
                       `pareto_search.rs` (#350): `pareto_optimize`, a nondominated archive by
                       `mantra-fit`'s `pareto.rs` inside each discrete branch, scored as ordinary candidates,
                       with fresh-draw verification and a choice reported apart;
                       a VPop as the population layer (#452, `virtual_population.rs`, reads
                       `mantra-qsp`'s ledger and VPop by digest; weighted criteria and gradients)
                       and experimental design (#45, #49, `sampling`, docs/experimental-design.md): a
                       separate artifact from decisions. Declared population information (default: the
                       exact Laplace expected information by Monte Carlo on draws common to every
                       candidate, a draw whose conditional mode is near a fold (#271's audit) failing; or
                       `mantra-information`'s reusable FO Fisher-Rao law, `first_order_marginal.rs`),
                       D/A/c/Ds/compound criteria with chart and nuisance treatments, Bayesian/robust
                       worlds, windows/spacing/fixed/optional samples and budgets as product charts on
                       `rtr_core`, groups and allocation (relaxed, rounded, exchanged), PopED/PFIM
                       certificates and simulation-estimation, a kept grid at declared doses
                       (`comparators.dose_axis`, #429), samples with a declared `lloq` under the one
                       operator that reads it (#51, docs/observation-limits.md). Under an `analysis_prior` (#383): the criterion
                       of `Q = I_L + P_A` (`problem.rs`), MAP replicates with `posterior_local` SEs, a
                       keyed `generating_prior`, a declared `truth.structure`, posterior decisions
                       (`decision.rs`: local Gaussian, or a qualified sample by the declared `nuts` or
                       `metropolis-gibbs` from `posterior_study.rs`), redundant pairs refused or listed as `prior_split`;
                       `validation/design_*` and `validation/bayesian_design/` are the evidence
  mantra-frem          the FREM workflow (#212, docs/frem.md): `construct` (a base model and declared
                       baseline covariates to a FREM package through the authoring vocabulary, with a
                       record of what the data held), `report` (conditional coefficients, remaining
                       variability and contrasts per covariate subset, delta-method and draw
                       uncertainty; #380: `--bundle`, and opt-in `retain_draws`, each quantity at every
                       draw as `mantra.frem-contrast-draws/v1alpha1` NDJSON named by digest with failed
                       draws kept as lines, and `joint_covariance`); `mantra frem construct|report|simulate`
  mantra-fit           Euclidean, Fisher, natural-gradient and Riemannian optimizers;
                       uncertainty simulation. One catalog, run context, line search,
                       trust-region controller, coordinate layout and uncertainty pipeline
                       (docs/extending-optimizers.md, docs/extending-parameter-blocks.md).
                       One fit for every latent structure (#185, `any_fit.rs`): `mantra fit` routes
                       a plan by `mantra_engine::latent_structure` to its structure's fitter
                       (occasion, group, group chain, group+occasion), stepped by an optimizer the
                       structure lists (#314, #494: `rtr`, the line searches,
                       `structured_line_search.rs`, and the three population searches,
                       `global_search/structured.rs`; which reach `rtr`'s optimum and which are slow is
                       `validation/structured_optimizers`; a line search or group LASSO that stopped at a
                       variance it carried to zero asks the objective, `collapsed_variance.rs`); a
                       structured fit's closing compares two starts per block and resumes from
                       lower modes (#400, `structured_two_start.rs`; single-level: `two_start.rs`,
                       `episode.rs`); each
                       result keeps its own type
                       behind a `latent_structure` tag (`AnyFitResult`) that every reader routes by;
                       `conventional_trust_region.rs` (#413): `rtr`'s declared Coleman-Li step over a
                       box, resolved by the population searches' box resolver (`chart_box.rs`), taken
                       by `trust_region.rs` on every structure and by `rtr_core`;
                       `variational/` (#55, #177, research, docs/variational.md): the bound and its
                       gradient (`objective.rs`), the posterior families (`family.rs`), each
                       subject's search (`posterior_search.rs`), the declared schedules (`fit.rs`),
                       and the amortized stage (`amortized.rs`) with its attention encoder
                       (`encoder.rs`) and that encoder's own reverse tape (`encoder_tape.rs`), the frozen
                       read with its checks and forecast (`read.rs`, #488), and `global_field/` (#337,
                       research, docs/gp-flow-geometry.md): one uncertain correction of an ODE shared by the
                       population, its feature map, bound, natural-step fit and information;
                       `pareto.rs` (#350): the epsilon-constraint traversal of several smooth objectives
                       by an augmented Lagrangian around the unchanged `rtr_core`, and the dominance and
                       duplicate rules of an archive;
                       `coordinate_listing.rs` (#507, `mantra model coordinates`): what a fit would step
                       and the limits a box or search request resolves to, by the fitter's own resolver,
                       with nothing evaluated;
                       `held_zero_form.rs` (#494): a plan with effects held at zero run on the model
                       without them (`mantra-model`'s `held_zero_form.rs`) and its result put back;
                       `block_schedule.rs` (#177): alternating blocks of `bfgs`/`lbfgs` on the
                       unchanged objective; `expectation_maximization/`: the M-step that ITS, SAEM,
                       importance EM and the variational stage share, and (#494) the single-level form
                       the stages and samplers run a structured plan in: `occasion_replicas.rs` (a copy of
                       the block for each occasion or period), `group_units.rs` (a root group as one
                       subject, scored by `mantra-engine`'s `subject_unit.rs`); `joint_structured.rs`:
                       `joint-simultaneous` stepping that form, its end point reported by the
                       structure's own fitter; `population_prior/dirichlet.rs` and `ordered_normal.rs`:
                       the priors of class weights and of an ordinal covariate's thresholds
  mantra-interop       rebinding plus atomic, hash-verified run bundles
  mantra-jobs          the job contract (#189, docs/job-contract.md): the three records of a job directory, the
                       state as a function of the files present, the bounded progress tail, the jobs root rule,
                       and (#289) the directory operations (`directory.rs`: create, list, resolve, cancel,
                       reconcile, the `job-status` report). The supervisor is `mantra-cli`'s `jobs_cli.rs`: a
                       hidden `supervise-job` arm started detached by `mantra job submit` and `mantra project
                       submit`, which inject nothing scientific; `mantra job list|status|attach|cancel|reconcile`
                       read and request, and `validation/jobs/` holds the byte-identity evidence;
                       `job submit --dry-run` prints `mantra.request-preview/v1alpha1` (the fit arm's own
                       pre-fit resolution, `mantra-cli`'s `preview.rs`) and creates nothing
  mantra-sites         remote execution (#189 Stage 4, docs/remote-execution.md), reached from the CLI only (a
                       test holds it): `mantra.execution-profile/v1alpha1` (transport argv, staging, the site's
                       `mantra`, manager templates and status table, or none; no secret is a field), optional
                       sandboxed Lua 5.4 hooks by digest (`hooks.rs`: no io/os/require/load, instruction and
                       memory limits), a whole profile in one Lua file (`lua_profile.rs`, hooks API 2:
                       `resources(job)`, `header(job)`, resolved to the same typed profile and kept in the
                       job directory), and the lifecycle (`lifecycle.rs`: `site check`, `job submit --profile`,
                       `sync`, `cancel`, `retrieve`, `reconcile`). A remote job is the same job directory plus
                       `remote.json` and `remote-status.jsonl`; any answer to a submission that is not an
                       acknowledgement (an elastic site's refusal included) is checked by asking the manager
                       for the job by its name, never by its wording and never by resubmitting, and the site's
                       word is never an outcome before the exit record is back.
                       `validation/remote_execution/` (a fault-injecting fake manager every commit; Slurm in
                       Docker over ssh on demand, `just on-demand remote-slurm`)
  mantra-lua           the one Lua 5.4 sandbox (#19, #189): `Sandbox` (no io/os/load/require, a memory limit, an
                       instruction budget a call that `pcall` cannot catch), `Determinism::Ordered` (sorted
                       `pairs`, no chance, no address written) and the JSON crossing (`lua_of`, `json_of`). Only `mantra-sites`,
                       `mantra-macros` and the CLI may reach it (a CLI test holds the dependency tree)
  mantra-macros        model macros (#19, docs/model-macros.md, `mantra model expand`, `--model-source`): the source
                       document and its pinned files (`source.rs`), a module's declaration and typed arguments
                       (`module.rs`), and the expansion with its report (`expand.rs`): each call's operations
                       applied one at a time by `mantra-authoring`, namespaces and `changes` held, the whole run
                       twice; the CLI arm is `macro_cli.rs`. `validation/model_macros/` holds the fixtures
  mantra-project       modeling projects (#274, docs/project-contract.md): content-addressed manifests, the
                       derivation vocabulary, the `afp1` fingerprint, the run record, the step directory, and (#288)
                       the local store (`store.rs`: objects by fsync+rename made read-only, manifests written once,
                       refs under a compare-and-swap on `lock`), registration, bundle ingestion/materialization and
                       the registrar (`register.rs`), the copy harness (`steps.rs`), and (#290) comparisons and
                       decisions over exact attempts (`comparison.rs`: nine eligibility checks recorded as the values
                       they compared, a ranking and an uncertainty verdict, failed and indeterminate candidates kept
                       in the counts, subject terms with failed subjects in the denominator; #316: a group-level
                       fit's units as terms, the factor partition holding where one fit's partition refines the
                       other's, group differences over the join of the partitions; `decision.rs`: a frozen
                       universe, exclusions, rationale, nothing removed), the run table (`run_table.rs`) and the
                       archive with `withheld` and `external` as the fourth and fifth payload states (`archive.rs`);
                       `validation/project/fixtures/store` is a committed project with one comparison and decision;
                       and (#274's worked example) recorded transforms (`transform.rs`, typed operations or a named
                       RFC 6902 patch, compiled before anything is written), compositions and imports (`authoring.rs`),
                       warm starts by declared transfer (`transfer.rs`), data corrections with the staleness report
                       (`correction.rs`) and the lineage listing (`lineage.rs`); `validation/project_example` runs the
                       issue's nine workflows as one project under `just validation`, R driving the seventh;
                       `built.rs` (#503): a build of a `.mantra` document as revisions, one for the model as
                       written and one for each recipe's result, a known one used again by its bytes,
                       derivation, sources and construction data and never by a label;
                       and garbage collection by reachability (`gc.rs`, `mantra project gc`): run outputs only,
                       refs/comparisons/decisions/leases as roots, a `collected` payload state, `gc.lock`;
                       and (#87) theme records, plotsets and figures (`figures.rs`: `thm:`/`pls:`/`fig:`, a
                       figure's id covering all but its exports, lifecycle forward only by supersession,
                       plotsets and figures as gc roots; #380: a plot's named `checks` read as
                       `{"summary_of": NAME}`, and `omitted` plots with their reasons, both skipped when empty
                       so recorded ids do not move); the rendering, verification and resolution are
                       `mantra-cli`'s `figure_cli.rs` (`mantra project render-plotset`, `verify-figure`, ...,
                       docs/plotting.md section 6; `validation/plotsets`); `starter-plotset --kind
                       fit-diagnostics|covariate-frem|covariate-search` (#380) writes a plotset from the
                       project's runs and lists what the inputs cannot supply in `omitted`, never silently
                       (`validation/covariate_plotset`, `tests/covariate_plotset_cli.rs`), and `starter-kinds`
                       lists the kinds and inputs from the one table the starters refuse by; a rendering's
                       `--bind` (#466) is recorded in `plotset.bindings`, part of what makes a figure
                       current, so each set of bindings has its own line of figures;
                       `find.rs` (#467, `project find`) lists the projects under a directory, never
                       searching a store's own directories or an archive; a new store directory is added
                       to its `STORE_DIRS`
  mantra-plot-spec     `mantra.plot-spec/v1alpha2` (#87, docs/plotting.md): tables with record identity, layers
                       (geometry, mapping, role, recorded stat, interval definition with its qualification),
                       scales, facets, notes, provenance, versioned extensions refused by name; v1alpha1 a
                       read-only migration input and the per-panel flat view the terminal draws; themes
                       (`mantra.plot-theme/v1alpha1`, resolved by JSON merge patches) and the rendering record.
                       Depends on no model, engine, builder or renderer crate (a test holds it)
  mantra-plot          the builders (#189, #87): typed artifacts in, figures out, every record state its own
                       layer, nothing dropped silently; recorded statistics (`stat.rs`: histogram, KDE with
                       declared bandwidth/boundary, ECDF, box, QQ, seeded jitter; quantiles are
                       `mantra_types::quantile`, Hyndman–Fan 1-9), the catalog from general geometries
                       (`distribution.rs`), forest/correlation/spectrum of an uncertainty report with its
                       qualification on every interval, and the capability traits + `ExtensionDrawer`
                       extension fixtures (`source.rs`, `tests/extension.rs`); typed vector layers (#363,
                       `vectors.rs`: `VectorLayerSource`, every row's state kept, id-only selection, `raise`
                       through `mantra_model::cholesky` restricted-then-raised or projected; `vector_sources.rs`:
                       an exploration's differentials (a tensor grid's `grid_differential` drawn over its own
                       surface by `plot slice --vectors`, joined by point id), a geometry report's tangents,
                       steps and eigenaxes; `mantra plot vectors`, `validation/vectors`); surfaces (#361, `surface.rs`:
                       `SurfaceGridSource` with typed sample states, a hole never filled; `surface_sources.rs`:
                       an exploration's tensor grid, a decision report's declared grid, a sampling design's kept
                       grid (#372) and that grid kept by dose (#429, `--x dose`); `mantra plot surface`,
                       `validation/surfaces`); covariate analyses (#380, docs/plotting.md "Covariate
                       analyses"): `covariate_effects.rs` (FREM, PostRe full-model and selection contrasts as
                       one row type; series by method and estimand, a shared row only where covariate, value,
                       reference and scale agree; forest, ridgeline of retained draws, both combined, profile;
                       an interval never implies a distribution), `covariate_search.rs` (path and candidates
                       of a search, stepwise search or screen in fixed status order; LASSO and projection
                       paths), `covariate_correlation.rs` (observed covariates, a FREM joint block),
                       `posterior.rs` (#487: a posterior sample's retained draws by chain, read under their
                       digest, the diagnostics named by the sampler's own coordinate),
                       `qsp.rs` (#329: a QSP fitted view, a panel per experiment and endpoint, held-out
                       records and every record state their own layers; `mantra plot qsp-fit`),
                       `vpc::vpc_pair_figure` (two summaries of one check as a stratum by model grid, refused
                       unless request, events, endpoint and strata agree), a log y axis on a VPC (#395,
                       `VpcFigure::y_transform`); `mantra plot covariate-effects|
                       frem-variability|covariate-search|covariate-correlation`, `plot vpc --against`;
                       `event_process.rs` (#401): the panels of an event-process check;
                       `placement.rs` (#486): a statistic among its replicates and a unit among its own
                       simulations, drawn alike for the NCA and derived-metric checks; `decision.rs`
                       (#350, `mantra plot decision`): a `pareto` report's candidates by the report's own
                       status, by objective, by decision or in parallel;
                       colour and panels by named variables (#441, `grouping.rs`: a figure column,
                       else the record identity joined to the events' covariates, dose groups and
                       the model's occasions; `regroup` forms a statistic per group; the CLI's
                       `GroupingArgs` on every record-level `mantra plot`, `validation/grouping`)
  mantra-predictive-check  predictive checks (#87, docs/vpc.md): `mantra vpc` reads a fit, the observed events and
                       a simulation of the fitted model (`simulate --fit`, model hash checked, grid records left
                       out) and summarizes each replicate first, then across replicates: binned (edges, equal count,
                       distinct x) or binless (kernel-weighted quantiles; additive quantile regression by `microlp`
                       with quantreg's penalty), prediction and reference correction, censoring alike on both sides,
                       every denominator kept (#393: PRED formed only for a corrected check, so an uncorrected one
                       reads occasion, group, mixture and model-events plans, the last with no design dose time),
                       an optional declared record selection (`selection.rs`: time window,
                       dose number, baseline covariates; read from the design only, left-out records counted by
                       reason; never on observed values), strata in the request's order (breaks, declared
                       `levels`, then as met) with an opt-in `missing: stratum` last (#380; default refuse); a discrete endpoint (#394: a
                       mixture of point masses and discrete distributions included) by category proportions (`categorical.rs`; binned, or binless by
                       kernel proportions or a symmetric penalized multinomial logit, `multinomial_spline.rs`), an
                       event time by Kaplan-Meier curves (`survival.rs`) or, by its process, the curves of delayed
                       entry, recurrence, competing causes and assessments (`event_process.rs`, #401,
                       `validation/tte_processes`), a hidden-Markov endpoint as continuous or, every
                       emission discrete, categorical; a mixture with a continuous component as continuous with
                       atom fractions; a corrected check of a non-single-level plan by a declared
                       `reference_prediction` (#405, `records::with_reference_predictions`, the engine's
                       `hidden_markov_decoding::chain_reference`); decoded states by state occupancy
                       (`state_occupancy.rs`, `decoded_replicates` or `drawn_paths`); a FREM model against a
                       `frem simulate` report (`frem.rs`, joint covariates checked as variables); derived metrics
                       (`derived.rs`: series and metrics in the derived-metric vocabulary, computed per subject on observed
                       and simulated visits by `sampled_profile::metrics_on_visits`, the planned design's own visits on the
                       simulated side, a terminal event ending follow-up) as a series VPC, cumulative incidence (Kaplan-Meier
                       or Aalen-Johansen, `incidence.rs`), responder shares, quantiles over subjects, or (#486) each
                       subject among its own simulations and each statistic among the replicates'
                       (`comparison.rs`, the one keyed comparison, which the NCA check shares);
                       `statistic: at_least` for ordinal responders.
                       `validation/vpc`: NumPy/HiGHS and pure-Python oracles every commit (the decoder too,
                       `vpc_latent_evidence.py`), R `vpc` and
                       `quantreg::rqss`, and the logit against `mgcv::gam`, on demand. `mantra nca-check`
                       (`nca.rs`, docs/nca-check.md): one declared NCA recipe on every observed profile and the same
                       profile in each replicate, below-limit rule applied once before any provider, each metric from
                       MANTRA's sampled reducers (`derived_metrics::sampled_profile`) or opnca run as a bounded
                       subprocess (`opnca.rs`); `validation/nca_check`: a NumPy oracle every commit, opnca and PKNCA
                       on demand
  mantra-plot-render   SVG written by MANTRA and the same SVG rasterized to PNG by resvg with the bundled DejaVu
                       Sans (#87): one drawing path, byte-reproducible, provenance in `<metadata>`, footer and
                       watermark (a lifecycle state's mark from the theme), a project figure's id in the SVG
                       metadata and a PNG `tEXt` chunk; `mantra plot`; plotters measured, not used
                       (`validation/plotting`); a 3-D scene (#361, `surface.rs`): the declared display map
                       and camera, clipping to the box in 3-D, the height-field painter's order (exact,
                       no depth buffer), the underside shaded (`two_sided_v1`), axes on the box's outline,
                       `--view top-down`, a frame drawn alone (`--frame`, `mantra plot frames`); vector and
                       point layers lifted onto a surface (`lift.rs`: pieces cut at grid lines, diagonals
                       and triangle planes, painted beside their triangles, hiding read from later
                       triangles' coverage; `plot surface --vectors`); and the
                       self-contained HTML page (`html.rs`, `viewer/`): poster SVG, top-down view, summary,
                       data and CSV, and MANTRA's own viewer painting the scene model's triangles by the
                       same rules (`--format html`; browser tests on demand)
  mantra-tuning        tuning sweeps (#176, docs/tuning.md): the request and its closed target list
                       (`request.rs`, `targets.rs`), the in-memory plan and the freeze (`plan.rs`),
                       scoring through the comparison's own loader (`scoring.rs`), the pure selection
                       rule and stopping test (`selection.rs`) and the report with its comparison,
                       decision and outcome digest (`report.rs`); the driver is `mantra-cli`'s
                       `tuning_cli.rs`, the manifests `mantra-project`'s `tuning.rs`
  mantra-screening     population-aware model screening (#50, docs/model-screening.md, maturity
                       `research_fixture`): a typed request over a shipped mechanism catalog (`catalog/v1.json`),
                       canonical candidate enumeration through the authoring operations and composition
                       (`candidates.rs`, deduplicated by semantic hash, every derivation kept, `dry_run`), the
                       evidence stages (`stages/`: feasibility, local and population geometry, fit, uncertainty,
                       held-out and in-sample predictive checks, stability arms), the local Fisher-Rao quadratic
                       separation of predicted laws (`separation.rs`), the pure policy, whose rules are levers the
                       request declares (`PolicySpec`, resolved into `PolicyLevers`: separation law, class
                       blocking, nested parsimony over the catalog's `nests_in` (`nesting.rs`), separated
                       extensions, uninformed extensions reading the separation, stability arm rule, and the
                       declared quantities `nested_extension_band` and `extension_equivalence`), each switch filled
                       where undeclared by an optional named preset `v1`..`v6` (the configurations the
                       campaign evaluated in turn, once versions), every decision recording the preset and
                       every lever; and its two baselines
                       (`policy.rs`), checkpoints (`resume.rs`) and project recording (`project.rs`);
                       `mantra screen-models`, the one command whose fit settings live in the request;
                       and (#85) covariate screening by a score test at a fitted null (`covariate_score/`,
                       `mantra screen-covariates`, docs/covariate-screening.md): candidate terms written by
                       `add_covariate_term` with coefficients at zero (a `bounded_variability` parameter's on
                       its chart, #299), scored at a null of any shape (single level under Laplace or AGQ,
                       mixture, occasion, group; `score_shapes.rs`, #300) against a declared information
                       (default the Laplace expected score outer product, adjoint path; a virtual subject the
                       audit flags kept and counted, unqualified past a 1% share of the information, #366)
                       by `mantra-information`'s `score_test.rs` (efficient score, Schur complement from
                       `efficient_information.rs`, robust statistic, chi-square from `mantra_model::chi_square`),
                       refused/failed/unqualified candidates counted, a declared gate over the family, spline
                       attribution, opt-in post-selection confirmation fits; an opt-in `gate.reference: weighted_chi_square` (#195,
                       `mantra-information`'s `score_calibration.rs`, the law in `mantra_model::weighted_chi_square`:
                       the information statistic against `sum rho_j Z_j^2`, `rho` the eigenvalues of `I_eff^-1/2 V I_eff^-1/2`
                       on the one nuisance projection, a scale fix and never a score-bias fix; default chi-square, evidence
                       `validation/critical_values`: no clear gain from about 50 subjects, partial below it); `validation/covariate_score_screening`;
                       and the shared covariate structure search (#318, #365, `covariate_search/`,
                       docs/covariate-search.md): the candidate dictionary and missing-covariate rule, the
                       `StructureFitter` contract (fit a structure on a named objective; conditional samples),
                       the stepwise, SCM+, COSSAC-like and SAMBA-like drivers with their statistics; a PostRe
                       bank is one backend of them. The conventional COSSAC, SAMBA and covSAMBA (#365,
                       `mantra search-covariates`, `request.rs`) are the same drivers with the published
                       settings on exact fits: the locations a plan proves (`axes.rs`), each subject's
                       conditional distribution sampled by the engine's chains at each fit, keyed and
                       thread-invariant, a failed proposal counted and never a draw (`conditional.rs`), and
                       two declared estimators, `LaplaceContinuous` refits (`direct.rs`) or SAEM fits scored
                       by the importance-sampling evaluation (`saem_backend.rs`, each change with its Monte
                       Carlo error). No agreement with Monolix is claimed; covSAMBA has no published
                       description and is read as SAMBA's covariate step alone, said in every report;
                       `mantra-reference`'s `covariate_search.rs` is the statistics' oracle
  mantra-causal-er     `mantra causal-er` (#281, docs/causal-er.md): the average causal exposure-response curve by the
                       discrete-time parametric g-formula: request/report (`request.rs`, `report.rs`), the
                       person-interval table (`table.rs`), interval exposure from the fitted plan (`exposure.rs`),
                       nuisance models (`nuisance/`: whitelisted expression predictors, library likelihoods,
                       `rtr_core` fits), Monte Carlo with common random numbers (`gcomp.rs`), positivity
                       (`positivity.rs`) and the bootstrap (`run.rs`); `mantra-reference`'s `causal_er.rs` is the
                       exact nested Gauss-Hermite oracle
  mantra-postre        likelihood-surface covariate identification (#318, docs/postre.md; the draw bank with
                       stepwise/SCM+, its full model and FREM promoted 2026-12-01, the rest research): the request
                       (`request.rs`) and the subject-surface bank (`bank.rs`: each subject's Laplace NLL at design
                       points of a qualified fit's population locations (mu-referenced, or a parameter with no random
                       effect proved a fixed location), any number of axes (Sobol' to 20, Latin hypercube
                       beyond), Omega/Sigma held, seeded
                       from the fit's modes, every row a value or a named failure, append-only augmentation,
                       `check_bank` from the file alone; a population mixture's class terms and one axis moving
                       every class, and a fit with occasion effects through `base_fit.rs`, #367), the subject surfaces (`surface.rs`: shared radial with
                       full quadratic trend and a local-quadratic comparator, leave-one-scramble-out tuning,
                       analytic jets, the support certificate; `mantra-reference`'s `postre.rs` is the
                       saddle-point oracle), the dictionary in the score screen's vocabulary (`candidates.rs`; a missing value
                       refused, imputed at the reference or marginalized FREM-like over EM-fitted conditional
                       Gauss-Hermite nodes, `missing.rs`),
                       the recycled and exact frozen-nuisance objectives (`objective.rs`), the reference arms
                       (`reference.rs`: Gaussian MAP by `rtr_core`, grouped regularized horseshoe by the NUTS
                       `Potential`), drawwise projection and selection (`projection.rs`, `select.rs`; adequacy
                       by the paired held-out difference from the fold-refitted reference), the other methods
                       on the bank with no model refit (`methods.rs`: recycled stepwise, recycled group LASSO
                       by proximal Newton with cross-validated penalty) and the exact refits (`refit.rs`);
                       `mantra postre bank|check|surface|select|stepwise|lasso|refit`; never
                       `LaplaceContinuous`
                       (`SurfaceRecycledLaplaceContinuous`, `FrozenNuisanceLaplaceContinuous`)
                       and the draw bank (`individual.rs`, design `importance_draws`,
                       `ImportanceRecycledMarginalContinuous`): each subject's individual parameters drawn
                       once at the base mode with their exact observation terms, reweighted at any locations,
                       Omega and covariate map; a fit that leaves a subject's support is followed or redrawn
                       (`follow.rs`: `follow_fit`, `with_redraws`, stalled tails). On it: draw stepwise and
                       draw SCM+, draw LASSO (opt-in NPAG-style adaptive penalty grid), draw AALASSO and
                       ALASSO (`aalasso.rs`, PsN's procedure, methods of their own), draw COSSAC-like and
                       SAMBA-like (`postre search`), projection predictive selection (`projpred.rs`,
                       `postre projpred`: Gaussian, ARD, cross-validated Gaussian or horseshoe reference,
                       closed-form KL projection of the individual parameters' law, size by subject folds),
                       the full model as an effect-size estimator
                       (`full_model.rs`, `postre full-model`, FFEM) and FREM (`frem_bank.rs`, `postre frem`,
                       `ImportanceRecycledFremJointContinuous`, through `mantra_frem::coefficients`); and the
                       exact backend (`exact.rs`, `--exact`): the same LASSO, AALASSO and stepwise code on
                       `LaplaceContinuous`; `validation/postre/many` (effect sizes, selection, run time);
                       and (#377, research, docs/effect-discovery.md section 14) `library_search.rs`,
                       `mantra postre library`: #227's library searched on the draw bank's recycled
                       objective with no teacher (`one_se` over subject folds or `bic`), its report read
                       by `propose-effect lower|refit` through `ProposalView`; `research_only`, not
                       promoted (`validation/library_on_bank/`)
  mantra-evidence      evidence analyses on fitted models (#237, docs/mie-bioequivalence.md): `mie_be`, model-
                       integrated-evidence bioequivalence of a 2x2 crossover, `mantra mie-be`: request/report,
                       role and effect-reach validation (`roles.rs`), paired counterfactual scenarios
                       (`counterfactual.rs`), the kernel over a `mantra_fit::UncertaintyEnsemble` (`kernel.rs`:
                       per draw, paired residual-free metrics per virtual subject on keyed streams, the GMR) and the
                       decision (`decision.rs`: empirical interval, order-statistic Monte Carlo intervals, the
                       all-primary rule); `mantra-reference`'s `mie_be.rs` is the closed-form oracle
  mantra-averaging     model averaging over a frozen set of fitted models (#322, docs/model-averaging.md,
                       `mantra average-models`): the request (`request.rs`: fixed, AIC-relative or
                       bootstrap-selection weights), one target per virtual subject through each model's own
                       plan (`target.rs`), the weighted mixture (`combine.rs`), eligibility and the three
                       procedures (`run.rs`), dose and bioequivalence decisions read from the mixture
                       (`decision.rs`); `mantra-reference`'s `model_averaging.rs` is the oracle
  mantra-geometric-residuals  shortest-distance residuals of one endpoint (#501, research,
                       docs/geometric-residuals.md, `mantra geometric-residuals`): the request
                       (`request.rs`), each record's nearest point, distance, scaled vector and, with a
                       dispersion, its law (`residuals.rs`, measured by the engine's `geometric/measure.rs`), the minimum-distance fit of one
                       deterministic curve per subject (`fit.rs`), its own objective and never a
                       likelihood, and the report (`report.rs`). The curve, the search and the law are
                       `mantra-engine`'s `geometric.rs`; `mantra-reference`'s `geometric_distance.rs` is
                       the oracle
  mantra-mmf           Model Master File evidence assembly (#328, docs/mmf.md, `mantra mmf check|build|
                       verify`), above `mantra-project` and `mantra-interop`, which never depend on it: the
                       request (`request.rs`), the evidence plan pinned to it (`plan.rs`), the assessment and
                       its result (`assessment.rs`), what the artifacts say of themselves (`evidence.rs`), the
                       rules (`rules.rs`), uses against the declared context (`applicability.rs`), the one
                       pure assessment (`assess.rs`), the two Markdown renderings (`render.rs`), and the
                       packet with its verifier, which assesses and renders again (`export.rs`);
                       `load.rs` alone reads paths. `tests/packet.rs` holds the wrong implementations
  mantra-effect-discovery  sparse-library proposals for empirical effect functions (#227, research,
                       docs/effect-discovery.md): typed samples of a fitted teacher (`samples.rs`,
                       `sample.rs`: a continuous slot at subjects and design points, an event-scoped
                       slot through the engine's output traces, cross-fitting from supplied fold fits),
                       the library with its equivalence classes and typed expressions (`library.rs`),
                       the solvers and the unpenalized fit (`solve.rs`), the complexity rules and
                       bootstrap of the units (`select.rs`), the proposal document (`proposal.rs`),
                       lowering by authoring operations (`lower.rs`) and the refit with comparators
                       and held-out folds (`refit.rs`); `mantra propose-effect
                       folds|sample|propose|lower|refit`; and (#447) the scripted replay of programmed
                       networks (`replay.rs`, `mantra propose-effect replay`, docs/neural-networks.md):
                       `mantra-authoring`'s `network_edit.rs` applied per trial, each fit and held-out
                       density journaled through `mantra-interop`'s checkpoint
  mantra-aggregation   aggregate contributions derived from an individual model (#207, research,
                       docs/aggregate-integration.md, `mantra aggregate check|moments|evaluate|fit|simulate`):
                       the population description and request (`request.rs`), their resolution against
                       plan and events (`population.rs`), the coordinates (`coordinates.rs`), each arm's
                       integrated moments by method (`particles.rs`, `individual.rs`, `moments.rs`), the
                       nested objective (`objective.rs`), its fit (`fit.rs`) and reports (`report.rs`);
                       `mantra-reference`'s `aggregation.rs` is the oracle
  mantra-discrimination  calibrated discrimination of one prespecified model pair (#238, research,
                       docs/model-discrimination.md, `mantra discriminate`): the
                       request (`request.rs`: frozen fits and starts per model, statistic, three-state
                       rule with `never`/`fixed`/`nominal`/`empirical` thresholds, scenarios, designs),
                       one dataset's two fits and statistic (`dataset.rs`, `statistic.rs`: likelihood
                       ratio with a declared restricted side, log-score difference over the
                       partition join's units and its Vuong form, AIC/BIC policies, endpoint evidence
                       at each joint mode), the rule (`decision.rs`), the simulate-and-refit study on
                       keyed streams with common random numbers and a fingerprinted checkpoint
                       (`study.rs`) and the report (`report.rs`: every failure in the denominator);
                       the accelerators (`mapped.rs`, `parametric.rs`) and the diagnostics
                       (`geometry.rs`), `mantra discriminate mapped|parametric|geometry`;
                       fits under declared priors and `map_objective_difference` (#383; the
                       accelerators and geometry refuse a prior);
                       `mantra-reference`'s `discrimination.rs` is the closed-form oracle
  mantra-qsp           deterministic mechanistic calibration across a protocol's experiments (#329,
                       docs/qsp.md, `mantra qsp`): the protocol, measurement and calibration-request
                       contracts (`protocol.rs`, `measurements.rs`, `request.rs`), and the compile path
                       (`compile.rs`): one ordinary event document, one subject per experiment and replicate,
                       conditions as declared covariates, loaded through the ordinary event loader, with a
                       report of every record's origin and the digests; the trajectories (`trajectories.rs`,
                       `qsp simulate`): each experiment's outputs compiled as missing records and
                       simulated residual-free, a failed experiment kept with its failure; the fit (`fit.rs`,
                       `qsp fit`): the existing fit of the calibration split, unchanged, its uncertainty, and
                       a ledger by experiment and endpoint regrouped from the evaluation's own #225 terms,
                       with no total where an experiment failed; `WeightedResidualCost` (`wrc.rs`): the
                       cost, `-J'Wr` and `J'WJ` from the chart-coordinate forward sensitivities, its own
                       `rtr_core` trust region (its norm `J'WJ` under the fitters' chart-unit ridge,
                       `chart_units::regularize_fixed_effect_metric`) or a catalog line-search optimizer
                       (`mantra-fit`'s `objective_line_search.rs`, the structured fitters' line-search core
                       on any `rtr_core::ManifoldObjective`), and the covariance its weights' meaning supports, read
                       from `J'WJ` with no ridge, and its population searches (candidates scored by a
                       value-only solve, `subject_values`) polished by either, whose trials are
                       decided on the same value-only solve (`rtr_core`'s `trial_value`); the fitted
                       view (`view.rs`, `qsp simulate --fit`): every measured record's prediction and
                       residual at the estimates, a validation experiment's a held-out protocol
                       prediction, bands from keyed draws of the declared residual law or, for the
                       cost, only under `known_inverse_variance` weights; the profiles (`profile.rs`, `qsp profile`): the declared objective as
                       the explorer's `supplied_objective` under its own name, a Wilks set only on a
                       likelihood scale, and the local rank of the observed Hessian or `J'WJ` at the
                       anchor by the identifiability classifier. The objective names
                       (`DeterministicMechanisticLikelihood`, `WeightedResidualCost`) and the result schema
                       are `mantra-fit`'s `deterministic_calibration.rs`; every marginal-fit reader refuses
                       the result by name. Slice 4 (docs/qsp-vpop.md): a virtual patient is a point over
                       population parameters applied as fixed coordinates (`vp.rs`); `cohort.rs` (`qsp
                       cohort`) draws keyed candidates with statuses into a digested NDJSON ledger;
                       `vpop.rs` (`qsp vpop`) weights the accepted ones by the exact dual Newton of a
                       KL-regularized target discrepancy; `vpop_simulation.rs` (`qsp simulate --vpop`)
                       gives weighted summaries, paired contrasts and derived metrics by VP;
                       `sensitivity.rs` (`qsp sensitivity`) explores a protocol output or metric as a
                       `supplied_quantity`; `points.rs` (#480) is the one batch of many points'
                       experiments at an installed back end, which cohorts, VPops, ABC, sensitivities
                       and a cost search's candidates share. Slice 5 (research, docs/qsp-sbi.md): `surrogate.rs`
                       (`qsp surrogate-cohort`) screens candidates by Gaussian-process surrogates
                       of the rules' margins (`surrogate_screened`, never simulated or accepted);
                       `abc.rs` (`qsp abc`) is one patient's ABC-SMC, a sample of
                       `ApproximateBayesianComputationPosterior`;
                       `posterior.rs` (#450, `qsp posterior`) samples a calibration's own posterior
                       by `mantra-fit`'s NUTS at latent dimension zero, and `pareto.rs` (`qsp
                       pareto`) an archive of residual costs held apart, by `mantra-fit`'s
                       `pareto.rs`;
                       `reduction/` (#445, docs/model-reduction.md, `mantra reduce trace|limit`):
                       the MBAM trace of the design QoIs' weakest direction (`trace.rs`, the QoIs
                       as missing records in `qoi.rs`) and a declared limit's child, its checks,
                       approach, `WeightedResidualCost` calibration and gates (`limit.rs`);
                       `reduction/population/` (#446, research, docs/nlme-model-reduction.md, library
                       only): the same tracer over the first-order Gaussian law of a new subject
                       (`law.rs`, `trace.rs`), children by substitution, dropped or merged effects,
                       their divergence projection and gates (`child.rs`)
  mantra-pbpk          physiologically based pharmacokinetic workflows (#342 slices 0 to 2, docs/pbpk.md,
                       `mantra pbpk`): the eight typed documents (`system.rs`, `compound.rs`, `model.rs`,
                       `protocol.rs`, `population.rs`, `request.rs`, `credibility.rs`; UCUM quantities in
                       `quantity.rs`), the named partition predictions (`partition.rs`: Poulin-Theil,
                       Rodgers-Rowland), the compiler to one ordinary `generic_ode` package with every
                       flow, clearance and sink a reaction, the sinks explicit states, the translation
                       certificate and construct map in `extensions.pbpk` (`compile.rs`), the flow,
                       volume, unit, reaction and mass-ledger audits (`audit.rs`), virtual trials with
                       exposure metrics by the engine's derived metrics, paired exposure ratios and the
                       perpetrator's series covariate for a DDI arm (`trial.rs`), populations over
                       `mantra-qsp`'s cohort unchanged (`population.rs`), calibration as `mantra-qsp`'s
                       fit on the compiled package (`request.rs`), and credibility plans and reports
                       (`credibility.rs`; never an endorsement); evidence `validation/pbpk/`
  mantra-exchange      model exchange with the systems biology formats (#329 slice 3, docs/exchange.md,
                       `mantra exchange sbml-import`, `sbml-export`): `sbml.rs` reads SBML Level 3 Core (and L2V3 to V5) into a
                       model package with one `generic_ode` component, its reactions declared and the
                       derivatives written as `N v` by `mantra_model::reactions`, and a translation
                       certificate (`mantra-interop`'s); `mathml.rs` reads the MathML content subset into the
                       expression grammar, `piecewise` as `select`s; `sbml_events.rs` (#479) writes events as
                       condition rules, and what they change as states. Refusals by name; losses need
                       `--allow-lossy`; endpoints and dosing are declarations of the import.
                       `sbml_export.rs` writes one `generic_ode` component as SBML L3V2 (reactions or rate
                       rules, outputs as assignment rules). Evidence: `tests/sbml_import.rs` (closed forms
                       through the engine), `tests/sbml_export.rs` (round trips), and the on-demand SBML
                       Test Suite study `validation/sbml_exchange/`; `petab.rs` (`exchange petab-import`)
                       reads a PEtab v2 problem into a package, protocol, measurement set and calibration
                       request with a certificate, v1 refused by name (`validation/petab_exchange/`);
                       `omex.rs` (`exchange omex-export`) writes a COMBINE archive with SED-ML L1V5
                       tasks and checked KiSAO terms (`validation/omex_exchange/`)
  mantra-benchmark     `mantra benchmark-fit` (#86, docs/benchmark-fit.md): a short strong-scaling probe of a
                       declared fit. It times each attempted outer iteration of the production fit driver
                       (`mantra_exec::progress::Observer::attempt_started` and the finalized-iteration report;
                       `AttemptTimer`) per thread count through `AnyFitConfig::resolve`/`fit_resolved`, on bound
                       events or one frozen synthetic cohort (`mantra_data::replication`, the production
                       simulator under a generating copy, a seeded chart-coordinate start perturbation) after an
                       unridged local identifiability check at the truth; only `num_threads` varies, refusals
                       are by name before timing, a failed slot keeps its place with nulls, never zeros, and the
                       summary is a first-iteration planning estimate, never a total-fit-time prediction
  mantra-document      the document service (#384, docs/document-authoring.md): the catalog types
                       (`catalog.rs`: roles, authoring routes, consumers, context roles, identification
                       by version, never by first match), the schema graph over the composed schema
                       (`schema.rs`: `$ref`/`allOf` facets, unions labelled by tag and matched by
                       validating each alternative, format ranges, the unsupported-keyword inventory),
                       RFC 6901 pointers, the lossless parse (`lossless.rs`), the layered check
                       (`check.rs`), the draft and its operations (`draft.rs`), status, diff and export
                       reports (`status.rs`), views (`view.rs`) and guided entry (`guided.rs`). No domain
                       crate, no clap, no prompting I/O; the registrations and owner adapters are
                       `mantra-cli`'s `document_catalog.rs` and `document_adapters.rs`, the commands
                       `document_cli.rs`
  mantra-api           assembles the supported library surface
  mantra-cli           the `mantra` binary and generated schema surface; a lib+bin whose library holds the
                       clap parser and every command arm, writing through a `Frontend` (issue #43), so
                       a binding runs the binary's own commands (`run_args`, `command_spec`; `mantra
                       commands` prints the latter, #430). `attribution.rs` (#427) reads
                       `docs/references/` and adds each command's verified method credits to its help,
                       its catalog entry and `mantra references`. Live status
                       (#76, `src/progress/`, `docs/cli-output.md`) is resolved once per invocation from
                       whether stdout carries the result and which streams are terminals (`Frontend::
                       streams`; R renders the `mantra.progress-event/v1alpha1` lines it gets through
                       `Frontend::progress_host` with cli); off a terminal the default is silent.
                       The reporter thread also keeps each binary run's status snapshot
                       (`progress/snapshot.rs`, #417: `mantra.status-snapshot/v1alpha1`, user-only
                       runtime directory, `SIGUSR1`/`SIGINFO` rewrite it, `--status-snapshot`), which
                       the interactive `mantra status` (`status_cli.rs`) lists and follows.
                       `outcome.rs` (#463, #464, docs/cli-output.md "The outcome record"): how an
                       invocation ended as `mantra.command-outcome/v1alpha1`, for a binding from
                       `outcome::recorded` and from the binary under `MANTRA_OUTCOME`, and the caller's
                       `MANTRA_FRONTEND`; both variables are taken out of the environment at the start.
                       Under `--device` its `device` (#482, `device.rs`'s `ended`) says what the
                       device and the host solved; `tests/device_outcome.rs` holds it to a stand-in.
                       `mantra project` (#288, `src/project_cli.rs`) is a command group whose leaves the spec
                       names `project init` etc.; `Ctx::write_bundle` is the one bundle-writing site and, under the
                       hidden `--record-run PROJECT --attempt ID` a submission injects, publishes the run as a
                       record into the project instead of a directory; `runtime_policy_of` resolves a
                       bundle-writing command's policy from its flags without running it
  mantra-tui           the `mantra-ui` executable `mantra ui` execs (#189, docs/tui.md); depends on mantra-cli's
                       library, never the reverse (a test holds it). Every command, typed or a key, goes
                       through `App::dispatch` (its refusal on the status line, the journal `report` reads);
                       the selection is kept by identity across a re-read or a move (`after_selection`); a
                       comparison names its pair apart from the selected run; `model` shows the listing and
                       the #223 map and edits a model file as a draft by running the CLI's own `mantra model`
                       leaf in process on a working copy (`draft.rs`), the file written only by `model save`;
                       `bind` previews a binding in memory; a command on a pair or run opens the request page
                       (the dry-run preview, defaults named) and `submit` runs it as a job or project step
                       (a one-off job may run `--profile` at a site); `model revise|commit` and `fit revision` make project
                       revisions; `@text` asks a configured agent (`--agent`, JSON over stdio) whose proposals
                       run only when accepted; the request (`mantra.ui-agent-request/v1alpha2`, #335: session id,
                       bounded history, each artifact's reported status), the response and the diagnostic
                       record are typed in `mantra-cli`'s `ui_contract.rs` and published under `schemas/`
                       (docs/agents.md); a `--script` waits for an answer with `wait-agent` (#430).
                       The workspace follows one endpoint or all (`endpoint`, `E`, #423), each with
                       the id and unit the model declares; the observation overlay never puts two
                       units on one axis.
                       The source is `app/` (one file per command family behind `dispatch.rs`; `derive.rs`
                       caches the built figure per selection), `views/`, `open.rs` (what a path is),
                       `check.rs` and `request.rs`. A fit is named by its own record (`map(...)`, a
                       penalized or segmented law), never defaulted; a stage or pipeline result has a
                       page per kind (`views/stage.rs`: a bound is a bound, a posterior sample is never
                       converged). A diagnostics report is also drawn by `mantra plot`'s gof, histogram,
                       QQ and random-effects builders; a figure of several panels shows one at a time
                       (`panel`). A predictive check's summary and a figure file open on their figure,
                       and any other contract of role `output` on a page of its own fields with the
                       figures a `mantra plot` command draws from the file (`check.rs`: `REPORT_PLOTS`,
                       held to checked-in reports by `tests/reports.rs`). `request COMMAND` prepares a
                       request for any command the command catalog lists as reading a model and events
                       and writing `--bundle` or `--output`; no second list is kept. `export` of a view
                       is `mantra plot render` in process. Mouse, paging, in-panel search and palette
                       history are in `pointer.rs`, `searching.rs` and `palette.rs`.
                       `validation/tui/` holds the walkthroughs, the cold-user defect
                       tables and the terminal matrix (`just tui-terminal`)
  support              shared test source included by tests (`evidence_provenance.rs`,
                       `indefinite_start.rs`, `varied_network.rs`), not a crate
adapters/pharmpy/    git submodule (private repo mantra-pharmpy) — bounded, certificate-producing
                       PharmPy model-object adapter (`just adapter-check` / `just check-pharmpy`)
agents/              git submodule (private repo mantra-agents, #335, #311): the workspace agents, their
                       orchestrator and evals, and `mantra-mcp` (Bun, TypeScript); `just check-agents` runs
                       its offline tests against this tree's `mantra`, `mantra-ui` and `schemas/`
bindings/r/          git submodule (private repo mantra-r) — native extendr R package; one function per
                       CLI subcommand, generated from `command_spec()` (`tools/generate-commands.R`),
                       running the command in process (`validation/r_cli_parity/` is the evidence)
publication/         git submodule (private repo mantra-pub) — manuscript scaffold
schemas/             generated Draft 2020-12 JSON schemas + README
fixtures/            small canonical model/event inputs (legacy and current schema versions)
examples/            the curated model example library (#236, `examples/README.md`): one directory per
                       example under `models/` (package, synthetic events, `example.toml` metadata and
                       declared workflows, `expected/` summaries), indexed by `models/catalog.toml`; the
                       harness `tools/examples.py` (stdlib + jsonschema, runs the release binary, never
                       imports validation code) behind `just examples-check|examples-full|examples-refresh`.
                       A regression check of the examples, never validation evidence
validation/          checked-in machine-readable validation evidence, layered by
                      scientific invariant (see Testing philosophy below)
```

Dependency direction is acyclic. `mantra-types` is the primitive base (`mantra-exec` sits directly
on it and is used by every crate that runs work in parallel; `mantra-reference` never depends on it);
`mantra-model`, `mantra-data`, and the algorithmically independent
`mantra-reference` establish the scientific contracts; engine/manifold/
information/fit/geometry/interop crates build on those layers; `mantra-api`
assembles the public library and `mantra-cli` is the executable edge.
