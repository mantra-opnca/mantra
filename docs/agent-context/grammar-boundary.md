# The grammar boundary in detail

The long form of a section of [`CLAUDE.md`](../../CLAUDE.md), which holds the short one. Read this
before changing the code it describes; when a capability is added, record it here and add one line
to `CLAUDE.md`.

The portable model boundary is `mantra.model-package/v1alpha5`, documented in
[`docs/model-ir.md`](docs/model-ir.md) and [`docs/architecture.md`](docs/architecture.md).
It is a typed JSON graph, not embedded source code or a textual DSL:

- It names fixed parameters and their domains, random effects and covariance
  order, individual-parameter expressions, structural components, endpoints,
  and likelihoods. The expression registry includes arithmetic, elementary and
  special functions, documented nonsmooth conventions, component-local
  state references for `generic_ode`, and the `omega`/`sigma` leaves (#97) that
  read a covariance cell or a residual parameter in an explicit `form`
  (variance vs SD, never defaulted) and are differentiated exactly on the plain
  single-level Laplace chain, and the scalar-output `linear_algebra` node (#68: `solve`, `det`,
  `inverse_entry`, `quad_form` over an `n x n` matrix of expressions, `omega` cells included), legal in
  `generic_ode` derivatives too since #433: one tape operation evaluated by the walk's elimination, its pivot
  and singular decisions guards of a recorded program, refused by name on the lane carriers and read by the
  affine proof as a coefficient only where it reads no state; `docs/model-ir.md` is the exact inventory.
- Compilation resolves the graph into an `ExecutableModelPlan`. Every
  production algorithm (simulation, `LaplaceContinuous`, information, fitting,
  geometry, CLI, R bindings, and adapters) consumes that plan — never
  hard-coded CL/V/Ka-style fields or a source graph directly.
- Executable component kinds include the analytical one-compartment and
  mammillary kernels, Michaelis–Menten and zero-order elimination, transit
  absorption, linear matrix-exponential systems, and general possibly nonlinear
  `generic_ode` systems. All use the declared coordinate/sensitivity contract;
  production and reference implementations remain algorithmically independent.
  An authored component and its execution backend are separate (#92): a
  `mammillary_linear` with more than three peripherals compiles to a
  matrix-exponential backend (`CompiledMammillaryLinear::backend`, chosen from the
  peripheral count alone, never from a numerical failure; depots never count), the
  plan reports it as a notice (`ExecutableModelPlan::compilation_notices`, code
  `inferred_matrix_exponential_backend`; `inspect-model`, stderr once per command,
  run-bundle `model.compilation_notices`), and the kernel reads it only in
  `mammillary::Disposition::propagator`. The shared Padé [6/6] primitive scales to
  Higham's `θ_6 = 0.5415` (#284; it was `1.87`), and the closed-form convolutions take
  their series within `|x| <= 0.5` (`kernel_steps::PHI_SERIES_BAND`, #285), where the
  direct quotient's `k`-th derivative loses `eps / x^k`. The spectral kernel's eigenvalue of
  smallest magnitude is Vieta's product with the determinant formed from the parameters
  (`mammillary::polish_smallest_root_by_vieta`; found under #50, where a two-compartment fit on
  one-compartment data walked `Q` to `1e13` and the closed form's elimination eigenvalue had no
  digits left), and since the same issue's external comparison the whole decomposition comes from the
  arrowhead structure (`mammillary::arrowhead_decomposition`: a cancellation-free characteristic
  polynomial, roots bracketed by the peripheral rates, closed-form eigenvector projectors), where the
  cubic closed form gave a three-compartment fit at `Q2 = 1.8e8` an objective 1.29 nats too low.
  `validation/mammillary/README.md` is the evidence. A `generic_ode` compilation proves affine in its state (`y' = A y + b`, `A` and
  `b` constant between events; a structural rewrite, never a sample —
  `crates/mantra-model/src/affine_state.rs`, #139) executes on the same matrix-exponential loop
  (`matrix_exponential::simulate_linear_system`, `generic_ode_exponential.rs`), notice
  `proved_affine_matrix_exponential_backend`; occasion/period/lumped plans stay on the integrator,
  `--generic-ode-backend integrator` (`GenericOdeSolverPolicy::backend`) forces it, and the
  checkpointed adjoint and directional primitives refuse the exponential by name.
  `validation/generic_ode_affine/README.md` is the evidence. A component affine only in a
  feed-forward block (an oral depot) has its block found at compile (`affine_state::split`,
  `inspect-model`'s `affine_split`); the declared `--generic-ode-backend affine_split` (#437)
  solves the block in closed form and integrates the rest on `tsit45_jet`/`vern7_jet` with the
  error test over the rest alone, and refuses every other method, model events, occasion plans,
  dose or transit inputs and the adjoint/directional primitives by name; `docs/model-ir.md`.
- Lumped occasion effects (`iov_lumped`, #183, `docs/model-ir.md`): one eta per occasion in the
  subject block, tied by `same`. The compiler refuses one that may covary outside its own occasion,
  with a subject effect or another occasion's (#506, `refuse_covariance_across_occasions`): `same` holds only the
  later occasions' covariances at zero, so in a block with no `structure` the first occasion's
  variance would differ from the rest. The refusal names the pair and a `block_diagonal` structure that
  compiles; `mantra model add-iov-lumped` writes it. Never write a lumped model by hand in a test
  or fixture without the structure.
  Beside an occasion block (#512) the plan is an occasion plan whose subject effects depend on the
  occasion: a loop seeds occasion `g` from `plan.for_occasion(g)` (the engine's `OccasionPlans`),
  which makes every other lumped effect the constant zero in every seed, and a seeder told no
  occasion refuses. Refused at compile: another rule than the block's, inferred boundaries, a model
  that runs as a `generic_ode`, and a group block. `docs/model-ir.md` has the list; keep the two in step.
- A package may declare no random effect (#389, `docs/model-ir.md` "Models with no random
  effect"): a single-level fixed-effects model, compiled against an empty subject block, whose one
  objective is `FixedEffectsLikelihood` whatever approximation is requested; every other level, a
  mixture, lumped IOV, FREM and an effect transform need subject effects and are refused by name,
  and so is every stage whose method is about the random effects
  (`mantra_engine::reject_fixed_effects_model`). The posterior samplers and the importance
  evaluation run on it (#494).
- The executable subset is exactly one structural component with one or more
  continuous endpoints (#46, staged). Endpoints are conditionally independent
  given the random effects, own disjoint residual parameters, and each
  observation record names its endpoint. The compiler rejects multiple
  components rather than dropping nodes or executing only the first. Every
  production path — simulation, the conditional objective and its derivatives,
  diagnostics, information, fit, geometry, occasion/IOV execution, the
  checkpointed adjoint and the PharmPy adapter — selects a record's error model
  with `plan.endpoint_residual(prediction.endpoint)` and indexes residual
  coordinates through the endpoint's `residual_range`; nothing reads "the" error
  model of a multi-endpoint plan. Per-endpoint metric weighting is an open
  decision gate (`validation/multi_endpoint/README.md`), not implemented.
- The route of a dose is a property of the *event* (`dose` carries `administration: iv |
  extravascular`), not of the model (#259). Every route-bearing component can declare the *set* of
  routes it accepts — `one_compartment_linear`/`transit_absorption_linear`/`matrix_exponential`
  `routes`, `mammillary_linear`/`generic_ode` `dosing: {mode: "routes"}` — each with its own handler
  and route-scoped `dose_values` (no precedence against a model-level block); the legacy single-route
  declarations stay valid with their historical, deliberately asymmetric acceptance. Acceptance is
  decided in one place, the compiled `RouteTable` (`crates/mantra-model/src/routes.rs`,
  `RouteTable::admit`; the engine's `dose_route.rs` adapts event/action to a `DoseShape`), never by a
  per-kernel comparison; an undeclared route or shape is an explicit error, never a coercion. A
  `generic_ode` carries one constant inflow per compartment through every integrator, derivative order
  and the checkpointed adjoint. The legacy transit declarations absorb an intravenous bolus through the
  transit history (a documented conflation, kept); a transit route set routes IV straight into central
  with a closed-form bolus/infusion response. `validation/multi_route/README.md` is the evidence.
  A `mammillary_linear` dose may also be split (#171): `dosing: {mode: "complex"}` (or a route set's
  `extravascular: {kind: "complex"}`) shares each instantaneous dose between depots and a closed-form
  submodel, the fractions summing to one at every dose (refused by name otherwise); a depot may declare a
  `release` (its share enters over a duration after a lag, the window edges carrying their derivatives);
  and the Savic transit submodel runs in this kernel on the analytical backend only (refused on the
  matrix exponential, under occasions, and across a series-covariate breakpoint).
  `validation/mammillary/README.md` ("Complex administration") is the evidence.
- Continuous built-in likelihoods, censored contributions, convenience
  discrete/TTE likelihoods, the `distribution` library (31 Stan-named and survival families,
  `docs/likelihood-library.md`, issue #82), and typed custom likelihood
  expressions are supported within their documented contracts. The `mixed_likelihood` kind (#82, stage 5)
  covers value inflation, hurdles and finite mixtures such as CUB; its Fisher weight is evaluated exactly at
  run time (`ExpectedInformationSupport::Enumerated`), so expected-information consumers and the default
  `Rtr` optimizer work on it, and a censored record on a mixture is an explicit error. The
  `observed_lag_likelihood` kind (#82, stage 6) and the `lag`/`has_lag`/`dt` expression leaves condition a
  record on the previous observed value of its subject and endpoint, under a strict rule (the immediately
  preceding record must be an observation, else the record takes the explicit `initial` branch); the lag is
  data, its expected information is conditional on the realised lag. The `hidden_markov_likelihood` kind
  (#82, stage 7) puts a latent Markov chain behind an endpoint: states emit library `distribution`s or
  `mixed_likelihood`s (with the `shifted` binding `link^-1(prediction + shift)`), initial and transition
  probabilities are relative logits (a residual parameter, a constant or, since #385, a subject-level expression
  over fixed effects, individual parameters, random effects and time-invariant covariates, lowered to a constant
  `generic_ode` state the chain reads from its first scored record), and the subject likelihood is a
  forward-algorithm marginal evaluated at subject level (`mantra-engine/src/hidden_markov.rs`), not a sum of per-record terms; it has no per-record
  Fisher weight (`ExpectedInformationSupport::MonteCarloScore`), so the fitters' metric is a Monte Carlo score
  outer product, and the block-eliminated occasion carrier and censored records are explicit
  errors (`diagnostics` reports the decoded chain in place of residuals, #512). A chain may also be the model's (#386): `scientific_model.hidden_markov_chains` declares its
  states and logits, each member endpoint `hidden_markov_member` its emissions, a visit (the members'
  scored records at one time) is one step whose density is the product of the present members' emissions,
  and a declared `correlations` entry makes two `normal` members' visit a bivariate normal (a `residual`
  correlation on a `bounded` domain within `[-1, 1]`, or a constant). The chain owns its residual
  parameters, after every endpoint's in the layout; two records of one member at one time, a censored
  record of a correlated member beside its observed partner, an undeclared, unjoined or duplicate chain
  and composition of a model with one are refused by name, and its objective decomposition is
  unavailable (`shared_hidden_chain`). The `time_to_event` kind (#387, `docs/likelihood-library.md`) reads the endpoint's prediction
  as a hazard along the solve: the compiler adds the cumulative-hazard state and compiles it to a
  state-reading `custom` (`LikelihoodFamily::TimeToEvent`), one event or right-censored record per subject,
  and the simulator places the record at its drawn event time or at the end of follow-up (a censored
  template's time or the declared `end_of_follow_up` covariate, refused by name when absent). Issue #401 adds optional fields, absent from a
  package that declares none (its bytes, hash and streams do not move): `entry`, `risk_gaps`, `process`
  (`single`, or `recurrent` on a `total` or `gap` clock), `assessments` and `causes`. The model names marker
  series and the events carry the times. The cumulative hazard is accumulated only inside the subject's risk
  windows, through a compiler-only clock anchor (`at_risk`), never as a difference of two totals; an assessed
  event reads a second state over its own window. The gap clock is the `event` anchor, legal only in that
  endpoint's own hazard with `side: before`. A cause is read from the record's coded `record_value` and scored by
  its own hazard; the hazards must sum to the prediction, by structure. A delayed entry needs a declared entry law
  (`mantra-engine`'s `time_to_event::declare_entry_law`: `entrant_population` or `origin_population`), and a
  subject scored without one is refused. Refused by name: recurrence with causes or assessments, causes with
  assessments, an event outside its risk windows or found after the declared end of follow-up, an unknown cause, resets, non-single-level simulation, a
  processed value's window anchored on an `event`, a causal joint route over an event process, and a prospective FREM
  prediction whose risk markers lie after its cutoff. `validation/tte_processes` is the evidence. Issue #188 extends the built-in normal family with `power_normal` (`sigma = sigma_prop *
  |pred|^power`) and `combined_sd_normal` (SD-additive `sigma = sigma_add + sigma_prop*|pred|`, vs.
  `combined_normal`'s variance-additive form) as native `ResidualError` variants, and adds
  `transform_both_sides` (dTBS): the residual is `g(y) - g(pred)` on a fitted transform's scale (`box_cox`,
  `tukey_gh` or `heavy_tail_t_dist`, reusing the eta-transform library's formulas but as forward maps applied
  directly to the observation/prediction, not as a reuse of `RandomEffectTransform` itself — see
  `docs/likelihood-library.md`), with any of the five built-in normal-family kinds as the error structure
  evaluated on the transformed prediction; it desugars into a `custom` likelihood at compile time
  (`desugar_transform_both_sides_likelihoods`), so it needs no new derivative code. `sample_size_scaled`
  (MBMA) scales any of the five normal-family kinds' variance by `n` (`V_eff = V(pred)/n`),
  with Fisher weight `I(pred) + (n-1)/V(pred)` — not the naive `n * I(pred)`, wrong for every kind but
  `additive_normal` — reusing the same desugaring pattern. Issue #206 makes `n` **event-declared**:
  a record that summarizes an underlying sample is the distinct `aggregate_observation` event kind
  and `PredictionRecordState::Aggregate` state, carrying declared `summary_statistics` (typed against
  the event document, reusing #60's declared-values substrate) that likelihood expressions read
  through the `summary`/`has_summary` data leaves, on exactly the `lag`/`has_lag` contract. The
  model may only *name* a statistic; `NBinding::Constant` is withdrawn because a literal `n` in the
  model package is dataset-bound data in the model artifact. Aggregate-ness and censoring are
  orthogonal (the variant carries its own limits, for a reported summary below a reporting limit).
  An aggregate record and a per-observation likelihood are an explicit error in both directions.
  The `aggregate_likelihood` kind scores what one such record reports as a list of **terms** —
  each an ordinary likelihood with its `observation` leaf rebound to one reported quantity, summed.
  Because every term reads every statistic, that sum is a declared chain-rule factorization, not an
  independence assumption, and a single `custom` term is the general one-expression form.
  `mbma_truncated_summary` is the named composite for the motivating case (a reported mean scored
  against truncated moments jointly with the censored count); it *lowers to* a term list, requires
  `additive_normal`, and scores the mean and count only — a reported dispersion needs the non-zero
  `Cov(Ybar, S^2)` truncation induces and is not derived. `mbma_order_statistic_summary` scores a
  reported median and IQR through their exact joint order-statistic density on the decided
  continuous-rank convention `r = p(n+1)`, whose Dirichlet parameters sum to `n+1` so the
  interpolation is a *proper* density (it integrates to one, and equals the discrete density where
  the ranks are integers); it accepts any normal-family error but declares `MonteCarloScore`.
  Both are backed by parameter recovery through the default `Rtr` from independently generated
  underlying samples — the primary evidence — with the naive alternatives as controls (ignoring
  censoring inflates the estimated per-observation SD by +181% on data the composite recovers from).
  A reported dispersion is a further *term* beside the mean rather than a second endpoint, since
  endpoints own disjoint residual parameters (#46); that factorization is what sidesteps the
  `Cov(Ybar, S^2)` truncation induces. Issue #329 adds **declared record values** on the same
  contract for individual observations: `record_values` declared in the event document (optionally
  per endpoint), carried by observed, censored, missing and excluded records, read only in a
  likelihood through `record_value`/`has_record_value` (`docs/model-ir.md`), so a known per-record
  measurement SD is data and never a model parameter; a CSV column binds one through a profile's
  `record_value_columns` (#416, `docs/data-binding.md`). A `custom` likelihood's optional `support`
  (issue #415) decides whether its density is continuous or integer-valued; undeclared, a density
  that sums to one over the integers and the half-integers alike is refused by name rather than
  classified. A committed scipy/Monte-Carlo grid bounds the truncated
  composite's central-limit approximation of `Ybar | m`: because the two moments it states are exact,
  it is a moment-matched quasi-likelihood whose score is unbiased at the truth, so the approximation
  costs **no consistency** at any `k` — only the information equality, leaving a model-based standard
  error optimistic by up to 1.37x at `k = 2` under 90% censoring and by under 5% from `k >= 20`.
  An aggregate term may carry a `when` **guard** — a data-only expression, typically `has_summary` —
  contributing only where it is positive, and the named composites may themselves be **terms**
  (lowering into the outer list rather than nesting). Together those let **one endpoint score a
  meta-analysis whose trials reported different summaries**, which two endpoints cannot do because
  they own disjoint residual parameters (#46); a record no guard matches contributes `-ln 0` rather
  than zero, since a log-likelihood of zero is a probability of one.
  `validation/mbma/README.md`
  carries the stage table, the derivations, the recovery table, the worked indirect-response
  biomarker meta-analysis and the research questions. Every compiled
  likelihood carries a typed `LikelihoodFamily` and declares its
  `ExpectedInformationSupport`; simulation and reports dispatch on the tag,
  never on a name string. Arbitrary user callbacks are not supported.
- The `geometric_distance` likelihood (#501, research, `docs/geometric-residuals.md`,
  `mantra-model`'s `geometric_distance.rs`): a record's law is `exp(-d^2 / (2 s^2)) / Z(t)`, `d` its
  shortest distance to the subject's whole curve over a declared interval, in declared `time_scale`
  and `response_scale`. The dispersion `s` is a dimensionless residual parameter; `T`, `S` and the
  interval are never estimated and never defaulted.
  - It reads a trajectory, not a prediction: the engine adds 97 knots to each subject as missing
    records (`with_curve_knots`) and scores the subject as one visit, the route a hidden chain uses.
    A command that builds its own events carries no knots and refuses the model by name.
  - It has no per-record variance or Fisher weight (`ExpectedInformationSupport::MonteCarloScore`),
    so every reader of one refuses it.
  - Refused by name: an interval that crosses a dose, reset or switch or leaves out a record, a
    censored record, a curve its knots do not resolve, and a derivative at an exact tie.
- `bounded_variability` (#109) declares that an individual parameter's etas/kappas act additively on
  its population parameter's chart (`additive`, `exponential`, `inverse_logit`, `reflected_exponential`
  — a required `form` matching the domain, never defaulted; `less_than` is the upper-only domain). It
  desugars to an ordinary expression at compile time, so the effects stay real and Gaussian.
- `v1alpha1`, `v1alpha2`, `v1alpha3`, and `v1alpha4` are supported **read-only
  migration inputs**. Loading them must preserve semantics and source records;
  new output is always v1alpha5. One narrow, explicitly-called-out exception: a v1alpha2/
  v1alpha3 `mammillary_linear` component using the old `administration`/
  `depots`/`absorption` field trio does not migrate (issue #101 restructured
  that shape rather than extending it) and must be re-authored.
- Model composition (#34) is a separate document, `mantra.model-composition/v1alpha1`,
  that `mantra compose` flattens into one ordinary single-`generic_ode` package plus a
  record (`crates/mantra-model/src/composition/`, `docs/model-composition.md`). A child
  is reached only through its declared `interface` ports; an analytical child is first
  lowered to the `generic_ode` it solves, keeping its state names and route table; the
  composite Omega is block-diagonal by child (`RandomEffectBlock.structure`). The package
  compiler still rejects several structural components in one package: composition never
  executes two kernels side by side. Every unit a composition names is read by the UCUM
  engine and compared by dimension and scale, never by spelling: a link from an output with no
  unit is refused, a link's scale must be the conversion its unit states (`1000 ug/mg`), an
  integral is its source's unit times a time, one `generic_ode` has one time axis, and an input
  port is checked against the unit the events declare for its covariate.
  `validation/model_composition/` is the evidence. Issue #317 made `v1alpha2` (`v1alpha1` still read,
  its cumulative `integral` with its old meaning and hash; `v1alpha2` refuses one): a `processed` node is
  one `mantra metrics` metric (`mantra_model::metric_contract`, shared) of a child's output over a
  declared finite window (literal, anchored on a #303 anchor, the interval to the next anchor, a
  certified regimen cycle; `select: last` re-cuts it at every anchor, the most recent closed one held), available after the window closes or as a `reference` regimen solved for the
  source's states alone from the state start (dependency cycles refused). Flattened it is a
  `processed_values` entry of the v1alpha5 package (`processed_values.rs`, read by `processed`/
  `has_processed`, unguarded early reads refused), evaluated inside each subject's solve
  (`mantra-engine`'s `processed.rs`): integrals by hidden quadrature compartments, every other metric by
  the report path's reducer (`trajectory::reduce_metric`) over branch solves, located instants carried
  exactly through the flow (`tangent.rs`); a window edge cut at a dose whose lag the model supplies
  is resolved when the solve reaches the dose and read at the state flowed by its moving offset
  (`switch_jumps::flow`), and nondifferentiable cases, overlapping rolling windows and a moving
  edge on a record are refused by name. Section 6 of the same evidence.
- Authoring is a command surface over the file, never a second model object (#59,
  `docs/model-authoring.md`): `mantra model` (and `mantra_model_*()` in R, which pipe) applies
  `mantra-authoring`'s typed operation vocabulary — the one `mantra project transform` records —
  to a package under `Gate::Load` (the result must load against the grammar; whether it compiles
  is reported, never a refusal, so a model is built step by step), rewrites the file and prints the
  diff. An expression is given as text (`CL * (WT / 70) ^ 0.75 * exp(ETA_CL)`), bare names resolved
  by the model's declarations and every other node a call with the grammar's own field names; it is
  parsed at the command boundary into the typed graph and never stored, and `show` prints the graph
  back, round trip exact over every fixture. A component kind's slots come from the grammar's schema
  (`kinds`, the refusal naming every field, `--scaffold`), `new --template` starts from a compiling
  package, and `rename` classifies every string position or refuses by name.
  Issue #396 adds operations and leaves for output and input ports, a block's covariance structure
  and level, a covariate's imputation and an occasion effect, with `output` and `model` rename
  classes; their specs (`spec_text.rs`) are what `show` prints, read back over every committed model.
  Every likelihood, a shared hidden chain and a model-event rule have a text form in the grammar's own
  shape (`grammar_text.rs`: `tag(field = v)`, `{field = v}`, `[...]`, expression fields as
  expression text, a number for a `constant`, a bare word for a `residual`), read from the generated
  schema, printed by `show`, read back to the same typed value over every committed model, and taken
  by `add-endpoint`/`set-residual-error --likelihood`, `add-hidden-chain`, `add-model-event` (with
  `add-model-event-register` and the three removals, each a typed operation).
  Issue #336 (same doc) adds five behaviours, none a second language and none a new operation:
  a **draft status** on every edit report, `check`, `show --format json` and `mantra model status`
  (`status.rs`: `loadable`/`compiles`/`ready` apart, `ready` exactly the compiler's answer; every
  missing declaration with its path, found value, finite alternatives and a repair command, read
  from the id positions `rename` classifies and held to find nothing missing in any committed
  model that compiles; the compiler's refusal a finding of its own, placed at the declaration its
  sentence names, never hidden behind what is missing); an edit that applies still exits 0, and
  `--require compiles` refuses a non-compiling result, writes nothing and exits 1 (under the load
  gate, so the edit that completes a draft passes); `--summary` is stderr only (`Frontend::note`).
  **`model explain`** (`explain.rs`) reads fields, types, enumerations and nested definitions from
  the grammar's schema and reference classes from `rename`'s table; `explain/notes.json` holds
  what the grammar cannot (a residual parameter's scale, one compiling example per component and
  likelihood kind) and tests hold it to the grammar. **Macros** (`macros.rs`: `add-structural`,
  `add-effect --sd`, `set-covariance --correlation`, `add-endpoint --new-residual`) expand to
  existing operations, reported as those with a `macro` record of what was resolved; mapping and
  variance-or-SD are stated or refused, never assumed. **Batches**: `--to-batch FILE` appends a
  leaf's operations, `--preview` traces each operation's effect on the status
  (`trace_operations`), and `--expect-digest` holds a commit to a preview's `result_digest`.
  **`model review`** (`review.rs`, `mantra.model-review/v1alpha2` since #407; v1alpha1 kept
  read-only) restates what a model means (each effect's entry recognized by structure or `other`,
  every variance labelled with its SD, each endpoint's law composed from its likelihood's parts
  with every bound parameter's meaning owned by its family (`DistributionFamily::parameter_meaning`)
  at any depth, readers from one reference walk that says "unused" only when it classified every
  string, routes and dose sources from the model map, every covariate `requires_binding` unless
  `--events` shows otherwise; `--evaluate` previews predictions per endpoint and unit): an audit
  aid, never a proof. Its `coverage` ledger lists every model field `interpreted`, `generic` or
  `unavailable`: a new grammar field needs a `review::references::Section` (an exhaustive
  destructure refuses to compile without one) and is `generic` until a section claims it. A string
  position the rename classifier does not know makes the walk incomplete; add it to
  `rename.rs`'s classifier, never default it. The issue's moderated
  user study was not run (owner's decision); `validation/model_authoring` holds the scripted
  evidence (the oral model in 6 edits after `new` against 14).
  A builder that creates a few declarations takes their names (#507): `--scaffold ID,INDIVIDUAL=...`,
  `add-mixture --split PARAM=ID:V1,ID:V2`, `add-iov-lumped --effects`, `add-trajectory --block`, and
  `add_peripheral`'s `individuals`. A name not given takes the documented default (`<id>_i`,
  `<param>_<class>`, `<id>_OCC<k>`, `<curve>_IIV`), which nothing reads back; giving some of a list and
  not all is refused. `model review` states the scale a fit steps each parameter on, and `model
  coordinates` lists every coordinate as a request names it.
  `show --view map` (#223, research prototype, `docs/model-map.md`, `mantra-authoring`'s
  `model_map.rs`) prints the compiled plan as an N2 matrix (row source -> column target) with a
  relation ledger, `mantra.model-map/v1alpha2`: presentation data, never in a package or its hash;
  a `generic_ode` gives state dependencies and never an inferred flow, an absorption history an
  input relation and never nodes. Issue #334 added, from the same `ModelMap`: `--profile dependency`
  (a second matrix of parameters, effects and covariates by the nodes and relations that read them,
  `via` individual parameters; a network call is followed through its lowered definitions as one
  step `network:<id>.<output>`, and gives the state dependencies it reads), `--format tables` (`mantra.model-map-tables/v1alpha2`, flat rows),
  tiles of whole columns in compiled order, dose modifiers as nodes (each dose quantity a route
  reads, model- or record-supplied, a `dose_modifier` node `M` with its expression, reads and
  provenance and a `modify` relation `M` into each route's input node, one node per distinct
  quantity; `modifiers.rs`, shared by the projection and the migration), events, clocks and
  processed values as annotations (never relations), and `mantra plot model-map`, a plot-spec
  figure drawn by `mantra-plot-render` (fixed colour slots; `modify` shares the fifth with
  `removal`). `v1alpha1` maps and tables are read-only migration inputs (`model_map::read`, schemas
  kept; a document that does not say which quantity reads what is refused by name), read by `mantra
  plot model-map`; `validation/model_map` is the evidence.
- Models as text (#503, `docs/model-text.md`, `mantra-model-text`): a `.mantra` document is a source
  for a package and never a second model object; no field of a package says it was text. Expressions
  and nested records are `expression_text`'s and `grammar_text`'s own forms, and field names and
  words are computed from the schema, so a new kind or field needs no edit there. The readable rows
  (occasions, mixtures, hidden chains, model events and the rest) are one table, `spellings.rs`, each
  line a row's text beside the package fragment it means, read and written by the same line; what no
  line says falls back to the systematic form, so a readable row for a new field is optional and a
  wrong one fails a test and never an export. A new row or diagnostic code changes the generated
  `docs/model-text-reference.md` (`tests/guide.rs` fails until it is written again). A new **section**
  of `ScientificModel` does need one: add it to `vocabulary::DECLARATIONS`, or `export` refuses it by path.
  Never lost or assumed: declaration order, a declared Cholesky factor, a free covariance at zero
  against a fixed one (`Structure` is required from two effects up), an unverified unit, and an
  undeclared name, which is an error and never a covariate. An export is read back to the same
  canonical digest before it is returned. Requests (`Held parameters`, `Population prior`), recipes and `Build`
  sections stand beside the model and are in no package: a recipe runs only in `mantra dsl build`, in a build
  that names it, never on `check`, `fmt` or `export`; a build is chosen by `--build`, then the declared
  `Default build`, then `base`, never by order and never by falling back; a recipe's own names are read
  from what it declared and listed with roles, never guessed from their spelling. `Fit settings` and `Data` are
  the fit's options and events, resolved in one declared order. A `Composition` document names models in other
  files and is put together by the one `flatten` `mantra compose` runs (`src/composition.rs`): the host reads the
  files, a `Hash` row pins a child and a changed child is an error, never taken over silently, and a refusal is
  placed by putting one row at a time together, never by its wording.
  `Use DSL extension X` adds a heading (`docs/model-text-extensions.md`, `extension.rs`): a module returns core
  rows, which the ordinary reader then reads, so it can say nothing the language cannot, and a finding in a
  generated row is shown at the author's cell. Three modules are bundled. A project's own are listed in
  `mantra.lua`, pinned in `mantra.lock`, and run only under `--trust-project`; opening a document runs none.
  A package macro (`Expand model`) and a language extension are two registries, and neither is taken for the other.
- A `frem` section (#212, `docs/frem.md`) declares baseline covariates modelled jointly with the
  response effects: one Gaussian coordinate per covariate (a fixed `identity`/`log` transform with
  a declared reference and unit) as a trailing row of the single subject block, and a
  `covariate_mean`-role parameter as its mean. Compilation splits the block (the plan's Omega is the
  response block, `plan.frem()` the joint factor's covariate rows), and each subject's observed
  covariates are a Gaussian term `z_O | w` in the response effects' whitened coordinates, added
  where the prior is (`EtaSearchBasis`, the closures after `compose`, a cell-less chart coordinate
  of the moving basis): the Laplace value is then the joint observed-data likelihood `p(y, c_O)`
  with missing covariates marginalized, never imputed, and no small-residual construction. A
  command not taught the joint objective refuses a FREM model by name (`mantra-cli`'s
  `FREM_COMMANDS`); `validation/frem/README.md` is the evidence. Stage 2 adds **trajectories**
  (`frem.trajectories`, `mantra-model`'s `frem_trajectory.rs`): a covariate measured with error
  over time is a `generic_ode` state with its own random effects. Its `covariate_measurement`
  records (`measured_covariates` in the event document; a CSV measurement column emits one per
  row) are lowered to observations of the trajectory's endpoint, keeping their rows, and
  `LaplaceContinuous` integrates the response and trajectory effects together. A record is named
  by its row **and** endpoint (`mantra_engine::is_record_at`), since one CSV row can carry a
  response and a measurement. The trajectory declares its structural pathway
  (`structural_parameters`) and its covariance pathway (`associated_effects`, exactly the free
  Omega cells). A fit of one declaring both first checks they are identifiable apart
  (`mantra-information`'s `pathway_overlap.rs`: the efficient Laplace expected score information
  over the two pathways at the starting point), refuses an exact null by name and records the
  check in `FitResult::pathway_overlap`. Feedback, a dose into the trajectory, a measured
  covariate read as data and a response reading a trajectory effect are compile errors. `mantra
  frem predict` conditions on the records up to a cutoff (prospective: later ones kept, excluded,
  predicted, never read) or on all of them (retrospective), by the Laplace posterior with
  optional parameter draws. `validation/frem/longitudinal/` is the evidence (the weight/paracetamol
  example after Krzyzanski et al. 2019, built as a composition, with baseline, interpolation and
  frozen plug-in controls). A trajectory may instead be a **curve** (#216,
  `docs/covariate-trajectories.md`): `frem.trajectories[].curve` names an individual parameter that
  is an explicit function of a clock, observed through an output port that is exactly it (the
  response reading the curve does not inherit its effects; `TrajectorySource`), and `effects` may
  be empty while a parameter it reads is estimated (all held is refused in `with_held_parameters`);
  `mantra model add-trajectory` writes the named forms (linear, exponential, logistic, emax, rcs in
  time) from ordinary ops. `mantra identifiability`'s `laplace_expected_score_information` operator
  covers every coordinate pre-fit (unit diagonal, Monte Carlo error grouped by template subject;
  `--held-request` holds what the fit holds), and every report carries the pathway-overlap check.
  `validation/covariate_trajectories/` is the evidence. Categorical baseline covariates (#302, `frem.categorical`) take the
  **general location model**: relative-logit cell probabilities (a saturated cell table over several
  categoricals, additive level shifts plus declared `interactions`), and a shared within-cell Omega
  whose mean the level shifts. The cells compile to a synthetic `population_mixture` (reference cell
  last, so its ALR coordinates are the logits) whose per-class loops run over each subject's
  admissible cells only (`mantra_engine::frem::admissible_classes`: one when observed, the mixture when
  missing). The response-effect shift is a change of variable, every read of a shifted effect rewritten
  to `eta' + delta` after the transforms desugar (`frem_categorical::rewrite_response_shifts`), so no
  basis changes and a reported mode is `eta'`. An ordinal covariate may take the **latent threshold
  model** instead: a trailing latent row (mean 0, factor diagonal 1) cut at thresholds, its interval
  probability on the subject term (`frem_ordinal.rs`: Genz's BVND on duals, closed-form derivatives in
  f64; three or more refused), where Laplace is no longer exact. A cell table's metric is the
  complete-data information over the cells (`mantra-fit`'s `frem_cells.rs`); sparse cells are refused
  by `minimum_cell_subjects`, never pooled. `validation/frem/categorical/` is the evidence. Issue #213
  (research, `validation/frem_geometry/`, a `protocol.json` frozen from a development pilot whose
  digest the held-out runner and the renderer check) keeps a fitted baseline FREM's **association**
  (`A(S) = I(eta; z_S)` in nats, its increment `A(T | S)`, the canonical correlations; never Fisher
  information, a causal effect or a test) apart from the **experiment's information** (the exact
  marginal `p(y, c_O)` under a fixed, parameter-independent mask). `mantra-reference`'s
  `frem_geometry.rs` is the oracle (sweep, elimination determinants, inertia bisection, dense
  second-order `Jet2`, linear-Gaussian closed forms with Louis' identity over effects and missing
  covariates, a tensor Gauss-Hermite marginal whose error is read by doubling the nodes), and
  `crates/mantra-frem/examples/frem_geometry.rs` the research prototype. The frozen rule gave
  `no_go` for an association section in `frem report` (one interval over-covered) and `not_needed`
  for an information beyond the observed Laplace Hessian; `frem report` is unchanged. Production
  changes: the Louis information covers continuous baseline FREM plans (the conditional sampler's
  target carries a bound plan's covariate term; `louis.rs`'s `HeldEffects` takes the moving-basis
  blocks to fixed effects, since with `w` held an Omega coordinate acts through every record and
  its entries have no digits; a categorical cell table, an ordinal covariate and a `same` replica
  are refused by name; its default four chains of 500 draws under-report their own error), and
  `frem construct` starts from each pair's own correlation only where the pairwise covariance from
  every available value is not positive definite.
- A model reads time only by naming a **clock** (#303, `docs/model-ir.md` "Clocks"): the literal
  signed event time `{"op": "time", "unit": U}`, anchored `time_since`/`time_until` (a typed
  anchor, `select`, `side`), `nominal_time`, `regimen_cycle_time`, `phase` and `calendar` (the
  binding's timestamps, zone and fold rule, converted by exact instant arithmetic before any float).
  Every clock's `unit` is mandatory and must equal the events' time unit in scale (refused by name,
  never converted at run time); a read where an anchored clock has no anchor is refused per subject
  unless guarded by its own `has_time_anchor`, never 0. Each clock is a synthetic `fixed` slot
  (`scale * (a * time + b * offset)`; `mantra-model`'s and `mantra-engine`'s `clocks.rs`) resolved
  per subject from the canonical events, never from a kernel stream, solver segment or adjoint
  chunk, and every solve stops where its offset changes. A time-reading `generic_ode` stays on the
  integrator (`NotAffineReason::TimeCoefficient`), skips run batching and estimates its first step
  inside the solve (`keep_first_probe_inside`); closed-form kernels refuse a clock by name. Events
  may declare a signed `timeline` and a per-subject `state_start` (a negative time is refused
  without them; the initial state is evaluated there and at each reset). A `select` comparing a
  clock with a parameter in `generic_ode` dynamics is a moving switch instant, exact at every
  derivative order by flow composition, optionally under the model's declared `smoothing {width,
  unit}`; it is refused for a subject where it falls on a dose or reset, and in pointwise contexts.
  `inspect-model` lists `reads.time` and `reads.clocks`. `validation/clocks/` is the evidence, and
  the #212 worked example reads postnatal age from a `BIRTH` marker under the paper's rates.
- Model-triggered events (#194, `docs/model-events.md`): `scientific_model.model_events` rules
  (`mantra-model`'s `model_events.rs`; an optional field, so a package without one keeps its bytes and
  semantic hash) emit instantaneous doses, resets and solver stops at times the model computes: a trigger
  (`state_start`, a #303 record anchor with `first`/`index`/`each`, or an event of an *earlier* rule) plus
  a delay (literal or individual parameter) per event, a `repeat` series expanded at compile time, and a
  readable `model_event_reached(rule, ordinal)` leaf lowered to the #303 anchored moving switch of that
  event. The generated schedule is a pure function of plan, canonical events and parameters
  (`mantra-engine`'s `model_events.rs`, `resolve_schedule`), its total order `(time, priority, rule
  position, ordinal, firing)`, and each applied event is a stop and an exact jump in the `generic_ode`
  loops through `switch_jumps::Jumps` (every derivative order; an event at its own `reached` switch
  crosses with it). Refused by name: any tie with a supplied record, two rules at one time and priority,
  a non-positive delay, an instant that moves differently from another at the same time, a closed-form
  kernel the lowering cannot write (issue #332: `one_compartment_linear`, Michaelis-Menten, zero-order elimination,
  `matrix_exponential`, a mammillary dosed into central, into depots or into an absorption submodel, split fractions and release windows
  included (a generated dose joins the submodel's history and only a full reset, which empties it, is taken), and a transit kernel with a fixed integer stage count (on `staged_absorption`'s stage chain, a
  partial reset refused at compile; a population mixture included, a schedule per class, #512) run `state_start`, `record` and `event` rules themselves through
  `EventScheduler`; `model_events::lowering_reason`, exhaustive over the model's fields, says structurally what
  compiles the model as the `generic_ode` it solves instead, notice `lowered_for_model_events`: a threshold, a guard, a
  state read, any level but the subject, `dose_values` and the rest of that list; a new fast path must refuse
  a plan with rules, `kernel_program/model_event_gates.rs`), `iov_lumped` on a `generic_ode` (on those kernels
  a chain reads the effects of its root's group and an event acts in the group in force,
  `OccasionFeed::for_lumped`), an event applied after its root occasion left a truncated
  derivative window (`switch_jumps::Frame` moves the rest), transit dosing,
  every command but `simulate`, `evaluate-population`, `classify`, `diagnostics`, `information` (#512, each with the events' counts),
  `fit`, `fit-pipeline`, `uncertainty`, `model-events`, `vpc`, the trajectory's readers `outputs`, `metrics`,
  `explore` and `explore-sensitivity` (#512: rules run to the last record or read, and a metric is cut at every
  generated instant) and the leaves of `mantra qsp` (#479;
  every marginal optimizer, approximation and population objective on a
  single-level plan; the stages that read values alone, importance evaluation, both posterior samplers and NPAG, too; the
  EM stages over draws only where every free structural parameter is mu-referenced, and never the variational stage, issue #308,
  because Fisher's identity leaves out a jump that moves with the parameter, `rtr`, `bfgs` and `lbfgs` on every structure and `rbfgs` on group and group-chain plans
  (issue #331; the other line searches run there and are slow, ending unconverged, #494), each verified in
  `validation/model_events/objectives` and `structured`: one table of exhaustive matches,
  `mantra_fit::model_events_support`, read by every fit entry point, issue #326; the conditional first-order result
  names subjects whose decisions differ between mode and eta = 0). Model
  `dose_values` (a moving lag; a `record` trigger on its administration fires at that moving instant),
  `lag_spread` and `processed_values` run beside rules (issue #326): a generated stop at a model-placed
  administration or a spread corner is refused when the solve reaches it, and a processed read on a
  moving jump carries the jump's instant (`processed::Snapshot::instant`; this also fixed #317's reads on
  a model-lagged dose's jump); a threshold, delay or event value reading a processed value stays refused.
  Rule memory and guards (issue #326): `model_event_registers` (piecewise constant, no derivative) changed by a
  `set` event, read through the `register` leaf by guards, event and `set` values and dose values only; a rule's
  `guard` (DNF over `gt`/`ge`/`eq`) reads literals, parameters, registers and `assessed` (an endpoint's
  prediction from the state as the trigger leaves it), decided in time order by the decision pass
  (`model_events_detect::decide_subject`, one value-only solve per crossing and per guard instant), and refused by
  name where a margin within the runtime policy's `guard_margin` (default 1e-6, `--guard-margin`) would flip it; a `set` or breakpoint may sit at its trigger's
  instant (the total order gains the trigger record's place). A generated dose value may read the state with a
  declared `state_read` (`at_trigger`, captured where the solve applies the trigger; `before_application`, read
  inside the jump at its moving instant), exact at every order. On a group-level plan the decisions are made on
  each member's flow; on an occasion- or period-level plan the rounds solve the occasion-aware loop, a step read
  under the effects in force where it starts and a chain rooted at a crossing reading those at its instant
  (`model_events::ChainRoot`), and a held dose is a bioavailability of 0 (amounts stay positive, #99).
  `mantra simulate --guard-reads measured` reads the prediction with a residual draw (shared with the record at
  that instant, every record then drawn on its own stream), `--supplied-draws` (`mantra.simulation-draws/v1alpha1`)
  fixes random effects and residual draws; the report records each subject's events and guard decisions. A
  `generic_ode` model whose `dose_values` source an infusion's duration or rate takes it through the dose input
  slots (`has_dose_inputs`, ends moving exactly). `validation/model_events` compares mrgsolve's dynamic-dosing
  platelet example hour by hour (`just on-demand model-events-platelet`; the GPL files are fetched, never committed).
  A `threshold` trigger (stage 4) fires where a
  function of the amounts crosses a number in a direction (hysteresis): located inside the value-only
  solve on every accepted step's dense output (`model_events_detect.rs`, issue #326: sign changes by
  Illinois, turning points by golden section, one solve per crossing), its timing derivatives found
  exactly at every order when the solve reaches it (`Sides::locate`, a chord iteration in the carrier's
  algebra); a tangential crossing, a jump across the threshold and a turning point within `1e-8` of it
  are refused. A fit with thresholds or guards (single level, `rtr`) decides each evaluation's events on its own
  trajectory: decisions add no derivative term, the objective jumps where one changes, a trial in a refusal band is
  a refused trial, and the result's `model_events` states the smallest transversality and decisive guard margin at
  the estimates (`model_event_summary`). `mantra model-events` writes `mantra.model-event-trace/v1alpha1`. The independent
  oracle is `mantra-reference`'s `model_events.rs`; `validation/model_events/` is the evidence. No
  NONMEM/FOCEI compatibility is claimed from MTIME-like behavior.
- Rules triggered by a condition (#479, `docs/model-events.md` "Condition triggers",
  `mantra-model`'s and `mantra-engine`'s `condition_events.rs`): trigger `condition` with action
  `assign`, the events of SBML. They are a separate schedule from the other rules and never beside
  them: carried out one at a time by `precedence`, every condition read again after each.
  - A record at an event's time reads the state after it (every other rule refuses that tie).
  - Two events with no declared order are given only where both orders agree in value and
    derivatives. Never draw an order at random and never take declaration order for one.
  - `CompiledModelEvents::is_empty` counts them, so every guard that refuses rules refuses these; a
    reader of `rules` alone would not see them.
  - Refused for the subject by the solve: a touch, an equality of moving quantities, a condition a
    dose or reset turns, events at one instant that move differently, rules that never settle.
- Declared unit definitions (#240, `docs/unit-definitions.md`): `mantra.unit-definitions/v1alpha1`
  (`mantra_types::unit_definitions`) declares substances, molar masses and potency equivalences. Under
  it an annotation naming a declared substance is part of the unit, as two base dimensions per
  substance (its mass, its amount), so `mg{morphine}` never adds to `mg{hydromorphone}` or to an
  untagged `mg`, and a molar mass never applies to another substance; every other annotation keeps
  UCUM's meaning and is listed as ignored. A conversion that crosses one is declared and verified,
  never inserted: a binding profile names the definitions by digest (`bind-data --unit-definitions`)
  and writes its factor, the bound events embed them, a package that converts embeds them
  (`scientific_model.unit_definitions`, in the semantic hash) and reads a factor only through the
  `conversion_factor` leaf (typed `to/from` on the desugared model, then lowered to a literal before
  anything else compiles: definitions are fixed constants, an estimated potency is an ordinary
  parameter in a substance-ratio unit), the model/data boundary reads both sides under the two merged,
  a composition link may declare a `conversion`, and FREM rescales by the UCUM ratio only.
  `validation/units/README.md` ("Declared definitions") is the evidence.
- State-dependent dosing follow-ups (#197, `validation/state_dependent_dosing/README.md`): a dose belongs to
  the (occasion, period) pair of its nominal record (`occasions::DoseContexts`), and a model-sourced lag, rate
  or duration is carried at its moving instant under occasion/period effects and `iov_lumped` on every kernel,
  the loop switching back to the dose's own pair there as for a recorded lag (`generic_ode`:
  `Jumps::for_occasions`, `cross_due_into`); a truncated occasion scope refuses a moving instant by name. A
  `generic_ode`'s recorded infusion of a model-sourced amount or F is an input level of the right-hand side
  (`has_dose_input_levels`; an unset input slot reads as zero); its JVP and checkpointed adjoint resolve every
  dose (`simulate_subject_ode_scheduled_directional`; `resolve_adjoint_doses`, `AdjointDoseCotangents`). A
  mammillary `transit` submodel takes model `amount`/`lag`; every other absorption submodel's slots stay its
  own (decided). A closed-form component observed through an output port, or whose custom likelihood reads a
  `state` leaf, an individual parameter or a structural one through `fixed` (each held as a constant state
  `__likelihood_individual::<id>`; until #402 such a read compiled and failed at run time), compiles as
  the `generic_ode` it solves (notice `lowered_for_outputs`); the plan keeps the
  authored model, so a fit writes into the closed-form component and every recompile lowers again (#388,
  also for `lowered_for_model_events`). A state read in a
  likelihood travels on `Prediction::state` (`RecordState`: serialized amounts, never-serialized
  `CarriedState` duals), every derivative site evaluates the record's NLL in its own algebra
  (`mantra-engine`'s `state_likelihood.rs`), and its expected information is the Monte Carlo score metric.
- Declarative feed-forward networks (#56, `docs/neural-networks.md`, `mantra-model`'s `networks.rs`):
  `scientific_model.networks` declares inputs (unit and an explicit `(x - center) / scale`), dense
  layers (`identity`/`tanh`/`expit`/`softplus`; `relu`, `dropout` and `batch_norm` refused by name;
  row-major `width * fan_in` weights, optional bias, identity skips) and outputs (`identity` or
  `positive`, then `offset + scale * h` in a declared unit); a slot is a structural, real-domain,
  dimensionless parameter (one id in two slots is sharing) or a constant (frozen); a seeded Glorot
  recipe is recorded with the digest of its draw. `{"op": "network", ...}` reads one named output.
  Compilation lowers each distinct call first into synthetic `__network::` definitions of ordinary
  scalar ops (`ExecutableModelPlan::networks` keeps the structure), so every evaluator and
  derivative order is exact with no network-specific code; `mantra-reference`'s `networks.rs`
  (plain loops and hand-written backpropagation) is the oracle. A call reading the state is legal
  only in `generic_ode` derivatives; its definitions are dynamics-scoped (never event-scoped, read
  through by the affine proof). `mantra model add-network` (`add_network`) writes the weights
  `<ID>_L<l>_W<j>_<k>`/`_B<j>` drawn by the recipe; `mantra model apply-network`
  (`apply_network`, #447) writes one whose slots are stated, with its call sites, against a named
  base, and a network of constants alone has no coordinate and takes no weight route; `fixtures/neural_covariate` and
  `fixtures/neural_hybrid_ode` are the runnable examples (`validation/scripts/neural_network_examples.py`).
  The scalable fitting route for moderate networks is #103 (`network_reverse` for a call read once
  per subject, `network_forward` in the dynamics; the tested envelope and what is not claimed are
  `docs/neural-networks.md`, "The supported envelope"); a fit's parameter uncertainty is
  conditional on the weights held at their estimates by default (`network_weights`, never
  qualified), and the full fourth-order closure is refused by name past
  `FULL_CLOSURE_SUBJECT_BYTES_LIMIT`. A `network_roughness` population-prior factor
  (`docs/population-priors.md` section 15, `population_prior/roughness.rs`) penalizes an output's
  integrated squared curvature along declared input lines with exact derivatives through the
  network sweeps (`transform_curvature`); no normalizer, improper without its `weight_sd`; it
  steadied no learned curve in `validation/neural_roughness`, so no `tau` is recommended.
- Declared reactions (#329 slice 3, `docs/model-ir.md` "Reactions", `mantra-model`'s
  `reactions.rs`): a `generic_ode` component's optional `reactions` (an id, a signed stoichiometry
  over its states, a `mass_action` or `expression` rate, an `amount` or constant-volume
  `concentration` basis). The `derivatives` stay mandatory and are what every evaluator reads; the
  compiler proves them equal to `N v` by a structural normal form (sums of signed coefficient times
  sorted factor products, factors compared by canonical JSON) and refuses a mismatch by naming the
  unmatched terms, never by sampling. Refused by name: an unknown state, a zero or non-finite
  coefficient, a duplicate id, a reverse constant without both sides, a volume that reads a state or
  time, a proof past 4096 terms, the states of one reaction with differing declared units, and a
  composed child that declares reactions. Conserved moieties come from exact rational elimination
  (`None` where the arithmetic overflows: not determined, never guessed). A package without
  reactions keeps its bytes and semantic hash. The model map draws declared reactions as
  `declared_reaction` flows, and still infers none for a `generic_ode` without them.
- Bound resets (#495, `docs/data-binding.md` "Resets", decision record
  `docs/reset-steady-state-conventions.md`): a binding profile's `reset` and `reset_then_dose`
  EVID classes (and the ADPPK request's event classes of the same names) bind a reset row to a
  canonical reset of every compartment and a reset-then-dose row to two ordered records of one row.
  `resets.to` (`zero` or `declared_initial`) is required with either class and is carried by the
  bound document (`CanonicalEventDocument::resets`). The binder (`refuse_unstated_resets`) refuses
  by name a reset inside an infusion, before the last repeat of an `ADDL`, after an infusion the
  model resolves, and a row whose time goes back; `mantra-engine`'s `bound_resets.rs`, called from
  `validate_events_against_plan`, refuses `zero` against a declared initial state and a reset
  inside a model lag (a parameter-valued lag refuses every reset after a dose). A document with no
  `resets` is not read, and an authored reset keeps its meaning.
- Steady-state resets and dosing codes (#495, `docs/model-ir.md` "Steady-state resets",
  `docs/data-binding.md` "Steady-state doses"): `EventKind::Reset` carries an optional `steady_state`
  regimen (`mantra_types::steady_state`), never a field on `Dose`, so a kernel that does not compute one
  must refuse it (`mantra-engine`'s `steady_state::refuse`) and cannot drop it. The baseline is computed
  where a reset's is (`steady_state::baseline`): `(I - Phi)^-1 b` on the carrier for a linear system,
  certified Newton then chord steps for a nonlinear `generic_ode`, never derivatives of Newton's
  iterations. A `replace` cancels what is queued (`EventScheduler::end_what_is_queued_at`); a loop on
  `Jumps` refuses a model-supplied dose still pending (`refuse_pending_at`). Where a dose opens an
  occasion, the steady-state reset right before it at its time takes that occasion
  (`occasions::opens_at`), because it is the same row's history. A path that rewrites a
  subject's doses refuses one. `mantra-data`'s `dataset_codes.rs` owns the source codes (`steady_state`,
  `rate_codes`, `missing_tokens`, the class `other`) and the set `nonmem-codes/v1`, which expands to
  those declarations before anything is read and is never a default. Refusals are listed in
  `docs/model-ir.md`; keep the two in step.
- Declared state assignments (#329 slice 3, `docs/model-ir.md` "State assignments"): a
  `generic_ode` component's optional `assignments` (an id and a map from states to `initial_state`-
  shaped values), applied by a reset event that names one (`{"kind": "reset", "assignment": id}`):
  the named states take the values, evaluated at the reset with exact derivatives at every order,
  and every other state keeps its amount. The assignment travels on the `ClockInstant` the
  baseline is evaluated at (`ExecutableModelPlan::initial_state_forward`), so every evaluator that
  reads a baseline reads it; `InitialState::at_reset` and `reset_indices` take it. Refused by name:
  a duplicate id, no value, an unknown state, a negative literal, an event naming compartments
  beside an assignment, an undeclared assignment, a value that reads a covariate that changes within
  the subject (when the plan is bound, by the check an initial value has), and the closed-form
  dose-history kernels and a transit-dosed `generic_ode` (the checkpointed adjoint carries it since
  slice 5). A package without assignments keeps its
  bytes and semantic hash.
- Equilibrated state starts (#329 slice 3, `docs/qsp.md` "Equilibrated initial states",
  `mantra-model`'s `equilibrium.rs`): an event document's `state_start` may declare `equilibrate`
  (Newton or `auto` with pseudo-transient continuation, every number declared, optional
  pre-condition covariate values and an optional declared state assignment applied to the declared
  state before the root is found). The subject starts at the root of the `generic_ode` dynamics from
  the declared initial state, constant states and the declared reactions' conserved moieties held in
  place of the rows their elimination pivots on (an undeclared total is a singular system, refused
  by name); the value is found on values and the derivatives are implicit at every order (five chord
  steps on the caller's carrier, `CHORD_STEPS`). It travels on the state start's `ClockInstant`
  into `initial_state_forward`; `InitialState` keeps the declared state for resets. Refused by
  name: closed-form kernels, transit dosing, hidden quadratures, dynamics that read
  the time other than to switch at an instant (those start at the root after every switch, #479,
  `equilibrium.rs`'s `switch_late`), a root below
  `-absolute_floor`, occasion and `iov_lumped` schedules, model-triggered events and the factored
  joint pass. The checkpointed adjoint carries a root start (slice 5), seeding the root's
  forward-mode derivatives into its first chunk.
- Differential-equation classes beyond the ODE (#22, `docs/differential-equation-classes.md`, the
  capability matrix): four first slices, each refusing the others beside it. A `generic_ode` that
  declares algebraic variables and reads a delayed state, or declares `process_noise` beside either,
  is refused at compile by name; a spatial field is never beside another component.
- Algebraic variables (#22 slice 1, `docs/model-ir.md` "Algebraic variables",
  `docs/differential-dae.md`, `mantra-model`'s `algebraic.rs`). A `generic_ode` component's
  optional `algebraic` list (id, optional unit, constraint, optional guess) declares an index-one
  semi-explicit DAE, solved by nested elimination with exact derivatives at every order through
  chord iterations.
  - The compiler refuses a structurally singular matching of `g_z` by name.
  - The plan is never affine, and its slice, fixed-width, lane and recorded walks are refused or
    fall back to the map walk.
  - The constraints are tape outputs after the derivatives.
  - Refused by name: an id that collides, a non-finite guess, a constraint that reads `time`,
    transit dosing, processed values, model events, HMM chains, non-subject random effects, dose
    inputs, `equilibrate`, a composition child, the checkpointed adjoint and the affine split.
  - A package without the list keeps its bytes and semantic hash.
- Delayed states (#22 slice 1, `docs/model-ir.md` "Delayed states", `docs/differential-dde.md`,
  `mantra-model`'s `delays.rs`): `{"op": "delayed", "state", "lag", "unit"}` only directly inside a
  `generic_ode` component's derivatives, a constant lag (a positive literal or a population
  parameter whose domain excludes zero), and a required per-state `history` (`value` or `series`).
  It lowers to a synthetic tape slot that only the method-of-steps driver fills; every other
  evaluator fails with `delays::not_carried` or refuses the plan first with `refuse_delays`. Every
  derivative order on `bdf` and `tsit45` (and `auto` from second order up), so `mantra fit` fits a
  DDE; the occasion-aware, directional, decision-probe and adjoint evaluators refuse. State-dependent, time-varying, distributed and
  neutral delays are not expressible; transit dosing, processed values, model events, model dose
  values, a `gauss_hermite_cohort`, clock switches and composition are refused beside a delayed
  read. A package without delays keeps its bytes and hash.
- Process noise (#22 slice 1, `docs/model-ir.md` "Process noise", `docs/differential-sde.md`,
  `mantra-model`'s `process_noise.rs`): `generic_ode.process_noise` with named Wiener drivers, a
  diffusion matrix of expressions and `ito` | `stratonovich` (the latter only at a diffusion free
  of the state). Endpoints compile to the subject-level `kalman_innovation` family; exact scoring
  only for affine drift, constant diffusion and linear `additive_normal` read-outs, every other
  plan compiles, simulates, and refuses scoring by a recorded code. Refused beside processed values,
  an `omega` or `sigma` leaf in a diffusion entry, and on a composition child. A package without it
  keeps its bytes and hash.
- Spatial fields (#22 slice 1, `docs/model-ir.md` "Spatial fields", `docs/differential-pde.md`,
  `mantra-model`'s `spatial_fields.rs`): `scientific_model.spatial_fields` (one field, omitted when
  empty). Lowered first in compilation to a `generic_ode` on the declared mesh; never alongside
  another component. The sensor table makes K positions one endpoint and one residual law; records
  select by a declared `record_value` code, refused by name when missing or undeclared. Readers
  with no record refuse a sensor endpoint (`ode::readout_unsupported`). Authoring:
  `add_spatial_field`/`remove_spatial_field` operations; `review::references::Section::SpatialFields`;
  rename classes the field id as a component (and the reaction's `state(<id>)` leaf with it, so a
  rename moves both), the table output as an output and the coordinate as an individual. The model
  map draws the cells as states and each sensor port as a readout the endpoint observes; status
  counts a field as the model's component.
- Model-structure macros (#19, `docs/model-macros.md`, `mantra-macros`, `mantra model expand`): a
  `mantra.model-source/v1alpha1` names a base package and calls of Lua modules, every file by its
  SHA-256, and expands to an ordinary package before anything is compiled for work.
  - A module's `expand(context, arguments)` returns `TransformOperation`s (never `json_patch`),
    applied one at a time under `Gate::Load`; the result must compile. The grammar did not change:
    no field of a package says it was expanded, and its semantic hash is the hand-written model's.
  - An id a call adds carries the call's namespace, and an existing declaration is changed only
    where the call lists it under `changes` (`expand.rs`, `declared`, compares every declaration by
    label, so a new model section is covered without an edit there).
  - The source is expanded twice in fresh states and refused if the answers differ. `mantra-lua` is
    the one sandbox, shared with `mantra-sites`; no numerical crate may reach it (a test holds it).
  - `--model-source` puts the source, base, modules and report into a run's bundle after checking
    that they give MODEL's semantic hash; a remote job refuses it.
- Arbitrary user-supplied code in a package remains an explicit unsupported case. Do not add
  partial shortcuts: implement the full capability and derivative contract or preserve the
  rejection.
