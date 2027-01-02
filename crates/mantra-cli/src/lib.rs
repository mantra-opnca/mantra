use anyhow::{Context, Result};
use clap::{builder::TypedValueParser as _, Parser, Subcommand};
use mantra_api::information::MatrixFreeOperator;
use mantra_api::{
    benchmark, bundle, data, design, engine, explore, fit, geometry, identifiability, information,
    jobs, model, plot, project, screening, types,
};
use schemars::JsonSchema;
use serde::Serialize;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

pub mod aggregate_cli;
pub mod attribution;
mod average_models_cli;
mod benchmark_fit_cli;
pub mod build_identity;
#[cfg(feature = "model-text")]
mod build_record;
mod causal_er_cli;
pub mod decomposition_cli;
mod design_mie_be_cli;
pub mod discriminate_cli;
pub mod document_adapters;
pub mod document_catalog;
pub mod document_cli;
#[cfg(feature = "model-text")]
mod dsl_after_fit;
#[cfg(feature = "model-text")]
mod dsl_build;
#[cfg(feature = "model-text")]
mod dsl_bundle;
#[cfg(feature = "model-text")]
pub mod dsl_cli;
#[cfg(feature = "model-text")]
mod dsl_compose;
#[cfg(feature = "model-text")]
mod dsl_coverage;
#[cfg(feature = "model-text")]
mod dsl_extensions;
#[cfg(feature = "model-text")]
mod dsl_fit;
#[cfg(feature = "model-text")]
mod dsl_plot;
pub mod effect_discovery_cli;
pub mod evaluate_point_cli;
pub mod exchange_cli;
pub mod figure_cli;
mod fitted;
pub mod frem_cli;
mod geometric_residuals_cli;
pub mod jobs_cli;
mod macro_cli;
mod mie_be_cli;
pub mod model_cli;
mod nca_cli;
pub mod outcome;
pub mod pbpk_cli;
pub mod plot_cli;
mod posterior_cli;
pub mod postre_cli;
pub mod preview;
pub mod prior_cli;
pub mod progress;
pub mod project_cli;
pub mod qsp_cli;

pub mod device;
pub mod mmf_cli;
pub mod reduce_cli;
mod score_cli;
mod status_cli;
mod tuning_cli;
pub mod ui_contract;
mod update_check;
mod vpc_cli;

#[derive(Debug, Parser)]
#[command(
    name = "mantra",
    version,
    about = "Manifold Analysis and NLME Transport Runtime Architecture"
)]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
    /// Write `generic_ode` solver and conditional-mode loop telemetry to this path. The file is a cost
    /// diagnostic. Asking for it changes no numerical result, and a run bundle does not record it.
    /// Applies to whichever subcommand is run.
    #[arg(long, global = true, value_name = "PATH")]
    solver_telemetry: Option<PathBuf>,
    /// The hardware that solves a run's batches of models. `off` (the default) uses this machine's
    /// threads, and `cuda` uses its first CUDA device. The choice is runtime policy, like `--threads`,
    /// and changes no result by a bit.
    ///
    /// `fit` accepts `cuda` with `importance-sampling`, `importance-em`, `npag`, `saem`,
    /// `variational`, `metropolis-gibbs`, `nuts`, `lbfgs`, `bfgs`, `rbfgs`, `rtr`, `natural-gradient`,
    /// `fisher`, `euclidean`, `gage`, `cma-es`, `multistart` and `ess`. With `euclidean` the mode
    /// searches run on the device. With `gage`, `cma-es`, `multistart` and `ess` a search's candidates
    /// do. With `rtr`, the mode searches and gradients of a `LaplaceContinuous` fit run on the device,
    /// and a metric or Hessian stays on the threads.
    ///
    /// The other commands that accept it are `simulate`, `sir` of a single-level fit,
    /// `information --kind complete_data_louis`, `held-out-density`, `postre bank` and the `postre`
    /// methods on a draw bank (the draws and redraws), `qsp cohort`, `qsp surrogate-cohort`, `qsp abc`,
    /// `qsp simulate --vpop`, `qsp sensitivity` of an output, and `qsp fit` with a search under
    /// `weighted_residual_cost` (the candidates' scores).
    ///
    /// The model must qualify as well. Its value-only `generic_ode` solves step by `tsit45_jet` or
    /// `vern7_jet`, or it is a closed form other than transit absorption (the items are then
    /// observation terms, and a simulation's records). `saem`, `complete_data_louis`, `sir`, a
    /// population search and a subject-surface bank need such a second-order method too. `variational`
    /// and `nuts` need the checkpointed adjoint (`--ode-gradient`) under such a first-order method.
    /// `lbfgs` and `bfgs` need the contracted adjoint (`--ode-gradient contracted_adjoint`) under such
    /// a higher-order method. `rbfgs` and `rtr` take the contracted adjoint too, and without it only
    /// their mode searches run on the device.
    ///
    /// Any other run, and a program built without a device back end (the R package), refuses it by
    /// name. Work the device does not finish is computed on this machine and counted on stderr.
    #[arg(long, global = true, value_name = "DEVICE", default_value = "off", value_parser = ["off", "cuda"])]
    device: String,
    /// Override the `generic_ode` solver method for value-only solves (issue #137): `bdf`
    /// (default), `auto` (`tsit45`, falling back to `bdf` on a stiffness failure; issue #251),
    /// `tsit45`, `esdirk34`, `rodas4`, `rodas4_jet`, `tsit45_jet` (issue
    /// #434: `tsit45` on the physical-width jets, every step decided by the state's value alone,
    /// so every order takes the same steps; not on the matrix-free directional path) or
    /// `vern7_jet` (issue #437: Verner's 7(6) pair the same way, a step landing on every output
    /// time; refused with model events, windows, outputs and transit dosing). Omitting a
    /// `--generic-ode-solver-*` flag keeps that order's default: `bdf`, except `auto` at second order.
    #[arg(long, global = true, value_name = "METHOD")]
    generic_ode_solver_value_only: Option<String>,
    /// Override the `generic_ode` solver method for first-order (native sensitivity) solves.
    /// See `--generic-ode-solver-value-only`.
    #[arg(long, global = true, value_name = "METHOD")]
    generic_ode_solver_first_order: Option<String>,
    /// Override the `generic_ode` solver method for eta-only/joint second-order augmented
    /// solves. See `--generic-ode-solver-value-only`.
    #[arg(long, global = true, value_name = "METHOD")]
    generic_ode_solver_second_order: Option<String>,
    /// Override the `generic_ode` solver method for joint third-/fourth-order augmented
    /// solves. See `--generic-ode-solver-value-only`.
    #[arg(long, global = true, value_name = "METHOD")]
    generic_ode_solver_higher_order: Option<String>,
    /// Relative error tolerance of every `generic_ode` solve. Default `1e-8`. A looser tolerance is
    /// faster and shifts the optimum by a measured amount (`validation/generic_ode_speed/README.md`).
    /// Must be in (0, 1e-2].
    #[arg(long, global = true, value_name = "RTOL")]
    generic_ode_rtol: Option<f64>,
    /// Which backend executes a `generic_ode` component (issue #139): `auto` (the default) takes
    /// the one compilation resolved — the matrix exponential for a component proved affine in its
    /// state (`inspect-model` reports `affine_in_state`), the integrator otherwise — and
    /// `integrator` integrates every `generic_ode`, also a proved-affine one. `affine_split`
    /// (declared, issue #437) solves a component's feed-forward affine block (`inspect-model`
    /// reports `affine_split`) in closed form by the matrix exponential and integrates the rest
    /// with it as a known input, the error test reading the rest alone; it runs on `tsit45_jet` or
    /// `vern7_jet` at every order and is refused by name otherwise. The `--generic-ode-*` solver
    /// and tolerance flags apply only where the integrator runs.
    #[arg(long, global = true, value_name = "BACKEND")]
    generic_ode_backend: Option<String>,
    /// The linear solver of a `generic_ode`'s implicit (`bdf`, `esdirk34`, `rodas4`) value-only and
    /// first-order solves and of the checkpointed adjoint (issue #329, slice 5): `dense` (the
    /// default), `sparse` (sparse LU over the Jacobian's detected
    /// pattern: the same solve to the solver's tolerance, not the same bits), or `auto` (sparse
    /// where the component has at least 40 states and its derivatives' structural pattern fills at
    /// most 15% of the square, dense otherwise; decided from the structure, never from a solve).
    /// Second- and higher-order solves keep their own solvers.
    #[arg(long, global = true, value_name = "SOLVER")]
    generic_ode_linear_solver: Option<String>,
    /// The margin, as a fraction of a comparison's sides (at least one), within which a
    /// model-event guard's decisive comparison is refused by name (issue #326): runtime policy,
    /// recorded in run bundles. Default `1e-6`. Must be positive and below `1e-2`.
    #[arg(long, global = true, value_name = "MARGIN")]
    guard_margin: Option<f64>,
    /// The floor on a `generic_ode` algebraic root's constraint-Jacobian pivot, relative to its
    /// row of `[g_x g_z]` (issue #22, `docs/differential-dae.md`): below it the solve is refused by
    /// name, since the algebraic variables' derivatives there lose their digits without an error.
    /// Runtime policy, recorded in run bundles. Default `1e-6`. Must be in (0, 1). Read by models
    /// with algebraic variables alone.
    #[arg(long, global = true, value_name = "FLOOR")]
    algebraic_pivot_floor: Option<f64>,
    /// Absolute error tolerance of every `generic_ode` solve. Default `1e-10`. Must be positive.
    #[arg(long, global = true, value_name = "ATOL")]
    generic_ode_atol: Option<f64>,
    /// Factor applied to `--generic-ode-atol` for the derivative slots of the second- and
    /// higher-order `generic_ode` solves (issue #256, gate C); value slots keep the plain `atol`.
    /// Default `1e2` (derivative atol `1e-8` at the default `atol`). `1` gives the derivative
    /// slots the same `atol` as the value slots. Must be at least 1.
    #[arg(long, global = true, value_name = "FACTOR")]
    generic_ode_deriv_atol_factor: Option<f64>,
    /// Absolute tolerance of one named state of every `generic_ode` solve, in place of
    /// `--generic-ode-atol` for that state (issue #34), as `STATE=ATOL`; repeat for several. Its
    /// derivative slots take that times `--generic-ode-deriv-atol-factor`. A name that is not a
    /// state of the solved model is an error. For a state whose natural size is far from the
    /// others', such as a composite's PK amounts beside a PD response
    /// (`docs/model-composition.md`).
    #[arg(
        long = "generic-ode-state-atol",
        global = true,
        value_name = "STATE=ATOL"
    )]
    generic_ode_state_atol: Vec<String>,
    /// The most steps one drive of a `generic_ode` integrator may take before the solve fails by
    /// name as `StepBudgetExceeded` (issue #414); also how many Newton failures one solve, and
    /// error-test failures one implicit step, may meet. Default `5000`. Must be at least 1. A
    /// trial point that exceeds it is refused and stays in the fit's trace.
    #[arg(long, global = true, value_name = "STEPS")]
    generic_ode_step_budget: Option<usize>,
    /// Whether the forward sensitivities of a first-order `generic_ode` solve take part in its
    /// step-size control (issue #414): `included` (the default) or `excluded`, which tests each
    /// step on the state alone and carries the sensitivities along those steps, as forward-mode
    /// differentiation through a solver does. Applies to the first-order solves of `bdf`,
    /// `esdirk34` and `tsit45`; the sensitivities' own accuracy is then not controlled.
    #[arg(long, global = true, value_name = "CONTROL")]
    generic_ode_sensitivity_error_control: Option<String>,
    #[command(flatten)]
    progress: progress::ProgressArgs,
    /// Issue #288: write the run bundle as a run record into this project's store instead of
    /// a directory. The submitter of a project job injects it with `--attempt`; it is not a
    /// user flag, so it is hidden and a binding never sees it.
    #[arg(
        long,
        global = true,
        hide = true,
        value_name = "PROJECT",
        requires = "attempt"
    )]
    record_run: Option<PathBuf>,
    /// The attempt (job) id a `--record-run` run writes its record under: the bundle id becomes
    /// this id and the run id `run-<id>`.
    #[arg(
        long,
        global = true,
        hide = true,
        value_name = "ATTEMPT_ID",
        requires = "record_run"
    )]
    attempt: Option<String>,
}

// The flags of `mantra fit` but its inputs, its entry law, exclusion and checkpoints, which `mantra
// dsl fit` takes as the values that override a document's settings (issue #503). Not a doc comment:
// clap would take one for the command's own help.
#[derive(Debug, clap::Args)]
pub struct FitArgs {
    #[arg(long, default_value_t = 30)]
    pub(crate) max_iterations: usize,
    #[command(flatten)]
    pub(crate) stopping: StoppingArgs,
    #[command(flatten)]
    pub(crate) audit: ConditionalHessianAuditArgs,
    #[command(flatten)]
    pub(crate) marginal: MarginalApproximationArgs,
    #[command(flatten)]
    pub(crate) saddle: SaddleAuditArgs,
    /// `joint-simultaneous` (issue #21) is opt-in only — `rtr` remains the default. It has a
    /// measured convergence-budget gap on Tier-2-like regimes (correlated multi-eta Omega
    /// combined with sparse per-subject sampling, roughly <=3 observations/subject); prefer
    /// `rtr` there. See `validation/joint_simultaneous_step/README.md` §§8-12. An occasion- or
    /// group-level plan is fitted by its structure's fitter, stepped by any optimizer built for
    /// that structure (`mantra optimizers`, `latent_structures`; issues #314, #494); one that
    /// is not is refused by name, and a slow one says that it has not converged. See
    /// `validation/structured_optimizers/README.md`.
    #[arg(long, default_value = fit::OptimizerKind::default_kind().name(), value_parser = optimizer_value_parser())]
    pub(crate) optimizer: String,
    #[command(flatten)]
    pub(crate) runtime: RuntimePolicyArgs,
    /// Who chooses the `generic_ode` solver of the fit (issue #476): `declared`, the default,
    /// integrates on the solver methods `--generic-ode-solver-*` name or default to, and
    /// `per_fit` leaves one choice to the fit. It solves every subject once at the starting
    /// values on an explicit pair (`vern7_jet`, else `tsit45_jet`) and on the default methods,
    /// takes the pair for the whole fit where every solve arrives in no more steps, and starts
    /// the whole fit again on the default methods where a later solve fails or takes more.
    /// Taken by a `LaplaceContinuous` or adaptive Gauss-Hermite fit of a single-level
    /// integrated plan by an optimizer that reads `--joint-pass`, or, where the factored pass
    /// does not cover the plan (a network's weights, a baseline that reads the parameters), by
    /// one that reads the contracted adjoint; every other fit integrates as declared. The result's `ode_solver` entry says what was chosen, why, and any
    /// restart. Refused beside a named solver method. `docs/execution-contract.md`.
    #[arg(long, value_name = "CHOICE", value_parser = clap::builder::PossibleValuesParser::new(types::OdeSolverChoice::NAMES))]
    pub(crate) ode_solver: Option<String>,
    /// Issue #190: which operator supplies the fixed-effect block of the Fisher-type metric.
    /// Only meaningful for `optimizer` in {natural-gradient, fisher, rbfgs, rtr}; a
    /// non-default value is rejected, not silently ignored, for the others. The default
    /// `auto` is the historical `eta-zero` block, bit for bit, unless that block is
    /// numerically rank-deficient (e.g. a `random_effect_transforms` shape parameter, which
    /// the eta=0 linearization carries no information on), where it switches to
    /// `conditional-gauss-newton` and reports the switch. See
    /// `validation/random_effect_transforms/metric_degeneracy/README.md`.
    #[arg(long, default_value = "auto", value_parser = ["auto", "eta-zero", "conditional-gauss-newton"])]
    pub(crate) fixed_effect_metric: String,
    /// Issue #282: the coordinates `optimizer = joint-simultaneous` carries each subject's
    /// random effects in. `centered` (the default) carries `eta` itself, the better state
    /// where the data inform each subject's effects. `non-centered` carries `w` with
    /// `eta = B(theta) w`, `B B^T = Omega`, so the effects move with Omega: the state for an
    /// optimum at or near a singular Omega, where the centered step can stall, and slower
    /// where Omega is well inside the cone. Either stops on the gradient over `(theta, w)`,
    /// and a non-default value is named in the result's `optimizer`. No other optimizer
    /// carries the random effects as a state; a non-default value is rejected for them, not
    /// silently ignored. See `validation/joint_simultaneous_step/README.md` section 3c.
    #[arg(long, default_value = "centered", value_parser = ["centered", "non-centered"])]
    pub(crate) latent_coordinates: String,
    /// The parameter-uncertainty request the fit's default uncertainty step reads (as
    /// `mantra uncertainty --request`): which metric, chart and provider; every field at
    /// its default without one.
    #[arg(long)]
    pub(crate) uncertainty_request: Option<PathBuf>,
    /// Draw this many parameter samples; the flag alone draws 1000.
    #[arg(long, num_args = 0..=1, default_missing_value = "1000")]
    pub(crate) uncertainty_draws: Option<usize>,
    /// Score each uncertainty draw's objective difference from the fit (dOFV); read with
    /// `--uncertainty-draws`.
    #[arg(long)]
    pub(crate) uncertainty_d_ofv: bool,
    /// Leave the parameter uncertainty out of the result: `uncertainty` is null, or, for a
    /// first-order fit, absent with `uncertainty_not_requested` saying why. A stage that
    /// computes no parameter uncertainty (iterative two-stage, SAEM, importance sampling,
    /// variational, posterior sampling, NPAG) is the same with and without it.
    #[arg(long)]
    pub(crate) no_uncertainty: bool,
    /// Issue #199: holds selected structural/residual parameters or whole/diagonal-sub-block
    /// Omega/Pi covariance groups at their model-declared values while the rest of the
    /// population fit proceeds — a `mantra.held-parameter-request/v1alpha1` document (see
    /// `docs/model-ir.md`). Supported for every `optimizer` above, `joint-simultaneous`
    /// included (issue #210). A held-*zero* (exactly
    /// deterministic) Omega group is supported for evaluation/diagnostics/simulation but not
    /// yet for population-level fitting itself; `mantra fit` rejects it explicitly rather
    /// than silently misfitting.
    #[arg(long)]
    pub(crate) held_request: Option<PathBuf>,
    /// Issue #100: a `mantra.output-trace-request/v1alpha1` document evaluated at the fitted
    /// model (fitted estimates, conditional modes from this fit's own evaluation). The report
    /// is written into the run bundle beside the request, which it echoes by hash; it needs
    /// `--bundle`, and is computed only when asked for. Repeatable (issue #327): the first
    /// request and report are `output-trace-request.json` and `output-traces.json`, the
    /// `n`-th `output-trace-request-n.json` and `output-traces-n.json` (an individual and a
    /// typical profile from one fit).
    #[arg(long, requires = "bundle")]
    pub(crate) output_trace_request: Vec<PathBuf>,
    /// Issue #306: a `mantra.global-search-request/v1alpha2` document, required by the
    /// global searches (`--optimizer gage`, `cma-es` or `multistart`) and refused for every
    /// other optimizer: the searched chart coordinates and their boxes, the algorithm and its
    /// operators, the budget, seed and stop tests, and an optional basin inventory and local
    /// polish (multistart's local fits). Every candidate is scored by the fit's own objective,
    /// and `gage` and `cma-es` test no gradient; see `docs/global-start.md`. The bundle
    /// carries the request and every candidate (`search-archive.ndjson`).
    #[arg(long)]
    pub(crate) search_request: Option<PathBuf>,
    /// The project a search request's seeds name attempts of (issue #306): each such seed is
    /// read from the attempt's recorded estimates, checked against the SHA-256 the seed
    /// declares, and put in the searched chart coordinates before the fit.
    #[arg(long, requires = "search_request")]
    pub(crate) search_project: Option<PathBuf>,
    /// Issue #413: the trust-region step `rtr` takes, on a plan of any latent structure but
    /// a segmented one. `riemannian` (the default) is rtr's own: the truncated
    /// conjugate-gradient solve in the fit's metric, unchanged bit for bit. `conventional` is
    /// Coleman and Li's interior trust region over a declared box of chart coordinates
    /// (`--trust-region-bounds`), in chart units, with fides's acceptance and radius rules;
    /// it stops on the scaled gradient, which vanishes at an optimum on a side. The result's
    /// optimizer names it (`[trust_region=conventional]`), a coordinate the box holds at a
    /// side is named `estimate_at_declared_bound` and leaves the uncertainty unqualified,
    /// and every other optimizer refuses it by name. See `docs/conventional-trust-region.md`.
    #[arg(long, default_value = "riemannian", value_parser = ["riemannian", "conventional"])]
    pub(crate) trust_region_step: String,
    /// Issue #413: the box and units of `--trust-region-step conventional`, a JSON document
    /// `{"bounds": [...], "scales": [...]}`: each bound a target (`{"kind": "parameter", "id":
    /// "CL"}`) with a `natural`, `natural_offset`, `chart` or `chart_offset` range, each scale the
    /// unit of an unbounded coordinate with none of its own (`mantra model coordinates` lists the
    /// targets and previews the limits). A coordinate not named is
    /// unbounded; absent, every coordinate is. A start not strictly inside is refused, never
    /// clipped.
    #[arg(long)]
    pub(crate) trust_region_bounds: Option<PathBuf>,
    /// Alternating updates of a neural model's weights and its other population parameters
    /// (issue #177), as `NETWORK,POPULATION` steps per turn, for example `5,5`: `bfgs` and
    /// `lbfgs` only, on the same objective and the same convergence test. Absent, every
    /// coordinate moves at once. The result's optimizer names it.
    #[arg(long, value_name = "NETWORK,POPULATION")]
    pub(crate) block_schedule: Option<String>,
    /// Issue #368: a group-LASSO request, required by `--optimizer group-lasso` and refused
    /// for every other optimizer: groups of real-domain fixed effects, the penalty `lambda`,
    /// each group's weight (the root of its size unless given) and each parameter's unit.
    /// The fit minimizes `LaplaceContinuous` plus `lambda sum_g w_g ||u_g theta_g||` on a
    /// single-level plan; its estimate is `lasso(<objective>)`, recorded with the likelihood
    /// and the penalty apart, and is refused by every reader of a marginal fit
    /// (uncertainty, SIR, the score screen, PostRe's banks, information criteria). See
    /// `docs/group-lasso.md`. The bundle carries the request.
    #[arg(long)]
    pub(crate) group_lasso_request: Option<PathBuf>,
    /// The population objective (issues #305, #222): `marginal-integral` (the default; the
    /// `LaplaceContinuous`, adaptive Gauss-Hermite or expected-curvature Laplace objective),
    /// or a first-order Gaussian law, optimized only by `--optimizer
    /// full-fisher-rao-trust-region`: `first-order-gaussian-continuous` (linearized at eta = 0)
    /// or `first-order-conditional-gaussian-continuous` (linearized at each subject's
    /// conditional mode), or `prior-moment-gaussian-continuous` (the Gaussian with the
    /// records' prior moments under a fixed Gauss-Hermite rule; a research pilot, issue #222,
    /// `--prior-moment-nodes`). A first-order fit is a final estimate of its named law, with a
    /// covariance from the law's own Fisher information, written as a `mantra.stage-result`
    /// (`docs/lower-laplace.md`); it is never an estimate of a marginal objective.
    /// `iterative-two-stage-gaussian`
    /// is the iterative two-stage recovery stage, run only by `--optimizer
    /// iterative-two-stage` (issue #307, `docs/iterative-two-stage.md`), whose iterates
    /// `LaplaceContinuous` evaluates; it too is a recovery stage with no uncertainty.
    #[arg(long, default_value = "marginal-integral", value_parser = FIT_POPULATION_OBJECTIVES)]
    pub(crate) population_objective: String,
    /// The first-order objective's Fisher information: `full` (the default) or the
    /// experimental `block-diagonal` comparator.
    #[arg(long, value_parser = ["full", "block-diagonal"])]
    pub(crate) first_order_information: Option<String>,
    /// The points per dimension of `prior-moment-gaussian-continuous`'s fixed Gauss-Hermite
    /// rule (issue #222, research pilot): 3 (the default) or 5.
    #[arg(long, value_parser = ["3", "5"])]
    pub(crate) prior_moment_nodes: Option<String>,
    /// The first-order recovery step's declared rules, a JSON `FisherRaoTrustRegionPolicy`
    /// (step control, radius rules, ratio thresholds, evaluation budget); omitted, the
    /// uncalibrated `provisional_v0` preset.
    #[arg(long)]
    pub(crate) fisher_rao_request: Option<PathBuf>,
    /// The iterative two-stage stage's declared rules, a JSON `IterativeTwoStagePolicy`
    /// (conditional-maximization steps, fixed-point tolerance, failed-subject policy);
    /// omitted, the defaults (issue #307).
    #[arg(long)]
    pub(crate) its_request: Option<PathBuf>,
    /// The SAEM reference stage's declared rules, a JSON `SaemPolicy` (seed, chains,
    /// kernels, burn-in and averaging schedule, retention, stationarity test); omitted, the
    /// defaults (issue #54).
    #[arg(long)]
    pub(crate) saem_request: Option<PathBuf>,
    /// The importance-sampling evaluation's declared rules, a JSON `ImportanceSamplingPolicy`
    /// (seed, draws per subject, proposal family and scale, the effective-sample-size rule);
    /// omitted, the defaults (issue #54).
    #[arg(long)]
    pub(crate) importance_request: Option<PathBuf>,
    /// The importance-sampling EM stage's declared rules, a JSON `ImportanceEmPolicy` (seed,
    /// starting draws, proposal and its policy, iterations, the ascent rule, the final
    /// evaluation's rules); omitted, the defaults (issue #304).
    /// `docs/requests/importance-em-mode-refreshed-normal.json` is the mode-refreshed preset
    /// (IMPMAP-style proposal refresh, a search term only): normal proposals at unit scale,
    /// re-centred on every subject's mode and observed conditional Hessian at every iterate
    /// (issue #438, `docs/importance-em.md`).
    #[arg(long)]
    pub(crate) importance_em_request: Option<PathBuf>,
    /// The variational stage's declared rules, a JSON `VariationalPolicy` (seed, posterior
    /// family, draws and whether they are fixed, the schedule and its optimizers, the
    /// posteriors' start, iterations, tolerances); omitted, the defaults (issue #55,
    /// docs/variational.md). Its `amortization` block gives every posterior by one encoder
    /// trained with the parameters (its shape and inputs, the pretraining and the warm-up,
    /// subjects per batch); hold Omega with `--held-request` for a fixed prior.
    #[arg(long)]
    pub(crate) variational_request: Option<PathBuf>,
    /// Where a step of the variational stage is checked, the request's `step_check`
    /// (docs/variational.md): `same-draws`, the default, evaluates the new point on the step's
    /// own draws and again on the next iteration's; `next-draws` evaluates it on the next
    /// iteration's alone, for about half the work. Joint Adam on fresh draws without an encoder
    /// only. It sets the field of `--variational-request`, which it needs (issue #484).
    #[arg(long, requires = "variational_request", value_parser = ["same-draws", "next-draws"])]
    pub(crate) variational_step_check: Option<String>,
    /// A posterior sampler's declared rules (`nuts`, `metropolis-gibbs`), a JSON
    /// `PosteriorSamplingPolicy` (seed, chains, warm-up and retained draws, starts, latent
    /// retention, the output model, the qualification rule, the kernel's settings); omitted,
    /// the defaults. Needs `--population-prior` (issue #304).
    #[arg(long)]
    pub(crate) sampling_request: Option<PathBuf>,
    /// NPAG's declared rules, a JSON `SupportDistributionPolicy`: the box of random-effect
    /// coordinates the support lives in (required), the initial grid, the grid and
    /// interior-point settings, the shared parameters' rounds, the subject limit, the probes
    /// and an optional bootstrap (issue #304, docs/nonparametric.md).
    #[arg(long)]
    pub(crate) support_request: Option<PathBuf>,
    /// The segmentation request of a model with an `inferred_occasion` block (issue #293,
    /// `docs/segmented-iov.md`), a `mantra.segmentation-request/v1alpha1`: candidate cuts,
    /// admissibility, the configuration cap and the analysis (`mixture`, the
    /// `SegmentedIovMixtureLaplace` objective; or `profile_map`, a comparator). Required to fit
    /// such a model; refused by name for every other.
    #[arg(long)]
    pub(crate) segmentation_request: Option<PathBuf>,
    /// A latent seed (`mantra.stage-result`'s `header.latent_seed`: whitened modes with the
    /// factor they are whitened by, by effect id) to start each subject's first mode search
    /// from (issue #307). Every search still runs. What a project's pipeline stage passes on
    /// from an iterative two-stage source.
    #[arg(long)]
    pub(crate) latent_seed: Option<PathBuf>,
    /// A `mantra.fit-stage-request/v1alpha1` document: the optimizer and the whole fit
    /// configuration of one pipeline stage (issue #305), the form a project's stage attempt
    /// runs. It refuses every flag that sets the optimizer or the configuration; runtime
    /// policy, held parameters and uncertainty flags still apply.
    #[arg(long)]
    pub(crate) stage_request: Option<PathBuf>,
    /// A `mantra.population-prior/v1alpha1` document (issue #202, `docs/population-priors.md`):
    /// the fit minimizes the objective's negative log-likelihood plus the prior's negative log
    /// density, a maximum a posteriori estimate, recorded with both parts. Every catalog
    /// optimizer reads it. Its uncertainty report adds `posterior_local`; draws, dOFV and SIR
    /// are refused. The posterior samplers (`nuts`, `metropolis-gibbs`; issue #304) require one
    /// and sample the posterior it defines instead. Check a prior first with `mantra prior
    /// check`.
    #[arg(long)]
    pub(crate) population_prior: Option<PathBuf>,
    /// Issue #185: how the occasion-level fit (a plan with an occasion-level block, fitted by
    /// the occasion fitter under any optimizer it lists) searches each subject's `[eta; kappa]`
    /// mode:
    /// `warm-start-with-predictor` (the default), `warm-start`, `cold-start`, or
    /// `inexact-inner` (a capped search, `--inexact-inner-max-iterations`, default 1).
    /// Refused for a plan without an occasion-level block. See
    /// `validation/iov_fitting/README.md`.
    #[arg(long, value_parser = ["cold-start", "warm-start", "warm-start-with-predictor", "inexact-inner"])]
    pub(crate) inner_treatment: Option<String>,
    /// The mode-search cap of `--inner-treatment inexact-inner`; refused without it.
    #[arg(long)]
    pub(crate) inexact_inner_max_iterations: Option<usize>,
    /// Issue #185: the occasion-level fit's expected-information metric: `block-diagonal`
    /// (the default; every cross block dropped) or `dense` (the cross blocks among Omega, Pi,
    /// Rho and the residual kept). Refused for a plan without an occasion-level block, for an
    /// optimizer that steps in no metric (issue #314), and `dense` for a plan whose metric is
    /// a Monte Carlo score outer product. See
    /// `validation/occasion_metric_density/README.md`.
    #[arg(long, value_parser = ["block-diagonal", "dense"])]
    pub(crate) occasion_metric: Option<String>,
    /// Issue #185: the central finite-difference step of the Laplace log-determinant's
    /// gradient in the occasion- and group-level fits (default 1e-4; the occasion fit
    /// differences along the mode's linearized path, issue #257). Refused for a
    /// single-level plan.
    #[arg(long)]
    pub(crate) logdet_finite_difference_step: Option<f64>,
    /// Issue #293 (gate G1): how the occasion-level fit takes the Laplace log-determinant's
    /// gradient and curvature: `linearized-finite-difference` (the default: a central
    /// difference along the mode's linearized path and a secant curvature) or `exact` (the
    /// exact gradient and Hessian from a fourth-order pass, for few occasions per subject;
    /// refused by name where it does not cover the plan). Refused for a plan without an
    /// occasion-level block. See `validation/occasion_exact_closure/README.md`.
    #[arg(long, value_parser = ["linearized-finite-difference", "exact"])]
    pub(crate) occasion_logdet: Option<String>,
    #[arg(long)]
    pub(crate) output: Option<PathBuf>,
    #[arg(long)]
    pub(crate) bundle: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) model_source: macro_cli::ModelSourceArgs,
    #[cfg(feature = "model-text")]
    #[command(flatten)]
    pub(crate) build_record: build_record::BuildRecordArgs,
    #[arg(long)]
    pub(crate) overwrite: bool,
}

impl Command {
    /// The declared zero-variance exclusion of a command that takes one (issue #312); none for
    /// every other command, which does not accept the flag.
    fn zero_variance(&self) -> ZeroVarianceArgs {
        match self {
            Command::EvaluatePopulation { zero_variance, .. }
            | Command::Diagnostics { zero_variance, .. }
            | Command::Information { zero_variance, .. }
            | Command::Explore { zero_variance, .. }
            | Command::ExploreSensitivity { zero_variance, .. }
            | Command::LaplaceAdequacy { zero_variance, .. }
            | Command::Identifiability { zero_variance, .. }
            | Command::BenchmarkFit { zero_variance, .. }
            | Command::Fit { zero_variance, .. }
            | Command::FitPipeline { zero_variance, .. }
            | Command::Geometry { zero_variance, .. } => *zero_variance,
            _ => ZeroVarianceArgs::default(),
        }
    }

    /// The declared entry law of a command that takes one (issue #401); none for every other.
    fn entry_law(&self) -> Option<engine::time_to_event::EntryLaw> {
        match self {
            Command::EvaluatePopulation { entry_law, .. }
            | Command::Diagnostics { entry_law, .. }
            | Command::Simulate { entry_law, .. }
            | Command::Fit { entry_law, .. } => entry_law.entry_law,
            _ => None,
        }
    }

    /// The subcommand's name, and whether this invocation writes a structured payload (a JSON
    /// result or a bundle manifest) to stdout: every command that has an `--output` prints there
    /// without one, a bundle's manifest included. Status is never resolved to that stream
    /// (issue #76). Exhaustive, so a new command must decide.
    fn invocation(&self) -> (&'static str, bool) {
        match self {
            Command::BindData { output, .. } => ("bind-data", output.is_none()),
            Command::GenerateEvents { output, .. } => ("generate-events", output.is_none()),
            Command::ValidateData { output, .. } => ("validate-data", output.is_none()),
            Command::InspectModel { output, .. } => ("inspect-model", output.is_none()),
            Command::SpatialRefinement { output, .. } => ("spatial-refinement", output.is_none()),
            Command::Compose { .. } => ("compose", false),
            Command::ComposeStage { .. } => ("compose-stage", false),
            Command::ComposeRebindEvents { output, .. } => {
                ("compose-rebind-events", output.is_none())
            }
            Command::LowerModel { output, .. } => ("lower-model", output.is_none()),
            Command::Units { .. } => ("units", true),
            Command::InspectOccasions { output, .. } => ("inspect-occasions", output.is_none()),
            Command::InspectSegmentation { output, .. } => {
                ("inspect-segmentation", output.is_none())
            }
            Command::Imm { output, .. } => ("imm", output.is_none()),
            Command::ModelEvents { output, .. } => ("model-events", output.is_none()),
            Command::Simulate { output, .. } => ("simulate", output.is_none()),
            Command::Metrics { output, .. } => ("metrics", output.is_none()),
            Command::Outputs { output, .. } => ("outputs", output.is_none()),
            Command::Design { output, .. } => ("design", output.is_none()),
            Command::ScreenModels { output, .. } => ("screen-models", output.is_none()),
            Command::ScreenCovariates { output, .. } => ("screen-covariates", output.is_none()),
            Command::SearchCovariates { output, .. } => ("search-covariates", output.is_none()),
            Command::DesignSampling { output, .. } => ("design-sampling", output.is_none()),
            Command::Explore { output, .. } => ("explore", output.is_none()),
            Command::ExploreSensitivity { output, .. } => ("explore-sensitivity", output.is_none()),
            Command::EvaluatePopulation { output, .. } => ("evaluate-population", output.is_none()),
            Command::EvaluatePoint { output, .. } => ("evaluate-point", output.is_none()),
            Command::Diagnostics { output, .. } => ("diagnostics", output.is_none()),
            Command::Information { output, .. } => ("information", output.is_none()),
            Command::Decode { output, .. } => ("decode", output.is_none()),
            Command::Score { output, .. } => ("score", output.is_none()),
            Command::Vpc { output, .. } => ("vpc", output.is_none()),
            Command::NcaCheck { output, .. } => ("nca-check", output.is_none()),
            Command::CausalEr { output, .. } => ("causal-er", output.is_none()),
            Command::MieBe { output, .. } => ("mie-be", output.is_none()),
            Command::AverageModels { output, .. } => ("average-models", output.is_none()),
            Command::GeometricResiduals { output, .. } => ("geometric-residuals", output.is_none()),
            Command::DesignMieBe { output, .. } => ("design-mie-be", output.is_none()),
            Command::Classify { output, .. } => ("classify", output.is_none()),
            Command::Geometry { output, .. } => ("geometry", output.is_none()),
            Command::LaplaceAdequacy { output, .. } => ("laplace-adequacy", output.is_none()),
            Command::Identifiability { output, .. } => ("identifiability", output.is_none()),
            Command::StructuralIdentifiability { output, .. } => {
                ("structural-identifiability", output.is_none())
            }
            Command::BenchmarkFit { output, .. } => ("benchmark-fit", output.is_none()),
            Command::Uncertainty { output, .. } => ("uncertainty", output.is_none()),
            Command::Sir { output, .. } => ("sir", output.is_none()),
            Command::Fit { args, .. } => ("fit", args.output.is_none()),
            Command::FitPipeline { output, .. } => ("fit-pipeline", output.is_none()),
            Command::VerifyBundle { output, .. } => ("verify-bundle", output.is_none()),
            Command::Optimizers => ("optimizers", true),
            Command::Commands => ("commands", true),
            Command::References { .. } => ("references", true),
            Command::UpdateCheck { .. } => ("update-check", true),
            Command::HeldOutDensity { output, .. } => ("held-out-density", output.is_none()),
            Command::ObjectiveDecomposition { output, .. } => {
                ("objective-decomposition", output.is_none())
            }
            Command::Schema { .. } => ("schema", false),
            Command::Ui { .. } => ("ui", false),
            Command::Status { .. } => ("status", true),
            Command::Project { action } => (action.name(), true),
            Command::Model { action } => (action.name(), true),
            Command::Frem { action } => (action.name(), true),
            Command::Postre { action } => (action.name(), true),
            Command::ProposeEffect { action } => (action.name(), true),
            Command::Aggregate { action } => (action.name(), true),
            Command::Qsp { action } => (action.name(), true),
            Command::Pbpk { action } => (action.name(), true),
            Command::Reduce { action } => (action.name(), true),
            Command::Mmf { action } => (action.name(), true),
            #[cfg(feature = "model-text")]
            Command::Dsl { action, .. } => (action.name(), true),
            Command::Exchange { action } => (action.name(), true),
            Command::Discriminate { action } => (action.name(), true),
            Command::Prior { action } => (action.name(), true),
            Command::Document { action } => (action.name(), action.result_on_stdout()),
            Command::Plot { action } => (action.name(), true),
            Command::Job { action } => (action.name(), true),
            Command::Site { .. } => ("site-check", true),
            Command::SuperviseJob { .. } => ("supervise-job", false),
        }
    }
}

// The declared stopping and step-acceptance rules of a fit (issue #263), shared by every `fit*`
// command. Every flag defaults to the fitter's own rule, bit for bit; a flag the chosen
// optimizer does not read is an error, not silently ignored. See `docs/extending-optimizers.md`.
// A plain comment, not a doc comment: clap would use a doc comment as the `about` of a flattening
// subcommand that has none of its own (here `fit`), changing the root help.
#[derive(clap::Args, Debug, Clone)]
struct StoppingArgs {
    /// Plateau stop's objective-change test: `historical` (the fitter's own: absolute for the
    /// trust-region fitters, relative for the others), `absolute` (change < `objective_tolerance`)
    /// or `relative` (change < `objective_tolerance * (1 + |objective|)`).
    #[arg(long, default_value = "historical", value_parser = ["historical", "absolute", "relative"])]
    plateau_objective: String,
    /// Trust-region plateau's step-length condition: `historical` (step < 1e-5), `none`, or a
    /// bound. Trust-region fitters (`rtr`, on a plan of any latent structure) only.
    #[arg(
        long,
        default_value = "historical",
        value_name = "historical|none|BOUND"
    )]
    plateau_step_gate: String,
    /// Trust-region step acceptance: a step is taken when the actual-to-predicted reduction
    /// exceeds this (default 1e-4). Must be in [0, 0.25).
    #[arg(long, value_name = "RATIO")]
    acceptance_ratio: Option<f64>,
    /// Smallest trust-region radius (default 1e-12).
    #[arg(long, value_name = "RADIUS")]
    radius_min: Option<f64>,
    /// Largest trust-region radius (default 100).
    #[arg(long, value_name = "RADIUS")]
    radius_max: Option<f64>,
    /// Armijo sufficient-decrease constant of the line-search optimizers: a step is taken when it
    /// delivers at least this fraction of the decrease its gradient predicts (default 1e-2). A
    /// value as small as 1e-4 accepts much longer steps.
    #[arg(long, value_name = "C1")]
    armijo_c1: Option<f64>,
    /// Factor a rejected line-search step is multiplied by (default 0.5).
    #[arg(long, value_name = "FACTOR")]
    armijo_backtrack: Option<f64>,
    /// Trials before a line search gives up (default 20 for natural-gradient, fisher and
    /// euclidean; 25 for bfgs, lbfgs and rbfgs).
    #[arg(long, value_name = "N")]
    armijo_max_trials: Option<usize>,
    /// End the fit, not converged, at the first point where a subject's (or group's) conditional
    /// Hessian has a prior-whitened eigenvalue under this (issue #271). Off by default: the fit's
    /// `conditional_hessian_audit` reports such a block either way, and stopping on it saves
    /// iterations without changing the estimates. Costs one exact Hessian per block per iteration.
    #[arg(long, value_name = "EIGENVALUE")]
    conditional_hessian_stop_below: Option<f64>,
}

/// `mantra explore` and `mantra identifiability` score the objective their request declares. A fit result that optimized the
/// adaptive Gauss-Hermite objective may anchor only a request that declares the same objective
/// (a different one would report one objective's surface at another's estimate without saying so);
/// a Laplace fit may anchor either, because the request names the objective it scores (issue #252).
fn require_matching_fit_objective(
    fitted: &fit::FitResult,
    requested: model::MarginalApproximation,
    command: &str,
) -> Result<()> {
    let Some(declaration) = &fitted.marginal_approximation else {
        return Ok(());
    };
    let requested = requested.resolve();
    let fitted_approximation = declaration.approximation().map_err(anyhow::Error::msg)?;
    if requested == fitted_approximation {
        return Ok(());
    }
    let describe = |approximation: model::MarginalApproximation| match approximation.kind() {
        model::ApproximationKind::Laplace => {
            format!("{} (not declared)", model::LAPLACE_CONTINUOUS_NAME)
        }
        kind @ (model::ApproximationKind::AdaptiveGaussHermite(_)
        | model::ApproximationKind::ExpectedCurvature) => kind.declared_objective_name(),
    };
    let declare = serde_json::to_string(&fitted_approximation)?;
    anyhow::bail!(
        "{command}: this fit result optimized {}, but the request's marginal_approximation is \
         {}; declare `marginal_approximation = {declare}` so the surface explored is the \
         objective that was fitted (issues #252, #222)",
        describe(fitted_approximation),
        describe(requested),
    );
}

/// `--agq-grid-factor`: which factor `A` with `A A^T = H^-1` scales the adaptive grid.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum GridFactorArg {
    /// The lower Cholesky factor of `H^-1` (the default).
    LowerCholeskyOfInverse,
    /// `L_H^-T` with `H = L_H L_H^T` (the FeRx convention).
    InverseTransposeCholesky,
}

impl From<GridFactorArg> for model::GridFactor {
    fn from(arg: GridFactorArg) -> Self {
        match arg {
            GridFactorArg::LowerCholeskyOfInverse => Self::LowerCholeskyOfInverse,
            GridFactorArg::InverseTransposeCholesky => Self::InverseTransposeCholesky,
        }
    }
}

/// `--mode-search-start` of `mantra sir`: where its conditional-mode searches start.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum SirModeSearchStartArg {
    /// The evaluator's own start (the default).
    Cold,
    /// Each block's conditional mode in the fit result.
    FittedModes,
}

impl From<SirModeSearchStartArg> for fit::SirModeSearchStart {
    fn from(arg: SirModeSearchStartArg) -> Self {
        match arg {
            SirModeSearchStartArg::Cold => Self::Cold,
            SirModeSearchStartArg::FittedModes => Self::FittedModes,
        }
    }
}

/// `--agq-anchor`: which matrix the adaptive grid is scaled by (`docs/agq.md`, "The grid anchor").
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum GridAnchorArg {
    /// The exact conditional Hessian (the default).
    ConditionalHessian,
    /// The conditional Hessian with every prior-whitened eigenvalue below one raised to one.
    PriorFloored,
}

impl From<GridAnchorArg> for model::GridAnchor {
    fn from(arg: GridAnchorArg) -> Self {
        match arg {
            GridAnchorArg::ConditionalHessian => Self::ConditionalHessian,
            GridAnchorArg::PriorFloored => Self::PriorFloored,
        }
    }
}

/// The adaptive grid a `--agq-nodes` / `--agq-grid-factor` / `--agq-anchor` request asks for. A
/// factor or anchor without a grid has nothing to scale, so it is an error rather than silently
/// ignored. A one-node grid under the floored anchor is a grid of its own (its log-determinant is
/// not the Laplace term's), never resolved to `LaplaceContinuous`.
fn agq_request(
    nodes: Option<usize>,
    factor: Option<GridFactorArg>,
    anchor: Option<GridAnchorArg>,
) -> Result<model::MarginalApproximation> {
    let approximation = match nodes {
        None => model::MarginalApproximation::LaplaceContinuous,
        Some(nodes) => model::MarginalApproximation::from_spec(
            model::AgqSpec::new(nodes, factor.map(Into::into).unwrap_or_default())
                .anchored(anchor.map(Into::into).unwrap_or_default()),
        )
        .map_err(anyhow::Error::msg)?,
    };
    if factor.is_some() && approximation.kind().adaptive_grid().is_none() {
        anyhow::bail!(
            "--agq-grid-factor needs --agq-nodes of at least 2: the one-node grid is the Laplace \
             objective, whose only node is the mode, so there is no grid to orient"
        );
    }
    if anchor.is_some() && nodes.is_none() {
        anyhow::bail!("--agq-anchor needs --agq-nodes: there is no grid to scale");
    }
    Ok(approximation)
}

// The threshold of the conditional-Hessian audit every fit command reports (issue #271), and the
// floor below which a fit does not follow a covariance pivot (issue #278): analysis requests, so
// `FitConfig` choices. A plain comment for the same reason as below.
#[derive(clap::Args, Debug, Clone, Default)]
struct ConditionalHessianAuditArgs {
    /// Report a Laplace block (a subject, or a group for the group fitters) as nearly singular
    /// when the smallest eigenvalue of its prior-whitened conditional Hessian is below this
    /// (1: the data say nothing about a direction; below 1: the data term is not concave at the
    /// mode; 0: the Hessian is singular). The fit's `conditional_hessian_audit` names the blocks.
    /// It changes what is reported, never the fit. A large value lists every block.
    #[arg(long, value_name = "EIGENVALUE")]
    conditional_hessian_flag_below: Option<f64>,
    /// How far the fit follows a random-effect covariance toward singular: a trial point is
    /// refused when a Cholesky pivot of Omega, Pi, Rho or a group covariance is at or below this
    /// fraction of its variance (default 1e-14, where the covariance stops being positive
    /// definite as a matrix; 0 follows a pivot until it is no longer a positive number). A fit
    /// that meets it says so in its trace and boundary diagnostics.
    #[arg(long, value_name = "FRACTION")]
    covariance_pivot_floor: Option<f64>,
    /// Fit with fewer subjects than Omega has free coordinates, which is refused by default: the
    /// data do not determine such a covariance. The fit says so in its boundary diagnostics and
    /// its uncertainty is not qualified.
    #[arg(long)]
    allow_fewer_subjects_than_omega_coordinates: bool,
}

// The saddle audit of a plain `fit` (issue #286, `docs/saddle-audit.md`): an analysis request,
// so a `FitConfig` choice. Omitting every flag is today's fit, bit for bit. A plain comment so
// clap does not use it as the `about` of the flattening subcommand.
#[derive(clap::Args, Debug, Clone, Default)]
struct SaddleAuditArgs {
    /// Audit every exit the fit reports as converged for negative observed curvature: `audit`
    /// reports it; `escape` also takes a bounded eigenstep along it at a stationary point and
    /// resumes the optimizer, within the fit's one iteration budget.
    #[arg(long, value_name = "POLICY", value_parser = ["off", "audit", "escape"])]
    saddle_policy: Option<String>,
    /// The metric curvature and step lengths are measured in: `unit-reference` (the default; the
    /// chart's own coordinate units, a length with no information; a real-domain or nonnegative
    /// fixed effect needs `--saddle-scale`) or `information` (the fit's Fisher-type metric with no
    /// ridge; singular at an exchange-symmetric saddle, which it then reports).
    #[arg(long, value_name = "METRIC", value_parser = ["unit-reference", "information"])]
    saddle_metric: Option<String>,
    /// A unit-reference length for a fixed effect whose chart coordinate has no unit of its own,
    /// `NAME=LENGTH`; repeatable.
    #[arg(long, value_name = "NAME=LENGTH")]
    saddle_scale: Vec<String>,
    /// Resets an `escape` audit may attempt over the fit (default 1).
    #[arg(long, value_name = "N")]
    saddle_max_resets: Option<usize>,
    /// The stationarity gate on the metric gradient norm (default the plateau bound,
    /// gradient tolerance times the plateau multiplier).
    #[arg(long, value_name = "NORM")]
    saddle_gradient_tolerance: Option<f64>,
    /// The curvature below which a negative eigenvalue is not acted on (default four times what
    /// the objective resolves over the initial radius squared).
    #[arg(long, value_name = "CURVATURE")]
    saddle_curvature_tolerance: Option<f64>,
    /// The first escape trial's radius in the metric's units (default 1).
    #[arg(long, value_name = "RADIUS")]
    saddle_radius: Option<f64>,
    /// The radius below which no escape trial is made (default 1e-6).
    #[arg(long, value_name = "RADIUS")]
    saddle_min_radius: Option<f64>,
    /// Trial radii per escape attempt, each refusal quartering the radius (default 8).
    #[arg(long, value_name = "N")]
    saddle_max_trials: Option<usize>,
}

impl SaddleAuditArgs {
    fn request(&self) -> Result<fit::SaddleAuditRequest> {
        let policy = match &self.saddle_policy {
            Some(text) => text.parse().map_err(anyhow::Error::msg)?,
            None => fit::SaddlePolicy::Off,
        };
        let mut scales = std::collections::BTreeMap::new();
        for entry in &self.saddle_scale {
            let (name, value) = entry.split_once('=').ok_or_else(|| {
                anyhow::anyhow!("--saddle-scale expects NAME=LENGTH, got `{entry}`")
            })?;
            let value: f64 = value
                .parse()
                .map_err(|_| anyhow::anyhow!("--saddle-scale {name}: `{value}` is not a number"))?;
            if scales.insert(name.to_string(), value).is_some() {
                anyhow::bail!("--saddle-scale names {name} twice");
            }
        }
        let metric = match self.saddle_metric.as_deref() {
            Some("unit-reference") => Some(fit::SaddleMetric::UnitReference { scales }),
            Some("information") => {
                if !scales.is_empty() {
                    anyhow::bail!("--saddle-scale applies to --saddle-metric unit-reference only");
                }
                Some(fit::SaddleMetric::Information)
            }
            Some(other) => anyhow::bail!("unknown --saddle-metric `{other}`"),
            // The default metric is unit-reference; a scale declares it.
            None if !scales.is_empty() => Some(fit::SaddleMetric::UnitReference { scales }),
            None => None,
        };
        let request = fit::SaddleAuditRequest {
            policy,
            metric,
            max_resets: self.saddle_max_resets,
            gradient_tolerance: self.saddle_gradient_tolerance,
            curvature_tolerance: self.saddle_curvature_tolerance,
            initial_radius: self.saddle_radius,
            min_radius: self.saddle_min_radius,
            max_trials: self.saddle_max_trials,
        };
        request.validate()?;
        Ok(request)
    }
}

// The marginal approximation of a plain `fit` (issue #252): an analysis request, so it is a
// `FitConfig` choice (`--agq-nodes`), while its resource guard is runtime policy
// (`--max-quadrature-points`). Omitting both is today's `LaplaceContinuous` fit, bit for bit;
// `--agq-nodes 1` resolves to it. `fit` and `evaluate-population` (issue #176, a held-out score's
// declared law) accept them, for single-level plans only: the occasion, group and group-chain
// fitters integrate hierarchical latent spaces the adaptive grid does not cover. A plain comment
// (not a doc comment) so clap does not use it as the `about` of the flattening `fit` subcommand.
#[derive(clap::Args, Debug, Clone, Default)]
struct MarginalApproximationArgs {
    /// Adaptive Gauss-Hermite nodes per random-effect dimension: fit `AdaptiveGaussHermiteContinuous`
    /// (`n^q` nodes per subject, centred at each subject's conditional mode and scaled by its exact
    /// conditional Hessian) instead of `LaplaceContinuous`. `1` is the Laplace objective itself.
    /// Plain single-level subject random effects only.
    #[arg(long, value_name = "N")]
    agq_nodes: Option<usize>,
    /// The factor `A` with `A A^T = H^-1` that scales the adaptive grid (default
    /// `lower-cholesky-of-inverse`; `inverse-transpose-cholesky` is `L_H^-T`, the convention of
    /// FeRx). A tensor grid is not rotation-invariant, so the two give different finite-`n` objectives;
    /// compare objective values and likelihood-ratio statistics only at the same node count, factor
    /// and random-effect order. Requires `--agq-nodes` of at least 2.
    #[arg(long, value_enum, value_name = "FACTOR")]
    agq_grid_factor: Option<GridFactorArg>,
    /// The matrix the grid factor is taken of (default `conditional-hessian`). `prior-floored`
    /// raises every eigenvalue of the prior-whitened conditional Hessian below one to one, so the
    /// grid is never wider than the random-effect prior along any direction; it is the default
    /// grid, bit for bit, for every subject whose observation term is convex at its mode, and
    /// differs only where the conditional-Hessian audit reads an eigenvalue below one (a mode near
    /// a fold, where the Hessian-scaled grid overstates the subject's likelihood). A different
    /// finite-`n` objective: compare values only at the same anchor. Requires `--agq-nodes`.
    #[arg(long, value_enum, value_name = "ANCHOR")]
    agq_anchor: Option<GridAnchorArg>,
    /// Refuse an adaptive grid larger than this many nodes per subject (default 100000). A refusal
    /// guard only: it never reduces the requested node count.
    #[arg(long, value_name = "N")]
    max_quadrature_points: Option<usize>,
    /// Fit `LaplaceExpectedCurvatureContinuous` (issue #222, `docs/lower-laplace.md`): the
    /// one-node Laplace term at each subject's exact conditional mode with the conditional
    /// Hessian replaced by the expected information `Omega^-1 + sum_j w_j g_j g_j^T`. A separately
    /// named objective, not `LaplaceContinuous` and no claim of compatibility with any other
    /// tool's FOCE-I. Plain single-level subject random effects, the built-in normal family and
    /// the log-normal residual, observed records only.
    #[arg(long, conflicts_with_all = ["agq_nodes", "agq_grid_factor", "agq_anchor"])]
    expected_curvature: bool,
}

impl MarginalApproximationArgs {
    fn approximation(&self) -> Result<model::MarginalApproximation> {
        if self.expected_curvature {
            return Ok(model::MarginalApproximation::LaplaceExpectedCurvatureContinuous);
        }
        agq_request(self.agq_nodes, self.agq_grid_factor, self.agq_anchor)
    }

    fn max_points(&self) -> usize {
        self.max_quadrature_points
            .unwrap_or(model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT)
    }
}

/// The runtime-policy flags a population fit and a model screening share (issue #50): how a
/// result is computed, never what is estimated. One struct, one `policy`, so `fit`,
/// `screen-models` and `runtime_policy_of` resolve the same policy from the same flags.
#[derive(Debug, Clone, clap::Args)]
pub struct RuntimePolicyArgs {
    /// How each subject's conditional mode is searched for: `damped-newton` (the default; the
    /// exact observed Hessian with damping and backtracking), `fisher-scoring` (the expected
    /// information in its place, same step mechanism) or `trust-region` (the exact Hessian in a
    /// Steihaug-Toint truncated-CG trust region). Every mode searches for the same mode of the
    /// same objective, and the Laplace log-determinant is always the exact Hessian's.
    #[arg(long, default_value = "damped-newton", value_parser = clap::builder::PossibleValuesParser::new(model::EtaOptimizerMode::NAMES))]
    eta_optimizer: String,
    /// `auto` (issue #253) picks `implicit-adjoint` for a `generic_ode` model or a model with
    /// networks (issue #103) under `bfgs`, `lbfgs` or `rbfgs` (2.5-6x faster there), and under
    /// the factored joint pass (`--joint-pass`) for every model it covers (issue #434), and
    /// `full-implicit-closure` for every other model and optimizer, `rtr` included; the choice
    /// made is written to the fit result's `laplace_gradient_backend`, and for a model with
    /// networks how it was computed to `gradient_realization`. An explicit value is never
    /// overridden.
    #[arg(long, default_value = "auto", value_parser = clap::builder::PossibleValuesParser::new(model::LaplaceGradientBackend::NAMES))]
    laplace_gradient_backend: String,
    /// Issue #138 IFT predictor-corrector eta warm start (research spike, default off).
    /// Requires `laplace_gradient_backend = full-implicit-closure`. Wired for every
    /// `optimizer` except `joint-simultaneous`, which rejects it outright (not silently
    /// ignored): it has no per-subject warm-start for a predictor to accelerate (issue #21).
    #[arg(long, default_value = "off", value_parser = clap::builder::PossibleValuesParser::new(model::EtaPredictorMode::NAMES))]
    eta_predictor: String,
    /// Issue #256: the curvature `rtr` builds its trust-region model from. `exact` (the default) is
    /// the historical exact Hessian. `adaptive` starts without the Hessian of `0.5 log det H_i` (the
    /// costliest term: a fourth-order jet per subject) and switches to the exact one once three
    /// consecutive accepted steps mispredict the gradient change by more than 10%; measured at about
    /// -39% wall time on the `generic_ode` benchmark cases, and one start of one analytic case that
    /// converges under `exact` errors under it (`validation/generic_ode_speed/README.md`, 5.13).
    /// Rejected, not ignored, for any other optimizer, for `implicit-adjoint` and with
    /// `population_mixture`; it composes with `eta_predictor`. Reported uncertainty always uses the
    /// exact Hessian.
    #[arg(long, default_value = "exact", value_parser = clap::builder::PossibleValuesParser::new(model::RtrCurvature::NAMES))]
    rtr_curvature: String,
    /// What a subject's random effects the data do not inform are given: `ignore` (the
    /// default; every effect searched), `shrink-to-prior-mean` (an effect whose data
    /// information is below `--identifiability-threshold` is held at its prior conditional
    /// mean given the others, `Omega_UA Omega_AA^-1 eta_A`) or `strict-error` (such a subject's
    /// evaluation fails by name).
    #[arg(long, default_value = "ignore", value_parser = ["ignore", "shrink-to-prior-mean", "strict-error"])]
    unidentifiable_eta_policy: String,
    /// The data information below which `--unidentifiable-eta-policy` calls a random effect
    /// uninformed: the diagonal of the subject's data Fisher information at `eta = 0`, without the
    /// prior's curvature. Default
    /// `0.01`; read only by the two policies other than `ignore`.
    #[arg(long, default_value_t = 0.01)]
    identifiability_threshold: f64,
    /// Worker threads. Runtime policy: no result changes by a bit with the count.
    #[arg(long)]
    threads: Option<usize>,
    /// Carry this many subjects through one kernel pass, one per lane: 2, 4 or 8 (issue #17).
    /// Like `--threads` it changes how a result is computed and never the result. A pass
    /// with no lane form is taken per subject, and the result's `lanes` entry says how many
    /// passes were offered and how many were taken in lanes.
    #[arg(long)]
    lanes: Option<usize>,
    /// `relaxed` sums the population objective and its derivatives over subjects as a fixed
    /// pairwise tree instead of a left fold (issue #17). Unlike `--threads` and `--lanes` it
    /// changes the last bits of a result: a relaxed fit agrees with the strict one to a
    /// tolerance (`docs/execution-contract.md`), is still the same at every thread count, and
    /// says so in its result's `execution` entry.
    #[arg(long, default_value = "strict", value_parser = ["strict", "relaxed"])]
    numerical_mode: String,
    /// How each subject's third- and fourth-order joint conditional derivatives are computed. `auto`
    /// (the default) takes `factored` where the fit reads such a derivative and the model is covered,
    /// and `direct` elsewhere. The choice is made before the fit from the model, the data and the
    /// request.
    ///
    /// `direct` carries the joint coordinate through the kernel. `factored` runs the kernel over its
    /// individual values, scores each record over them and the residual parameters, then takes the sum
    /// into the joint coordinate by Faa di Bruno's formula. The derivative is the same, the bits are
    /// not. As under `--numerical-mode relaxed`, a factored fit agrees with the direct one to a
    /// tolerance (`docs/execution-contract.md`) and says so in its result's `execution` entry, which a
    /// direct fit does not have.
    ///
    /// A `generic_ode` is covered through the individual parameters its dynamics read, on the matrix
    /// exponential or, integrated, under a higher-order method whose steps read the state alone
    /// (`tsit45_jet`, `vern7_jet`, `rodas4_jet`). `factored` is refused by name for a plan whose
    /// records read the parameters other than through the kernel's individual values: transit
    /// absorption and matrix-exponential kernels, a `generic_ode` its factored dynamics do not cover or
    /// integrated under another higher-order method, initial amounts or doses read from the parameters,
    /// lumped occasion effects, series-backed covariates, hidden chains, and likelihoods that read the
    /// state.
    #[arg(long, default_value = "auto", value_parser = clap::builder::PossibleValuesParser::new(types::JointPassRealization::NAMES))]
    joint_pass: String,
    /// How a fit's gradient is taken through an integrated `generic_ode` (issue #329, slice 5):
    /// `forward` sensitivities carry one tangent per coordinate through the solve;
    /// `checkpointed_adjoint` takes one backward solve per subject over the forward solve's
    /// checkpoints, whatever the number of coordinates. The same gradient, not the same bits: a
    /// fit under it agrees with the forward one to the solver's tolerance and says so in its
    /// result's `execution` entry. Read by a fit of a plan with no random effect under `bfgs` or
    /// `lbfgs` (or a search polished by one), and by the `variational` stage and `nuts` with random
    /// effects too, integrated at first
    /// order (`--generic-ode-solver-first-order`) by `bdf`, or by `tsit45_jet` or `vern7_jet` for a
    /// narrower set of models, and refused by name by every other fit. `contracted_adjoint` (issue #455) is the `LaplaceContinuous` gradient of a
    /// `generic_ode` with subject-level random effects by one forward solve and one backward sweep
    /// per subject, for a model with many structural parameters such as a neural ODE: read under
    /// `bfgs`, `lbfgs`, `rbfgs` or `rtr`, which also takes its Hessian from that sweep, with
    /// `--generic-ode-solver-higher-order tsit45_jet` or `vern7_jet`; read by an uncertainty request that
    /// includes a network's weights; refused by name outside its envelope. A command that takes no gradient is unchanged under any value.
    #[arg(long, default_value = "forward", value_parser = clap::builder::PossibleValuesParser::new(types::OdeGradientRealization::NAMES))]
    ode_gradient: String,
    /// Keep a subject whose evaluation fails as a named failure in the result, out of the
    /// objective it could not score, instead of failing the run; every captured failure stays
    /// in the result's denominators.
    #[arg(long)]
    capture_failures: bool,
    /// With `--capture-failures`, whether a subject that failed at one point is evaluated again
    /// at later points (the default, `true`) or left out of the rest of the run. Under
    /// `--optimizer joint-simultaneous` a subject that fails at the starting values is left out of
    /// the whole fit either way: that optimizer carries every subject's random effects from the
    /// start (issue #490).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    retry_captured_subjects: bool,
    /// The same as `--retry-captured-subjects false`.
    #[arg(long)]
    no_retry_captured_subjects: bool,
    /// Issue #22: how the exact expected information of the Kalman innovation law of a plan
    /// with process noise is computed, the sensitivity filter or the declared joint covariance of
    /// the records. The same matrix either way; read only for such a plan (its fit's confounding
    /// report and the fixed block of the fitters' metric).
    #[arg(long, default_value = "sensitivity-filter", value_parser = clap::builder::PossibleValuesParser::new(model::process_noise::KalmanInformationRoute::NAMES))]
    sde_information_route: String,
}

impl RuntimePolicyArgs {
    fn policy(
        &self,
        generic_ode_solver: model::GenericOdeSolverPolicy,
        max_quadrature_points_per_subject: usize,
    ) -> Result<model::RuntimePolicy> {
        Ok(model::RuntimePolicy {
            num_threads: self.threads,
            lanes: self.lanes,
            execution: types::ExecutionPolicy {
                numerical_mode: match self.numerical_mode.as_str() {
                    "relaxed" => types::NumericalMode::Relaxed,
                    _ => types::NumericalMode::Strict,
                },
                joint_pass: types::JointPassRealization::parse(&self.joint_pass)
                    .ok_or_else(|| anyhow::anyhow!("unknown joint pass `{}`", self.joint_pass))?,
                ode_gradient: types::OdeGradientRealization::parse(&self.ode_gradient).ok_or_else(
                    || anyhow::anyhow!("unknown ODE gradient `{}`", self.ode_gradient),
                )?,
                ode_solver: types::OdeSolverChoice::Declared,
            },
            capture_subject_failures: self.capture_failures,
            retry_captured_subjects: self.retry_captured_subjects
                && !self.no_retry_captured_subjects,
            eta_optimizer: self.eta_optimizer.parse().map_err(anyhow::Error::msg)?,
            laplace_gradient_backend: self
                .laplace_gradient_backend
                .parse()
                .map_err(anyhow::Error::msg)?,
            eta_predictor: self.eta_predictor.parse().map_err(anyhow::Error::msg)?,
            rtr_curvature: self.rtr_curvature.parse().map_err(anyhow::Error::msg)?,
            unidentifiable_eta_policy: parse_unidentifiable_eta_policy(
                &self.unidentifiable_eta_policy,
            )?,
            identifiability_threshold: self.identifiability_threshold,
            generic_ode_solver,
            max_quadrature_points_per_subject,
            sde_information_route: self
                .sde_information_route
                .parse()
                .map_err(anyhow::Error::msg)?,
            ..model::RuntimePolicy::default()
        })
    }
}

impl StoppingArgs {
    fn policy(&self) -> Result<fit::StoppingPolicy> {
        Ok(fit::StoppingPolicy {
            plateau_objective: self.plateau_objective.parse().map_err(anyhow::Error::msg)?,
            plateau_step_gate: self.plateau_step_gate.parse().map_err(anyhow::Error::msg)?,
            acceptance_ratio: self.acceptance_ratio,
            radius_min: self.radius_min,
            radius_max: self.radius_max,
            armijo_c1: self.armijo_c1,
            armijo_backtrack: self.armijo_backtrack,
            armijo_max_trials: self.armijo_max_trials,
            conditional_hessian_stop_below: self.conditional_hessian_stop_below,
        })
    }
}

/// The `inspect-model` summary of each spatial field (issue #22): its domain and mesh, the states
/// it was lowered to and each sensor's observation operator (its cell weights, and whether it
/// reads the value a Robin end implies, whose weights depend on the parameters).
fn spatial_field_summary(plan: &model::ExecutableModelPlan) -> Value {
    let fields: Vec<Value> = plan
        .spatial_fields
        .iter()
        .map(|field| {
            let sensors: Vec<Value> = field
                .sensors
                .iter()
                .map(|sensor| {
                    json!({
                        "id": sensor.id,
                        "code": sensor.code,
                        "location": sensor.location,
                        "output": sensor.output_id,
                        "cell_weights": sensor.weights,
                        "reads_robin_boundary": sensor.reads_robin_boundary,
                    })
                })
                .collect();
            let endpoints: Vec<&str> = field
                .endpoints
                .iter()
                .map(|&e| plan.endpoints[e].id.0.as_str())
                .collect();
            json!({
                "id": field.id,
                "unit": field.unit,
                "length": field.length,
                "length_unit": field.length_unit,
                "cells": field.cells,
                "cell_width": field.length / field.cells as f64,
                "first_state": field.states.first(),
                "last_state": field.states.last(),
                "output": field.output,
                "selector": field.selector,
                "endpoints": endpoints,
                "sensors": sensors,
            })
        })
        .collect();
    json!(fields)
}

/// The `inspect-model` summary of each declared network (issue #56).
fn network_summary(model: &model::ScientificModel, plan: &model::ExecutableModelPlan) -> Value {
    use model::networks::WeightSlot;
    Value::Array(
        model
            .networks
            .iter()
            .zip(&plan.networks)
            .map(|(declared, compiled)| {
                let constants = declared
                    .layers
                    .iter()
                    .flat_map(|layer| layer.weights.iter().chain(&layer.bias))
                    .filter(|slot| matches!(slot, WeightSlot::Constant(_)))
                    .count();
                json!({
                    "id": declared.id,
                    "inputs": declared.inputs.iter().map(|i| &i.id).collect::<Vec<_>>(),
                    "outputs": declared.outputs.iter().map(|o| &o.id).collect::<Vec<_>>(),
                    "layers": declared.layers.iter().map(|layer| json!({
                        "width": layer.width,
                        "activation": layer.activation,
                        "bias": !layer.bias.is_empty(),
                        "skip_from": layer.skip_from,
                    })).collect::<Vec<_>>(),
                    "free_parameters": compiled.parameters.len(),
                    "constant_slots": constants,
                    "distinct_calls": compiled.calls.len(),
                    "initialization": declared.initialization,
                })
            })
            .collect(),
    )
}

/// What a plan reads of time (issue #303), for `inspect-model`: whether it reads the literal event
/// time and in which units, and every distinct clock it reads, as authored, with the contexts it
/// is read in and those where a read is unguarded.
fn clock_reads(plan: &model::ExecutableModelPlan) -> serde_json::Value {
    let mut reads = json!({
        "time": {"read": plan.reads_time, "units": plan.time_leaf_units},
        "clocks": plan.clocks.iter().filter(|clock| !clock.leaf.is_internal()).map(|clock| clock.report()).collect::<Vec<_>>(),
    });
    // Issue #317: the processed values the model declares, as compiled (only where it has one,
    // so every other model's report is unchanged).
    if !plan.processed.is_empty() {
        reads["processed"] = json!(plan
            .processed
            .iter()
            .map(|value| {
                let declaration = &value.declaration;
                let kind = |v: serde_json::Value| v.get("kind").cloned().unwrap_or_default();
                json!({
                    "id": declaration.id,
                    "source": declaration.source.label,
                    "source_unit": declaration.source.unit,
                    "metric": declaration.metric,
                    "window": kind(json!(declaration.window)),
                    "availability": kind(json!(declaration.availability)),
                    "unit": declaration.unit,
                    "differentiable": value.class.non_differentiable().is_none(),
                    "reference_cycles": value.reference.as_ref().map(|r| r.cycles),
                })
            })
            .collect::<Vec<_>>());
    }
    reads
}

/// What a plan's units are read under (issue #240), for `inspect-model`: the declared unit
/// definitions' digest and substances, and every annotation read as UCUM reads it (as nothing).
/// `None` for a model with neither, so every other model's report is unchanged.
fn unit_summary(
    plan: &model::ExecutableModelPlan,
) -> mantra_types::Result<Option<serde_json::Value>> {
    let ignored = &plan.unit_report.ignored_annotations;
    let Some(document) = &plan.model.unit_definitions else {
        return Ok((!ignored.is_empty()).then(|| json!({ "ignored_annotations": ignored })));
    };
    Ok(Some(json!({
        "unit_definitions": document.digest()?,
        "substances": document
            .substances
            .iter()
            .map(|s| json!({
                "id": s.id,
                "molar_mass": s.molar_mass,
                "reference": s.reference,
            }))
            .collect::<Vec<_>>(),
        "equivalences": document.equivalences,
        "ignored_annotations": ignored,
    })))
}

/// Parses one `--generic-ode-solver-*` CLI value into a `GenericOdeSolverMethod` (issue #137).
/// `--optimizer` accepts every spelling the library parses (`OptimizerKind::from_str`); the
/// spellings the catalog does not advertise are accepted but left out of the help text.
fn optimizer_value_parser() -> clap::builder::PossibleValuesParser {
    let values = fit::OptimizerKind::ALL.iter().flat_map(|kind| {
        let spec = kind.spec();
        std::iter::once(clap::builder::PossibleValue::new(spec.name)).chain(
            spec.aliases
                .iter()
                .map(|alias| clap::builder::PossibleValue::new(alias.text).hide(!alias.advertised)),
        )
    });
    clap::builder::PossibleValuesParser::new(values.collect::<Vec<_>>())
}

fn parse_generic_ode_solver_method(value: &str) -> Result<model::GenericOdeSolverMethod> {
    match value.to_ascii_lowercase().as_str() {
        "bdf" => Ok(model::GenericOdeSolverMethod::Bdf),
        "auto" => Ok(model::GenericOdeSolverMethod::Auto),
        "tsit45" => Ok(model::GenericOdeSolverMethod::Tsit45),
        "esdirk34" => Ok(model::GenericOdeSolverMethod::Esdirk34),
        "rodas4" => Ok(model::GenericOdeSolverMethod::Rodas4),
        "rodas4_jet" => Ok(model::GenericOdeSolverMethod::Rodas4Jet),
        "tsit45_jet" => Ok(model::GenericOdeSolverMethod::Tsit45Jet),
        "vern7_jet" => Ok(model::GenericOdeSolverMethod::Vern7Jet),
        other => anyhow::bail!(
            "unrecognized generic_ode solver method '{other}' (expected bdf, auto, tsit45, \
             esdirk34, rodas4, rodas4_jet, tsit45_jet, or vern7_jet)"
        ),
    }
}

/// Parses `--generic-ode-state-atol STATE=ATOL` values; a state named twice is an error.
fn parse_state_atol(values: &[String]) -> Result<std::collections::BTreeMap<String, f64>> {
    let mut tolerances = std::collections::BTreeMap::new();
    for value in values {
        let (state, atol) = value.split_once('=').ok_or_else(|| {
            anyhow::anyhow!("--generic-ode-state-atol takes STATE=ATOL, got '{value}'")
        })?;
        let atol: f64 = atol.trim().parse().map_err(|_| {
            anyhow::anyhow!("--generic-ode-state-atol '{value}': '{atol}' is not a number")
        })?;
        if tolerances.insert(state.trim().to_string(), atol).is_some() {
            anyhow::bail!("--generic-ode-state-atol names state '{state}' twice");
        }
    }
    Ok(tolerances)
}

/// Whether the command names how its `generic_ode` solves step, rather than leaving that to the
/// defaults or to the fit it runs or reads (issue #476). A tolerance is not a solver.
fn names_a_solver(cli: &Cli) -> bool {
    [
        &cli.generic_ode_solver_value_only,
        &cli.generic_ode_solver_first_order,
        &cli.generic_ode_solver_second_order,
        &cli.generic_ode_solver_higher_order,
    ]
    .iter()
    .any(|method| method.is_some())
}

/// `policy` with the solver choice `--ode-solver` asks for. A named solver is always kept: beside
/// one, `per_fit` is an error and no flag means `declared`.
fn with_solver_choice(
    policy: model::RuntimePolicy,
    choice: Option<&str>,
    names_a_solver: bool,
) -> Result<model::RuntimePolicy> {
    let ode_solver = match choice {
        Some(name) => types::OdeSolverChoice::parse(name)
            .ok_or_else(|| anyhow::anyhow!("unknown ODE solver choice `{name}`"))?,
        None if names_a_solver => types::OdeSolverChoice::Declared,
        None => DEFAULT_ODE_SOLVER_CHOICE,
    };
    anyhow::ensure!(
        !(names_a_solver && ode_solver == types::OdeSolverChoice::PerFit),
        "--ode-solver per_fit leaves the solver to the fit, and a --generic-ode-solver-* flag names \
         one: give one of them (issue #476)"
    );
    Ok(model::RuntimePolicy {
        execution: types::ExecutionPolicy {
            ode_solver,
            ..policy.execution
        },
        ..policy
    })
}

/// The solver choice of `fit` and `fit-pipeline` without `--ode-solver`
/// (`validation/ode_solver_cost/README.md`).
const DEFAULT_ODE_SOLVER_CHOICE: types::OdeSolverChoice = types::OdeSolverChoice::Declared;

/// Assembles the `GenericOdeSolverPolicy` this invocation should use from the four
/// `--generic-ode-solver-*` overrides; an order with no flag keeps the policy default for that order
/// (`bdf`, except `auto` at second order, issue #251).
fn generic_ode_solver_policy_from_cli(cli: &Cli) -> Result<model::GenericOdeSolverPolicy> {
    let defaults = model::GenericOdeSolverPolicy::default();
    let resolve = |value: &Option<String>,
                   default: model::GenericOdeSolverMethod|
     -> Result<model::GenericOdeSolverMethod> {
        value
            .as_deref()
            .map(parse_generic_ode_solver_method)
            .transpose()
            .map(|method| method.unwrap_or(default))
    };
    Ok(model::GenericOdeSolverPolicy {
        value_only: resolve(&cli.generic_ode_solver_value_only, defaults.value_only)?,
        first_order: resolve(&cli.generic_ode_solver_first_order, defaults.first_order)?,
        second_order: resolve(&cli.generic_ode_solver_second_order, defaults.second_order)?,
        higher_order: resolve(&cli.generic_ode_solver_higher_order, defaults.higher_order)?,
        tolerances: {
            let defaults = model::GenericOdeTolerances::default();
            let tolerances = model::GenericOdeTolerances {
                rtol: cli.generic_ode_rtol.unwrap_or(defaults.rtol),
                atol: cli.generic_ode_atol.unwrap_or(defaults.atol),
                deriv_atol_factor: cli
                    .generic_ode_deriv_atol_factor
                    .unwrap_or(defaults.deriv_atol_factor),
                state_atol: model::StateAtol::new(&parse_state_atol(&cli.generic_ode_state_atol)?),
                step_budget: cli.generic_ode_step_budget.unwrap_or(defaults.step_budget),
                sensitivity_error_control: match cli
                    .generic_ode_sensitivity_error_control
                    .as_deref()
                {
                    None => defaults.sensitivity_error_control,
                    Some(name) => {
                        model::SensitivityErrorControl::from_name(name).ok_or_else(|| {
                            anyhow::anyhow!(
                                "--generic-ode-sensitivity-error-control must be `included` or \
                             `excluded`, got `{name}`"
                            )
                        })?
                    }
                },
                algebraic_pivot_floor: cli
                    .algebraic_pivot_floor
                    .unwrap_or(defaults.algebraic_pivot_floor),
            };
            tolerances.validate().map_err(anyhow::Error::msg)?;
            tolerances
        },
        backend: match cli.generic_ode_backend.as_deref() {
            None => model::GenericOdeBackendChoice::Auto,
            Some(name) => model::GenericOdeBackendChoice::from_name(name).ok_or_else(|| {
                anyhow::anyhow!(
                    "--generic-ode-backend must be `auto`, `integrator` or `affine_split`, got \
`{name}`"
                )
            })?,
        },
        linear_solver: match cli.generic_ode_linear_solver.as_deref() {
            None => model::GenericOdeLinearSolver::Dense,
            Some(name) => model::GenericOdeLinearSolver::from_name(name).ok_or_else(|| {
                anyhow::anyhow!(
                    "--generic-ode-linear-solver must be `dense`, `sparse` or `auto`, got `{name}`"
                )
            })?,
        },
        guard_margin: match cli.guard_margin {
            None => defaults.guard_margin,
            Some(margin) if margin > 0.0 && margin < 1e-2 => margin,
            Some(margin) => {
                anyhow::bail!("--guard-margin must be positive and below 1e-2, got {margin}")
            }
        },
    })
}

/// `--exclude-zero-variance-records` (issue #312), on every command that scores the likelihood
/// of a population at the package's starting point.
#[derive(Debug, Clone, Copy, Default, clap::Args)]
pub struct ZeroVarianceArgs {
    /// Exclude, as a declared part of the analysis, every observed record whose residual variance
    /// is zero at the analysis's starting point (issue #312): a proportional or power error at a
    /// zero prediction, such as a sample before the first dose or inside an absorption lag. The
    /// set is decided once, from the model package's population parameters with every random
    /// effect at zero; each such record becomes `excluded` with the reason
    /// `zero_residual_variance`, and the output and any bundle list them under
    /// `zero_variance_exclusion`. A record that reaches zero variance later in the analysis is
    /// still refused by name. Without this flag such records are refused by name.
    #[arg(long)]
    exclude_zero_variance_records: bool,
}

/// `--entry-law` (issue #401), on every command that scores or simulates the subjects of a
/// delayed entry.
#[derive(Debug, Clone, Copy, Default, clap::Args)]
pub struct EntryLawArgs {
    /// Whose random effects the subjects of a model with a delayed entry have (issue #401):
    /// `entrant_population`, the subjects who entered, or `origin_population`, the population
    /// they survived from, whose likelihood is divided by each subject's marginal probability of
    /// being event-free at entry and whose objective is named `survival_selected(...)`. Required
    /// where a `time_to_event` endpoint declares an `entry`, and refused for every other model.
    #[arg(long, value_name = "LAW", value_parser = clap::builder::PossibleValuesParser::new(
        engine::time_to_event::EntryLaw::ALL.map(|law| law.name())
    ).try_map(|name| parse_entry_law(&name)))]
    entry_law: Option<engine::time_to_event::EntryLaw>,
}

fn parse_entry_law(text: &str) -> std::result::Result<engine::time_to_event::EntryLaw, String> {
    engine::time_to_event::EntryLaw::ALL
        .into_iter()
        .find(|law| law.name() == text)
        .ok_or_else(|| {
            let names = engine::time_to_event::EntryLaw::ALL.map(|law| law.name());
            format!("an entry law is one of {}", names.join(", "))
        })
}

/// `--resume DIR` (issue #304) on `fit` and `fit-pipeline`: checkpoints of the stages that write
/// them, so an interrupted run of the same analysis resumes and gives the same result bytes.
#[derive(Debug, Clone, Default, clap::Args)]
pub struct CheckpointArgs {
    /// A directory for the checkpoints of a stage that writes them (`importance-em`; issue #304),
    /// kept under the hash of the analysis's inputs: the model package, the bound data, the
    /// configuration or pipeline request, the held parameters and the runtime policy but its
    /// thread count. A rerun of the same analysis with the same directory resumes where the last
    /// one stopped, at any thread count, and gives the same result bytes; a pipeline reads a
    /// finished stage back whole. Another analysis keeps its own checkpoints there. A fit whose
    /// optimizer writes no checkpoints is refused.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// A posterior sampler's checkpoint interval, in transitions. An EM stage writes one after
    /// every iterate.
    #[arg(long, default_value_t = 100, requires = "resume")]
    checkpoint_every: usize,
}

impl CheckpointArgs {
    /// The checkpoints for an analysis whose inputs are `inputs` (with the runtime policy
    /// `policy`), where `--resume` names a directory. Creates the directory.
    fn checkpointing(
        &self,
        inputs: serde_json::Value,
        policy: &model::RuntimePolicy,
    ) -> Result<Option<fit::checkpointing::Checkpointing>> {
        let Some(dir) = &self.resume else {
            return Ok(None);
        };
        // Threads never change a result, so a run may resume at another count.
        let mut policy = serde_json::to_value(policy).context("serialize runtime policy")?;
        if let Some(fields) = policy.as_object_mut() {
            fields.remove("num_threads");
        }
        let key = serde_json::json!({
            "engine_version": env!("CARGO_PKG_VERSION"),
            "inputs": inputs,
            "runtime_policy": policy,
        });
        let hash = bundle::compute_sha256(&serde_json::to_vec(&key)?);
        let existing = dir.join(&hash);
        if fs::read_dir(&existing).is_ok_and(|mut entries| entries.next().is_some()) {
            eprintln!(
                "mantra: reading the checkpoints in {} where they apply",
                existing.display()
            );
        }
        let store = jobs::Checkpoint::new(dir, &hash)
            .with_context(|| format!("create the checkpoint directory under {}", dir.display()))?;
        Ok(Some(
            fit::checkpointing::Checkpointing::new(store, self.checkpoint_every)
                .map_err(anyhow::Error::msg)?,
        ))
    }
}

/// `work` under `checkpointing`, where there is one.
fn with_checkpointing<R>(
    checkpointing: Option<fit::checkpointing::Checkpointing>,
    work: impl FnOnce() -> R,
) -> R {
    match checkpointing {
        Some(checkpointing) => checkpointing.install(work),
        None => work(),
    }
}

// `Fit` carries every optimizer, stopping and marginal-approximation flag inline (clap's derive
// cannot box a flattened argument group), so it is the large variant by construction.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
enum Command {
    /// Binds a CSV dataset to a canonical event document by a declared data-binding profile
    /// (`--binding`, `docs/data-binding.md`): each source row resolved to typed dose,
    /// observation, covariate and reset records, the events written to `--output` (or stdout)
    /// and the binding report, every row's disposition and diagnostics, to `--report-output`.
    /// A binding that fails writes its report and no events.
    ///
    /// `--adppk-request` binds a CSV laid out after CDISC ADPPK instead (issue #428,
    /// `docs/adppk-import.md`): the request declares every reading, expands to an ordinary profile
    /// and a normalized table, and every source row's state, rule and records are written to
    /// `--provenance-output`. ADaM conformance is not evaluated.
    BindData {
        source: PathBuf,
        /// The data-binding profile; required unless `--adppk-request` is given.
        #[arg(long, required_unless_present = "adppk_request")]
        binding: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        report_output: Option<PathBuf>,
        /// The `mantra.unit-definitions/v1alpha1` document the profile names by digest (issue
        /// #240): a conversion crossing a molar mass or a potency equivalence is checked against
        /// it, and the bound events carry it.
        #[arg(long)]
        unit_definitions: Option<PathBuf>,
        /// The `mantra.adppk-import/v1alpha1` request to bind the source by, in place of a profile.
        #[arg(long, conflicts_with = "binding")]
        adppk_request: Option<PathBuf>,
        /// Where the ADPPK import report is written, for a refused import too.
        #[arg(long, requires = "adppk_request")]
        provenance_output: Option<PathBuf>,
        /// Where the ordinary binding profile the ADPPK request resolved to is written.
        #[arg(long, requires = "adppk_request")]
        resolved_binding_output: Option<PathBuf>,
        /// Where the normalized CSV that profile binds is written; its row k is the source's row k.
        #[arg(long, requires = "adppk_request")]
        normalized_output: Option<PathBuf>,
    },
    /// Generates the events of a virtual population from a declared request (issue #470,
    /// `docs/virtual-population-events.md`): arms of subjects with their dosing and sampling, and
    /// covariates drawn from a distribution (by the level of another, or correlated), resampled
    /// as whole subjects, fixed, or spread evenly over a range. The events are an ordinary event
    /// document, read by `simulate`, `design` and every other command; the report has the seed,
    /// the generator and each covariate's realised summary. Each draw is keyed by the seed, the
    /// subject and the covariate, so the same request gives the same events everywhere. Whatever
    /// the request leaves open is refused, never defaulted.
    GenerateEvents {
        /// The `mantra.virtual-population-request/v1alpha1`.
        request: PathBuf,
        /// The model the events are for: every covariate it reads has to be supplied with a
        /// compatible type and unit, and it has to accept each dose and declare each endpoint.
        #[arg(long)]
        model: Option<PathBuf>,
        /// The event document whose subjects the `resampled` covariates are drawn from.
        #[arg(long)]
        resample_from: Option<PathBuf>,
        /// Where the events are written; stdout without it.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Where the `mantra.virtual-population-report/v1alpha1` is written.
        #[arg(long)]
        report_output: Option<PathBuf>,
    },
    /// Validates a canonical event document and prints it compiled: the population per subject,
    /// every record in its total order with its state (dose, observed, censored, missing,
    /// excluded) kept distinct. An ambiguous or invalid document is an error.
    ValidateData {
        events: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Loads and compiles a model package and reports what compilation resolved: its schema
    /// version and any migration, the semantic hash, capability requirements, mu-referencing,
    /// clock reads, the execution backend chosen, units, parameter relations and networks.
    InspectModel {
        model: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The mesh refinement check of a model's spatial field (issue #22, PDE slice 1;
    /// `docs/differential-pde.md`): solves the package's typical subject (random effects zero) at
    /// the declared cell count N and at 2N and 4N, and reports per record the Richardson bound
    /// `|u_N - u_4N| * 16/15` on the declared mesh's spatial error, set against the record's
    /// residual standard deviation. A record is within when the bound is at most `--sd-fraction`
    /// of that SD. An analysis: it never changes the package.
    SpatialRefinement {
        model: PathBuf,
        events: PathBuf,
        /// The largest bound, as a fraction of the residual SD, a record may carry. Default 0.1.
        #[arg(long, default_value_t = 0.1)]
        sd_fraction: f64,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Flatten a composition (`mantra.model-composition/v1alpha2`; v1alpha1 is still read) over its child
    /// packages into one ordinary model package, and write the composition record beside it.
    /// `--child NAMESPACE=PATH` once per child. `--check` re-flattens and fails unless the
    /// result equals the committed `--output` byte for byte.
    Compose {
        composition: PathBuf,
        #[arg(long = "child", required = true, value_name = "NAMESPACE=PATH")]
        children: Vec<String>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        record: Option<PathBuf>,
        #[arg(long)]
        check: bool,
    },
    /// Build a sequential stage of a composition (`mantra.composition-stage/v1alpha1`, issue
    /// #34): `simultaneous`, `ppp_and_d`, `ppp`, `ipp`, `ippse` or `replay`, from the upstream
    /// child's own fit (`--upstream-fit`, a `mantra fit` result). Writes `model.json`,
    /// `events.json`, `held.json` (where the stage holds parameters) and `stage.json` into
    /// `--out-dir`; fit the stage with `mantra fit model.json events.json --held-request held.json`.
    ComposeStage {
        request: PathBuf,
        #[arg(long)]
        composition: PathBuf,
        #[arg(long = "child", required = true, value_name = "NAMESPACE=PATH")]
        children: Vec<String>,
        #[arg(long)]
        events: PathBuf,
        #[arg(long)]
        upstream_fit: Option<PathBuf>,
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Rewrite an event document's observation endpoints and reset compartments to a flattened
    /// composition's names (issue #34): a child's own name maps to its namespaced one where
    /// exactly one child declares it, and anything else is an error naming it.
    ComposeRebindEvents {
        events: PathBuf,
        /// The flattened package `mantra compose` wrote.
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Write a package's analytical structural component as the `generic_ode` it solves (issue
    /// #34): the kernel's own state names, the same route table shape for shape, and a
    /// `central_concentration` endpoint observing an output port. A component the rewrite cannot
    /// reproduce exactly is refused by name. `--record` writes what the rewrite did.
    LowerModel {
        model: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        record: Option<PathBuf>,
    },
    /// Parse a UCUM unit (and optionally compare it with a second one) under the same engine the
    /// compiler uses (issue #71): its dimension and scale in SI base units, and whether the two
    /// are commensurable and by what factor (`x [from] = factor * x [to]`). An unparseable unit is
    /// reported as `valid: false` with the reason, not as a process failure; adapters use this to
    /// certify a unit translation instead of comparing spellings.
    ///
    /// With `--unit-definitions` (a `mantra.unit-definitions/v1alpha1` document, issue #240) an
    /// annotation naming a declared substance is part of the unit (`mg{morphine}`), and the report
    /// adds the declared conversion between the two units (`conversion`: factor, basis and the
    /// molar masses and equivalences it used) or why there is none (`conversion_error`).
    Units {
        from: String,
        #[arg(long)]
        to: Option<String>,
        #[arg(long)]
        unit_definitions: Option<PathBuf>,
    },
    /// Resolve a model's occasion-level rule against an event document: per-subject occasions,
    /// groups, structural informativeness, and design warnings (issue #52).
    InspectOccasions {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A segmented occasion analysis at the model's parameters (issue #293,
    /// `docs/segmented-iov.md`): for a model with an `inferred_occasion` block and a
    /// `mantra.segmentation-request/v1alpha1`, each subject's candidate cuts (echoed with their
    /// provenance; `boundary_support = compiled_record_cuts`), configurations by count, prior and
    /// posterior of the count, cut inclusion probabilities, the top segmentations with cumulative
    /// mass, entropy, the best segmentation with its ties and its gap to the mixture, and each
    /// declared series event's cut mass (descriptive). The request's `analysis` names the
    /// objective (`SegmentedIovMixtureLaplace` or the comparator `SegmentedIovProfileMap`); both
    /// numbers are reported. A subject past the request's configuration cap is refused by name.
    InspectSegmentation {
        model: PathBuf,
        events: PathBuf,
        /// The request of a Stage 1 analysis (finite candidate cuts).
        #[arg(long, required_unless_present = "ordered_time")]
        segmentation_request: Option<PathBuf>,
        /// Stage 3 instead (`SegmentedIovOrderedTimeLaplace`, `docs/segmented-iov.md` section 7):
        /// an ordered-time request (`window_start`, `min_separation`). Each count is desugared
        /// into a single-level model whose cut times are the latent `u` pushed onto the window's
        /// uniform order statistics, evaluated from seeded searches; the report gives each
        /// subject's Laplace term, cut times, failed seeds and separated timing modes per count, and
        /// the mixture over counts.
        #[arg(long, conflicts_with = "segmentation_request")]
        ordered_time: Option<PathBuf>,
        /// With --ordered-time: adaptive Gauss-Hermite over every latent effect, this many nodes per
        /// effect, in place of the Laplace term (the qualification reference).
        #[arg(long, requires = "ordered_time")]
        agq_nodes: Option<usize>,
        /// How many segmentations of largest posterior each subject lists.
        #[arg(long, default_value_t = 5)]
        top: usize,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The sequential interacting multiple-model filter (issue #293, `docs/segmented-iov.md`
    /// section 10; Bayard and Jelliffe 2004): each subject filtered over the frozen support of an
    /// NPAG stage (`mantra fit --optimizer npag`), mass moving between support points at each
    /// update by the request's declared transition law (`stay_or_jump` or a matrix), at the
    /// declared update grid (`each_observation` or `each_dose_interval`), under the stage's fitted
    /// parameters. Per subject and update: the filtered probabilities over the support, the
    /// filtered mean of each random effect, the one-step-ahead predictive log density of the
    /// interval's records before they are seen, and each record's predictive and filtered means.
    /// The mixed compartment amounts are IMM's approximation, named in the report; `p_jump = 0` is
    /// the exact multiple-model filter. A subject whose propagation fails is kept with its reason.
    /// An analysis of a frozen population, never a fit.
    Imm {
        model: PathBuf,
        events: PathBuf,
        /// A `mantra.imm-request/v1alpha1` document.
        #[arg(long)]
        imm_request: PathBuf,
        /// The NPAG stage result whose support the filter runs over; its digest must be the
        /// request's `support_digest`.
        #[arg(long)]
        support_distribution: PathBuf,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The events a model's rules generate for each subject (issue #194): which model-triggered
    /// events fire, at what times, in which total order and from which trigger, with each event
    /// time's derivatives and each subject's emitted, applied and beyond-horizon counts. A subject
    /// whose schedule is refused (a tie with a supplied record, two rules at one time and
    /// priority, a non-positive delay) is kept, with the reason. Resolved at the package's
    /// parameter values, with each subject's random effects at zero unless `--random-effects`
    /// names them (a JSON object from subject id to the effects in the plan's order).
    ModelEvents {
        model: PathBuf,
        events: PathBuf,
        #[arg(long, value_name = "FILE")]
        random_effects: Option<PathBuf>,
        /// Resolve the schedule at a fit's estimates: a fit result (`estimates.json`) or a fit's
        /// run bundle, verified, whose estimates replace the package's values. The trace records
        /// the estimates' digest, bundle and the objective's name.
        #[arg(long, value_name = "FIT")]
        fit: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Simulates a model on an event document at the package's parameters, a fit's (`--fit`),
    /// or each draw of a parameter-uncertainty report or posterior sample: the residual-free
    /// predictions, or stochastic replicates on keyed streams when `--with-variability`,
    /// `--seed`, `--replicates` above 1 or parameter draws ask for them (random effects and
    /// residual noise each on unless `--no-random-effects`, `--no-residual-noise`). Failed
    /// replicates stay in the report's counts.
    Simulate {
        #[command(flatten)]
        entry_law: EntryLawArgs,
        /// The `time_to_event` endpoint whose event ends a subject's follow-up (issue #401), as
        /// death does: each record of another endpoint after the drawn event is kept in the
        /// report as excluded, with that reason.
        #[arg(long, value_name = "ENDPOINT")]
        follow_up_ends_at: Option<String>,
        model: PathBuf,
        events: PathBuf,
        #[arg(long, default_value_t = 1)]
        replicates: usize,
        #[arg(long)]
        seed: Option<u64>,
        /// The segmentation request of a model with an `inferred_occasion` block (issue #293): each
        /// replicate's subject draws its segmentation from its prior over the segmentations the
        /// request admits on its design, recorded in the report's `segmentations`. Required to
        /// simulate such a model stochastically; refused for every other.
        #[arg(long)]
        segmentation_request: Option<PathBuf>,
        #[arg(long)]
        with_variability: bool,
        /// How a FREM model's covariates are treated, required of one and refused of any other
        /// model: `joint` draws the response effects and covariates together and does not read
        /// the recorded ones, `conditional` draws the response effects given each subject's
        /// recorded covariates. Without draws, `joint` gives the prediction at zero effects and
        /// `conditional` the one at their mean given the covariates.
        #[arg(long, value_parser = ["joint", "conditional"])]
        experiment: Option<String>,
        #[arg(long)]
        no_random_effects: bool,
        #[arg(long)]
        no_residual_noise: bool,
        /// Issue #22: the Euler-Maruyama grid's base step `h` (the cells of each driver's
        /// Brownian tree) for a plan whose `generic_ode` declares `process_noise`; required to
        /// simulate one, refused for every other plan. Recorded in the run's policy and report.
        #[arg(long, value_name = "H")]
        sde_step: Option<f64>,
        /// The grid's refinement `L` (default 0): the scheme steps `h / 2^L` on the same
        /// Brownian paths, so refining compares one path at several steps.
        #[arg(long, value_name = "L", requires = "sde_step")]
        sde_refinement: Option<u32>,
        #[arg(long)]
        parameter_uncertainty_report: Option<PathBuf>,
        #[arg(long)]
        allow_unqualified_parameter_uncertainty: bool,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        capture_failures: bool,
        /// Simulate the fitted model: a fit result (`estimates.json`) or a fit's run bundle,
        /// verified, whose estimates replace the package's values (issue #87). A bundle fitted
        /// from another package is refused; the report records the estimates' digest and bundle.
        #[arg(long, value_name = "FIT")]
        fit: Option<PathBuf>,
        /// Sample every subject beyond the design's records on a time grid `START:END:STEP`
        /// (issue #87): each grid time a missing record of the design, simulated with residual
        /// noise on a stream of its own and marked `grid` in the report, which records the grid.
        /// The design's records draw exactly what they draw without it. A stochastic simulation
        /// only; for the typical individual's profile give `--no-random-effects
        /// --no-residual-noise --seed S`.
        #[arg(long, value_name = "START:END:STEP")]
        sample_grid: Option<String>,
        /// The endpoint the grid samples, where the model has more than one.
        #[arg(long)]
        sample_grid_endpoint: Option<String>,
        /// What a model event rule's guard reads of an endpoint it assesses (issue #326): its
        /// `prediction` (the default, as evaluation and fitting read it) or, in simulation only,
        /// its `measured` value, the prediction with a residual draw (the draw of the subject's
        /// own record at that instant where it has one, so the guard and the record read one
        /// draw). A stochastic simulation only.
        #[arg(long, value_name = "prediction|measured")]
        guard_reads: Option<String>,
        /// Draws to simulate with (`mantra.simulation-draws/v1alpha1`, issue #326): per subject,
        /// the random effects in place of a draw and residual draws at `(time, endpoint)`,
        /// `standardized` or `measured`, which replace the draw of the record (and guard) there.
        /// One replicate. Recorded in a bundle as its own artifact.
        #[arg(long, value_name = "FILE")]
        supplied_draws: Option<PathBuf>,
        /// Simulate at the retained draws of a posterior sample (issue #304): a `mantra fit` run
        /// bundle of `nuts` or `metropolis-gibbs`, or a stage result, its draws inline or in the
        /// artifact beside it, read under the digest the result records. One replicate per draw
        /// the thinning rule selects (`--replicates` is not read); every chart coordinate is the
        /// draw's, under the sample's held request. The report names the sample, its
        /// qualification and each replicate's draw.
        #[arg(long, value_name = "SAMPLE")]
        posterior_sample: Option<PathBuf>,
        /// Simulate new subjects from a support distribution (issue #304): a `mantra fit
        /// --optimizer npag` run bundle or its stage result. Each replicate gives every design
        /// subject one support point, drawn by its weight on a keyed stream, at the fit's shared
        /// parameters; the report names each replicate's points.
        #[arg(long, value_name = "SUPPORT")]
        support_distribution: Option<PathBuf>,
        /// Whose records a posterior predictive simulation draws: `new` subjects (the default;
        /// each replicate draws every subject's effects from the draw's Omega) or the `sampled`
        /// subjects, each at its effects in the draw (the sample must retain them).
        #[arg(long, value_name = "new|sampled")]
        posterior_subjects: Option<String>,
        /// Every K-th retained draw of each chain, from its first (default 1).
        #[arg(long, value_name = "K")]
        posterior_thin: Option<usize>,
        /// Issue #199: see `Command::Fit`'s own doc comment. `simulate`/`evaluate-population`/
        /// `diagnostics` are the entry points a held-*zero* (deterministic) Omega group actually
        /// reaches — unlike `fit`, which rejects it — so this is where that boundary case is
        /// exercised from the CLI.
        #[arg(long)]
        held_request: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// Apply a derived-metric request (AUC, extrema and their times, threshold crossings and
    /// durations, responders, censored times to a condition, crossing and episode counts, running
    /// averages, ...) to the endpoint trajectory of every subject's scenario (issues #64 and #255),
    /// or to a composite item score's (a `v1alpha3` composite target, issue #422: its expected
    /// value and exact tails from its items' laws, never the score of the expected items).
    /// The request is a separate artifact from the model: it never changes the model hash.
    /// The values of the observation records in EVENTS are never read: doses, resets and covariates
    /// define the scenario, with each record's occasion where effects vary by occasion and the
    /// events the model's own rules give, which a record may trigger. An `individual` population with an `ebe` source reads its artifact (a
    /// diagnostics report, a population evaluation or a fit's estimates) relative to REQUEST.
    Metrics {
        model: PathBuf,
        events: PathBuf,
        request: PathBuf,
        /// Write a hash-verified run bundle (the request, the report and the EBE artifact read,
        /// if any) to this directory.
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
        /// The outer parameter-draw axis of a `parameter_uncertainty` request: a supported
        /// parameter-uncertainty report (`mantra uncertainty`), whose draws become the replicate
        /// plans (issue #24). Required by, and only valid with, that population layer.
        #[arg(long)]
        parameter_uncertainty_report: Option<PathBuf>,
        #[arg(long)]
        allow_unqualified_parameter_uncertainty: bool,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        capture_failures: bool,
        /// Issue #199: see `Command::Simulate`'s own doc comment.
        #[arg(long)]
        held_request: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Read declared model outputs (state amounts, endpoint predictions, parameters, latent
    /// values, post-processing expressions) at selected source records and arbitrary times
    /// (issue #100). The request is a separate artifact from the model and events: it never
    /// changes the model hash or the event fingerprint. `conditional_modes` needs the JSON
    /// written by `evaluate-population` for the same model and events via --evaluation.
    Outputs {
        model: PathBuf,
        events: PathBuf,
        request: PathBuf,
        #[arg(long)]
        evaluation: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        held_request: Option<PathBuf>,
        /// Issue #327: evaluate the request at the fitted model of a single-level fit (a fit
        /// result or its verified run bundle, fitted from MODEL), with that fit's own conditional
        /// modes as the `conditional_modes` context and its held set; nothing is refitted. The
        /// report names the fit in `provenance.fit`.
        #[arg(long, conflicts_with_all = ["evaluation", "held_request"])]
        fit: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Choose an intervention (dose amount/interval/lag, a banded dosing policy) against declared
    /// exposure/response criteria (issue #66). The decision request is a separate artifact from
    /// the model — it never changes the model hash — and EVENTS is the scenario template the
    /// decisions bind into. Decisions are chosen, not fitted: no model parameter or random effect
    /// is involved.
    Design {
        model: PathBuf,
        events: PathBuf,
        request: PathBuf,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        capture_failures: bool,
        /// Instead of a search, report the gradient of every criterion with respect to the
        /// decision coordinates at a point, with a differentiability certificate (issue #66
        /// stage 3). The point is `--point`, or the `initial` of a single continuous decision.
        #[arg(long)]
        sensitivities: bool,
        /// A JSON object mapping each decision id to its coordinate values (with
        /// `--sensitivities`).
        #[arg(long, requires = "sensitivities")]
        point: Option<PathBuf>,
        /// The outer parameter-draw axis of an `expected_over_parameter_draws` /
        /// `worst_case_over_draws` treatment: a supported parameter-uncertainty report
        /// (`mantra uncertainty`) whose draws become the replicate plans (issue #24).
        #[arg(long)]
        parameter_uncertainty_report: Option<PathBuf>,
        #[arg(long)]
        allow_unqualified_parameter_uncertainty: bool,
        /// A held-parameter request (issue #199) applied to the model and to every
        /// `--scenario` model: the request a held fit used, so its `--parameter-uncertainty-report`
        /// draws are read on the plan they were drawn on (issue #421).
        #[arg(long)]
        held_request: Option<PathBuf>,
        /// A structural scenario for a `scenario_set` treatment: `ID=MODEL.json` (repeatable); the
        /// weights are declared in the request's `robustness.scenarios`.
        #[arg(long = "scenario", value_name = "ID=MODEL")]
        scenarios: Vec<String>,
        /// A prevalence-weighted virtual population (`mantra qsp vpop`) as the population layer
        /// (issue #452): every candidate is evaluated over its VPs and every criterion reduced by
        /// their weights. The request's `virtual_population` names it and `--ledger` by digest.
        #[arg(
            long,
            requires = "ledger",
            conflicts_with_all = ["parameter_uncertainty_report", "scenarios"]
        )]
        vpop: Option<PathBuf>,
        /// The cohort ledger (`mantra qsp cohort`) the `--vpop` was weighted over.
        #[arg(long, requires = "vpop")]
        ledger: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Experimental design over observation times and subject allocation (issues #45, #49): a
    /// versioned request (`mantra.experimental-design-request/v1alpha3`) declaring the information
    /// operator, criterion, worlds, design space and search, against the template EVENTS. It is a
    /// design artifact distinct from a `design` decision request. With `--bundle` the request,
    /// report, the event document of every exact design the report evaluates (baseline, rounded,
    /// selected, references) and any `--certificate` are written as a hash-verified run bundle.
    DesignSampling {
        model: PathBuf,
        events: PathBuf,
        request: PathBuf,
        #[arg(long)]
        threads: Option<usize>,
        /// A design-comparison certificate (`mantra.design-comparison-certificate/v1alpha1`, for
        /// example the PopED or PFIM comparison a reference design came from) to attach to the
        /// bundle; repeatable. It is checked against its type, never interpreted.
        #[arg(long = "certificate")]
        certificates: Vec<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// Prospective MIE bioequivalence design evaluation (issue #237, `docs/mie-bioequivalence.md`):
    /// each candidate 2x2 crossover (subjects per sequence, sampling schedule) simulated under each
    /// declared truth, every study fitted by the frozen analysis model and analysed by the same MIE
    /// kernel `mie-be` runs, under each declared uncertainty-provider arm separately; unconditional
    /// type-I error and power with Clopper-Pearson intervals, failure rates, coverage and interval
    /// width, the declared gates and a selection among the evaluated candidates. `MODEL` is the
    /// analysis package; the request names the truths and templates beside it. Model-based design
    /// evidence only.
    DesignMieBe {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        /// The `mantra.mie-bioequivalence-design-request/v1alpha1`.
        request: PathBuf,
        /// An append-only NDJSON of every study's outcome: a run given an existing one reads the
        /// outcomes it holds instead of recomputing them, and reports exactly what a fresh run
        /// would.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        /// An existing directory each simulated study is written to as an event document
        /// (`<candidate>.<truth>.<replicate>.events.json`), for an external comparator to read the
        /// datasets the evaluation analysed. A study read from the checkpoint is not written.
        #[arg(long)]
        studies: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Parameter-space surface exploration (issue #65, stages 1-2): 1D/2D endpoint-inclusive slices,
    /// scrambled-Sobol' designs over up to 10 axes, and nuisance profiles of the observed-data `LaplaceContinuous` objective, from a versioned
    /// `mantra.surface-exploration-request/v1alpha2`. A request with `anchor.kind = fit_report`
    /// needs `--fit-report`. With `--bundle` the request, report and NDJSON point table are
    /// written as a hash-verified run bundle.
    Explore {
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        model: PathBuf,
        events: PathBuf,
        request: PathBuf,
        #[arg(long)]
        fit_report: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
        /// A `points.ndjson` from an earlier run of the same request: its header must record this
        /// request, objective and anchor, and its points are verified against the design and
        /// reused; only the missing ones are evaluated.
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// Local parametric sensitivity of a model endpoint (issue #65): exact per-parameter curves over
    /// time at event or non-event times, or finite-difference bars for #64 derived metrics, from a
    /// versioned `mantra.local-sensitivity-request/v1alpha1`. The request must state the
    /// definition (absolute/relative/scaled), the chart and the realisation; none is defaulted.
    /// A request with `anchor.kind = fit_report` needs `--fit-report`.
    ExploreSensitivity {
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        model: PathBuf,
        events: PathBuf,
        request: PathBuf,
        #[arg(long)]
        fit_report: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Evaluates the population objective at the package's parameters: each subject's
    /// conditional mode and its term of the declared objective, reported by name
    /// (`LaplaceContinuous` by default; adaptive Gauss-Hermite with `--agq-nodes`, the
    /// expected-curvature Laplace with `--expected-curvature`, or a first-order law by
    /// `--population-objective`), failed subjects kept in the denominator.
    EvaluatePopulation {
        #[command(flatten)]
        entry_law: EntryLawArgs,
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        capture_failures: bool,
        #[arg(long, default_value = "ignore", value_parser = ["ignore", "shrink-to-prior-mean", "strict-error"])]
        unidentifiable_eta_policy: String,
        #[arg(long, default_value_t = 0.01)]
        identifiability_threshold: f64,
        /// Issue #199: see `Command::Simulate`'s own doc comment.
        #[arg(long)]
        held_request: Option<PathBuf>,
        /// The population objective to evaluate (issues #305, #222): `marginal-integral` (the
        /// conditional modes and `LaplaceContinuous` objective, the default),
        /// `first-order-gaussian-continuous` (the Gaussian law linearized at eta = 0) or
        /// `first-order-conditional-gaussian-continuous` (linearized at each subject's conditional
        /// mode) or `prior-moment-gaussian-continuous` (the Gaussian with the records' prior
        /// moments under a fixed Gauss-Hermite rule; research pilot, issue #222): the law's value,
        /// exact score and Fisher information, reported as `mantra.first-order-evaluation`.
        #[arg(long, default_value = "marginal-integral", value_parser = POPULATION_OBJECTIVES)]
        population_objective: String,
        /// The first-order objective's Fisher information variant: `full` or the experimental
        /// `block-diagonal` comparator. Only with `--population-objective
        /// first-order-gaussian-continuous`.
        #[arg(long, value_parser = ["full", "block-diagonal"])]
        first_order_information: Option<String>,
        /// The points per dimension of `prior-moment-gaussian-continuous`'s fixed Gauss-Hermite
        /// rule (issue #222, research pilot): 3 (the default) or 5.
        #[arg(long, value_parser = ["3", "5"])]
        prior_moment_nodes: Option<String>,
        /// The marginal approximation of the evaluated `marginal-integral` objective, as `fit`
        /// declares it (issue #176: a tuning sweep's held-out score is evaluated under a declared
        /// law). Absent, `LaplaceContinuous`, unchanged.
        #[command(flatten)]
        marginal: MarginalApproximationArgs,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Writes a run bundle whose `population_evaluation` artifact is the evaluation (issue
        /// #176), so a project step can run the command.
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// The `LaplaceContinuous` objective of a single-level model at a declared point (issue #248):
    /// the point's parameter values and covariance replace the package's; each subject's
    /// conditional term `Q_i` with its exact eta score and Hessian at the point's eta (`zero`,
    /// `mode` or given per subject); and the population objective with its exact implicit-adjoint
    /// gradient and observed Hessian in the chart `--chart` names, every coordinate named.
    EvaluatePoint {
        model: PathBuf,
        events: PathBuf,
        /// The `mantra.evaluation-point/v1alpha1` document.
        #[arg(long)]
        point: PathBuf,
        /// The chart of the population gradient and Hessian: `natural` (the declared values and
        /// the covariance's cells, by the full chain rule) or `fit` (the fitting coordinates). No
        /// default.
        #[arg(long, value_enum)]
        chart: evaluate_point_cli::PointChart,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Population diagnostics at the package's parameters: each subject's conditional mode with
    /// its standard errors and individual parameters, eta and epsilon shrinkage, per-record
    /// residuals (and simulation-based NPDE with `--npde-replicates`), records whose residual
    /// is unavailable named with the reason, and the occasion- or group-level shrinkage
    /// reports a structured model declares.
    Diagnostics {
        #[command(flatten)]
        entry_law: EntryLawArgs,
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long, default_value_t = 0)]
        npde_replicates: usize,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        enable_shash: bool,
        #[arg(long)]
        disable_shash: bool,
        /// Occasion-level kappa shrinkage diagnostics request (issue #52 Stage 4). Only consulted
        /// when the model declares an occasion-level random-effect block; ignored otherwise.
        /// Defaults to `KappaShrinkageCandidate::default_candidates()` (every candidate except the
        /// expensive `geometry_first`) with no per-subject detail when omitted.
        #[arg(long)]
        occasion_diagnostics_request: Option<PathBuf>,
        /// Group-level kappa shrinkage diagnostics request (issue #81 axis 1 item C, phase
        /// C-xv). Only consulted when the model declares a group-level block and no occasion-
        /// level block; ignored otherwise. Defaults to
        /// `GroupKappaShrinkageCandidate::default_candidates()` with no per-group detail.
        #[arg(long)]
        group_diagnostics_request: Option<PathBuf>,
        /// Group+occasion(+period) kappa shrinkage diagnostics request (issue #81 axis 1 item C,
        /// phase C-xv). Only consulted when the model declares both a group-level and an
        /// occasion-level block; ignored otherwise.
        #[arg(long)]
        group_occasion_diagnostics_request: Option<PathBuf>,
        /// Issue #199: see `Command::Simulate`'s own doc comment.
        #[arg(long)]
        held_request: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
        #[arg(long)]
        capture_failures: bool,
    },
    /// Computes one declared information operator at the package's parameters (`--kind`, named
    /// in the report with its expectation, chart and random-effect treatment; default
    /// `individual_expected_fim_at_eta_zero`), by Monte Carlo where the operator is an
    /// expectation over data (`--samples`, `--seed`), or the Louis observed information over
    /// sampled latent draws (`--kind complete_data_louis`).
    Information {
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        model: PathBuf,
        events: PathBuf,
        /// The declared information operator, by its snake_case name (`InformationKind`,
        /// `docs/architecture.md`): `individual_expected_fim_at_eta_zero` (the default),
        /// `conditional_gauss_newton`, `population_observed_hessian`,
        /// `population_laplace_nll_observed_hessian`, `monte_carlo_expected_fim`,
        /// `subject_score_outer_product`, `complete_data_louis` and the others the type lists;
        /// an unknown name is an error.
        #[arg(long, default_value = "individual_expected_fim_at_eta_zero")]
        kind: String,
        /// Simulated replicates of `--kind monte_carlo_expected_fim`.
        #[arg(long, default_value_t = 50)]
        samples: usize,
        /// The seed of `--kind monte_carlo_expected_fim`'s keyed replicate streams.
        #[arg(long, default_value_t = 20260904)]
        seed: u64,
        /// For a kind with a matrix-free form, also form it matrix-free and fail unless it
        /// matches the dense matrix entry by entry to `1e-10`.
        #[arg(long)]
        matrix_free_check: bool,
        /// The sampling request of `--kind complete_data_louis` (issue #54, `docs/saem.md`): a
        /// JSON `LouisRequest` (seed, chains per subject, adapting sweeps, kept draws, kernel
        /// counts); omitted, the defaults. The report is the Louis information with its Monte
        /// Carlo error, score and chain diagnostics.
        #[arg(long)]
        louis_request: Option<PathBuf>,
        /// Worker threads; runtime policy, which changes no bit of the report.
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A visual predictive check (issue #87, `docs/vpc.md`): the observed records against a
    /// simulation of the model on the same design, every denominator kept. The request's schema
    /// says which check: `mantra.vpc-request/v1alpha1` (percentiles of a continuous endpoint,
    /// binned or binless, stratified, prediction- or reference-corrected),
    /// `mantra.categorical-vpc-request/v1alpha1` (the proportion in each category of a discrete
    /// endpoint), `mantra.survival-vpc-request/v1alpha1` (Kaplan-Meier curves of event times),
    /// `mantra.event-process-vpc-request/v1alpha1` (a `time_to_event` endpoint's delayed, repeated,
    /// assessed or competing events, issue #401),
    /// `mantra.derived-metric-vpc-request/v1alpha1` to `v1alpha3` (metrics derived from each
    /// subject's records; `v1alpha2` adds composite item scores, issue #422, and `v1alpha3` a
    /// comparison of each subject with its own simulations, issue #486)
    /// or `mantra.state-occupancy-vpc-request/v1alpha1` (a hidden-Markov chain's decoded states,
    /// against each replicate's decoded or drawn states).
    /// Reads artifacts only: make the simulation with `mantra simulate MODEL EVENTS --fit FIT
    /// --replicates N --seed S`. Draw it with `mantra plot vpc`.
    Vpc {
        model: PathBuf,
        events: PathBuf,
        /// The fit the simulation is of: a fit result (`estimates.json`) or a fit's run bundle.
        /// Without it the simulation must be of the package as given.
        #[arg(long)]
        fit: Option<PathBuf>,
        /// The simulation of the fitted model on these events: a report or a run bundle, with or
        /// without parameter uncertainty.
        #[arg(long)]
        simulation: PathBuf,
        /// The `mantra.vpc-request/v1alpha1`.
        #[arg(long)]
        request: PathBuf,
        /// A reference-corrected check's reference dataset, record-matched to the events.
        #[arg(long)]
        reference_events: Option<PathBuf>,
        /// A simulation of the fitted model on the reference dataset (the variability correction).
        #[arg(long)]
        reference_simulation: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// An NCA predictive check (issue #87, `docs/nca-check.md`): one NCA recipe, declared by a
    /// `mantra.nca-check-request/v1alpha1`, run on every observed profile and on the same profile
    /// in every simulated replicate, each metric from the provider the request names (MANTRA's
    /// sampled reducers, or opnca run as a bounded subprocess); every profile without a value kept
    /// in its denominator with the reason. Reads artifacts only. Draw it with `mantra plot nca-check`.
    NcaCheck {
        model: PathBuf,
        events: PathBuf,
        /// The fit the simulation is of: a fit result (`estimates.json`) or a fit's run bundle.
        /// Without it the simulation must be of the package as given.
        #[arg(long)]
        fit: Option<PathBuf>,
        /// The simulation of the model on these events: a report or a run bundle, with or
        /// without parameter uncertainty.
        #[arg(long)]
        simulation: PathBuf,
        /// The `mantra.nca-check-request/v1alpha1`.
        #[arg(long)]
        request: PathBuf,
        /// The opnca binary, where the request names opnca (else `MANTRA_OPNCA`, else `PATH`).
        #[arg(long)]
        opnca: Option<PathBuf>,
        /// opnca is stopped and the check refused after this many seconds.
        #[arg(long, default_value_t = 600)]
        opnca_timeout: u64,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// State decoding of a `hidden_markov_likelihood` model (issue #82, stage 7g): predicted, filtered and
    /// smoothed state probabilities, the Viterbi path and forward pseudo-residuals of every scored record,
    /// at each subject's conditional mode. With `--fit-result` the fitted parameters are used.
    Decode {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: Option<PathBuf>,
        /// Seed of the deterministic draw that randomises pseudo-residuals within a discrete jump.
        #[arg(long, default_value_t = 20260921)]
        seed: u64,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Composite item scores (issue #422, `mantra.score-definition/v1alpha1`,
    /// docs/composite-scores.md): every assessment of the observed events, or with `--simulation`
    /// of each replicate's drawn categories (no new draw), scored by the definition with its
    /// status (complete, prorated or not evaluable) and each item's record state. A simulation
    /// at one set of parameters also carries each assessment's expected score given the
    /// replicate's effects. Writes `mantra.composite-score-report/v1alpha1`.
    Score {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        definition: PathBuf,
        /// A fit result whose estimates the model takes.
        #[arg(long)]
        fit: Option<PathBuf>,
        /// A simulation of the model (or a run bundle of one) whose drawn items are scored.
        #[arg(long)]
        simulation: Option<PathBuf>,
        /// Joint outcomes of the items beyond which an expected score is refused (a nonlinear
        /// score is enumerated exactly).
        #[arg(long)]
        enumeration_limit: Option<u64>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Per-subject classification of a `population_mixture` model (issue #175): posterior class
    /// probabilities `P(k | y_i)` and the MAP class per subject, plus a per-class subject-count
    /// histogram — the mixture analogue of `decode`'s state posteriors.
    Classify {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        capture_failures: bool,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// A geometry report of the population objective at the package's parameters
    /// (`mantra.geometry-request/v1alpha1`, optional): the declared metric's spectrum and rank,
    /// per-subject and per-record contributions, boundary and curvature findings, and the
    /// profile probes the request asks for.
    Geometry {
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        request: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Per-subject adequacy of the one-node Laplace approximation from the geometry of the
    /// conditional posterior (issue #252): the first-order Shun-McCullagh correction built from the
    /// third and fourth derivatives of the conditional objective at each subject's mode, in the
    /// Hessian-whitened chart, with the value-only `LaplaceSecondOrderCorrectedContinuous`
    /// objective. `--agq-nodes N` adds the measured adaptive-grid gain beside the prediction, and
    /// `--information` what the approximation does to the population's observed information. A
    /// diagnostic, not a bound and not a node-count selector.
    LaplaceAdequacy {
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        model: PathBuf,
        events: PathBuf,
        /// Also evaluate an `N`-node adaptive Gauss-Hermite grid and report the measured
        /// `ln(L_N / L_1)` beside each prediction (`N >= 2`).
        #[arg(long, value_name = "N")]
        agq_nodes: Option<usize>,
        /// The grid factor of the measured grid (see `fit --agq-grid-factor`); the prediction
        /// itself does not depend on it.
        #[arg(long, value_enum, value_name = "FACTOR")]
        agq_grid_factor: Option<GridFactorArg>,
        /// The anchor of the measured grid (see `fit --agq-anchor`).
        #[arg(long, value_enum, value_name = "ANCHOR")]
        agq_anchor: Option<GridAnchorArg>,
        /// Also compare the observed information of the Laplace objective with that of the
        /// `--agq-nodes` grid, itself checked against a grid of twice the nodes (issue #53):
        /// relative eigenvalues, standard-error ratios and the weakest direction. Observed at
        /// these records and this point, never an expected information.
        #[arg(long, requires = "agq_nodes")]
        information: bool,
        /// Read the report at a fit's estimates: a fit result (`estimates.json`) or a fit's run
        /// bundle, verified, whose estimates replace the package's values, as `simulate --fit`
        /// does. A bundle fitted from another package is refused; the report records the
        /// estimates' digest, bundle and objective. Ask at a `LaplaceContinuous` fit to judge
        /// the standard errors it reports.
        #[arg(long, value_name = "FIT")]
        fit: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        capture_failures: bool,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Structural identifiability of a `generic_ode` model's unknowns (issue #329, slice 5):
    /// Sedoglavic's exact rank test of the observed outputs' Taylor coefficients over a prime
    /// field at random points, from a `mantra.structural-identifiability-request/v1alpha1`. It is
    /// the noise-free question, what the outputs as functions of time determine under the declared
    /// input, never what a dataset determines (that is `mantra identifiability`). Full rank is
    /// certain; a deficiency carries the reported probability bound. Only rational dynamics are
    /// evaluated, and any other node that depends on an unknown or the state is refused by name.
    StructuralIdentifiability {
        model: PathBuf,
        #[arg(long)]
        request: PathBuf,
        /// The parameters a fit holds (`mantra.held-parameter-request/v1alpha1`), known in the
        /// question.
        #[arg(long)]
        held_request: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Local identifiability assessment of a model and event design (issue #61): classifies the
    /// directions of a *named* information operator as null, weak or informed from a versioned
    /// `mantra.identifiability-request/v1alpha2`, and never states an unqualified "identifiable".
    /// `mode = post_fit` anchors at the fitted point of `--fit-report`.
    Identifiability {
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        fit_report: Option<PathBuf>,
        /// The parameters a fit holds (`mantra.held-parameter-request/v1alpha1`), held in the
        /// assessed plan too, so the operator's coordinates are the ones the fit estimates (issue
        /// #216): a held reference weight is no null of the design.
        #[arg(long)]
        held_request: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The average causal exposure-response curve by the discrete-time parametric g-formula
    /// (issue #281, `docs/causal-er.md`): per-interval exposure from a fitted popPK model, the
    /// declared mediator transitions and discrete-time hazard fit outside the model package, and
    /// the curve at each constant static exposure level by Monte Carlo over mediator histories,
    /// with declared contrasts, positivity diagnostics and an optional subject bootstrap. Identified
    /// only under the request's declared assumptions, none of which is verified.
    CausalEr {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        /// The `mantra.causal-er-request/v1alpha1`.
        request: PathBuf,
        /// The popPK fit: a fit result (`estimates.json`) or a fit's run bundle, of `model`.
        #[arg(long)]
        fit: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Model-integrated-evidence bioequivalence of one observed 2x2 crossover (issue #237,
    /// `docs/mie-bioequivalence.md`): from the prespecified analysis model's fit and a qualified
    /// uncertainty ensemble (the fit's recorded report, a `mantra uncertainty` report or a
    /// `mantra sir` report), each parameter draw's paired test/reference counterfactuals of the
    /// residual-free trajectory, the geometric mean of their metric ratios, the empirical interval
    /// of those across draws and the declared all-metrics decision. Model-derived metrics, not NCA;
    /// no regulatory determination is claimed.
    MieBe {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        /// The observed study the fit was run on.
        events: PathBuf,
        /// The `mantra.mie-bioequivalence-request/v1alpha1`.
        request: PathBuf,
        /// The fit: a fit result (`estimates.json`) or a fit's run bundle, of `model`.
        #[arg(long)]
        fit: PathBuf,
        /// The counterfactual template: the events of one or more single-period virtual subjects
        /// carrying the formulation, period and sequence records the analysis sets.
        #[arg(long)]
        scenario: PathBuf,
        /// An uncertainty report of the fit's structure (`mantra uncertainty --output`) in place
        /// of the one the fit recorded.
        #[arg(long, conflicts_with = "sir_report")]
        parameter_uncertainty_report: Option<PathBuf>,
        /// A `mantra sir` report of the fit.
        #[arg(long)]
        sir_report: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// One target answered by a frozen set of fitted models and averaged over them (issue #322,
    /// `docs/model-averaging.md`): declared weights, AIC-relative weights, or bootstrap selection
    /// with every candidate refitted to every sample. The models' distributions are mixed; no
    /// parameter, interval or decision is averaged, and no weight is a posterior model
    /// probability. A candidate with weight and no result leaves the average incomplete.
    AverageModels {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The observed events every candidate was fitted to.
        events: PathBuf,
        /// The `mantra.model-averaging-request/v1alpha1`; the paths it names are read beside it.
        request: PathBuf,
        /// Judge every candidate and report its eligibility, weight criterion and draws; combine
        /// and refit nothing.
        #[arg(long)]
        dry_run: bool,
        /// Keeps each finished bootstrap replicate in this NDJSON file and resumes from it;
        /// refused for another request, another input or another numerical policy.
        #[arg(long, conflicts_with = "dry_run")]
        checkpoint: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// How far each observed record of an endpoint lies from its subject's predicted curve, by the
    /// shortest distance in declared units of time and response (issue #501, research,
    /// `docs/geometric-residuals.md`): the nearest point, the vector to it, the signed distance and,
    /// with a dispersion, the record under the normalized distance law. A request may also fit the
    /// curve of least summed squared distance (`MinimumDistanceLoss`), which is no likelihood: it
    /// has no standard error and no information criterion. A nearest point is a place on the
    /// curve, never a corrected sampling time.
    GeometricResiduals {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        /// The `mantra.geometric-residual-request/v1alpha1`.
        request: PathBuf,
        /// Measure at a fit's estimates: a fit result of this model, or its run bundle.
        #[arg(long)]
        fit: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// A short strong-scaling probe of a declared population fit (issue #86): the time of each
    /// attempted outer optimizer iteration of the production fit, at each thread count of a
    /// `mantra.fit-benchmark-request/v1alpha1`, on the bound events or on one frozen synthetic
    /// cohort. A first-iteration planning estimate for this machine, never a prediction of
    /// convergence or total fit time. Exits nonzero, after writing the report, when no usable
    /// comparison exists.
    BenchmarkFit {
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        /// The bound events; for a synthetic request, the design template (doses, sampling times,
        /// covariates), never a source of observations.
        events: PathBuf,
        /// The `mantra.fit-benchmark-request/v1alpha1` document.
        request: PathBuf,
        /// The parameters the fit holds (`mantra.held-parameter-request/v1alpha1`).
        #[arg(long)]
        held_request: Option<PathBuf>,
        /// A start package for a synthetic request whose `start.source` is `package`.
        #[arg(long)]
        start_package: Option<PathBuf>,
        /// Where the report is written; without it the report is the JSON on stdout. With it, a
        /// concise table is printed on stdout beside the file.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Parameter uncertainty of a fitted model of any latent structure (`--fit-result`), by
    /// the provider a parameter-uncertainty request declares (`--request`; every field at its
    /// default without one): the covariance from the declared metric, factored with no ridge
    /// first and reported with its spectrum, qualified only at full rank; `--draws` adds
    /// parameter draws and `--d-ofv` each draw's objective difference.
    Uncertainty {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        #[arg(long)]
        request: Option<PathBuf>,
        /// Draw this many parameter samples; the flag alone draws 1000.
        #[arg(long, num_args = 0..=1, default_missing_value = "1000")]
        draws: Option<usize>,
        #[arg(long)]
        d_ofv: bool,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        capture_failures: bool,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// Iterative sampling-importance-resampling over the fitted `LaplaceContinuous` objective
    /// (issue #108). `--output` receives the full SIR report; `--uncertainty-output` the
    /// provider-neutral resample report that `simulate`, derived metrics and `decision` accept
    /// through `--parameter-uncertainty-report`.
    Sir {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        #[arg(long)]
        request: Option<PathBuf>,
        /// Where every conditional-mode search starts, in place of the request's
        /// `mode_search_start`. `fitted-modes` takes fewer steps near the fit; its values agree
        /// with `cold` to the search's tolerance, except where a subject has several modes and
        /// the start decides which one is found (validation/sir/README.md).
        #[arg(long, value_enum)]
        mode_search_start: Option<SirModeSearchStartArg>,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        capture_failures: bool,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        uncertainty_output: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// Fits a population model: one fit for every latent structure, routed by the plan's
    /// structure, minimizing the declared population objective (default the marginal
    /// `LaplaceContinuous`; `--population-objective`, `--marginal-approximation`) by the
    /// declared optimizer (default `rtr`; `mantra optimizers` lists the catalog), with the
    /// conditional-Hessian audit at the reported point and the default uncertainty unless
    /// `--no-uncertainty`. A fit is never lost to its uncertainty.
    Fit {
        #[command(flatten)]
        entry_law: EntryLawArgs,
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        #[command(flatten)]
        checkpoint: CheckpointArgs,
        model: PathBuf,
        events: PathBuf,
        #[command(flatten)]
        args: Box<FitArgs>,
    },
    /// Ordered fit stages as one request (issue #305; #180's staged pipeline): a
    /// `mantra.fit-pipeline-request/v1alpha1` document lists each stage's optimizer and
    /// configuration, the stage it starts from, and its failure, continuation and transfer
    /// policies. A stage starts from exactly the population parameters and covariance cells the
    /// shared estimate transfer writes from its source stage's fitted model into the package, and
    /// fits afresh; nothing else crosses a hand-over. Every stage stays in the result, which names
    /// the authoritative fit only where a final marginal-integral stage met its own convergence
    /// rule; the default uncertainty is computed for that stage alone. `docs/fit-pipeline.md`.
    FitPipeline {
        #[command(flatten)]
        zero_variance: ZeroVarianceArgs,
        #[command(flatten)]
        checkpoint: CheckpointArgs,
        model: PathBuf,
        events: PathBuf,
        /// The `mantra.fit-pipeline-request/v1alpha1` document.
        request: PathBuf,
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// Who chooses the `generic_ode` solver of every stage (issue #476): `declared`, the default,
        /// integrates on the solver methods `--generic-ode-solver-*` name or default to, and
        /// `per_fit` leaves one choice to the fit. It solves every subject once at the starting
        /// values on an explicit pair (`vern7_jet`, else `tsit45_jet`) and on the default methods,
        /// takes the pair for the whole fit where every solve arrives in no more steps, and starts
        /// the whole pipeline again on the default methods where a later solve fails or takes more.
        /// Taken by a `LaplaceContinuous` or adaptive Gauss-Hermite fit of a single-level
        /// integrated plan by an optimizer that reads `--joint-pass`, or, where the factored pass
        /// does not cover the plan (a network's weights, a baseline that reads the parameters), by
        /// one that reads the contracted adjoint; every other fit integrates as declared. The result's `ode_solver` entry says what was chosen, why, and any
        /// restart. Refused beside a named solver method. `docs/execution-contract.md`.
        #[arg(long, value_name = "CHOICE", value_parser = clap::builder::PossibleValuesParser::new(types::OdeSolverChoice::NAMES))]
        ode_solver: Option<String>,
        /// Refuse an adaptive grid larger than this many nodes per subject in any stage (default
        /// 100000).
        #[arg(long, value_name = "N")]
        max_quadrature_points: Option<usize>,
        /// A `mantra.held-parameter-request/v1alpha1` document, applied to every stage.
        #[arg(long)]
        held_request: Option<PathBuf>,
        /// Leave out every parameter uncertainty: the authoritative stage's, which is otherwise
        /// computed for that stage alone, and each first-order stage's own, whose result then
        /// says why in `uncertainty_not_requested`.
        #[arg(long)]
        no_uncertainty: bool,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// Population-aware model screening (issue #50): enumerate the bounded candidate space a
    /// `mantra.screening-request/v1alpha1` document declares over the base package, evaluate
    /// every candidate through the named evidence stages and decide by the versioned policy.
    /// `--dry-run` writes the canonical candidate graph and fits nothing. The fit's own
    /// settings (objective, optimizer, iterations, uncertainty) are in the request; only the
    /// runtime policy is a flag. Maturity: `research_fixture`.
    ScreenModels {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        request: PathBuf,
        /// Enumerate, compile and estimate the resources of every candidate; fit nothing.
        #[arg(long)]
        dry_run: bool,
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// A checkpoint directory: a completed candidate is written there and a later run with
        /// the same request resumes from it, evaluating no completed candidate twice.
        #[arg(long)]
        resume: Option<PathBuf>,
        /// Evaluate this many candidates (canonical order), checkpoint them under `--resume`
        /// and stop with an error naming the count; no report is written.
        #[arg(long, requires = "resume")]
        stop_after_candidates: Option<usize>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// Covariate screening by a score test at a fitted null (issue #85): every candidate
    /// covariate term a `mantra.covariate-screening-request/v1alpha1` declares is added to the
    /// fitted null with its coefficients at zero and scored there, with no fit of any candidate:
    /// the efficient score and information of its coefficients against every free null
    /// coordinate (the `LaplaceContinuous` expected information's score outer product, by Monte
    /// Carlo over virtual subjects, unless the request declares another information), the robust
    /// statistic beside it, a declared gate over the whole
    /// family, and an attribution of each parsimonious form to the spline's omnibus score. Refused,
    /// failed and unqualified candidates stay in the counts. `confirm` in the request fits
    /// selected candidates afterwards, labelled post-selection. The reference distribution is the
    /// first-order asymptotic chi-square.
    ScreenCovariates {
        model: PathBuf,
        events: PathBuf,
        /// The fitted null: the result of `mantra fit` on a plan of any latent structure (a
        /// single-level one under `LaplaceContinuous` or `AdaptiveGaussHermiteContinuous`), read by
        /// its `latent_structure` tag. Every candidate is scored at it, under its own objective.
        #[arg(long)]
        fit_result: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// Covariate model building by COSSAC, SAMBA or covSAMBA on exact fits (issue #365,
    /// `docs/covariate-search.md`): from a converged single-level fit, each structure the search
    /// visits is fitted by the estimator the `mantra.covariate-search-request/v1alpha1` declares
    /// (`laplace`: a `LaplaceContinuous` refit; `saem_importance`: the SAEM reference stage scored
    /// by the importance-sampling evaluation), every subject's individual parameters are sampled
    /// from their conditional distributions at that fit, and the samples rank (COSSAC) or choose
    /// (SAMBA) the next candidates. The settings are the published ones as MANTRA reads them; no
    /// agreement with Monolix is claimed, and covSAMBA, which has no published description, is
    /// read as SAMBA's covariate step alone. Failed fits and failed proposals stay in the
    /// report's counts.
    SearchCovariates {
        model: PathBuf,
        events: PathBuf,
        /// The base fit: the result of `mantra fit` on the single-level model, converged.
        #[arg(long)]
        fit_result: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Write a run bundle holding the report, its request and the base fit: what a project
        /// plotset reads (issue #380).
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[command(flatten)]
        model_source: macro_cli::ModelSourceArgs,
        #[arg(long)]
        overwrite: bool,
    },
    /// Verifies a run bundle on its own: the manifest's schema, every file's size and SHA-256
    /// against the manifest, and the recorded model's semantic hash. Prints the verification
    /// report, and exits nonzero after it for a bundle that fails.
    VerifyBundle {
        bundle_dir: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Reports an objective decomposed into each endpoint's conditional data term at the joint
    /// mode and the shared terms (issue #225, `docs/objective-decomposition.md`): at population
    /// and unit level, and along a fit's accepted points. Reads a population evaluation, a fit
    /// result, a stage or pipeline result, or a run bundle. With `--against`, compares two inputs
    /// on the same data, aligning endpoints by their records and refusing different data or
    /// objectives; a different model is allowed and marked.
    ObjectiveDecomposition {
        input: PathBuf,
        /// A second input to compare with: deltas are the input minus this one.
        #[arg(long)]
        against: Option<PathBuf>,
        #[arg(long, default_value = "text", value_parser = ["text", "json"])]
        format: String,
        /// How many units to list: a count, or `all`.
        #[arg(long, default_value = "20")]
        subjects: String,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// The log predictive density of subjects a fit never read (issue #379,
    /// `mantra.held-out-density/v1alpha1`): per subject, `ln` of the average over parameter draws
    /// and random-effect draws of `p(y | eta) N(eta; 0, Omega) / q(eta)`, each subject's proposal
    /// `q` placed at its conditional mode under the reference parameters. With
    /// `--posterior-sample` the parameters are the sample's retained draws
    /// (`PosteriorPredictiveHeldOutDensity`); with `--fit` they are the fit's point
    /// (`PlugInHeldOutDensity`), so a Bayesian and a point-estimate arm are scored on one scale.
    /// Reports each subject's Monte Carlo standard error, effective sample size and Pareto k; a
    /// failed draw stays in its denominator. Never a marginal fit objective.
    HeldOutDensity {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package the fit or the sample was made from.
        model: PathBuf,
        /// The held-out subjects' events.
        events: PathBuf,
        /// The `mantra.held-out-density-request/v1alpha1`.
        #[arg(long)]
        request: PathBuf,
        /// A posterior sample: a stage result or its run bundle.
        #[arg(long, conflicts_with = "fit_result")]
        posterior_sample: Option<PathBuf>,
        /// A fit result or its run bundle: the plug-in density at its estimates.
        #[arg(long)]
        fit_result: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Prints the population optimizer catalog as JSON (issue #231): each optimizer's public
    /// name, the other spellings `--optimizer` accepts, its family and status, and what it
    /// supports. Scripts and bindings read this instead of keeping their own list.
    Optimizers,
    /// Prints the command catalog as JSON (`mantra.command-spec/v1alpha1`, issue #430): the
    /// global flags, then every subcommand (a group's leaves by two words) with its
    /// positionals and flags, their action, arity, defaults, accepted values, value type, help
    /// and the documents a path reads. `build` names the commit, the state of its tree and the
    /// features the binary was built with, and `surface` is a digest of the commands and
    /// arguments alone (`mantra --version --verbose` prints both). Read from the parser itself; the R package generates its
    /// functions from the same catalog, and an adapter can list MANTRA's commands from it.
    Commands,
    /// Credit for the published methods MANTRA implements (issue #427,
    /// `docs/references/README.md`): each method with the commands and flags that run it, how
    /// MANTRA's version departs from the works it credits, and the works with full citations.
    /// Only credits whose claim was checked in the work are shown. With no argument, every
    /// credited method; with a method (`saem`, `vpc`, `LaplaceContinuous`) or a reference key
    /// (`delyon1999`), that one.
    References {
        /// A method or a reference key; omitted, every credited method.
        query: Option<String>,
        /// `text` (the default), `json` (`mantra.references/v1alpha1`), `bibtex`, or `markdown`
        /// (the whole of `docs/references/README.md`, pending credits included; takes no query).
        #[arg(long, default_value = "text", value_parser = ["text", "json", "bibtex", "markdown"])]
        format: String,
    },
    /// Asks GitHub once whether a newer MANTRA release than this one is published, and prints
    /// the installed version, the newest one and its page. Offline, a timeout, a rate limit or
    /// no release are reported as such, with exit status 0. No other command checks.
    /// `MANTRA_UPDATE_URL` names another address to ask.
    UpdateCheck {
        /// `text` (the default) or `json` (`mantra.update-check/v1alpha1`).
        #[arg(long, default_value = "text", value_parser = ["text", "json"])]
        format: String,
    },
    /// Writes every registered JSON schema (the document catalog) to `--output-dir`, or with
    /// `--check` fails unless the files there equal what would be written.
    Schema {
        #[arg(long, default_value = "schemas")]
        output_dir: PathBuf,
        #[arg(long)]
        check: bool,
    },
    /// Opens the terminal workspace (issue #189): runs the `mantra-ui` executable found beside
    /// this binary, at `MANTRA_UI`, or on `PATH`, with the given arguments. Interactive only: a
    /// language binding never generates a function for it.
    Ui {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// The runs of this user that keep a status snapshot (issue #417, `docs/cli-output.md`):
    /// pid, command, elapsed time, phase and latest event, a run that ended or whose process is
    /// gone listed once and its snapshot removed. With PID, that run's snapshot; with
    /// `--follow`, again at each rewrite until it ends. Interactive: it reads this machine's
    /// runtime directory, so a language binding has no function for it.
    Status {
        /// The process id of one run.
        pid: Option<u32>,
        /// Print the snapshot again at each rewrite until the run ends.
        #[arg(long)]
        follow: bool,
        /// `human` (default) or `jsonl`: one `mantra.status-snapshot/v1alpha1` object per line.
        #[arg(long, value_enum, default_value = "human")]
        format: progress::ProgressFormat,
    },
    /// A modeling project (issue #274, `docs/project-contract.md`): immutable model revisions,
    /// shared data artifacts and views, analyses, attempts and run records in a local store,
    /// and the copyable step directory an external manager duplicates.
    Project {
        #[command(subcommand)]
        action: project_cli::ProjectCommand,
    },
    /// Authoring a model package from the command line (issue #59, `docs/model-authoring.md`):
    /// a new package from a template or from nothing, parameters, random effects, individual
    /// parameters with expressions written as text, the component, endpoints and renames, each
    /// edit rewriting the file (or `--output`) and reporting its diff and compile status;
    /// `show` prints the model as a reader sees it.
    Model {
        #[command(subcommand)]
        action: model_cli::ModelCommand,
    },
    /// Models as text (issue #503, `docs/model-text.md`): a `.mantra` document that says a whole
    /// model in readable rows, checked with each finding at its line, built into an ordinary model
    /// package, laid out, and written from a package.
    #[cfg(feature = "model-text")]
    Dsl {
        /// Lets the document's project run its own Lua modules, those its `mantra.lock` pins.
        /// Without it no file of a project runs, and a document that needs one says so.
        #[arg(long, global = true)]
        trust_project: bool,
        #[command(subcommand)]
        action: dsl_cli::DslCommand,
    },
    /// The full random-effects model workflow (issue #212, `docs/frem.md`): construct a FREM
    /// package from a base model and declared baseline covariates, report a fitted one's
    /// covariate subsets, and simulate it under a named experiment.
    Frem {
        #[command(subcommand)]
        action: frem_cli::FremCommand,
    },
    /// Likelihood-surface covariate identification (issue #318, `docs/postre.md`; the draw bank
    /// with stepwise, its full model and FREM are promoted, the other methods research):
    /// bank every subject's Laplace term at design points of a qualified base fit's population
    /// locations, with Omega and Sigma held, and check a bank from its file.
    Postre {
        #[command(subcommand)]
        action: postre_cli::PostreCommand,
    },
    /// Sparse-library proposals for empirical effect functions (issue #227,
    /// `docs/effect-discovery.md`; research): sample a fitted teacher's effect function into
    /// typed rows, propose compact expressions from a declared library by SINDy-style sparse
    /// symbolic regression, lower a proposal into a model package and refit it under the
    /// population objective. A proposal is evidence about a function, never a model or a
    /// population estimate.
    ProposeEffect {
        #[command(subcommand)]
        action: effect_discovery_cli::ProposeEffectCommand,
    },
    /// Aggregate contributions derived from an individual model (issue #207,
    /// `docs/aggregate-integration.md`; research): an arm's reported means scored by a
    /// central-limit Gaussian law whose moments are the individual model's, integrated over a
    /// declared population law of covariates and the model's random effects, with group-level
    /// effects integrated outside everything that shares them. The objective is
    /// `AggregateMomentGaussianNestedQuadrature`, an approximate marginal likelihood and never
    /// `LaplaceContinuous`.
    Aggregate {
        #[command(subcommand)]
        action: aggregate_cli::AggregateCommand,
    },
    /// Deterministic mechanistic calibration across a protocol's experiments (issue #329,
    /// `docs/qsp.md`): a model package with no random effect, a `mantra.qsp-protocol/v1alpha1`
    /// of experiments under named conditions, its measurements and a calibration request, each
    /// a separate artifact. Conditions are declared covariates, and each experiment's replicate
    /// is one subject. The objective is `DeterministicMechanisticLikelihood` or
    /// `WeightedResidualCost`, never a marginal population likelihood.
    Qsp {
        #[command(subcommand)]
        action: qsp_cli::QspCommand,
    },
    /// Physiologically based pharmacokinetic workflows (issue #342, `docs/pbpk.md`): a system,
    /// a model and its compounds compiled into an ordinary model package with a translation
    /// certificate, audited, run as virtual trials and populations over a protocol, calibrated
    /// under a named `mantra-qsp` objective, and evaluated against a credibility plan. Nothing
    /// here is a validated or qualified platform; every number carries its unit and basis.
    Pbpk {
        #[command(subcommand)]
        action: pbpk_cli::PbpkCommand,
    },
    /// Model reduction by manifold boundaries (issue #445, `docs/model-reduction.md`): the
    /// weakest direction of a deterministic model's design QoIs traced along the geodesic of the
    /// prediction-space metric to a candidate boundary, and a declared limit compiled into a
    /// smaller package, calibrated to the parent's anchor predictions and gated on held-out
    /// experiments. Random effects and population mixtures are refused by name.
    Reduce {
        #[command(subcommand)]
        action: reduce_cli::ReduceCommand,
    },
    /// Model Master File evidence assembly for a population PK/NLME model (issue #328,
    /// `docs/mmf.md`): criteria pinned before the results, evidence read from run bundles or
    /// project attempts, and a packet with a draft model analysis report that verifies offline.
    /// It records evidence and gaps, and no regulatory decision.
    Mmf {
        #[command(subcommand)]
        action: mmf_cli::MmfCommand,
    },
    /// Model exchange with the systems biology formats (issue #329, slice 3,
    /// `docs/exchange.md`): `sbml-import` reads the SBML Core subset into a model package with a
    /// translation certificate; every construct outside the subset is refused by name.
    Exchange {
        #[command(subcommand)]
        action: exchange_cli::ExchangeCommand,
    },
    /// Calibrated discrimination of one prespecified pair of rival models (issue #238,
    /// `docs/model-discrimination.md`; research): a declared statistic of the two models' fits, a
    /// rule returning `prefer_a`, `prefer_b` or `indeterminate`, and the rule's operating
    /// characteristics under declared generators and designs by full simulation and refitting.
    /// The result says what the declared procedure returned under a named statistic, threshold,
    /// design and scenario, never that a model is true.
    Discriminate {
        #[command(subcommand)]
        action: discriminate_cli::DiscriminateCommand,
    },
    /// Population priors (issue #202, `docs/population-priors.md`): check a prior against a
    /// model, simulate what it implies for the data, and make one from an earlier fit. A fit reads
    /// one with `mantra fit --population-prior`.
    Prior {
        #[command(subcommand)]
        action: prior_cli::PriorCommand,
    },
    /// Registered JSON contracts (issue #384, `docs/document-authoring.md`): list them, explain a
    /// contract's fields, show and check a document layer by layer, and build one as a typed draft
    /// with no JSON written by hand. Saving a document never runs the command that reads it.
    Document {
        #[command(subcommand)]
        action: document_cli::DocumentCommand,
    },
    /// Plots (issue #87, `docs/plotting.md`): build a `mantra.plot-spec/v1alpha2` figure from a
    /// run artifact, check or migrate one, and draw one as SVG or PNG under a theme.
    Plot {
        #[command(subcommand)]
        action: plot_cli::PlotCommand,
    },
    /// Detached local jobs (issue #189, `docs/job-contract.md`): submit a `mantra` command as a
    /// job that outlives the terminal or session that submitted it, list, report, reattach to,
    /// cancel and reconcile jobs under a jobs root.
    Job {
        #[command(subcommand)]
        action: jobs_cli::JobCommand,
    },
    /// Execution sites (issue #189, Stage 4, `docs/remote-execution.md`): check that a site an
    /// execution profile describes can run a job (`job submit --profile` submits one there).
    Site {
        #[command(subcommand)]
        action: jobs_cli::SiteCommand,
    },
    /// The job supervisor (`docs/job-contract.md` section 3): started detached by a submitter,
    /// runs the job's command with the live feed injected, writes the supervisor and exit
    /// records, and registers a project job's attempt. Not a user command.
    #[command(hide = true)]
    SuperviseJob {
        #[arg(long)]
        job_dir: PathBuf,
    },
}

/// The execution choices a phase shows at `--verbosity verbose` (issue #76).
fn progress_settings<const N: usize>(
    settings: [(&str, String); N],
) -> std::collections::BTreeMap<String, String> {
    settings
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect()
}

fn parse_information_kind(value: &str) -> Result<information::InformationKind> {
    serde_json::from_value(json!(value))
        .with_context(|| format!("unknown information kind '{value}'"))
}

/// Why an information command failed. Where the kind asked for has no meaning for the model, the
/// kinds that have one are named, and none of them is run in its place: each is a different quantity
/// (issue #512). A numerical failure or invalid input is reported as it is.
fn information_refusal(
    error: types::MantraError,
    plan: &model::ExecutableModelPlan,
    population: &data::SegmentedPopulation,
) -> anyhow::Error {
    if !matches!(error, types::MantraError::Unsupported(_)) {
        return anyhow::Error::msg(error);
    }
    let kinds: Vec<String> = information::served_kinds(plan, population)
        .into_iter()
        .map(|kind| {
            let name = information::kind_label(kind);
            match kind {
                information::InformationKind::MonteCarloExpectedFim => {
                    format!("{name} (with --samples and --seed)")
                }
                information::InformationKind::CompleteDataLouis => {
                    format!("{name} (with --louis-request)")
                }
                _ => name,
            }
        })
        .collect();
    if kinds.is_empty() {
        return anyhow::anyhow!("{error}; no --kind of this command serves this model");
    }
    anyhow::anyhow!(
        "{error}; the --kind values that serve this model, each a different quantity, are {}",
        kinds.join(", ")
    )
}

/// The events the model's own rules generated at the random effects `kind` is evaluated at, or
/// `None` for a model without rules. An information lists no modes, so they are found again here.
fn information_events(
    kind: information::InformationKind,
    plan: &model::ExecutableModelPlan,
    population: &data::SegmentedPopulation,
    policy: &model::RuntimePolicy,
) -> Result<Option<engine::model_events::ModelEventSummary>> {
    use information::EvaluationPoint as At;
    if plan.model_events.is_empty() {
        return Ok(None);
    }
    let at = kind.evaluated_at();
    let single_level = plan.occasion_block.is_none() && plan.group_chain.is_empty();
    let modes = if at == At::ConditionalMode && single_level {
        let evaluation =
            engine::evaluate_population(plan, population, policy).map_err(anyhow::Error::msg)?;
        modes_by_class(&serde_json::to_value(&evaluation.subjects)?)
    } else {
        Default::default()
    };
    let random_effects = match at {
        At::ConditionalMode if modes.is_empty() => {
            "zero; the information is taken at each block's joint conditional mode"
        }
        At::ConditionalMode => "each subject's conditional mode, where the information is taken",
        At::Zero => "zero, where the information is taken",
        At::Draws => {
            "zero; each draw the information averages over has effects, and so events, of its own"
        }
    };
    let trace = engine::model_events::trace_population_by_class(plan, population, &|id, class| {
        mode_in(&modes, id, class)
    })
    .map_err(anyhow::Error::msg)?;
    Ok(Some(trace.summary(
        "the package's values",
        random_effects,
        None,
    )))
}

/// The conditional modes a list of evaluated subjects holds: a subject's own, and where it is of a
/// population mixture its one in each class (issue #512).
type ModesByClass = std::collections::BTreeMap<(String, Option<String>), Vec<f64>>;

fn modes_by_class(subjects: &Value) -> ModesByClass {
    let eta = |entry: &Value| -> Option<Vec<f64>> {
        let eta = entry.get("eta")?.as_array()?;
        Some(eta.iter().filter_map(Value::as_f64).collect())
    };
    let mut modes = ModesByClass::new();
    for subject in subjects.as_array().into_iter().flatten() {
        let Some(id) = subject.get("subject").and_then(Value::as_str) else {
            continue;
        };
        if let Some(eta) = eta(subject) {
            modes.insert((id.into(), None), eta);
        }
        let classes = subject
            .pointer("/mixture/classes")
            .and_then(Value::as_array);
        for class in classes.into_iter().flatten() {
            if let (Some(name), Some(eta)) = (
                class.get("class").and_then(Value::as_str),
                class.get("evaluation").and_then(&eta),
            ) {
                modes.insert((id.into(), Some(name.into())), eta);
            }
        }
    }
    modes
}

fn mode_in(modes: &ModesByClass, subject: &str, class: Option<&str>) -> Option<Vec<f64>> {
    modes
        .get(&(subject.to_string(), class.map(str::to_string)))
        .cloned()
}

fn parameter_uncertainty_request(
    path: Option<&Path>,
    draw_count: Option<usize>,
    enable_d_ofv: bool,
) -> Result<fit::ParameterUncertaintyRequest> {
    let mut request: fit::ParameterUncertaintyRequest =
        path.map(read_json).transpose()?.unwrap_or_default();
    if let Some(count) = draw_count {
        let draws = request.draws.get_or_insert_with(Default::default);
        draws.count = count;
    }
    if enable_d_ofv {
        request.draws.get_or_insert_with(Default::default);
        request.d_ofv.get_or_insert_with(Default::default);
    }
    request.validate().map_err(anyhow::Error::msg)?;
    Ok(request)
}

fn load_held_parameter_request(path: &Path) -> Result<model::held::HeldParameterRequest> {
    let request: model::held::HeldParameterRequest = read_json(path)?;
    request.validate().map_err(anyhow::Error::msg)?;
    Ok(request)
}

/// `--inner-treatment` and `--inexact-inner-max-iterations` as the occasion fitter reads them
/// (issue #185); `None` where neither is given.
fn occasion_inner_treatment(
    name: Option<&str>,
    cap: Option<usize>,
) -> Result<Option<fit::occasion_fit::OccasionInnerTreatment>> {
    use fit::occasion_fit::OccasionInnerTreatment as Inner;
    Ok(match (name, cap) {
        (Some("inexact-inner"), cap) => Some(Inner::InexactInner {
            max_inner_iterations: cap.unwrap_or(1),
        }),
        (_, Some(_)) => anyhow::bail!(
            "--inexact-inner-max-iterations caps the mode search of --inner-treatment \
             inexact-inner and is refused without it (issue #185)"
        ),
        (Some("cold-start"), None) => Some(Inner::ColdStart),
        (Some("warm-start"), None) => Some(Inner::WarmStart),
        (Some(_), None) => Some(Inner::WarmStartWithPredictor),
        (None, None) => None,
    })
}

/// What `mantra fit` hands the fit of an occasion- or group-level plan (issue #185).
struct StructuredFit<'a> {
    source: &'a Path,
    events: &'a Path,
    package: &'a model::ModelPackage,
    population: &'a data::SegmentedPopulation,
    plan: &'a model::ExecutableModelPlan,
    policy: &'a model::RuntimePolicy,
    resolved: fit::AnyFitConfig,
    threads: Option<usize>,
    uncertainty: Option<fit::AnyUncertaintyRequest>,
    population_prior: Option<&'a [u8]>,
    /// A population search's request as given (issue #314).
    search_request: Option<&'a [u8]>,
    /// A penalized fit's request as given (issue #368).
    group_lasso_request: Option<&'a [u8]>,
    output: Option<&'a Path>,
    bundle: Option<&'a Path>,
    overwrite: bool,
}

/// The model and events an evaluation or fit ran on, and its endpoints' fingerprints (issue
/// #225), for stamping its objective decomposition.
fn decomposition_stamp(
    package: &model::ModelPackage,
    events: &Path,
    plan: &model::ExecutableModelPlan,
    population: &data::SegmentedPopulation,
) -> Result<(
    engine::EvaluationSource,
    Vec<engine::objective_decomposition::EndpointFingerprint>,
)> {
    let source = engine::EvaluationSource {
        model_hash: package.semantic_hash().map_err(anyhow::Error::msg)?,
        event_fingerprint: data::semantic_fingerprint(&load_events(events)?.document)
            .map_err(anyhow::Error::msg)?,
    };
    let fingerprints = engine::objective_decomposition::endpoint_fingerprints(plan, population)
        .map_err(anyhow::Error::msg)?;
    Ok((source, fingerprints))
}

/// Fits an occasion- or group-level plan with its structure's fitter, stepped by the optimizer
/// the structure lists (issues #185, #314), estimates its uncertainty with its structure's
/// provider and writes the result and its bundle: one site for what the removed `fit-occasion`,
/// `fit-group` and `fit-group-occasion` commands each wrote.
fn fit_structured(ctx: &Ctx<'_>, run: StructuredFit<'_>) -> Result<()> {
    let structure = run.resolved.latent_structure();
    let _phase = ctx.progress.phase_with(
        "fit",
        None,
        progress_settings([
            ("optimizer", run.resolved.optimizer().name().to_string()),
            ("latent_structure", structure.name().to_string()),
            (
                "threads",
                run.threads
                    .map_or_else(|| "default".to_string(), |n| n.to_string()),
            ),
            (
                "max_iterations",
                run.resolved.fit_config().max_iterations.to_string(),
            ),
        ]),
    );
    let mut result = fit::fit_resolved(run.plan, run.population, run.policy, &run.resolved)
        .map_err(anyhow::Error::msg)?;
    let (stamp_source, fingerprints) =
        decomposition_stamp(run.package, run.events, run.plan, run.population)?;
    if let Some(d) = result.objective_decomposition_mut() {
        d.stamp(stamp_source, &fingerprints);
    }
    ctx.warn_conditional_hessian_audit(result.conditional_hessian_audit());
    if let fit::AnyFitResult::Occasion(occasion) = &result {
        ctx.progress.failures(
            "failed_subjects",
            occasion.occasion_population_evaluation.failed_subjects,
        );
    }
    if let Some(request) = &run.uncertainty {
        let _phase = ctx.progress.phase("uncertainty");
        let unavailable = fit::record_uncertainty_for(
            run.package,
            &mut result,
            run.population,
            run.policy,
            request,
        );
        ctx.warn_uncertainty_unavailable(unavailable.as_deref());
    }
    if let Some(bundle_dir) = run.bundle {
        let model_bytes = fs::read(run.source)
            .with_context(|| format!("read model package from {}", run.source.display()))?;
        let events_bytes = fs::read(run.events)
            .with_context(|| format!("read events from {}", run.events.display()))?;
        let policy_bytes =
            serde_json::to_vec_pretty(run.policy).context("serialize runtime policy")?;
        let status = if result.converged() && result.uncertainty_qualified() {
            bundle::RunBundleStatus::Success
        } else {
            bundle::RunBundleStatus::Partial
        };
        let bundle_id = bundle::new_bundle_id();
        let mut builder = bundle::RunBundleBuilder::new(
            bundle_id,
            "fit",
            status,
            ctx.frontend.environment(),
            model_bytes,
            events_bytes,
            policy_bytes,
        )
        .with_artifact(
            "estimates",
            "estimates.json",
            bundle::FIT_ESTIMATES_KIND,
            serde_json::to_vec_pretty(&result).context("serialize estimates")?,
        )
        .with_artifact(
            "configuration",
            "configuration.json",
            "fit_configuration",
            run.resolved
                .configuration_pretty()
                .map_err(anyhow::Error::msg)?,
        );
        // Each structure's own evaluation of its latent blocks, and its counts: blocks whose mode
        // search did not converge, and subjects that failed; an uncertainty step that ended in a
        // named error is one more of each (issue #323).
        let unavailable = usize::from(result.uncertainty_unavailable().is_some());
        builder = match &result {
            fit::AnyFitResult::Occasion(r) => builder
                .with_artifact(
                    "occasion-population-evaluation",
                    "occasion-population-evaluation.json",
                    "occasion_population_evaluation",
                    serde_json::to_vec_pretty(&r.occasion_population_evaluation)
                        .context("serialize occasion population evaluation")?,
                )
                .with_counts(
                    r.non_converged_subjects + unavailable,
                    r.occasion_population_evaluation.failed_subjects + unavailable,
                ),
            fit::AnyFitResult::Group(r) => builder
                .with_artifact(
                    "group-closures",
                    "group-closures.json",
                    "group_laplace_closures",
                    serde_json::to_vec_pretty(&r.group_closures)
                        .context("serialize group closures")?,
                )
                .with_counts(
                    r.group_closures.iter().filter(|c| !c.converged).count() + unavailable,
                    unavailable,
                ),
            fit::AnyFitResult::GroupChain(r) => builder
                .with_artifact(
                    "group-chain-closures",
                    "group-chain-closures.json",
                    "group_chain_laplace_closures",
                    serde_json::to_vec_pretty(&r.unit_closures)
                        .context("serialize group-chain closures")?,
                )
                .with_counts(
                    r.unit_closures.iter().filter(|c| !c.converged).count() + unavailable,
                    unavailable,
                ),
            fit::AnyFitResult::GroupOccasion(r) => builder
                .with_artifact(
                    "group-occasion-closures",
                    "group-occasion-closures.json",
                    "group_occasion_laplace_closures",
                    serde_json::to_vec_pretty(&r.group_closures)
                        .context("serialize group-occasion closures")?,
                )
                .with_counts(
                    r.group_closures.iter().filter(|c| !c.converged).count() + unavailable,
                    unavailable,
                ),
            fit::AnyFitResult::SegmentedOccasion(r) => builder
                .with_artifact(
                    "segmentation-report",
                    "segmentation-report.json",
                    "segmentation_report",
                    serde_json::to_vec_pretty(&r.report)
                        .context("serialize segmentation report")?,
                )
                .with_counts(
                    r.report
                        .subjects
                        .iter()
                        .map(|s| s.unconverged.len())
                        .sum::<usize>()
                        + unavailable,
                    unavailable,
                ),
            fit::AnyFitResult::SingleLevel(_) => {
                unreachable!("a single-level plan is fitted by the catalogued optimizer")
            }
        };
        if let Some(held) = result.held() {
            builder = builder.with_artifact(
                "held-request",
                "held-request.json",
                "held_parameter_request",
                serde_json::to_vec_pretty(held)?,
            );
        }
        if let Some(bytes) = run.population_prior {
            builder = builder.with_artifact(
                "population-prior",
                "population-prior.json",
                "population_prior",
                bytes.to_vec(),
            );
        }
        if let (Some(bytes), Some(_)) = (run.group_lasso_request, result.group_lasso()) {
            builder = builder.with_artifact(
                "group-lasso-request",
                "group-lasso-request.json",
                "group_lasso_request",
                bytes.to_vec(),
            );
        }
        // A population search (issue #314): its request as given, and every candidate it
        // evaluated, as a single-level search's bundle carries them.
        if let (Some(bytes), Some(report)) = (run.search_request, result.global_search()) {
            builder = builder
                .with_artifact(
                    "search-request",
                    "search-request.json",
                    "global_search_request",
                    bytes.to_vec(),
                )
                .with_artifact(
                    "search-archive",
                    &report.archive.filename,
                    "global_search_archive",
                    report
                        .archive_ndjson()
                        .map_err(anyhow::Error::msg)?
                        .into_bytes(),
                );
        }
        if let fit::AnyFitResult::Occasion(r) = &result {
            if let Some(diagnostics) = &r.diagnostics {
                builder = builder.with_artifact(
                    "diagnostics",
                    "diagnostics.json",
                    "population_diagnostics",
                    serde_json::to_vec_pretty(diagnostics).context("serialize diagnostics")?,
                );
            }
        }
        // The request is recorded where it was attempted, its report where there is one (an
        // unavailable one is named in the estimates, issue #323).
        if let Some(request) = &run.uncertainty {
            builder = builder.with_artifact(
                "uncertainty-request",
                "uncertainty-request.json",
                request.request_kind(),
                request.to_pretty().map_err(anyhow::Error::msg)?,
            );
            if let Some(report) = result.uncertainty_pretty().map_err(anyhow::Error::msg)? {
                builder = builder.with_artifact(
                    "parameter-uncertainty",
                    "parameter-uncertainty.json",
                    request.report_kind(),
                    report,
                );
            }
        }
        let manifest = ctx.write_bundle(builder, bundle_dir, run.overwrite)?;
        if run.output.is_none() {
            ctx.frontend
                .stdout(&serde_json::to_string_pretty(&manifest)?);
        }
    }
    if run.output.is_some() || run.bundle.is_none() {
        ctx.write_json(&result, run.output)?;
    }
    Ok(())
}

fn parse_unidentifiable_eta_policy(value: &str) -> Result<model::UnidentifiableEtaPolicy> {
    match value {
        "ignore" => Ok(model::UnidentifiableEtaPolicy::Ignore),
        "shrink-to-prior-mean" => Ok(model::UnidentifiableEtaPolicy::ShrinkToPriorMean),
        "strict-error" => Ok(model::UnidentifiableEtaPolicy::StrictError),
        _ => Err(anyhow::anyhow!(
            "unknown unidentifiable-eta-policy '{value}'"
        )),
    }
}

/// One bundle artifact `simulate`'s `--parameter-uncertainty-report` branch attaches, deferred
/// until after the eta-only/occasion-aware split so both sides share one bundle-writing block
/// (issue #184).
struct SimulateBundleArtifact {
    name: &'static str,
    path: &'static str,
    kind: &'static str,
    bytes: Vec<u8>,
}

/// Resolves every seed of a search request that names a project attempt (issue #306): the
/// attempt's recorded estimates, checked against the SHA-256 the seed declares, in the searched
/// chart coordinates of the model being fitted. A seed that also gives values is refused: its
/// values are the attempt's.
fn resolve_attempt_seeds(
    request: &mut fit::global_search::GlobalSearchRequest,
    project_root: Option<&Path>,
    package: &model::ModelPackage,
    population: &data::SegmentedPopulation,
) -> Result<()> {
    use fit::global_search::{SearchAlgorithm, SeedProvenance};
    let targets: Vec<model::CoordinateTarget> = request
        .coordinates
        .iter()
        .map(|coordinate| coordinate.target.clone())
        .collect();
    let injections = match &mut request.algorithm {
        SearchAlgorithm::Gage(spec) => &mut spec.engineering.seeded_injection,
        SearchAlgorithm::CmaEs(spec) => &mut spec.injection.seeded,
        // A multistart declares no seeds: its starts are the package start and Sobol' points.
        SearchAlgorithm::Multistart(_) => return Ok(()),
        // Nor does eSS (issue #418): its points are Sobol' points, children and local solutions.
        SearchAlgorithm::Ess(_) => return Ok(()),
    };
    for injection in injections.iter_mut() {
        let SeedProvenance::Attempt { attempt, sha256 } = &injection.seed.provenance else {
            continue;
        };
        anyhow::ensure!(
            injection.seed.values.is_empty(),
            "the seed from attempt {attempt} gives values of its own; an attempt's seed takes \
             them from its recorded estimates"
        );
        let root = project_root.with_context(|| {
            format!("the seed from attempt {attempt} needs --search-project, the project it is in")
        })?;
        let store = project::Store::open(root).map_err(anyhow::Error::msg)?;
        let (fitted, digest) =
            project::fit_estimates_of(&store, attempt).map_err(anyhow::Error::msg)?;
        let declared = sha256.strip_prefix("sha256:").unwrap_or(sha256);
        anyhow::ensure!(
            declared == digest,
            "the seed from attempt {attempt} declares estimates {declared}, but the attempt \
             recorded {digest}"
        );
        let seeded = fitted::with_fitted_model(package, &fitted.model);
        let plan = seeded.compile().map_err(anyhow::Error::msg)?;
        injection.seed.values = fit::global_search::seed_values_at(&plan, population, &targets)
            .map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

/// The polish fits of a population search that failed outright (issue #306): each a failure of
/// the run, kept in its report.
fn polish_failures(result: &fit::FitResult) -> usize {
    result
        .global_search
        .as_deref()
        .and_then(|report| report.polish.as_ref())
        .map_or(0, |polish| {
            polish
                .fits
                .iter()
                .filter(|fit| fit.failure.is_some())
                .count()
        })
}

/// A marginal fit result from `path`: a `fit_estimates` document, or a stage result whose payload
/// is one. A first-order law's result is refused by name: it estimates that law, not a marginal
/// objective, so it has nothing a reader of a marginal fit reads (issues #305, #222).
pub(crate) fn read_fit_result(path: &Path) -> Result<fit::FitResult> {
    match read_any_fit_result(path)? {
        fit::AnyFitResult::SingleLevel(fit) => Ok(*fit),
        other => anyhow::bail!(
            "{} is the fit of {} plans; this command reads the fit of a single-level plan \
             (issue #185)",
            path.display(),
            other.latent_structure().name()
        ),
    }
}

/// A fit result from `path` of any latent structure (issue #185), read by its `latent_structure`
/// tag: a `fit_estimates` document, or a stage result whose payload is a marginal fit. Any other
/// stage is refused under its own objective's name, in the words every reader of a marginal fit
/// uses (`fit::stage::NotAMarginalFit`, issue #339).
pub(crate) fn read_any_fit_result(path: &Path) -> Result<fit::AnyFitResult> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    fit::stage::FitDocument::from_json(&bytes)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("parse {}", path.display()))?
        .into_marginal_fit()
        .map_err(|refused| anyhow::anyhow!(refused.describe(&path.display().to_string())))
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

fn write_json_file<T: Serialize>(value: &T, path: &Path) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, &bytes)?;
    fs::rename(temporary, path)?;
    Ok(())
}

/// Where an ADPPK import writes.
struct AdppkOutputs<'a> {
    events: Option<&'a Path>,
    report: Option<&'a Path>,
    provenance: Option<&'a Path>,
    resolved_binding: Option<&'a Path>,
    normalized: Option<&'a Path>,
}

/// `bind-data --adppk-request` (issue #428). The two reports are written whatever the outcome; the
/// events, the resolved profile and the normalized table only for an import that succeeded.
fn bind_adppk(
    ctx: &Ctx<'_>,
    source: &[u8],
    request: &Path,
    unit_definitions: Option<&Path>,
    outputs: AdppkOutputs<'_>,
) -> Result<()> {
    let request = fs::read(request).with_context(|| format!("read {}", request.display()))?;
    let definitions = unit_definitions
        .map(read_json::<types::unit_definitions::UnitDefinitions>)
        .transpose()?;
    let outcome = data::adppk::import_request_bytes(&request, source, definitions.as_ref());
    if let Some(path) = outputs.report {
        ctx.write_json(&outcome.binding_report, Some(path))?;
    }
    if let Some(path) = outputs.provenance {
        ctx.write_json(&outcome.report, Some(path))?;
    }
    let (Some(document), Some(profile), Some(normalized)) = (
        &outcome.document,
        &outcome.resolved_profile,
        &outcome.normalized,
    ) else {
        let refusals = &outcome.report.refusals;
        let lines: Vec<String> = refusals
            .iter()
            .take(10)
            .map(|refusal| {
                let row = refusal
                    .row
                    .map_or(String::new(), |row| format!("data row {row}: "));
                format!("  {row}{} [{}]", refusal.message, refusal.rule.id())
            })
            .collect();
        let more = match refusals.len().saturating_sub(lines.len()) {
            0 => String::new(),
            more => format!("\n  and {more} more, in --provenance-output"),
        };
        anyhow::bail!(
            "ADPPK import refused ({}):\n{}{more}",
            refusals.len(),
            lines.join("\n")
        );
    };
    if let Some(path) = outputs.resolved_binding {
        ctx.write_json(profile, Some(path))?;
    }
    if let Some(path) = outputs.normalized {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, normalized).with_context(|| format!("write {}", path.display()))?;
        ctx.progress.artifact(path);
    }
    ctx.write_json(document, outputs.events)
}

/// `generate-events` (issue #470).
fn generate_events(
    ctx: &Ctx<'_>,
    request: &Path,
    model: Option<&Path>,
    resample_from: Option<&Path>,
    output: Option<&Path>,
    report_output: Option<&Path>,
) -> Result<()> {
    use engine::virtual_population::{generate_events, CheckedModel, VirtualPopulationRequest};
    let request: VirtualPopulationRequest = read_json(request)?;
    let model = model
        .map(|path| -> Result<_> {
            let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
            let package = model::load_model_package(&bytes)
                .map_err(anyhow::Error::msg)?
                .package;
            let checked = CheckedModel {
                id: package.scientific_model.id.0.clone(),
                semantic_hash: package.semantic_hash().map_err(anyhow::Error::msg)?,
            };
            Ok((package.compile().map_err(anyhow::Error::msg)?, checked))
        })
        .transpose()?;
    let source = resample_from.map(load_events).transpose()?;
    let made = generate_events(
        &request,
        model
            .as_ref()
            .map(|(plan, checked)| (plan, checked.clone())),
        source.as_ref().map(|loaded| &loaded.document),
    )
    .map_err(anyhow::Error::msg)?;
    if let Some(path) = report_output {
        ctx.write_json(&made.report, Some(path))?;
    }
    ctx.write_json(&made.events, output)
}

fn load_events(path: &Path) -> Result<data::EventLoadResult> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    data::load_event_document(&bytes).map_err(anyhow::Error::msg)
}

/// What a first-order result records in place of its uncertainty under the flag (issue #475).
const NO_UNCERTAINTY_REASON: &str = "the run asked for no parameter uncertainty (--no-uncertainty)";

/// The `--population-objective` values a population evaluation takes (issue #305): the
/// evaluable objectives of the one catalog (issue #339).
const POPULATION_OBJECTIVES: [&str; 4] = fit::PopulationObjectiveChoice::EVALUABLE_FLAGS;
const PRIOR_MOMENT_GAUSSIAN_OBJECTIVE_FLAG: &str =
    fit::PopulationObjectiveChoice::PriorMomentGaussianContinuous.flag();
const FIRST_ORDER_GAUSSIAN_OBJECTIVE_FLAG: &str =
    fit::PopulationObjectiveChoice::FirstOrderGaussianContinuous.flag();
const FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE_FLAG: &str =
    fit::PopulationObjectiveChoice::FirstOrderConditionalGaussianContinuous.flag();
/// The Gaussian law of the records a `--population-objective` value names (issue #222), `None`
/// for any other; `nodes` is `--prior-moment-nodes`, which only the prior-moment law takes.
fn gaussian_law_of(
    objective: &str,
    nodes: Option<u8>,
) -> Result<Option<information::first_order_gaussian::GaussianLaw>> {
    use information::first_order_gaussian::GaussianLaw;
    use information::linearization::LinearizationPoint;
    let law = match objective {
        FIRST_ORDER_GAUSSIAN_OBJECTIVE_FLAG => GaussianLaw::Linearized(LinearizationPoint::Zero),
        FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE_FLAG => {
            GaussianLaw::Linearized(LinearizationPoint::ConditionalMode)
        }
        PRIOR_MOMENT_GAUSSIAN_OBJECTIVE_FLAG => {
            return Ok(Some(GaussianLaw::PriorMoment(
                information::prior_moment_gaussian::PriorMomentRule::new(nodes.unwrap_or(3))
                    .map_err(anyhow::Error::msg)?,
            )));
        }
        _ => {
            anyhow::ensure!(
                nodes.is_none(),
                "--prior-moment-nodes applies only to --population-objective \
                 {PRIOR_MOMENT_GAUSSIAN_OBJECTIVE_FLAG}"
            );
            return Ok(None);
        }
    };
    anyhow::ensure!(
        nodes.is_none(),
        "--prior-moment-nodes applies only to --population-objective \
         {PRIOR_MOMENT_GAUSSIAN_OBJECTIVE_FLAG}"
    );
    Ok(Some(law))
}
/// The `fit --population-objective` values: every objective of the one catalog (issue #339),
/// the stages included.
const FIT_POPULATION_OBJECTIVES: [&str; 11] = fit::PopulationObjectiveChoice::FLAGS;

/// The population objective `--population-objective` and `--first-order-information` declare.
fn population_objective_of(
    objective: &str,
    information: Option<&str>,
    nodes: Option<u8>,
) -> Result<fit::PopulationObjective> {
    let choice = fit::PopulationObjectiveChoice::from_flag(objective)
        .ok_or_else(|| anyhow::anyhow!("unknown --population-objective {objective}"))?;
    if let Some(law) = gaussian_law_of(objective, nodes)? {
        return Ok(fit::PopulationObjective::of_law(
            law,
            first_order_information_variant(information),
        ));
    }
    anyhow::ensure!(
        information.is_none(),
        "--first-order-information applies only to --population-objective \
         {FIRST_ORDER_GAUSSIAN_OBJECTIVE_FLAG} or \
         {FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE_FLAG}"
    );
    choice.settingless().ok_or_else(|| {
        anyhow::anyhow!("--population-objective {objective} declares a Gaussian law of the records")
    })
}

/// The flags of `mantra fit` that set its optimizer and fit configuration, every request
/// document aside (a search, Fisher-Rao, iterative two-stage or population-prior request, each
/// read from its file by the command). One construction serves the command and the stage request
/// a tuning sweep writes from a base analysis's flags (issue #176), so the two never set a field
/// differently.
#[derive(Debug)]
pub(crate) struct FitFlags<'a> {
    max_iterations: usize,
    optimizer: &'a str,
    population_objective: &'a str,
    first_order_information: Option<&'a str>,
    prior_moment_nodes: Option<&'a str>,
    fixed_effect_metric: &'a str,
    latent_coordinates: &'a str,
    stopping: &'a StoppingArgs,
    audit: &'a ConditionalHessianAuditArgs,
    marginal: &'a MarginalApproximationArgs,
    saddle: &'a SaddleAuditArgs,
    inner_treatment: Option<&'a str>,
    inexact_inner_max_iterations: Option<usize>,
    occasion_metric: Option<&'a str>,
    logdet_finite_difference_step: Option<f64>,
    occasion_logdet: Option<&'a str>,
}

impl<'a> FitFlags<'a> {
    /// The flags of a parsed `fit` command line; `None` for any other command.
    pub(crate) fn of(command: &'a Command) -> Option<Self> {
        let Command::Fit { args, .. } = command else {
            return None;
        };
        Some(Self::of_args(args))
    }

    /// The same flags of a parsed argument group.
    pub(crate) fn of_args(args: &'a FitArgs) -> Self {
        Self {
            max_iterations: args.max_iterations,
            optimizer: &args.optimizer,
            population_objective: &args.population_objective,
            first_order_information: args.first_order_information.as_deref(),
            prior_moment_nodes: args.prior_moment_nodes.as_deref(),
            fixed_effect_metric: &args.fixed_effect_metric,
            latent_coordinates: &args.latent_coordinates,
            stopping: &args.stopping,
            audit: &args.audit,
            marginal: &args.marginal,
            saddle: &args.saddle,
            inner_treatment: args.inner_treatment.as_deref(),
            inexact_inner_max_iterations: args.inexact_inner_max_iterations,
            occasion_metric: args.occasion_metric.as_deref(),
            logdet_finite_difference_step: args.logdet_finite_difference_step,
            occasion_logdet: args.occasion_logdet.as_deref(),
        }
    }

    /// Whether every flag is at its default, so a stage request may set the configuration
    /// instead (`fit --stage-request` refuses a flag that sets any part of it).
    pub(crate) fn is_default(&self) -> Result<bool> {
        Ok(
            self.max_iterations == fit::FitConfig::default().max_iterations
                && self.optimizer == fit::OptimizerKind::default_kind().name()
                && self.population_objective == "marginal-integral"
                && self.first_order_information.is_none()
                && self.prior_moment_nodes.is_none()
                && self.fixed_effect_metric == "auto"
                && self.latent_coordinates == "centered"
                && self.audit.conditional_hessian_flag_below.is_none()
                && self.audit.covariance_pivot_floor.is_none()
                && !self.audit.allow_fewer_subjects_than_omega_coordinates
                && self.marginal.agq_nodes.is_none()
                && self.marginal.agq_grid_factor.is_none()
                && self.marginal.agq_anchor.is_none()
                && !self.marginal.expected_curvature
                && self.stopping.policy()?.is_default()
                && self.saddle.request()?.is_default()
                && self.inner_treatment.is_none()
                && self.inexact_inner_max_iterations.is_none()
                && self.occasion_metric.is_none()
                && self.logdet_finite_difference_step.is_none()
                && self.occasion_logdet.is_none(),
        )
    }

    /// The configuration, optimizer and structured-fit settings the flags set; the fields a
    /// request document sets are left at their defaults.
    pub(crate) fn resolve(
        &self,
    ) -> Result<(
        fit::FitConfig,
        fit::OptimizerKind,
        fit::LatentStructureSettings,
    )> {
        let population_objective = population_objective_of(
            self.population_objective,
            self.first_order_information,
            self.prior_moment_nodes
                .map(|n| n.parse().expect("parsed by clap")),
        )?;
        let config = fit::FitConfig {
            max_iterations: self.max_iterations,
            fixed_effect_metric: self
                .fixed_effect_metric
                .parse()
                .map_err(anyhow::Error::msg)?,
            latent_coordinates: self
                .latent_coordinates
                .parse()
                .map_err(anyhow::Error::msg)?,
            stopping: self.stopping.policy()?,
            conditional_hessian_flag_below: self.audit.conditional_hessian_flag_below,
            covariance_pivot_floor: self.audit.covariance_pivot_floor,
            allow_fewer_subjects_than_omega_coordinates: self
                .audit
                .allow_fewer_subjects_than_omega_coordinates,
            marginal_approximation: self.marginal.approximation()?,
            saddle_audit: self.saddle.request()?,
            population_objective,
            ..fit::FitConfig::default()
        };
        let optimizer = self
            .optimizer
            .parse::<fit::OptimizerKind>()
            .map_err(anyhow::Error::msg)?;
        let latent = fit::LatentStructureSettings {
            occasion_inner: occasion_inner_treatment(
                self.inner_treatment,
                self.inexact_inner_max_iterations,
            )?,
            occasion_metric: self.occasion_metric.map(|name| match name {
                "dense" => fit::occasion_fit::OccasionMetricDensity::Dense,
                _ => fit::occasion_fit::OccasionMetricDensity::BlockDiagonal,
            }),
            logdet_step: self.logdet_finite_difference_step,
            occasion_logdet: self.occasion_logdet.map(|name| match name {
                "exact" => fit::OccasionLogdet::Exact,
                _ => fit::OccasionLogdet::LinearizedFiniteDifference,
            }),
        };
        Ok((config, optimizer, latent))
    }
}

/// `--first-order-information`, `full` when absent.
fn first_order_information_variant(
    value: Option<&str>,
) -> information::FirstOrderInformationVariant {
    match value {
        Some("block-diagonal") => information::FirstOrderInformationVariant::BlockDiagonal,
        _ => information::FirstOrderInformationVariant::Full,
    }
}

fn contract_schema<T: JsonSchema>(id: &str, title: &str) -> Result<Value> {
    let mut schema = serde_json::to_value(schemars::schema_for!(T))?;
    let object = schema
        .as_object_mut()
        .context("generated schema root was not an object")?;
    object.insert(
        "$schema".into(),
        Value::String("https://json-schema.org/draft/2020-12/schema".into()),
    );
    object.insert("$id".into(), Value::String(id.into()));
    object.insert("title".into(), Value::String(title.into()));
    if let Some(version) = object
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .and_then(|properties| properties.get_mut("schema_version"))
    {
        *version = json!({"const": id});
    }
    if id == data::EVENTS_SCHEMA {
        if let Some(event_record) = object
            .get_mut("$defs")
            .and_then(Value::as_object_mut)
            .and_then(|definitions| definitions.get_mut("EventRecord"))
            .and_then(Value::as_object_mut)
        {
            event_record.insert("unevaluatedProperties".into(), Value::Bool(false));
        }
    }
    if id == ui_contract::UI_AGENT_REQUEST_SCHEMA {
        // The screen the request embeds is a diagnostic record of its own version.
        if let Some(screen) = object
            .get_mut("$defs")
            .and_then(Value::as_object_mut)
            .and_then(|definitions| definitions.get_mut("UiDiagnostic"))
            .and_then(Value::as_object_mut)
            .and_then(|screen| screen.get_mut("properties"))
            .and_then(Value::as_object_mut)
        {
            screen.insert(
                "schema_version".into(),
                json!({"const": ui_contract::UI_DIAGNOSTIC_SCHEMA}),
            );
        }
    }
    if id == geometry::GEOMETRY_REPORT_SCHEMA {
        if let Some(request) = object
            .get_mut("$defs")
            .and_then(Value::as_object_mut)
            .and_then(|definitions| definitions.get_mut("GeometryRequest"))
            .and_then(Value::as_object_mut)
            .and_then(|request| request.get_mut("properties"))
            .and_then(Value::as_object_mut)
        {
            request.insert(
                "schema_version".into(),
                json!({"const": geometry::GEOMETRY_REQUEST_SCHEMA}),
            );
        }
    }
    Ok(schema)
}

/// Every registered schema as `(file name, schema)`, from the document catalog (issue #384).
fn generated_schemas() -> Result<Vec<(String, Value)>> {
    Ok(document_catalog::catalog()?
        .entries()
        .iter()
        .map(|entry| (format!("{}.schema.json", entry.key), entry.schema.clone()))
        .collect())
}

fn schema_bytes(value: &Value) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn validate_generated_schema(schema: &Value, name: &str) -> Result<()> {
    jsonschema::meta::validate(schema)
        .map_err(|error| anyhow::anyhow!("{name} is not a valid Draft 2020-12 schema: {error}"))?;
    jsonschema::draft202012::new(schema)
        .map_err(|error| anyhow::anyhow!("cannot compile {name}: {error}"))?;
    Ok(())
}

fn validate_artifact(schema: &Value, path: &Path) -> Result<()> {
    let instance: Value = read_json(path)?;
    let validator = jsonschema::draft202012::new(schema)?;
    validator
        .validate(&instance)
        .map_err(|error| anyhow::anyhow!("{} does not satisfy its schema: {error}", path.display()))
}

fn write_or_check_schemas(output_dir: &Path, check: bool) -> Result<()> {
    let schemas = generated_schemas()?;
    for (name, schema) in &schemas {
        validate_generated_schema(schema, name)?;
        let path = output_dir.join(name);
        let expected = schema_bytes(schema)?;
        if check {
            let actual = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
            anyhow::ensure!(
                actual == expected,
                "schema drift detected in {}",
                path.display()
            );
        } else {
            fs::create_dir_all(output_dir)?;
            fs::write(path, expected)?;
        }
    }
    if check && output_dir == Path::new("schemas") {
        let root = Path::new(".");
        let cases: [(&str, &[&str]); 152] = [
            (
                "model-package.schema.json",
                &[
                    "fixtures/one_compartment_oral.model.json",
                    "fixtures/one_compartment_oral_iov_formulation.model.json",
                    "fixtures/one_compartment_oral_shash.model.json",
                    "fixtures/one_compartment_oral_tukey_gh.model.json",
                    "fixtures/one_compartment_oral_heavy_tail_t_dist.model.json",
                    "fixtures/frem/one_compartment_oral_frem.model.json",
                    "validation/basic/fixtures/simple_initial.model.json",
                    "validation/basic/fixtures/simple_truth.model.json",
                ],
            ),
            (
                "events.schema.json",
                &[
                    "fixtures/one_compartment_oral.events.json",
                    "fixtures/one_compartment_oral_iov.events.json",
                    "fixtures/frem/one_compartment_oral_frem.events.json",
                    "validation/basic/fixtures/simple_population.events.json",
                ],
            ),
            (
                "data-binding.schema.json",
                &[
                    "fixtures/one_compartment_oral.binding.json",
                    "fixtures/one_compartment_oral_iov.binding.json",
                ],
            ),
            (
                "data-binding-report.schema.json",
                &["validation/events/oral.binding-report.json"],
            ),
            (
                "adppk-import.schema.json",
                &[
                    "validation/adppk_binding/fixtures/single.request.json",
                    "validation/adppk_binding/fixtures/pooled.request.json",
                ],
            ),
            (
                "adppk-import-report.schema.json",
                &["validation/adppk_binding/reports/pooled.import-report.json"],
            ),
            (
                "geometry-request.schema.json",
                &[
                    "validation/geometry/fixtures/oral.geometry-request.json",
                    "validation/geometry/fixtures/oral.geometry-request.conditional-gauss-newton.json",
                    "validation/geometry/fixtures/oral.geometry-request.population-observed-hessian.json",
                    "validation/geometry/fixtures/oral.geometry-request.population-laplace-nll-observed-hessian.json",
                    "validation/geometry/fixtures/oral.geometry-request.subject-score-outer-product.json",
                    "validation/geometry/fixtures/oral.geometry-request.monte-carlo-expected-fim.json",
                    "validation/curvature_geometry/fixtures/oral.curvature-request.json",
                    "validation/curvature_geometry/fixtures/oral.curvature-request.monte-carlo.json",
                    "validation/curvature_geometry/fixtures/mm.curvature-request.json",
                    "validation/weak_direction_probes/fixtures/pkpd.profile-probes-request.json",
                ],
            ),
            (
                "geometry-report.schema.json",
                &[
                    "validation/geometry/reports/oral_geometry_report.json",
                    "validation/curvature_geometry/reports/oral_curvature_report.json",
                    "validation/curvature_geometry/reports/mm_curvature_report.json",
                    "validation/curvature_geometry/reports/oral_curvature_report.monte_carlo.json",
                    "validation/geometry/reports/oral_geometry_report.conditional_gauss_newton.json",
                    "validation/geometry/reports/oral_geometry_report.population_observed_hessian.json",
                    "validation/geometry/reports/oral_geometry_report.population_laplace_nll_observed_hessian.json",
                    "validation/geometry/reports/oral_geometry_report.subject_score_outer_product.json",
                    "validation/geometry/reports/oral_geometry_report.monte_carlo_expected_fim.json",
                ],
            ),
            (
                "laplace-adequacy-report.schema.json",
                &["validation/agq/reports/laplace_adequacy_report.json"],
            ),
            (
                "simulation-report.schema.json",
                &["validation/simulation/reports/oral_simulation_replicates.json"],
            ),
            (
                "derived-metric-request.schema.json",
                &[
                    "validation/derived_metrics/fixtures/oral_continuous.derived-metric-request.json",
                    "validation/derived_metrics/fixtures/oral_sampled.derived-metric-request.json",
                    "validation/derived_metrics/fixtures/oral_individual.derived-metric-request.json",
                    "validation/derived_metrics/fixtures/oral_population.derived-metric-request.json",
                    "validation/derived_metrics/fixtures/oral_parameter_uncertainty.derived-metric-request.json",
                    "validation/derived_metrics/fixtures/steady_state_oral_bid.derived-metric-request.json",
                    "validation/derived_metrics/fixtures/pd_response.derived-metric-request.json",
                    "validation/derived_metrics/fixtures/oral_observed.derived-metric-request.json",
                    "validation/derived_metrics/fixtures/oral_observed_drop_flagged.derived-metric-request.json",
                    "validation/derived_metrics/fixtures/oral_sampled_log_down.derived-metric-request.json",
                    "examples/models/irt-adas-cog-reduced/expected-total-request.json",
                ],
            ),
            (
                "score-definition.schema.json",
                &["examples/models/irt-adas-cog-reduced/score-definition.json"],
            ),
            (
                "composite-score-report.schema.json",
                &[
                    "validation/composite_scores/reports/score_observed_missing.json",
                    "validation/composite_scores/reports/score_simulation.json",
                ],
            ),
            (
                "decision-request.schema.json",
                &[
                    "validation/decision/fixtures/shared_auc_target.decision-request.json",
                    "validation/decision/fixtures/multi_target.decision-request.json",
                    "validation/decision/fixtures/group_dose.decision-request.json",
                    "validation/decision/fixtures/attainment_joint.decision-request.json",
                    "validation/decision/fixtures/interval.decision-request.json",
                    "validation/decision/fixtures/banded_separable.decision-request.json",
                    "validation/decision/fixtures/band_dp.decision-request.json",
                    "validation/pediatric_ads/fixtures/reference.request.json",
                    "validation/pediatric_ads/fixtures/fitted_bands.request.json",
                ],
            ),
            (
                "decision-report.schema.json",
                &[
                    "validation/decision/reports/shared_auc_target.json",
                    "validation/decision/reports/multi_target.json",
                    "validation/decision/reports/infeasible.json",
                    "validation/decision/reports/attainment_joint.json",
                    "validation/decision/reports/banded_separable.json",
                    "validation/decision/reports/band_dp.json",
                    "validation/decision/reports/collision.json",
                    "validation/pediatric_ads/reports/reference.json",
                    "validation/pediatric_ads/reports/fitted_bands.json",
                ],
            ),
            (
                "derived-metric-report.schema.json",
                &[
                    "validation/derived_metrics/reports/oral_continuous.json",
                    "validation/derived_metrics/reports/oral_sampled.json",
                    "validation/derived_metrics/reports/zero_order_revival.json",
                    "validation/derived_metrics/reports/oral_population.json",
                    "validation/derived_metrics/reports/oral_parameter_uncertainty.json",
                    "validation/derived_metrics/reports/steady_state_oral_bid.json",
                    "validation/derived_metrics/reports/not_converged_iv.json",
                    "validation/derived_metrics/reports/pd_response.json",
                    "validation/derived_metrics/reports/oral_observed_fail_realisation.json",
                    "validation/derived_metrics/reports/oral_observed_population.json",
                ],
            ),
            (
                "output-trace-request.schema.json",
                &["validation/output_traces/fixtures/oral_typical.output-trace-request.json"],
            ),
            (
                "local-sensitivity-request.schema.json",
                &[
                    "validation/explore/fixtures/sensitivity_trajectory.request.json",
                    "validation/explore/fixtures/sensitivity_metrics.request.json",
                ],
            ),
            (
                "output-trace-report.schema.json",
                &["validation/output_traces/reports/oral_typical.json"],
            ),
            (
                "model-event-trace.schema.json",
                &["validation/model_events/reports/rescue_trace.json"],
            ),
            (
                "simulation-draws.schema.json",
                &["validation/model_events/fixtures/platelet.draws.json"],
            ),
            (
                "occasion-schedule-report.schema.json",
                &["validation/iov/reports/formulation_occasion_schedule.json"],
            ),
            (
                "segmentation-request.schema.json",
                &["fixtures/one_compartment_oral_segmented_iov.segmentation-request.json"],
            ),
            (
                "imm-request.schema.json",
                &["validation/segmented_iov/fixtures/imm.imm-request.json"],
            ),
            (
                "ordered-time-request.schema.json",
                &["validation/segmented_iov/fixtures/michaelis_menten.ordered-time.json"],
            ),
            (
                "parameter-uncertainty-request.schema.json",
                &["validation/geometric_uncertainty/fixtures/observed_affine.uncertainty-request.json"],
            ),
            (
                "parameter-uncertainty-report.schema.json",
                &["validation/geometric_uncertainty/reports/positive_observed_affine.json"],
            ),
            (
                "simulation-report-with-parameter-uncertainty.schema.json",
                &["validation/simulation/reports/oral_simulation_parameter_uncertainty.json"],
            ),
            (
                "occasion-parameter-uncertainty-request.schema.json",
                &["validation/iov_uncertainty/fixtures/occasion.uncertainty-request.json"],
            ),
            (
                "occasion-parameter-uncertainty-report.schema.json",
                &["validation/iov_uncertainty/reports/occasion_uncertainty_round_trip.json"],
            ),
            (
                "group-parameter-uncertainty-request.schema.json",
                &["validation/group_uncertainty/fixtures/group.uncertainty-request.json"],
            ),
            (
                "group-parameter-uncertainty-report.schema.json",
                &["validation/group_uncertainty/reports/group_uncertainty_round_trip.json"],
            ),
            (
                "held-parameter-request.schema.json",
                &["fixtures/one_compartment_oral.held-request.json"],
            ),
            ("project.schema.json", &["validation/project/fixtures/project.json"]),
            ("project-refs.schema.json", &["validation/project/fixtures/refs.json"]),
            (
                "model-revision.schema.json",
                &[
                    "validation/project/fixtures/revision_root.json",
                    "validation/project/fixtures/revision_transformed.json",
                    "validation/project/fixtures/revision_second_root.json",
                    "validation/project/fixtures/revision_composed.json",
                    "validation/project/fixtures/revision_imported.json",
                    "validation/project/fixtures/revision_transformed_typed.json",
                    "validation/project/fixtures/revision_initialized.json",
                ],
            ),
            (
                "data-artifact.schema.json",
                &[
                    "validation/project/fixtures/data_source.json",
                    "validation/project/fixtures/data_binding.json",
                    "validation/project/fixtures/data_binding_report.json",
                    "validation/project/fixtures/data_events.json",
                ],
            ),
            (
                "data-view.schema.json",
                &[
                    "validation/project/fixtures/view_whole.json",
                    "validation/project/fixtures/view_filtered.json",
                ],
            ),
            ("analysis.schema.json", &["validation/project/fixtures/analysis_fit.json"]),
            (
                "design-comparison-certificate.schema.json",
                &[
                    "validation/design_comparison/certificates/combined_diagonal.poped.certificate.json",
                    "validation/design_comparison/certificates/combined_diagonal.pfim.certificate.json",
                    "validation/design_comparison/certificates/additive_diagonal.poped.certificate.json",
                    "validation/design_comparison/certificates/additive_diagonal.pfim.certificate.json",
                    "validation/design_comparison/certificates/combined_correlated.poped.certificate.json",
                    "validation/design_comparison/certificates/combined_correlated.pfim.certificate.json",
                ],
            ),
            (
                "attempt.schema.json",
                &[
                    "validation/project/fixtures/attempt_completed.json",
                    "validation/project/fixtures/attempt_failed.json",
                    "validation/project/fixtures/attempt_cancelled.json",
                ],
            ),
            (
                "run-record.schema.json",
                &["validation/project/fixtures/run_record_from_golden_bundle.json"],
            ),
            ("step.schema.json", &["validation/project/fixtures/step.json"]),
            ("step-receipt.schema.json", &["validation/project/fixtures/step_receipt.json"]),
            ("comparison.schema.json", &["validation/project/fixtures/comparison.json"]),
            ("decision.schema.json", &["validation/project/fixtures/decision.json"]),
            ("run-table.schema.json", &["validation/project/fixtures/run_table.json"]),
            (
                "population-description.schema.json",
                &["validation/aggregate_integration/fixtures/emax_mixed.population-description.json"],
            ),
            (
                "aggregation-request.schema.json",
                &["validation/aggregate_integration/fixtures/emax.aggregation-request.json"],
            ),
            (
                "qsp-protocol.schema.json",
                &["examples/models/qsp-ligand-receptor-signal/protocol.json"],
            ),
            (
                "pbpk-system.schema.json",
                &[
                    "fixtures/pbpk/adult_reduced.system.json",
                    "fixtures/pbpk/adult_whole_body.system.json",
                ],
            ),
            (
                "pbpk-compound.schema.json",
                &[
                    "fixtures/pbpk/demo_iv.compound.json",
                    "fixtures/pbpk/demo_oral.compound.json",
                    "fixtures/pbpk/demo_inhibitor.compound.json",
                ],
            ),
            (
                "pbpk-model.schema.json",
                &[
                    "fixtures/pbpk/demo_iv.model.json",
                    "fixtures/pbpk/demo_oral.model.json",
                    "fixtures/pbpk/demo_ddi.model.json",
                ],
            ),
            (
                "pbpk-protocol.schema.json",
                &[
                    "fixtures/pbpk/demo_iv.protocol.json",
                    "fixtures/pbpk/demo_oral.protocol.json",
                    "fixtures/pbpk/demo_ddi.protocol.json",
                ],
            ),
            (
                "pbpk-population.schema.json",
                &["fixtures/pbpk/demo.population.json"],
            ),
            (
                "pbpk-analysis-request.schema.json",
                &["fixtures/pbpk/demo.analysis-request.json"],
            ),
            (
                "pbpk-credibility-plan.schema.json",
                &["fixtures/pbpk/demo.credibility-plan.json"],
            ),
            (
                "qsp-measurements.schema.json",
                &["examples/models/qsp-ligand-receptor-signal/measurements.json"],
            ),
            (
                "qsp-calibration-request.schema.json",
                &[
                    "examples/models/qsp-ligand-receptor-signal/request.json",
                    "examples/models/qsp-ligand-receptor-signal/request-wrc.json",
                ],
            ),
            (
                "screening-request.schema.json",
                &["fixtures/screening/simple_small.screening-request.json"],
            ),
            (
                "tuning-request.schema.json",
                &["fixtures/tuning/sweep.tuning-request.json"],
            ),
            (
                "screening-catalog.schema.json",
                &[
                    "crates/mantra-screening/catalog/v1.json",
                    "crates/mantra-screening/catalog/v2.json",
                ],
            ),
            (
                "screening-candidate-graph.schema.json",
                &["fixtures/screening/simple_small.candidate-graph.json"],
            ),
            (
                "effect-sample-request.schema.json",
                &[
                    "validation/sindy_effect_functions/fixtures/covariate.sample-request.json",
                    "validation/sindy_effect_functions/fixtures/dosing.sample-request.json",
                ],
            ),
            (
                "effect-samples.schema.json",
                &[
                    "validation/sindy_effect_functions/fixtures/covariate.samples.json",
                    "validation/sindy_effect_functions/fixtures/dosing.samples.json",
                ],
            ),
            (
                "effect-proposal-request.schema.json",
                &[
                    "validation/sindy_effect_functions/fixtures/covariate.proposal-request.json",
                    "validation/sindy_effect_functions/fixtures/dosing.proposal-request.json",
                ],
            ),
            (
                "effect-proposal.schema.json",
                &[
                    "validation/sindy_effect_functions/fixtures/covariate.proposal.json",
                    "validation/sindy_effect_functions/fixtures/dosing.proposal.json",
                ],
            ),
            (
                "effect-refit-request.schema.json",
                &["validation/sindy_effect_functions/fixtures/covariate.refit-request.json"],
            ),
            (
                "effect-refit-report.schema.json",
                &["validation/sindy_effect_functions/fixtures/covariate.refit-report.json"],
            ),
            (
                "network-replay-request.schema.json",
                &["validation/iwsp/fixtures/replay.request.json"],
            ),
            (
                "network-replay-report.schema.json",
                &["validation/iwsp/reports/replay_smoke.json"],
            ),
            (
                "causal-er-request.schema.json",
                &[
                    "validation/causal_er/fixtures/dose.request.json",
                    "validation/causal_er/fixtures/pk.request.json",
                ],
            ),
            (
                "causal-er-report.schema.json",
                &["validation/causal_er/fixtures/dose.report.json"],
            ),
            (
                "postre-request.schema.json",
                &[
                    "fixtures/postre/simple.request.json",
                    "fixtures/postre/simple.methods.request.json",
                ],
            ),
            (
                "postre-bank.schema.json",
                &["fixtures/postre/simple.bank.json"],
            ),
            (
                "postre-selection.schema.json",
                &["fixtures/postre/simple.selection.json"],
            ),
            (
                "mie-bioequivalence-request.schema.json",
                &[
                    "validation/mie_bioequivalence/fixtures/typical.mie-request.json",
                    "validation/mie_bioequivalence/fixtures/population_shared.mie-request.json",
                    "validation/mie_bioequivalence/fixtures/population_independent.mie-request.json",
                    "validation/mie_bioequivalence/fixtures/population_zero.mie-request.json",
                ],
            ),
            (
                "mie-bioequivalence-design-request.schema.json",
                &["validation/mie_bioequivalence/fixtures/design_smoke.request.json"],
            ),
            (
                "mie-bioequivalence-report.schema.json",
                &["validation/mie_bioequivalence/fixtures/typical.mie-report.json"],
            ),
            (
                "fit-benchmark-request.schema.json",
                &[
                    "validation/benchmark_fit/fixtures/actual.request.json",
                    "validation/benchmark_fit/fixtures/synthetic.request.json",
                ],
            ),
            (
                "fit-benchmark-report.schema.json",
                &["validation/benchmark_fit/fixtures/actual.report.json"],
            ),
            (
                "screening-report.schema.json",
                &["fixtures/screening/simple_small.screening-report.json"],
            ),
            (
                "covariate-screening-request.schema.json",
                &["fixtures/screening/wt_covariates.covariate-screening-request.json"],
            ),
            (
                "covariate-search-request.schema.json",
                &["fixtures/screening/wt_covariates.covariate-search-request.json"],
            ),
            (
                "covariate-screening-report.schema.json",
                &["fixtures/screening/wt_covariates.covariate-screening-report.json"],
            ),
            (
                "group-lasso-request.schema.json",
                &["validation/covariates_bayesian/fixtures/wt.group-lasso-request.json"],
            ),
            (
                "model-source.schema.json",
                &["validation/model_macros/fixtures/mixed_absorption.source.json"],
            ),
            (
                "model-expansion.schema.json",
                &["validation/model_macros/fixtures/mixed_absorption.expansion.json"],
            ),
            (
                "frem-construction-request.schema.json",
                &["fixtures/frem/one_compartment_oral_frem.construction-request.json"],
            ),
            (
                "frem-construction-report.schema.json",
                &["fixtures/frem/one_compartment_oral_frem.construction-report.json"],
            ),
            (
                "frem-report-request.schema.json",
                &["fixtures/frem/one_compartment_oral_frem.report-request.json"],
            ),
            (
                "frem-report.schema.json",
                &["fixtures/frem/one_compartment_oral_frem.report.json"],
            ),
            (
                "frem-simulation-report.schema.json",
                &["fixtures/frem/one_compartment_oral_frem.simulation-report.json"],
            ),
            (
                "frem-prediction-request.schema.json",
                &["validation/frem/longitudinal/fixtures/linear_trajectory.prediction-request.json"],
            ),
            (
                "frem-prediction-report.schema.json",
                &["validation/frem/longitudinal/fixtures/linear_trajectory.prediction-report.json"],
            ),
            (
                "project-archive.schema.json",
                &["validation/project/fixtures/project_archive.json"],
            ),
            ("data-correction.schema.json", &["validation/project/fixtures/correction.json"]),
            (
                "staleness-report.schema.json",
                &["validation/project/fixtures/staleness_report.json"],
            ),
            ("lineage.schema.json", &["validation/project/fixtures/lineage.json"]),
            ("project-gc.schema.json", &["validation/project/fixtures/project_gc.json"]),
            ("job-request.schema.json", &["validation/project/fixtures/jobs/request.json"]),
            ("job-supervisor.schema.json", &["validation/project/fixtures/jobs/supervisor.json"]),
            ("job-exit.schema.json", &["validation/project/fixtures/jobs/exit.json"]),
            ("job-status.schema.json", &["validation/project/fixtures/job_status.json"]),
            (
                "request-preview.schema.json",
                &["validation/project/fixtures/jobs/request_preview.json"],
            ),
            (
                "command-outcome.schema.json",
                &["validation/project/fixtures/command_outcome.json"],
            ),
            (
                "virtual-population-request.schema.json",
                &["crates/mantra-cli/tests/fixtures/virtual_population.request.json"],
            ),
            (
                "virtual-population-report.schema.json",
                &["crates/mantra-cli/tests/fixtures/virtual_population.report.json"],
            ),
            (
                "job-remote.schema.json",
                &["validation/remote_execution/fixtures/job_remote.json"],
            ),
            (
                "execution-profile.schema.json",
                &["validation/remote_execution/fixtures/slurm_ssh.profile.json"],
            ),
            (
                "site-check.schema.json",
                &["validation/remote_execution/fixtures/site_check.json"],
            ),
            (
                "plot-spec.schema.json",
                &["validation/project/fixtures/plot_spec_event_timeline.json"],
            ),
            ("plot-theme.schema.json", &["validation/plotting/fixtures/theme_light.json"]),
            (
                "model-map-v1alpha1.schema.json",
                &[
                    "validation/model_map/fixtures/v1alpha1/mammillary_complex.map.json",
                    "validation/model_map/fixtures/v1alpha1/platelet.dependency.map.json",
                ],
            ),
            (
                "model-map-tables-v1alpha1.schema.json",
                &["validation/model_map/fixtures/v1alpha1/mammillary_complex.tables.json"],
            ),
            (
                "model-review.schema.json",
                &[
                    "validation/model_authoring/reports/review_oral.json",
                    "validation/model_authoring/reports/review_covariate_events.json",
                ],
            ),
            (
                "model-coordinates.schema.json",
                &["validation/model_authoring/reports/coordinates_box.json"],
            ),
            (
                "model-review-v1alpha1.schema.json",
                &["validation/model_authoring/fixtures/v1alpha1/review_oral.json"],
            ),
            ("plot-render.schema.json", &["validation/plotting/fixtures/render_record.json"]),
            (
                "theme-record.schema.json",
                &["validation/plotsets/reports/samples/theme_record.json"],
            ),
            (
                "plotset.schema.json",
                &[
                    "validation/plotsets/fixtures/plotset.json",
                    "validation/plotsets/reports/samples/plotset.json",
                ],
            ),
            ("figure.schema.json", &["validation/plotsets/reports/samples/figure.json"]),
            ("figure-list.schema.json", &["validation/plotsets/reports/samples/figure_list.json"]),
            (
                "plotset-check.schema.json",
                &["validation/plotsets/reports/samples/plotset_check.json"],
            ),
            (
                "plotset-render.schema.json",
                &["validation/plotsets/reports/samples/plotset_render.json"],
            ),
            (
                "figure-verification.schema.json",
                &["validation/plotsets/reports/samples/figure_verification.json"],
            ),
            (
                "figure-resolution.schema.json",
                &["validation/plotsets/reports/samples/figure_resolution.json"],
            ),
            (
                "vpc-request.schema.json",
                &[
                    "validation/vpc/fixtures/requests/vpc.json",
                    "validation/vpc/fixtures/requests/rcvpc_variability.json",
                ],
            ),
            (
                "vpc-summary.schema.json",
                &[
                    "validation/vpc/reports/summaries/stratified.json",
                    "validation/vpc/reports/summaries/pcvpc.json",
                ],
            ),
            (
                "categorical-vpc-request.schema.json",
                &["validation/vpc/fixtures/requests/categorical_counts_stratified.json"],
            ),
            (
                "categorical-vpc-summary.schema.json",
                &["validation/vpc/reports/summaries/categorical_counts_stratified.json"],
            ),
            (
                "state-occupancy-vpc-request.schema.json",
                &["validation/vpc/fixtures/requests/state_occupancy.json"],
            ),
            (
                "survival-vpc-request.schema.json",
                &["validation/vpc/fixtures/requests/survival_stratified.json"],
            ),
            (
                "survival-vpc-summary.schema.json",
                &["validation/vpc/reports/summaries/survival_stratified.json"],
            ),
            (
                "event-process-vpc-request.schema.json",
                &[
                    "validation/tte_processes/fixtures/causes.vpc-request.json",
                    "validation/tte_processes/fixtures/recurrent_gap.vpc-request.json",
                ],
            ),
            (
                "event-process-vpc-summary.schema.json",
                &[
                    "validation/tte_processes/reports/summaries/assessed_smoke.json",
                    "validation/tte_processes/reports/summaries/causes_smoke.json",
                    "validation/tte_processes/reports/summaries/origin_smoke.json",
                ],
            ),
            (
                "derived-metric-vpc-request.schema.json",
                &[
                    "validation/vpc/fixtures/requests/derived.json",
                    "validation/vpc/fixtures/requests/derived_selected.json",
                    "examples/models/irt-adas-cog-reduced/vpc-total-request.json",
                ],
            ),
            (
                "derived-metric-vpc-summary.schema.json",
                &[
                    "validation/vpc/reports/summaries/derived.json",
                    "validation/vpc/reports/summaries/derived_stratified.json",
                ],
            ),
            (
                "nca-check-request.schema.json",
                &[
                    "validation/nca_check/fixtures/requests/first_dose.json",
                    "validation/nca_check/fixtures/requests/each_dose_nominal.json",
                ],
            ),
            (
                "nca-check-summary.schema.json",
                &[
                    "validation/nca_check/reports/summaries/first_dose.json",
                    "validation/nca_check/reports/summaries/last_dose_window.json",
                ],
            ),
            (
                "step-analysis.schema.json",
                &["validation/project/fixtures/store/steps/step-001/source/analysis.json"],
            ),
            (
                "population-prior.schema.json",
                &["fixtures/population_prior/one_compartment_oral.prior.json"],
            ),
            (
                "unit-definitions.schema.json",
                &["fixtures/opioids.unit-definitions.json"],
            ),
            // `mantra document` (issue #384): one of each output, from its study.
            (
                "document-catalog.schema.json",
                &["validation/document_authoring/reports/samples/catalog.json"],
            ),
            (
                "document-view.schema.json",
                &[
                    "validation/document_authoring/reports/samples/view_schema.json",
                    "validation/document_authoring/reports/samples/view_file.json",
                ],
            ),
            ("document-check.schema.json", &["validation/document_authoring/reports/samples/check.json"]),
            ("document-edit.schema.json", &["validation/document_authoring/reports/samples/edit.json"]),
            ("document-status.schema.json", &["validation/document_authoring/reports/samples/status.json"]),
            ("document-prompt.schema.json", &["validation/document_authoring/reports/samples/prompt.json"]),
            ("document-export.schema.json", &["validation/document_authoring/reports/samples/export.json"]),
            ("document-draft.schema.json", &["validation/document_authoring/reports/samples/draft.json"]),
            (
                "objective-decomposition-report.schema.json",
                &[
                    "validation/multi_endpoint_likelihood_contributions/reports/fit_report.json",
                    "validation/multi_endpoint_likelihood_contributions/reports/comparison_report.json",
                ],
            ),
        ];
        for (schema_name, paths) in cases {
            let schema = schemas
                .iter()
                .find(|(name, _)| *name == schema_name)
                .map(|(_, schema)| schema)
                .context("missing generated schema")?;
            for path in paths {
                validate_artifact(schema, &root.join(path))?;
            }
        }
    }
    Ok(())
}

/// Where a command's output goes (issue #43): the terminal for the `mantra` binary, the calling
/// session for a language binding. A command writes everything it would print through this, so
/// the binding runs the same parser, the same arms and the same bundle writer as the CLI.
pub trait Frontend {
    /// What the CLI prints on stdout: a report written without `--output`, a bundle manifest.
    fn stdout(&self, text: &str);
    /// A notice the CLI prints on stderr as `warning: {message}`.
    fn warning(&self, message: &str);
    /// The environment a run bundle records.
    fn environment(&self) -> bundle::BundleEnvironment;
    /// Told once, as a command ends without an error, what its result carries (issue #464):
    /// [`outcome::recorded`] listens. The default ignores it.
    fn completed(&self, _completion: &outcome::Completion) {}
    /// Told once, as a command that opened a device ends with a result or an error, what the
    /// device did (issue #482): [`outcome::recorded`] listens. The default ignores it.
    fn device_ended(&self, _device: &outcome::DeviceOutcome) {}
    /// A line for a person that is neither the result nor a warning (issue #336: `mantra model
    /// --summary`). The binary prints it on stderr; the default drops it, so a binding's or the
    /// explorer's capture of a command is unchanged.
    fn note(&self, _text: &str) {}
    /// Which of the process's streams are terminals, for where live status may go (issue #76).
    /// The default is no terminal: automatic status stays off.
    fn streams(&self) -> progress::Streams {
        progress::Streams::default()
    }
    /// A channel the frontend renders status from itself, one `mantra.progress-event/v1alpha1`
    /// JSON line per message (the R package). Used under `--progress on` with no other
    /// destination; a full channel drops lines rather than wait.
    fn progress_host(&self) -> Option<std::sync::mpsc::SyncSender<String>> {
        None
    }
    /// Whether the frontend is the `mantra` process itself, not a binding inside a host's
    /// process (issue #417): such a run keeps a status snapshot by default and takes the signals
    /// that ask for it. The default is a binding's: no.
    fn owns_process(&self) -> bool {
        false
    }
    /// Runs an interactive program (`mantra ui`, issue #189) in the frontend's own terminal.
    /// Only the `mantra` binary's frontend can: a language binding runs commands on a worker
    /// thread of a process that is not a terminal, so the default refuses by name.
    fn launch_interactive(&self, program: &str, _args: &[String]) -> Result<Exit> {
        anyhow::bail!("`mantra {program}` is interactive and runs only from the `mantra` binary")
    }
    /// Asks a person for one line (guided entry, issue #384): `prompt` on stderr, the answer
    /// from stdin, `Ok(None)` at the end of input. Only the `mantra` binary's frontend asks, and
    /// only where stdin and stderr are terminals; the default refuses by name, so nothing waits
    /// on input that never comes.
    fn prompt_line(&self, _prompt: &str) -> Result<Option<String>> {
        anyhow::bail!(
            "guided entry needs a terminal; drive it with `mantra document prompt DRAFT --answer TEXT` or build with the typed operations (`mantra document new`, `set`, `choose`, ...)"
        )
    }
}

/// The `mantra` binary's frontend: stdout, stderr and the process arguments.
pub struct Terminal;

/// The interactive executables `mantra` launches, by subcommand.
const INTERACTIVE_COMMANDS: &[(&str, &str)] = &[("ui", "mantra-ui")];

/// Where `mantra ui` looks for `mantra-ui`: `MANTRA_UI`, then beside the running executable, then
/// `PATH`. An absent executable is an error that names the places looked.
pub fn locate_interactive(executable: &str) -> Result<PathBuf> {
    locate_interactive_with(
        executable,
        std::env::var_os("MANTRA_UI"),
        std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf)),
        std::env::var_os("PATH"),
    )
}

/// `locate_interactive` over explicit inputs: the `MANTRA_UI` value, the directory of the
/// running executable and the `PATH` value.
fn locate_interactive_with(
    executable: &str,
    configured: Option<std::ffi::OsString>,
    beside: Option<PathBuf>,
    search_path: Option<std::ffi::OsString>,
) -> Result<PathBuf> {
    let file = if cfg!(windows) {
        format!("{executable}.exe")
    } else {
        executable.to_string()
    };
    let mut looked = Vec::new();
    if let Some(path) = configured {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Ok(path);
        }
        looked.push(format!("MANTRA_UI={}", path.display()));
    }
    if let Some(dir) = beside {
        let candidate = dir.join(&file);
        if candidate.is_file() {
            return Ok(candidate);
        }
        looked.push(candidate.display().to_string());
    }
    if let Some(paths) = search_path {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(&file);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
        looked.push("PATH".to_string());
    }
    anyhow::bail!(
        "{executable} was not found ({}); build it with `cargo build -p mantra-tui` or install it beside `mantra`",
        looked.join(", ")
    )
}

impl Frontend for Terminal {
    fn stdout(&self, text: &str) {
        println!("{text}");
    }

    fn warning(&self, message: &str) {
        eprintln!("warning: {message}");
    }

    fn note(&self, text: &str) {
        eprintln!("{text}");
    }

    fn environment(&self) -> bundle::BundleEnvironment {
        bundle::BundleEnvironment::capture(std::env::args().collect())
    }

    fn streams(&self) -> progress::Streams {
        progress::Streams::of_process()
    }

    fn owns_process(&self) -> bool {
        true
    }

    fn prompt_line(&self, prompt: &str) -> Result<Option<String>> {
        use std::io::{BufRead, IsTerminal, Write};
        if !(std::io::stdin().is_terminal() && std::io::stderr().is_terminal()) {
            anyhow::bail!(
                "guided entry needs a terminal on stdin and stderr; off one, drive it with `mantra document prompt DRAFT --answer TEXT` or build with the typed operations (`mantra document new`, `set`, `choose`, ...)"
            );
        }
        let mut stderr = std::io::stderr();
        write!(stderr, "{prompt}")?;
        stderr.flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 {
            return Ok(None);
        }
        Ok(Some(line.trim_end_matches(['\n', '\r']).to_string()))
    }

    fn launch_interactive(&self, program: &str, args: &[String]) -> Result<Exit> {
        let executable = INTERACTIVE_COMMANDS
            .iter()
            .find(|(name, _)| *name == program)
            .map(|(_, executable)| *executable)
            .ok_or_else(|| anyhow::anyhow!("`mantra {program}` is not an interactive command"))?;
        let path = locate_interactive(executable)?;
        let mut command = std::process::Command::new(&path);
        command.args(args);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // exec replaces this process; it returns only on failure.
            let error = command.exec();
            Err(anyhow::Error::new(error).context(format!("exec {}", path.display())))
        }
        #[cfg(not(unix))]
        {
            let status = command
                .status()
                .with_context(|| format!("run {}", path.display()))?;
            Ok(if status.success() {
                Exit::Success
            } else {
                Exit::Failure
            })
        }
    }
}

/// How a command that ran to completion ended: `verify-bundle` reports an invalid bundle and
/// then fails, which the binary turns into exit status 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    Success,
    Failure,
}

/// The evaluation JSON `mantra outputs --evaluation` accepts.
enum LoadedEvaluation {
    Population(engine::PopulationEvaluation),
    Occasion(engine::occasion_population::OccasionPopulationEvaluation),
    Group(engine::group_occasion_population::GroupModesEvaluation),
}

impl LoadedEvaluation {
    /// An evaluation by the fields only one of the three has.
    fn from_value(value: Value) -> Result<Self> {
        Ok(if value.get("objective_name").is_some() {
            Self::Population(serde_json::from_value(value).context("parse population evaluation")?)
        } else if value.get("groups").is_some() {
            Self::Group(serde_json::from_value(value).context("parse group evaluation")?)
        } else {
            Self::Occasion(serde_json::from_value(value).context("parse occasion evaluation")?)
        })
    }

    fn artifact(&self) -> engine::output_trace::EvaluationArtifact<'_> {
        let (data, source) = match self {
            Self::Population(evaluation) => (evaluation.into(), evaluation.source.as_ref()),
            Self::Occasion(evaluation) => (evaluation.into(), evaluation.source.as_ref()),
            Self::Group(evaluation) => (evaluation.into(), evaluation.source.as_ref()),
        };
        engine::output_trace::EvaluationArtifact {
            evaluation: data,
            model_hash: source.map(|s| s.model_hash.clone()),
            event_fingerprint: source.map(|s| s.event_fingerprint.clone()),
        }
    }
}

/// One invocation's frontend and the `--generic-ode-backend` choice it runs under (issue #139):
/// [`Ctx::warn_compilation_notices`] does not announce a backend the run overrides.
struct Ctx<'a> {
    frontend: &'a dyn Frontend,
    backend: model::GenericOdeBackendChoice,
    /// Whether the command names its solver methods ([`names_a_solver`]).
    names_a_solver: bool,
    /// Live status (issue #76): phases, artifacts and captured-failure counts of the run.
    progress: &'a progress::Reporter,
    /// `--record-run PROJECT --attempt ID` (issue #288): the bundle goes to the project's store
    /// as a run record under the attempt, and nothing is written at `--bundle`.
    record_run: Option<(PathBuf, mantra_api::jobs::JobId)>,
    /// The subcommand being run, for the FREM support check (issue #212).
    command: &'static str,
    /// `--exclude-zero-variance-records` (issue #312), and the exclusion it made once applied.
    exclude_zero_variance: bool,
    zero_variance: std::cell::RefCell<Option<engine::zero_variance::ZeroVarianceExclusion>>,
    /// `--entry-law` (issue #401), and the record of an evaluation made under one.
    entry_law: Option<engine::time_to_event::EntryLaw>,
    entry_law_record: std::cell::RefCell<Option<fit::entry_selection::EntryLawRecord>>,
    /// `--model-source` (issue #19): the files the run's bundle carries.
    model_source: Option<macro_cli::ModelSourceFiles>,
    /// What the fit's `--stage-request` says, for its bundle.
    stage_request: std::cell::RefCell<Option<Vec<u8>>>,
    /// The record of the document's build the fit is of (issue #503).
    #[cfg(feature = "model-text")]
    build_record: Option<build_record::BuildRecordFiles>,
    /// The package and population of a run whose model declares `model_events` rules (issue #194):
    /// every JSON result that run writes carries the generated events' counts.
    model_events: std::cell::RefCell<Option<(model::ModelPackage, data::SegmentedPopulation)>>,
    /// `mantra job submit --dry-run` (issue #189): the arm resolves its request as it does
    /// before its work, leaves what it resolved here and returns without doing the work.
    preview: Option<&'a preview::Sink>,
}

/// The commands taught model-triggered events (issue #194, `docs/model-events.md`): every other
/// command that compiles a plan against a population refuses a model that declares rules by name
/// rather than run it without the generated schedule.
const MODEL_EVENT_COMMANDS: [&str; 14] = [
    "simulate",
    "evaluate-population",
    "classify",
    "diagnostics",
    "information",
    "model-events",
    "fit",
    "fit-pipeline",
    "uncertainty",
    // An uncorrected check against `x: time` (issue #393): the check itself refuses what reads the
    // design's dose times or PRED (`mantra-predictive-check`'s `design_doses_are_complete`).
    "vpc",
    // The trajectory's readers (issue #512): every read solves with the rules, up to the last
    // time asked for.
    "outputs",
    "metrics",
    "explore",
    "explore-sensitivity",
];

/// The `mantra qsp` leaves, by [`Command::invocation`]'s names: each solves its experiments by the
/// evaluators the commands above use, so each carries a model's rules (issue #479).
const QSP_MODEL_EVENT_COMMANDS: [&str; 11] = [
    "qsp-compile",
    "qsp-simulate",
    "qsp-fit",
    "qsp-profile",
    "qsp-cohort",
    "qsp-surrogate-cohort",
    "qsp-abc",
    "qsp-posterior",
    "qsp-pareto",
    "qsp-vpop",
    "qsp-sensitivity",
];

/// The commands taught a FREM plan's joint objective (issue #212, `docs/frem.md`): every other
/// command that compiles a plan against a population refuses one by name rather than run the
/// response model without the covariate density.
const FREM_COMMANDS: [&str; 13] = [
    "evaluate-population",
    // The cells of a categorical covariate are a mixture's classes (issue #302).
    "classify",
    "diagnostics",
    "fit",
    "uncertainty",
    "sir",
    "explore",
    "information",
    "frem",
    // A check reads a FREM simulation, which names its experiment (issue #405).
    "vpc",
    // Each says by name how the covariates are treated where it draws, and reads the recorded ones
    // where it does not (issue #512).
    "simulate",
    "metrics",
    "outputs",
];

impl Ctx<'_> {
    /// `policy` for work that reads a fit (issue #476): unless the command names a solver, the one
    /// the fit chose for itself, from its `execution` entry.
    fn on_the_fits_solver(
        &self,
        policy: &model::RuntimePolicy,
        execution: Option<&types::ExecutionProvenance>,
    ) -> model::RuntimePolicy {
        if self.names_a_solver {
            return policy.clone();
        }
        let left_to_the_fit = model::RuntimePolicy {
            execution: types::ExecutionPolicy {
                ode_solver: types::OdeSolverChoice::PerFit,
                ..policy.execution
            },
            ..policy.clone()
        };
        fit::ode_solver::with_the_fits_solver(&left_to_the_fit, execution)
    }

    /// [`Self::on_the_fits_solver`] for a command that takes the solver policy alone.
    fn the_fits_solver(
        &self,
        solver: model::GenericOdeSolverPolicy,
        execution: Option<&types::ExecutionProvenance>,
    ) -> model::GenericOdeSolverPolicy {
        if self.names_a_solver {
            return solver;
        }
        fit::ode_solver::the_fits_solver(solver, execution)
    }

    fn write_json<T: Serialize>(&self, value: &T, output: Option<&Path>) -> Result<()> {
        // Issues #312, #401: a declared exclusion and an entry law are part of every result they
        // shaped. Without one the value is written as it is, byte for byte.
        let exclusion = self.zero_variance.borrow();
        let entry_law = self.entry_law_record.borrow();
        // Issue #194: a result of a run whose model generates events counts them, as the result's
        // own parameters and modes give them. A run without rules writes the value as it is.
        let events = if self.model_events.borrow().is_some() {
            let document = serde_json::to_value(value)?;
            match document.get("model_events") {
                // The command resolved them itself: its document lists no modes.
                Some(_) => None,
                None => self.model_event_summary(&document),
            }
        } else {
            None
        };
        if exclusion.is_some() || entry_law.is_some() || events.is_some() {
            let mut document = serde_json::to_value(value)?;
            if let Value::Object(map) = &mut document {
                if let Some(exclusion) = exclusion.as_ref() {
                    map.entry("zero_variance_exclusion")
                        .or_insert(serde_json::to_value(exclusion)?);
                }
                if let Some(record) = entry_law.as_ref() {
                    map.entry("entry_law")
                        .or_insert(serde_json::to_value(record)?);
                }
                if let Some(events) = events {
                    map.entry("model_events")
                        .or_insert(serde_json::to_value(events)?);
                }
            }
            return self.write_json_value(&document, output);
        }
        self.write_json_value(value, output)
    }

    fn write_json_value<T: Serialize>(&self, value: &T, output: Option<&Path>) -> Result<()> {
        match output {
            Some(path) => {
                write_json_file(value, path)?;
                self.progress.artifact(path);
                Ok(())
            }
            None => {
                self.frontend
                    .stdout(&String::from_utf8(serde_json::to_vec_pretty(value)?)?);
                Ok(())
            }
        }
    }

    /// Writes a run bundle, as its own phase of the run's status (issue #76). The one site every
    /// bundle goes through: under `--record-run` (issue #288) the same builder's bytes are
    /// published to the project's store and its manifest becomes a run record, so a project run
    /// hashes the events bytes already in memory and writes no second copy of its dataset.
    fn write_bundle(
        &self,
        builder: bundle::RunBundleBuilder,
        directory: &Path,
        overwrite: bool,
    ) -> Result<bundle::RunBundleManifest> {
        let _phase = self.progress.phase("bundle");
        let builder = match self.zero_variance.borrow().as_ref() {
            Some(exclusion) => builder.with_artifact(
                "zero_variance_exclusion",
                "zero-variance-exclusion.json",
                "analysis_request",
                serde_json::to_vec_pretty(exclusion)?,
            ),
            None => builder,
        };
        let builder = match self.entry_law_record.borrow().as_ref() {
            Some(record) => builder.with_artifact(
                "entry_law",
                "entry-law.json",
                "analysis_request",
                serde_json::to_vec_pretty(record)?,
            ),
            None => builder,
        };
        let builder = match &self.model_source {
            Some(source) => source.attach(builder),
            None => builder,
        };
        let builder = match self.stage_request.borrow().as_ref() {
            Some(bytes) => builder.with_artifact(
                "stage-request",
                "authoring/stage-request.json",
                "fit_stage_request_source",
                bytes.clone(),
            ),
            None => builder,
        };
        #[cfg(feature = "model-text")]
        let builder = match &self.build_record {
            Some(record) => record.attach(builder),
            None => builder,
        };
        if let Some((project, attempt)) = &self.record_run {
            let store = mantra_api::project::Store::open(project).map_err(anyhow::Error::msg)?;
            let published = mantra_api::project::publish_run(
                &store,
                &builder,
                attempt,
                bundle::format_utc_rfc3339(std::time::SystemTime::now()),
            )
            .map_err(anyhow::Error::msg)?;
            self.progress.bundle(published.manifest.status);
            self.progress
                .artifact(&project.join(mantra_api::project::layout::manifest_path(
                    mantra_api::project::layout::RUNS_DIR,
                    &published.record.run_id,
                )));
            return Ok(published.manifest);
        }
        let manifest = builder
            .write_atomically(directory, overwrite)
            .map_err(anyhow::Error::msg)?;
        self.progress.bundle(manifest.status);
        self.progress.artifact(directory);
        Ok(manifest)
    }

    fn load(
        &self,
        model_path: &Path,
        events_path: &Path,
    ) -> Result<(model::ModelPackage, data::SegmentedPopulation)> {
        let _phase = self.progress.phase("load");
        let bytes =
            fs::read(model_path).with_context(|| format!("read {}", model_path.display()))?;
        let package = model::load_model_package(&bytes)
            .map_err(anyhow::Error::msg)?
            .package;
        let population = self.load_events_for(&package, events_path)?;
        Ok((package, population))
    }

    /// The events at `events_path` for `package`, checked against it.
    fn load_events_for(
        &self,
        package: &model::ModelPackage,
        events_path: &Path,
    ) -> Result<data::SegmentedPopulation> {
        self.refuse_unsupported_frem(&package.scientific_model)?;
        self.refuse_unsupported_model_events(&package.scientific_model)?;
        let events = load_events(events_path)?;
        let population =
            data::compile_event_document(&events.document).map_err(anyhow::Error::msg)?;
        self.check_event_units(package, &events.document)?;
        // A `geometric_distance` endpoint reads the predicted curve, whose knots are records of its
        // own (issue #501); any other model's population is returned as it is.
        let with_knots =
            match engine::geometric::with_curve_knots(&package.scientific_model, &population)
                .map_err(anyhow::Error::msg)?
            {
                std::borrow::Cow::Owned(with_knots) => Some(with_knots),
                std::borrow::Cow::Borrowed(_) => None,
            };
        Ok(with_knots.unwrap_or(population))
    }

    /// `--exclude-zero-variance-records` (issue #312): turns every observed record whose residual
    /// variance is zero at `plan`'s population parameters (every random effect at zero) into an
    /// `excluded` record and records the set for the output. Without the flag, `population` is
    /// returned as it is and such records are refused by name wherever they are scored.
    fn declared_exclusion(
        &self,
        plan: &model::ExecutableModelPlan,
        population: data::SegmentedPopulation,
        solver: model::GenericOdeSolverPolicy,
    ) -> Result<data::SegmentedPopulation> {
        if !self.exclude_zero_variance {
            return Ok(population);
        }
        let (population, exclusion) =
            engine::zero_variance::exclude_zero_variance_records(plan, &population, solver)
                .map_err(anyhow::Error::msg)?;
        if !exclusion.excluded.is_empty() {
            self.frontend.warning(&format!(
                "mantra {}: excluded {} record(s) whose residual variance is zero at the starting \
                 point (zero_residual_variance; listed under `zero_variance_exclusion`)",
                self.command,
                exclusion.excluded.len()
            ));
        }
        *self.zero_variance.borrow_mut() = Some(exclusion);
        Ok(population)
    }

    /// `population` under `law`, for a plan with a delayed entry (issue #401), and the subjects'
    /// survival to entry where that law divides by it. Any other population is returned as it is;
    /// an undeclared law is refused by name.
    fn under_entry_law(
        &self,
        plan: &model::ExecutableModelPlan,
        population: data::SegmentedPopulation,
        law: Option<engine::time_to_event::EntryLaw>,
    ) -> Result<(data::SegmentedPopulation, Option<data::SegmentedPopulation>)> {
        let declared = engine::time_to_event::declare_entry_law(plan, &population, law)
            .map_err(anyhow::Error::msg)
            .map_err(|error| match law {
                None => error.context("--entry-law declares it"),
                Some(_) => error,
            })?;
        Ok(match declared {
            Some(populations) => (populations.scored, populations.normalizer),
            None => (population, None),
        })
    }

    /// The exclusion a fit result recorded (issue #312), applied to `population` as recorded:
    /// a reader of a fit evaluates the data the fit did, never a set decided anew.
    fn recorded_exclusion(
        &self,
        package: &model::ModelPackage,
        fit_result: &Path,
        population: data::SegmentedPopulation,
    ) -> Result<data::SegmentedPopulation> {
        let value: Value = read_json(fit_result)?;
        let Some(recorded) = value.get("zero_variance_exclusion") else {
            return Ok(population);
        };
        let plan = &self.compile_checked(package, &population)?;
        let exclusion: engine::zero_variance::ZeroVarianceExclusion =
            serde_json::from_value(recorded.clone()).with_context(|| {
                format!("parse zero_variance_exclusion in {}", fit_result.display())
            })?;
        let population =
            engine::zero_variance::apply_recorded_exclusion(plan, &population, &exclusion)
                .map_err(anyhow::Error::msg)?;
        *self.zero_variance.borrow_mut() = Some(exclusion);
        Ok(population)
    }

    /// Issue #194: a command not taught model-triggered events refuses a model that declares
    /// rules by name ([`MODEL_EVENT_COMMANDS`]).
    fn refuse_unsupported_model_events(&self, model: &model::ScientificModel) -> Result<()> {
        // Which fits are verified is one table (`mantra_fit::model_events_support`), read where
        // the fit's settings are known.
        if !model.model_events.is_empty()
            && !MODEL_EVENT_COMMANDS.contains(&self.command)
            && !QSP_MODEL_EVENT_COMMANDS.contains(&self.command)
        {
            anyhow::bail!(
                "`mantra {}` does not support a model with `model_events` rules (issue #194): it \
                 would run the model without the events they generate. The commands that support \
                 them are {}, and `mantra qsp` (docs/model-events.md)",
                self.command,
                MODEL_EVENT_COMMANDS.join(", ")
            );
        }
        Ok(())
    }

    /// Issue #212: a command not taught a FREM model's joint objective refuses one by name
    /// rather than run its response model without the covariate density ([`FREM_COMMANDS`]).
    fn refuse_unsupported_frem(&self, model: &model::ScientificModel) -> Result<()> {
        // Baseline covariates add the joint covariate density, which only these commands are
        // taught; a trajectory's measurements are ordinary observations of its endpoint.
        if model
            .frem
            .as_ref()
            .is_some_and(model::frem::FremDeclaration::models_baseline_covariates)
            && !FREM_COMMANDS
                .iter()
                .any(|command| self.command == *command || self.command.starts_with("frem-"))
        {
            anyhow::bail!(
                "`mantra {}` does not support a FREM model (issue #212): it would evaluate the \
                 response model without the joint covariate density. The commands that support \
                 FREM are {} (docs/frem.md)",
                self.command,
                FREM_COMMANDS.join(", ")
            );
        }
        Ok(())
    }

    /// The model/data unit boundary (issue #71): the event document's canonical units are compared
    /// with the unit contract the compiled model implies, so `L/h` clearance against events recorded
    /// in minutes is an error rather than a silently wrong scale. `load` is the one place every
    /// command that combines a model with events funnels through, so the check runs once here.
    /// A document that declares no canonical units has nothing to compare them with; the units its
    /// covariates declare are still compared with the model's input ports (issue #34).
    fn check_event_units(
        &self,
        package: &model::ModelPackage,
        document: &data::CanonicalEventDocument,
    ) -> Result<()> {
        let plan = package.compile().map_err(anyhow::Error::msg)?;
        // The one compilation every model-and-events command makes, so a notice is said once.
        self.warn_compilation_notices(&plan);
        engine::unit_boundary::validate_events_against_plan(&plan, document)
            .map(drop)
            .map_err(anyhow::Error::msg)
    }

    /// Compiles `package` and validates every covariate id the resulting plan reads, and (issue
    /// #211) every occasion rule's series/tag references, against `population`'s declarations:
    /// `compile()` alone cannot make either check — model and data are separate artifacts, exactly
    /// like an `Endpoint` id — so every command that combines a compiled plan with a loaded
    /// population goes through this instead of a bare `package.compile()`, the same way
    /// `apply_held_request` is the shared `--held-request` entry point every command with that flag
    /// funnels through. Also sets `series_backed_covariates` (the population-level, subject-
    /// independent id -> series mapping) on the returned plan, once, so every per-subject evaluator
    /// downstream (`simulate_subject`, diagnostics, every `information` kind) sees it without
    /// recomputing the classification itself.
    fn compile_checked(
        &self,
        package: &model::ModelPackage,
        population: &data::SegmentedPopulation,
    ) -> Result<model::ExecutableModelPlan> {
        let _phase = self.progress.phase("compile");
        let plan = package.compile().map_err(anyhow::Error::msg)?;
        // An inferred block (issue #293) reads no series or tag: it has no rule to check.
        if let Some(model::OccasionBoundaries::Observed(rule)) = plan
            .occasion_block
            .as_ref()
            .map(|occasion_block| &occasion_block.boundaries)
        {
            engine::occasions::validate_rule_against_declarations(rule, &population.declarations)
                .map_err(anyhow::Error::msg)?;
        }
        self.refuse_unsupported_frem(&plan.model)?;
        let plan =
            engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
                .map_err(anyhow::Error::msg)?;
        self.warn_smooth_covariate_approximation(&plan);
        if !plan.model_events.is_empty() {
            *self.model_events.borrow_mut() = Some((package.clone(), population.clone()));
        }
        Ok(plan)
    }

    /// The counts of the events a run's model rules generated (issue #194), for the result being
    /// written: resolved at the estimates in a fit result's `model`, else at the package's values,
    /// with each subject's random effects at the conditional modes the result lists (zero where it
    /// lists none). A subject whose schedule is refused is counted, with the reason.
    fn model_event_summary(
        &self,
        document: &Value,
    ) -> Option<engine::model_events::ModelEventSummary> {
        // A simulation records each replicate's generated events itself (`SimulationReport::
        // model_events`), and a predictive check compares those replicates: counts at one set of
        // values would describe none of them, and in a simulation they took the typed field's key
        // (issue #399). Nor would they describe a surface's points, a metric's draws or an output's
        // declared effects (issue #512): a metric's certificate lists the instants it was cut at.
        if matches!(
            self.command,
            "model-events"
                | "simulate"
                | "vpc"
                | "outputs"
                | "metrics"
                | "explore"
                | "explore-sensitivity"
        ) {
            return None;
        }
        let guard = self.model_events.borrow();
        let (package, population) = guard.as_ref()?;
        let mut fitted = None;
        // A first-order stage result keeps its estimates and modes in its payload (issue #326).
        let result = document.pointer("/payload/result");
        if let Some(model) = document
            .get("model")
            .or_else(|| result.and_then(|result| result.get("model")))
            .and_then(|m| serde_json::from_value::<model::ScientificModel>(m.clone()).ok())
        {
            fitted = Some(fitted::with_fitted_model(package, &model));
        }
        let evaluated_at = if fitted.is_some() {
            "the fit's estimates"
        } else {
            "the package's values"
        };
        let package = fitted.as_ref().unwrap_or(package);
        let plan = package.compile().ok()?;
        let plan =
            engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
                .ok()?;
        let evaluation = document.get("population_evaluation").unwrap_or(document);
        let mut modes = evaluation
            .get("subjects")
            .map(modes_by_class)
            .unwrap_or_default();
        // The conditional first-order law's modes (issue #326, decision gate 6).
        let conditional = result
            .and_then(|result| result.get("conditional_modes"))
            .filter(|modes| modes.as_array().is_some_and(|modes| !modes.is_empty()));
        modes.extend(conditional.map(modes_by_class).unwrap_or_default());
        let trace =
            engine::model_events::trace_population_by_class(&plan, population, &|id, class| {
                mode_in(&modes, id, class)
            })
            .ok()?;
        // Decision gate 6 (issue #326): the conditional first-order law linearizes at each
        // subject's mode and reads its residual variance at eta = 0, so a subject whose decisions
        // differ between the two is named; the first-order law decides at eta = 0 by definition.
        let first_order = document.pointer("/payload/kind").and_then(Value::as_str)
            == Some("first_order_gaussian");
        let decision_differences = if conditional.is_some() {
            let at_zero =
                engine::model_events::trace_population(&plan, population, &Default::default())
                    .ok()?;
            Some(engine::model_events::decision_differences(&at_zero, &trace))
        } else {
            None
        };
        let objective = document
            .get("objective_name")
            .or_else(|| evaluation.get("objective_name"))
            .or_else(|| document.get("objective"))
            .filter(|value| value.is_string())
            .cloned();
        let random_effects = if modes.is_empty() {
            "zero"
        } else {
            "the conditional modes the result lists"
        };
        let objective = objective
            .as_ref()
            .and_then(Value::as_str)
            .map(str::to_string);
        let mut summary = trace.summary(evaluated_at, random_effects, objective);
        if let Some(differences) = decision_differences {
            summary.decisions = Some(
                "the law linearizes at each subject's mode and reads its residual variance at \
                 eta = 0; `decision_differences` names each subject whose decisions differ \
                 between the two (issue #326)"
                    .into(),
            );
            summary.decision_differences = Some(differences);
        } else if first_order {
            summary.decisions =
                Some("made at eta = 0 for every subject: the first-order law's own".into());
        }
        Some(summary)
    }

    /// Issue #92: a model whose execution backend compilation inferred runs, but by a different
    /// algorithm from the one its kind usually uses, so each such choice is said on stderr once per
    /// command, by [`check_event_units`]; `inspect-model` and a run bundle carry the structured
    /// notice.
    fn warn_compilation_notices(&self, plan: &model::ExecutableModelPlan) {
        for notice in plan.compilation_notices() {
            // `--generic-ode-backend integrator` overrides the backend this notice announces.
            if notice.code == model::CompilationNoticeCode::ProvedAffineMatrixExponentialBackend
                && self.backend != model::GenericOdeBackendChoice::Auto
            {
                continue;
            }
            self.frontend.warning(&notice.message());
        }
    }

    /// What `inspect-model` reports about how a package executes (issue #92): each compiled
    /// component's authored kind and resolved backend, and the notices compilation made. A
    /// `generic_ode` component also says whether its dynamics were proved affine in its state, or why
    /// not (issue #139).
    fn execution_summary(&self, plan: &model::ExecutableModelPlan) -> serde_json::Value {
        let kernel = &plan.kernel;
        let mut component = json!({
            "id": kernel.id().0,
            "authored_kind": kernel.kind_name(),
            "resolved_backend": kernel
                .resolved_backend()
                .map(model::ExecutionBackend::name),
        });
        if let Some(analysis) = plan.generic_ode_affine_state() {
            component["affine_in_state"] = json!(analysis.summary());
            // The feed-forward affine block `--generic-ode-backend affine_split` solves in closed
            // form (issue #437), where there is one.
            if let (Some(split), model::CompiledComponent::GenericOde(ode)) =
                (plan.generic_ode_affine_split(), &plan.kernel)
            {
                if let Some(summary) = split.summary(&ode.compartments) {
                    component["affine_split"] = json!(summary);
                }
            }
            // A verified reaction declaration and its conserved moieties (issue #329).
            if let model::CompiledComponent::GenericOde(ode) = &plan.kernel {
                if let Some(reactions) = &ode.reactions {
                    component["reactions"] = reactions.summary(&ode.compartments);
                }
                // The delayed reads and declared histories (issue #22, DDE slice 1).
                if let Some(delays) = &ode.delays {
                    component["delays"] = delays.summary(&ode.compartments);
                }
                // An index-one algebraic part (issue #22): each variable and the constraint the
                // compiler matched it to, solved by elimination wherever the dynamics run.
                if let Some(algebraic) = &ode.algebraic {
                    component["algebraic"] = algebraic.summary();
                }
                // Declared process noise (issue #22, SDE slice 1) and how the plan is scored.
                if let Some(process_noise) = &ode.process_noise {
                    component["process_noise"] = process_noise.summary(&ode.compartments);
                }
            }
            // What this invocation runs, after `--generic-ode-backend` (issue #139).
            component["executes_on"] = json!(plan
                .generic_ode_backend(self.backend)
                .map(|backend| model::ExecutionBackend::from(backend).name()));
        }
        json!({
            "components": [component],
            "notices": plan.compilation_notices(),
        })
    }

    /// Issue #271: a fit writes a JSON result, so a finding of its conditional-Hessian audit would
    /// reach nobody who did not open it. Every `fit*` command also says it on stderr.
    fn warn_conditional_hessian_audit(&self, audit: Option<&fit::ConditionalHessianAudit>) {
        if let Some(audit) = audit {
            self.frontend.warning(&audit.message);
        }
    }

    /// A fit kept with its uncertainty unavailable (issue #323): the named error on stderr, and
    /// one failure in the run's progress, so a job or project attempt reads the run as partial.
    fn warn_uncertainty_unavailable(&self, reason: Option<&str>) {
        if let Some(reason) = reason {
            self.frontend.warning(&format!(
                "the fit is kept, but its parameter uncertainty is unavailable: {reason} (issue \
                 #323; `uncertainty_unavailable` in the result)"
            ));
            self.progress.failures("uncertainty_unavailable", 1);
        }
    }

    /// Issue #60, Stage 3: `one_compartment_linear`/`mammillary_linear` have no continuously-varying-
    /// coefficient solution form, so a `smooth`-imputed series-backed covariate is resampled at every
    /// event time instead of evaluated truly continuously (`merged_series_breakpoints_with_smooth_resampling`)
    /// — a genuine, named approximation, not a silent one. `generic_ode` needs no warning: it evaluates
    /// the interpolation continuously inside the ODE right-hand side. A no-op for every model that
    /// reads no smooth-imputed covariate, or that reads one only through `generic_ode`.
    fn warn_smooth_covariate_approximation(&self, plan: &model::ExecutableModelPlan) {
        if engine::covariates::has_smooth_series_covariate(plan)
            && !matches!(plan.kernel, model::CompiledComponent::GenericOde(_))
        {
            self.frontend.warning(
                "this model's structural kernel has no continuously-varying-coefficient \
solution form, so its `smooth`-imputed series-backed covariate is only resampled at each \
subject's own event times, not evaluated truly continuously (issue #60, Stage 3) — use \
generic_ode for an exact continuous evaluation.",
            );
        }
    }
}

/// Loads and applies a `--held-request` flag (issue #199), shared by every CLI entry point that
/// accepts one (`fit`, `simulate`, `evaluate-population`, `diagnostics`, `metrics`, and `design`
/// since issue #421, which hand the request on to a parameter-uncertainty report's draws): resolves the request
/// against `package`'s own declared model, then applies it to `plan`. A `None` path is a no-op
/// (`plan` returned unchanged), so every existing caller without the flag is unaffected.
fn apply_held_request(
    plan: model::ExecutableModelPlan,
    package: &model::ModelPackage,
    held_request: Option<&Path>,
) -> Result<(
    model::ExecutableModelPlan,
    Option<model::held::HeldParameterRequest>,
)> {
    let Some(path) = held_request else {
        return Ok((plan, None));
    };
    let request = load_held_parameter_request(path)?;
    let held = model::held::resolve_held_parameters(&package.scientific_model, &request)
        .map_err(anyhow::Error::msg)?;
    let plan = plan
        .with_held_parameters(&held)
        .map_err(anyhow::Error::msg)?;
    Ok((plan, Some(request)))
}

/// Parses `args` (the program name first, as `std::env::args` gives them) exactly as the
/// `mantra` binary does and runs the command (issue #43). A parse failure, `--help` and
/// `--version` included, is an error whose message is clap's rendered text.
pub fn run_args<I, T>(args: I, frontend: &dyn Frontend) -> Result<Exit>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    // Through the attribution parser, so a binding's help carries the credits (issue #427).
    let cli =
        attribution::try_parse_from(args).map_err(|error| anyhow::anyhow!("{}", error.render()))?;
    execute(cli, frontend)
}

/// Runs a parsed invocation, writing `--solver-telemetry` (when given) even when the command
/// fails: a solve that ran out of step budget is exactly the case whose step counts are worth
/// seeing.
///
/// Live status (issue #76) is resolved here, before any input is read: a refused destination or
/// a progress file that cannot be created fails before any work, and the run's last status line
/// is written before this returns, on success and on error alike.
pub fn execute(cli: Cli, frontend: &dyn Frontend) -> Result<Exit> {
    // An interactive command takes the terminal over itself: no status line is started for it
    // and no input is read here.
    if let Command::Ui { args } = &cli.command {
        return frontend.launch_interactive("ui", args);
    }
    // `mantra dsl fit` is a build and then the fit it prints, which shows its own status.
    #[cfg(feature = "model-text")]
    if let Command::Dsl {
        action: dsl_cli::DslCommand::Fit(fit),
        ..
    } = &cli.command
    {
        let dry_run = fit.dry_run;
        return dsl_fit::run(cli, frontend, dry_run);
    }
    // `mantra status` reads other runs' snapshots (issue #417): it shows no status of its own
    // and keeps no snapshot.
    if let Command::Status {
        pid,
        follow,
        format,
    } = &cli.command
    {
        status_cli::status(frontend, *pid, *follow, *format)?;
        return Ok(Exit::Success);
    }
    let (command, stdout_payload) = cli.command.invocation();
    let host = frontend.progress_host();
    let resolved = progress::resolve(
        &cli.progress,
        stdout_payload,
        &frontend.streams(),
        host.is_some(),
    )
    .map_err(anyhow::Error::msg)?;
    // Issue #417: the run's latest status, kept where `mantra status` reads it. `mantra status`
    // itself keeps none.
    let snapshot = cli
        .progress
        .keeps_status_snapshot(frontend.owns_process())
        .then(|| progress::SnapshotTarget {
            dir: progress::snapshot::status_dir(),
            interval: cli.progress.interval(),
        });
    if snapshot.is_some() && frontend.owns_process() {
        progress::snapshot::install_dump_signals();
    }
    let reporter = progress::Reporter::start(resolved, command, host, snapshot)?;
    let guarded = progress::Guarded {
        inner: frontend,
        reporter: &reporter,
    };
    let frontend: &dyn Frontend = if reporter.is_running() {
        &guarded
    } else {
        frontend
    };
    let solver_telemetry = cli.solver_telemetry.clone();
    // The command's own work is what `--solver-telemetry` counts, on every thread it fans out to.
    let recorder = solver_telemetry
        .as_ref()
        .map(|_| engine::telemetry::Recorder::new());
    let device = device::requested(&cli)?;
    let work = || match reporter.observer() {
        Some(observer) => {
            mantra_api::exec::progress::observe(observer, || run(cli, frontend, &reporter, None))
        }
        None => run(cli, frontend, &reporter, None),
    };
    let observed = || match &device {
        Some(device) => {
            let outcome = device.run(work);
            let ended = device::ended(device);
            frontend.note(&device::account(&ended));
            frontend.device_ended(&ended);
            outcome
        }
        None => work(),
    };
    let outcome = match &recorder {
        Some(recorder) => recorder.run(observed),
        None => observed(),
    };
    let outcome = match (solver_telemetry, &recorder) {
        (Some(path), Some(recorder)) => {
            write_json_file(&recorder.snapshot(), path.as_path()).and(outcome)
        }
        _ => outcome,
    };
    reporter.finish(match &outcome {
        Ok(Exit::Success) => reporter.completed_outcome(),
        Ok(Exit::Failure) => progress::Outcome::Failed("the command reported a failure".into()),
        Err(error) => progress::Outcome::Failed(error.to_string()),
    });
    if outcome.is_ok() {
        frontend.completed(&reporter.completion());
    }
    outcome
}

fn run(
    cli: Cli,
    frontend: &dyn Frontend,
    reporter: &progress::Reporter,
    preview: Option<&preview::Sink>,
) -> Result<Exit> {
    let generic_ode_solver = generic_ode_solver_policy_from_cli(&cli)?;
    let record_run = match (&cli.record_run, &cli.attempt) {
        (Some(project), Some(attempt)) => Some((
            project.clone(),
            mantra_api::jobs::JobId::parse(attempt).map_err(anyhow::Error::msg)?,
        )),
        _ => None,
    };
    let model_source =
        macro_cli::ModelSourceFiles::for_command(&cli.command, record_run.is_some())?;
    #[cfg(feature = "model-text")]
    let build_record = build_record::BuildRecordFiles::for_command(
        &cli.command,
        &frontend.environment().cli_args,
        record_run.is_some(),
    )?;
    let ctx = &Ctx {
        frontend,
        backend: generic_ode_solver.backend,
        names_a_solver: names_a_solver(&cli),
        progress: reporter,
        record_run,
        command: cli.command.invocation().0,
        exclude_zero_variance: cli.command.zero_variance().exclude_zero_variance_records,
        zero_variance: std::cell::RefCell::new(None),
        entry_law: cli.command.entry_law(),
        entry_law_record: std::cell::RefCell::new(None),
        model_source,
        stage_request: std::cell::RefCell::new(None),
        #[cfg(feature = "model-text")]
        build_record,
        model_events: std::cell::RefCell::new(None),
        preview,
    };
    match cli.command {
        Command::GenerateEvents {
            request,
            model,
            resample_from,
            output,
            report_output,
        } => {
            generate_events(
                ctx,
                &request,
                model.as_deref(),
                resample_from.as_deref(),
                output.as_deref(),
                report_output.as_deref(),
            )?;
        }
        Command::BindData {
            source,
            binding,
            adppk_request,
            output,
            report_output,
            unit_definitions,
            provenance_output,
            resolved_binding_output,
            normalized_output,
        } => {
            let source_bytes =
                fs::read(&source).with_context(|| format!("read {}", source.display()))?;
            if let Some(request) = adppk_request {
                bind_adppk(
                    ctx,
                    &source_bytes,
                    &request,
                    unit_definitions.as_deref(),
                    AdppkOutputs {
                        events: output.as_deref(),
                        report: report_output.as_deref(),
                        provenance: provenance_output.as_deref(),
                        resolved_binding: resolved_binding_output.as_deref(),
                        normalized: normalized_output.as_deref(),
                    },
                )?;
                return Ok(Exit::Success);
            }
            let binding = binding.context("bind-data needs --binding or --adppk-request")?;
            let binding_bytes =
                fs::read(&binding).with_context(|| format!("read {}", binding.display()))?;
            let definitions = unit_definitions
                .as_deref()
                .map(read_json::<types::unit_definitions::UnitDefinitions>)
                .transpose()?;
            let outcome = data::bind_csv_profile_bytes_with_definitions(
                &binding_bytes,
                &source_bytes,
                definitions.as_ref(),
            );
            if let Some(report_output) = report_output.as_deref() {
                ctx.write_json(&outcome.report, Some(report_output))?;
            }
            match outcome.document {
                Some(document) => ctx.write_json(&document, output.as_deref())?,
                None => anyhow::bail!(
                    "data binding failed: {}",
                    outcome
                        .report
                        .diagnostics
                        .first()
                        .map(|diagnostic| diagnostic.message.as_str())
                        .unwrap_or("unknown binding failure")
                ),
            }
        }
        Command::ValidateData { events, output } => {
            let events = load_events(&events)?;
            let population =
                data::compile_event_document(&events.document).map_err(anyhow::Error::msg)?;
            ctx.write_json(&population, output.as_deref())?;
        }
        Command::InspectModel {
            model: source,
            output,
        } => {
            let bytes = fs::read(&source).with_context(|| format!("read {}", source.display()))?;
            let loaded = model::load_model_package(&bytes).map_err(anyhow::Error::msg)?;
            let migration = loaded.migration;
            let package = loaded.package;
            let plan = package.compile().map_err(anyhow::Error::msg)?;
            let mut report = json!({"schema_version":package.schema_version,"scientific_model":package.scientific_model.id,"semantic_hash":package.semantic_hash().map_err(anyhow::Error::msg)?,"capability_requirements":package.capability_requirements,"migration":migration,"random_effect_transforms":package.scientific_model.random_effect_transforms,"mu_reference":plan.mu_reference,"reads":clock_reads(&plan),"execution":ctx.execution_summary(&plan)});
            if let Some(units) = unit_summary(&plan).map_err(anyhow::Error::msg)? {
                report["units"] = units;
            }
            // Each parameter relation (issue #98) as compiled: its members, auxiliary and map.
            if !plan.parameter_relations.is_empty() {
                report["parameter_relations"] = json!(plan.parameter_relations);
            }
            // Each network (issue #56): its shape, its free parameters and its distinct calls.
            if !plan.networks.is_empty() {
                report["networks"] = network_summary(&package.scientific_model, &plan);
            }
            // Each spatial field (issue #22): its mesh and its sensors' observation operators.
            if !plan.spatial_fields.is_empty() {
                report["spatial_fields"] = spatial_field_summary(&plan);
            }
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::SpatialRefinement {
            model: source,
            events,
            sd_fraction,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let plan = package.compile().map_err(anyhow::Error::msg)?;
            let report = engine::spatial_refinement::spatial_refinement_check(
                &plan,
                &population.subjects,
                generic_ode_solver,
                sd_fraction,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::Compose {
            composition,
            children,
            output,
            record,
            check,
        } => {
            let bytes = fs::read(&composition)
                .with_context(|| format!("read {}", composition.display()))?;
            let document: model::composition::document::ModelComposition =
                serde_json::from_slice(&bytes)
                    .with_context(|| format!("parse {}", composition.display()))?;
            let mut packages = std::collections::BTreeMap::new();
            for child in &children {
                let (namespace, path) = child
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("--child takes NAMESPACE=PATH, got {child}"))?;
                let bytes = fs::read(path).with_context(|| format!("read {path}"))?;
                let package = model::load_model_package(&bytes)
                    .map_err(anyhow::Error::msg)?
                    .package;
                if packages.insert(namespace.to_string(), package).is_some() {
                    anyhow::bail!("--child names namespace {namespace} more than once");
                }
            }
            let flattened = model::composition::flatten::flatten(&document, &packages)
                .map_err(anyhow::Error::msg)?;
            let rendered = serde_json::to_string_pretty(&flattened.package)? + "\n";
            if check {
                let committed = fs::read_to_string(&output)
                    .with_context(|| format!("read {}", output.display()))?;
                if committed != rendered {
                    anyhow::bail!(
                        "{} is not what the composition flattens to; rerun mantra compose",
                        output.display()
                    );
                }
            } else {
                fs::write(&output, rendered)
                    .with_context(|| format!("write {}", output.display()))?;
                if let Some(path) = record {
                    ctx.write_json(&flattened.record, Some(&path))?;
                }
            }
        }
        Command::ComposeStage {
            request,
            composition,
            children,
            events,
            upstream_fit,
            out_dir,
        } => {
            let request: fit::composition_stage::CompositionStageRequest =
                serde_json::from_slice(&fs::read(&request)?)
                    .with_context(|| format!("parse {}", request.display()))?;
            let document: model::composition::document::ModelComposition =
                serde_json::from_slice(&fs::read(&composition)?)
                    .with_context(|| format!("parse {}", composition.display()))?;
            let mut packages = std::collections::BTreeMap::new();
            for child in &children {
                let (namespace, path) = child
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("--child takes NAMESPACE=PATH, got {child}"))?;
                let package = model::load_model_package(&fs::read(path)?)
                    .map_err(anyhow::Error::msg)?
                    .package;
                packages.insert(namespace.to_string(), package);
            }
            let events: Value = serde_json::from_slice(&fs::read(&events)?)?;
            let upstream: Option<fit::FitResult> =
                upstream_fit.as_deref().map(read_fit_result).transpose()?;
            let stage = fit::composition_stage::build_stage(
                &request,
                &document,
                &packages,
                &events,
                upstream.as_ref(),
            )
            .map_err(anyhow::Error::msg)?;
            fs::create_dir_all(&out_dir)?;
            ctx.write_json(&stage.package, Some(&out_dir.join("model.json")))?;
            ctx.write_json(&stage.events, Some(&out_dir.join("events.json")))?;
            if let Some(held) = &stage.held {
                ctx.write_json(held, Some(&out_dir.join("held.json")))?;
            }
            ctx.write_json(&stage.record, Some(&out_dir.join("stage.json")))?;
        }
        Command::ComposeRebindEvents {
            events,
            model: flattened,
            output,
        } => {
            let package = model::load_model_package(
                &fs::read(&flattened).with_context(|| format!("read {}", flattened.display()))?,
            )
            .map_err(anyhow::Error::msg)?
            .package;
            let mut document: serde_json::Value = serde_json::from_slice(
                &fs::read(&events).with_context(|| format!("read {}", events.display()))?,
            )?;
            let model = &package.scientific_model;
            let qualify = |names: Vec<String>, bare: &str, what: &str| -> anyhow::Result<String> {
                if names.iter().any(|n| n == bare) {
                    return Ok(bare.to_string());
                }
                let matches: Vec<&String> = names
                    .iter()
                    .filter(|n| n.rsplit_once('.').map(|(_, id)| id) == Some(bare))
                    .collect();
                match matches.as_slice() {
                    [one] => Ok((*one).clone()),
                    [] => anyhow::bail!("{what} {bare} is declared by no child of the composition"),
                    _ => anyhow::bail!(
                        "{what} {bare} is declared by more than one child; write its qualified name"
                    ),
                }
            };
            let endpoints: Vec<String> = model.endpoints.iter().map(|e| e.id.0.clone()).collect();
            let compartments: Vec<String> = match &model.components[0] {
                model::StructuralComponent::GenericOde { compartments, .. } => {
                    compartments.iter().map(|c| c.0.clone()).collect()
                }
                _ => Vec::new(),
            };
            for record in document["records"].as_array_mut().into_iter().flatten() {
                if let Some(endpoint) = record.get("endpoint").and_then(|e| e.as_str()) {
                    let rebound = qualify(endpoints.clone(), endpoint, "endpoint")?;
                    record["endpoint"] = json!(rebound);
                } else if record["kind"]
                    .as_str()
                    .is_some_and(|k| k.contains("observation"))
                    && endpoints.len() > 1
                {
                    anyhow::bail!(
                        "an observation at source row {} names no endpoint, and the composition \
                         has {}",
                        record["source_row"],
                        endpoints.len()
                    );
                }
                if let Some(list) = record
                    .get_mut("compartments")
                    .and_then(|c| c.as_array_mut())
                {
                    for compartment in list {
                        let bare = compartment.as_str().unwrap_or_default().to_string();
                        *compartment = json!(qualify(compartments.clone(), &bare, "compartment")?);
                    }
                }
            }
            ctx.write_json(&document, output.as_deref())?;
        }
        Command::LowerModel {
            model: source,
            output,
            record,
        } => {
            let bytes = fs::read(&source).with_context(|| format!("read {}", source.display()))?;
            let package = model::load_model_package(&bytes)
                .map_err(anyhow::Error::msg)?
                .package;
            let lowered =
                model::composition::lower::lower_package(&package).map_err(anyhow::Error::msg)?;
            if let Some(path) = record {
                ctx.write_json(&lowered.record, Some(&path))?;
            }
            ctx.write_json(&lowered.package, output.as_deref())?;
        }
        Command::Units {
            from,
            to,
            unit_definitions,
        } => {
            let definitions = match &unit_definitions {
                None => None,
                Some(path) => Some(
                    read_json::<types::unit_definitions::UnitDefinitions>(path)?
                        .resolve()
                        .map_err(anyhow::Error::msg)?,
                ),
            };
            let describe = |symbol: &str| {
                let read = types::Unit::new(symbol).and_then(|_| match &definitions {
                    None => Ok((types::Unit::new(symbol)?.signature()?, Vec::new())),
                    Some(d) => d.read(symbol).map(|r| (r.signature, r.ignored_annotations)),
                });
                match read {
                    Ok((signature, ignored)) => {
                        let mut out = json!({
                            "symbol": symbol,
                            "valid": true,
                            "dimension": signature.dimension().to_string(),
                            "scale": signature.scale(),
                            "dimensionless": signature.is_dimensionless(),
                        });
                        if definitions.is_some() {
                            out["substances"] = json!(signature.substances());
                            out["ignored_annotations"] = json!(ignored);
                        }
                        out
                    }
                    Err(error) => {
                        json!({"symbol": symbol, "valid": false, "error": error.to_string()})
                    }
                }
            };
            let mut report = json!({"from": describe(&from)});
            if let Some(d) = &definitions {
                report["unit_definitions"] = json!(d.digest());
            }
            if let Some(to) = &to {
                report["to"] = describe(to);
                let both = match &definitions {
                    None => types::Unit::new(from.as_str())
                        .and_then(|a| a.signature())
                        .and_then(|a| Ok((a, types::Unit::new(to.as_str())?.signature()?))),
                    Some(d) => d.signature(&from).and_then(|a| Ok((a, d.signature(to)?))),
                };
                if let Ok((a, b)) = both {
                    let commensurable = a.is_commensurable(&b);
                    report["commensurable"] = json!(commensurable);
                    report["factor"] = json!(commensurable.then(|| a.scale() / b.scale()));
                }
                if let Some(d) = &definitions {
                    match d.conversion(&from, to) {
                        Ok(conversion) => report["conversion"] = json!(conversion),
                        Err(error) => report["conversion_error"] = json!(error.to_string()),
                    }
                }
            }
            ctx.write_json(&report, None)?;
        }
        Command::InspectOccasions {
            model: source,
            events,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let report = engine::occasions::build_occasion_schedule_report(
                &package.scientific_model,
                &population,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::InspectSegmentation {
            model: source,
            events,
            segmentation_request,
            ordered_time,
            agq_nodes,
            top,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            if let Some(path) = ordered_time {
                let request: engine::ordered_time::OrderedTimeRequest = read_json(&path)?;
                let document = load_events(&events)?.document;
                let time_unit = document
                    .units
                    .as_ref()
                    .map(|u| u.time.clone())
                    .ok_or_else(|| anyhow::anyhow!("the events declare no time unit"))?;
                let approximation = match agq_nodes {
                    None => model::MarginalApproximation::LaplaceContinuous,
                    Some(n) => {
                        model::MarginalApproximation::from_nodes(n).map_err(anyhow::Error::msg)?
                    }
                };
                let report = engine::ordered_time::ordered_time_report(
                    &package,
                    &population,
                    &request,
                    &time_unit,
                    &model::RuntimePolicy {
                        generic_ode_solver,
                        ..model::RuntimePolicy::default()
                    },
                    approximation,
                )
                .map_err(anyhow::Error::msg)?;
                ctx.write_json(&report, output.as_deref())?;
                return Ok(Exit::Success);
            }
            let segmentation_request = segmentation_request.expect("clap requires one");
            let plan = ctx.compile_checked(&package, &population)?;
            let request = engine::segmentation::SegmentationRequest::from_slice(
                &std::fs::read(&segmentation_request).with_context(|| {
                    format!(
                        "read segmentation request {}",
                        segmentation_request.display()
                    )
                })?,
            )
            .map_err(anyhow::Error::msg)?;
            let report = information::segmentation_report::segmentation_report(
                &plan,
                &population,
                &request,
                &model::RuntimePolicy {
                    generic_ode_solver,
                    ..model::RuntimePolicy::default()
                },
                top,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::Imm {
            model: source,
            events,
            imm_request,
            support_distribution,
            threads,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let read = posterior_cli::read_support_distribution(&package, &support_distribution)?;
            let request: engine::imm::ImmRequest = read_json(&imm_request)?;
            anyhow::ensure!(
                request.support_digest == read.digest,
                "the IMM request names support {} but {} is {} (issue #293)",
                request.support_digest,
                support_distribution.display(),
                read.digest
            );
            let mut fitted = package.clone();
            fitted.scientific_model = read.fit.model.clone();
            let plan = ctx.compile_checked(&fitted, &population)?;
            let effects: Vec<String> = plan.eta_ids.iter().map(|id| id.0.clone()).collect();
            anyhow::ensure!(
                read.fit.effects == effects,
                "the support's effects {:?} are not the plan's {:?} (issue #293)",
                read.fit.effects,
                effects
            );
            let support = engine::imm::ImmSupport {
                points: read.fit.support.iter().map(|p| p.eta.clone()).collect(),
                weights: read.fit.support.iter().map(|p| p.weight).collect(),
            };
            let _phase = ctx.progress.phase("imm");
            let report = engine::imm::run_imm(
                &plan,
                &population,
                &support,
                &request,
                generic_ode_solver,
                threads,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.progress
                .failures("failed_subjects", report.failed_subjects.len());
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::ModelEvents {
            model: source,
            events,
            random_effects,
            fit: fit_path,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let (package, fitted_estimates) = match &fit_path {
                Some(path) => {
                    let (package, record, _) = fitted::apply_fit(&package, path)?;
                    (package, Some(record))
                }
                None => (package, None),
            };
            let plan = ctx.compile_checked(&package, &population)?;
            anyhow::ensure!(
                !plan.model_events.is_empty(),
                "the model declares no `model_events` rules (issue #194)"
            );
            let random_effects: std::collections::BTreeMap<String, Vec<f64>> = match &random_effects
            {
                Some(path) => read_json(path)?,
                None => Default::default(),
            };
            let mut trace =
                engine::model_events::trace_population(&plan, &population, &random_effects)
                    .map_err(anyhow::Error::msg)?;
            trace.fit = fitted_estimates.map(serde_json::to_value).transpose()?;
            ctx.write_json(&trace, output.as_deref())?;
        }
        Command::Simulate {
            entry_law: _,
            follow_up_ends_at,
            model: source,
            events,
            replicates,
            seed,
            segmentation_request,
            with_variability,
            experiment,
            no_random_effects,
            no_residual_noise,
            sde_step,
            sde_refinement,
            parameter_uncertainty_report,
            allow_unqualified_parameter_uncertainty,
            threads,
            capture_failures,
            fit: fit_path,
            sample_grid,
            sample_grid_endpoint,
            guard_reads,
            supplied_draws,
            posterior_sample,
            support_distribution,
            posterior_subjects,
            posterior_thin,
            held_request,
            output,
            bundle,
            model_source: _,
            overwrite,
        } => {
            let follow_up_ends_at = follow_up_ends_at.map(types::SemanticId);
            let frem_experiment = experiment.as_deref().map(frem_cli::experiment_named);
            // Issue #22: the process-noise grid is runtime policy, declared by the caller.
            let sde_grid = sde_step
                .map(|step| model::process_noise::SdeGrid::new(step, sde_refinement.unwrap_or(0)))
                .transpose()
                .map_err(anyhow::Error::msg)?;
            if let Some(support_path) = support_distribution {
                anyhow::ensure!(
                    sde_grid.is_none(),
                    "--support-distribution does not simulate a plan with process noise (issue \
                     #22, slice 1)"
                );
                anyhow::ensure!(
                    posterior_sample.is_none()
                        && parameter_uncertainty_report.is_none()
                        && fit_path.is_none()
                        && held_request.is_none()
                        && guard_reads.is_none()
                        && supplied_draws.is_none()
                        && posterior_subjects.is_none()
                        && posterior_thin.is_none()
                        && sample_grid.is_none(),
                    "--support-distribution sets every subject's effects from the support and \
                     every parameter from the fit: it is not read with --posterior-sample, \
                     --parameter-uncertainty-report, --fit, --held-request, --guard-reads, \
                     --supplied-draws, --posterior-subjects, --posterior-thin or --sample-grid"
                );
                let (package, population) = ctx.load(&source, &events)?;
                let read = posterior_cli::read_support_distribution(&package, &support_path)?;
                let model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
                let mut fitted = package.clone();
                fitted.scientific_model = read.fit.model.clone();
                let plan = ctx.compile_checked(&fitted, &population)?;
                let (population, _) = ctx.under_entry_law(&plan, population, ctx.entry_law)?;
                let _phase = ctx.progress.phase("simulation");
                let config = engine::SimulationConfig {
                    frem_experiment,
                    follow_up_ends_at,
                    grid_rows: Default::default(),
                    seed: seed.unwrap_or(20260901),
                    replicates,
                    with_random_effects: !no_random_effects,
                    with_residual_noise: !no_residual_noise,
                    run_id: None,
                    capture_failures,
                    generic_ode_solver,
                };
                let policy = model::RuntimePolicy {
                    num_threads: threads,
                    capture_subject_failures: capture_failures,
                    generic_ode_solver,
                    ..model::RuntimePolicy::default()
                };
                let mut report = fit::nonparametric::support_predictive(
                    &read.fit,
                    &plan,
                    &population,
                    &policy,
                    &config,
                    &model_hash,
                )
                .map_err(anyhow::Error::msg)?;
                report.source.stage_result_digest = Some(read.digest.clone());
                report.source.bundle_id = read.bundle_id.clone();
                let failures = report.simulation.failures.len();
                ctx.progress.failures("failed_simulation_tasks", failures);
                if output.is_some() || bundle.is_none() {
                    ctx.write_json(&report, output.as_deref())?;
                }
                if let Some(ref bundle_dir) = bundle {
                    let complete = report.source.completed && failures == 0;
                    let builder = bundle::RunBundleBuilder::new(
                        bundle::new_bundle_id(),
                        "simulate-support-distribution",
                        if complete {
                            bundle::RunBundleStatus::Success
                        } else {
                            bundle::RunBundleStatus::Partial
                        },
                        ctx.frontend.environment(),
                        fs::read(&source)?,
                        fs::read(&events)?,
                        serde_json::to_vec_pretty(&policy)?,
                    )
                    .with_artifact(
                        "configuration",
                        "configuration.json",
                        "simulation_configuration",
                        serde_json::to_vec_pretty(&config)?,
                    )
                    .with_artifact(
                        "simulation",
                        "simulation.json",
                        "support_distribution_simulation_report",
                        serde_json::to_vec_pretty(&report)?,
                    )
                    .with_counts(usize::from(!report.source.completed), failures);
                    let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                    if output.is_none() {
                        ctx.frontend
                            .stdout(&serde_json::to_string_pretty(&manifest)?);
                    }
                }
                return Ok(Exit::Success);
            }
            anyhow::ensure!(
                sde_grid.is_none()
                    || (posterior_sample.is_none() && parameter_uncertainty_report.is_none()),
                "--sde-step simulates a plan with process noise at its point estimates; \
                 --posterior-sample and --parameter-uncertainty-report are not read with it \
                 (issue #22, slice 1)"
            );
            if let Some(sample_path) = posterior_sample {
                anyhow::ensure!(
                    parameter_uncertainty_report.is_none()
                        && fit_path.is_none()
                        && held_request.is_none()
                        && guard_reads.is_none()
                        && supplied_draws.is_none(),
                    "--posterior-sample sets every chart coordinate from a posterior draw, under \
                     the sample's own held request: it is not read with \
                     --parameter-uncertainty-report, --fit, --held-request, --guard-reads or \
                     --supplied-draws"
                );
                anyhow::ensure!(
                    replicates == 1,
                    "--posterior-sample simulates one replicate per draw its thinning rule \
                     selects (--posterior-thin); --replicates is not read with it"
                );
                let request = fit::posterior_sampling::PosteriorPredictiveRequest {
                    subjects: match posterior_subjects.as_deref() {
                        None | Some("new") => fit::posterior_sampling::PredictiveSubjects::New,
                        Some("sampled") => fit::posterior_sampling::PredictiveSubjects::Sampled,
                        Some(other) => anyhow::bail!(
                            "--posterior-subjects is `new` or `sampled`, not `{other}`"
                        ),
                    },
                    thin: posterior_thin.unwrap_or(1),
                };
                let (package, population) = ctx.load(&source, &events)?;
                let read = posterior_cli::read_posterior_sample(&package, &sample_path)?;
                let plan = ctx.compile_checked(&package, &population)?;
                anyhow::ensure!(
                    plan.occasion_block.is_none(),
                    "a posterior sample is of a single-level plan"
                );
                let plan = match &read.sample.held {
                    Some(request) => {
                        let held = model::held::resolve_held_parameters(
                            &package.scientific_model,
                            request,
                        )
                        .map_err(anyhow::Error::msg)?;
                        plan.with_held_parameters(&held)
                            .map_err(anyhow::Error::msg)?
                    }
                    None => plan,
                };
                let (population, _) = ctx.under_entry_law(&plan, population, ctx.entry_law)?;
                let _phase = ctx.progress.phase("simulation");
                let model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
                let (population, sample_grid, grid_rows) = match &sample_grid {
                    Some(text) => {
                        let mut grid =
                            engine::time_grid::TimeGrid::parse(text).map_err(anyhow::Error::msg)?;
                        grid.endpoint = sample_grid_endpoint.clone();
                        let endpoints: Vec<String> =
                            plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
                        let (gridded, recorded, rows) =
                            engine::time_grid::add_time_grid(&population, &grid, &endpoints)
                                .map_err(anyhow::Error::msg)?;
                        (gridded, Some(recorded), rows)
                    }
                    None => {
                        anyhow::ensure!(
                            sample_grid_endpoint.is_none(),
                            "--sample-grid-endpoint names the endpoint of a --sample-grid"
                        );
                        (population, None, Default::default())
                    }
                };
                let config = engine::SimulationConfig {
                    frem_experiment,
                    follow_up_ends_at,
                    grid_rows,
                    seed: seed.unwrap_or(20260901),
                    replicates: 1,
                    with_random_effects: !no_random_effects,
                    with_residual_noise: !no_residual_noise,
                    run_id: None,
                    capture_failures,
                    generic_ode_solver,
                };
                let policy = model::RuntimePolicy {
                    num_threads: threads,
                    capture_subject_failures: capture_failures,
                    generic_ode_solver,
                    ..model::RuntimePolicy::default()
                };
                let mut report = fit::posterior_sampling::posterior_predictive(
                    &read.sample,
                    &read.draws,
                    &plan,
                    &population,
                    &policy,
                    &config,
                    &request,
                    &model_hash,
                )
                .map_err(anyhow::Error::msg)?;
                report.source.stage_result_digest = Some(read.digest.clone());
                report.source.bundle_id = read.bundle_id.clone();
                report.simulation.provenance.sample_grid = sample_grid;
                let failures = report.simulation.failures.len();
                ctx.progress.failures("failed_simulation_tasks", failures);
                if output.is_some() || bundle.is_none() {
                    ctx.write_json(&report, output.as_deref())?;
                }
                if let Some(ref bundle_dir) = bundle {
                    // Complete only for a qualified sample simulated without a failed task.
                    let complete = report.source.qualified && failures == 0;
                    let builder = bundle::RunBundleBuilder::new(
                        bundle::new_bundle_id(),
                        "simulate-posterior-predictive",
                        if complete {
                            bundle::RunBundleStatus::Success
                        } else {
                            bundle::RunBundleStatus::Partial
                        },
                        ctx.frontend.environment(),
                        fs::read(&source)?,
                        fs::read(&events)?,
                        serde_json::to_vec_pretty(&policy)?,
                    )
                    .with_artifact(
                        "configuration",
                        "configuration.json",
                        "simulation_configuration",
                        serde_json::to_vec_pretty(&config)?,
                    )
                    .with_artifact(
                        "simulation",
                        "simulation.json",
                        "posterior_predictive_simulation_report",
                        serde_json::to_vec_pretty(&report)?,
                    )
                    .with_counts(usize::from(!report.source.qualified), failures);
                    let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                    if output.is_none() {
                        ctx.frontend
                            .stdout(&serde_json::to_string_pretty(&manifest)?);
                    }
                }
                return Ok(Exit::Success);
            }
            anyhow::ensure!(
                posterior_subjects.is_none() && posterior_thin.is_none(),
                "--posterior-subjects and --posterior-thin read a --posterior-sample"
            );
            let draws = match (&guard_reads, &supplied_draws) {
                (None, None) => None,
                _ => Some(engine::simulation_draws::DrawsRequest {
                    guard_reads: match guard_reads.as_deref() {
                        None | Some("prediction") => {
                            engine::simulation_draws::GuardReads::Prediction
                        }
                        Some("measured") => engine::simulation_draws::GuardReads::Measured,
                        Some(other) => anyhow::bail!(
                            "--guard-reads is `prediction` or `measured`, not `{other}`"
                        ),
                    },
                    supplied: match &supplied_draws {
                        Some(path) => {
                            Some(serde_json::from_slice(&fs::read(path)?).map_err(|e| {
                                anyhow::anyhow!("{}: not supplied draws: {e}", path.display())
                            })?)
                        }
                        None => None,
                    },
                }),
            };
            anyhow::ensure!(
                draws.is_none() || parameter_uncertainty_report.is_none(),
                "--guard-reads and --supplied-draws are defined for a stochastic simulation at \
                 the package's values, not with --parameter-uncertainty-report"
            );
            anyhow::ensure!(
                sample_grid.is_none() || parameter_uncertainty_report.is_none(),
                "--sample-grid is defined for a stochastic simulation at the package's values, \
                 not with --parameter-uncertainty-report"
            );
            anyhow::ensure!(
                sample_grid.is_some() || sample_grid_endpoint.is_none(),
                "--sample-grid-endpoint names the endpoint of a --sample-grid"
            );
            let (package, population) = ctx.load(&source, &events)?;
            // The entry law of a simulation at a fit's estimates is the fit's own (issue #401): the
            // random effects' variance it carries is of that population. So is the solver a fit
            // chose for itself (issue #476).
            let (package, fitted_estimates, fitted_law, generic_ode_solver) = match &fit_path {
                Some(path) => {
                    let fitted = fitted::read_fitted_for(&package, path)?;
                    let law = fitted
                        .fit
                        .single_level()
                        .and_then(|fit| fit.entry_law.as_ref())
                        .map(|record| record.law);
                    let solver = ctx.the_fits_solver(generic_ode_solver, fitted.fit.execution());
                    (
                        fitted::with_fitted_model(&package, fitted.fit.model()),
                        Some(fitted.record),
                        law,
                        solver,
                    )
                }
                None => (package, None, None, generic_ode_solver),
            };
            if let (Some(given), Some(fitted)) = (ctx.entry_law, fitted_law) {
                anyhow::ensure!(
                    given == fitted,
                    "--entry-law {} is not the law the fit was made under ({}): its estimates are \
                     of that population (issue #401)",
                    given.name(),
                    fitted.name()
                );
            }
            let plan = ctx.compile_checked(&package, &population)?;
            let (population, _) =
                ctx.under_entry_law(&plan, population, ctx.entry_law.or(fitted_law))?;
            engine::frem::experiment_for(&plan, frem_experiment).map_err(anyhow::Error::msg)?;
            let _phase = ctx.progress.phase("simulation");
            let (plan, held_request_document) =
                apply_held_request(plan, &package, held_request.as_deref())?;
            let model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
            // Issue #184: an occasion-block model runs through the occasion-aware sibling of
            // every branch below instead of being rejected outright; every other CLI arg is
            // unchanged either way.
            let occasion_aware = plan.occasion_block.is_some();
            anyhow::ensure!(
                sde_grid.is_none() || plan.process_noise().is_some(),
                "--sde-step is the Euler-Maruyama grid of a plan whose generic_ode declares \
                 process_noise (issue #22); this plan declares none"
            );
            // Issue #421: a single-level report records the held set its draws were made under;
            // an occasion-level one does not, so the two flags stay apart there.
            anyhow::ensure!(
                !occasion_aware || held_request.is_none() || parameter_uncertainty_report.is_none(),
                "--held-request is not supported together with an occasion-level \
                 --parameter-uncertainty-report"
            );
            if let Some(uncertainty_path) = parameter_uncertainty_report {
                let policy = model::RuntimePolicy {
                    num_threads: threads,
                    capture_subject_failures: capture_failures,
                    generic_ode_solver,
                    ..model::RuntimePolicy::default()
                };
                struct SimulateUncertaintyOutcome {
                    report_kind: &'static str,
                    qualified: bool,
                    failures: usize,
                    artifacts: Vec<SimulateBundleArtifact>,
                }
                let outcome = if occasion_aware {
                    let uncertainty: fit::OccasionParameterUncertaintyReport =
                        read_json(&uncertainty_path)?;
                    let config = fit::OccasionUncertaintySimulationConfig {
                        simulation: engine::SimulationConfig {
                            frem_experiment,
                            follow_up_ends_at,
                            grid_rows: Default::default(),
                            seed: seed.unwrap_or(20260901),
                            replicates,
                            with_random_effects: !no_random_effects,
                            with_residual_noise: !no_residual_noise,
                            run_id: None,
                            capture_failures,
                            generic_ode_solver,
                        },
                        allow_unqualified_parameter_uncertainty,
                    };
                    let mut report = fit::simulate_occasion_population_with_uncertainty_report(
                        &package,
                        &population,
                        &policy,
                        &config,
                        &uncertainty,
                    )
                    .map_err(anyhow::Error::msg)?;
                    report.simulation.provenance.fitted_estimates = fitted_estimates.clone();
                    let artifacts = vec![
                        SimulateBundleArtifact {
                            name: "configuration",
                            path: "configuration.json",
                            kind: "occasion_uncertainty_simulation_configuration",
                            bytes: serde_json::to_vec_pretty(&config)?,
                        },
                        SimulateBundleArtifact {
                            name: "parameter-uncertainty",
                            path: "parameter-uncertainty.json",
                            kind: "occasion_parameter_uncertainty_report",
                            bytes: serde_json::to_vec_pretty(&uncertainty)?,
                        },
                        SimulateBundleArtifact {
                            name: "simulation",
                            path: "simulation.json",
                            kind: "occasion_parameter_uncertainty_simulation_report",
                            bytes: serde_json::to_vec_pretty(&report)?,
                        },
                    ];
                    let qualified = report.source.qualified;
                    let failures = report.simulation.failures.len();
                    ctx.progress.failures("failed_simulation_tasks", failures);
                    if output.is_some() || bundle.is_none() {
                        ctx.write_json(&report, output.as_deref())?;
                    }
                    SimulateUncertaintyOutcome {
                        report_kind: "simulate-occasion-with-parameter-uncertainty",
                        qualified,
                        failures,
                        artifacts,
                    }
                } else {
                    let uncertainty: fit::ParameterUncertaintyReport =
                        read_json(&uncertainty_path)?;
                    let config = fit::UncertaintySimulationConfig {
                        simulation: engine::SimulationConfig {
                            frem_experiment,
                            follow_up_ends_at,
                            grid_rows: Default::default(),
                            seed: seed.unwrap_or(20260901),
                            replicates,
                            with_random_effects: !no_random_effects,
                            with_residual_noise: !no_residual_noise,
                            run_id: None,
                            capture_failures,
                            generic_ode_solver,
                        },
                        allow_unqualified_parameter_uncertainty,
                    };
                    let mut report = fit::simulate_population_with_uncertainty_report(
                        &package,
                        &population,
                        &policy,
                        &config,
                        &uncertainty,
                        held_request_document.as_ref(),
                    )
                    .map_err(anyhow::Error::msg)?;
                    report.simulation.provenance.fitted_estimates = fitted_estimates.clone();
                    let artifacts = vec![
                        SimulateBundleArtifact {
                            name: "configuration",
                            path: "configuration.json",
                            kind: "uncertainty_simulation_configuration",
                            bytes: serde_json::to_vec_pretty(&config)?,
                        },
                        SimulateBundleArtifact {
                            name: "parameter-uncertainty",
                            path: "parameter-uncertainty.json",
                            kind: "parameter_uncertainty_report",
                            bytes: serde_json::to_vec_pretty(&uncertainty)?,
                        },
                        SimulateBundleArtifact {
                            name: "simulation",
                            path: "simulation.json",
                            kind: "parameter_uncertainty_simulation_report",
                            bytes: serde_json::to_vec_pretty(&report)?,
                        },
                    ];
                    let qualified = report.source.qualified;
                    let failures = report.simulation.failures.len();
                    ctx.progress.failures("failed_simulation_tasks", failures);
                    if output.is_some() || bundle.is_none() {
                        ctx.write_json(&report, output.as_deref())?;
                    }
                    SimulateUncertaintyOutcome {
                        report_kind: "simulate-with-parameter-uncertainty",
                        qualified,
                        failures,
                        artifacts,
                    }
                };
                if let Some(ref bundle_dir) = bundle {
                    let status = if outcome.qualified {
                        bundle::RunBundleStatus::Success
                    } else {
                        bundle::RunBundleStatus::Partial
                    };
                    let mut builder = bundle::RunBundleBuilder::new(
                        bundle::new_bundle_id(),
                        outcome.report_kind,
                        status,
                        ctx.frontend.environment(),
                        fs::read(&source)?,
                        fs::read(&events)?,
                        serde_json::to_vec_pretty(&policy)?,
                    );
                    for artifact in outcome.artifacts {
                        builder = builder.with_artifact(
                            artifact.name,
                            artifact.path,
                            artifact.kind,
                            artifact.bytes,
                        );
                    }
                    let builder =
                        builder.with_counts(usize::from(!outcome.qualified), outcome.failures);
                    let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                    if output.is_none() {
                        ctx.frontend
                            .stdout(&serde_json::to_string_pretty(&manifest)?);
                    }
                }
            } else if with_variability
                || seed.is_some()
                || replicates > 1
                || draws.is_some()
                || sde_grid.is_some()
                || follow_up_ends_at.is_some()
            {
                // Issue #87: a declared time grid, its records added to every subject.
                let (population, sample_grid, grid_rows) = match &sample_grid {
                    Some(text) => {
                        let mut grid =
                            engine::time_grid::TimeGrid::parse(text).map_err(anyhow::Error::msg)?;
                        grid.endpoint = sample_grid_endpoint.clone();
                        let endpoints: Vec<String> =
                            plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
                        let (gridded, recorded, rows) =
                            engine::time_grid::add_time_grid(&population, &grid, &endpoints)
                                .map_err(anyhow::Error::msg)?;
                        (gridded, Some(recorded), rows)
                    }
                    None => (population.clone(), None, Default::default()),
                };
                let config = engine::SimulationConfig {
                    frem_experiment,
                    follow_up_ends_at,
                    grid_rows,
                    seed: seed.unwrap_or(20260901),
                    replicates,
                    with_random_effects: !no_random_effects,
                    with_residual_noise: !no_residual_noise,
                    run_id: None,
                    capture_failures,
                    generic_ode_solver,
                };
                let policy = model::RuntimePolicy {
                    num_threads: threads,
                    capture_subject_failures: capture_failures,
                    generic_ode_solver,
                    sde_grid,
                    ..model::RuntimePolicy::default()
                };
                // Issue #22: a plan with process noise is simulated by Euler-Maruyama on the
                // declared grid; without one its simulator refuses by name.
                let report = if plan.process_noise().is_some() {
                    anyhow::ensure!(
                        draws.is_none() && segmentation_request.is_none(),
                        "--guard-reads, --supplied-draws and --segmentation-request are not read \
                         by the process-noise simulator (issue #22, slice 1)"
                    );
                    engine::sde_simulation::simulate_population(
                        &plan,
                        &population,
                        &config,
                        &policy,
                        &model_hash,
                    )
                    .map_err(anyhow::Error::msg)?
                } else if let Some(draws) = &draws {
                    anyhow::ensure!(
                        !occasion_aware,
                        "--guard-reads and --supplied-draws are defined for single-level plans"
                    );
                    engine::simulate_population_stochastic_drawn(
                        &plan,
                        &population,
                        &config,
                        &policy,
                        &model_hash,
                        draws,
                    )
                    .map_err(anyhow::Error::msg)?
                } else if let Some(path) = &segmentation_request {
                    let request = engine::segmentation::SegmentationRequest::from_slice(
                        &fs::read(path).with_context(|| format!("read {}", path.display()))?,
                    )
                    .map_err(anyhow::Error::msg)?;
                    engine::simulate::simulate_population_segmented_stochastic(
                        &plan,
                        &population,
                        &request.support,
                        &config,
                        &policy,
                        &model_hash,
                    )
                    .map_err(anyhow::Error::msg)?
                } else if occasion_aware {
                    engine::simulate_population_occasion_aware_stochastic(
                        &plan,
                        &population,
                        &config,
                        &policy,
                        &model_hash,
                    )
                    .map_err(anyhow::Error::msg)?
                } else {
                    engine::simulate_population_stochastic(
                        &plan,
                        &population,
                        &config,
                        &policy,
                        &model_hash,
                    )
                    .map_err(anyhow::Error::msg)?
                };
                let mut report = report;
                report.provenance.sample_grid = sample_grid;
                report.provenance.fitted_estimates = fitted_estimates.clone();
                ctx.progress
                    .failures("failed_simulation_tasks", report.failures.len());
                if output.is_some() || bundle.is_none() {
                    ctx.write_json(&report, output.as_deref())?;
                }
                // A stochastic simulation is a result in its own right (issue #274's worked
                // example: a project step simulates a revision downstream): the configuration and
                // the report, with every failed task counted, never filtered.
                if let Some(ref bundle_dir) = bundle {
                    let failures = report.failures.len();
                    let status = if failures == 0 {
                        bundle::RunBundleStatus::Success
                    } else {
                        bundle::RunBundleStatus::Partial
                    };
                    let builder = bundle::RunBundleBuilder::new(
                        bundle::new_bundle_id(),
                        "simulate",
                        status,
                        ctx.frontend.environment(),
                        fs::read(&source)?,
                        fs::read(&events)?,
                        serde_json::to_vec_pretty(&policy)?,
                    )
                    .with_artifact(
                        "configuration",
                        "configuration.json",
                        "simulation_configuration",
                        serde_json::to_vec_pretty(&config)?,
                    )
                    .with_artifact(
                        "simulation",
                        "simulation.json",
                        "simulation_report",
                        serde_json::to_vec_pretty(&report)?,
                    );
                    // What the guards read and the draws supplied (issue #326).
                    let builder = match &draws {
                        Some(draws) => builder.with_artifact(
                            "draws",
                            "draws.json",
                            "simulation_draws_request",
                            serde_json::to_vec_pretty(draws)?,
                        ),
                        None => builder,
                    }
                    .with_counts(0, failures);
                    let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                    if output.is_none() {
                        ctx.frontend
                            .stdout(&serde_json::to_string_pretty(&manifest)?);
                    }
                }
            } else {
                anyhow::ensure!(
                    sample_grid.is_none(),
                    "--sample-grid samples a stochastic simulation: give --seed (with \
                     --no-random-effects --no-residual-noise for the typical individual's profile)"
                );
                anyhow::ensure!(
                    segmentation_request.is_none(),
                    "--segmentation-request draws each subject's segmentation in a stochastic \
                     simulation: give --seed or --replicates (issue #293)"
                );
                anyhow::ensure!(
                    bundle.is_none(),
                    "--bundle for simulate writes a stochastic simulation (`--seed`, \
                     `--replicates` or `--with-variability`) or one with \
                     --parameter-uncertainty-report; the zero-eta template is a report only"
                );
                // Issue #175: this branch predicts once at eta = 0 per subject — a deterministic
                // "typical individual" template with no meaning for a population_mixture, where
                // there is no single typical individual without first choosing a class. Use
                // stochastic simulation instead (`--replicates 2` or above, `--seed`, or
                // `--with-variability`, any of which routes to `simulate_population_stochastic`),
                // which already draws and reports a class per subject/replicate.
                // The cells of a FREM model's categorical covariates are recorded, and the
                // experiment says whether they are read.
                anyhow::ensure!(
                    plan.population_mixture.is_none() || frem_experiment.is_some(),
                    "simulate's zero-eta template prediction does not support a \
                     population_mixture model; use stochastic simulation (--replicates 2 or \
                     above, --seed, or --with-variability) instead, which draws and reports a \
                     class per subject"
                );
                let mut rows: Vec<engine::Prediction> = Vec::new();
                // Issue #81 axis 1 item C: the zero-eta/kappa "typical individual" template
                // widens with one more zero per group-chain coordinate too, exactly like a
                // period-level block already widens it with one more zero per global period
                // group — group is population-typical (0), not a resolved per-subject draw,
                // matching the occasion branch's own "everything at zero" convention.
                let group_dim = plan.group_dimension();
                let zero_group = vec![0.0; group_dim];
                if occasion_aware {
                    let rule = plan
                        .occasion_block
                        .as_ref()
                        .unwrap()
                        .observed_rule("mantra simulate")
                        .map_err(anyhow::Error::msg)?;
                    for subject in &population.subjects {
                        let schedule = engine::occasions::build_subject_schedule(rule, subject)
                            .map_err(anyhow::Error::msg)?;
                        // Issue #81 Stage 2a phase 3b: a period-level block widens the zero-eta
                        // template's latent vector with one more zero per global period group.
                        let period_schedule = match &plan.period_block {
                            Some(period_block) => Some(
                                engine::occasions::build_subject_period_schedule(
                                    &schedule,
                                    &period_block.rule,
                                    subject,
                                )
                                .map_err(anyhow::Error::msg)?,
                            ),
                            None => None,
                        };
                        let period_groups =
                            period_schedule.as_ref().map_or(0, |ps| ps.group_count());
                        let latent = vec![
                            0.0;
                            plan.eta_dimension()
                                + plan.kappa_dimension() * schedule.group_count()
                                + plan.period_dimension() * period_groups
                        ];
                        rows.extend(
                            engine::occasion_execution::simulate_subject_occasion_aware_with_period_and_group(
                                &plan,
                                subject,
                                &schedule,
                                period_schedule.as_ref(),
                                &latent,
                                &zero_group,
                                generic_ode_solver,
                            )
                            .map_err(anyhow::Error::msg)?,
                        );
                    }
                } else if group_dim > 0 {
                    for subject in &population.subjects {
                        rows.extend(
                            engine::simulate_subject_with_group(
                                &plan,
                                subject,
                                &vec![0.0; plan.eta_dimension()],
                                &zero_group,
                                generic_ode_solver,
                            )
                            .map_err(anyhow::Error::msg)?,
                        );
                    }
                } else if let Some(experiment) = frem_experiment {
                    for subject in &population.subjects {
                        let (bound, eta) =
                            engine::frem::effects_without_draws(&plan, subject, experiment)
                                .map_err(anyhow::Error::msg)?;
                        rows.extend(
                            engine::simulate_subject(&bound, subject, &eta, generic_ode_solver)
                                .map_err(anyhow::Error::msg)?,
                        );
                    }
                } else {
                    for subject in &population.subjects {
                        rows.extend(
                            engine::simulate_subject(
                                &plan,
                                subject,
                                &vec![0.0; plan.eta_dimension()],
                                generic_ode_solver,
                            )
                            .map_err(anyhow::Error::msg)?,
                        );
                    }
                }
                // A multi-endpoint plan labels each row with its endpoint id (issue #46); the
                // numeric index is internal, and a single-endpoint plan's rows are unchanged.
                let mut labeled = serde_json::to_value(&rows)?;
                if plan.endpoint_count() > 1 {
                    for (row, prediction) in labeled.as_array_mut().unwrap().iter_mut().zip(&rows) {
                        row["endpoint"] = plan.endpoints[prediction.endpoint].id.0.clone().into();
                    }
                }
                let rows = labeled;
                ctx.write_json(&rows, output.as_deref())?;
            }
        }
        Command::Metrics {
            model: source,
            events,
            request,
            bundle,
            model_source: _,
            overwrite,
            parameter_uncertainty_report,
            allow_unqualified_parameter_uncertainty,
            threads,
            capture_failures,
            held_request,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let plan = ctx.compile_checked(&package, &population)?;
            let _phase = ctx.progress.phase("derived_metrics");
            let (plan, held_request_document) =
                apply_held_request(plan, &package, held_request.as_deref())?;
            let model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
            let metric_request: engine::derived_metrics::DerivedMetricRequest =
                read_json(&request)?;
            let policy = model::RuntimePolicy {
                num_threads: threads,
                capture_subject_failures: capture_failures,
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            let mut ebe_artifact: Option<(Vec<u8>, String)> = None;
            let report = if let Some(uncertainty_path) = parameter_uncertainty_report {
                let uncertainty = fs::read(&uncertainty_path)
                    .with_context(|| format!("read {}", uncertainty_path.display()))?;
                let draws = fit::parameter_draws_from_any_uncertainty_report(
                    &package,
                    &population,
                    &uncertainty,
                    held_request_document.as_ref(),
                    allow_unqualified_parameter_uncertainty,
                )
                .map_err(anyhow::Error::msg)?;
                engine::derived_metrics::compute_derived_metrics_with_parameter_draws(
                    &draws,
                    &population,
                    &metric_request,
                    &policy,
                    &model_hash,
                )
            } else if let engine::derived_metrics::PopulationSpec::Individual {
                source: engine::derived_metrics::IndividualEffectSource::Ebe { artifact, subject },
            } = &metric_request.population
            {
                let path = request
                    .parent()
                    .map_or_else(|| artifact.clone(), |dir| dir.join(artifact));
                let bytes = fs::read(&path)
                    .with_context(|| format!("read EBE artifact {}", path.display()))?;
                let effects = ebe_effects(&bytes, &plan, &population, &model_hash, subject)?;
                ebe_artifact = Some((bytes, effects.provenance.artifact_kind.clone()));
                engine::derived_metrics::compute_derived_metrics_with_individual_effects(
                    &plan,
                    &population,
                    &metric_request,
                    &policy,
                    &model_hash,
                    &effects,
                )
            } else {
                engine::derived_metrics::compute_derived_metrics(
                    &plan,
                    &population,
                    &metric_request,
                    &policy,
                    &model_hash,
                )
            }
            .map_err(anyhow::Error::msg)?;
            if output.is_some() || bundle.is_none() {
                ctx.write_json(&report, output.as_deref())?;
            }
            if let Some(bundle_dir) = bundle {
                let failures = report.failures.len();
                let status = if failures == 0 {
                    bundle::RunBundleStatus::Success
                } else {
                    bundle::RunBundleStatus::Partial
                };
                let mut builder = bundle::RunBundleBuilder::new(
                    bundle::new_bundle_id(),
                    "metrics",
                    status,
                    ctx.frontend.environment(),
                    fs::read(&source)?,
                    fs::read(&events)?,
                    serde_json::to_vec_pretty(&policy)?,
                )
                .with_artifact(
                    "request",
                    "derived-metric-request.json",
                    "analysis_request",
                    fs::read(&request)?,
                )
                .with_artifact(
                    "metrics",
                    "derived-metric-report.json",
                    "derived_metric_report",
                    serde_json::to_vec_pretty(&report)?,
                );
                if let Some((bytes, _)) = ebe_artifact {
                    builder = builder.with_artifact(
                        "individual_effects_source",
                        "individual-effects-source.json",
                        "individual_effects_source",
                        bytes,
                    );
                }
                let builder = builder.with_counts(0, failures);
                let manifest = ctx.write_bundle(builder, &bundle_dir, overwrite)?;
                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }
        }
        Command::Outputs {
            model: source,
            events,
            request,
            evaluation,
            threads,
            held_request,
            fit: fit_path,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let document = load_events(&events)?.document;
            let plan = ctx.compile_checked(&package, &population)?;
            let _phase = ctx.progress.phase("output_traces");
            if let Some(path) = fit_path {
                // Issue #327: the request evaluated at a finished fit, never a refit.
                let trace_request: engine::output_trace::OutputTraceRequest = read_json(&request)?;
                let fitted = fitted::read_fitted_for(&package, &path)?;
                let generic_ode_solver =
                    ctx.the_fits_solver(generic_ode_solver, fitted.fit.execution());
                let result = fitted.fit.single_level().ok_or_else(|| {
                    anyhow::anyhow!(
                        "--fit reads a single-level fit's estimates and conditional modes; the fit \
                         in {} is of a {} plan: evaluate its modes with `evaluate-population` and \
                         pass them as --evaluation",
                        path.display(),
                        fitted.fit.latent_structure().name()
                    )
                })?;
                let event_fingerprint =
                    data::semantic_fingerprint(&document).map_err(anyhow::Error::msg)?;
                let mut report = fit::fitted_output_trace(
                    &package,
                    result,
                    &population,
                    &event_fingerprint,
                    &trace_request,
                    generic_ode_solver,
                    threads.unwrap_or(1),
                )
                .map_err(anyhow::Error::msg)?;
                report.provenance.fit = Some(fitted.record.clone());
                ctx.write_json(&report, output.as_deref())?;
                return Ok(Exit::Success);
            }
            let (plan, _held_request_document) =
                apply_held_request(plan, &package, held_request.as_deref())?;
            let trace_request: engine::output_trace::OutputTraceRequest = read_json(&request)?;
            // A plain population evaluation, or (for an occasion-level model) the occasion-aware
            // one `evaluate-population` writes for such a model.
            let evaluation: Option<LoadedEvaluation> = evaluation
                .as_deref()
                .map(|path| LoadedEvaluation::from_value(read_json(path)?))
                .transpose()?;
            let inputs = engine::output_trace::OutputTraceInputs {
                model_hash: package.semantic_hash().map_err(anyhow::Error::msg)?,
                event_fingerprint: data::semantic_fingerprint(&document)
                    .map_err(anyhow::Error::msg)?,
                solver: generic_ode_solver,
                threads: threads.unwrap_or(1),
                evaluation: evaluation.as_ref().map(LoadedEvaluation::artifact),
            };
            let report = engine::output_trace::compute_output_traces(
                &plan,
                &population,
                &trace_request,
                &inputs,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::Design {
            model: source,
            events,
            request,
            threads,
            capture_failures,
            sensitivities,
            point,
            parameter_uncertainty_report,
            allow_unqualified_parameter_uncertainty,
            held_request,
            scenarios,
            vpop,
            ledger,
            output,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let plan = ctx.compile_checked(&package, &population)?;
            let (plan, held_request_document) =
                apply_held_request(plan, &package, held_request.as_deref())?;
            let _phase = ctx.progress.phase("design_search");
            let virtual_population = match (&vpop, &ledger) {
                (Some(vpop), Some(ledger)) => {
                    let report: mantra_api::qsp::vpop::VpopReport = read_json(vpop)?;
                    let bytes = std::fs::read(ledger)
                        .with_context(|| format!("failed to read {}", ledger.display()))?;
                    Some((report, bytes))
                }
                _ => None,
            };
            let template = load_events(&events)?.document;
            let mut inputs = design::UncertaintyInputs::default();
            if let Some(path) = &parameter_uncertainty_report {
                let uncertainty: fit::ParameterUncertaintyReport = read_json(path)?;
                inputs.draws = Some(
                    fit::parameter_draws_from_uncertainty_report(
                        &package,
                        &population,
                        &uncertainty,
                        held_request_document.as_ref(),
                        allow_unqualified_parameter_uncertainty,
                    )
                    .map_err(anyhow::Error::msg)?,
                );
            }
            for scenario in &scenarios {
                let (id, path) = scenario
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("--scenario expects ID=MODEL.json"))?;
                let (scenario_package, scenario_population) =
                    ctx.load(&PathBuf::from(path), &events)?;
                let scenario_plan = ctx.compile_checked(&scenario_package, &scenario_population)?;
                let (scenario_plan, _) =
                    apply_held_request(scenario_plan, &scenario_package, held_request.as_deref())?;
                inputs.scenarios.push((id.to_string(), scenario_plan));
            }
            let model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
            let decision_request: design::DecisionRequest = read_json(&request)?;
            let policy = model::RuntimePolicy {
                num_threads: threads,
                capture_subject_failures: capture_failures,
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            if sensitivities {
                let point: Option<design::Assignment> = match &point {
                    Some(path) => Some(read_json(path)?),
                    None => None,
                };
                if let Some((vpop, ledger)) = &virtual_population {
                    let report = design::decision_sensitivities_over_virtual_population(
                        &plan,
                        &template,
                        &decision_request,
                        point.as_ref(),
                        &policy,
                        &model_hash,
                        vpop,
                        ledger,
                    )
                    .map_err(anyhow::Error::msg)?;
                    ctx.write_json(&report, output.as_deref())?;
                } else {
                    let report = design::decision_sensitivities_with(
                        &plan,
                        &template,
                        &decision_request,
                        point.as_ref(),
                        &policy,
                        &model_hash,
                        &inputs,
                    )
                    .map_err(anyhow::Error::msg)?;
                    ctx.write_json(&report, output.as_deref())?;
                }
            } else if let Some((vpop, ledger)) = &virtual_population {
                let report = design::run_decision_over_virtual_population(
                    &plan,
                    &template,
                    &decision_request,
                    &policy,
                    &model_hash,
                    vpop,
                    ledger,
                )
                .map_err(anyhow::Error::msg)?;
                ctx.write_json(&report, output.as_deref())?;
            } else {
                let report = design::run_decision_with(
                    &plan,
                    &template,
                    &decision_request,
                    &policy,
                    &model_hash,
                    &inputs,
                )
                .map_err(anyhow::Error::msg)?;
                ctx.write_json(&report, output.as_deref())?;
            }
        }
        Command::DesignSampling {
            model: source,
            events,
            request,
            threads,
            certificates,
            output,
            bundle,
            model_source: _,
            overwrite,
        } => {
            let (package, _) = ctx.load(&source, &events)?;
            let _phase = ctx.progress.phase("design_sampling");
            let template = load_events(&events)?.document;
            let design_request: design::sampling::ExperimentalDesignRequest = read_json(&request)?;
            let policy = model::RuntimePolicy {
                num_threads: threads,
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            let report = design::sampling::run_experimental_design(
                &package,
                &template,
                &design_request,
                &policy,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.progress.failures(
                "not_evaluable_evaluations",
                report.not_evaluable_evaluations(),
            );
            if let Some(bundle_dir) = &bundle {
                let selected_converged = report.selected_converged();
                let status = if selected_converged {
                    bundle::RunBundleStatus::Success
                } else {
                    bundle::RunBundleStatus::Partial
                };
                let not_converged = report.not_converged_starts();
                // Every exact design the report evaluated, by label, as the document a study runs.
                let mut exact: Vec<(String, &design::sampling::NamedDesign)> =
                    vec![("baseline".into(), &report.baseline.design)];
                if let Some(s) = &report.selected {
                    exact.push(("selected".into(), &s.design));
                }
                for r in &report.references {
                    exact.push((
                        format!("reference.{}", r.evaluation.design.id),
                        &r.evaluation.design,
                    ));
                }
                if let Some(sim) = &report.simulation_estimation {
                    for d in &sim.designs {
                        if !exact.iter().any(|(l, _)| *l == d.label.replace(':', ".")) {
                            exact.push((d.label.replace(':', "."), &d.design));
                        }
                    }
                }
                let mut design_documents = Vec::new();
                for (label, named) in exact {
                    let document = design::sampling::materialize_named_design(
                        &template,
                        &design_request,
                        named,
                    )
                    .map_err(|e| anyhow::anyhow!("design {label}: {e}"))?;
                    design_documents.push((label, serde_json::to_vec_pretty(&document)?));
                }
                let mut attached = Vec::new();
                for path in &certificates {
                    let certificate: design::sampling::DesignComparisonCertificate =
                        read_json(path)?;
                    if certificate.schema_version
                        != design::sampling::DESIGN_COMPARISON_CERTIFICATE_SCHEMA
                    {
                        anyhow::bail!(
                            "{}: schema_version {} is not {}",
                            path.display(),
                            certificate.schema_version,
                            design::sampling::DESIGN_COMPARISON_CERTIFICATE_SCHEMA
                        );
                    }
                    attached.push((
                        format!(
                            "{}.{}",
                            certificate.case,
                            certificate.tool.name.to_lowercase()
                        ),
                        fs::read(path)?,
                    ));
                }
                let mut builder = bundle::RunBundleBuilder::new(
                    bundle::new_bundle_id(),
                    "experimental-design-sampling",
                    status,
                    ctx.frontend.environment(),
                    fs::read(&source)?,
                    fs::read(&events)?,
                    serde_json::to_vec_pretty(&policy)?,
                )
                .with_artifact(
                    "request",
                    "request.json",
                    "experimental_design_request",
                    serde_json::to_vec_pretty(&design_request)?,
                )
                .with_artifact(
                    "report",
                    "report.json",
                    "experimental_design_report",
                    serde_json::to_vec_pretty(&report)?,
                )
                .with_artifact(
                    "selected_events",
                    "selected.events.json",
                    "selected_event_document",
                    serde_json::to_vec_pretty(
                        &report.selected_events.as_ref().map(|s| &s.document),
                    )?,
                )
                .with_counts(not_converged, report.not_evaluable_evaluations());
                for (label, bytes) in design_documents {
                    builder = builder.with_artifact(
                        format!("design:{label}"),
                        format!("design.{label}.events.json"),
                        "exact_design_event_document",
                        bytes,
                    );
                }
                for (name, bytes) in attached {
                    builder = builder.with_artifact(
                        format!("certificate:{name}"),
                        format!("certificate.{name}.json"),
                        "design_comparison_certificate",
                        bytes,
                    );
                }
                let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }
            if output.is_some() || bundle.is_none() {
                ctx.write_json(&report, output.as_deref())?;
            }
        }
        Command::Explore {
            model: source,
            events,
            request,
            fit_report,
            threads,
            resume,
            output,
            bundle,
            model_source: _,
            overwrite,
            zero_variance: _,
        } => {
            let (mut package, population) = ctx.load(&source, &events)?;
            let request_bytes = fs::read(&request)?;
            let exploration_request: explore::ExplorationRequest =
                serde_json::from_slice(&request_bytes)
                    .with_context(|| format!("parse {}", request.display()))?;
            let mut generic_ode_solver = generic_ode_solver;
            match (&exploration_request.anchor, &fit_report) {
                (explore::AnchorSpec::FitReport, Some(path)) => {
                    let fitted: fit::FitResult = read_fit_result(path)?;
                    generic_ode_solver =
                        ctx.the_fits_solver(generic_ode_solver, fitted.execution.as_ref());
                    require_matching_fit_objective(
                        &fitted,
                        exploration_request.marginal_approximation,
                        "mantra explore",
                    )?;
                    package = fitted::with_fitted_model(&package, &fitted.model);
                }
                (explore::AnchorSpec::FitReport, None) => {
                    anyhow::bail!("request anchor.kind = fit_report requires --fit-report")
                }
                (explore::AnchorSpec::Model, Some(_)) => anyhow::bail!(
                    "--fit-report was given but the request anchors at the model's own values; \
                     set anchor.kind = fit_report so the report records the right provenance"
                ),
                (explore::AnchorSpec::Model, None) => {}
            }
            let plan = ctx.compile_checked(&package, &population)?;
            let population = ctx.declared_exclusion(&plan, population, generic_ode_solver)?;
            let _phase = ctx.progress.phase("exploration");
            let policy = model::RuntimePolicy {
                num_threads: threads,
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            let policy_bytes = serde_json::to_vec_pretty(&policy)?;
            let model_bytes = fs::read(&source)?;
            let events_bytes = fs::read(&events)?;
            let lineage = explore::Lineage {
                model_sha256: bundle::compute_sha256(&serde_json::to_vec(
                    &package.scientific_model,
                )?),
                events_sha256: bundle::compute_sha256(&events_bytes),
                request_sha256: bundle::compute_sha256(&request_bytes),
                runtime_policy_sha256: bundle::compute_sha256(&policy_bytes),
                engine_version: env!("CARGO_PKG_VERSION").to_string(),
            };
            let (resume_header, resumed) = match &resume {
                Some(path) => explore::parse_point_stream(&fs::read_to_string(path)?)
                    .map_err(anyhow::Error::msg)
                    .with_context(|| format!("parse {}", path.display()))?,
                None => (None, Vec::new()),
            };
            let exploration = explore::run_exploration_with(
                &plan,
                &population,
                &exploration_request,
                &policy,
                lineage,
                &explore::ExploreOptions {
                    threads,
                    resume: resumed,
                    resume_header,
                },
            )
            .map_err(anyhow::Error::msg)?;
            ctx.progress
                .failures("failed_points", exploration.report.denominators.failed);
            if let Some(bundle_dir) = &bundle {
                let denominators = &exploration.report.denominators;
                let status = if denominators.failed == 0
                    && denominators.profile_not_converged == 0
                    && denominators.profile_at_bound == 0
                {
                    bundle::RunBundleStatus::Success
                } else if denominators.successful == 0 {
                    bundle::RunBundleStatus::Failed
                } else {
                    bundle::RunBundleStatus::Partial
                };
                let points = explore::point_table_ndjson(&exploration.header, &exploration.points)
                    .map_err(anyhow::Error::msg)?;
                let builder = bundle::RunBundleBuilder::new(
                    bundle::new_bundle_id(),
                    "surface-exploration",
                    status,
                    ctx.frontend.environment(),
                    model_bytes,
                    events_bytes,
                    policy_bytes,
                )
                .with_artifact(
                    "request",
                    "request.json",
                    "surface_exploration_request",
                    request_bytes,
                )
                .with_artifact(
                    "report",
                    "report.json",
                    "surface_exploration_report",
                    serde_json::to_vec_pretty(&exploration.report)?,
                )
                .with_artifact(
                    "points",
                    "points.ndjson",
                    "surface_exploration_points",
                    points.into_bytes(),
                )
                .with_counts(
                    denominators.profile_not_converged + denominators.profile_at_bound,
                    denominators.failed,
                );
                let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }
            if output.is_some() || bundle.is_none() {
                ctx.write_json(&exploration.report, output.as_deref())?;
            }
        }
        Command::ExploreSensitivity {
            model: source,
            events,
            request,
            fit_report,
            threads,
            output,
            zero_variance: _,
        } => {
            let (mut package, population) = ctx.load(&source, &events)?;
            let request_bytes = fs::read(&request)?;
            let sensitivity_request: explore::SensitivityRequest =
                serde_json::from_slice(&request_bytes)
                    .with_context(|| format!("parse {}", request.display()))?;
            let mut anchor_objective: Option<String> = None;
            let mut generic_ode_solver = generic_ode_solver;
            let anchor_kind = match (&sensitivity_request.anchor, &fit_report) {
                (explore::AnchorSpec::FitReport, Some(path)) => {
                    let fitted: fit::FitResult = read_fit_result(path)?;
                    generic_ode_solver =
                        ctx.the_fits_solver(generic_ode_solver, fitted.execution.as_ref());
                    // Output-trace and derived-metric sensitivities differentiate the structural
                    // prediction at the anchor's fixed values; they never evaluate a marginal
                    // objective, so an adaptive fit's estimate anchors them as any estimate does.
                    // The report names the objective the estimate came from.
                    anchor_objective = fitted
                        .marginal_approximation
                        .as_ref()
                        .map(|d| d.objective_name.clone());
                    package = fitted::with_fitted_model(&package, &fitted.model);
                    "fit_report"
                }
                (explore::AnchorSpec::FitReport, None) => {
                    anyhow::bail!("request anchor.kind = fit_report requires --fit-report")
                }
                (explore::AnchorSpec::Model, Some(_)) => anyhow::bail!(
                    "--fit-report was given but the request anchors at the model's own values; \
                     set anchor.kind = fit_report so the report records the right provenance"
                ),
                (explore::AnchorSpec::Model, None) => "model",
            };
            let plan = ctx.compile_checked(&package, &population)?;
            let population = ctx.declared_exclusion(&plan, population, generic_ode_solver)?;
            let _phase = ctx.progress.phase("sensitivity");
            let policy = model::RuntimePolicy {
                num_threads: threads,
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            let policy_bytes = serde_json::to_vec_pretty(&policy)?;
            let lineage = explore::Lineage {
                model_sha256: bundle::compute_sha256(&serde_json::to_vec(
                    &package.scientific_model,
                )?),
                events_sha256: bundle::compute_sha256(&fs::read(&events)?),
                request_sha256: bundle::compute_sha256(&request_bytes),
                runtime_policy_sha256: bundle::compute_sha256(&policy_bytes),
                engine_version: env!("CARGO_PKG_VERSION").to_string(),
            };
            let mut report = explore::run_sensitivity(
                &plan,
                &population,
                &sensitivity_request,
                &policy,
                lineage,
                anchor_kind,
            )
            .map_err(anyhow::Error::msg)?;
            report.anchor_objective = anchor_objective;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::EvaluatePopulation {
            entry_law: _,
            model: source,
            events,
            capture_failures,
            unidentifiable_eta_policy,
            identifiability_threshold,
            held_request,
            population_objective,
            first_order_information,
            prior_moment_nodes,
            marginal,
            output,
            bundle,
            model_source: _,
            overwrite,
            zero_variance: _,
        } => {
            let model_path = source.clone();
            let approximation = marginal.approximation()?;
            let first_order_point = gaussian_law_of(
                &population_objective,
                prior_moment_nodes
                    .as_deref()
                    .map(|n| n.parse().expect("parsed by clap")),
            )?;
            let first_order = first_order_point.is_some();
            if !first_order && first_order_information.is_some() {
                anyhow::bail!(
                    "--first-order-information applies only to --population-objective \
                     {FIRST_ORDER_GAUSSIAN_OBJECTIVE_FLAG} or \
                     {FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE_FLAG}"
                );
            }
            let (package, population) = ctx.load(&source, &events)?;
            let plan = ctx.compile_checked(&package, &population)?;
            let population = ctx.declared_exclusion(&plan, population, generic_ode_solver)?;
            let _phase = ctx.progress.phase("evaluation");
            let (plan, _held_request_document) =
                apply_held_request(plan, &package, held_request.as_deref())?;
            let (population, at_entry) = ctx.under_entry_law(&plan, population, ctx.entry_law)?;
            anyhow::ensure!(
                at_entry.is_none()
                    || (!first_order
                        && plan.occasion_block.is_none()
                        && plan.group_chain.is_empty()),
                "--entry-law origin_population is evaluated under the marginal-integral objective \
                 of a single-level plan (issue #401)"
            );
            let policy = evaluate_population_policy(
                capture_failures,
                &unidentifiable_eta_policy,
                identifiability_threshold,
                generic_ode_solver,
                marginal.max_points(),
            )?;
            if !approximation.is_default() {
                // Issue #176: the declared law of a held-out score. Only the marginal-integral
                // objective of a single-level plan has one; elsewhere it is refused by name.
                anyhow::ensure!(
                    !first_order,
                    "--agq-nodes and --expected-curvature declare the marginal-integral \
                     objective's approximation; --population-objective {population_objective} \
                     has none"
                );
                engine::agq::reject_adaptive_quadrature_scope(
                    &plan,
                    &policy,
                    "mantra evaluate-population",
                )
                .map_err(anyhow::Error::msg)?;
            }
            let destination = EvaluationDestination {
                model: &model_path,
                events: &events,
                policy: &policy,
                output: output.as_deref(),
                bundle: bundle.as_deref(),
                overwrite,
            };
            let (source, fingerprints) =
                decomposition_stamp(&package, &events, &plan, &population)?;
            if let Some(point) = first_order_point {
                let variant = first_order_information_variant(first_order_information.as_deref());
                let evaluation = information::first_order_gaussian::gaussian_law_evaluation(
                    &plan,
                    &population,
                    point,
                    variant,
                    information::FirstOrderWant::ValueScoreFisher,
                    &policy,
                )
                .map_err(anyhow::Error::msg)?;
                let report = information::FirstOrderEvaluationReport {
                    schema_version: information::FIRST_ORDER_EVALUATION_SCHEMA.into(),
                    source: Some(source),
                    evaluation,
                };
                write_population_evaluation(ctx, &report, 0, &destination)?;
            } else if !plan.group_chain.is_empty() {
                // A group-bearing model: the evaluation is its conditional modes (group-level and
                // each member's latent vector), which `mantra outputs --evaluation` reads.
                let settings = engine::group_occasion_population::GroupOccasionPopulationSettings {
                    tolerance: policy.eta_tolerance,
                    max_iterations: policy.eta_max_iterations,
                    generic_ode_solver: policy.generic_ode_solver,
                    capture_failures: false,
                };
                let mut result = if plan.occasion_block.is_some() {
                    engine::group_occasion_population::evaluate_population_group_occasion_aware(
                        &plan,
                        &population,
                        &settings,
                        None,
                        None,
                    )
                    .and_then(|evaluation| evaluation.modes(&plan))
                } else if plan.group_chain.len() > 1 {
                    engine::group_occasion_population::evaluate_population_group_chain_aware(
                        &plan,
                        &population,
                        &settings,
                    )
                    .and_then(|evaluation| evaluation.modes(&plan))
                } else {
                    engine::group_occasion_population::evaluate_population_group_aware(
                        &plan,
                        &population,
                        &settings,
                        None,
                        None,
                    )
                    .and_then(|evaluation| evaluation.modes(&plan))
                }
                .map_err(anyhow::Error::msg)?;
                if let Some(d) = result.objective_decomposition.as_deref_mut() {
                    d.stamp_fingerprints(&fingerprints);
                }
                result.source = Some(source);
                write_population_evaluation(ctx, &result, 0, &destination)?;
            } else if plan.occasion_block.is_some() {
                // An occasion-level model has its own evaluator and its own modes
                // (`[eta; kappa per occasion group; period kappa per period group]`), which
                // `mantra outputs --evaluation` reads for the `conditional_modes` context.
                let settings = engine::occasion_population::OccasionPopulationSettings {
                    treatment: match policy.occasion_latent_treatment {
                        model::OccasionLatentTreatmentMode::Production => {
                            engine::occasion_population::OccasionPopulationTreatment::Composed(
                                engine::composed_latent_treatment::ComposedLatentTreatmentPolicy::production(),
                            )
                        }
                        model::OccasionLatentTreatmentMode::JointLaplace => {
                            engine::occasion_population::OccasionPopulationTreatment::JointLaplace
                        }
                    },
                    tolerance: policy.eta_tolerance,
                    max_iterations: policy.eta_max_iterations,
                    generic_ode_solver: policy.generic_ode_solver,
                    population_carry_over_budget: matches!(
                        policy.occasion_latent_treatment,
                        model::OccasionLatentTreatmentMode::Production
                    )
                    .then_some(
                        engine::occasion_population::PRODUCTION_POPULATION_CARRY_OVER_BUDGET_NATS,
                    ),
                };
                let mut result = engine::occasion_population::evaluate_population_occasion_aware(
                    &plan,
                    &population,
                    &settings,
                )
                .map_err(anyhow::Error::msg)?;
                if let Some(d) = result.objective_decomposition.as_deref_mut() {
                    d.stamp_fingerprints(&fingerprints);
                }
                result.source = Some(source);
                let failed = result.failed_subjects;
                write_population_evaluation(ctx, &result, failed, &destination)?;
            } else {
                let mut result = if approximation.is_default() {
                    engine::evaluate_population(&plan, &population, &policy)
                } else {
                    engine::agq::evaluate_population_with_approximation(
                        &plan,
                        &population,
                        &policy,
                        approximation,
                        None,
                        None,
                    )
                }
                .map_err(anyhow::Error::msg)?;
                if let Some(d) = result.objective_decomposition.as_deref_mut() {
                    d.stamp_fingerprints(&fingerprints);
                }
                result.source = Some(source);
                if let Some(law) = ctx.entry_law {
                    let record = fit::entry_selection::evaluation_record(
                        law,
                        &plan,
                        at_entry.as_ref(),
                        &policy,
                        approximation,
                        &result,
                    )
                    .map_err(anyhow::Error::msg)?;
                    *ctx.entry_law_record.borrow_mut() = Some(record);
                }
                let failed = result.failed_subjects;
                write_population_evaluation(ctx, &result, failed, &destination)?;
            }
        }
        Command::Diagnostics {
            entry_law: _,
            model: source,
            events,
            npde_replicates,
            seed,
            enable_shash,
            disable_shash,
            occasion_diagnostics_request,
            group_diagnostics_request,
            group_occasion_diagnostics_request,
            held_request,
            output,
            bundle,
            model_source: _,
            overwrite,
            capture_failures,
            zero_variance: _,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let plan = ctx.compile_checked(&package, &population)?;
            let population = ctx.declared_exclusion(&plan, population, generic_ode_solver)?;
            let _phase = ctx.progress.phase("diagnostics");
            let (plan, _held_request_document) =
                apply_held_request(plan, &package, held_request.as_deref())?;
            // Under either entry law the scored records alone give each subject's conditional
            // distribution (issue #401): the origin law's divisor does not depend on the effects.
            let (population, _) = ctx.under_entry_law(&plan, population, ctx.entry_law)?;
            let policy = model::RuntimePolicy {
                generic_ode_solver,
                capture_subject_failures: capture_failures,
                ..model::RuntimePolicy::default()
            };
            let model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
            // A request document for a level this model does not have asks for nothing the report
            // could hold.
            let structure = (plan.occasion_block.is_some(), !plan.group_chain.is_empty());
            for (given, flag, serves) in [
                (
                    occasion_diagnostics_request.is_some(),
                    "--occasion-diagnostics-request",
                    (true, false),
                ),
                (
                    group_diagnostics_request.is_some(),
                    "--group-diagnostics-request",
                    (false, true),
                ),
                (
                    group_occasion_diagnostics_request.is_some(),
                    "--group-occasion-diagnostics-request",
                    (true, true),
                ),
            ] {
                let named = |(occasion, group)| match (occasion, group) {
                    (true, true) => "occasion and group effects",
                    (true, false) => "occasion effects and no group effect",
                    (false, true) => "group effects and no occasion effect",
                    (false, false) => "neither occasion nor group effects",
                };
                anyhow::ensure!(
                    !given || serves == structure,
                    "{flag} is read for a model with {}, and this one has {}",
                    named(serves),
                    named(structure)
                );
            }

            // Issue #81 axis 1 item C, phase C-xv: dispatches on shape exactly like
            // `mantra-information`'s `fixed_effect_expected_fim_decomposition` does — only the
            // `(false, false)` eta-only arm and the `(true, false)` occasion-only arm existed
            // before this phase; a group-bearing model now gets its own group-aware evaluation
            // path instead of falling through to (or being rejected by) the occasion-only one.
            let config = engine::DiagnosticsConfig {
                npde_replicates,
                npde_seed: seed,
                enable_shash: match (disable_shash, enable_shash) {
                    (true, _) => Some(false),
                    (false, true) => Some(true),
                    (false, false) => None,
                },
            };
            let (result, occasion_request, occasion_evaluation) = match (
                plan.occasion_block.is_some(),
                !plan.group_chain.is_empty(),
            ) {
                (true, false) => {
                    let mut request: engine::OccasionDiagnosticsRequest =
                        match occasion_diagnostics_request {
                            Some(ref path) => read_json(path)?,
                            None => engine::OccasionDiagnosticsRequest::default(),
                        };
                    // `--enable-shash`/`--disable-shash` also govern the kappa SHASH diagnostic
                    // (issue #191); a flag overrides the request document's `enable_shash`.
                    if disable_shash {
                        request.enable_shash = Some(false);
                    } else if enable_shash {
                        request.enable_shash = Some(true);
                    }
                    let settings = engine::occasion_population::OccasionPopulationSettings {
                    treatment: match policy.occasion_latent_treatment {
                        model::OccasionLatentTreatmentMode::Production => {
                            engine::occasion_population::OccasionPopulationTreatment::Composed(
                                engine::composed_latent_treatment::ComposedLatentTreatmentPolicy::production(),
                            )
                        }
                        model::OccasionLatentTreatmentMode::JointLaplace => {
                            engine::occasion_population::OccasionPopulationTreatment::JointLaplace
                        }
                    },
                    tolerance: policy.eta_tolerance,
                    max_iterations: policy.eta_max_iterations,
                    generic_ode_solver: policy.generic_ode_solver,
                    population_carry_over_budget: matches!(
                        policy.occasion_latent_treatment,
                        model::OccasionLatentTreatmentMode::Production
                    )
                    .then_some(
                        engine::occasion_population::PRODUCTION_POPULATION_CARRY_OVER_BUDGET_NATS,
                    ),
                };
                    let evaluation =
                        engine::occasion_population::evaluate_population_occasion_aware(
                            &plan,
                            &population,
                            &settings,
                        )
                        .map_err(anyhow::Error::msg)?;
                    let result = engine::compute_population_diagnostics_for_occasion_block(
                        &plan,
                        &population,
                        &model_hash,
                        &evaluation,
                        &request,
                        &policy,
                        &config,
                    )
                    .map_err(anyhow::Error::msg)?;
                    (result, Some(request), Some(evaluation))
                }
                (false, true) => {
                    let request: engine::group_diagnostics::GroupDiagnosticsRequest =
                        match group_diagnostics_request {
                            Some(ref path) => read_json(path)?,
                            None => engine::group_diagnostics::GroupDiagnosticsRequest::default(),
                        };
                    let settings =
                        engine::group_occasion_population::GroupOccasionPopulationSettings {
                            tolerance: policy.eta_tolerance,
                            max_iterations: policy.eta_max_iterations,
                            generic_ode_solver: policy.generic_ode_solver,
                            capture_failures,
                        };
                    let result = if plan.group_chain.len() > 1 {
                        engine::group_occasion_population::evaluate_population_group_chain_aware(
                            &plan,
                            &population,
                            &settings,
                        )
                        .and_then(|evaluation| {
                            engine::compute_population_diagnostics_for_group_chain(
                                &plan,
                                &model_hash,
                                &evaluation,
                                &request,
                                &policy,
                                &config,
                            )
                        })
                    } else {
                        engine::group_occasion_population::evaluate_population_group_aware(
                            &plan,
                            &population,
                            &settings,
                            None,
                            None,
                        )
                        .and_then(|evaluation| {
                            engine::compute_population_diagnostics_for_group_block(
                                &plan,
                                &model_hash,
                                &evaluation,
                                &request,
                                &policy,
                                &config,
                            )
                        })
                    }
                    .map_err(anyhow::Error::msg)?;
                    (result, None, None)
                }
                (true, true) => {
                    let mut request: engine::group_diagnostics::GroupOccasionDiagnosticsRequest =
                        match group_occasion_diagnostics_request {
                            Some(ref path) => read_json(path)?,
                            None => {
                                engine::group_diagnostics::GroupOccasionDiagnosticsRequest::default(
                                )
                            }
                        };
                    if disable_shash {
                        request.enable_shash = Some(false);
                    } else if enable_shash {
                        request.enable_shash = Some(true);
                    }
                    request.validate().map_err(anyhow::Error::msg)?;
                    let settings =
                        engine::group_occasion_population::GroupOccasionPopulationSettings {
                            tolerance: policy.eta_tolerance,
                            max_iterations: policy.eta_max_iterations,
                            generic_ode_solver: policy.generic_ode_solver,
                            capture_failures,
                        };
                    let evaluation = engine::group_occasion_population::evaluate_population_group_occasion_aware(
                            &plan, &population, &settings, None, None,
                        )
                        .map_err(anyhow::Error::msg)?;
                    let result = engine::compute_population_diagnostics_for_group_occasion_block(
                        &plan,
                        &model_hash,
                        &evaluation,
                        &request,
                        &policy,
                        &config,
                    )
                    .map_err(anyhow::Error::msg)?;
                    (result, None, None)
                }
                (false, false) => {
                    let eval = engine::evaluate_population(&plan, &population, &policy)
                        .map_err(anyhow::Error::msg)?;
                    let result = engine::compute_population_diagnostics(
                        &plan,
                        &population,
                        &model_hash,
                        &policy,
                        &eval,
                        &config,
                    )
                    .map_err(anyhow::Error::msg)?;
                    (result, None, None)
                }
            };

            if let Some(ref bundle_dir) = bundle {
                let model_bytes = fs::read(&source)
                    .with_context(|| format!("read model package from {}", source.display()))?;
                let events_bytes = fs::read(&events)
                    .with_context(|| format!("read events from {}", events.display()))?;
                let policy_bytes =
                    serde_json::to_vec_pretty(&policy).context("serialize runtime policy")?;
                let env = ctx.frontend.environment();
                let bundle_id = bundle::new_bundle_id();
                let mut builder = bundle::RunBundleBuilder::new(
                    bundle_id,
                    "diagnostics",
                    if result.evaluation_failures.is_some() {
                        bundle::RunBundleStatus::Partial
                    } else {
                        bundle::RunBundleStatus::Success
                    },
                    env,
                    model_bytes,
                    events_bytes,
                    policy_bytes,
                )
                .with_artifact(
                    "diagnostics",
                    "diagnostics.json",
                    "population_diagnostics",
                    serde_json::to_vec_pretty(&result).context("serialize diagnostics")?,
                );
                if let (Some(request), Some(evaluation)) = (&occasion_request, &occasion_evaluation)
                {
                    builder = builder
                        .with_artifact(
                            "occasion-diagnostics-request",
                            "occasion-diagnostics-request.json",
                            "occasion_diagnostics_request",
                            serde_json::to_vec_pretty(request)
                                .context("serialize occasion diagnostics request")?,
                        )
                        .with_artifact(
                            "occasion-population-evaluation",
                            "occasion-population-evaluation.json",
                            "occasion_population_evaluation",
                            serde_json::to_vec_pretty(evaluation)
                                .context("serialize occasion population evaluation")?,
                        );
                }
                let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }
            if output.is_some() || bundle.is_none() {
                ctx.write_json(&result, output.as_deref())?;
            }
        }
        Command::Decode {
            model: source,
            events,
            fit_result,
            seed,
            output,
        } => {
            let (mut package, population) = ctx.load(&source, &events)?;
            let mut generic_ode_solver = generic_ode_solver;
            if let Some(path) = fit_result {
                let fitted: fit::FitResult = read_fit_result(&path)?;
                generic_ode_solver =
                    ctx.the_fits_solver(generic_ode_solver, fitted.execution.as_ref());
                package = fitted::with_fitted_model(&package, &fitted.model);
            }
            let plan = ctx.compile_checked(&package, &population)?;
            let _phase = ctx.progress.phase("evaluation");
            let policy = model::RuntimePolicy {
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            let model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
            let report = engine::hidden_markov_decoding::decode_population(
                &plan,
                &population,
                &policy,
                &model_hash,
                seed,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::Score {
            model,
            events,
            definition,
            fit,
            simulation,
            enumeration_limit,
            output,
        } => {
            let report = score_cli::run(
                ctx,
                score_cli::ScoreArgs {
                    model: &model,
                    events: &events,
                    definition: &definition,
                    fit: fit.as_deref(),
                    simulation: simulation.as_deref(),
                    enumeration_limit,
                },
            )?;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::Classify {
            model: source,
            events,
            capture_failures,
            output,
            bundle,
            model_source: _,
            overwrite,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let plan = ctx.compile_checked(&package, &population)?;
            let _phase = ctx.progress.phase("evaluation");
            anyhow::ensure!(
                plan.population_mixture.is_some(),
                "classify requires a model declaring population_mixture (or gauss_hermite_cohort, \
                 which desugars into one)"
            );
            let policy = model::RuntimePolicy {
                capture_subject_failures: capture_failures,
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            let evaluation = engine::evaluate_population(&plan, &population, &policy)
                .map_err(anyhow::Error::msg)?;
            let report =
                engine::mixture_classification::compute_mixture_classification(&plan, &evaluation)
                    .map_err(anyhow::Error::msg)?;
            if let Some(ref bundle_dir) = bundle {
                let status = if evaluation.is_success() {
                    bundle::RunBundleStatus::Success
                } else {
                    bundle::RunBundleStatus::Partial
                };
                let policy_bytes =
                    serde_json::to_vec_pretty(&policy).context("serialize runtime policy")?;
                let builder = bundle::RunBundleBuilder::new(
                    bundle::new_bundle_id(),
                    "mixture-classification",
                    status,
                    ctx.frontend.environment(),
                    fs::read(&source)?,
                    fs::read(&events)?,
                    policy_bytes,
                )
                .with_artifact(
                    "mixture-classification",
                    "mixture-classification.json",
                    "mixture_classification_report",
                    serde_json::to_vec_pretty(&report).context("serialize classification")?,
                )
                .with_counts(evaluation.failed_subjects, evaluation.failed_subjects);
                let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }
            if output.is_some() || bundle.is_none() {
                ctx.write_json(&report, output.as_deref())?;
            }
        }
        Command::Information {
            model: source,
            events,
            kind,
            samples,
            seed,
            matrix_free_check,
            louis_request,
            threads,
            output,
            zero_variance: _,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let plan = ctx.compile_checked(&package, &population)?;
            let population = ctx.declared_exclusion(&plan, population, generic_ode_solver)?;
            let kind = parse_information_kind(&kind)?;
            anyhow::ensure!(
                louis_request.is_none() || kind == information::InformationKind::CompleteDataLouis,
                "--louis-request is read only by --kind complete_data_louis (issue #54)"
            );
            information::require_kind_support(kind, &plan, &population)
                .map_err(|error| information_refusal(error, &plan, &population))?;
            if kind == information::InformationKind::CompleteDataLouis {
                anyhow::ensure!(
                    !matrix_free_check,
                    "--matrix-free-check has no matrix-free operator to compare the Louis \
                     information with (issue #54)"
                );
                let request: information::louis::LouisRequest = louis_request
                    .as_deref()
                    .map(read_json)
                    .transpose()?
                    .unwrap_or_default();
                let policy = model::RuntimePolicy {
                    generic_ode_solver,
                    num_threads: threads,
                    ..model::RuntimePolicy::default()
                };
                let _phase = ctx.progress.phase_with(
                    "information",
                    Some("complete_data_louis"),
                    progress_settings([
                        ("chains", request.chains.to_string()),
                        ("draws", request.draws.to_string()),
                        ("seed", request.seed.to_string()),
                    ]),
                );
                // The latent variable the identity is taken over: the individual parameter
                // wherever the plan is mu-referenced.
                let design = fit::expectation_maximization::MuDesign::new(
                    &plan,
                    population
                        .subjects
                        .iter()
                        .map(engine::covariates::resolve_subject_covariates)
                        .collect(),
                );
                let centering = fit::expectation_maximization::latent_centering(&plan, &design)
                    .map_err(anyhow::Error::msg)?;
                let report = information::louis::complete_data_louis_information(
                    &plan,
                    &population,
                    &policy,
                    &centering,
                    &request,
                )
                .map_err(anyhow::Error::msg)?;
                ctx.write_json(&report, output.as_deref())?;
                return Ok(Exit::Success);
            }
            let policy = model::RuntimePolicy {
                generic_ode_solver,
                num_threads: threads,
                ..model::RuntimePolicy::default()
            };
            // The declared operator, never "the FIM" (issue #76).
            let kind_name = information::kind_label(kind);
            let _phase = ctx.progress.phase_with(
                "information",
                Some(&kind_name),
                if kind == information::InformationKind::MonteCarloExpectedFim {
                    progress_settings([
                        ("samples", samples.to_string()),
                        ("seed", seed.to_string()),
                    ])
                } else {
                    progress_settings([])
                },
            );

            if matrix_free_check {
                let assert_matrices_close = |reconstructed: &[Vec<f64>],
                                             dense: &[Vec<f64>]|
                 -> Result<()> {
                    // A cell's unit is its two coordinates', which the diagonal states.
                    let unit = |i: usize, j: usize| {
                        (dense[i][i] * dense[j][j])
                            .abs()
                            .sqrt()
                            .max(dense[i][j].abs())
                    };
                    for (i, (row_rec, row_dense)) in reconstructed.iter().zip(dense).enumerate() {
                        for (j, (val_rec, val_dense)) in row_rec.iter().zip(row_dense).enumerate() {
                            if (val_rec - val_dense).abs() > 1e-10 * unit(i, j) {
                                anyhow::bail!("Matrix-free check failed: {val_rec} vs {val_dense}");
                            }
                        }
                    }
                    Ok(())
                };

                match kind {
                    information::InformationKind::IndividualExpectedFimAtEtaZero => {
                        let mf = information::matrix_free_expected_fim_eta_zero(
                            &plan,
                            &population,
                            generic_ode_solver,
                        )
                        .map_err(anyhow::Error::msg)?;
                        let dense = information::expected_fim_eta_zero(
                            &plan,
                            &population,
                            1e-5,
                            generic_ode_solver,
                        )
                        .map_err(anyhow::Error::msg)?;
                        let reconstructed = mf.to_explicit_matrix().map_err(anyhow::Error::msg)?;
                        assert_matrices_close(&reconstructed, &dense.values)?;
                    }
                    information::InformationKind::ConditionalGaussNewton => {
                        let mf = information::matrix_free_conditional_gauss_newton(
                            &plan,
                            &population,
                            &policy,
                        )
                        .map_err(anyhow::Error::msg)?;
                        let dense = information::conditional_gauss_newton(
                            &plan,
                            &population,
                            &policy,
                            1e-5,
                        )
                        .map_err(anyhow::Error::msg)?;
                        let reconstructed = mf.to_explicit_matrix().map_err(anyhow::Error::msg)?;
                        assert_matrices_close(&reconstructed, &dense.values)?;
                    }
                    information::InformationKind::PopulationObservedHessian => {
                        let mf = information::matrix_free_population_observed_hessian(
                            &plan,
                            &population,
                            &policy,
                        )
                        .map_err(anyhow::Error::msg)?;
                        let dense = information::population_observed_hessian(
                            &plan,
                            &population,
                            &policy,
                            1e-5,
                        )
                        .map_err(anyhow::Error::msg)?;
                        let reconstructed = mf.to_explicit_matrix().map_err(anyhow::Error::msg)?;
                        assert_matrices_close(&reconstructed, &dense.values)?;
                    }
                    other => anyhow::bail!(
                        "--matrix-free-check compares the matrix-free form of an information with \
                         its matrix, and {other:?} has no matrix-free form; \
                         individual_expected_fim_at_eta_zero, conditional_gauss_newton and \
                         population_observed_hessian have one"
                    ),
                }
            }

            let result = if kind == information::InformationKind::MonteCarloExpectedFim {
                let mc_config = information::MonteCarloInformationConfig { samples, seed };
                let mc_res =
                    information::monte_carlo_expected_fim(&plan, &population, &policy, &mc_config)
                        .map_err(|error| information_refusal(error, &plan, &population))?;
                mc_res.information
            } else {
                information::information_totals(kind, &plan, &population, &policy, 1e-5)
                    .map_err(|error| information_refusal(error, &plan, &population))?
                    .information
            };
            match information_events(kind, &plan, &population, &policy)? {
                None => ctx.write_json(&result, output.as_deref())?,
                Some(events) => {
                    let mut document = serde_json::to_value(&result)?;
                    document["model_events"] = serde_json::to_value(events)?;
                    ctx.write_json(&document, output.as_deref())?;
                }
            }
        }
        Command::Geometry {
            model: source,
            events,
            request,
            output,
            zero_variance: _,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let population = if ctx.exclude_zero_variance {
                let plan = ctx.compile_checked(&package, &population)?;
                ctx.declared_exclusion(&plan, population, generic_ode_solver)?
            } else {
                population
            };
            let _phase = ctx.progress.phase("geometry");
            let request = match request {
                Some(path) => read_json(&path)?,
                None => geometry::GeometryRequest::default(),
            };
            // Profile probes (issue #47) need the explore optimizer, so the composing entry point
            // runs; without `profile_probes` in the request it is exactly `analyze_geometry`.
            let result = mantra_api::geometry_probes::analyze_geometry_with_profile_probes(
                &package,
                &population,
                &model::RuntimePolicy {
                    generic_ode_solver,
                    ..model::RuntimePolicy::default()
                },
                &request,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&result, output.as_deref())?;
        }
        Command::LaplaceAdequacy {
            model: source,
            events,
            agq_nodes,
            agq_grid_factor,
            agq_anchor,
            information,
            fit: fit_path,
            threads,
            capture_failures,
            output,
            zero_variance: _,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let (package, fitted_estimates, generic_ode_solver) = match &fit_path {
                Some(path) => {
                    let (package, record, execution) = fitted::apply_fit(&package, path)?;
                    let solver = ctx.the_fits_solver(generic_ode_solver, execution.as_ref());
                    (package, Some(record), solver)
                }
                None => (package, None, generic_ode_solver),
            };
            let plan = ctx.compile_checked(&package, &population)?;
            let population = ctx.declared_exclusion(&plan, population, generic_ode_solver)?;
            let _phase = ctx.progress.phase("laplace_adequacy");
            let policy = model::RuntimePolicy {
                num_threads: threads,
                capture_subject_failures: capture_failures,
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            let measured = agq_nodes
                .map(|nodes| {
                    agq_request(Some(nodes), agq_grid_factor, agq_anchor)?;
                    Ok::<_, anyhow::Error>(
                        model::AgqSpec::new(
                            nodes,
                            agq_grid_factor.map(Into::into).unwrap_or_default(),
                        )
                        .anchored(agq_anchor.map(Into::into).unwrap_or_default()),
                    )
                })
                .transpose()?;
            if agq_nodes.is_none() && agq_grid_factor.is_some() {
                anyhow::bail!("--agq-grid-factor needs --agq-nodes of at least 2");
            }
            if agq_nodes.is_none() && agq_anchor.is_some() {
                anyhow::bail!("--agq-anchor needs --agq-nodes");
            }
            let mut report = geometry::laplace_adequacy::analyze_laplace_adequacy(
                &plan,
                &population,
                &policy,
                measured,
            )
            .map_err(anyhow::Error::msg)?;
            if let Some(spec) = measured.filter(|_| information) {
                report.information = Some(
                    geometry::laplace_information::analyze_laplace_information(
                        &plan,
                        &population,
                        &policy,
                        spec,
                    )
                    .map_err(anyhow::Error::msg)?,
                );
            }
            report.fitted_estimates = fitted_estimates;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::StructuralIdentifiability {
            model: source,
            request,
            held_request,
            output,
        } => {
            let bytes = fs::read(&source).with_context(|| format!("read {}", source.display()))?;
            let package = model::load_model_package(&bytes)
                .map_err(anyhow::Error::msg)?
                .package;
            let plan = package.compile().map_err(anyhow::Error::msg)?;
            let (plan, _) = apply_held_request(plan, &package, held_request.as_deref())?;
            let request_document: identifiability::StructuralIdentifiabilityRequest =
                read_json(&request)?;
            let _phase = ctx.progress.phase("structural identifiability");
            let report = identifiability::assess_structural(&plan, &request_document)
                .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::Identifiability {
            model: source,
            events,
            request,
            fit_report,
            held_request,
            threads,
            output,
            zero_variance: _,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let request_document: identifiability::IdentifiabilityRequest = read_json(&request)?;
            request_document.validate().map_err(anyhow::Error::msg)?;
            // Failed subjects stay in the report's denominators instead of aborting the operator.
            let mut policy = model::RuntimePolicy {
                num_threads: threads,
                capture_subject_failures: true,
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            let source_model_hash = package.semantic_hash().map_err(anyhow::Error::msg)?;
            let start_plan = ctx.compile_checked(&package, &population)?;
            let population = ctx.declared_exclusion(&start_plan, population, generic_ode_solver)?;
            let (start_plan, _) =
                apply_held_request(start_plan, &package, held_request.as_deref())?;
            let _phase = ctx.progress.phase("identifiability");
            let (plan, fitted_model_hash) = match (request_document.mode, &fit_report) {
                (identifiability::AssessmentMode::PostFit, Some(path)) => {
                    let fitted: fit::FitResult = read_fit_result(path)?;
                    policy = ctx.on_the_fits_solver(&policy, fitted.execution.as_ref());
                    require_matching_fit_objective(
                        &fitted,
                        request_document.marginal_approximation,
                        "mantra identifiability",
                    )?;
                    let (_, fitted_hash, plan) =
                        fit::compile_fitted_plan(&package, &fitted, &population)
                            .map_err(anyhow::Error::msg)?;
                    let (plan, _) = apply_held_request(plan, &package, held_request.as_deref())?;
                    (plan, Some(fitted_hash))
                }
                (identifiability::AssessmentMode::PostFit, None) => {
                    anyhow::bail!("request mode = post_fit requires --fit-report")
                }
                (identifiability::AssessmentMode::PreFitDesign, Some(_)) => anyhow::bail!(
                    "--fit-report was given but the request is mode pre_fit_design; set mode = \
                     post_fit so the report records the right provenance"
                ),
                (identifiability::AssessmentMode::PreFitDesign, None) => (start_plan.clone(), None),
            };
            let lineage = identifiability::Lineage {
                model_hash: source_model_hash,
                event_fingerprint: data::semantic_fingerprint(&load_events(&events)?.document)
                    .map_err(anyhow::Error::msg)?,
                request_hash: data::canonical_hash(&request_document)
                    .map_err(anyhow::Error::msg)?,
                fitted_model_hash,
                engine_version: env!("CARGO_PKG_VERSION").to_string(),
            };
            let report = identifiability::assess_post_fit(
                &plan,
                &start_plan,
                &population,
                &request_document,
                &policy,
                lineage,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::DesignMieBe {
            runtime,
            model: source,
            request,
            checkpoint,
            studies,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            design_mie_be_cli::run(
                ctx,
                &policy,
                &source,
                &request,
                checkpoint.as_deref(),
                studies.as_deref(),
                output.as_deref(),
            )?;
        }
        Command::MieBe {
            runtime,
            model: source,
            events,
            request,
            fit,
            scenario,
            parameter_uncertainty_report,
            sir_report,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let uncertainty = match (&parameter_uncertainty_report, &sir_report) {
                (Some(path), _) => mie_be_cli::UncertaintyInput::Report(path),
                (None, Some(path)) => mie_be_cli::UncertaintyInput::Sir(path),
                (None, None) => mie_be_cli::UncertaintyInput::Recorded,
            };
            mie_be_cli::run(
                ctx,
                &policy,
                &source,
                &events,
                &request,
                &fit,
                &scenario,
                uncertainty,
                output.as_deref(),
            )?;
        }
        Command::GeometricResiduals {
            runtime,
            model: source,
            events,
            request,
            fit,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            geometric_residuals_cli::run(
                ctx,
                &policy,
                &source,
                &events,
                &request,
                fit.as_deref(),
                output.as_deref(),
            )?;
        }
        Command::AverageModels {
            runtime,
            events,
            request,
            dry_run,
            checkpoint,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            average_models_cli::run(
                ctx,
                &policy,
                &events,
                &request,
                dry_run,
                checkpoint.as_deref(),
                output.as_deref(),
            )?;
        }
        Command::Postre { action } => {
            return postre_cli::run(ctx, action, generic_ode_solver);
        }
        Command::ProposeEffect { action } => {
            return effect_discovery_cli::run(ctx, action, generic_ode_solver);
        }
        Command::Aggregate { action } => {
            return aggregate_cli::run(ctx, action, generic_ode_solver);
        }
        Command::Qsp { action } => {
            return qsp_cli::run(ctx, action, generic_ode_solver);
        }
        Command::Pbpk { action } => {
            return pbpk_cli::run(ctx, action, generic_ode_solver);
        }
        Command::Reduce { action } => {
            return reduce_cli::run(ctx, action, generic_ode_solver);
        }
        Command::Mmf { action } => return mmf_cli::run(ctx, action),
        #[cfg(feature = "model-text")]
        Command::Dsl {
            action,
            trust_project,
        } => return dsl_cli::run(ctx, action, trust_project),
        Command::Exchange { action } => {
            exchange_cli::run(ctx, action, generic_ode_solver)?;
            return Ok(Exit::Success);
        }
        Command::Discriminate { action } => {
            return discriminate_cli::run(ctx, action, generic_ode_solver);
        }
        Command::EvaluatePoint {
            model: source,
            events,
            point,
            chart,
            output,
        } => {
            evaluate_point_cli::run(
                ctx,
                generic_ode_solver,
                &source,
                &events,
                &point,
                chart,
                output.as_deref(),
            )?;
        }
        Command::CausalEr {
            runtime,
            model: source,
            events,
            request,
            fit,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            causal_er_cli::run(
                ctx,
                &policy,
                &source,
                &events,
                &request,
                &fit,
                output.as_deref(),
            )?;
        }
        Command::BenchmarkFit {
            model: source,
            events,
            request,
            held_request,
            start_package,
            output,
            runtime,
            zero_variance: _,
        } => {
            return benchmark_fit_cli::run(
                ctx,
                &runtime,
                generic_ode_solver,
                &source,
                &events,
                &request,
                held_request.as_deref(),
                start_package.as_deref(),
                output.as_deref(),
            );
        }
        Command::Uncertainty {
            model: source,
            events,
            fit_result,
            request,
            draws,
            d_ofv,
            threads,
            capture_failures,
            output,
            bundle,
            model_source: _,
            overwrite,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let population = ctx.recorded_exclusion(&package, &fit_result, population)?;
            let _phase = ctx.progress.phase("uncertainty");
            // Issue #185: a fit of any latent structure, estimated by its structure's provider.
            let mut fitted = read_any_fit_result(&fit_result)?;
            let structure = fitted.latent_structure();
            anyhow::ensure!(
                !capture_failures || structure == engine::LatentStructure::SingleLevel,
                "--capture-failures is not read by the uncertainty of a fit of {} plans (issue \
                 #185)",
                structure.name()
            );
            let request_document = fit::AnyUncertaintyRequest::parse(
                structure,
                request.as_deref().map(read_json::<Value>).transpose()?,
                draws,
                d_ofv,
            )
            .map_err(anyhow::Error::msg)?;
            let policy = model::RuntimePolicy {
                num_threads: threads,
                capture_subject_failures: capture_failures,
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            let policy = ctx.on_the_fits_solver(&policy, fitted.execution());
            fit::estimate_uncertainty_for(
                &package,
                &mut fitted,
                &population,
                &policy,
                &request_document,
            )
            .map_err(anyhow::Error::msg)?;
            let (diagnostics, failed) = fitted
                .uncertainty_counts()
                .expect("the uncertainty was just estimated");
            ctx.progress.failures("failed_draws", failed);
            if let Some(ref bundle_dir) = bundle {
                let status = if fitted.uncertainty_qualified() {
                    bundle::RunBundleStatus::Success
                } else {
                    bundle::RunBundleStatus::Partial
                };
                let builder = bundle::RunBundleBuilder::new(
                    bundle::new_bundle_id(),
                    "parameter-uncertainty",
                    status,
                    ctx.frontend.environment(),
                    fs::read(&source)?,
                    fs::read(&events)?,
                    serde_json::to_vec_pretty(&policy)?,
                )
                .with_artifact(
                    "estimates",
                    "estimates.json",
                    "fit_estimates_with_parameter_uncertainty",
                    serde_json::to_vec_pretty(&fitted)?,
                )
                .with_artifact(
                    "uncertainty-request",
                    "uncertainty-request.json",
                    request_document.request_kind(),
                    request_document.to_pretty().map_err(anyhow::Error::msg)?,
                )
                .with_artifact(
                    "parameter-uncertainty",
                    "parameter-uncertainty.json",
                    request_document.report_kind(),
                    fitted
                        .uncertainty_pretty()
                        .map_err(anyhow::Error::msg)?
                        .expect("the uncertainty was just estimated"),
                )
                .with_counts(diagnostics, failed);
                let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }
            if output.is_some() || bundle.is_none() {
                // The report in its own type, so its fields keep their order.
                match &fitted {
                    fit::AnyFitResult::SingleLevel(r) => {
                        ctx.write_json(&r.uncertainty, output.as_deref())
                    }
                    fit::AnyFitResult::Occasion(r) => {
                        ctx.write_json(&r.uncertainty, output.as_deref())
                    }
                    fit::AnyFitResult::Group(r) => {
                        ctx.write_json(&r.uncertainty, output.as_deref())
                    }
                    fit::AnyFitResult::GroupChain(r) => {
                        ctx.write_json(&r.uncertainty, output.as_deref())
                    }
                    fit::AnyFitResult::GroupOccasion(r) => {
                        ctx.write_json(&r.uncertainty, output.as_deref())
                    }
                    fit::AnyFitResult::SegmentedOccasion(r) => {
                        ctx.write_json(&r.uncertainty, output.as_deref())
                    }
                }?;
            }
        }
        Command::Sir {
            model: source,
            events,
            fit_result,
            request,
            mode_search_start,
            threads,
            capture_failures,
            output,
            uncertainty_output,
            bundle,
            model_source: _,
            overwrite,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let population = ctx.recorded_exclusion(&package, &fit_result, population)?;
            let _phase = ctx.progress.phase("sir");
            // Issue #237: a single-level or an occasion-level fit.
            let fitted = read_any_fit_result(&fit_result)?;
            let mut request_document: fit::SirRequest = request
                .as_deref()
                .map(read_json)
                .transpose()?
                .unwrap_or_default();
            if let Some(start) = mode_search_start {
                request_document.mode_search_start = start.into();
            }
            request_document.validate().map_err(anyhow::Error::msg)?;
            let policy = model::RuntimePolicy {
                num_threads: threads,
                capture_subject_failures: capture_failures,
                generic_ode_solver,
                ..model::RuntimePolicy::default()
            };
            let policy = ctx.on_the_fits_solver(&policy, fitted.execution());
            let report = fit::estimate_sir_uncertainty_for(
                &package,
                &fitted,
                &population,
                &policy,
                &request_document,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.progress.failures(
                "failed_candidates",
                report.candidate_counts().evaluation_failed,
            );
            let uncertainty = report.uncertainty();
            if let Some(path) = uncertainty_output.as_deref() {
                ctx.write_json(&uncertainty, Some(path))?;
            }
            if let Some(ref bundle_dir) = bundle {
                let status = if report.qualified() {
                    bundle::RunBundleStatus::Success
                } else {
                    bundle::RunBundleStatus::Partial
                };
                let builder = bundle::RunBundleBuilder::new(
                    bundle::new_bundle_id(),
                    "sir-uncertainty",
                    status,
                    ctx.frontend.environment(),
                    fs::read(&source)?,
                    fs::read(&events)?,
                    serde_json::to_vec_pretty(&policy)?,
                )
                .with_artifact(
                    "estimates",
                    "estimates.json",
                    bundle::FIT_ESTIMATES_KIND,
                    match &fitted {
                        fit::AnyFitResult::SingleLevel(single) => {
                            serde_json::to_vec_pretty(single)?
                        }
                        other => serde_json::to_vec_pretty(other)?,
                    },
                )
                .with_artifact(
                    "sir-request",
                    "sir-request.json",
                    "sir_request",
                    serde_json::to_vec_pretty(&request_document)?,
                )
                .with_artifact(
                    "sir-report",
                    "sir-report.json",
                    "sir_report",
                    serde_json::to_vec_pretty(&report)?,
                )
                .with_artifact(
                    "parameter-uncertainty",
                    "parameter-uncertainty.json",
                    "parameter_uncertainty_report",
                    serde_json::to_vec_pretty(&uncertainty)?,
                )
                .with_counts(
                    report.diagnostics().len(),
                    report.candidate_counts().evaluation_failed
                        + report.candidate_counts().outside_declared_domain,
                );
                let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }
            if output.is_some() || bundle.is_none() {
                ctx.write_json(&report, output.as_deref())?;
            }
        }
        Command::Fit {
            entry_law: _,
            zero_variance: _,
            checkpoint,
            model: source,
            events,
            args,
        } => {
            let flags = FitFlags::of_args(&args);
            let (flags_are_default, flags_resolved) = (flags.is_default()?, flags.resolve());
            // A field written `: _` is one `flags` has read.
            let FitArgs {
                max_iterations: _,
                stopping: _,
                audit: _,
                marginal,
                saddle: _,
                optimizer: _,
                runtime,
                ode_solver,
                fixed_effect_metric: _,
                uncertainty_request,
                uncertainty_draws,
                uncertainty_d_ofv,
                no_uncertainty,
                held_request,
                output_trace_request,
                search_request,
                search_project,
                trust_region_step,
                trust_region_bounds,
                block_schedule,
                group_lasso_request,
                population_objective: _,
                first_order_information: _,
                prior_moment_nodes: _,
                fisher_rao_request,
                its_request,
                saem_request,
                importance_request,
                importance_em_request,
                variational_request,
                variational_step_check,
                sampling_request,
                support_request,
                segmentation_request,
                latent_seed,
                stage_request,
                population_prior,
                inner_treatment: _,
                inexact_inner_max_iterations: _,
                occasion_metric: _,
                logdet_finite_difference_step: _,
                occasion_logdet: _,
                output,
                bundle,
                model_source: _,
                #[cfg(feature = "model-text")]
                    build_record: _,
                overwrite,
                latent_coordinates: _,
            } = *args;
            let flag_config_is_default = flags_are_default
                && fisher_rao_request.is_none()
                && its_request.is_none()
                && saem_request.is_none()
                && importance_request.is_none()
                && importance_em_request.is_none()
                && variational_request.is_none()
                && sampling_request.is_none()
                && support_request.is_none()
                && segmentation_request.is_none()
                && search_request.is_none()
                && trust_region_step == "riemannian"
                && trust_region_bounds.is_none()
                && block_schedule.is_none()
                && group_lasso_request.is_none()
                && population_prior.is_none()
                && ctx.entry_law.is_none();
            if let Some(path) = &stage_request {
                let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
                *ctx.stage_request.borrow_mut() = Some(bytes);
            }
            let stage_request: Option<fit::pipeline::StageFitRequest> =
                stage_request.as_deref().map(read_json).transpose()?;
            if let Some(stage) = &stage_request {
                anyhow::ensure!(
                    flag_config_is_default,
                    "--stage-request sets the optimizer and the whole fit configuration; it \
                     cannot be combined with a flag that sets either (issue #305)"
                );
                stage.validate().map_err(anyhow::Error::msg)?;
            }
            let (flag_config, flag_optimizer, flag_latent_settings) = flags_resolved?;
            let fisher_rao: Option<fit::FisherRaoTrustRegionPolicy> =
                fisher_rao_request.as_deref().map(read_json).transpose()?;
            let iterative_two_stage: Option<fit::IterativeTwoStagePolicy> =
                its_request.as_deref().map(read_json).transpose()?;
            let saem: Option<fit::SaemPolicy> =
                saem_request.as_deref().map(read_json).transpose()?;
            let importance_sampling: Option<fit::ImportanceSamplingPolicy> =
                importance_request.as_deref().map(read_json).transpose()?;
            let importance_em: Option<fit::ImportanceEmPolicy> = importance_em_request
                .as_deref()
                .map(read_json)
                .transpose()?;
            let mut variational: Option<fit::VariationalPolicy> =
                variational_request.as_deref().map(read_json).transpose()?;
            if let (Some(rules), Some(check)) = (&mut variational, variational_step_check) {
                rules.step_check = match check.as_str() {
                    "next-draws" => fit::variational::StepCheck::NextDraws,
                    _ => fit::variational::StepCheck::SameDraws,
                };
            }
            let posterior_sampling: Option<fit::PosteriorSamplingPolicy> =
                sampling_request.as_deref().map(read_json).transpose()?;
            let support_distribution: Option<fit::SupportDistributionPolicy> =
                support_request.as_deref().map(read_json).transpose()?;
            let segmentation = segmentation_request
                .as_deref()
                .map(|path| {
                    let bytes =
                        fs::read(path).with_context(|| format!("read {}", path.display()))?;
                    engine::segmentation::SegmentationRequest::from_slice(&bytes)
                        .map(Box::new)
                        .map_err(anyhow::Error::msg)
                })
                .transpose()?;
            let latent_seed: Option<fit::stage::LatentSeed> =
                latent_seed.as_deref().map(read_json).transpose()?;
            let population_prior =
                prior_cli::read_population_prior(population_prior.as_deref(), &events)?;
            let (package, population) = ctx.load(&source, &events)?;
            let plan = ctx.compile_checked(&package, &population)?;
            let population = ctx.declared_exclusion(&plan, population, generic_ode_solver)?;
            // Issue #185: the plan's latent structure picks the fitter. An occasion- or
            // group-level plan is fitted by its structure's fitter, stepped by an optimizer the
            // structure lists (issue #314), which reads none of the single-level fit's requests
            // below but a population search's.
            let structure =
                engine::latent_structure(&plan, "mantra fit").map_err(anyhow::Error::msg)?;
            // A stage request carries the structured settings too (issue #315); the flags that
            // set them are refused beside one above.
            let latent_settings = match &stage_request {
                Some(stage) => stage.latent_structure,
                None => flag_latent_settings,
            };
            if structure != engine::LatentStructure::SingleLevel {
                // Every structure's fitter reads a held request (issue #325).
                for (given, flag) in [
                    (!output_trace_request.is_empty(), "--output-trace-request"),
                    (latent_seed.is_some(), "--latent-seed"),
                ] {
                    anyhow::ensure!(
                        !given,
                        "{flag} is not read by the fit of {} plans, which their structure's \
                         fitter runs (issues #185, #314)",
                        structure.name()
                    );
                }
            }
            let (plan, held_request_document) =
                apply_held_request(plan, &package, held_request.as_deref())?;
            // Read before the fit so a malformed request fails in seconds, not after it.
            let trace_requests: Vec<engine::output_trace::OutputTraceRequest> =
                output_trace_request
                    .iter()
                    .map(|path| read_json(path))
                    .collect::<Result<_>>()?;
            let search_request_bytes = search_request
                .as_deref()
                .map(|path| fs::read(path).with_context(|| format!("read {}", path.display())))
                .transpose()?;
            let global_search = search_request_bytes
                .as_deref()
                .map(|bytes| {
                    let mut request: fit::global_search::GlobalSearchRequest =
                        serde_json::from_slice(bytes).context("parse the search request")?;
                    resolve_attempt_seeds(
                        &mut request,
                        search_project.as_deref(),
                        &package,
                        &population,
                    )?;
                    request.validate().map_err(anyhow::Error::msg)?;
                    Ok::<_, anyhow::Error>(Box::new(request))
                })
                .transpose()?;
            let group_lasso_bytes = group_lasso_request
                .as_deref()
                .map(|path| fs::read(path).with_context(|| format!("read {}", path.display())))
                .transpose()?;
            let group_lasso = group_lasso_bytes
                .as_deref()
                .map(|bytes| {
                    let request: fit::group_lasso::GroupLassoRequest =
                        serde_json::from_slice(bytes).context("parse the group-LASSO request")?;
                    request.check().map_err(anyhow::Error::msg)?;
                    Ok::<_, anyhow::Error>(Box::new(request))
                })
                .transpose()?;
            if group_lasso.is_some()
                && (uncertainty_request.is_some()
                    || uncertainty_draws.is_some()
                    || uncertainty_d_ofv)
            {
                // Refused before the fit (issue #323): the step would refuse it alone.
                anyhow::bail!(fit::group_lasso::penalized_refusal(
                    &fit::group_lasso::lasso_objective_name("the objective"),
                    "the fit's parameter uncertainty",
                ));
            }
            // Issue #413: the box is read before the fit, so a malformed one fails in seconds.
            let trust_region_step = match (trust_region_step.as_str(), &trust_region_bounds) {
                ("conventional", bounds) => {
                    fit::TrustRegionStep::Conventional(match bounds.as_deref() {
                        Some(path) => read_json(path)?,
                        None => fit::ConventionalTrustRegion::default(),
                    })
                }
                (_, Some(_)) => anyhow::bail!(
                    "--trust-region-bounds declares the box of `--trust-region-step \
                     conventional`; rtr's own step takes no box (issue #413)"
                ),
                (_, None) => fit::TrustRegionStep::Riemannian,
            };
            let block_schedule = block_schedule
                .map(|text| -> Result<fit::block_schedule::BlockSchedule> {
                    let steps: Option<(usize, usize)> = text
                        .split_once(',')
                        .and_then(|(n, p)| Some((n.trim().parse().ok()?, p.trim().parse().ok()?)));
                    let (network_steps, population_steps) = steps.with_context(|| {
                        format!("--block-schedule takes two step counts, as `5,5`; got {text:?}")
                    })?;
                    Ok(fit::block_schedule::BlockSchedule {
                        network_steps,
                        population_steps,
                    })
                })
                .transpose()?;
            let config = fit::FitConfig {
                global_search,
                group_lasso,
                trust_region_step,
                block_schedule,
                fisher_rao,
                iterative_two_stage,
                saem,
                importance_sampling,
                importance_em,
                variational,
                posterior_sampling,
                support_distribution,
                segmentation,
                population_prior: population_prior
                    .as_ref()
                    .map(|(_, document)| document.clone()),
                entry_law: ctx.entry_law,
                ..flag_config
            };
            let (config, opt_kind) = match &stage_request {
                Some(stage) => (stage.config.clone(), stage.optimizer),
                None => (config, flag_optimizer),
            };
            let mut config = config;
            // A latent seed starts the mode searches of a fitter that has them (issue #307).
            if let Some(seed) = &latent_seed {
                anyhow::ensure!(
                    fit::pipeline::starts_from_modes(opt_kind),
                    "--latent-seed starts conditional-mode searches, which {} does not start from \
                     (issue #307)",
                    opt_kind.name()
                );
                let start = fit::pipeline::latent_start_of(seed, &plan, &Default::default())
                    .map_err(|why| anyhow::anyhow!("--latent-seed: {why}"))?;
                config.latent_start = Some(std::sync::Arc::new(start));
            }
            let policy = with_solver_choice(
                runtime.policy(generic_ode_solver, marginal.max_points())?,
                ode_solver.as_deref(),
                ctx.names_a_solver,
            )?;
            let threads = runtime.threads;
            anyhow::ensure!(
                checkpoint.resume.is_none() || fit::checkpointing::writes_checkpoints(opt_kind),
                "--resume keeps the checkpoints of a stage that writes them (importance-em, nuts, \
                 metropolis-gibbs; issue #304); --optimizer {} writes none",
                opt_kind.name()
            );
            if structure != engine::LatentStructure::SingleLevel
                && (stage_request.is_some() || !opt_kind.fits_marginal_objective())
            {
                // Refused by name where a stage is not defined for this structure (issue
                // #315): a recovery stage runs below, on the first-order path; a plain marginal
                // fit is checked by its structure's fitter (`AnyFitConfig::resolve`).
                fit::pipeline::validate_stage_for(
                    stage_request
                        .as_ref()
                        .map_or("fit", |stage| stage.stage_id.as_str()),
                    opt_kind,
                    &config,
                    &latent_settings,
                    structure,
                )
                .map_err(anyhow::Error::msg)?;
            }
            // Issue #382: a plan with nothing to estimate is fitted as one evaluation, which has no
            // parameter uncertainty; asking for draws, a dOFV check or a request of one is refused
            // before the fit, and the default step is simply not run.
            if opt_kind.fits_marginal_objective() && fit::estimates_no_coordinate(&plan) {
                anyhow::ensure!(
                    uncertainty_request.is_none()
                        && uncertainty_draws.is_none()
                        && !uncertainty_d_ofv,
                    "an uncertainty request, draws or a dOFV check was given, but {}",
                    fit::no_estimated_coordinate::UNCERTAINTY_NOT_APPLICABLE
                );
            }
            if structure != engine::LatentStructure::SingleLevel
                && opt_kind.fits_marginal_objective()
            {
                let resolved =
                    fit::AnyFitConfig::resolve(opt_kind, &plan, &policy, &config, &latent_settings)
                        .map_err(anyhow::Error::msg)?;
                anyhow::ensure!(
                    !no_uncertainty
                        || (uncertainty_request.is_none()
                            && uncertainty_draws.is_none()
                            && !uncertainty_d_ofv),
                    "--no-uncertainty cannot be combined with uncertainty request, draw, or dOFV \
                     options"
                );
                // Parsed for the plan's structure before the fit, so a malformed request fails
                // in seconds.
                let uncertainty = (!no_uncertainty)
                    .then(|| {
                        fit::AnyUncertaintyRequest::parse(
                            structure,
                            uncertainty_request
                                .as_deref()
                                .map(read_json::<Value>)
                                .transpose()?,
                            uncertainty_draws,
                            uncertainty_d_ofv,
                        )
                        .and_then(|request| {
                            // Checked before the fit (issue #323).
                            request.check_before_fit(config.population_prior.is_some())?;
                            Ok(request)
                        })
                        .map_err(anyhow::Error::msg)
                    })
                    .transpose()?;
                if let Some(sink) = ctx.preview {
                    sink.fit(preview::ResolvedFit {
                        structure,
                        optimizer: resolved.optimizer(),
                        config: resolved.fit_config(),
                        latent_settings: &latent_settings,
                        held: held_request_document.as_ref(),
                        uncertainty: match &uncertainty {
                            Some(_) if fit::estimates_no_coordinate(&plan) => {
                                fit::no_estimated_coordinate::UNCERTAINTY_NOT_APPLICABLE.to_string()
                            }
                            Some(_) => format!(
                                "the {} fitter's uncertainty report after the fit",
                                structure.name()
                            ),
                            None => "none (--no-uncertainty)".to_string(),
                        },
                    })?;
                    return Ok(Exit::Success);
                }
                fit_structured(
                    ctx,
                    StructuredFit {
                        source: &source,
                        events: &events,
                        package: &package,
                        population: &population,
                        plan: &plan,
                        policy: &policy,
                        resolved,
                        threads,
                        uncertainty,
                        population_prior: population_prior
                            .as_ref()
                            .map(|(bytes, _)| bytes.as_slice()),
                        search_request: search_request_bytes.as_deref(),
                        group_lasso_request: group_lasso_bytes.as_deref(),
                        output: output.as_deref(),
                        bundle: bundle.as_deref(),
                        overwrite,
                    },
                )?;
                return Ok(Exit::Success);
            }
            if latent_settings != fit::LatentStructureSettings::default() {
                // Refused by name: only a structured plan's fit reads these.
                fit::AnyFitConfig::resolve(opt_kind, &plan, &policy, &config, &latent_settings)
                    .map_err(anyhow::Error::msg)?;
            }
            if !config.population_objective.is_default() {
                let saem_stage = config.population_objective.is_saem();
                let importance_stage = config.population_objective.is_importance_sampling();
                let importance_em_stage = config.population_objective.is_importance_em();
                let variational_stage = config.population_objective.is_variational();
                let posterior_stage = config.population_objective.is_posterior_sampling();
                let discrete_stage = config.population_objective.is_discrete_mixing();
                let iterative = config.population_objective.is_iterative_two_stage()
                    || saem_stage
                    || importance_stage
                    || importance_em_stage
                    || variational_stage
                    || posterior_stage
                    || discrete_stage;
                let (objective, issue) = if discrete_stage {
                    ("a DiscreteMixingContinuous".to_string(), "#304")
                } else if posterior_stage {
                    ("a BayesianJointContinuous".to_string(), "#304")
                } else if variational_stage {
                    ("a GaussianVariationalBound".to_string(), "#55")
                } else if importance_em_stage {
                    ("an ImportanceSamplingEm".to_string(), "#304")
                } else if importance_stage {
                    ("an ImportanceSamplingContinuous".to_string(), "#54")
                } else if saem_stage {
                    ("a StochasticApproximationEm".to_string(), "#54")
                } else if iterative {
                    ("an IterativeTwoStageGaussian".to_string(), "#307")
                } else {
                    (
                        format!("a {}", config.population_objective.name(&config)),
                        "#222",
                    )
                };
                anyhow::ensure!(
                    uncertainty_request.is_none()
                        && uncertainty_draws.is_none()
                        && !uncertainty_d_ofv,
                    "{}",
                    if iterative {
                        format!(
                            "{objective} fit is a recovery stage and computes no parameter \
                             uncertainty; its uncertainty options would have no effect (issue \
                             {issue})"
                        )
                    } else {
                        format!(
                            "{objective} fit reports its covariance from the same law's Fisher \
                             information in its result; the uncertainty options of a marginal \
                             fit (request, draws, dOFV) are not built for it and would have no \
                             effect (issue {issue})"
                        )
                    }
                );
                anyhow::ensure!(
                    trace_requests.is_empty(),
                    "--output-trace-request reads a marginal fit's conditional modes, which {objective} \
                     stage result does not report as one (issue {issue})"
                );
                if let Some(sink) = ctx.preview {
                    sink.fit(preview::ResolvedFit {
                        structure,
                        optimizer: opt_kind,
                        config: &config,
                        latent_settings: &latent_settings,
                        held: held_request_document.as_ref(),
                        uncertainty: if iterative {
                            "none: a recovery stage computes no parameter uncertainty".to_string()
                        } else if no_uncertainty {
                            "none (--no-uncertainty)".to_string()
                        } else {
                            "the same law's Fisher information, in the stage result".to_string()
                        },
                    })?;
                    return Ok(Exit::Success);
                }
                let checkpointing = checkpoint.checkpointing(
                    json!({
                        "command": "fit",
                        "optimizer": opt_kind.name(),
                        "package": &package,
                        "population": &population,
                        "held": &held_request_document,
                        "configuration": &config,
                    }),
                    &policy,
                )?;
                let _phase = ctx.progress.phase("fit");
                let mut stage = with_checkpointing(checkpointing, || {
                    fit::stage::fit_stage(
                        stage_request
                            .as_ref()
                            .map_or("fit", |stage| stage.stage_id.as_str()),
                        opt_kind,
                        &plan,
                        &population,
                        &policy,
                        &config,
                    )
                })
                .map_err(anyhow::Error::msg)?;
                if no_uncertainty {
                    stage.omit_own_uncertainty(NO_UNCERTAINTY_REASON);
                }
                let failures = stage.header.standing.failed_subjects;
                ctx.progress.failures("failed_subjects", failures);
                if let Some(ref bundle_dir) = bundle {
                    let model_bytes = fs::read(&source)
                        .with_context(|| format!("read model package from {}", source.display()))?;
                    let events_bytes = fs::read(&events)
                        .with_context(|| format!("read events from {}", events.display()))?;
                    // A posterior sample's draws go to their own artifact, checked against the
                    // digest its result records; without a bundle they stay in the result.
                    let posterior_draws = match stage.posterior_sample_mut() {
                        Some(sample) => sample
                            .take_draws_ndjson()
                            .map_err(anyhow::Error::msg)?
                            .map(|text| (sample.draws_artifact.filename.clone(), text)),
                        None => None,
                    };
                    let complete = stage.header.converged
                        || stage
                            .posterior_sample()
                            .is_some_and(fit::PosteriorSampleResult::qualified)
                        || stage
                            .support_distribution()
                            .is_some_and(fit::SupportDistributionResult::completed);
                    let status = if complete {
                        bundle::RunBundleStatus::Success
                    } else {
                        bundle::RunBundleStatus::Partial
                    };
                    let bundle_id = bundle::new_bundle_id();
                    let mut builder = bundle::RunBundleBuilder::new(
                        bundle_id,
                        "fit",
                        status,
                        ctx.frontend.environment(),
                        model_bytes,
                        events_bytes,
                        serde_json::to_vec_pretty(&policy).context("serialize runtime policy")?,
                    )
                    .with_artifact(
                        "stage-result",
                        "stage-result.json",
                        bundle::FIT_STAGE_RESULT_KIND,
                        serde_json::to_vec_pretty(&stage).context("serialize the stage result")?,
                    )
                    .with_artifact(
                        "configuration",
                        "configuration.json",
                        "fit_configuration",
                        serde_json::to_vec_pretty(&config).context("serialize configuration")?,
                    )
                    .with_counts(failures, failures);
                    if let Some((bytes, _)) = &population_prior {
                        builder = builder.with_artifact(
                            "population-prior",
                            "population-prior.json",
                            "population_prior",
                            bytes.clone(),
                        );
                    }
                    if let Some(fo) = stage.first_order() {
                        if !fo.evaluation.failures.is_empty() {
                            builder = builder.with_artifact(
                                "failures",
                                "failures.json",
                                "first_order_subject_failures",
                                serde_json::to_vec_pretty(&fo.evaluation.failures)?,
                            );
                        }
                    }
                    if let Some(importance) = stage.importance_evaluation() {
                        if !importance.failures.is_empty() {
                            builder = builder.with_artifact(
                                "failures",
                                "failures.json",
                                "importance_sampling_subject_failures",
                                serde_json::to_vec_pretty(&importance.failures)?,
                            );
                        }
                    }
                    if let Some(saem) = stage.saem() {
                        if !saem.failures.is_empty() {
                            builder = builder.with_artifact(
                                "failures",
                                "failures.json",
                                "saem_subject_failures",
                                serde_json::to_vec_pretty(&saem.failures)?,
                            );
                        }
                    }
                    if let Some(its) = stage.iterative_two_stage() {
                        if !its.failures.is_empty() {
                            builder = builder.with_artifact(
                                "failures",
                                "failures.json",
                                "iterative_two_stage_subject_failures",
                                serde_json::to_vec_pretty(&its.failures)?,
                            );
                        }
                    }
                    if let Some((filename, text)) = posterior_draws {
                        builder = builder.with_artifact(
                            "posterior-draws",
                            filename,
                            "posterior_draws",
                            text.into_bytes(),
                        );
                    }
                    if let Some(ref held_document) = held_request_document {
                        builder = builder.with_artifact(
                            "held-request",
                            "held-request.json",
                            "held_parameter_request",
                            serde_json::to_vec_pretty(held_document)?,
                        );
                    }
                    let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                    if output.is_none() {
                        ctx.frontend
                            .stdout(&serde_json::to_string_pretty(&manifest)?);
                    }
                }
                if output.is_some() || bundle.is_none() {
                    ctx.write_json(&stage, output.as_deref())?;
                }
                return Ok(Exit::Success);
            }
            anyhow::ensure!(
                !no_uncertainty
                    || (uncertainty_request.is_none()
                        && uncertainty_draws.is_none()
                        && !uncertainty_d_ofv),
                "--no-uncertainty cannot be combined with uncertainty request, draw, or dOFV options"
            );
            // Read and checked before the fit (issue #323): what is left for the step after it is
            // evaluating the uncertainty at the fitted point, whose error keeps the fit.
            let uncertainty_request_document = (!no_uncertainty)
                .then(|| {
                    parameter_uncertainty_request(
                        uncertainty_request.as_deref(),
                        uncertainty_draws,
                        uncertainty_d_ofv,
                    )
                })
                .transpose()?;
            if let Some(ref request_document) = uncertainty_request_document {
                fit::check_uncertainty_request_before_fit(
                    request_document,
                    config.population_prior.is_some(),
                )
                .map_err(anyhow::Error::msg)?;
            }
            if let Some(sink) = ctx.preview {
                // What the fitter's own entry refuses of this optimizer, plan and configuration.
                // `validate_fit_request` is the check every fitter makes on entry.
                fit::validate_fit_request(opt_kind, &config).map_err(anyhow::Error::msg)?;
                // And the population's size against Omega, before the first evaluation.
                if fit::asks_population_size(opt_kind, &config, &plan) {
                    fit::validate_population_size(&plan, &population, &config)
                        .map_err(anyhow::Error::msg)?;
                }
                fit::AnyFitConfig::resolve(opt_kind, &plan, &policy, &config, &latent_settings)
                    .map_err(anyhow::Error::msg)?;
                sink.fit(preview::ResolvedFit {
                    structure,
                    optimizer: opt_kind,
                    config: &config,
                    latent_settings: &latent_settings,
                    held: held_request_document.as_ref(),
                    uncertainty: match &uncertainty_request_document {
                        Some(_) if fit::estimates_no_coordinate(&plan) => {
                            fit::no_estimated_coordinate::UNCERTAINTY_NOT_APPLICABLE.to_string()
                        }
                        Some(_) if config.group_lasso.is_some() => {
                            "none: a penalized estimate has no standard error \
                             (uncertainty_unavailable names it)"
                                .to_string()
                        }
                        Some(_) => "the parameter uncertainty report after the fit; an error in \
                                    it keeps the fit (uncertainty_unavailable)"
                            .to_string(),
                        None => "none (--no-uncertainty)".to_string(),
                    },
                })?;
                return Ok(Exit::Success);
            }
            let _phase = ctx.progress.phase_with(
                "fit",
                None,
                progress_settings([
                    ("optimizer", opt_kind.name().to_string()),
                    (
                        "threads",
                        threads.map_or_else(|| "default".to_string(), |n| n.to_string()),
                    ),
                    ("max_iterations", config.max_iterations.to_string()),
                ]),
            );
            let mut result =
                fit::fit_with_optimizer(opt_kind, &plan, &population, &policy, &config)
                    .map_err(anyhow::Error::msg)?;
            {
                let (stamp_source, fingerprints) =
                    decomposition_stamp(&package, &events, &plan, &population)?;
                if let Some(d) = result.objective_decomposition.as_deref_mut() {
                    d.stamp(stamp_source, &fingerprints);
                }
                if let Some(d) = result
                    .population_evaluation
                    .objective_decomposition
                    .as_deref_mut()
                {
                    d.stamp_fingerprints(&fingerprints);
                }
            }
            ctx.progress.failures(
                "failed_subjects",
                result.population_evaluation.failures.len(),
            );
            ctx.warn_conditional_hessian_audit(result.conditional_hessian_audit.as_ref());
            if let Some(ref request_document) = uncertainty_request_document {
                let _phase = ctx.progress.phase("uncertainty");
                let unavailable = fit::record_parameter_uncertainty(
                    &package,
                    &mut result,
                    &population,
                    &policy,
                    request_document,
                );
                ctx.warn_uncertainty_unavailable(unavailable.as_deref());
            }

            let _phase = (!trace_requests.is_empty()).then(|| ctx.progress.phase("output_traces"));
            let trace_reports = if trace_requests.is_empty() {
                Vec::new()
            } else {
                let event_fingerprint = data::semantic_fingerprint(&load_events(&events)?.document)
                    .map_err(anyhow::Error::msg)?;
                trace_requests
                    .iter()
                    .map(|request| {
                        fit::fitted_output_trace(
                            &package,
                            &result,
                            &population,
                            &event_fingerprint,
                            request,
                            ctx.the_fits_solver(generic_ode_solver, result.execution.as_ref()),
                            threads.unwrap_or(1),
                        )
                        .map_err(anyhow::Error::msg)
                    })
                    .collect::<Result<Vec<_>>>()?
            };

            if let Some(ref bundle_dir) = bundle {
                let model_bytes = fs::read(&source)
                    .with_context(|| format!("read model package from {}", source.display()))?;
                let events_bytes = fs::read(&events)
                    .with_context(|| format!("read events from {}", events.display()))?;
                let policy_bytes =
                    serde_json::to_vec_pretty(&policy).context("serialize runtime policy")?;
                let estimates_bytes = serde_json::to_vec_pretty(&fit::any_fit::tagged(&result))
                    .context("serialize estimates")?;
                let config_bytes =
                    serde_json::to_vec_pretty(&config).context("serialize configuration")?;
                let subject_results_bytes =
                    serde_json::to_vec_pretty(&result.population_evaluation)
                        .context("serialize subject results")?;

                // An uncertainty step that ended in a named error is a counted failure (issue
                // #323).
                let uncertainty_unavailable = result.uncertainty_unavailable.is_some();
                let uncertainty_qualified = !uncertainty_unavailable
                    && result
                        .uncertainty
                        .as_ref()
                        .is_none_or(|report| report.qualification.qualified);
                let status = if result.converged && uncertainty_qualified {
                    bundle::RunBundleStatus::Success
                } else {
                    bundle::RunBundleStatus::Partial
                };

                let env = ctx.frontend.environment();
                let bundle_id = bundle::new_bundle_id();

                let mut builder = bundle::RunBundleBuilder::new(
                    bundle_id,
                    "fit",
                    status,
                    env,
                    model_bytes,
                    events_bytes,
                    policy_bytes,
                )
                .with_artifact(
                    "estimates",
                    "estimates.json",
                    bundle::FIT_ESTIMATES_KIND,
                    estimates_bytes,
                )
                .with_artifact(
                    "configuration",
                    "configuration.json",
                    "fit_configuration",
                    config_bytes,
                )
                .with_artifact(
                    "subject-results",
                    "subject-results.json",
                    "population_evaluation",
                    subject_results_bytes,
                )
                .with_counts(
                    result.population_evaluation.failures.len()
                        + usize::from(!uncertainty_qualified),
                    result.population_evaluation.failures.len()
                        + result
                            .uncertainty
                            .as_ref()
                            .map_or(0, |report| report.counts.failed)
                        + usize::from(uncertainty_unavailable)
                        + polish_failures(&result),
                );

                // A population prior (issue #202): the document as given.
                if let Some((bytes, _)) = &population_prior {
                    builder = builder.with_artifact(
                        "population-prior",
                        "population-prior.json",
                        "population_prior",
                        bytes.clone(),
                    );
                }

                // A population search (issue #306): its request as given, and every candidate it
                // evaluated, the archive's hash recorded in the estimates.
                // A penalized fit (issue #368): its request as given.
                if let (Some(bytes), true) = (&group_lasso_bytes, result.group_lasso.is_some()) {
                    builder = builder.with_artifact(
                        "group-lasso-request",
                        "group-lasso-request.json",
                        "group_lasso_request",
                        bytes.clone(),
                    );
                }
                if let (Some(bytes), Some(report)) =
                    (&search_request_bytes, result.global_search.as_deref())
                {
                    builder = builder
                        .with_artifact(
                            "search-request",
                            "search-request.json",
                            "global_search_request",
                            bytes.clone(),
                        )
                        .with_artifact(
                            "search-archive",
                            &report.archive.filename,
                            "global_search_archive",
                            report
                                .archive_ndjson()
                                .map_err(anyhow::Error::msg)?
                                .into_bytes(),
                        );
                }

                if let Some(ref diag) = result.diagnostics {
                    let diag_bytes =
                        serde_json::to_vec_pretty(diag).context("serialize diagnostics")?;
                    builder = builder.with_artifact(
                        "diagnostics",
                        "diagnostics.json",
                        "population_diagnostics",
                        diag_bytes,
                    );
                }

                // The request is recorded where it was attempted, its report where there is one
                // (an unavailable one is named in the estimates, issue #323).
                if let Some(request_document) = &uncertainty_request_document {
                    builder = builder.with_artifact(
                        "uncertainty-request",
                        "uncertainty-request.json",
                        "parameter_uncertainty_request",
                        serde_json::to_vec_pretty(request_document)?,
                    );
                }
                if let Some(uncertainty) = &result.uncertainty {
                    builder = builder.with_artifact(
                        "parameter-uncertainty",
                        "parameter-uncertainty.json",
                        "parameter_uncertainty_report",
                        serde_json::to_vec_pretty(uncertainty)?,
                    );
                }

                if let Some(ref held_document) = held_request_document {
                    builder = builder.with_artifact(
                        "held-request",
                        "held-request.json",
                        "held_parameter_request",
                        serde_json::to_vec_pretty(held_document)?,
                    );
                }

                // The first request keeps its historical names; the n-th is suffixed (issue #327).
                for (index, (request, report)) in
                    trace_requests.iter().zip(&trace_reports).enumerate()
                {
                    let suffix = if index == 0 {
                        String::new()
                    } else {
                        format!("-{}", index + 1)
                    };
                    builder = builder
                        .with_artifact(
                            format!("output-trace-request{suffix}"),
                            format!("output-trace-request{suffix}.json"),
                            "output_trace_request",
                            serde_json::to_vec_pretty(request)?,
                        )
                        .with_artifact(
                            format!("output-traces{suffix}"),
                            format!("output-traces{suffix}.json"),
                            "output_trace_report",
                            serde_json::to_vec_pretty(report)?,
                        );
                }

                if !result.population_evaluation.failures.is_empty() {
                    let failures_bytes =
                        serde_json::to_vec_pretty(&result.population_evaluation.failures)
                            .context("serialize failures")?;
                    builder = builder.with_artifact(
                        "failures",
                        "failures.json",
                        "subject_failures",
                        failures_bytes,
                    );
                }

                let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;

                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }

            if output.is_some() || bundle.is_none() {
                ctx.write_json(&fit::any_fit::tagged(&result), output.as_deref())?;
            }
        }
        Command::FitPipeline {
            model: source,
            events,
            request,
            runtime,
            ode_solver,
            max_quadrature_points,
            held_request,
            no_uncertainty,
            output,
            bundle,
            model_source: _,
            overwrite,
            zero_variance: _,
            checkpoint,
        } => {
            let request_bytes =
                fs::read(&request).with_context(|| format!("read {}", request.display()))?;
            let pipeline: fit::pipeline::PipelineRequest =
                serde_json::from_slice(&request_bytes).context("parse the pipeline request")?;
            pipeline.validate().map_err(anyhow::Error::msg)?;
            let (package, population) = ctx.load(&source, &events)?;
            let plan = ctx.compile_checked(&package, &population)?;
            let population = ctx.declared_exclusion(&plan, population, generic_ode_solver)?;
            let (_, held_request_document) =
                apply_held_request(plan, &package, held_request.as_deref())?;
            let policy = with_solver_choice(
                runtime.policy(
                    generic_ode_solver,
                    max_quadrature_points
                        .unwrap_or(model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT),
                )?,
                ode_solver.as_deref(),
                ctx.names_a_solver,
            )?;
            let compile = |stage_package: &model::ModelPackage| {
                let plan = stage_package.compile()?;
                apply_held_request(plan, stage_package, held_request.as_deref())
                    .map(|(plan, _)| plan)
                    .map_err(|error| types::MantraError::Validation(error.to_string()))
            };
            if checkpoint.resume.is_some() {
                anyhow::ensure!(
                    pipeline
                        .stages
                        .iter()
                        .any(|stage| fit::checkpointing::writes_checkpoints(stage.optimizer)),
                    "--resume keeps the checkpoints of a stage that writes them (importance-em; \
                     issue #304), and no stage of this pipeline does"
                );
            }
            let checkpointing = checkpoint.checkpointing(
                json!({
                    "command": "fit-pipeline",
                    "package": &package,
                    "population": &population,
                    "held": &held_request_document,
                    "pipeline": &pipeline,
                }),
                &policy,
            )?;
            let mut result = {
                let _phase = ctx.progress.phase("fit-pipeline");
                with_checkpointing(checkpointing, || {
                    fit::pipeline::run_pipeline(&package, &population, &policy, &pipeline, &compile)
                })
                .map_err(anyhow::Error::msg)?
            };
            if no_uncertainty {
                for stage in &mut result.stages {
                    if let fit::pipeline::StageOutcome::Ran { result } = &mut stage.outcome {
                        result.omit_own_uncertainty(NO_UNCERTAINTY_REASON);
                    }
                }
            }
            let uncertainty_request_document = (!no_uncertainty)
                .then(|| parameter_uncertainty_request(None, None, false))
                .transpose()?;
            let mut uncertainty_qualified = true;
            // The authoritative stage kept with its uncertainty unavailable (issue #323).
            let mut unavailable = None;
            if let (Some(request_document), Some(id)) = (
                &uncertainty_request_document,
                result.authoritative_stage.clone(),
            ) {
                let _phase = ctx.progress.phase("uncertainty");
                for stage in &mut result.stages {
                    if stage.stage_id != id {
                        continue;
                    }
                    if let fit::pipeline::StageOutcome::Ran {
                        result: stage_result,
                    } = &mut stage.outcome
                    {
                        if let fit::stage::StagePayload::MarginalFit(fit_result) =
                            &mut stage_result.payload
                        {
                            unavailable = fit::record_parameter_uncertainty(
                                &package,
                                fit_result,
                                &population,
                                &policy,
                                request_document,
                            );
                            uncertainty_qualified = fit_result
                                .uncertainty
                                .as_ref()
                                .is_some_and(|report| report.qualification.qualified);
                        } else if let fit::stage::StagePayload::StructuredFit(fit_result) =
                            &mut stage_result.payload
                        {
                            // A structured stage's uncertainty by its structure's own provider
                            // (issue #315), under every default as for a single-level one.
                            let request = fit::AnyUncertaintyRequest::parse(
                                fit_result.latent_structure(),
                                None,
                                None,
                                false,
                            )
                            .map_err(anyhow::Error::msg)?;
                            unavailable = fit::record_uncertainty_for(
                                &package,
                                fit_result,
                                &population,
                                &policy,
                                &request,
                            );
                            uncertainty_qualified = fit_result.uncertainty_qualified();
                        }
                    }
                }
            }
            ctx.warn_uncertainty_unavailable(unavailable.as_deref());
            if let Some(ref bundle_dir) = bundle {
                let model_bytes = fs::read(&source)
                    .with_context(|| format!("read model package from {}", source.display()))?;
                let events_bytes = fs::read(&events)
                    .with_context(|| format!("read events from {}", events.display()))?;
                let status = if result.authoritative_stage.is_some() && uncertainty_qualified {
                    bundle::RunBundleStatus::Success
                } else if result.ran > 0 {
                    bundle::RunBundleStatus::Partial
                } else {
                    bundle::RunBundleStatus::Failed
                };
                // Each posterior sample's draws go to an artifact of their own, named by its stage
                // and checked against the digest its result records.
                let mut posterior_draws = Vec::new();
                for stage in &mut result.stages {
                    if let fit::pipeline::StageOutcome::Ran {
                        result: stage_result,
                    } = &mut stage.outcome
                    {
                        if let Some(sample) = stage_result.posterior_sample_mut() {
                            if let Some(text) =
                                sample.take_draws_ndjson().map_err(anyhow::Error::msg)?
                            {
                                posterior_draws.push((stage.stage_id.clone(), text));
                            }
                        }
                    }
                }
                let bundle_id = bundle::new_bundle_id();
                let failures = result.failed + result.not_run + usize::from(unavailable.is_some());
                let mut builder = bundle::RunBundleBuilder::new(
                    bundle_id,
                    "fit-pipeline",
                    status,
                    ctx.frontend.environment(),
                    model_bytes,
                    events_bytes,
                    serde_json::to_vec_pretty(&policy).context("serialize runtime policy")?,
                )
                .with_artifact(
                    "pipeline-request",
                    "pipeline-request.json",
                    "fit_pipeline_request",
                    request_bytes.clone(),
                )
                .with_artifact(
                    "pipeline-result",
                    "pipeline-result.json",
                    "fit_pipeline_result",
                    serde_json::to_vec_pretty(&result).context("serialize the pipeline result")?,
                )
                .with_counts(failures, failures);
                for stage in &result.stages {
                    if let fit::pipeline::StageOutcome::Ran {
                        result: stage_result,
                    } = &stage.outcome
                    {
                        builder = builder.with_artifact(
                            format!("stage-{}", stage.stage_id),
                            format!("stage-{}.json", stage.stage_id),
                            bundle::FIT_STAGE_RESULT_KIND,
                            serde_json::to_vec_pretty(stage_result)?,
                        );
                    }
                }
                for (stage_id, text) in posterior_draws {
                    builder = builder.with_artifact(
                        format!("stage-{stage_id}-posterior-draws"),
                        format!(
                            "stage-{stage_id}-{}",
                            fit::posterior_sampling::POSTERIOR_DRAWS_FILENAME
                        ),
                        "posterior_draws",
                        text.into_bytes(),
                    );
                }
                if let Some(ref held_document) = held_request_document {
                    builder = builder.with_artifact(
                        "held-request",
                        "held-request.json",
                        "held_parameter_request",
                        serde_json::to_vec_pretty(held_document)?,
                    );
                }
                let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }
            if output.is_some() || bundle.is_none() {
                ctx.write_json(&result, output.as_deref())?;
            }
        }
        Command::ScreenCovariates {
            model: source,
            events,
            fit_result,
            request,
            runtime,
            output,
            bundle,
            model_source: _,
            overwrite,
        } => {
            let request_document: screening::covariate_score::CovariateScreeningRequest =
                read_json(&request)?;
            request_document.validate().map_err(anyhow::Error::msg)?;
            let (package, population) = ctx.load(&source, &events)?;
            let _plan = ctx.compile_checked(&package, &population)?;
            let fitted = screening::covariate_score::NullFit::from_json(
                &fs::read(&fit_result).with_context(|| format!("read {}", fit_result.display()))?,
            )
            .map_err(anyhow::Error::msg)?;
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let policy = ctx.on_the_fits_solver(&policy, fitted.execution.as_ref());
            let screen = {
                let _phase = ctx.progress.phase("score");
                screening::covariate_score::screen_covariates(
                    &package,
                    &fitted,
                    &population,
                    &policy,
                    &request_document,
                )
                .map_err(anyhow::Error::msg)?
            };
            let report = &screen.report;
            ctx.progress
                .failures("candidate_failures", report.counts.evaluation_failed);
            if let Some(ref bundle_dir) = bundle {
                let status = if report.null.qualified && report.counts.evaluation_failed == 0 {
                    bundle::RunBundleStatus::Success
                } else {
                    bundle::RunBundleStatus::Partial
                };
                let mut builder = bundle::RunBundleBuilder::new(
                    bundle::new_bundle_id(),
                    "screen-covariates",
                    status,
                    ctx.frontend.environment(),
                    fs::read(&source)?,
                    fs::read(&events)?,
                    serde_json::to_vec_pretty(&policy)?,
                )
                .with_artifact(
                    "covariate-screening",
                    "covariate-screening.json",
                    "covariate_screening_report",
                    serde_json::to_vec_pretty(report)?,
                )
                .with_artifact(
                    "covariate-screening-request",
                    "covariate-screening-request.json",
                    "covariate_screening_request",
                    fs::read(&request)?,
                )
                .with_artifact(
                    "null-fit",
                    "null-fit.json",
                    bundle::FIT_ESTIMATES_KIND,
                    fs::read(&fit_result)?,
                )
                .with_counts(report.diagnostics.len(), report.counts.evaluation_failed);
                for (index, (id, bytes)) in screen.candidate_packages.iter().enumerate() {
                    let file: String = id
                        .chars()
                        .map(|c| {
                            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                                c
                            } else {
                                '_'
                            }
                        })
                        .collect();
                    builder = builder.with_artifact(
                        format!("candidate-{}", index + 1),
                        format!("candidates/{:02}-{file}.model.json", index + 1),
                        "covariate_screening_candidate_model",
                        bytes.clone(),
                    );
                }
                let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }
            if output.is_some() || bundle.is_none() {
                ctx.write_json(report, output.as_deref())?;
            }
        }
        Command::SearchCovariates {
            model: source,
            events,
            fit_result,
            request,
            runtime,
            output,
            bundle,
            model_source: _,
            overwrite,
        } => {
            use screening::covariate_search::request as search_request;
            let request_document: search_request::CovariateSearchRequest = read_json(&request)?;
            request_document.validate().map_err(anyhow::Error::msg)?;
            let (package, population) = ctx.load(&source, &events)?;
            let _plan = ctx.compile_checked(&package, &population)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let Some(fit) = fitted.fit.single_level() else {
                anyhow::bail!("mantra search-covariates reads a single-level fit");
            };
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let policy = ctx.on_the_fits_solver(&policy, fitted.fit.execution());
            let report = {
                let _phase = ctx.progress.phase("search");
                search_request::search_covariates(
                    &package,
                    fit,
                    &population,
                    &policy,
                    &request_document,
                )
                .map_err(anyhow::Error::msg)?
            };
            ctx.progress.failures("failed_fits", report.failed_fits);
            if let Some(ref bundle_dir) = bundle {
                let status = if report.failed_fits == 0 && report.failure.is_none() {
                    bundle::RunBundleStatus::Success
                } else {
                    bundle::RunBundleStatus::Partial
                };
                let builder = bundle::RunBundleBuilder::new(
                    bundle::new_bundle_id(),
                    "search-covariates",
                    status,
                    ctx.frontend.environment(),
                    fs::read(&source)?,
                    fs::read(&events)?,
                    serde_json::to_vec_pretty(&policy)?,
                )
                .with_artifact(
                    "covariate-search",
                    "covariate-search.json",
                    "covariate_search_report",
                    serde_json::to_vec_pretty(&report)?,
                )
                .with_artifact(
                    "covariate-search-request",
                    "covariate-search-request.json",
                    "covariate_search_request",
                    fs::read(&request)?,
                )
                .with_artifact(
                    "fit",
                    "fit.json",
                    bundle::FIT_ESTIMATES_KIND,
                    fs::read(&fit_result)?,
                )
                .with_counts(0, report.failed_fits);
                let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                if output.is_none() {
                    ctx.frontend
                        .stdout(&serde_json::to_string_pretty(&manifest)?);
                }
            }
            if output.is_some() || bundle.is_none() {
                ctx.write_json(&report, output.as_deref())?;
            }
        }
        Command::ScreenModels {
            model: source,
            events,
            request,
            dry_run,
            runtime,
            resume,
            stop_after_candidates,
            output,
            bundle,
            model_source: _,
            overwrite,
        } => {
            let (package, population) = ctx.load(&source, &events)?;
            let _plan = ctx.compile_checked(&package, &population)?;
            let request_document: screening::ScreeningRequest = read_json(&request)?;
            let catalog = screening::Catalog::for_reference(&request_document.catalog)
                .map_err(anyhow::Error::msg)?;
            request_document
                .validate(&catalog)
                .map_err(anyhow::Error::msg)?;
            let model_bytes = fs::read(&source)
                .with_context(|| format!("read model package from {}", source.display()))?;
            if dry_run {
                let _phase = ctx.progress.phase("enumerate");
                let graph = screening::dry_run(&model_bytes, &request_document)
                    .map_err(anyhow::Error::msg)?;
                ctx.write_json(&graph, output.as_deref())?;
            } else {
                let policy = runtime.policy(
                    generic_ode_solver,
                    model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
                )?;
                let events_bytes = fs::read(&events)
                    .with_context(|| format!("read events from {}", events.display()))?;
                let events_document = load_events(&events)?.document;
                let request_hash = request_document.hash().map_err(anyhow::Error::msg)?;
                let controls = screening::Runtime {
                    checkpoint: resume
                        .as_deref()
                        .map(|dir| screening::Checkpoint::new(dir, &request_hash))
                        .transpose()
                        .map_err(anyhow::Error::msg)?,
                    stop_after_candidates,
                    schedule: screening::Schedule::Canonical,
                };
                let screened = {
                    let _phase = ctx.progress.phase_with(
                        "screen",
                        None,
                        progress_settings([
                            (
                                "optimizer",
                                request_document.objective.optimizer.name().to_string(),
                            ),
                            (
                                "threads",
                                runtime
                                    .threads
                                    .map_or_else(|| "default".to_string(), |n| n.to_string()),
                            ),
                        ]),
                    );
                    screening::screen(
                        &model_bytes,
                        &events_document,
                        &population,
                        &request_document,
                        &policy,
                        &controls,
                    )
                    .map_err(anyhow::Error::msg)?
                };
                let report = &screened.report;
                ctx.progress
                    .failures("candidate_failures", report.failures.len());
                if let Some(ref bundle_dir) = bundle {
                    let policy_bytes =
                        serde_json::to_vec_pretty(&policy).context("serialize runtime policy")?;
                    let request_bytes = fs::read(&request)
                        .with_context(|| format!("read {}", request.display()))?;
                    let status = if report.failures.is_empty() {
                        bundle::RunBundleStatus::Success
                    } else {
                        bundle::RunBundleStatus::Partial
                    };
                    let env = ctx.frontend.environment();
                    let bundle_id = bundle::new_bundle_id();
                    let mut builder = bundle::RunBundleBuilder::new(
                        bundle_id,
                        "screen-models",
                        status,
                        env.clone(),
                        model_bytes.clone(),
                        events_bytes.clone(),
                        policy_bytes.clone(),
                    )
                    .with_artifact(
                        "screening",
                        "screening.json",
                        "screening_report",
                        serde_json::to_vec_pretty(report).context("serialize screening")?,
                    )
                    .with_artifact(
                        "screening-request",
                        "screening-request.json",
                        "screening_request",
                        request_bytes.clone(),
                    )
                    .with_artifact(
                        "candidate-graph",
                        "candidate-graph.json",
                        "screening_candidate_graph",
                        serde_json::to_vec_pretty(&report.universe)
                            .context("serialize candidate graph")?,
                    )
                    .with_artifact(
                        "catalog",
                        "catalog.json",
                        "screening_catalog",
                        catalog.bytes().to_vec(),
                    )
                    .with_counts(report.failures.len(), report.failures.len());
                    for (path, bytes) in &screened.artifacts {
                        let kind = if path.ends_with(".fitted.model.json") {
                            "screening_candidate_fitted_model"
                        } else if path.ends_with(".model.json") {
                            "screening_candidate_model"
                        } else if path.ends_with(".fit.json") {
                            "screening_candidate_fit"
                        } else {
                            "screening_candidate_diagnostics"
                        };
                        let name = path
                            .trim_start_matches("candidates/")
                            .trim_end_matches(".json")
                            .to_string();
                        builder = builder.with_artifact(&name, path, kind, bytes.clone());
                    }
                    let manifest = ctx.write_bundle(builder, bundle_dir, overwrite)?;
                    if let Some((project, attempt)) = &ctx.record_run {
                        let store = mantra_api::project::Store::open(project)
                            .map_err(anyhow::Error::msg)?;
                        let (base_revision, view) = screening::project::locate(
                            &store,
                            &report.provenance.base_model_hash,
                            &events_bytes,
                        )
                        .map_err(anyhow::Error::msg)?;
                        let config = request_document
                            .objective
                            .fit
                            .config(request_document.objective.marginal_approximation);
                        let occasion_config_bytes = request_document
                            .objective
                            .occasion
                            .as_ref()
                            .map(|o| serde_json::to_vec_pretty(&o.config(config.clone())))
                            .transpose()
                            .context("serialize occasion-aware fit configuration")?;
                        let recorded = screening::project::record_screening(
                            &store,
                            &screening::project::RecordingInputs {
                                report,
                                artifacts: &screened.artifacts,
                                base_revision: &base_revision,
                                view: &view,
                                events_bytes: &events_bytes,
                                events_schema_version: &events_document.schema_version,
                                request_bytes: &request_bytes,
                                policy_bytes: &policy_bytes,
                                config_bytes: &serde_json::to_vec_pretty(&config)
                                    .context("serialize fit configuration")?,
                                occasion_config_bytes: occasion_config_bytes.as_deref(),
                                environment: &env,
                                attempt,
                                created_at: &manifest.created_at,
                                recorder: &project_cli::recorder(ctx.frontend),
                            },
                        )
                        .map_err(anyhow::Error::msg)?;
                        for id in recorded.comparison.iter().chain(recorded.decision.iter()) {
                            let dir = if id.starts_with("cmp:") {
                                mantra_api::project::layout::COMPARISONS_DIR
                            } else {
                                mantra_api::project::layout::DECISIONS_DIR
                            };
                            ctx.progress.artifact(
                                &project.join(mantra_api::project::layout::manifest_path(dir, id)),
                            );
                        }
                    }
                    if output.is_none() {
                        ctx.write_json(&manifest, None)?;
                    }
                }
                if output.is_some() || bundle.is_none() {
                    ctx.write_json(report, output.as_deref())?;
                }
            }
        }
        Command::VerifyBundle { bundle_dir, output } => {
            let report = bundle::verify_run_bundle(&bundle_dir).map_err(anyhow::Error::msg)?;
            let valid = report.valid;
            ctx.write_json(&report, output.as_deref())?;
            if !valid {
                return Ok(Exit::Failure);
            }
        }
        Command::ObjectiveDecomposition {
            input,
            against,
            format,
            subjects,
            output,
        } => {
            decomposition_cli::run(
                ctx,
                &input,
                against.as_deref(),
                &format,
                &subjects,
                output.as_deref(),
            )?;
        }
        Command::HeldOutDensity {
            runtime,
            model: source,
            events,
            request,
            posterior_sample,
            fit_result,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: fit::posterior_sampling::HeldOutDensityRequest = read_json(&request)?;
            let (package, population) = ctx.load(&source, &events)?;
            let with_held = |package: &model::ModelPackage,
                             held: Option<&model::held::HeldParameterRequest>|
             -> Result<model::ExecutableModelPlan> {
                let plan = ctx.compile_checked(package, &population)?;
                match held {
                    Some(request) => {
                        let held = model::held::resolve_held_parameters(
                            &package.scientific_model,
                            request,
                        )
                        .map_err(anyhow::Error::msg)?;
                        plan.with_held_parameters(&held).map_err(anyhow::Error::msg)
                    }
                    None => Ok(plan),
                }
            };
            let _phase = ctx.progress.phase("held-out density");
            let report = match (posterior_sample, fit_result) {
                (Some(path), None) => {
                    let read = posterior_cli::read_posterior_sample(&package, &path)?;
                    let plan = with_held(&package, read.sample.held.as_ref())?;
                    let draws: Vec<Vec<f64>> =
                        read.draws.iter().map(|d| d.population.clone()).collect();
                    fit::posterior_sampling::held_out_density(
                        &plan,
                        &population,
                        &policy,
                        fit::posterior_sampling::HeldOutParameters::Draws(&draws),
                        &request,
                    )
                }
                (None, Some(path)) => {
                    let fitted = fitted::read_fitted_for(&package, &path)?;
                    let Some(result) = fitted.fit.single_level() else {
                        anyhow::bail!("mantra held-out-density reads a single-level fit");
                    };
                    let mut at = package.clone();
                    at.scientific_model = result.model.clone();
                    let plan = with_held(&at, result.held.as_ref())?;
                    let policy = ctx.on_the_fits_solver(&policy, fitted.fit.execution());
                    fit::posterior_sampling::held_out_density(
                        &plan,
                        &population,
                        &policy,
                        fit::posterior_sampling::HeldOutParameters::Point,
                        &request,
                    )
                }
                _ => anyhow::bail!(
                    "mantra held-out-density reads `--posterior-sample` or `--fit-result`, one \
                     of them"
                ),
            }
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
        }
        Command::Optimizers => {
            let catalog: Vec<&fit::OptimizerSpec> = fit::OptimizerKind::ALL
                .iter()
                .map(|kind| kind.spec())
                .collect();
            ctx.frontend
                .stdout(&serde_json::to_string_pretty(&catalog)?);
        }
        Command::Commands => {
            ctx.frontend
                .stdout(&serde_json::to_string_pretty(&command_spec())?);
        }
        Command::References { query, format } => {
            let query = query.as_deref();
            let text = match format.as_str() {
                "json" => serde_json::to_string_pretty(&attribution::references_json(query)?)?,
                "bibtex" => attribution::references_bibtex(query)?,
                "markdown" => {
                    anyhow::ensure!(
                        query.is_none(),
                        "`--format markdown` renders every method's credits (the references \
                         README) and takes no query"
                    );
                    attribution::references_markdown()
                }
                _ => attribution::references_text(query)?,
            };
            ctx.frontend.stdout(text.trim_end_matches('\n'));
        }
        Command::UpdateCheck { format } => {
            let check = update_check::update_check();
            let text = match format.as_str() {
                "json" => serde_json::to_string_pretty(&check)?,
                _ => update_check::render_text(&check),
            };
            ctx.frontend.stdout(&text);
        }
        Command::Schema { output_dir, check } => write_or_check_schemas(&output_dir, check)?,
        Command::Ui { .. } => anyhow::bail!("`mantra ui` is launched before a run starts"),
        Command::Status { .. } => anyhow::bail!("`mantra status` runs before a run starts"),
        Command::Project { action } => return project_cli::run(ctx, action),
        Command::Model { action } => return model_cli::run(ctx, action),
        Command::Frem { action } => return frem_cli::run(ctx, action),
        Command::Prior { action } => return prior_cli::run(ctx, action),
        Command::Document { action } => return document_cli::run(ctx, action),
        Command::Plot { action } => return plot_cli::run(ctx, action),
        Command::Vpc {
            model,
            events,
            fit,
            simulation,
            request,
            reference_events,
            reference_simulation,
            output,
        } => vpc_cli::run(
            ctx,
            vpc_cli::VpcArgs {
                model,
                events,
                fit,
                simulation,
                request,
                reference_events,
                reference_simulation,
                generic_ode_solver,
                output,
            },
        )?,
        Command::NcaCheck {
            model,
            events,
            fit,
            simulation,
            request,
            opnca,
            opnca_timeout,
            output,
        } => nca_cli::run(
            ctx,
            nca_cli::NcaArgs {
                model,
                events,
                fit,
                simulation,
                request,
                opnca,
                opnca_timeout,
                output,
            },
        )?,
        Command::Job { action } => return jobs_cli::run(ctx, action),
        Command::Site { action } => return jobs_cli::run_site(ctx, action),
        Command::SuperviseJob { job_dir } => return jobs_cli::supervise(ctx, &job_dir),
    }
    Ok(Exit::Success)
}

/// The runtime policy a bundle-writing command resolves from its flags, without running it
/// (issue #288): what `mantra project new-step` writes as the step's `runtime-policy.json` and
/// what the submitter fingerprints an analysis with. Each arm below is the construction its
/// command's arm makes, and `the_resolved_runtime_policy_is_what_each_bundle_writing_command_records`
/// holds the two together. `None` for a command that records no policy.
/// A subject's empirical Bayes estimates from an artifact (issue #255), told apart by what the
/// document is: a diagnostics report (its `schema_version`), a fit's estimates (its
/// `latent_structure` tag; the fitted package's hash is computed from the fit's own model), or a
/// population evaluation (its `objective_name`).
fn ebe_effects(
    bytes: &[u8],
    plan: &model::ExecutableModelPlan,
    population: &data::SegmentedPopulation,
    model_hash: &str,
    subject: &str,
) -> Result<engine::derived_metrics::IndividualEffects> {
    let sha = bundle::compute_sha256(bytes);
    let at_every_level = |artifact: &engine::output_trace::EvaluationArtifact<'_>, kind: &str| {
        let events = population
            .subjects
            .iter()
            .find(|events| events.subject.0 == subject)
            .ok_or_else(|| {
                mantra_api::types::MantraError::Validation(format!(
                    "the events have no subject {subject}"
                ))
            })?;
        engine::derived_metrics::individual_effects_from_level_evaluation(
            artifact, plan, model_hash, events, kind, &sha,
        )
    };
    let value: Value = serde_json::from_slice(bytes).context("parse EBE artifact")?;
    let effects = if value.get("schema_version").and_then(Value::as_str)
        == Some(engine::DIAGNOSTICS_REPORT_SCHEMA)
    {
        let report: engine::PopulationDiagnostics =
            serde_json::from_value(value).context("parse diagnostics report")?;
        engine::derived_metrics::individual_effects_from_diagnostics(
            &report, plan, model_hash, subject, &sha,
        )
    } else if value.get("latent_structure").is_some()
        || value.get("population_evaluation").is_some()
    {
        let fit = fit::AnyFitResult::from_json(bytes).map_err(anyhow::Error::msg)?;
        let fitted =
            model::scientific_model_semantic_hash(fit.model()).map_err(anyhow::Error::msg)?;
        match &fit {
            fit::AnyFitResult::SingleLevel(fit) => {
                engine::derived_metrics::individual_effects_from_evaluation(
                    &fit.population_evaluation,
                    Some(&fitted),
                    plan,
                    model_hash,
                    subject,
                    "fit_result",
                    &sha,
                )
            }
            fit::AnyFitResult::Occasion(fit) => at_every_level(
                &engine::output_trace::EvaluationArtifact {
                    evaluation: (&fit.occasion_population_evaluation).into(),
                    model_hash: Some(fitted),
                    event_fingerprint: None,
                },
                "fit_result",
            ),
            fit::AnyFitResult::Group(_)
            | fit::AnyFitResult::GroupChain(_)
            | fit::AnyFitResult::GroupOccasion(_)
            | fit::AnyFitResult::SegmentedOccasion(_) => anyhow::bail!(
                "a {} fit's estimates do not list each subject's effects at every level: run \
                 `mantra evaluate-population` on the fitted package and name that evaluation",
                fit.latent_structure().name()
            ),
        }
    } else if value.get("objective_name").is_some()
        || value.get("groups").is_some()
        || value.get("subjects").is_some()
    {
        match LoadedEvaluation::from_value(value)? {
            LoadedEvaluation::Population(evaluation) => {
                engine::derived_metrics::individual_effects_from_evaluation(
                    &evaluation,
                    None,
                    plan,
                    model_hash,
                    subject,
                    "population_evaluation",
                    &sha,
                )
            }
            structured @ (LoadedEvaluation::Occasion(_) | LoadedEvaluation::Group(_)) => {
                at_every_level(&structured.artifact(), "population_evaluation")
            }
        }
    } else {
        anyhow::bail!(
            "the EBE artifact is not a diagnostics report, a population evaluation or a fit's \
             estimates"
        );
    };
    effects.map_err(anyhow::Error::msg)
}

/// `evaluate-population`'s runtime policy from its flags: one construction for the command and
/// for the policy a project step resolves from the same flags (`runtime_policy_of`), which the
/// registrar holds the run's recorded policy to.
fn evaluate_population_policy(
    capture_failures: bool,
    unidentifiable_eta_policy: &str,
    identifiability_threshold: f64,
    generic_ode_solver: model::GenericOdeSolverPolicy,
    max_quadrature_points: usize,
) -> Result<model::RuntimePolicy> {
    Ok(model::RuntimePolicy {
        capture_subject_failures: capture_failures,
        unidentifiable_eta_policy: parse_unidentifiable_eta_policy(unidentifiable_eta_policy)?,
        identifiability_threshold,
        generic_ode_solver,
        max_quadrature_points_per_subject: max_quadrature_points,
        ..model::RuntimePolicy::default()
    })
}

/// Where `evaluate-population` writes its evaluation.
struct EvaluationDestination<'a> {
    model: &'a Path,
    events: &'a Path,
    policy: &'a model::RuntimePolicy,
    output: Option<&'a Path>,
    bundle: Option<&'a Path>,
    overwrite: bool,
}

/// Writes an evaluation to `--output` (or stdout), and with `--bundle` as a run bundle whose
/// `population_evaluation` artifact is the evaluation, byte for byte what `--output` writes
/// (issue #176: a held-out score is a project step's run). A bundle with failed subjects is
/// `partial`, its failures counted.
fn write_population_evaluation<T: Serialize>(
    ctx: &Ctx<'_>,
    evaluation: &T,
    failed_subjects: usize,
    destination: &EvaluationDestination<'_>,
) -> Result<()> {
    let Some(bundle_dir) = destination.bundle else {
        return ctx.write_json(evaluation, destination.output);
    };
    let status = if failed_subjects == 0 {
        bundle::RunBundleStatus::Success
    } else {
        bundle::RunBundleStatus::Partial
    };
    let builder = bundle::RunBundleBuilder::new(
        bundle::new_bundle_id(),
        "evaluate-population",
        status,
        ctx.frontend.environment(),
        fs::read(destination.model)?,
        fs::read(destination.events)?,
        serde_json::to_vec_pretty(destination.policy).context("serialize runtime policy")?,
    )
    .with_artifact(
        "population_evaluation",
        "population-evaluation.json",
        "population_evaluation",
        serde_json::to_vec_pretty(evaluation).context("serialize the evaluation")?,
    )
    .with_counts(failed_subjects, failed_subjects);
    let manifest = ctx.write_bundle(builder, bundle_dir, destination.overwrite)?;
    match destination.output {
        Some(path) => ctx.write_json(evaluation, Some(path)),
        None => {
            ctx.frontend
                .stdout(&serde_json::to_string_pretty(&manifest)?);
            Ok(())
        }
    }
}

pub fn runtime_policy_of(cli: &Cli) -> Result<Option<model::RuntimePolicy>> {
    let generic_ode_solver = generic_ode_solver_policy_from_cli(cli)?;
    let threads_and_failures =
        |threads: Option<usize>, capture_failures: bool| model::RuntimePolicy {
            num_threads: threads,
            capture_subject_failures: capture_failures,
            generic_ode_solver,
            ..model::RuntimePolicy::default()
        };
    let threads_only = |threads: Option<usize>| model::RuntimePolicy {
        num_threads: threads,
        generic_ode_solver,
        ..model::RuntimePolicy::default()
    };
    Ok(match &cli.command {
        Command::Simulate {
            threads,
            capture_failures,
            ..
        }
        | Command::Metrics {
            threads,
            capture_failures,
            ..
        }
        | Command::Uncertainty {
            threads,
            capture_failures,
            ..
        }
        | Command::Sir {
            threads,
            capture_failures,
            ..
        } => Some(threads_and_failures(*threads, *capture_failures)),
        Command::Classify {
            capture_failures, ..
        } => Some(threads_and_failures(None, *capture_failures)),
        Command::DesignSampling { threads, .. } | Command::Explore { threads, .. } => {
            Some(threads_only(*threads))
        }
        Command::Fit { args, .. } => Some(with_solver_choice(
            args.runtime
                .policy(generic_ode_solver, args.marginal.max_points())?,
            args.ode_solver.as_deref(),
            names_a_solver(cli),
        )?),
        Command::FitPipeline {
            runtime,
            ode_solver,
            max_quadrature_points,
            ..
        } => Some(with_solver_choice(
            runtime.policy(
                generic_ode_solver,
                max_quadrature_points.unwrap_or(model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT),
            )?,
            ode_solver.as_deref(),
            names_a_solver(cli),
        )?),
        Command::ScreenModels { runtime, .. }
        | Command::ScreenCovariates { runtime, .. }
        | Command::SearchCovariates { runtime, .. } => Some(runtime.policy(
            generic_ode_solver,
            model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
        )?),
        Command::EvaluatePopulation {
            capture_failures,
            unidentifiable_eta_policy,
            identifiability_threshold,
            marginal,
            ..
        } => Some(evaluate_population_policy(
            *capture_failures,
            unidentifiable_eta_policy,
            *identifiability_threshold,
            generic_ode_solver,
            marginal.max_points(),
        )?),
        _ => None,
    })
}

/// Every subcommand and flag the parser accepts, read from the parser itself (issue #43): the
/// global flags, then per subcommand its positionals and flags with their action, arity,
/// defaults, accepted values, value type and help. A language binding generates its functions
/// from this, so a flag added here reaches the binding without being written down twice.
pub fn command_spec() -> Value {
    use clap::CommandFactory;
    // Positional indices and propagated global flags are assigned when clap builds the parser.
    let mut root = Cli::command();
    root.build();
    let every_command: std::collections::BTreeSet<String> = root
        .get_arguments()
        .filter(|arg| arg.is_global_set())
        .map(|arg| arg.get_id().to_string())
        .collect();
    // A global flag of a group (`mantra dsl --trust-project`) is an argument of each of its
    // leaves: only the root's own are listed apart (issue #515).
    let arguments = |command: &clap::Command, global: bool| -> Vec<Value> {
        command
            .get_arguments()
            .filter(|arg| !matches!(arg.get_id().as_str(), "help" | "version"))
            // A hidden flag is the binary's own plumbing (`--record-run`), never a binding's.
            .filter(|arg| !arg.is_hide_set())
            // A command's own flag may share the name of a hidden one of the root's.
            .filter(|arg| {
                let of_root = arg.is_global_set() && every_command.contains(arg.get_id().as_str());
                of_root == global
            })
            .map(argument_spec)
            .collect()
    };
    let global_flags: std::collections::BTreeSet<String> = root
        .get_arguments()
        .filter(|arg| arg.is_global_set())
        .filter_map(|arg| arg.get_long().map(|long| format!("--{long}")))
        .collect();
    let entry = |name: String, command: &clap::Command| {
        let mut flags = global_flags.clone();
        flags.extend(
            command
                .get_arguments()
                .filter_map(|arg| arg.get_long().map(|long| format!("--{long}"))),
        );
        json!({
            "name": name,
            "about": command
                .get_long_about()
                .or(command.get_about())
                .map(ToString::to_string),
            // Interactive-only: a binding lists it so it can refuse it by name, and
            // generates no function for it (issue #189).
            // `document build` asks a person at a terminal (issue #384); a binding drives
            // guided entry through `document prompt` instead.
            "interactive": INTERACTIVE_COMMANDS.iter().any(|(interactive, _)| *interactive == name)
                || name == "document build"
                // `status` reads this machine's runs (issue #417).
                || name == "status",
            // What stdout is (issue #59): `report` (one JSON document), `model` (an editing arm
            // of `mantra model`, whose report names the package it wrote), `text`, `file` (the
            // report of a command that writes `--output`) or `artifact` (a stored file's bytes).
            "result": model_cli::result_kind(&name),
            "arguments": with_documents(&name, arguments(command, false)),
            // The verified credits of the methods it runs (issue #427), for a binding's help.
            "credits": attribution::command_credits(&name, &flags),
        })
    };
    let mut commands = Vec::new();
    for command in root
        .get_subcommands()
        // A hidden subcommand is the binary's own machinery, never a binding's function.
        .filter(|command| command.get_name() != "help" && !command.is_hide_set())
    {
        if command.has_subcommands() {
            // A command group (`project`): one entry per leaf, named `project init`, so a
            // binding's function is `mantra_project_init` and its argv the two words.
            for leaf in command
                .get_subcommands()
                .filter(|leaf| leaf.get_name() != "help" && !leaf.is_hide_set())
            {
                commands.push(entry(
                    format!("{} {}", command.get_name(), leaf.get_name()),
                    leaf,
                ));
            }
        } else {
            commands.push(entry(command.get_name().to_string(), command));
        }
    }
    let global = arguments(&root, true);
    json!({
        "schema_version": COMMAND_SPEC_SCHEMA,
        "version": env!("CARGO_PKG_VERSION"),
        "build": build_identity::BuildIdentity::of_this_build(),
        "surface": build_identity::surface_digest(&global, &commands),
        "global": global,
        "commands": commands,
    })
}

/// The schema of `command_spec()` and `mantra commands` (issue #430).
pub const COMMAND_SPEC_SCHEMA: &str = "mantra.command-spec/v1alpha1";

/// The typed form of `command_spec()`, for its schema: built as JSON from the parser, and held
/// to this shape by a test that reads it back (`deny_unknown_fields` throughout).
pub mod command_spec_types {
    use serde::{Deserialize, Serialize};

    /// The command catalog.
    #[derive(Debug, Serialize, Deserialize, schemars::JsonSchema)]
    #[serde(deny_unknown_fields)]
    #[schemars(title = "mantra command spec")]
    pub struct CommandSpec {
        /// Always `mantra.command-spec/v1alpha1`.
        pub schema_version: String,
        /// The `mantra` version the catalog was read from.
        pub version: String,
        /// The build it was read from.
        pub build: crate::build_identity::BuildIdentity,
        /// `sha256:<hex>` of the command surface: each command's name, result and arguments (id,
        /// flag, position, action, arity, type, defaults, accepted values), and none of the help,
        /// credits, version or build. Two builds with one digest take the same command lines.
        pub surface: String,
        /// The global flags every command takes.
        pub global: Vec<ArgumentSpec>,
        /// Every subcommand; a group's leaves by two words (`project init`).
        pub commands: Vec<CommandEntry>,
    }

    /// One subcommand.
    #[derive(Debug, Serialize, Deserialize, schemars::JsonSchema)]
    #[serde(deny_unknown_fields)]
    pub struct CommandEntry {
        pub name: String,
        /// Its long description.
        pub about: Option<String>,
        /// Interactive only: a binding generates no function for it.
        pub interactive: bool,
        /// What stdout is: `report`, `model`, `text` or `file`.
        pub result: String,
        pub arguments: Vec<ArgumentSpec>,
        /// The verified credits of the methods it runs (issue #427).
        pub credits: Vec<CreditSpec>,
    }

    /// One verified credit of a method a command runs.
    #[derive(Debug, Serialize, Deserialize, schemars::JsonSchema)]
    #[serde(deny_unknown_fields)]
    pub struct CreditSpec {
        /// The method, as `mantra references` names it.
        pub method: String,
        /// The bibliography key.
        pub key: String,
        /// What the work is credited for.
        pub role: crate::attribution::Role,
        /// The full citation.
        pub citation: String,
    }

    /// One positional or flag.
    #[derive(Debug, Serialize, Deserialize, schemars::JsonSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ArgumentSpec {
        pub id: String,
        pub long: Option<String>,
        /// The positional index, for a positional.
        pub positional: Option<usize>,
        pub required: bool,
        /// `set`, `append`, `set_true`, `set_false`, `count` or `other`.
        pub action: String,
        pub min_values: Option<usize>,
        pub max_values: Option<usize>,
        /// `path`, `logical`, `integer`, `number`, `string` or `unknown`.
        pub value_type: String,
        pub value_name: Option<String>,
        pub default_values: Vec<String>,
        pub possible_values: Vec<String>,
        pub help: Option<String>,
        /// The catalog keys of the documents it reads: from a path, or for a `string` from its
        /// text or `@FILE`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub documents: Option<Vec<String>>,
        /// For a path that is not a document: what it is.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub not_a_document: Option<serde_json::Value>,
    }
}

/// Each path argument's registered contracts (issue #384): `documents` lists the catalog keys it
/// reads (`mantra document show --schema KEY` explains each), or `not_a_document` says what else
/// the path is (an output, a directory, a result another command wrote, ...). An argument that
/// takes a document as text (`project transform --op`, issue #468) has `documents` too.
fn with_documents(command: &str, mut arguments: Vec<Value>) -> Vec<Value> {
    let Ok(catalog) = document_catalog::catalog() else {
        return arguments;
    };
    for argument in &mut arguments {
        let is_path = argument["value_type"] == "path";
        let id = argument["id"].as_str().unwrap_or_default().to_string();
        let keys: Vec<&str> = catalog
            .entries()
            .iter()
            .filter(|entry| {
                entry.consumers.iter().any(|c| {
                    // A `*` row is of paths; text that holds a document is named by its command.
                    c.matches(command, &id) && (is_path || c.command != "*")
                })
            })
            .map(|entry| entry.key.as_str())
            .collect();
        if !keys.is_empty() {
            argument["documents"] = json!(keys);
        } else if !is_path {
            continue;
        } else if let Some(category) = document_adapters::not_a_document(command, &id) {
            argument["not_a_document"] = json!(category);
        }
    }
    arguments
}

fn argument_spec(arg: &clap::Arg) -> Value {
    use std::any::TypeId;
    let parser = arg.get_value_parser().type_id();
    let value_type = if parser == TypeId::of::<PathBuf>() {
        "path"
    } else if parser == TypeId::of::<bool>() {
        "logical"
    } else if parser == TypeId::of::<usize>()
        || parser == TypeId::of::<u64>()
        || parser == TypeId::of::<u32>()
    {
        "integer"
    } else if parser == TypeId::of::<f64>() || parser == TypeId::of::<document_cli::JsonNumber>() {
        "number"
    } else if parser == TypeId::of::<String>() || !arg.get_possible_values().is_empty() {
        // A `ValueEnum` flag (`--agq-grid-factor`) is written as one of its value names.
        "string"
    } else {
        "unknown"
    };
    let action = match arg.get_action() {
        clap::ArgAction::Set => "set",
        clap::ArgAction::Append => "append",
        clap::ArgAction::SetTrue => "set_true",
        clap::ArgAction::SetFalse => "set_false",
        clap::ArgAction::Count => "count",
        _ => "other",
    };
    let range = arg.get_num_args();
    json!({
        "id": arg.get_id().as_str(),
        "long": arg.get_long(),
        "positional": arg.is_positional().then(|| arg.get_index()).flatten(),
        "required": arg.is_required_set(),
        "action": action,
        "min_values": range.map(|range| range.min_values()),
        "max_values": range.map(|range| range.max_values()),
        "value_type": value_type,
        "value_name": arg
            .get_value_names()
            .and_then(|names| names.first())
            .map(|name| name.as_str()),
        "default_values": arg
            .get_default_values()
            .iter()
            .map(|value| value.to_string_lossy())
            .collect::<Vec<_>>(),
        "possible_values": arg
            .get_possible_values()
            .iter()
            .filter(|value| !value.is_hide_set())
            .map(|value| value.get_name())
            .collect::<Vec<_>>(),
        "help": arg
            .get_long_help()
            .or(arg.get_help())
            .map(ToString::to_string),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interactive_executable_is_found_by_variable_beside_the_binary_or_on_path_else_named() {
        let dir = std::env::temp_dir().join(format!("mantra-locate-ui-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let beside = dir.join("beside");
        let on_path = dir.join("bin");
        std::fs::create_dir_all(&beside).unwrap();
        std::fs::create_dir_all(&on_path).unwrap();
        let file = if cfg!(windows) {
            "mantra-ui.exe"
        } else {
            "mantra-ui"
        };
        let configured = dir.join("configured-ui");
        std::fs::write(&configured, b"").unwrap();
        std::fs::write(beside.join(file), b"").unwrap();
        std::fs::write(on_path.join(file), b"").unwrap();
        let path_value = std::env::join_paths([dir.join("empty"), on_path.clone()]).unwrap();
        // The variable wins, then the directory beside the binary, then PATH.
        assert_eq!(
            locate_interactive_with(
                "mantra-ui",
                Some(configured.clone().into()),
                Some(beside.clone()),
                Some(path_value.clone())
            )
            .unwrap(),
            configured
        );
        assert_eq!(
            locate_interactive_with(
                "mantra-ui",
                Some(dir.join("missing").into()),
                Some(beside.clone()),
                Some(path_value.clone())
            )
            .unwrap(),
            beside.join(file)
        );
        assert_eq!(
            locate_interactive_with("mantra-ui", None, Some(dir.clone()), Some(path_value))
                .unwrap(),
            on_path.join(file)
        );
        // Nowhere: the error names every place looked and the build command.
        let error = locate_interactive_with(
            "mantra-ui",
            Some(dir.join("missing").into()),
            Some(dir.clone()),
            Some(dir.join("empty").into()),
        )
        .unwrap_err()
        .to_string();
        for word in ["MANTRA_UI=", "missing", "PATH", "cargo build -p mantra-tui"] {
            assert!(error.contains(word), "{error}");
        }
        assert!(
            error.contains(&dir.join(file).display().to_string()),
            "{error}"
        );
        let none = locate_interactive_with("mantra-ui", None, None, None)
            .unwrap_err()
            .to_string();
        assert!(none.contains("not found ()"), "{none}");
        // A command that is not interactive is refused before anything is looked for.
        let error = Terminal
            .launch_interactive("fit", &[])
            .unwrap_err()
            .to_string();
        assert!(error.contains("not an interactive command"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn schema(name: &str) -> Value {
        generated_schemas()
            .unwrap()
            .into_iter()
            .find(|(candidate, _)| *candidate == name)
            .unwrap()
            .1
    }

    #[test]
    fn command_spec_reads_back_as_its_typed_schema() {
        // Issue #430: `mantra commands` publishes this shape; a key the types do not name fails.
        let spec = command_spec();
        assert_eq!(spec["schema_version"], COMMAND_SPEC_SCHEMA);
        let typed: command_spec_types::CommandSpec = serde_json::from_value(spec).unwrap();
        assert!(typed.commands.iter().any(|c| c.name == "commands"));
        assert!(typed.commands.iter().any(|c| c.name == "project show"));
    }

    #[test]
    fn command_spec_types_every_flag_a_binding_must_pass() {
        // Issue #43: the R binding generates its functions from `command_spec`, so a flag whose
        // value type it cannot name would reach R as an argument it does not know how to write.
        let spec = command_spec();
        let commands = spec["commands"].as_array().unwrap();
        assert!(commands.iter().any(|command| command["name"] == "fit"));
        let globals = spec["global"].as_array().unwrap();
        assert!(globals.iter().any(|arg| arg["id"] == "generic_ode_rtol"));
        let fit = commands
            .iter()
            .find(|command| command["name"] == "fit")
            .unwrap();
        let fit_arguments = fit["arguments"].as_array().unwrap();
        let model = fit_arguments
            .iter()
            .find(|arg| arg["id"] == "model")
            .unwrap();
        assert_eq!(model["positional"], 1);
        assert_eq!(model["required"], true);
        assert!(!fit_arguments
            .iter()
            .any(|arg| arg["id"] == "generic_ode_rtol"));
        for arg in globals.iter().chain(
            commands
                .iter()
                .flat_map(|command| command["arguments"].as_array().unwrap()),
        ) {
            assert_ne!(arg["value_type"], "unknown", "{arg}");
            assert_ne!(arg["action"], "other", "{arg}");
        }
    }

    /// Issue #515: what a person may type after a command is in its entry or among the global flags,
    /// a flag that a whole group takes included.
    #[test]
    fn command_spec_lists_every_flag_a_command_takes() {
        use clap::CommandFactory;
        let spec = command_spec();
        let longs = |list: &Value| -> std::collections::BTreeSet<String> {
            let list = list.as_array().unwrap().iter();
            list.filter_map(|a| a["long"].as_str().map(String::from))
                .collect()
        };
        let global = longs(&spec["global"]);
        let mut root = Cli::command();
        root.build();
        let mut seen = 0;
        for entry in spec["commands"].as_array().unwrap() {
            let name = entry["name"].as_str().unwrap();
            let command = name.split(' ').fold(&root, |command, word| {
                command.find_subcommand(word).unwrap()
            });
            let listed = longs(&entry["arguments"]);
            assert!(listed.is_disjoint(&global), "{name} repeats a global flag");
            for arg in command.get_arguments().filter(|a| !a.is_hide_set()) {
                let Some(long) = arg.get_long().filter(|l| !matches!(*l, "help" | "version"))
                else {
                    continue;
                };
                let known = listed.iter().chain(&global);
                let known = known.map(|l| l.trim_start_matches("--"));
                assert!(known.into_iter().any(|l| l == long), "{name} --{long}");
                seen += 1;
            }
            let trusts = listed.iter().any(|l| l.ends_with("trust-project"));
            assert_eq!(trusts, name.starts_with("dsl "), "{name}");
        }
        assert!(seen > 1000, "{seen}");
    }

    #[test]
    fn command_spec_lists_model_leaves_by_two_words_and_marks_their_result_kind() {
        let spec = command_spec();
        let commands = spec["commands"].as_array().unwrap();
        let kind = |name: &str| -> String {
            commands
                .iter()
                .find(|c| c["name"] == name)
                .unwrap_or_else(|| panic!("no entry `{name}`"))["result"]
                .as_str()
                .unwrap()
                .to_string()
        };
        for leaf in [
            "model new",
            "model apply",
            "model patch",
            "model add-parameter",
            "model set-parameter",
            "model remove-parameter",
            "model add-effect",
            "model remove-effect",
            "model set-covariance",
            "model add-individual",
            "model set-expression",
            "model remove-individual",
            "model add-component",
            "model add-endpoint",
            "model remove-endpoint",
            "model set-dose-value",
            "model rename",
        ] {
            assert_eq!(kind(leaf), "model", "{leaf}");
        }
        assert_eq!(kind("model show"), "text");
        assert_eq!(kind("update-check"), "text");
        assert_eq!(kind("plot render"), "file");
        assert_eq!(kind("project export-figure"), "file");
        assert_eq!(kind("project artifact"), "artifact");
        // A command that writes a document or archive at `--output` and prints its report.
        for leaf in [
            "exchange sbml-import",
            "exchange sbml-export",
            "exchange omex-export",
        ] {
            assert_eq!(kind(leaf), "file", "{leaf}");
        }
        for leaf in [
            "model check",
            "model kinds",
            "model templates",
            "project transform",
            "fit",
        ] {
            assert_eq!(kind(leaf), "report", "{leaf}");
        }
        assert!(
            !commands.iter().any(|c| c["name"] == "model"),
            "a group is listed by its leaves, never nested"
        );
        // The keyed flags a binding passes as a named vector carry `=` in their value name.
        let add_component = commands
            .iter()
            .find(|c| c["name"] == "model add-component")
            .unwrap();
        for id in ["settings", "derivatives", "scaffold"] {
            let arg = add_component["arguments"]
                .as_array()
                .unwrap()
                .iter()
                .find(|a| a["id"] == id)
                .unwrap_or_else(|| panic!("{id}"));
            assert!(arg["value_name"].as_str().unwrap().contains('='), "{arg}");
            assert_eq!(arg["action"], "append");
        }
    }

    #[test]
    fn command_spec_lists_project_leaves_by_two_words_and_no_hidden_flag() {
        let spec = command_spec();
        let names: Vec<&str> = spec["commands"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        for leaf in [
            "project init",
            "project add-model",
            "project add-data",
            "project new-step",
            "project submit",
            "project record-attempt",
            "project materialize",
            "project verify",
            "project ls",
            "project find",
            "project show",
            "project compare",
            "project decide",
            "project runs",
            "project export",
            "project import",
            "project transform",
            "project compose",
            "project transfer",
            "project extract",
            "project lineage",
            "project stale",
            "project starter-kinds",
        ] {
            assert!(names.contains(&leaf), "{leaf} missing from {names:?}");
        }
        assert!(
            !names.contains(&"project"),
            "the group itself is no command"
        );
        let globals: Vec<&str> = spec["global"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["id"].as_str().unwrap())
            .collect();
        assert!(!globals.contains(&"record_run"), "{globals:?}");
        assert!(!globals.contains(&"attempt"), "{globals:?}");
        let submit = spec["commands"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "project submit")
            .unwrap();
        let ids: Vec<&str> = submit["arguments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["id"].as_str().unwrap())
            .collect();
        assert_eq!(
            ids,
            [
                "step",
                "project",
                "jobs_root",
                "wait",
                "manager",
                "manager_project",
                "manager_step",
                "manager_job"
            ]
        );
    }

    #[test]
    fn the_commands_taught_frem_and_model_events_are_subcommands() {
        // Issue #347: a name in either list that is no subcommand would let every command refuse
        // a model it was meant to run, silently.
        use clap::CommandFactory;
        let mut root = Cli::command();
        root.build();
        let names: Vec<&str> = root.get_subcommands().map(|c| c.get_name()).collect();
        for command in MODEL_EVENT_COMMANDS.iter().chain(FREM_COMMANDS.iter()) {
            assert!(names.contains(command), "`{command}` is no subcommand");
        }
    }

    #[test]
    fn command_spec_marks_ui_interactive_and_hides_hidden_commands() {
        // Issue #189: `ui` execs a separate executable and takes the terminal over, so a binding
        // must know to generate no function for it; a hidden subcommand never reaches the spec.
        let spec = command_spec();
        let commands = spec["commands"].as_array().unwrap();
        let ui = commands
            .iter()
            .find(|command| command["name"] == "ui")
            .expect("ui is listed");
        assert_eq!(ui["interactive"], true);
        for command in commands {
            // `status` reads this machine's runs (issue #417).
            let interactive = command["name"] == "ui"
                || command["name"] == "document build"
                || command["name"] == "status";
            assert_eq!(command["interactive"], interactive, "{}", command["name"]);
        }
        use clap::CommandFactory;
        let mut root = Cli::command();
        root.build();
        for hidden in root.get_subcommands().filter(|c| c.is_hide_set()) {
            assert!(
                !commands.iter().any(|c| c["name"] == hidden.get_name()),
                "hidden `{}` reached the spec",
                hidden.get_name()
            );
        }
    }

    #[test]
    fn a_frontend_that_is_not_a_terminal_refuses_ui_by_name() {
        struct Headless;
        impl Frontend for Headless {
            fn stdout(&self, _: &str) {}
            fn warning(&self, _: &str) {}
            fn environment(&self) -> bundle::BundleEnvironment {
                bundle::BundleEnvironment::capture(vec![])
            }
        }
        let error = run_args(["mantra", "ui", "some/bundle"], &Headless).unwrap_err();
        assert!(error.to_string().contains("interactive"), "{error}");
    }

    #[test]
    fn the_cli_library_depends_on_no_terminal_ui_crate() {
        // Issue #189: `bindings/r` links this library, so its normal dependency closure must
        // stay headless; `mantra-tui` depends on this crate, never the reverse.
        let output = std::process::Command::new(env!("CARGO"))
            .args([
                "tree",
                "-p",
                "mantra-cli",
                "-e",
                "normal",
                "--prefix",
                "none",
            ])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .expect("cargo tree");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let tree = String::from_utf8_lossy(&output.stdout);
        for forbidden in ["ratatui", "crossterm", "mantra-tui", "nucleo"] {
            assert!(
                !tree.lines().any(|line| line.starts_with(forbidden)),
                "{forbidden} is in mantra-cli's dependency closure"
            );
        }
    }

    #[test]
    fn only_the_cli_reaches_the_execution_sites_and_their_lua() {
        // Issue #189, Stage 4: site adapters and their hooks orchestrate external systems and
        // are never reachable from a numerical crate: whatever depends on `mantra-sites` or
        // `mlua` in the workspace is the CLI and what is built on it.
        let output = std::process::Command::new(env!("CARGO"))
            .args([
                "tree",
                "--workspace",
                "-e",
                "normal",
                "-i",
                "mlua",
                "--prefix",
                "none",
            ])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .expect("cargo tree");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let tree = String::from_utf8_lossy(&output.stdout);
        let dependents: std::collections::BTreeSet<&str> = tree
            .lines()
            .filter_map(|line| line.split_whitespace().next())
            .filter(|name| name.starts_with("mantra-"))
            .collect();
        // `mantra-lua` is the one sandbox; `mantra-macros` (issue #19) runs before any plan is
        // compiled for work and hands on an ordinary package.
        let allowed = [
            "mantra-lua",
            "mantra-macros",
            "mantra-sites",
            "mantra-cli",
            "mantra-tui",
            "mantra-benchmark",
        ];
        for name in &dependents {
            assert!(
                allowed.contains(name),
                "{name} reaches mlua (the execution sites' hooks): {dependents:?}"
            );
        }
        assert!(dependents.contains("mantra-sites"), "{tree}");
    }

    #[test]
    fn omitted_generic_ode_solver_flags_keep_the_per_order_default() {
        // Issue #251: an order with no flag must keep the policy default (`auto` at second order), not be
        // overwritten with `bdf`; a flag overrides only its own order.
        let defaults = model::GenericOdeSolverPolicy::default();
        let none = Cli::try_parse_from(["mantra", "schema"]).unwrap();
        assert_eq!(generic_ode_solver_policy_from_cli(&none).unwrap(), defaults);
        assert_eq!(defaults.second_order, model::GenericOdeSolverMethod::Auto);

        let bdf_second = Cli::try_parse_from([
            "mantra",
            "--generic-ode-solver-second-order",
            "bdf",
            "schema",
        ])
        .unwrap();
        let policy = generic_ode_solver_policy_from_cli(&bdf_second).unwrap();
        assert_eq!(policy.second_order, model::GenericOdeSolverMethod::Bdf);
        assert_eq!(policy.first_order, defaults.first_order);

        let auto_value = Cli::try_parse_from([
            "mantra",
            "--generic-ode-solver-value-only",
            "auto",
            "schema",
        ])
        .unwrap();
        let policy = generic_ode_solver_policy_from_cli(&auto_value).unwrap();
        assert_eq!(policy.value_only, model::GenericOdeSolverMethod::Auto);
        assert_eq!(policy.second_order, model::GenericOdeSolverMethod::Auto);
    }

    #[test]
    fn generated_schemas_are_meta_valid_and_byte_stable() {
        let first = generated_schemas().unwrap();
        let second = generated_schemas().unwrap();
        for ((first_name, first_schema), (second_name, second_schema)) in
            first.iter().zip(second.iter())
        {
            assert_eq!(first_name, second_name);
            validate_generated_schema(first_schema, first_name).unwrap();
            assert_eq!(
                schema_bytes(first_schema).unwrap(),
                schema_bytes(second_schema).unwrap()
            );
        }
    }

    #[test]
    fn model_schema_rejects_missing_unknown_and_invalid_discriminator() {
        let schema = schema("model-package.schema.json");
        let validator = jsonschema::draft202012::new(&schema).unwrap();
        assert!(!validator.is_valid(&json!({
            "schema_version": model::MODEL_PACKAGE_SCHEMA
        })));

        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/one_compartment_oral.model.json");
        let mut valid: Value = read_json(&fixture).unwrap();
        valid["unexpected"] = json!(true);
        assert!(!validator.is_valid(&valid));
        valid.as_object_mut().unwrap().remove("unexpected");
        valid["scientific_model"]["components"][0]["administration"] = json!("magic_route");
        assert!(!validator.is_valid(&valid));
    }

    #[test]
    fn event_schema_rejects_malformed_variants_and_unknown_fields() {
        let schema = schema("events.schema.json");
        let validator = jsonschema::draft202012::new(&schema).unwrap();
        let malformed = json!({
            "schema_version": data::EVENTS_SCHEMA,
            "records": [{
                "subject": "s1", "time": 0.0, "order": null,
                "source_row": 0, "kind": "observation"
            }]
        });
        assert!(!validator.is_valid(&malformed));
        let unknown = json!({
            "schema_version": data::EVENTS_SCHEMA,
            "records": [{
                "subject": "s1", "time": 0.0, "order": null,
                "source_row": 0, "kind": "missing_observation", "surprise": true
            }]
        });
        assert!(!validator.is_valid(&unknown));
    }

    #[test]
    fn binding_schemas_reject_unknown_fields_and_version_drift() {
        let profile_schema = schema("data-binding.schema.json");
        let profile_validator = jsonschema::draft202012::new(&profile_schema).unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/one_compartment_oral.binding.json");
        let mut profile: Value = read_json(&fixture).unwrap();
        assert!(profile_validator.is_valid(&profile));
        profile["unexpected"] = json!(true);
        assert!(!profile_validator.is_valid(&profile));
        profile.as_object_mut().unwrap().remove("unexpected");
        profile["schema_version"] = json!("mantra.data-binding/v9");
        assert!(!profile_validator.is_valid(&profile));

        let report_schema = schema("data-binding-report.schema.json");
        let report_validator = jsonschema::draft202012::new(&report_schema).unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../validation/events/oral.binding-report.json");
        let mut report: Value = read_json(&fixture).unwrap();
        assert!(report_validator.is_valid(&report));
        report["status"] = json!("partial");
        assert!(!report_validator.is_valid(&report));
    }

    #[test]
    fn geometry_request_schema_requires_complete_document() {
        let schema = schema("geometry-request.schema.json");
        let validator = jsonschema::draft202012::new(&schema).unwrap();
        assert!(!validator.is_valid(&json!({
            "schema_version": geometry::GEOMETRY_REQUEST_SCHEMA
        })));
    }

    #[test]
    fn uncertainty_request_schema_keeps_version_explicit_and_accepts_geometric_defaults() {
        let schema = schema("parameter-uncertainty-request.schema.json");
        let validator = jsonschema::draft202012::new(&schema).unwrap();
        assert!(validator.is_valid(&json!({
            "schema_version": fit::PARAMETER_UNCERTAINTY_REQUEST_SCHEMA
        })));
        assert!(!validator.is_valid(&json!({})));
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../validation/geometric_uncertainty/fixtures/observed_affine.uncertainty-request.json",
        );
        let mut valid: Value = read_json(&fixture).unwrap();
        assert!(validator.is_valid(&valid));
        valid["unexpected"] = json!(true);
        assert!(!validator.is_valid(&valid));
    }

    #[test]
    fn uncertainty_cli_defaults_covariance_only_and_keeps_draws_and_dofv_opt_in() {
        let covariance_only = parameter_uncertainty_request(None, None, false).unwrap();
        assert!(covariance_only.draws.is_none());
        assert!(covariance_only.d_ofv.is_none());

        let draws = parameter_uncertainty_request(None, Some(4_096), false).unwrap();
        assert_eq!(draws.draws.unwrap().count, 4_096);
        assert!(draws.d_ofv.is_none());

        let dofv = parameter_uncertainty_request(None, None, true).unwrap();
        assert_eq!(dofv.draws.unwrap().count, 1_000);
        assert!(dofv.d_ofv.is_some());
    }

    #[test]
    fn simulation_report_schema_rejects_missing_and_unknown_fields() {
        let schema = schema("simulation-report.schema.json");
        let validator = jsonschema::draft202012::new(&schema).unwrap();
        assert!(!validator.is_valid(&json!({
            "schema_version": engine::SIMULATION_REPORT_SCHEMA
        })));
        let valid = json!({
            "schema_version": engine::SIMULATION_REPORT_SCHEMA,
            "model_id": "test_model",
            "model_hash": "abcd1234",
            "provenance": {
                "rng_algorithm": "ChaCha8",
                "seed": 42,
                "replicates": 1,
                "with_random_effects": true,
                "with_residual_noise": true,
                "execution": {"numerical_mode": "strict", "reduction": "ordered_left_fold"},
                "threads": 4
            },
            "records": []
        });
        assert!(validator.is_valid(&valid));
        let mut unknown = valid.clone();
        unknown["unexpected"] = json!(true);
        assert!(!validator.is_valid(&unknown));
    }

    #[test]
    fn diagnostics_report_schema_rejects_missing_and_unknown_fields() {
        let schema = schema("diagnostics-report.schema.json");
        let validator = jsonschema::draft202012::new(&schema).unwrap();
        assert!(!validator.is_valid(&json!({
            "schema_version": engine::DIAGNOSTICS_REPORT_SCHEMA
        })));
        let valid = json!({
            "schema_version": engine::DIAGNOSTICS_REPORT_SCHEMA,
            "model_id": "test_model",
            "model_hash": "abcd1234",
            "eta_shrinkage": [],
            "epsilon_shrinkage": {
                "sd_shrinkage_fraction": 0.1,
                "sd_shrinkage_percent": 10.0,
                "sd_iwres": 0.9,
                "observation_count": 5
            },
            "subjects": [],
            "residuals": [],
            "provenance": {
                "cwres_linearization": "FOCE",
                "shrinkage_definition": "standard",
                "geometry_metric": "info_distance"
            }
        });
        assert!(validator.is_valid(&valid));
        let mut unknown = valid.clone();
        unknown["unexpected"] = json!(true);
        assert!(!validator.is_valid(&unknown));
    }

    #[test]
    fn run_bundle_manifest_schema_rejects_missing_and_unknown_fields() {
        let schema = schema("run-bundle-manifest.schema.json");
        let validator = jsonschema::draft202012::new(&schema).unwrap();
        assert!(!validator.is_valid(&json!({
            "schema_version": bundle::RUN_BUNDLE_SCHEMA
        })));
        let valid = json!({
            "schema_version": bundle::RUN_BUNDLE_SCHEMA,
            "bundle_id": "test_run",
            "created_at": "2026-09-04T12:00:00Z",
            "engine_version": "0.1.0",
            "command": "fit",
            "status": "success",
            "environment": {
                "os": "macos",
                "arch": "aarch64",
                "rustc_version": "rustc 1.98.0",
                "cli_args": ["mantra", "fit"]
            },
            "model": {
                "path": "model/package.json",
                "model_id": "test_model",
                "semantic_hash": "abcd1234",
                "sha256": "5678efgh",
                "size_bytes": 100
            },
            "events": {
                "path": "events.json",
                "sha256": "ijkl9012",
                "size_bytes": 200,
                "record_count": 10,
                "subject_count": 2
            },
            "runtime_policy": {
                "path": "runtime-policy.json",
                "sha256": "mnop3456",
                "size_bytes": 50
            },
            "artifacts": [],
            "warnings_count": 0,
            "failures_count": 0
        });
        assert!(validator.is_valid(&valid));
        let mut unknown = valid.clone();
        unknown["unexpected"] = json!(true);
        assert!(!validator.is_valid(&unknown));
    }

    /// A frontend that keeps what the command prints, as a language binding's does.
    #[derive(Default)]
    struct Capture {
        stdout: std::cell::RefCell<Vec<String>>,
        warnings: std::cell::RefCell<Vec<String>>,
    }

    impl Frontend for Capture {
        fn stdout(&self, text: &str) {
            self.stdout.borrow_mut().push(text.to_string());
        }

        fn warning(&self, message: &str) {
            self.warnings.borrow_mut().push(message.to_string());
        }

        fn environment(&self) -> bundle::BundleEnvironment {
            bundle::BundleEnvironment::capture(vec!["in-process".into()])
        }
    }

    #[test]
    fn run_args_runs_a_command_in_process_and_hands_its_report_to_the_frontend() {
        let frontend = Capture::default();
        let exit = run_args(["mantra", "units", "mg", "--to", "ug"], &frontend).unwrap();
        assert_eq!(exit, Exit::Success);
        let printed = frontend.stdout.borrow();
        assert_eq!(printed.len(), 1, "one report, printed once");
        let report: Value = serde_json::from_str(&printed[0]).unwrap();
        assert_eq!(report["commensurable"], true);
        assert!((report["factor"].as_f64().unwrap() - 1000.0).abs() < 1e-9);
        assert!(frontend.warnings.borrow().is_empty());
    }

    #[test]
    fn run_args_returns_a_failed_exit_for_an_invalid_bundle_after_reporting_it() {
        let frontend = Capture::default();
        let missing =
            std::env::temp_dir().join(format!("mantra-no-such-bundle-{}", std::process::id()));
        let exit = run_args(
            ["mantra", "verify-bundle", missing.to_str().unwrap()],
            &frontend,
        )
        .unwrap();
        assert_eq!(exit, Exit::Failure);
        let report: Value = serde_json::from_str(&frontend.stdout.borrow()[0]).unwrap();
        assert_eq!(report["valid"], false);
        assert_eq!(report["verified_files"], 0);
    }

    #[test]
    fn run_args_reports_a_parse_failure_help_and_an_unreadable_input_as_errors() {
        let frontend = Capture::default();
        let error = run_args(["mantra", "frobnicate"], &frontend).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unrecognized subcommand 'frobnicate'"),
            "{error}"
        );
        // --help is clap's rendered text, not a command's output.
        let error = run_args(["mantra", "--help"], &frontend).unwrap_err();
        assert!(error.to_string().contains("Usage: mantra"), "{error}");
        let error =
            run_args(["mantra", "inspect-model", "no-such-model.json"], &frontend).unwrap_err();
        assert!(
            error.to_string().contains("read no-such-model.json"),
            "{error}"
        );
        assert!(frontend.stdout.borrow().is_empty());
    }

    fn solver_policy(args: &[&str]) -> Result<model::GenericOdeSolverPolicy> {
        let mut full = vec!["mantra"];
        full.extend_from_slice(args);
        full.push("schema");
        generic_ode_solver_policy_from_cli(&Cli::try_parse_from(full).unwrap())
    }

    #[test]
    fn every_solver_method_spelling_reaches_its_own_order_and_no_other() {
        use model::GenericOdeSolverMethod as M;
        let defaults = model::GenericOdeSolverPolicy::default();
        for (text, method) in [
            ("bdf", M::Bdf),
            ("AUTO", M::Auto),
            ("Tsit45", M::Tsit45),
            ("esdirk34", M::Esdirk34),
            ("rodas4", M::Rodas4),
            ("rodas4_jet", M::Rodas4Jet),
            ("tsit45_jet", M::Tsit45Jet),
            ("vern7_jet", M::Vern7Jet),
        ] {
            let first = solver_policy(&["--generic-ode-solver-first-order", text]).unwrap();
            assert_eq!(first.first_order, method, "{text}");
            assert_eq!(first.value_only, defaults.value_only);
            assert_eq!(first.second_order, defaults.second_order);
            assert_eq!(first.higher_order, defaults.higher_order);
            let higher = solver_policy(&["--generic-ode-solver-higher-order", text]).unwrap();
            assert_eq!(higher.higher_order, method, "{text}");
            assert_eq!(higher.first_order, defaults.first_order);
        }
    }

    #[test]
    fn a_solver_flag_that_cannot_be_read_is_refused_by_name() {
        let message = |args: &[&str]| solver_policy(args).unwrap_err().to_string();
        assert_eq!(
            message(&["--generic-ode-solver-value-only", "euler"]),
            "unrecognized generic_ode solver method 'euler' (expected bdf, auto, tsit45, esdirk34, \
             rodas4, rodas4_jet, tsit45_jet, or vern7_jet)"
        );
        assert_eq!(
            message(&["--generic-ode-state-atol", "central"]),
            "--generic-ode-state-atol takes STATE=ATOL, got 'central'"
        );
        assert_eq!(
            message(&["--generic-ode-state-atol", "central=tiny"]),
            "--generic-ode-state-atol 'central=tiny': 'tiny' is not a number"
        );
        assert_eq!(
            message(&[
                "--generic-ode-state-atol",
                "central=1e-9",
                "--generic-ode-state-atol",
                "central=1e-8"
            ]),
            "--generic-ode-state-atol names state 'central' twice"
        );
        // Names are compared trimmed, so padding does not make a second state of the same name.
        assert!(message(&[
            "--generic-ode-state-atol",
            "central=1e-9",
            "--generic-ode-state-atol",
            " central =1e-8"
        ])
        .contains("twice"));
        assert_eq!(
            message(&["--generic-ode-backend", "gpu"]),
            "--generic-ode-backend must be `auto`, `integrator` or `affine_split`, got `gpu`"
        );
        assert_eq!(
            message(&["--generic-ode-linear-solver", "klu"]),
            "--generic-ode-linear-solver must be `dense`, `sparse` or `auto`, got `klu`"
        );
        // A tolerance outside its documented range is refused, not clamped.
        assert!(!message(&["--generic-ode-rtol", "0.5"]).is_empty());
        assert!(!message(&["--generic-ode-atol", "0"]).is_empty());
        assert!(!message(&["--generic-ode-deriv-atol-factor", "0.5"]).is_empty());
        assert!(message(&["--generic-ode-step-budget", "0"]).contains("step_budget"));
        assert_eq!(
            message(&["--generic-ode-sensitivity-error-control", "partial"]),
            "--generic-ode-sensitivity-error-control must be `included` or `excluded`, got \
             `partial`"
        );
    }

    #[test]
    fn solver_tolerances_and_backend_flags_reach_the_policy() {
        let policy = solver_policy(&[
            "--generic-ode-rtol",
            "1e-6",
            "--generic-ode-atol",
            "1e-9",
            "--generic-ode-deriv-atol-factor",
            "10",
            "--generic-ode-state-atol",
            "central=1e-12",
            "--generic-ode-state-atol",
            " depot = 2e-12 ",
            "--generic-ode-backend",
            "integrator",
            "--generic-ode-step-budget",
            "200000",
            "--generic-ode-sensitivity-error-control",
            "excluded",
        ])
        .unwrap();
        assert_eq!(policy.tolerances.step_budget, 200_000);
        assert_eq!(
            policy.tolerances.sensitivity_error_control,
            model::SensitivityErrorControl::Excluded
        );
        assert_eq!(policy.tolerances.rtol, 1e-6);
        assert_eq!(policy.tolerances.atol, 1e-9);
        assert_eq!(policy.tolerances.deriv_atol_factor, 10.0);
        let expected = std::collections::BTreeMap::from([
            ("central".to_string(), 1e-12),
            ("depot".to_string(), 2e-12),
        ]);
        assert_eq!(
            policy.tolerances.state_atol,
            model::StateAtol::new(&expected)
        );
        assert_eq!(policy.backend, model::GenericOdeBackendChoice::Integrator);
        let explicit_auto = solver_policy(&["--generic-ode-backend", "auto"]).unwrap();
        assert_eq!(explicit_auto.backend, model::GenericOdeBackendChoice::Auto);
        assert_eq!(policy.linear_solver, model::GenericOdeLinearSolver::Dense);
        for (name, choice) in [
            ("dense", model::GenericOdeLinearSolver::Dense),
            ("sparse", model::GenericOdeLinearSolver::Sparse),
            ("auto", model::GenericOdeLinearSolver::Auto),
        ] {
            let policy = solver_policy(&["--generic-ode-linear-solver", name]).unwrap();
            assert_eq!(policy.linear_solver, choice);
        }
    }

    #[test]
    fn every_tier_builds_its_uncertainty_request_from_the_same_three_options() {
        // The five helpers differ only in the request type, so each is checked the same way: no
        // option gives the type's default, a draw count and the dOFV switch each set their own
        // section, and a draw count of zero is refused by the request's own validation.
        macro_rules! check {
            ($build:path) => {{
                let default = serde_json::to_value($build(None, None, false).unwrap()).unwrap();
                assert!(
                    default["draws"].is_null() && default["d_ofv"].is_null(),
                    "{default}"
                );
                let drawn = serde_json::to_value($build(None, Some(7), false).unwrap()).unwrap();
                assert_eq!(drawn["draws"]["count"], 7);
                assert!(drawn["d_ofv"].is_null());
                let dofv = serde_json::to_value($build(None, None, true).unwrap()).unwrap();
                assert!(
                    dofv["draws"].is_object() && dofv["d_ofv"].is_object(),
                    "{dofv}"
                );
                // Both together keep the count and add the comparison.
                let both = serde_json::to_value($build(None, Some(9), true).unwrap()).unwrap();
                assert_eq!(both["draws"]["count"], 9);
                assert!(both["d_ofv"].is_object());
                assert!($build(None, Some(0), false).is_err());
                let missing = std::path::Path::new("no-such-request.json");
                let error = $build(Some(missing), None, false).unwrap_err();
                assert!(
                    error.to_string().contains("read no-such-request.json"),
                    "{error}"
                );
            }};
        }
        check!(parameter_uncertainty_request);
    }

    #[test]
    fn the_unidentifiable_eta_policy_and_information_kind_are_read_by_name() {
        assert_eq!(
            parse_unidentifiable_eta_policy("ignore").unwrap(),
            model::UnidentifiableEtaPolicy::Ignore
        );
        assert_eq!(
            parse_unidentifiable_eta_policy("shrink-to-prior-mean").unwrap(),
            model::UnidentifiableEtaPolicy::ShrinkToPriorMean
        );
        assert_eq!(
            parse_unidentifiable_eta_policy("strict-error").unwrap(),
            model::UnidentifiableEtaPolicy::StrictError
        );
        assert_eq!(
            parse_unidentifiable_eta_policy("shrink")
                .unwrap_err()
                .to_string(),
            "unknown unidentifiable-eta-policy 'shrink'"
        );
        assert_eq!(
            parse_information_kind("individual_expected_fim_at_eta_zero").unwrap(),
            information::InformationKind::IndividualExpectedFimAtEtaZero
        );
        assert_eq!(
            parse_information_kind("fisher").unwrap_err().to_string(),
            "unknown information kind 'fisher'"
        );
    }
}
