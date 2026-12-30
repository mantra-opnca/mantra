//! `mantra postre` (issue #318, `docs/postre.md`, which states each route's maturity): likelihood-surface
//! covariate identification. `bank` evaluates every subject's Laplace term at design points of
//! a qualified base fit's population locations; `check` re-derives a bank's checks from its file.
//! The request, the bank and every report are separate from the model package, the binding and
//! the runtime policy.

use super::{fitted, read_json, Ctx, RuntimePolicyArgs};
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use mantra_api::bundle;
use mantra_api::model;
use mantra_api::postre::{self, BankInputs, PostreRequest, SurfaceBank};
use std::path::PathBuf;

// The bank leaf carries the runtime-policy flags; clap builds the command once per process.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
pub enum PostreCommand {
    /// Build a subject-surface bank (`mantra.postre-bank/v1alpha1`) from a qualified
    /// single-level or occasion-level `LaplaceContinuous` fit: every subject's Laplace negative log-likelihood at the
    /// anchor and at each design point of the request's axes (population locations the plan proves
    /// mu-referenced), with Omega, Sigma and every other parameter held at the fit. Every subject at
    /// every point is a value or a named failure; stopped-short searches and conditional-Hessian
    /// flags are recorded. With `--parent`, appends the request's augmentation to that bank.
    /// With an `importance_draws` design, builds a draw bank (`mantra.postre-draw-bank/v1alpha1`)
    /// instead: importance draws of each subject's individual parameters with their exact
    /// observation terms, which `stepwise` and `lasso` reweight at any locations and Omega.
    Bank {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package the fit was fitted from.
        model: PathBuf,
        events: PathBuf,
        /// The base fit: a fit result or a fit's run bundle, of `model`.
        #[arg(long)]
        fit_result: PathBuf,
        /// The `mantra.postre-request/v1alpha1`.
        #[arg(long)]
        request: PathBuf,
        /// The bank an augmentation appends to.
        #[arg(long)]
        parent: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Fit each subject's surface to a bank (`mantra.postre-surface-report/v1alpha1`): the
    /// request's primary surface and its comparators, each tuned by leaving out one training
    /// scramble at a time, with their errors at the diagnostic points (never read by the tuning),
    /// anchor reproduction and the support certificate's verdicts there. The request's `surface`
    /// section declares them; without one, the defaults (a shared radial surface, a local-quadratic
    /// comparator).
    Surface {
        bank: PathBuf,
        #[arg(long)]
        request: PathBuf,
        /// Worker threads; never changes a result.
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Select covariate–parameter structures on the recycled objective
    /// (`mantra.postre-selection/v1alpha1`): the request's candidate groups as a dictionary over the
    /// bank's axes, the reference fit (`gaussian_map` or `horseshoe`), every draw projected onto
    /// the admissible structures by the local surface-curvature loss (exhaustive search, or a
    /// bounded grouped beam), subject-fold held-out recycled scores with surfaces tuned in each
    /// fold, and the declared selection rule. With an `augmentation_loop`, the bank is extended where
    /// the reference leaves support and the selection rerun, the extended bank written at
    /// `--bank-output`. No post-selection p-value; not `LaplaceContinuous`.
    Select {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        #[arg(long)]
        bank: PathBuf,
        #[arg(long)]
        request: PathBuf,
        /// Where the bank the selection ran on is written, when the request's
        /// `augmentation_loop` extends it (required then).
        #[arg(long)]
        bank_output: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Write a run bundle holding the report, its request and the fit it read: what a
        /// project plotset reads (issue #380). The bank is named by the report's digest.
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long)]
        overwrite: bool,
    },
    /// Recycled stepwise selection (`mantra.postre-stepwise/v1alpha1`): forward addition then
    /// backward elimination of the request's candidate groups by the change in twice the recycled
    /// objective at the request's `stepwise` chi-square thresholds (default 0.05 and 0.01), each
    /// structure's coefficients fitted on the surfaces with no model refit. Not a likelihood-ratio
    /// test of the exact likelihood; no post-selection p-value. A marginal bank holds Omega and
    /// Sigma at the fit; a draw bank re-estimates every location and Omega in each structure's fit.
    Stepwise {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        /// The bank. Without one, the commands that read only the candidate dictionary
        /// (`export`, `decide --posterior-sample`, `lasso --exact`, `stepwise --exact`) build
        /// the structure from the fit and the request alone, and say so in what they write.
        #[arg(long)]
        bank: Option<PathBuf>,
        #[arg(long)]
        request: PathBuf,
        /// Run the method on the production objective (`LaplaceContinuous`), every evaluation a
        /// model evaluation with every free parameter re-estimated: the exact counterpart of the
        /// bank's method (the exact LASSO and AALASSO; a direct stepwise search). The bank gives
        /// the dictionary's axes and subjects only.
        #[arg(long)]
        exact: bool,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Write a run bundle holding the report, its request and the fit it read: what a
        /// project plotset reads (issue #380). The bank is named by the report's digest.
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long)]
        overwrite: bool,
    },
    /// Recycled group LASSO (`mantra.postre-lasso/v1alpha1`): the path of the recycled objective
    /// plus a group penalty on every candidate group's standardized coefficients over the
    /// request's `lasso` grid, the penalty chosen by subject-fold cross-validation of the held-out
    /// recycled score (its minimum, or the largest within the paired-difference standard error of
    /// it), with no model refit. No post-selection p-value. A marginal bank holds Omega and Sigma
    /// at the fit; a draw bank re-estimates every location and Omega, unpenalized. The request's
    /// `lasso.weights` runs AALASSO (`adaptive_adjusted`: weights from the full model's fit) or
    /// ALASSO (`adaptive`: weights from a first LASSO) in place of the group LASSO.
    Lasso {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        /// The bank. Without one, the commands that read only the candidate dictionary
        /// (`export`, `decide --posterior-sample`, `lasso --exact`, `stepwise --exact`) build
        /// the structure from the fit and the request alone, and say so in what they write.
        #[arg(long)]
        bank: Option<PathBuf>,
        #[arg(long)]
        request: PathBuf,
        /// Run the method on the production objective (`LaplaceContinuous`), every evaluation a
        /// model evaluation with every free parameter re-estimated: the exact counterpart of the
        /// bank's method (the exact LASSO and AALASSO; a direct stepwise search). The bank gives
        /// the dictionary's axes and subjects only.
        #[arg(long)]
        exact: bool,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Write a run bundle holding the report, its request and the fit it read: what a
        /// project plotset reads (issue #380). The bank is named by the report's digest.
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long)]
        overwrite: bool,
    },
    /// The full model on the bank (`mantra.postre-full-model/v1alpha1`): every candidate group at
    /// its richest form fitted at once on the recycled objective and read as an effect-size
    /// estimator (the full fixed-effects reading): each coefficient with its standard error and
    /// interval from that objective's Hessian, each group's Wald test, and each covariate's
    /// contrasts across its observed range, with no model refit. On a draw bank the fit is
    /// followed through redraws. Nothing is selected unless the request's
    /// `full_model.clinical_relevance` band is declared.
    FullModel {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        #[arg(long)]
        bank: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Write a run bundle holding the report, its request and the fit it read: what a
        /// project plotset reads (issue #380). The bank is named by the report's digest.
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long)]
        overwrite: bool,
    },
    /// FREM on a draw bank (`mantra.postre-frem-bank/v1alpha1`): the joint Gaussian of the
    /// subjects' individual parameters and the request's `frem.covariates` coordinates fitted on
    /// the bank's draws, a subject's missing covariates marginalized, with no model refit; the
    /// conditional coefficients, remaining variance and fraction explained per covariate subset
    /// in `mantra frem report`'s shape. The joint observed-data likelihood by importance
    /// sampling, never ranked against a response-only objective.
    Frem {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        #[arg(long)]
        bank: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Write a run bundle holding the report, its request and the fit it read: what a
        /// project plotset reads (issue #380). The bank is named by the report's digest.
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long)]
        overwrite: bool,
    },
    /// A sample-based covariate search on a draw bank (`mantra.covariate-search/v1alpha1`), by the
    /// request's `search.method`: COSSAC-like (candidates ranked by tests on samples of the
    /// subjects' individual parameters at each model's fit, confirmed in that order by the change
    /// in twice the recycled objective) or SAMBA-like (each parameter's groups chosen by a
    /// penalized linear model of the samples, the chosen model refitted on the bank until one
    /// repeats), with no model refit. MANTRA's reading of the published algorithms: neither is
    /// Monolix's implementation, and no selected structure carries a post-selection p-value.
    Search {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        /// The bank. Without one, the commands that read only the candidate dictionary
        /// (`export`, `decide --posterior-sample`, `lasso --exact`, `stepwise --exact`) build
        /// the structure from the fit and the request alone, and say so in what they write.
        #[arg(long)]
        bank: Option<PathBuf>,
        #[arg(long)]
        request: PathBuf,
        /// Run the method on the production objective (`LaplaceContinuous`), every evaluation a
        /// model evaluation with every free parameter re-estimated: the exact counterpart of the
        /// bank's method (the exact LASSO and AALASSO; a direct stepwise search). The bank gives
        /// the dictionary's axes and subjects only.
        #[arg(long)]
        exact: bool,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Write a run bundle holding the report, its request and the fit it read: what a
        /// project plotset reads (issue #380). The bank is named by the report's digest.
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long)]
        overwrite: bool,
    },
    /// Projection predictive selection on a draw bank (`mantra.postre-projpred/v1alpha1`): the
    /// full structure's reference posterior under the request's `projpred.reference` prior (a
    /// Gaussian, ARD or cross-validated Gaussian mode with Laplace draws, or the grouped
    /// regularized horseshoe by NUTS), each draw projected onto reduced structures by the
    /// Kullback-Leibler projection of the individual parameters' law (closed form, no objective
    /// evaluation), one forward path, and its size chosen by subject-fold cross-validation
    /// against the reference with the search repeated inside the folds; with no model refit. No
    /// selected structure carries a post-selection p-value.
    Projpred {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        #[arg(long)]
        bank: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Write a run bundle holding the report, its request and the fit it read: what a
        /// project plotset reads (issue #380). The bank is named by the report's digest.
        #[arg(long)]
        bundle: Option<PathBuf>,
        #[arg(long)]
        overwrite: bool,
    },
    /// A sparse-library effect search on a draw bank (`mantra.postre-library-search/v1alpha1`,
    /// issue #377, research): the request's `library` section declares a target slot, the bank
    /// axis it acts on and a library of terms over baseline covariates (`propose-effect`'s
    /// vocabulary: powers, logs, saturating and exponential terms, interactions under a heredity
    /// rule). Each term's value at a subject's inputs is a column of the bank's covariate map; a
    /// LASSO path on the recycled objective gives supports, each fitted with no penalty, and the
    /// declared rule selects one (`one_se` on the held-out recycled objective over subject
    /// folds, or `bic`), with no teacher and no model refit. Selection frequencies repeat the
    /// penalized fit at the chosen penalty on bootstrap resamples of the subjects. The report is
    /// lowered and refitted by `propose-effect lower|refit`. Never `LaplaceContinuous`; no
    /// post-selection p-value.
    Library {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        #[arg(long)]
        bank: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Refit the structures a selection names (`mantra.postre-refit/v1alpha1`): each written as a
    /// package by `add_covariate_term` from its point projection and fitted under
    /// `LaplaceContinuous` with the population parameters, Omega and Sigma free (the fit's own
    /// convergence and uncertainty rules), and with Omega, Sigma and the non-axis parameters held
    /// (`FrozenNuisanceLaplaceContinuous`), every objective under its own name.
    Refit {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        #[arg(long)]
        bank: PathBuf,
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        selection: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Export a structure for a direct Bayesian fit (`mantra.postre-export/v1alpha1`, issue
    /// #379): the structure's model package, a population prior of the request's declared
    /// shrinkage family over its coefficient groups (the groups and units a bank reference
    /// reads) with explicit flat factors on what is sampled beside them, and a held request for
    /// what the request's `nuisance` holds. The structure is the full dictionary, or the one
    /// `--report` selected (a `projpred` or `stepwise` report of this bank), whose coefficients
    /// start the fit. Only the structure and the starts transfer: no posterior of the recycled
    /// objective is written as a prior. Fit the export with `mantra fit --optimizer nuts` or
    /// `metropolis-gibbs`, `--population-prior`, `--held-request` and a sampling request.
    Export {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        /// The bank. Without one, the commands that read only the candidate dictionary
        /// (`export`, `decide --posterior-sample`, `lasso --exact`, `stepwise --exact`) build
        /// the structure from the fit and the request alone, and say so in what they write.
        #[arg(long)]
        bank: Option<PathBuf>,
        #[arg(long)]
        request: PathBuf,
        /// The report whose selected structure is exported; without one, the full dictionary.
        #[arg(long, conflicts_with = "group")]
        report: Option<PathBuf>,
        /// A dictionary group of the exported structure, by id (`CL_i~WT`), at its first form;
        /// repeat it for each. For a structure another method selected (`search-covariates`, a
        /// LASSO): its coefficients start at zero.
        #[arg(long)]
        group: Vec<String>,
        /// Where the structure's model package is written.
        #[arg(long)]
        output_model: PathBuf,
        /// Where the population prior is written.
        #[arg(long)]
        output_prior: PathBuf,
        /// Where the held request is written, when the export holds anything.
        #[arg(long)]
        output_held: Option<PathBuf>,
        /// The export record.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Read a declared decision from posterior draws (`mantra.postre-decision/v1alpha1`, issue
    /// #379): per candidate group, whether a coefficient's central interval at the request's
    /// level excludes zero, and the share of draws whose effect ratio at each contrast lies
    /// below, inside and above the clinical relevance band. The draws are a direct fit's
    /// (`--posterior-sample` of the package `--exported-model`, with its `--export` record) or a
    /// bank reference's retained ones (`--reference`, a `projpred` report). A decision is kept
    /// apart from the posterior and carries no post-selection p-value.
    Decide {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        fit_result: PathBuf,
        /// The bank. Without one, the commands that read only the candidate dictionary
        /// (`export`, `decide --posterior-sample`, `lasso --exact`, `stepwise --exact`) build
        /// the structure from the fit and the request alone, and say so in what they write.
        #[arg(long)]
        bank: Option<PathBuf>,
        #[arg(long)]
        request: PathBuf,
        /// A direct fit's posterior sample: a stage result or its run bundle.
        #[arg(long, requires_all = ["export", "exported_model"], conflicts_with = "reference")]
        posterior_sample: Option<PathBuf>,
        /// The export record the direct fit was made from.
        #[arg(long)]
        export: Option<PathBuf>,
        /// The exported model package the direct fit sampled.
        #[arg(long)]
        exported_model: Option<PathBuf>,
        /// A `projpred` report whose reference retained its draws.
        #[arg(long)]
        reference: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Check a bank from its file alone (`mantra.postre-bank-check/v1alpha1`): its digest, one
    /// entry per design point and subject, contiguous design ids from the anchor, its totals, its
    /// anchor and reconciliation checks, and with `--parent` that the parent's points are its first
    /// points unchanged. Exits nonzero when a check fails.
    Check {
        bank: PathBuf,
        #[arg(long)]
        parent: Option<PathBuf>,
        /// `strict` (the default) or `relaxed`: the order the bank's sums were taken in.
        #[arg(long, default_value = "strict", value_parser = ["strict", "relaxed"])]
        numerical_mode: String,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl PostreCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Bank { .. } => "postre-bank",
            Self::Surface { .. } => "postre-surface",
            Self::Select { .. } => "postre-select",
            Self::Stepwise { .. } => "postre-stepwise",
            Self::Lasso { .. } => "postre-lasso",
            Self::Search { .. } => "postre-search",
            Self::Projpred { .. } => "postre-projpred",
            Self::Library { .. } => "postre-library",
            Self::FullModel { .. } => "postre-full-model",
            Self::Frem { .. } => "postre-frem",
            Self::Refit { .. } => "postre-refit",
            Self::Export { .. } => "postre-export",
            Self::Decide { .. } => "postre-decide",
            Self::Check { .. } => "postre-check",
        }
    }
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    action: PostreCommand,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<super::Exit> {
    let action_kind = match &action {
        PostreCommand::Lasso { .. } => "lasso",
        PostreCommand::Search { .. } => "search",
        _ => "stepwise",
    };
    let command = action.name();
    match action {
        PostreCommand::Bank {
            runtime,
            model: source,
            events,
            fit_result,
            request,
            parent,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: PostreRequest = read_json(&request)?;
            request.validate().map_err(anyhow::Error::msg)?;
            let (package, population) = ctx.load(&source, &events)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let policy = ctx.on_the_fits_solver(&policy, fitted.fit.execution());
            let fit = surface_base(&fitted.fit, command)?;
            if request.bank.is_individual() {
                let bank = {
                    let _phase = ctx.progress.phase("draw bank");
                    postre::individual::build_individual_bank(
                        &BankInputs {
                            package: &package,
                            fit,
                            population: &population,
                            policy: &policy,
                            parent: None,
                        },
                        &request,
                    )
                    .map_err(anyhow::Error::msg)?
                };
                ctx.write_json(&bank, output.as_deref())?;
                return Ok(super::Exit::Success);
            }
            let parent: Option<SurfaceBank> = parent.as_deref().map(read_json).transpose()?;
            let bank = {
                let _phase = ctx.progress.phase("subject-surface bank");
                postre::build_bank(
                    &BankInputs {
                        package: &package,
                        fit,
                        population: &population,
                        policy: &policy,
                        parent: parent.as_ref(),
                    },
                    &request,
                )
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&bank, output.as_deref())?;
            Ok(super::Exit::Success)
        }
        PostreCommand::Surface {
            bank,
            request,
            threads,
            output,
        } => {
            let request: PostreRequest = read_json(&request)?;
            request.validate().map_err(anyhow::Error::msg)?;
            let surface_request = match request.surface {
                Some(surface) => surface,
                None => serde_json::from_value(serde_json::json!({}))?,
            };
            let bank: SurfaceBank = read_json(&bank)?;
            let (report, _) = {
                let _phase = ctx.progress.phase("subject surfaces");
                postre::surface::fit_surfaces(&bank, &surface_request, threads)
                    .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output.as_deref())?;
            Ok(super::Exit::Success)
        }
        PostreCommand::Select {
            runtime,
            model: source,
            events,
            fit_result,
            bank,
            request,
            bank_output,
            output,
            bundle,
            overwrite,
        } => {
            let sink = ReportSink {
                command,
                model: source.clone(),
                events: events.clone(),
                fit_result: fit_result.clone(),
                request: request.clone(),
                bundle,
                overwrite,
                output,
            };
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: PostreRequest = read_json(&request)?;
            if request.augmentation_loop.is_some() && bank_output.is_none() {
                bail!("the request's augmentation loop extends the bank; name where with --bank-output");
            }
            let (package, population) = ctx.load(&source, &events)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let policy = ctx.on_the_fits_solver(&policy, fitted.fit.execution());
            let fit = surface_base(&fitted.fit, command)?;
            let bank: SurfaceBank = read_json(&bank)?;
            let (report, bank) = {
                let _phase = ctx.progress.phase("recycled selection");
                postre::augment::select_with_augmentation(
                    &BankInputs {
                        package: &package,
                        fit,
                        population: &population,
                        policy: &policy,
                        parent: None,
                    },
                    bank,
                    &request,
                    policy.execution.reduction(),
                    policy.num_threads,
                )
                .map_err(anyhow::Error::msg)?
            };
            if let Some(path) = &bank_output {
                ctx.write_json(&bank, Some(path))?;
            }
            sink.write(ctx, &report, &policy)?;
            Ok(super::Exit::Success)
        }
        PostreCommand::Refit {
            runtime,
            model: source,
            events,
            fit_result,
            bank,
            request,
            selection,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: PostreRequest = read_json(&request)?;
            request.validate().map_err(anyhow::Error::msg)?;
            let surface = match request.surface {
                Some(surface) => surface,
                None => serde_json::from_value(serde_json::json!({}))?,
            };
            let refit_request = request.refit.unwrap_or_default();
            let (package, population) = ctx.load(&source, &events)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let policy = ctx.on_the_fits_solver(&policy, fitted.fit.execution());
            let fit = surface_base(&fitted.fit, command)?;
            let bank: SurfaceBank = read_json(&bank)?;
            let selection: postre::select::SelectionReport = read_json(&selection)?;
            if selection.bank_digest != bank.digest.clone().unwrap_or_default() {
                bail!("the selection was made on another bank");
            }
            let report = {
                let _phase = ctx.progress.phase("exact refits");
                postre::refit::refit(&postre::refit::RefitInputs {
                    package: &package,
                    fit,
                    population: &population,
                    policy: &policy,
                    bank: &bank,
                    selection: &selection,
                    surface: &surface,
                    refit: &refit_request,
                    threads: policy.num_threads,
                })
                .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&report, output.as_deref())?;
            Ok(super::Exit::Success)
        }
        PostreCommand::Export {
            model: source,
            events,
            fit_result,
            bank,
            request,
            report,
            group,
            output_model,
            output_prior,
            output_held,
            output,
        } => {
            let request: PostreRequest = read_json(&request)?;
            let Some(settings) = request.export.clone() else {
                bail!("`mantra postre export` needs the request's `export` section");
            };
            let (package, population) = ctx.load(&source, &events)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let Some(fit) = fitted.fit.single_level() else {
                bail!("mantra postre export reads a single-level fit");
            };
            let (draw_bank, prepared) = draw_bank_dictionary(
                bank.as_deref(),
                &package,
                fit,
                &population,
                &request,
                "export",
            )?;
            let (structure, coefficients, source_record) = match &report {
                None if !group.is_empty() => {
                    let groups = &prepared.dictionary.groups;
                    if let Some(unknown) =
                        group.iter().find(|id| !groups.iter().any(|g| g.id == **id))
                    {
                        bail!("`--group {unknown}` is not a group of the request's dictionary");
                    }
                    (
                        groups
                            .iter()
                            .map(|g| usize::from(group.contains(&g.id)))
                            .collect(),
                        None,
                        postre::export::ExportSource {
                            kind: "declared_groups".into(),
                            report_digest: None,
                        },
                    )
                }
                None => (
                    prepared.dictionary.full(),
                    None,
                    postre::export::ExportSource {
                        kind: "full_dictionary".into(),
                        report_digest: None,
                    },
                ),
                Some(path) => {
                    let document: serde_json::Value = read_json(path)?;
                    let (structure, coefficients) =
                        selected_structure(&document, &draw_bank, path)?;
                    (
                        structure,
                        coefficients,
                        postre::export::ExportSource {
                            kind: document["schema_version"]
                                .as_str()
                                .unwrap_or_default()
                                .to_string(),
                            report_digest: Some(
                                mantra_api::data::canonical_hash(&document)
                                    .map_err(anyhow::Error::msg)?,
                            ),
                        },
                    )
                }
            };
            let exported = postre::export::export(&postre::export::ExportInputs {
                package: &package,
                fit,
                bank: &draw_bank,
                dictionary: &prepared.dictionary,
                structure: &structure,
                coefficients: coefficients.as_deref(),
                prior: settings.prior,
                coefficient_scale: settings.coefficient_scale,
                nuisance: settings.nuisance,
                source: source_record,
            })
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&exported.package, Some(&output_model))?;
            ctx.write_json(&exported.prior, Some(&output_prior))?;
            match (&exported.held, &output_held) {
                (Some(held), Some(path)) => ctx.write_json(held, Some(path))?,
                (Some(_), None) => bail!(
                    "this export holds parameters: name where the held request is written with \
                     `--output-held`"
                ),
                (None, _) => {}
            }
            ctx.write_json(&exported.record, output.as_deref())?;
            Ok(super::Exit::Success)
        }
        PostreCommand::Decide {
            model: source,
            events,
            fit_result,
            bank,
            request,
            posterior_sample,
            export,
            exported_model,
            reference,
            output,
        } => {
            let request: PostreRequest = read_json(&request)?;
            let Some(settings) = request.decision.clone() else {
                bail!("`mantra postre decide` needs the request's `decision` section");
            };
            let (package, population) = ctx.load(&source, &events)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let Some(fit) = fitted.fit.single_level() else {
                bail!("mantra postre decide reads a single-level fit");
            };
            if bank.is_none() && posterior_sample.is_none() {
                bail!("`mantra postre decide --reference` reads the bank its reference was fitted on: give `--bank`");
            }
            let (draw_bank, prepared) = draw_bank_dictionary(
                bank.as_deref(),
                &package,
                fit,
                &population,
                &request,
                "decide",
            )?;
            let digest = draw_bank.digest.clone().unwrap_or_default();
            let (structure, draws, source_record): (Vec<usize>, Vec<Vec<f64>>, _) =
                match (posterior_sample, reference) {
                    (Some(sample), None) => {
                        let record: postre::export::ExportRecord =
                            read_json(&export.expect("clap requires it"))?;
                        if record.bank_digest != digest {
                            bail!("the export was made from another bank");
                        }
                        let exported = model::load_model_package(&std::fs::read(
                            exported_model.expect("clap requires it"),
                        )?)
                        .map_err(anyhow::Error::msg)?
                        .package;
                        let read = super::posterior_cli::read_posterior_sample(&exported, &sample)?;
                        let header = &read.sample.draws_artifact.header;
                        let columns = record
                            .units
                            .iter()
                            .map(|coefficient| {
                                header
                                    .parameters
                                    .iter()
                                    .position(|label| *label == coefficient.parameter)
                                    .with_context(|| {
                                        format!(
                                            "the posterior sample has no coordinate `{}`",
                                            coefficient.parameter
                                        )
                                    })
                            })
                            .collect::<Result<Vec<usize>>>()?;
                        let draws = read
                            .draws
                            .iter()
                            .map(|draw| columns.iter().map(|&k| draw.population[k]).collect())
                            .collect();
                        (
                            record.structure,
                            draws,
                            postre::decide::DecisionSource {
                                objective: read.sample.objective_name.clone(),
                                qualified: read.sample.qualified(),
                                digest: Some(read.digest),
                            },
                        )
                    }
                    (None, Some(path)) => {
                        let report: postre::projpred::ProjpredReport = read_json(&path)?;
                        if report.bank_digest != digest {
                            bail!("the reference was fitted on another bank");
                        }
                        let Some(retained) = &report.reference.retained else {
                            bail!(
                                "the reference retained no draws: set `retain_reference_draws` in \
                             the request's `projpred` section"
                            );
                        };
                        let p = report.reference.labels.len();
                        (
                            prepared.dictionary.full(),
                            retained.draws.iter().map(|x| x[..p].to_vec()).collect(),
                            postre::decide::DecisionSource {
                                objective: report.reference.objective.clone(),
                                qualified: report.reference.qualified,
                                digest: Some(
                                    mantra_api::data::canonical_hash(&report)
                                        .map_err(anyhow::Error::msg)?,
                                ),
                            },
                        )
                    }
                    _ => bail!(
                        "`mantra postre decide` reads `--posterior-sample` (a direct fit) or \
                     `--reference` (a bank reference's retained draws)"
                    ),
                };
            let report = postre::decide::decide(
                &prepared.dictionary,
                &prepared.axes,
                &population,
                &structure,
                &draws,
                &settings,
                source_record,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
            Ok(super::Exit::Success)
        }
        PostreCommand::Stepwise {
            runtime,
            model: source,
            events,
            fit_result,
            bank,
            request,
            output,
            bundle,
            overwrite,
            exact,
        }
        | PostreCommand::Lasso {
            runtime,
            model: source,
            events,
            fit_result,
            bank,
            request,
            output,
            bundle,
            overwrite,
            exact,
        }
        | PostreCommand::Search {
            runtime,
            model: source,
            events,
            fit_result,
            bank,
            request,
            output,
            bundle,
            overwrite,
            exact,
        } => {
            let sink = ReportSink {
                command,
                model: source.clone(),
                events: events.clone(),
                fit_result: fit_result.clone(),
                request: request.clone(),
                bundle,
                overwrite,
                output,
            };
            let searching = matches!(action_kind, "search");
            let lasso = matches!(action_kind, "lasso");
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: PostreRequest = read_json(&request)?;
            let (package, population) = ctx.load(&source, &events)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let policy = ctx.on_the_fits_solver(&policy, fitted.fit.execution());
            // A method on a subject-surface bank reads the fitted model alone; `--exact`, a draw
            // bank and the searches on one read a single-level fit.
            let base = surface_base(&fitted.fit, command)?;
            let single_level = |what: &str| base.single_level(what).map_err(anyhow::Error::msg);
            if searching {
                single_level("`mantra postre search`")?;
            }
            let document: serde_json::Value = match &bank {
                Some(bank) => read_json(bank)?,
                None if exact && !searching => {
                    let fit = single_level("`--exact`")?;
                    serde_json::to_value(structure_only(&package, fit, &population, &request)?)?
                }
                None => bail!(
                    "`mantra postre {action_kind}` reads a bank: give `--bank` (only `--exact` \
                     runs without one)"
                ),
            };
            let order = policy.execution.reduction();
            let individual = document.get("schema_version").and_then(|v| v.as_str())
                == Some(postre::individual::POSTRE_DRAW_BANK_SCHEMA);
            if exact {
                if searching {
                    bail!(
                        "`mantra postre search --exact` does not exist: the sample-based searches \
                         on exact fits need no bank and are `mantra search-covariates` (issue \
                         #365, docs/covariate-search.md)"
                    );
                }
                refuse_device("`--exact`, whose fits read derivatives")?;
                let fit = single_level("`--exact`")?;
                // The bank's axes and subjects carry the dictionary; its draws or surfaces are
                // not read.
                let (view, prepared) = if individual {
                    let draw_bank: postre::individual::IndividualBank =
                        serde_json::from_value(document)
                            .map_err(|e| anyhow::anyhow!("read the individual bank: {e}"))?;
                    let prepared = postre::methods::prepare_individual(
                        &draw_bank,
                        &fit.model,
                        &population,
                        &request,
                        action_kind,
                        order,
                    )
                    .map_err(anyhow::Error::msg)?;
                    (draw_bank.dictionary_view(), prepared)
                } else {
                    let bank: SurfaceBank = serde_json::from_value(document)
                        .map_err(|e| anyhow::anyhow!("read the bank: {e}"))?;
                    let prepared = postre::methods::prepare(
                        &bank,
                        &fit.model,
                        &population,
                        &request,
                        action_kind,
                        order,
                        policy.num_threads,
                    )
                    .map_err(anyhow::Error::msg)?;
                    (bank, prepared)
                };
                if prepared.dictionary.groups.iter().any(|g| g.forms.len() > 1) {
                    bail!(
                        "`--exact` reads each group at one form: declare one form per candidate \
                         group"
                    );
                }
                let prepared = postre::methods::with_exact_backend(
                    prepared,
                    &package,
                    fit,
                    &population,
                    &policy,
                )
                .map_err(anyhow::Error::msg)?;
                if lasso {
                    let Some(settings) = &request.lasso else {
                        bail!("`mantra postre lasso` needs the request's `lasso` section");
                    };
                    let _phase = ctx.progress.phase("exact group LASSO");
                    let report =
                        postre::methods::lasso(&view, &prepared, settings, policy.num_threads)
                            .map_err(anyhow::Error::msg)?;
                    sink.write(ctx, &report, &policy)?;
                } else {
                    let Some(settings) = &request.stepwise else {
                        bail!("`mantra postre stepwise` needs the request's `stepwise` section");
                    };
                    let _phase = ctx.progress.phase("exact stepwise selection");
                    let report = postre::methods::stepwise(&prepared, settings, policy.num_threads)
                        .map_err(anyhow::Error::msg)?;
                    sink.write(ctx, &report, &policy)?;
                }
                return Ok(super::Exit::Success);
            }
            if individual {
                let fit = single_level("a draw bank")?;
                let draw_bank: postre::individual::IndividualBank =
                    serde_json::from_value(document)
                        .map_err(|e| anyhow::anyhow!("read the individual bank: {e}"))?;
                let inputs = BankInputs {
                    package: &package,
                    fit: fit.into(),
                    population: &population,
                    policy: &policy,
                    parent: None,
                };
                postre::individual::check_redraws(&inputs).map_err(anyhow::Error::msg)?;
                // A subject whose Pareto k ends above the threshold at any fit is redrawn at its
                // posterior there, and the method runs again on the redrawn bank, up to the
                // design's `redraw_rounds`.
                let rounds = request.bank.redraw_rounds();
                // AALASSO reads the full model's fit, which moves subjects furthest from the
                // base fit: its support is followed on each round's bank before the method runs.
                let adjusted = lasso
                    && request.lasso.as_ref().is_some_and(|l| {
                        l.weights == postre::aalasso::LassoWeights::AdaptiveAdjusted
                    });
                let follow_full = (adjusted && request.bank.follow_rounds() > 0).then(|| {
                    (
                        request.bank.follow_rounds(),
                        postre::aalasso::FULL_FIT_ITERATIONS,
                    )
                });
                let threads = policy.num_threads;
                let (report, _, _) = postre::follow::with_redraws(
                    &inputs,
                    draw_bank,
                    &fit.model,
                    &population,
                    &request,
                    action_kind,
                    order,
                    rounds,
                    follow_full,
                    |prepared, redraws| -> mantra_types::Result<_> {
                        let missing = |section: &str| {
                            mantra_types::MantraError::Validation(format!(
                                "`mantra postre {action_kind}` needs the request's `{section}` \
                                 section"
                            ))
                        };
                        if searching {
                            let search =
                                request.search.as_ref().ok_or_else(|| missing("search"))?;
                            let _phase = ctx.progress.phase("sample-based covariate search");
                            let mut report = postre::methods::search(prepared, search, threads)?;
                            report.redraws = redraws.to_vec();
                            let value = serde_json::to_value(&report).map_err(|e| {
                                mantra_types::MantraError::Serialization(e.to_string())
                            })?;
                            Ok((report.tails, value))
                        } else if lasso {
                            let settings =
                                request.lasso.as_ref().ok_or_else(|| missing("lasso"))?;
                            let _phase = ctx.progress.phase("recycled group LASSO");
                            let view = prepared
                                .individual
                                .as_ref()
                                .expect("a draw bank")
                                .dictionary_view();
                            let mut report =
                                postre::methods::lasso(&view, prepared, settings, threads)?;
                            report.redraws = redraws.to_vec();
                            let value = serde_json::to_value(&report).map_err(|e| {
                                mantra_types::MantraError::Serialization(e.to_string())
                            })?;
                            Ok((report.tails, value))
                        } else {
                            let settings = request
                                .stepwise
                                .as_ref()
                                .ok_or_else(|| missing("stepwise"))?;
                            let _phase = ctx.progress.phase("recycled stepwise selection");
                            let mut report =
                                postre::methods::stepwise(prepared, settings, threads)?;
                            report.redraws = redraws.to_vec();
                            let value = serde_json::to_value(&report).map_err(|e| {
                                mantra_types::MantraError::Serialization(e.to_string())
                            })?;
                            Ok((report.tails, value))
                        }
                    },
                )
                .map_err(anyhow::Error::msg)?;
                sink.write(ctx, &report, &policy)?;
                return Ok(super::Exit::Success);
            }
            refuse_device(SURFACE_METHOD)?;
            if searching {
                bail!(
                    "`mantra postre search` reads a draw bank (`importance_draws`): a marginal \
                     bank holds each subject's marginal term, not its individual parameters"
                );
            }
            let bank: SurfaceBank = serde_json::from_value(document)
                .map_err(|e| anyhow::anyhow!("read the bank: {e}"))?;
            let prepared = postre::methods::prepare(
                &bank,
                base.model(),
                &population,
                &request,
                action_kind,
                order,
                policy.num_threads,
            )
            .map_err(anyhow::Error::msg)?;
            if lasso {
                let Some(lasso_request) = &request.lasso else {
                    bail!("`mantra postre lasso` needs the request's `lasso` section");
                };
                let report = {
                    let _phase = ctx.progress.phase("recycled group LASSO");
                    postre::methods::lasso(&bank, &prepared, lasso_request, policy.num_threads)
                        .map_err(anyhow::Error::msg)?
                };
                sink.write(ctx, &report, &policy)?;
            } else {
                let Some(stepwise_request) = &request.stepwise else {
                    bail!("`mantra postre stepwise` needs the request's `stepwise` section");
                };
                let report = {
                    let _phase = ctx.progress.phase("recycled stepwise selection");
                    postre::methods::stepwise(&prepared, stepwise_request, policy.num_threads)
                        .map_err(anyhow::Error::msg)?
                };
                sink.write(ctx, &report, &policy)?;
            }
            Ok(super::Exit::Success)
        }
        PostreCommand::Projpred {
            runtime,
            model: source,
            events,
            fit_result,
            bank,
            request,
            output,
            bundle,
            overwrite,
        } => {
            let sink = ReportSink {
                command,
                model: source.clone(),
                events: events.clone(),
                fit_result: fit_result.clone(),
                request: request.clone(),
                bundle,
                overwrite,
                output,
            };
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: PostreRequest = read_json(&request)?;
            let Some(settings) = request.projpred.clone() else {
                bail!("`mantra postre projpred` needs the request's `projpred` section");
            };
            let (package, population) = ctx.load(&source, &events)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let policy = ctx.on_the_fits_solver(&policy, fitted.fit.execution());
            let Some(fit) = fitted.fit.single_level() else {
                bail!("mantra postre projpred reads a single-level fit");
            };
            let document: serde_json::Value = read_json(&bank)?;
            if document.get("schema_version").and_then(|v| v.as_str())
                != Some(postre::individual::POSTRE_DRAW_BANK_SCHEMA)
            {
                bail!(
                    "`mantra postre projpred` reads a draw bank (`importance_draws`): the \
                     projection is of each subject's individual parameters' law"
                );
            }
            let draw_bank: postre::individual::IndividualBank = serde_json::from_value(document)
                .map_err(|e| anyhow::anyhow!("read the individual bank: {e}"))?;
            let inputs = BankInputs {
                package: &package,
                fit: fit.into(),
                population: &population,
                policy: &policy,
                parent: None,
            };
            postre::individual::check_redraws(&inputs).map_err(anyhow::Error::msg)?;
            // The reference is a fit of the full model, which moves subjects furthest from the
            // base fit: its support is followed on each round's bank before the method runs.
            let follow_full = (request.bank.follow_rounds() > 0).then(|| {
                (
                    request.bank.follow_rounds(),
                    postre::aalasso::FULL_FIT_ITERATIONS,
                )
            });
            let threads = policy.num_threads;
            let _phase = ctx.progress.phase("projection predictive selection");
            let (report, _, _) = postre::follow::with_redraws(
                &inputs,
                draw_bank,
                &fit.model,
                &population,
                &request,
                "projpred",
                policy.execution.reduction(),
                request.bank.redraw_rounds(),
                follow_full,
                |prepared, redraws| -> mantra_types::Result<_> {
                    let mut report = postre::projpred::projpred(prepared, &settings, threads)?;
                    report.redraws = redraws.to_vec();
                    Ok((report.tails.clone(), report))
                },
            )
            .map_err(anyhow::Error::msg)?;
            sink.write(ctx, &report, &policy)?;
            Ok(super::Exit::Success)
        }
        PostreCommand::Library {
            runtime,
            model: source,
            events,
            fit_result,
            bank,
            request,
            output,
        } => {
            use postre::library_search as library;
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: PostreRequest = read_json(&request)?;
            request.validate().map_err(anyhow::Error::msg)?;
            let Some(settings) = request.library.clone() else {
                bail!("`mantra postre library` needs the request's `library` section");
            };
            let (package, population) = ctx.load(&source, &events)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let policy = ctx.on_the_fits_solver(&policy, fitted.fit.execution());
            let Some(fit) = fitted.fit.single_level() else {
                bail!("mantra postre library reads a single-level fit");
            };
            let document: serde_json::Value = read_json(&bank)?;
            if document.get("schema_version").and_then(|v| v.as_str())
                != Some(postre::individual::POSTRE_DRAW_BANK_SCHEMA)
            {
                bail!(
                    "`mantra postre library` reads a draw bank (`importance_draws`): a library \
                     term is a column of each subject's individual-parameter location"
                );
            }
            let draw_bank: postre::individual::IndividualBank = serde_json::from_value(document)
                .map_err(|e| anyhow::anyhow!("read the individual bank: {e}"))?;
            let inputs = BankInputs {
                package: &package,
                fit: fit.into(),
                population: &population,
                policy: &policy,
                parent: None,
            };
            postre::individual::check_redraws(&inputs).map_err(anyhow::Error::msg)?;
            let _phase = ctx.progress.phase("library search on the draw bank");
            let (report, _) = library::run_library_search(
                &inputs,
                draw_bank,
                &settings,
                policy.execution.reduction(),
                request.bank.redraw_rounds(),
                policy.num_threads,
            )
            .map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
            Ok(super::Exit::Success)
        }
        PostreCommand::Frem {
            runtime,
            model: source,
            events,
            fit_result,
            bank,
            request,
            output,
            bundle,
            overwrite,
        } => {
            let sink = ReportSink {
                command,
                model: source.clone(),
                events: events.clone(),
                fit_result: fit_result.clone(),
                request: request.clone(),
                bundle,
                overwrite,
                output,
            };
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: PostreRequest = read_json(&request)?;
            let Some(settings) = request.frem.clone() else {
                bail!("`mantra postre frem` needs the request's `frem` section");
            };
            let (package, population) = ctx.load(&source, &events)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let policy = ctx.on_the_fits_solver(&policy, fitted.fit.execution());
            let Some(fit) = fitted.fit.single_level() else {
                bail!("mantra postre frem reads a single-level fit");
            };
            let document: serde_json::Value = read_json(&bank)?;
            if document.get("schema_version").and_then(|v| v.as_str())
                != Some(postre::individual::POSTRE_DRAW_BANK_SCHEMA)
            {
                bail!(
                    "`mantra postre frem` reads a draw bank (`importance_draws`): the joint \
                     model is of each subject's individual parameters"
                );
            }
            let draw_bank: postre::individual::IndividualBank = serde_json::from_value(document)
                .map_err(|e| anyhow::anyhow!("read the individual bank: {e}"))?;
            let inputs = BankInputs {
                package: &package,
                fit: fit.into(),
                population: &population,
                policy: &policy,
                parent: None,
            };
            postre::individual::check_redraws(&inputs).map_err(anyhow::Error::msg)?;
            let report = {
                let _phase = ctx.progress.phase("FREM on the bank");
                postre::frem_bank::run_frem(
                    &inputs,
                    &draw_bank,
                    &settings,
                    request.bank.follow_rounds(),
                )
                .map_err(anyhow::Error::msg)?
            };
            sink.write(ctx, &report, &policy)?;
            Ok(super::Exit::Success)
        }
        PostreCommand::FullModel {
            runtime,
            model: source,
            events,
            fit_result,
            bank,
            request,
            output,
            bundle,
            overwrite,
        } => {
            let sink = ReportSink {
                command,
                model: source.clone(),
                events: events.clone(),
                fit_result: fit_result.clone(),
                request: request.clone(),
                bundle,
                overwrite,
                output,
            };
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let request: PostreRequest = read_json(&request)?;
            let Some(settings) = request.full_model.clone() else {
                bail!("`mantra postre full-model` needs the request's `full_model` section");
            };
            let (package, population) = ctx.load(&source, &events)?;
            let fitted = fitted::read_fitted_for(&package, &fit_result)?;
            let policy = ctx.on_the_fits_solver(&policy, fitted.fit.execution());
            let Some(fit) = fitted.fit.single_level() else {
                bail!("mantra postre full-model reads a single-level fit");
            };
            let document: serde_json::Value = read_json(&bank)?;
            let order = policy.execution.reduction();
            let _phase = ctx.progress.phase("the full model on the bank");
            let report = if document.get("schema_version").and_then(|v| v.as_str())
                == Some(postre::individual::POSTRE_DRAW_BANK_SCHEMA)
            {
                let draw_bank: postre::individual::IndividualBank =
                    serde_json::from_value(document)
                        .map_err(|e| anyhow::anyhow!("read the individual bank: {e}"))?;
                let inputs = BankInputs {
                    package: &package,
                    fit: fit.into(),
                    population: &population,
                    policy: &policy,
                    parent: None,
                };
                postre::individual::check_redraws(&inputs).map_err(anyhow::Error::msg)?;
                let dictionary = postre::methods::prepare_individual(
                    &draw_bank,
                    &fit.model,
                    &population,
                    &request,
                    "full-model",
                    order,
                )
                .map_err(anyhow::Error::msg)?
                .dictionary;
                let followed = postre::follow::follow_fit(
                    &inputs,
                    &draw_bank,
                    &fit.model,
                    &population,
                    &request,
                    &dictionary.full(),
                    order,
                    settings.max_iterations,
                    1,
                    request.bank.follow_rounds(),
                )
                .map_err(anyhow::Error::msg)?;
                let full_fit = followed.fit.map_err(|why| {
                    anyhow::anyhow!("the full model has no fit on the bank: {why}")
                })?;
                let prepared = postre::methods::prepare_individual(
                    &followed.bank,
                    &fit.model,
                    &population,
                    &request,
                    "full-model",
                    order,
                )
                .map_err(anyhow::Error::msg)?;
                let mut report =
                    postre::full_model::full_model(&prepared, &population, &settings, full_fit)
                        .map_err(anyhow::Error::msg)?;
                report.redraws = followed.rounds;
                report
            } else {
                refuse_device(SURFACE_METHOD)?;
                let bank: SurfaceBank = serde_json::from_value(document)
                    .map_err(|e| anyhow::anyhow!("read the bank: {e}"))?;
                let prepared = postre::methods::prepare(
                    &bank,
                    &fit.model,
                    &population,
                    &request,
                    "full-model",
                    order,
                    policy.num_threads,
                )
                .map_err(anyhow::Error::msg)?;
                let full = prepared.dictionary.full();
                let start = prepared.start(&full, None, &full);
                let full_fit = postre::methods::fit_structure(
                    prepared.objective(&full).as_ref(),
                    &start,
                    settings.max_iterations,
                    Some(&prepared),
                )
                .map_err(|why| anyhow::anyhow!("the full model has no fit on the bank: {why}"))?;
                postre::full_model::full_model(&prepared, &population, &settings, full_fit)
                    .map_err(anyhow::Error::msg)?
            };
            sink.write(ctx, &report, &policy)?;
            Ok(super::Exit::Success)
        }
        PostreCommand::Check {
            bank,
            parent,
            numerical_mode,
            output,
        } => {
            let document: serde_json::Value = read_json(&bank)?;
            if document.get("schema_version").and_then(|v| v.as_str())
                == Some(postre::individual::POSTRE_DRAW_BANK_SCHEMA)
            {
                bail!(
                    "`mantra postre check` re-derives a surface bank's checks; a draw bank \
                     (`importance_draws`) records its own in `checks` when it is built"
                );
            }
            let bank: SurfaceBank = serde_json::from_value(document)
                .map_err(|e| anyhow::anyhow!("read the bank: {e}"))?;
            let parent: Option<SurfaceBank> = parent.as_deref().map(read_json).transpose()?;
            let mut policy = model::RuntimePolicy::default();
            if numerical_mode == "relaxed" {
                policy.execution.numerical_mode = mantra_api::types::NumericalMode::Relaxed;
            }
            let report =
                postre::check_bank(&bank, parent.as_ref(), &policy).map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output.as_deref())?;
            Ok(if report.passed {
                super::Exit::Success
            } else {
                super::Exit::Failure
            })
        }
    }
}

/// The base fit of a command on a subject-surface bank: single-level or with occasion effects.
fn surface_base<'a>(
    fit: &'a mantra_api::fit::AnyFitResult,
    command: &str,
) -> Result<postre::BaseFit<'a>> {
    if let Some(fit) = fit.single_level() {
        return Ok(fit.into());
    }
    if let Some(fit) = fit.occasion() {
        return Ok(fit.into());
    }
    bail!(
        "mantra {} reads a single-level or occasion-level fit; this is a {:?} fit, whose subjects' \
         terms are not separate (docs/postre.md section 5, issue #367)",
        command.replacen('-', " ", 1),
        fit.latent_structure()
    )
}

/// Where a PostRe report goes: `--output` or stdout, and with `--bundle` a run bundle holding
/// the report under the kind its schema names, its request and the fit it read (issue #380).
/// A draw bank and the request's dictionary over it.
fn draw_bank_dictionary(
    bank: Option<&std::path::Path>,
    package: &model::ModelPackage,
    fit: &mantra_api::fit::FitResult,
    population: &mantra_api::data::SegmentedPopulation,
    request: &PostreRequest,
    command: &str,
) -> Result<(
    postre::individual::IndividualBank,
    postre::methods::Prepared,
)> {
    let draw_bank: postre::individual::IndividualBank = match bank {
        Some(bank) => {
            let document: serde_json::Value = read_json(bank)?;
            if document.get("schema_version").and_then(|v| v.as_str())
                != Some(postre::individual::POSTRE_DRAW_BANK_SCHEMA)
            {
                bail!("`mantra postre {command}` reads a draw bank (`importance_draws`)");
            }
            serde_json::from_value(document)
                .map_err(|e| anyhow::anyhow!("read the individual bank: {e}"))?
        }
        None => structure_only(package, fit, population, request)?,
    };
    let prepared = postre::methods::prepare_individual(
        &draw_bank,
        &fit.model,
        population,
        request,
        command,
        mantra_api::types::ReductionOrder::OrderedLeftFold,
    )
    .map_err(anyhow::Error::msg)?;
    Ok((draw_bank, prepared))
}

const SURFACE_METHOD: &str = "a method on a subject-surface bank, which solves no model";

/// Refuses `--device` by name for a form of a command that takes no batch of draws.
fn refuse_device(what: &str) -> Result<()> {
    if mantra_api::engine::ode_batch::is_installed() {
        bail!("`--device` takes a bank's points and a draw bank's redraws, not {what}");
    }
    Ok(())
}

/// The structure of a draw bank with no draw, from the fit and the request alone: what a command
/// given no `--bank` reads its candidate dictionary from.
fn structure_only(
    package: &model::ModelPackage,
    fit: &mantra_api::fit::FitResult,
    population: &mantra_api::data::SegmentedPopulation,
    request: &PostreRequest,
) -> Result<postre::individual::IndividualBank> {
    postre::individual::structure_only_bank(
        &BankInputs {
            package,
            fit: fit.into(),
            population,
            policy: &model::RuntimePolicy::default(),
            parent: None,
        },
        request,
    )
    .map_err(anyhow::Error::msg)
}

/// The structure a report selected on `bank`, with its coefficients where the report fitted
/// them: a `projpred` report's projection means, a `stepwise` report's fit.
fn selected_structure(
    document: &serde_json::Value,
    bank: &postre::individual::IndividualBank,
    path: &std::path::Path,
) -> Result<(Vec<usize>, Option<Vec<f64>>)> {
    if document["bank_digest"].as_str() != bank.digest.as_deref() {
        bail!("{} was made on another bank", path.display());
    }
    let numbers = |value: &serde_json::Value| -> Option<Vec<f64>> {
        value.as_array()?.iter().map(|v| v.as_f64()).collect()
    };
    let levels = |value: &serde_json::Value| -> Option<Vec<usize>> {
        Some(numbers(value)?.into_iter().map(|v| v as usize).collect())
    };
    match document["schema_version"].as_str() {
        Some(postre::projpred::POSTRE_PROJPRED_SCHEMA) => {
            let structure = levels(&document["selected"])
                .with_context(|| format!("{} selected no structure", path.display()))?;
            let means = document["projected"]
                .as_array()
                .map(|rows| rows.iter().filter_map(|row| row["mean"].as_f64()).collect());
            Ok((structure, means))
        }
        Some("mantra.postre-stepwise/v1alpha1") => {
            let structure = levels(&document["selected_structure"])
                .with_context(|| format!("{} selected no structure", path.display()))?;
            Ok((structure, numbers(&document["fit"]["coefficients"])))
        }
        other => bail!(
            "`mantra postre export --report` reads a projpred or stepwise report, not {}",
            other.unwrap_or("a document with no schema")
        ),
    }
}

struct ReportSink {
    command: &'static str,
    model: PathBuf,
    events: PathBuf,
    fit_result: PathBuf,
    request: PathBuf,
    bundle: Option<PathBuf>,
    overwrite: bool,
    output: Option<PathBuf>,
}

/// The bundle artifact kind of a PostRe or covariate-search report, by its schema.
pub(crate) fn report_kind(schema: &str) -> Option<&'static str> {
    Some(match schema {
        "mantra.postre-selection/v1alpha1" => "postre_selection_report",
        "mantra.postre-stepwise/v1alpha1" => "postre_stepwise_report",
        "mantra.postre-lasso/v1alpha1" => "postre_lasso_report",
        "mantra.covariate-search/v1alpha1" => "covariate_search_report",
        "mantra.postre-projpred/v1alpha1" => "postre_projpred_report",
        "mantra.postre-full-model/v1alpha1" => "postre_full_model_report",
        "mantra.postre-frem-bank/v1alpha1" => "postre_frem_bank_report",
        _ => return None,
    })
}

impl ReportSink {
    fn write<T: serde::Serialize>(
        &self,
        ctx: &Ctx<'_>,
        report: &T,
        policy: &model::RuntimePolicy,
    ) -> Result<()> {
        if let Some(bundle_dir) = &self.bundle {
            let document = serde_json::to_value(report)?;
            let schema = document
                .get("schema_version")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let kind = report_kind(schema).with_context(|| {
                format!("`mantra {}` has no bundle kind for {schema}", self.command)
            })?;
            let failed = document
                .get("failed_fits")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as usize;
            let status = if failed == 0 {
                bundle::RunBundleStatus::Success
            } else {
                bundle::RunBundleStatus::Partial
            };
            let stem = self.command;
            let builder = bundle::RunBundleBuilder::new(
                bundle::new_bundle_id(),
                self.command,
                status,
                ctx.frontend.environment(),
                std::fs::read(&self.model)?,
                std::fs::read(&self.events)?,
                serde_json::to_vec_pretty(policy)?,
            )
            .with_artifact(
                stem,
                format!("{stem}.json"),
                kind,
                serde_json::to_vec_pretty(report)?,
            )
            .with_artifact(
                format!("{stem}-request"),
                format!("{stem}-request.json"),
                "postre_request",
                std::fs::read(&self.request)?,
            )
            .with_artifact(
                "fit",
                "fit.json",
                bundle::FIT_ESTIMATES_KIND,
                std::fs::read(&self.fit_result)?,
            )
            .with_counts(0, failed);
            let manifest = ctx.write_bundle(builder, bundle_dir, self.overwrite)?;
            if self.output.is_none() {
                ctx.frontend
                    .stdout(&serde_json::to_string_pretty(&manifest)?);
                return Ok(());
            }
        }
        ctx.write_json(report, self.output.as_deref())
    }
}
