//! `mantra postre` (issue #318, `docs/postre.md`; maturity: research): likelihood-surface
//! covariate identification. `bank` evaluates every subject's Laplace term at design points of
//! a qualified base fit's population locations; `check` re-derives a bank's checks from its file.
//! The request, the bank and every report are separate from the model package, the binding and
//! the runtime policy.

use super::{fitted, read_json, Ctx, RuntimePolicyArgs};
use anyhow::{bail, Result};
use clap::Subcommand;
use mantra_api::model;
use mantra_api::postre::{self, BankInputs, PostreRequest, SurfaceBank};
use std::path::PathBuf;

// The bank leaf carries the runtime-policy flags; clap builds the command once per process.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
pub enum PostreCommand {
    /// Build a subject-surface bank (`mantra.postre-bank/v1alpha1`) from a qualified
    /// single-level `LaplaceContinuous` fit: every subject's Laplace negative log-likelihood at the
    /// anchor and at each design point of the request's axes (population locations the plan proves
    /// mu-referenced), with Omega, Sigma and every other parameter held at the fit. Every subject at
    /// every point is a value or a named failure; stopped-short searches and conditional-Hessian
    /// flags are recorded. With `--parent`, appends the request's augmentation to that bank.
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
            Self::Check { .. } => "postre-check",
        }
    }
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    action: PostreCommand,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<super::Exit> {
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
            let Some(fit) = fitted.fit.single_level() else {
                bail!(
                    "mantra postre bank reads a single-level fit; {} is a {:?} fit",
                    fit_result.display(),
                    fitted.fit.latent_structure()
                );
            };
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
        PostreCommand::Check {
            bank,
            parent,
            numerical_mode,
            output,
        } => {
            let bank: SurfaceBank = read_json(&bank)?;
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
