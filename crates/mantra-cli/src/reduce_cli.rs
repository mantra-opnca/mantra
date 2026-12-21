//! `mantra reduce` (issue #445, `docs/model-reduction.md`): model reduction by manifold
//! boundaries over a QSP protocol's experiments. `trace` follows the weakest direction of the
//! design QoIs' prediction manifold to a candidate boundary; `limit` compiles a declared limit
//! into a child package, calibrates it to the parent's anchor predictions and gates it on the
//! held-out experiments, writing the child only when it is accepted.

use super::{read_json, Ctx, RuntimePolicyArgs};
use anyhow::{Context, Result};
use clap::Subcommand;
use mantra_api::model;
use mantra_api::qsp::{self, QspProtocol};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Subcommand)]
pub enum ReduceCommand {
    /// Trace the weakest direction of the design QoIs' prediction manifold
    /// (`mantra.reduction-request/v1alpha1`): the scaled Jacobian's singular values at the
    /// package's values, then both signs of the weakest resolved direction along the geodesic of
    /// the pullback metric `J'J` to a candidate boundary, each branch's outcome named
    /// (`mantra.reduction-trace/v1alpha1`). A boundary candidate is traced again under tighter
    /// tolerances and kept only where the two agree.
    Trace {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`: design QoIs on its calibration split, validation
        /// QoIs on its validation split.
        protocol: PathBuf,
        /// The `mantra.reduction-request/v1alpha1`.
        request: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Compile a declared limit of a traced boundary (`mantra.reduction-limit/v1alpha1`) into a
    /// child package, check it, move the parent toward the limit, calibrate the child to the
    /// parent's anchor predictions on the design QoIs by `WeightedResidualCost`, and gate it on
    /// the validation QoIs (`mantra.reduction-report/v1alpha1`). The child is written only when
    /// it is accepted.
    Limit {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The parent model package the trace was made from.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1` the trace was made from.
        protocol: PathBuf,
        /// The `mantra.reduction-request/v1alpha1` the trace was made from.
        request: PathBuf,
        /// The `mantra.reduction-trace/v1alpha1`.
        trace: PathBuf,
        /// The `mantra.reduction-limit/v1alpha1`.
        limit: PathBuf,
        /// The caller's reduced package, for a `supplied` limit.
        #[arg(long)]
        reduced_package: Option<PathBuf>,
        /// Where to write the accepted child (`mantra.model-package/v1alpha5`); nothing is
        /// written for a rejected or exploratory one.
        #[arg(long)]
        child: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl ReduceCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Trace { .. } => "reduce-trace",
            Self::Limit { .. } => "reduce-limit",
        }
    }
}

fn read_bytes(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).with_context(|| format!("read {}", path.display()))
}

fn inputs(
    model: &Path,
    protocol: &Path,
    request: &Path,
    policy: &model::RuntimePolicy,
) -> Result<qsp::reduction::ReductionInputs> {
    // Threads never change a result, so the trace is the same file at every count.
    let mut policy = serde_json::to_value(policy).context("serialize runtime policy")?;
    if let Some(fields) = policy.as_object_mut() {
        fields.remove("num_threads");
    }
    Ok(qsp::reduction::ReductionInputs {
        model_sha256: qsp::compile::sha256_hex(&read_bytes(model)?),
        protocol_sha256: qsp::compile::sha256_hex(&read_bytes(protocol)?),
        request_sha256: qsp::compile::sha256_hex(&read_bytes(request)?),
        runtime_policy_sha256: qsp::compile::sha256_hex(&serde_json::to_vec_pretty(&policy)?),
    })
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    command: ReduceCommand,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<super::Exit> {
    match command {
        ReduceCommand::Trace {
            runtime,
            model: model_path,
            protocol: protocol_path,
            request: request_path,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let package = {
                let _phase = ctx.progress.phase("load");
                super::qsp_cli::load_package(ctx, &model_path)?
            };
            let protocol: QspProtocol = read_json(&protocol_path)?;
            let request: qsp::reduction::ReductionRequest = read_json(&request_path)?;
            super::qsp_cli::check_input_digests(
                request.digests.as_ref(),
                &model_path,
                &protocol_path,
                None,
            )?;
            let digests = inputs(&model_path, &protocol_path, &request_path, &policy)?;
            let traced = {
                let _phase = ctx.progress.phase("trace");
                qsp::reduction::trace(&package, &protocol, &request, digests, &policy)
                    .map_err(anyhow::Error::msg)?
            };
            let candidates = traced
                .branches
                .iter()
                .filter(|b| b.outcome == qsp::reduction::trace::BranchOutcome::BoundaryCandidate)
                .count();
            if candidates == 0 {
                ctx.frontend.warning(
                    "neither branch reached a boundary candidate: see each branch's outcome",
                );
            }
            ctx.write_json(&traced, output.as_deref())?;
        }
        ReduceCommand::Limit {
            runtime,
            model: model_path,
            protocol: protocol_path,
            request: request_path,
            trace: trace_path,
            limit: limit_path,
            reduced_package,
            child: child_path,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let package = {
                let _phase = ctx.progress.phase("load");
                super::qsp_cli::load_package(ctx, &model_path)?
            };
            let protocol: QspProtocol = read_json(&protocol_path)?;
            let request: qsp::reduction::ReductionRequest = read_json(&request_path)?;
            let trace_bytes = read_bytes(&trace_path)?;
            let traced: qsp::reduction::ReductionTrace = serde_json::from_slice(&trace_bytes)
                .with_context(|| format!("parse {}", trace_path.display()))?;
            let declaration: qsp::reduction::LimitDeclaration = read_json(&limit_path)?;
            let supplied = reduced_package
                .as_deref()
                .map(|path| super::qsp_cli::load_package(ctx, path))
                .transpose()?;
            let digests = inputs(&model_path, &protocol_path, &request_path, &policy)?;
            let outcome = {
                let _phase = ctx.progress.phase("limit");
                qsp::reduction::apply_limit(
                    &package,
                    &protocol,
                    &request,
                    &traced,
                    &qsp::compile::sha256_hex(&trace_bytes),
                    &declaration,
                    supplied.as_ref(),
                    digests,
                    &policy,
                )
                .map_err(anyhow::Error::msg)?
            };
            match &outcome.child {
                Some(child) => {
                    let bytes = serde_json::to_vec_pretty(child)?;
                    fs::write(&child_path, bytes)
                        .with_context(|| format!("write {}", child_path.display()))?;
                }
                None => ctx.frontend.warning(&format!(
                    "the child was not accepted ({:?}): nothing was written to {}",
                    outcome.report.qualification.status,
                    child_path.display()
                )),
            }
            ctx.write_json(&outcome.report, output.as_deref())?;
        }
    }
    Ok(super::Exit::Success)
}
