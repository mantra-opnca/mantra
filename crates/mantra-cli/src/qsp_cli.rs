//! `mantra qsp` (issue #329, `docs/qsp.md`): deterministic mechanistic calibration across a
//! protocol's experiments. `compile` writes the event document and compilation report the other
//! leaves read through.

use super::{read_json, Ctx, RuntimePolicyArgs};
use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use mantra_api::model;
use mantra_api::qsp::{self, QspCalibrationRequest, QspMeasurements, QspProtocol};
use std::fs;
use std::path::{Path, PathBuf};

/// The files every leaf reads.
#[derive(Debug, Args)]
pub struct Inputs {
    /// The model package: `mantra.model-package/v1alpha5` with no random effect.
    model: PathBuf,
    /// The `mantra.qsp-protocol/v1alpha1`: conditions, experiments, interventions.
    protocol: PathBuf,
    /// The `mantra.qsp-measurements/v1alpha1` taken under the protocol.
    #[arg(long)]
    measurements: Option<PathBuf>,
    /// The `mantra.qsp-calibration-request/v1alpha1`.
    #[arg(long)]
    request: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
pub enum QspCommand {
    /// Compile the model, protocol, measurements and request into one event document, one
    /// subject per experiment and replicate (`events.json`), and the compilation report
    /// (`compilation.json`, `mantra.qsp-compilation/v1alpha1`): every subject, every record's
    /// origin, the conditions and the digests. Every refusal is by name.
    Compile {
        #[command(flatten)]
        inputs: Inputs,
        /// The directory to write `events.json` and `compilation.json` to.
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Each experiment's requested endpoints at its declared output times under the package's
    /// values (`mantra.qsp-trajectories/v1alpha1`), residual-free: nothing is drawn. Both splits
    /// are simulated and labelled; an experiment that fails keeps its place with its failure.
    Simulate {
        #[command(flatten)]
        runtime: RuntimePolicyArgs,
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// Add this many evenly spaced times, from each experiment's state start to its last
        /// declared output time, to every requested output.
        #[arg(long)]
        grid: Option<usize>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

impl QspCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Compile { .. } => "qsp-compile",
            Self::Simulate { .. } => "qsp-simulate",
        }
    }
}

/// The parsed inputs.
pub(crate) struct Loaded {
    pub package: model::ModelPackage,
    pub protocol: QspProtocol,
    pub measurements: Option<QspMeasurements>,
    pub request: Option<QspCalibrationRequest>,
}

fn read_bytes(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).with_context(|| format!("read {}", path.display()))
}

fn load(ctx: &Ctx<'_>, inputs: &Inputs) -> Result<Loaded> {
    let _phase = ctx.progress.phase("load");
    let model_bytes = read_bytes(&inputs.model)?;
    let package = model::load_model_package(&model_bytes)
        .map_err(anyhow::Error::msg)?
        .package;
    ctx.refuse_unsupported_frem(&package.scientific_model)?;
    ctx.refuse_unsupported_model_events(&package.scientific_model)?;
    let protocol: QspProtocol = read_json(&inputs.protocol)?;
    let measurements: Option<QspMeasurements> =
        inputs.measurements.as_deref().map(read_json).transpose()?;
    let request: Option<QspCalibrationRequest> =
        inputs.request.as_deref().map(read_json).transpose()?;
    if let Some(digests) = request.as_ref().and_then(|r| r.digests.as_ref()) {
        let check = |declared: &Option<String>, path: Option<&Path>, what: &str| -> Result<()> {
            if let (Some(declared), Some(path)) = (declared, path) {
                let actual = qsp::compile::sha256_hex(&read_bytes(path)?);
                if *declared != actual {
                    anyhow::bail!(
                        "the request was written for a {what} with SHA-256 {declared}, but {} \
                         has {actual}",
                        path.display()
                    );
                }
            }
            Ok(())
        };
        check(&digests.model, Some(&inputs.model), "model")?;
        check(&digests.protocol, Some(&inputs.protocol), "protocol")?;
        check(
            &digests.measurements,
            inputs.measurements.as_deref(),
            "measurement set",
        )?;
    }
    Ok(Loaded {
        package,
        protocol,
        measurements,
        request,
    })
}

pub(crate) fn compile(ctx: &Ctx<'_>, inputs: &Inputs) -> Result<(Loaded, qsp::Compiled)> {
    let loaded = load(ctx, inputs)?;
    let compiled = {
        let _phase = ctx.progress.phase("compile");
        qsp::compile(
            &loaded.package,
            &loaded.protocol,
            loaded.measurements.as_ref(),
            loaded.request.as_ref(),
        )
        .map_err(anyhow::Error::msg)?
    };
    ctx.warn_compilation_notices(&compiled.plan);
    Ok((loaded, compiled))
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    action: QspCommand,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<super::Exit> {
    match action {
        QspCommand::Simulate {
            runtime,
            model: model_path,
            protocol,
            grid,
            output,
        } => {
            let policy = runtime.policy(
                generic_ode_solver,
                model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
            )?;
            let package = {
                let _phase = ctx.progress.phase("load");
                let package = model::load_model_package(&read_bytes(&model_path)?)
                    .map_err(anyhow::Error::msg)?
                    .package;
                ctx.refuse_unsupported_frem(&package.scientific_model)?;
                ctx.refuse_unsupported_model_events(&package.scientific_model)?;
                package
            };
            let protocol: QspProtocol = read_json(&protocol)?;
            let trajectories = {
                let _phase = ctx.progress.phase("simulate");
                qsp::trajectories::simulate(&package, &protocol, grid, &policy)
                    .map_err(anyhow::Error::msg)?
            };
            ctx.write_json(&trajectories, output.as_deref())?;
        }
        QspCommand::Compile { inputs, out_dir } => {
            let (_, compiled) = compile(ctx, &inputs)?;
            fs::create_dir_all(&out_dir)
                .with_context(|| format!("create {}", out_dir.display()))?;
            ctx.write_json(&compiled.events, Some(&out_dir.join("events.json")))?;
            ctx.write_json(&compiled.report, Some(&out_dir.join("compilation.json")))?;
        }
    }
    Ok(super::Exit::Success)
}
