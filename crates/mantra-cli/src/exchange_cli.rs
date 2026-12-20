//! `mantra exchange` (issue #329, slice 3, `docs/exchange.md`): model exchange with the systems
//! biology formats. `sbml-import` reads the SBML Core subset into a model package and writes the
//! translation certificate beside it; `sbml-export` writes a package's `generic_ode` component as
//! SBML Level 3 Version 2 Core, with its certificate; `petab-import` reads a PEtab v2 problem into
//! a QSP calibration's four inputs; `omex-export` writes a QSP protocol's simulations as a COMBINE
//! archive with SED-ML Level 1 Version 5. Each prints its certificate on stdout.

use super::{write_json_file, Ctx};
use anyhow::{anyhow, Context, Result};
use clap::Subcommand;
use mantra_api::exchange::{
    export_omex, export_sbml, import_petab, import_sbml, OmexExportRequest, PetabImportRequest,
    SbmlExportRequest, SbmlImportRequest,
};
use mantra_api::model;
use mantra_api::qsp::{self, QspCalibrationRequest, QspMeasurements, QspProtocol};
use std::path::PathBuf;

#[derive(Debug, Subcommand)]
pub enum ExchangeCommand {
    /// Read an SBML Level 3 Version 1 or 2 Core document (or a Level 2 Version 4 one) into a
    /// `mantra.model-package/v1alpha5` package with one `generic_ode` component, its reactions
    /// declared and its derivatives written as `N v`, and a translation certificate. Every
    /// construct outside the subset is refused by name; anything lost (annotations, units UCUM
    /// cannot express) needs `--allow-lossy`. SBML has no observation model or dosing: each
    /// `--observe` symbol becomes an endpoint with an additive normal error whose SD the caller
    /// sets, and doses enter `--dose-compartment` (the first state by default).
    SbmlImport {
        /// The SBML document.
        sbml: PathBuf,
        /// Where the package is written.
        #[arg(long)]
        output: PathBuf,
        /// Where the translation certificate is written.
        #[arg(long)]
        certificate: PathBuf,
        /// A symbol observed, read as SBML math reads it, or a species' `amount(ID)` or
        /// `concentration(ID)` (repeatable; at least one).
        #[arg(long = "observe", required = true)]
        observe: Vec<String>,
        /// The UCUM time unit of SBML's time, where the model's `timeUnits` does not give one.
        #[arg(long)]
        time_unit: Option<String>,
        /// The state doses enter.
        #[arg(long)]
        dose_compartment: Option<String>,
        /// Accept a lossy translation.
        #[arg(long)]
        allow_lossy: bool,
    },
    /// Write a model package's one `generic_ode` component as an SBML Level 3 Version 2 Core
    /// document, with a translation certificate: states are species in amount, declared reactions
    /// are SBML reactions (their flux the kinetic law), otherwise each derivative is a rate rule;
    /// individual parameters are initial assignments and outputs assignment rules. Any other
    /// component kind or an expression with no MathML form here is refused by name; endpoints,
    /// dosing, random effects (read at zero), parameter domains and units with no definition are
    /// lost and need `--allow-lossy`.
    SbmlExport {
        /// The model package.
        model: PathBuf,
        /// Where the SBML document is written.
        #[arg(long)]
        output: PathBuf,
        /// Where the translation certificate is written.
        #[arg(long)]
        certificate: PathBuf,
        /// Accept a lossy translation.
        #[arg(long)]
        allow_lossy: bool,
    },
    /// Read a PEtab v2 problem (its YAML file) into the four inputs of a QSP calibration
    /// (`mantra qsp fit`): `model.json`, `protocol.json`, `measurements.json` and `request.json`,
    /// with `certificate.json`, in `--output-dir`. Its one SBML model goes through `sbml-import`
    /// with the observables written in as assignment rules; a condition's parameter targets become
    /// covariates of the protocol's conditions, its species targets declared state assignments; a
    /// period at `-inf` an equilibrated start (`auto`) with its condition the pre-condition; each
    /// noise distribution its full density; the parameter table the held set, the estimated
    /// parameters' charts and the conventional trust region's box. PEtab v1, a required
    /// extension, a later parameter change and every other construct outside the subset are
    /// refused by name; priors, labels and units (PEtab's tables carry none) need
    /// `--allow-lossy`.
    PetabImport {
        /// The PEtab v2 problem file (YAML).
        problem: PathBuf,
        /// The directory the five files are written to (created if absent).
        #[arg(long)]
        output_dir: PathBuf,
        /// The UCUM time unit of the model's time, where its `timeUnits` does not give one.
        #[arg(long)]
        time_unit: Option<String>,
        /// The scaled residual a `-inf` period's equilibrium must meet, per time unit.
        #[arg(long, default_value_t = mantra_api::exchange::petab::DEFAULT_RESIDUAL_TOLERANCE)]
        residual_tolerance: f64,
        /// The amount below which a state is read as zero in that residual.
        #[arg(long, default_value_t = mantra_api::exchange::petab::DEFAULT_ABSOLUTE_FLOOR)]
        absolute_floor: f64,
        /// The most Newton and continuation steps of an equilibration.
        #[arg(long, default_value_t = mantra_api::exchange::petab::DEFAULT_MAX_ITERATIONS)]
        max_iterations: usize,
        /// Accept a lossy translation.
        #[arg(long)]
        allow_lossy: bool,
    },
    /// Write a QSP protocol's simulations as a COMBINE archive (OMEX): the model as SBML Level 3
    /// Version 2 (as `sbml-export` writes it, each covariate a constant parameter), a SED-ML
    /// Level 1 Version 5 document, MANTRA's model and protocol, and `mantra/provenance.json`
    /// (digests, the solver stated, each report's rows). An experiment from its declared state is
    /// a uniform time course over the coarsest grid holding its output times; one from a Newton or
    /// `auto` equilibrium a steady state under its pre-condition. The algorithm is the KiSAO term
    /// of the method `--generic-ode-solver-value-only` names, with the tolerances. A dose, a reset,
    /// an `integrate` or assigned equilibration and the time course after an equilibrium are not
    /// written and need `--allow-lossy`. With `--fit`, the values are the fit's estimates.
    OmexExport {
        /// The model package: `mantra.model-package/v1alpha5` with no random effect.
        model: PathBuf,
        /// The `mantra.qsp-protocol/v1alpha1`.
        protocol: PathBuf,
        /// Where the archive is written.
        #[arg(long)]
        output: PathBuf,
        /// Where the translation certificate is written.
        #[arg(long)]
        certificate: PathBuf,
        /// A `mantra.qsp-fit-result/v1alpha1` of this model, protocol, measurements and request.
        #[arg(long, requires_all = ["measurements", "request"])]
        fit: Option<PathBuf>,
        /// The `mantra.qsp-measurements/v1alpha1` the fit read.
        #[arg(long, requires = "fit")]
        measurements: Option<PathBuf>,
        /// The `mantra.qsp-calibration-request/v1alpha1` the fit ran under.
        #[arg(long, requires = "fit")]
        request: Option<PathBuf>,
        /// Accept a lossy translation.
        #[arg(long)]
        allow_lossy: bool,
    },
}

impl ExchangeCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::SbmlImport { .. } => "exchange-sbml-import",
            Self::SbmlExport { .. } => "exchange-sbml-export",
            Self::PetabImport { .. } => "exchange-petab-import",
            Self::OmexExport { .. } => "exchange-omex-export",
        }
    }
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    command: ExchangeCommand,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<()> {
    match command {
        ExchangeCommand::OmexExport {
            model: model_path,
            protocol: protocol_path,
            output,
            certificate,
            fit,
            measurements,
            request,
            allow_lossy,
        } => {
            let mut package = super::qsp_cli::load_package(ctx, &model_path)?;
            let protocol: QspProtocol = super::read_json(&protocol_path)?;
            let mut inputs = std::collections::BTreeMap::new();
            let digest = |path: &std::path::Path| -> Result<String> {
                Ok(qsp::compile::sha256_hex(
                    &std::fs::read(path).with_context(|| format!("reading {}", path.display()))?,
                ))
            };
            inputs.insert("model".to_string(), digest(&model_path)?);
            inputs.insert("protocol".to_string(), digest(&protocol_path)?);
            if let (Some(fit_path), Some(measurements_path), Some(request_path)) =
                (fit, measurements, request)
            {
                let measurements: QspMeasurements = super::read_json(&measurements_path)?;
                let request: QspCalibrationRequest = super::read_json(&request_path)?;
                super::qsp_cli::check_digests(
                    &request,
                    &model_path,
                    &protocol_path,
                    Some(&measurements_path),
                )?;
                let fit: qsp::QspFitResult = super::read_json(&fit_path)?;
                let compiled =
                    qsp::compile(&package, &protocol, Some(&measurements), Some(&request))
                        .map_err(anyhow::Error::msg)?;
                package = qsp::profile::fitted_package(&package, &compiled, &request, &fit)
                    .map_err(anyhow::Error::msg)?;
                inputs.insert("fit".to_string(), digest(&fit_path)?);
                inputs.insert("measurements".to_string(), digest(&measurements_path)?);
                inputs.insert("request".to_string(), digest(&request_path)?);
            }
            let exported = export_omex(
                &package,
                &protocol,
                &OmexExportRequest {
                    allow_lossy,
                    solver: generic_ode_solver,
                    inputs,
                },
            )
            .map_err(|e| anyhow!("{}: {e}", protocol_path.display()))?;
            std::fs::write(&output, &exported.archive)
                .with_context(|| format!("writing {}", output.display()))?;
            ctx.progress.artifact(&output);
            write_json_file(&exported.certificate, &certificate)?;
            ctx.progress.artifact(&certificate);
            ctx.write_json(&exported.certificate, None)?;
            Ok(())
        }
        ExchangeCommand::SbmlImport {
            sbml,
            output,
            certificate,
            observe,
            time_unit,
            dose_compartment,
            allow_lossy,
        } => {
            let text = std::fs::read_to_string(&sbml)
                .with_context(|| format!("reading {}", sbml.display()))?;
            let imported = import_sbml(
                &text,
                &SbmlImportRequest {
                    observe,
                    time_unit,
                    dose_compartment,
                    allow_lossy,
                    covariates: Default::default(),
                },
            )
            .map_err(|e| anyhow!("{}: {e}", sbml.display()))?;
            // The package must load and compile before it is written.
            let package =
                mantra_api::model::load_model_package(&serde_json::to_vec(&imported.package)?)
                    .map_err(|e| anyhow!("the imported package does not load: {e}"))?
                    .package;
            package
                .compile()
                .map_err(|e| anyhow!("the imported package does not compile: {e}"))?;
            write_json_file(&imported.package, &output)?;
            ctx.progress.artifact(&output);
            let mut report = serde_json::to_value(&imported.certificate)?;
            report["sbml_level_version"] =
                serde_json::json!([imported.level_version.0, imported.level_version.1]);
            report["declared_by_import"] = serde_json::to_value(&imported.declared)?;
            write_json_file(&report, &certificate)?;
            ctx.progress.artifact(&certificate);
            ctx.write_json(&report, None)?;
            for line in &imported.declared {
                ctx.frontend
                    .warning(&format!("declared by the import: {line}"));
            }
            Ok(())
        }
        ExchangeCommand::SbmlExport {
            model,
            output,
            certificate,
            allow_lossy,
        } => {
            let bytes =
                std::fs::read(&model).with_context(|| format!("reading {}", model.display()))?;
            let package = mantra_api::model::load_model_package(&bytes)
                .map_err(|e| anyhow!("{}: {e}", model.display()))?
                .package;
            let exported = export_sbml(
                &serde_json::to_value(&package)?,
                &SbmlExportRequest {
                    allow_lossy,
                    ..Default::default()
                },
            )
            .map_err(|e| anyhow!("{}: {e}", model.display()))?;
            std::fs::write(&output, exported.document.as_bytes())
                .with_context(|| format!("writing {}", output.display()))?;
            ctx.progress.artifact(&output);
            write_json_file(&exported.certificate, &certificate)?;
            ctx.progress.artifact(&certificate);
            ctx.write_json(&exported.certificate, None)?;
            Ok(())
        }
        ExchangeCommand::PetabImport {
            problem,
            output_dir,
            time_unit,
            residual_tolerance,
            absolute_floor,
            max_iterations,
            allow_lossy,
        } => {
            let imported = import_petab(
                &problem,
                &PetabImportRequest {
                    time_unit,
                    allow_lossy,
                    residual_tolerance,
                    absolute_floor,
                    max_iterations,
                },
            )
            .map_err(|e| anyhow!("{}: {e}", problem.display()))?;
            // The four inputs must compile together before any is written.
            let package =
                mantra_api::model::load_model_package(&serde_json::to_vec(&imported.package)?)
                    .map_err(|e| anyhow!("the imported package does not load: {e}"))?
                    .package;
            mantra_api::qsp::compile(
                &package,
                &imported.protocol,
                Some(&imported.measurements),
                Some(&imported.request),
            )
            .map_err(|e| anyhow!("the imported problem does not compile: {e}"))?;
            std::fs::create_dir_all(&output_dir)
                .with_context(|| format!("creating {}", output_dir.display()))?;
            let mut report = serde_json::to_value(&imported.certificate)?;
            report["petab_format_version"] = serde_json::json!(imported.format_version);
            report["declared_by_import"] = serde_json::to_value(&imported.declared)?;
            for (name, value) in [
                ("model.json", imported.package.clone()),
                ("protocol.json", serde_json::to_value(&imported.protocol)?),
                (
                    "measurements.json",
                    serde_json::to_value(&imported.measurements)?,
                ),
                ("request.json", serde_json::to_value(&imported.request)?),
                ("certificate.json", report.clone()),
            ] {
                let path = output_dir.join(name);
                write_json_file(&value, &path)?;
                ctx.progress.artifact(&path);
            }
            ctx.write_json(&report, None)?;
            for line in &imported.declared {
                ctx.frontend
                    .warning(&format!("declared by the import: {line}"));
            }
            Ok(())
        }
    }
}
