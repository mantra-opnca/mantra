//! `mantra exchange` (issue #329, slice 3, `docs/exchange.md`): model exchange with the systems
//! biology formats. `sbml-import` reads the SBML Core subset into a model package and writes the
//! translation certificate beside it; `sbml-export` writes a package's `generic_ode` component as
//! SBML Level 3 Version 2 Core, with its certificate. Each prints its certificate on stdout.

use super::{write_json_file, Ctx};
use anyhow::{anyhow, Context, Result};
use clap::Subcommand;
use mantra_api::exchange::{export_sbml, import_sbml, SbmlExportRequest, SbmlImportRequest};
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
        model: PathBuf,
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
}

impl ExchangeCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::SbmlImport { .. } => "exchange-sbml-import",
            Self::SbmlExport { .. } => "exchange-sbml-export",
        }
    }
}

pub(crate) fn run(ctx: &Ctx<'_>, command: ExchangeCommand) -> Result<()> {
    match command {
        ExchangeCommand::SbmlImport {
            model,
            output,
            certificate,
            observe,
            time_unit,
            dose_compartment,
            allow_lossy,
        } => {
            let text = std::fs::read_to_string(&model)
                .with_context(|| format!("reading {}", model.display()))?;
            let imported = import_sbml(
                &text,
                &SbmlImportRequest {
                    observe,
                    time_unit,
                    dose_compartment,
                    allow_lossy,
                },
            )
            .map_err(|e| anyhow!("{}: {e}", model.display()))?;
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
                &SbmlExportRequest { allow_lossy },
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
    }
}
