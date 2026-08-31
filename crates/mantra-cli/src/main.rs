use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use mantra_api::{data, engine, fit, information, model};
use serde::Serialize;
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Parser)]
#[command(
    name = "mantra",
    version,
    about = "Manifold Analysis and NLME Transport Runtime Architecture"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    ValidateData {
        events: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    InspectModel {
        model: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    Simulate {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    EvaluatePopulation {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    Information {
        model: PathBuf,
        events: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    Fit {
        model: PathBuf,
        events: PathBuf,
        #[arg(long, default_value_t = 30)]
        max_iterations: usize,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    Schema {
        #[arg(long, default_value = "schemas")]
        output_dir: PathBuf,
    },
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

fn write_json<T: Serialize>(value: &T, output: Option<&Path>) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    if let Some(path) = output {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let temporary = path.with_extension("tmp");
        fs::write(&temporary, &bytes)?;
        fs::rename(temporary, path)?;
    } else {
        println!("{}", String::from_utf8(bytes)?);
    }
    Ok(())
}

fn load(
    model_path: &Path,
    events_path: &Path,
) -> Result<(model::ModelPackage, data::SegmentedPopulation)> {
    let package: model::ModelPackage = read_json(model_path)?;
    package.validate().map_err(anyhow::Error::msg)?;
    let records: Vec<data::EventRecord> = read_json(events_path)?;
    let population = data::compile_events(&records).map_err(anyhow::Error::msg)?;
    Ok((package, population))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::ValidateData { events, output } => {
            let records: Vec<data::EventRecord> = read_json(&events)?;
            let population = data::compile_events(&records).map_err(anyhow::Error::msg)?;
            write_json(&population, output.as_deref())?;
        }
        Command::InspectModel {
            model: source,
            output,
        } => {
            let package: model::ModelPackage = read_json(&source)?;
            package.validate().map_err(anyhow::Error::msg)?;
            let report = json!({"schema_version":package.schema_version,"scientific_model":package.scientific_model.id,"semantic_hash":package.semantic_hash().map_err(anyhow::Error::msg)?,"capability_requirements":package.capability_requirements});
            write_json(&report, output.as_deref())?;
        }
        Command::Simulate {
            model: source,
            events,
            output,
        } => {
            let (package, population) = load(&source, &events)?;
            let mut rows = Vec::new();
            for subject in &population.subjects {
                rows.extend(
                    engine::simulate_subject(
                        &package.scientific_model,
                        subject,
                        &vec![0.0; package.scientific_model.parameters.eta_dimension()],
                    )
                    .map_err(anyhow::Error::msg)?,
                );
            }
            write_json(&rows, output.as_deref())?;
        }
        Command::EvaluatePopulation {
            model: source,
            events,
            output,
        } => {
            let (package, population) = load(&source, &events)?;
            let result = engine::evaluate_population(
                &package.scientific_model,
                &population,
                &model::RuntimePolicy::default(),
            )
            .map_err(anyhow::Error::msg)?;
            write_json(&result, output.as_deref())?;
        }
        Command::Information {
            model: source,
            events,
            output,
        } => {
            let (package, population) = load(&source, &events)?;
            let result =
                information::expected_fim_eta_zero(&package.scientific_model, &population, 1e-5)
                    .map_err(anyhow::Error::msg)?;
            write_json(&result, output.as_deref())?;
        }
        Command::Fit {
            model: source,
            events,
            max_iterations,
            output,
        } => {
            let (package, population) = load(&source, &events)?;
            let config = fit::FitConfig {
                max_iterations,
                ..fit::FitConfig::default()
            };
            let result = fit::fit_natural_gradient(
                &package.scientific_model,
                &population,
                &model::RuntimePolicy::default(),
                &config,
            )
            .map_err(anyhow::Error::msg)?;
            write_json(&result, output.as_deref())?;
        }
        Command::Schema { output_dir } => {
            fs::create_dir_all(&output_dir)?;
            let model_schema = json!({"$schema":"https://json-schema.org/draft/2020-12/schema","$id":"mantra.model-package/v1alpha1","title":"MANTRA model package","type":"object","required":["schema_version","scientific_model"],"properties":{"schema_version":{"const":model::MODEL_PACKAGE_SCHEMA},"scientific_model":{"type":"object"},"data_bindings":{"type":"array"},"capability_requirements":{"type":"array"},"extensions":{"type":"object"}}});
            let events_schema = json!({"$schema":"https://json-schema.org/draft/2020-12/schema","$id":"mantra.events/v1alpha1","title":"MANTRA canonical event records","type":"array","items":{"type":"object","required":["subject","time","source_row","kind"]}});
            write_json(
                &model_schema,
                Some(&output_dir.join("model-package.schema.json")),
            )?;
            write_json(&events_schema, Some(&output_dir.join("events.schema.json")))?;
        }
    }
    Ok(())
}
