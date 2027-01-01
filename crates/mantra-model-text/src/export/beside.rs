//! An analysis as one document: a package with what a fit was given beside it.
//!
//! The sections are held to what they were written from: the document is read back, built, and its
//! requests and settings compared, so a request a document cannot say is refused by path.

use mantra_model::held::{HeldParameterRequest, HeldTarget};
use serde_json::Map;

use super::*;
use crate::analysis::analyze;
use crate::builds::{BuildRefusal, Host, BASE};
use crate::settings::{row, Override, Setting};
use crate::vocabulary::Accessory;

/// What stood beside a package in one fit.
#[derive(Debug, Clone, Default)]
pub struct FitInputs {
    pub held: Option<HeldParameterRequest>,
    /// A `mantra.population-prior` document.
    pub prior: Option<Value>,
    /// The events, by their path from the document.
    pub events: Option<String>,
    /// Each flag with the values it was given, a file by its path from the document.
    pub settings: Vec<Override>,
}

/// Writes `package` with `inputs` as the sections of its unnamed requests, which the build `base`
/// takes.
pub fn export_analysis(
    package: &ModelPackage,
    inputs: &FitInputs,
    host: &dyn Host,
) -> Result<String, ExportError> {
    let model = serde_json::to_value(&package.scientific_model)
        .map_err(|e| refuse("scientific_model", e.to_string()))?;
    let mut writer = Writer {
        names: names_of(&model),
        out: export(package)?,
        groups: String::new(),
        readable: true,
    };
    let held = inputs.held.as_ref().filter(|r| !r.held.is_empty());
    if let Some(request) = held {
        writer.held(package, request);
    }
    if let Some(prior) = &inputs.prior {
        writer.prior(prior)?;
    }
    if let Some(events) = &inputs.events {
        writer.heading(Heading::Accessory(Accessory::Data), "");
        writer.row("Events", &json!(events).to_string());
    }
    writer.settings(&inputs.settings)?;
    let text = crate::format::format(&writer.out).text;

    let analysis = analyze(&text, 1);
    let said = |d: &crate::Diagnostic| format!("its text does not read back: {}", d.message);
    if let Some(error) = analysis
        .diagnostics
        .iter()
        .find(|d| d.severity == Severity::Error)
    {
        return Err(refuse("document", said(error)));
    }
    let built = analysis.build(Some(BASE), host).map_err(|refusal| {
        let message = match refusal {
            BuildRefusal::Selection(message) => message,
            BuildRefusal::Findings(found) => found.first().map(said).unwrap_or_default(),
        };
        refuse("document", message)
    })?;
    if built.held.as_ref() != held {
        return Err(refuse(
            "held_parameters",
            "its rows read back as other holds",
        ));
    }
    if let Some(prior) = &inputs.prior {
        let original = host
            .prior(&built.package, held, prior)
            .map_err(|e| refuse("population_prior", e))?;
        let again = built.prior.unwrap_or_default();
        if let Some(path) = difference(&original, &again, "population_prior") {
            return Err(refuse(path, "its rows read back as something else"));
        }
    }
    if built.data != inputs.events {
        return Err(refuse("events", "its row reads back as another file"));
    }
    let mut again: Vec<Override> = Vec::new();
    for value in &built.settings.values {
        again.push(Override {
            flag: value.flag.into(),
            values: value.arguments.clone(),
        });
    }
    for given in &inputs.settings {
        if !again.contains(given) {
            let message = "its row reads back as another value";
            return Err(refuse(format!("settings.{}", given.flag), message));
        }
    }
    if again.len() != inputs.settings.len() {
        return Err(refuse("settings", "the document says settings of its own"));
    }
    Ok(text)
}

/// Whether a row, by its key, begins a factor of a prior.
fn begins(line: &forms::Line) -> bool {
    let key = normal(&line.key);
    key.starts_with("group ")
        || crate::assemble::FACTOR_BEGINS
            .iter()
            .any(|first| *first == key)
}

/// A factor by the fields of the prior's rows, the reverse of what the reader makes of them.
fn flat(factor: &Value) -> Option<Value> {
    let mut out = factor.as_object()?.clone();
    let take = |map: &mut Map<String, Value>, key: &str| map.remove(key);
    let mut law = take(&mut out, "kind")?;
    if law == "scalar" {
        let Value::Object(mut family) = take(&mut out, "family")? else {
            return None;
        };
        law = take(&mut family, "kind")?;
        if let Some(Value::Object(dispersion)) = take(&mut family, "dispersion") {
            for (which, value) in dispersion {
                match which.as_str() {
                    "historical_se" => {
                        out.insert(which, value["value"].clone());
                    }
                    "interval" => out.extend(value.as_object()?.clone()),
                    _ => {
                        out.insert(which, value);
                    }
                }
            }
        }
        if let Some(mean) = take(&mut family, "mean") {
            out.insert("mean".into(), json!([mean]));
        }
        if let Some(nu) = take(&mut family, "nu") {
            out.insert("degrees_of_freedom".into(), nu);
        }
        out.extend(family);
    } else if law == "inverse_wishart" {
        let input = take(&mut out, "input")?;
        let (row, matrix) = match input["convention"].as_str()? {
            "mode" => ("mode", &input["matrix"]),
            _ => ("omega_prior", &input["omega_p"]),
        };
        out.insert(row.into(), matrix.clone());
        out.insert("degrees_of_freedom".into(), input["df"].clone());
    }
    out.insert("distribution".into(), law);
    Some(out.into())
}

impl Writer {
    fn held(&mut self, package: &ModelPackage, request: &HeldParameterRequest) {
        self.heading(Heading::Accessory(Accessory::HeldParameters), "");
        for target in &request.held {
            let (key, ids) = match target {
                HeldTarget::Parameter { id } => ("Parameter", vec![id]),
                HeldTarget::RandomEffectGroup { block, effects } => {
                    let blocks = &package.scientific_model.random_effects;
                    let whole = blocks
                        .iter()
                        .any(|b| b.id == *block && b.effects == *effects);
                    match effects.as_slice() {
                        [one] => ("Variance", vec![one]),
                        _ if whole => ("Block", vec![block]),
                        some => ("Effects", some.iter().collect()),
                    }
                }
                HeldTarget::CovarianceCell { effects, .. } => {
                    ("Covariance", effects.iter().collect())
                }
                HeldTarget::CorrelationCell { effects, .. } => {
                    ("Correlation", effects.iter().collect())
                }
            };
            let ids: Vec<String> = ids.iter().map(|id| quoted(&id.0)).collect();
            self.row(key, &ids.join(", "));
        }
    }

    fn prior(&mut self, prior: &Value) -> Result<(), ExportError> {
        let heading = Heading::Accessory(Accessory::PopulationPrior);
        let table = spellings::table(heading.words());
        self.heading(heading, "");
        let mut record = prior.as_object().cloned().unwrap_or_default();
        record.remove("schema_version");
        let factors = record.remove("factors").unwrap_or_default();
        let mut write = |value: &Value, path: &str| {
            let (mut lines, left) = forms::write_rows(table, value, &self.names);
            if let Some(field) = left.first() {
                let message = "the language has no row for this field of a prior";
                return Err(refuse(format!("{path}.{field}"), message));
            }
            lines.sort_by_key(|line| !begins(line));
            for line in lines {
                let value = line.value.unwrap_or_default();
                self.out.push_str(&format!("    {} = {value}\n", line.key));
            }
            Ok(())
        };
        if !record.is_empty() {
            write(&record.into(), "population_prior")?;
        }
        for (i, factor) in factors.as_array().into_iter().flatten().enumerate() {
            let path = format!("population_prior.factors[{i}]");
            let flat = flat(factor).ok_or_else(|| refuse(&path, "this is no factor of a prior"))?;
            write(&flat, &path)?;
        }
        Ok(())
    }

    fn settings(&mut self, given: &[Override]) -> Result<(), ExportError> {
        if !given.is_empty() {
            self.heading(Heading::Accessory(Accessory::FitSettings), "");
        }
        for one in given {
            let setting = Setting::of_flag(&one.flag).ok_or_else(|| {
                let message = "the language has no row for this flag";
                refuse(format!("settings.{}", one.flag), message)
            })?;
            for value in &one.values {
                let row = row(setting, value, str::to_string);
                self.out.push_str(&format!("    {row}\n"));
            }
        }
        Ok(())
    }
}
