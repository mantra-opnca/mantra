//! `.mantra` documents that are figures (issue #516, `docs/model-text.md` "Figures"): the files and
//! fits they read, and the commands that take them. The language is `mantra-model-text`'s; what a
//! figure may be is `mantra-plot-spec`'s.

use super::dsl_cli::{deliver, exit, refuse_input, source_name, CheckFormat};
use super::plot_cli::{diagnostics_of, read_source, verified_manifest};
use super::{Ctx, Exit};
use anyhow::{anyhow, bail, Context, Result};
use mantra_api::bundle::FIT_ESTIMATES_KIND;
use mantra_api::fit::group_lasso::refuse_penalized_record;
use mantra_api::fit::AnyFitResult;
use mantra_api::plot::{canonical_digest, Figure, Provenance, SourceRef};
use mantra_api::plot_render::SUPPORTED_CAPABILITIES;
use mantra_model_text::{
    analyze_plot, BoundInput, CellKind, Cells, CheckReport, Diagnostic, PlotAnalysis, PlotHost,
    ReportRows, ReportTable, Severity,
};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The fits a command was given, by the names a figure's document has for them.
pub(super) type Inputs = BTreeMap<String, PathBuf>;

/// Reads `NAME=RUN` arguments.
pub(super) fn inputs(given: &[String]) -> Result<Inputs> {
    let mut out = Inputs::new();
    for argument in given {
        let Some((name, run)) = argument
            .split_once('=')
            .filter(|(n, r)| !n.trim().is_empty() && !r.trim().is_empty())
        else {
            bail!("`--input {argument}` is not NAME=RUN, an input of the figure and a run bundle");
        };
        if out.insert(name.trim().into(), run.into()).is_some() {
            bail!("`--input {name}` is given twice");
        }
    }
    Ok(out)
}

/// A verified fit.
pub(super) struct Fit {
    pub bound: BoundInput,
    pub estimates: AnyFitResult,
    source: SourceRef,
}

/// What a figure's document reads: files beside it, and the fits given for its inputs.
pub(super) struct PlotFiles<'a> {
    /// Where the document's own paths begin.
    directory: PathBuf,
    inputs: &'a Inputs,
    /// Each fit is verified once.
    read: RefCell<BTreeMap<String, std::rc::Rc<Result<Fit, String>>>>,
}

impl<'a> PlotFiles<'a> {
    pub fn new(file: &Path, inputs: &'a Inputs) -> Self {
        Self {
            directory: file.parent().map(Path::to_path_buf).unwrap_or_default(),
            inputs,
            read: RefCell::default(),
        }
    }

    fn fit(&self, input: &str) -> Option<std::rc::Rc<Result<Fit, String>>> {
        let path = self.inputs.get(input)?;
        if let Some(read) = self.read.borrow().get(input) {
            return Some(read.clone());
        }
        let fit = std::rc::Rc::new(read_fit(path).map_err(|e| format!("{e:#}")));
        self.read.borrow_mut().insert(input.into(), fit.clone());
        Some(fit)
    }

    /// The diagnostics report of a fit, or why it has none.
    fn diagnostics(&self, input: &str, table: &ReportTable) -> Result<ReportRows> {
        let (report, source) = diagnostics_of(&self.inputs[input])?;
        let unavailable = report.unavailable_sections.iter();
        let mut notes: Vec<String> = Vec::new();
        for section in unavailable.filter(|s| s.section.name() == table.rows) {
            let mut said = format!("{} is unavailable: {}", table.rows, section.reason);
            if let Some(endpoint) = &section.endpoint {
                said = format!("{}: {said}", endpoint.0);
            }
            notes.push(said);
        }
        let rows = match table.rows {
            _ if !report.eta_level_diagnostics_computed => {
                bail!(
                    "the report is an older one that did not compute its {}",
                    table.rows
                )
            }
            "eta_shrinkage" => serde_json::to_value(&report.eta_shrinkage)?,
            "residuals" => {
                notes.extend(report.unavailable_residuals.iter().map(|u| {
                    let (residual, n, reason) = (&u.residual, u.affected_records, &u.reason);
                    format!("{residual} is unavailable for {n} records: {reason}")
                }));
                serde_json::to_value(&report.residuals)?
            }
            other => bail!("no reader of `{other}` in a diagnostics report"),
        };
        if let Some(failed) = &report.evaluation_failures {
            notes.push(format!(
                "{} of {} subjects could not be evaluated and are not shown",
                failed.failed_subjects, failed.total_subjects
            ));
        }
        rows_of(table, &rows, source.reference, notes)
    }
}

impl PlotHost for PlotFiles<'_> {
    fn file(&self, path: &str) -> Result<Vec<u8>, String> {
        let file = self.directory.join(path);
        std::fs::read(&file).map_err(|e| format!("{} cannot be read: {e}", file.display()))
    }

    fn input(&self, input: &str) -> Option<Result<BoundInput, String>> {
        let fit = self.fit(input)?;
        Some(
            fit.as_ref()
                .as_ref()
                .map(|f| f.bound.clone())
                .map_err(Clone::clone),
        )
    }

    fn rows(&self, input: &str, table: &ReportTable) -> Result<ReportRows, String> {
        let fit = self.fit(input).ok_or("no fit is given")?;
        let fit = fit.as_ref().as_ref().map_err(Clone::clone)?;
        let rows = match table.report {
            "diagnostics" => self.diagnostics(input, table),
            "estimates" => estimates(fit, table),
            other => Err(anyhow!("no reader of `{other}`")),
        };
        rows.map_err(|e| format!("{e:#}"))
    }
}

/// The fit of a verified run bundle, and what a figure says of it.
pub(super) fn read_fit(path: &Path) -> Result<Fit> {
    if !path.is_dir() {
        bail!("{} is not a run bundle, a directory", path.display());
    }
    let manifest = verified_manifest(path)?;
    let source = read_source(path, &[FIT_ESTIMATES_KIND], "fit result")?;
    let estimates = AnyFitResult::from_json(&source.bytes).map_err(anyhow::Error::msg)?;
    let mut notes = Vec::new();
    if !estimates.converged() {
        notes.push(format!(
            "The fit {} did not converge: what is shown is where it stopped.",
            manifest.bundle_id
        ));
    }
    Ok(Fit {
        bound: BoundInput {
            provenance: Provenance {
                model_id: Some(estimates.model().id.0.clone()),
                // Of the model that was fitted; the one in the result has the estimates in it.
                model_semantic_hash: Some(manifest.model.semantic_hash.clone()),
                bundle_id: Some(manifest.bundle_id.clone()),
                run_id: Some(manifest.bundle_id.clone()),
                objective: Some(estimates.objective_name()),
                ..Provenance::default()
            },
            notes,
        },
        estimates,
        source: source.reference,
    })
}

/// The population parameters of the fitted model.
fn estimates(fit: &Fit, table: &ReportTable) -> Result<ReportRows> {
    refuse_penalized_record(
        fit.estimates.group_lasso(),
        "a figure of parameter estimates",
    )
    .map_err(anyhow::Error::msg)?;
    let parameters = fit.estimates.model().parameters.iter();
    let rows = parameters
        .map(|p| {
            Ok(json!({
                "id": p.id,
                "role": serde_json::to_value(p.role)?,
                "unit": p.unit.symbol,
                "estimate": p.value,
            }))
        })
        .collect::<Result<Vec<Value>>>()?;
    rows_of(table, &Value::Array(rows), fit.source.clone(), Vec::new())
}

/// The cells of a report's rows, each value as the report has it.
fn rows_of(
    table: &ReportTable,
    rows: &Value,
    source: SourceRef,
    notes: Vec<String>,
) -> Result<ReportRows> {
    let rows = rows.as_array().map(Vec::as_slice).unwrap_or_default();
    if rows.is_empty() {
        let why = match notes.is_empty() {
            true => String::new(),
            false => format!(": {}", notes.join("; ")),
        };
        bail!("the fit's report has none{why}");
    }
    let wrong = |name: &str| anyhow!("`{name}` is not what the report is said to hold");
    let columns = table.columns.iter().map(|(name, kind)| {
        let cells = rows
            .iter()
            .map(|row| row.get(*name).filter(|v| !v.is_null()));
        let cells = match kind {
            CellKind::Number => Cells::Number(
                cells
                    .map(|v| v.map(|v| v.as_f64().ok_or_else(|| wrong(name))).transpose())
                    .collect::<Result<_>>()?,
            ),
            CellKind::Text => Cells::Text(
                cells
                    .map(|v| {
                        let text = v.map(|v| v.as_str().map(String::from));
                        text.map(|t| t.ok_or_else(|| wrong(name))).transpose()
                    })
                    .collect::<Result<_>>()?,
            ),
        };
        Ok((name.to_string(), cells))
    });
    Ok(ReportRows {
        columns: columns.collect::<Result<_>>()?,
        source,
        notes,
    })
}

/// Refuses a fit given for what the figure does not read.
fn refuse_unread(name: &str, analysis: &PlotAnalysis, inputs: &Inputs) -> Result<()> {
    for input in inputs.keys() {
        if !analysis.inputs.contains(input) {
            let has = match analysis.inputs.as_slice() {
                [] => "it reads no fit".into(),
                all => format!("its inputs are {}", all.join(", ")),
            };
            bail!("{name} has no input `{input}`; {has}");
        }
    }
    Ok(())
}

/// `mantra dsl check` of a figure.
pub(super) fn check(
    ctx: &Ctx<'_>,
    file: &Path,
    text: &str,
    format: CheckFormat,
    inputs: &Inputs,
) -> Result<Exit> {
    let name = source_name(file);
    let analysis = analyze_plot(text, 1, &PlotFiles::new(file, inputs));
    refuse_unread(&name, &analysis, inputs)?;
    let report = CheckReport::of_plot(&name, text, &analysis);
    ctx.frontend.stdout(&match format {
        CheckFormat::Human => report.text(),
        CheckFormat::Json => serde_json::to_string_pretty(&report)?,
    });
    Ok(exit(report.is_good()))
}

/// A figure made of a document, or what is wrong with it.
pub(super) fn figure(
    file: &Path,
    text: &str,
    inputs: &Inputs,
) -> Result<Result<(Figure, PlotAnalysis), Vec<Diagnostic>>> {
    let name = source_name(file);
    let analysis = analyze_plot(text, 1, &PlotFiles::new(file, inputs));
    refuse_unread(&name, &analysis, inputs)?;
    if analysis.has_errors() {
        return Ok(Err(analysis.diagnostics));
    }
    let Some(figure) = analysis.figure.clone() else {
        let missing = analysis.inputs.iter().filter(|i| !inputs.contains_key(*i));
        let missing: Vec<String> = missing.map(|i| format!("--input {i}=RUN")).collect();
        bail!(
            "{name} reads a fit, and its values are needed here: give {}, the bundle of `mantra \
             fit --bundle RUN`",
            missing.join(" ")
        );
    };
    let problems = figure.problems(SUPPORTED_CAPABILITIES);
    if let Some(problem) = problems.first() {
        bail!("{name}: {problem}");
    }
    Ok(Ok((figure, analysis)))
}

/// `mantra dsl build` of a figure: one file with every value in it.
pub(super) fn build(
    ctx: &Ctx<'_>,
    file: &Path,
    text: &str,
    inputs: &Inputs,
    output: Option<&Path>,
    overwrite: bool,
) -> Result<Exit> {
    let name = source_name(file);
    let (figure, analysis) = match figure(file, text, inputs)? {
        Ok(made) => made,
        Err(found) => {
            for diagnostic in &found {
                ctx.frontend.note(&diagnostic.render(&name, text));
            }
            ctx.frontend.note(&format!("{name}: nothing was built"));
            return Ok(Exit::Failure);
        }
    };
    let found = analysis.diagnostics.iter();
    for warning in found.filter(|d| d.severity == Severity::Warning) {
        ctx.frontend.note(&warning.render(&name, text));
    }
    for read in &analysis.files {
        let read = file.parent().unwrap_or(Path::new("")).join(read);
        output.map_or(Ok(()), |output| refuse_input(output, &read))?;
    }
    let layers = figure.layers.len();
    ctx.frontend.note(&format!(
        "built the figure `{}`: {layers} layer{}, digest {}",
        figure.title,
        if layers == 1 { "" } else { "s" },
        canonical_digest(&figure)
    ));
    let written = super::dsl_build::json_text(&figure).context("write the figure")?;
    deliver(ctx, file, &written, output, overwrite)
}

/// Refuses flags of a model on a figure.
pub(super) fn refuse_model_flags(file: &Path, flags: &[(&str, bool)]) -> Result<()> {
    let given = flags.iter().filter(|(_, given)| *given);
    let given: Vec<String> = given.map(|(flag, _)| format!("`{flag}`")).collect();
    if given.is_empty() {
        return Ok(());
    }
    let name = source_name(file);
    bail!(
        "{name} is a figure, and {} {} of a model. `mantra dsl build {name} --output FIGURE.json` \
         writes it, and `mantra plot render FIGURE.json` draws it",
        given.join(", "),
        if given.len() == 1 { "is" } else { "are" }
    )
}

/// Refuses a command that has no meaning for a figure.
pub(super) fn refuse_command(file: &Path, what: &str) -> anyhow::Error {
    let name = source_name(file);
    anyhow!(
        "{name} is a figure, {what}. `mantra dsl build {name} --output FIGURE.json` writes it, and \
         `mantra plot render FIGURE.json` draws it"
    )
}
