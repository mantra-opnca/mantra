//! Predictive-check summaries opened on their own: a VPC of any kind (`mantra vpc`) and an NCA
//! check (`mantra nca-check`). Each is read by its own type and drawn by the builder
//! `mantra plot vpc|nca-check` calls, with that command's defaults; the workspace computes
//! none of it. What the document counts (replicates, strata, records left out and why,
//! profiles with no simulated counterpart) is read from its own fields, every denominator kept.

use mantra_api::plot::{self, Figure, GroupLayout};
use mantra_api::predictive_check::{
    categorical, derived, event_process, nca, state_occupancy, survival, vpc,
};

/// One check's document: its kind in words, the figures its builder draws, each under the name
/// `check NAME` shows it by, and what the document says of itself.
#[derive(Debug)]
pub struct CheckDocument {
    pub kind: String,
    /// The catalog's key and role, where the document is read as a registered contract with
    /// no reader of its own here: its page is then its own fields, by their names.
    pub contract: Option<(String, String)>,
    pub schema: String,
    /// A figure, or the builder's refusal in its own words.
    pub figures: Vec<(String, Result<Figure, String>)>,
    /// The figure shown first: the command's own default.
    pub default: usize,
    pub value: serde_json::Value,
}

/// The schema ids this module reads.
pub fn reads(schema: &str) -> bool {
    [
        vpc::VPC_SUMMARY_SCHEMA,
        categorical::CATEGORICAL_VPC_SUMMARY_SCHEMA,
        state_occupancy::STATE_OCCUPANCY_VPC_SUMMARY_SCHEMA,
        survival::SURVIVAL_VPC_SUMMARY_SCHEMA,
        event_process::EVENT_PROCESS_VPC_SUMMARY_SCHEMA,
        nca::NCA_SUMMARY_SCHEMA,
    ]
    .contains(&schema)
        || derived::is_summary_schema(schema)
}

/// One of a check's figures by its name, or the builder's reason for not drawing it.
pub type NamedFigure = (String, Result<Figure, String>);

/// Reads a summary of `schema` (one `reads` accepts).
pub fn read(schema: &str, value: serde_json::Value) -> Result<CheckDocument, String> {
    let layout = GroupLayout::Panels;
    let typed = |what: &str, e: serde_json::Error| format!("{what}: {e}");
    let (kind, figures, default): (&'static str, Vec<NamedFigure>, usize) = if schema
        == vpc::VPC_SUMMARY_SCHEMA
    {
        let summary: vpc::VpcSummary =
            serde_json::from_value(value.clone()).map_err(|e| typed("VPC summary", e))?;
        let options = plot::vpc::VpcFigure {
            x_unit: summary.time_unit.clone(),
            y_unit: None,
            points: false,
            layout,
            y_transform: plot::Transform::Linear,
        };
        let mut figures = vec![(
            "percentiles".to_string(),
            Ok(plot::vpc::vpc_figure(&summary, &options)),
        )];
        // A check with nothing censored has no censored fraction, and no entry for one.
        if let Some(figure) = plot::vpc::censored_fraction_figure(&summary, &options) {
            figures.push(("censored-fraction".to_string(), Ok(figure)));
        }
        ("VPC summary", figures, 0)
    } else if schema == categorical::CATEGORICAL_VPC_SUMMARY_SCHEMA {
        let summary: categorical::CategoricalVpcSummary = serde_json::from_value(value.clone())
            .map_err(|e| typed("categorical VPC summary", e))?;
        (
            "categorical VPC summary",
            vec![(
                "proportions".to_string(),
                Ok(plot::vpc_discrete::categorical_figure(&summary, layout)),
            )],
            0,
        )
    } else if schema == state_occupancy::STATE_OCCUPANCY_VPC_SUMMARY_SCHEMA {
        let summary: state_occupancy::StateOccupancyVpcSummary =
            serde_json::from_value(value.clone())
                .map_err(|e| typed("state-occupancy VPC summary", e))?;
        (
            "state-occupancy VPC summary",
            vec![(
                "occupancy".to_string(),
                Ok(plot::vpc_discrete::state_occupancy_figure(&summary, layout)),
            )],
            0,
        )
    } else if schema == survival::SURVIVAL_VPC_SUMMARY_SCHEMA {
        let summary: survival::SurvivalVpcSummary = serde_json::from_value(value.clone())
            .map_err(|e| typed("Kaplan-Meier VPC summary", e))?;
        (
            "Kaplan-Meier VPC summary",
            vec![(
                "survival".to_string(),
                Ok(plot::vpc_discrete::survival_figure(&summary, layout)),
            )],
            0,
        )
    } else if schema == event_process::EVENT_PROCESS_VPC_SUMMARY_SCHEMA {
        let summary: event_process::EventProcessVpcSummary = serde_json::from_value(value.clone())
            .map_err(|e| typed("event-process VPC summary", e))?;
        (
            "event-process VPC summary",
            vec![(
                "events".to_string(),
                Ok(plot::event_process::event_process_figure(&summary, layout)),
            )],
            0,
        )
    } else if derived::is_summary_schema(schema) {
        let summary: derived::DerivedMetricVpcSummary = serde_json::from_value(value.clone())
            .map_err(|e| typed("derived-metric VPC summary", e))?;
        let mut figures = Vec::new();
        for (index, view) in summary.views.iter().enumerate() {
            figures.push((
                view.name().to_string(),
                plot::vpc_derived::derived_figure(&summary, index, layout),
            ));
            // `mantra plot vpc --view NAME --percentiles`.
            if matches!(view, derived::ViewSummary::Comparison { .. }) {
                figures.push((
                    format!("{}-percentiles", view.name()),
                    plot::vpc_derived::comparison_percentiles_figure(&summary, index),
                ));
            }
        }
        ("derived-metric VPC summary", figures, 0)
    } else if schema == nca::NCA_SUMMARY_SCHEMA {
        let summary: nca::NcaCheckSummary =
            serde_json::from_value(value.clone()).map_err(|e| typed("NCA check summary", e))?;
        let mut figures: Vec<(String, Result<Figure, String>)> = summary
            .request
            .statistics
            .iter()
            .enumerate()
            .map(|(index, statistic)| {
                (
                    statistic.label(),
                    plot::nca::statistics_figure(&summary, index),
                )
            })
            .collect();
        // `mantra plot nca-check --view percentiles`, at its default of ten bins.
        figures.push((
            "percentiles".to_string(),
            plot::nca::percentiles_figure(&summary, 10),
        ));
        let default = plot::nca::statistic_index(&summary, None).unwrap_or(0);
        ("NCA check summary", figures, default)
    } else {
        return Err(format!("{schema} is not a predictive-check summary"));
    };
    if figures.is_empty() {
        return Err(format!("{kind}: it holds no view to draw"));
    }
    Ok(CheckDocument {
        kind: kind.to_string(),
        contract: None,
        schema: schema.to_string(),
        figures,
        default,
        value,
    })
}

fn text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn count(value: Option<&serde_json::Value>) -> Option<usize> {
    match value? {
        serde_json::Value::Array(items) => Some(items.len()),
        serde_json::Value::Number(n) => n.as_u64().map(|n| n as usize),
        _ => None,
    }
}

/// The `mantra plot` commands that draw a report from its file alone, with their defaults, by
/// the report's catalog key. Each pair was drawn from a checked-in report
/// (`tests/reports.rs` holds them to it); a plot that needs an option or a sibling file (a
/// point table, a view) is the CLI's to run.
const REPORT_PLOTS: &[(&str, &[&str])] = &[
    ("geometry-report", &["spectrum"]),
    (
        "parameter-uncertainty-report",
        &["forest", "correlation", "spectrum"],
    ),
];

/// Reads `value` as the registered output contract it states (`mantra document`'s catalog): a
/// report with no reader of its own here is shown by its own fields. `None` where no
/// registered contract has its version, which the caller lists as invalid with the id.
pub fn read_contract(
    path: &std::path::Path,
    value: serde_json::Value,
) -> Option<Result<CheckDocument, String>> {
    let catalog = match mantra_cli::document_catalog::catalog() {
        Ok(catalog) => catalog,
        Err(error) => return Some(Err(format!("the document catalog did not build: {error}"))),
    };
    let identified = catalog.identify(&value, None).ok()?;
    let entry = identified.entry;
    // Only what a command writes: an input (events, a request, a profile) is opened with what
    // reads it, and a record with the project or job that keeps it, each as before.
    if entry.role.word() != "output" {
        return None;
    }
    let figures = REPORT_PLOTS
        .iter()
        .find(|(key, _)| *key == entry.key)
        .map(|(_, leaves)| {
            leaves
                .iter()
                .map(|leaf| {
                    // `mantra plot LEAF FILE`, in process: the figure it prints is the one
                    // shown, and its refusal the reason listed.
                    let figure = crate::draft::run_cli(&[
                        "plot".to_string(),
                        leaf.to_string(),
                        path.display().to_string(),
                    ])
                    .and_then(|out| {
                        plot::read_figure(
                            out.as_bytes(),
                            mantra_api::plot_render::SUPPORTED_CAPABILITIES,
                        )
                        .map_err(|e| e.to_string())
                    });
                    (leaf.to_string(), figure)
                })
                .collect()
        })
        .unwrap_or_default();
    Some(Ok(CheckDocument {
        kind: entry
            .title
            .strip_prefix("MANTRA ")
            .unwrap_or(&entry.title)
            .to_string(),
        contract: Some((entry.key.clone(), entry.role.word().to_string())),
        schema: identified
            .version
            .unwrap_or_else(|| entry.schema_id.clone()),
        figures,
        default: 0,
        value,
    }))
}

/// A list of records the document holds, as a table of their own scalar fields.
#[derive(Debug, Clone, PartialEq)]
pub struct Section {
    /// The field's path in the document (`ledger.rows`) and how many records it holds.
    pub title: String,
    pub header: Vec<String>,
    pub rows: Vec<Vec<String>>,
    /// Records past the ones shown.
    pub more: usize,
    /// Fields of the records that are not scalars, so not shown: named, never dropped quietly.
    pub nested: Vec<String>,
}

/// The fields a reader looks for first, where a document has them.
const FIRST: [&str; 17] = [
    "status",
    "state",
    "outcome",
    "verdict",
    "decision",
    "kind",
    "mode",
    "objective",
    "objective_name",
    "law",
    "method",
    "converged",
    "qualified",
    "authoritative",
    "total",
    "failed",
    "failures",
];

const SECTION_ROWS: usize = 40;
const SECTION_COLUMNS: usize = 6;

fn scalar(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::Null => Some("null".into()),
        serde_json::Value::Bool(b) => Some(b.to_string()),
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Number(n) => Some(match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => i.to_string(),
            (_, Some(u), _) => u.to_string(),
            (_, _, Some(f)) => crate::views::fmt_num(f),
            _ => n.to_string(),
        }),
        _ => None,
    }
}

/// A value that is not a scalar, in a few words: its size, and a short list whole.
fn shape(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Array(items) => {
            let scalars: Vec<String> = items.iter().filter_map(scalar).collect();
            if !items.is_empty() && scalars.len() == items.len() && items.len() <= 6 {
                format!("[{}]", scalars.join(", "))
            } else {
                format!(
                    "{} {}",
                    items.len(),
                    if items.len() == 1 { "entry" } else { "entries" }
                )
            }
        }
        serde_json::Value::Object(fields) => format!(
            "{} {}",
            fields.len(),
            if fields.len() == 1 { "field" } else { "fields" }
        ),
        other => scalar(other).unwrap_or_default(),
    }
}

fn is_records(value: &serde_json::Value) -> bool {
    value
        .as_array()
        .is_some_and(|items| !items.is_empty() && items.iter().all(|i| i.is_object()))
}

impl CheckDocument {
    /// The fields of a registered contract read with no reader of its own: `schema` and the
    /// contract first, the fields a reader looks for first, then the rest in the document's
    /// order, an object's own scalars under its name. Every value is the document's.
    fn contract_facts(&self, key: &str, role: &str) -> Vec<(String, String)> {
        let mut out = vec![
            ("schema".to_string(), self.schema.clone()),
            ("contract".to_string(), format!("{key} ({role})")),
        ];
        let Some(fields) = self.value.as_object() else {
            return out;
        };
        let mut ordered: Vec<(&String, &serde_json::Value)> = Vec::new();
        for first in FIRST {
            if let Some((name, value)) = fields.get_key_value(first) {
                ordered.push((name, value));
            }
        }
        for (name, value) in fields {
            if name != "schema_version" && name != "schema" && !FIRST.contains(&name.as_str()) {
                ordered.push((name, value));
            }
        }
        for (name, value) in ordered {
            let word = name.replace('_', " ");
            match value {
                serde_json::Value::Object(inner) => {
                    for (sub, v) in inner {
                        if !is_records(v) {
                            out.push((format!("{word}: {}", sub.replace('_', " ")), shape(v)));
                        }
                    }
                }
                // A list of records is a table further down; a list of strings is a note.
                v if is_records(v) => {}
                serde_json::Value::Array(items)
                    if !items.is_empty()
                        && items.iter().all(|i| i.is_string())
                        && items.len() > 6 => {}
                v => out.push((word, shape(v))),
            }
        }
        out
    }

    /// The lists of records a registered contract holds, at its top level and one object
    /// down, each as a table of its records' scalar fields.
    pub fn sections(&self) -> Vec<Section> {
        if self.contract.is_none() {
            return Vec::new();
        }
        let Some(fields) = self.value.as_object() else {
            return Vec::new();
        };
        let mut lists: Vec<(String, &Vec<serde_json::Value>)> = Vec::new();
        for (name, value) in fields {
            if is_records(value) {
                lists.push((name.clone(), value.as_array().expect("records")));
            } else if let Some(inner) = value.as_object() {
                for (sub, v) in inner {
                    if is_records(v) {
                        lists.push((format!("{name}.{sub}"), v.as_array().expect("records")));
                    }
                }
            }
        }
        lists
            .into_iter()
            .map(|(path, records)| {
                // The columns are the scalar fields of the records, in the order they first
                // appear; a naming field leads.
                let mut columns: Vec<String> = Vec::new();
                let mut nested: Vec<String> = Vec::new();
                for record in records.iter().take(SECTION_ROWS) {
                    for (name, value) in record.as_object().into_iter().flatten() {
                        let list = if scalar(value).is_some() {
                            &mut columns
                        } else {
                            &mut nested
                        };
                        if !list.contains(name) {
                            list.push(name.clone());
                        }
                    }
                }
                nested.retain(|name| !columns.contains(name));
                columns.sort_by_key(|name| {
                    !matches!(
                        name.as_str(),
                        "name"
                            | "id"
                            | "parameter"
                            | "label"
                            | "stage_id"
                            | "experiment"
                            | "endpoint"
                            | "subject"
                    )
                });
                let dropped = columns.split_off(columns.len().min(SECTION_COLUMNS));
                nested.extend(dropped);
                Section {
                    title: format!("{} ({})", path.replace('_', " "), records.len()),
                    rows: records
                        .iter()
                        .take(SECTION_ROWS)
                        .map(|record| {
                            columns
                                .iter()
                                .map(|c| record.get(c).and_then(scalar).unwrap_or_default())
                                .collect()
                        })
                        .collect(),
                    header: columns.iter().map(|c| c.replace('_', " ")).collect(),
                    more: records.len().saturating_sub(SECTION_ROWS),
                    nested,
                }
            })
            .collect()
    }

    /// What the document says of itself, as `(key, value)` rows in its own words: nothing here
    /// is computed beyond a count of a list it holds.
    pub fn facts(&self) -> Vec<(String, String)> {
        if let Some((key, role)) = &self.contract {
            return self.contract_facts(key, role);
        }
        let value = &self.value;
        let mut out = vec![("schema".to_string(), self.schema.clone())];
        for key in ["endpoint", "time_unit", "replicates"] {
            if let Some(v) = value.get(key).filter(|v| !v.is_null()) {
                out.push((key.replace('_', " "), text(v)));
            }
        }
        for (key, word) in [
            ("strata", "strata"),
            ("profiles", "profiles"),
            ("metrics", "metrics"),
            ("views", "views"),
            ("excluded", "records left out"),
            (
                "absent_simulated_profiles",
                "profiles with no simulated counterpart",
            ),
        ] {
            if let Some(n) = count(value.get(key)) {
                out.push((word.to_string(), n.to_string()));
            }
        }
        // Records in a state the check does not compare, by state: counted, never dropped.
        if let Some(states) = value.get("other_states").and_then(|s| s.as_object()) {
            for (state, n) in states {
                out.push((format!("{state} records"), text(n)));
            }
        }
        if let Some(selection) = value.get("selection").filter(|s| !s.is_null()) {
            for key in ["selected", "left_out"] {
                if let Some(n) = count(selection.get(key)) {
                    out.push((
                        format!("selection: {}", key.replace('_', " ")),
                        n.to_string(),
                    ));
                }
            }
        }
        if let Some(digest) = value.get("request_digest").and_then(|d| d.as_str()) {
            out.push(("request".to_string(), digest.to_string()));
        }
        if let Some(sources) = value.get("sources").and_then(|s| s.as_object()) {
            for (name, v) in sources {
                out.push((name.replace('_', " "), text(v)));
            }
        }
        out
    }

    /// The document's own notes.
    pub fn notes(&self) -> Vec<String> {
        if self.contract.is_some() {
            // Every list of strings past a handful, under its field's name.
            return self
                .value
                .as_object()
                .into_iter()
                .flatten()
                .filter_map(|(name, value)| {
                    let items = value.as_array()?;
                    (items.len() > 6
                        || matches!(name.as_str(), "notes" | "warnings" | "notices" | "refusals"))
                    .then_some(())?;
                    items
                        .iter()
                        .map(|i| {
                            i.as_str()
                                .map(|s| format!("{}: {s}", name.replace('_', " ")))
                        })
                        .collect::<Option<Vec<String>>>()
                })
                .flatten()
                .collect();
        }
        self.value
            .get("notes")
            .and_then(|n| n.as_array())
            .map(|notes| notes.iter().map(text).collect())
            .unwrap_or_default()
    }

    /// One row per stratum of a check that has strata of bins: its name, its bins, the
    /// records its bins hold, how many of them are censored, and the replicates in which a bin
    /// had no simulated value, where the document counts them.
    pub fn strata(&self) -> Vec<[String; 5]> {
        let Some(strata) = self.value.get("strata").and_then(|s| s.as_array()) else {
            return Vec::new();
        };
        strata
            .iter()
            .filter_map(|stratum| {
                let bins = stratum.get("bins")?.as_array()?;
                let sum = |key: &str| -> Option<u64> {
                    bins.iter()
                        .map(|bin| bin.get(key).and_then(|v| v.as_u64()))
                        .sum::<Option<u64>>()
                };
                let shown = |n: Option<u64>| n.map(|n| n.to_string()).unwrap_or_default();
                Some([
                    stratum.get("name").map(text).unwrap_or_default(),
                    bins.len().to_string(),
                    shown(sum("records")),
                    shown(sum("observed_censored")),
                    stratum
                        .get("simulated_absent")
                        .filter(|v| !v.is_null())
                        .map(text)
                        .unwrap_or_default(),
                ])
            })
            .collect()
    }
}
