//! Predictive-check summaries opened on their own: a VPC of any kind (`mantra vpc`) and an NCA
//! check (`mantra nca-check`). Each is read by its own type and drawn by the builder
//! `mantra plot vpc|nca-check` calls, with that command's defaults; the workspace computes
//! none of it. What the document counts (replicates, strata, records left out and why,
//! profiles with no simulated counterpart) is read from its own fields, every denominator kept.

use mantra_api::plot::{self, Figure, GroupLayout};
use mantra_api::predictive_check::{categorical, derived, nca, state_occupancy, survival, vpc};

/// One check's document: its kind in words, the figures its builder draws, each under the name
/// `check NAME` shows it by, and what the document says of itself.
#[derive(Debug)]
pub struct CheckDocument {
    pub kind: &'static str,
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
        derived::DERIVED_METRIC_VPC_SUMMARY_SCHEMA,
        nca::NCA_SUMMARY_SCHEMA,
    ]
    .contains(&schema)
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
    } else if schema == derived::DERIVED_METRIC_VPC_SUMMARY_SCHEMA {
        let summary: derived::DerivedMetricVpcSummary = serde_json::from_value(value.clone())
            .map_err(|e| typed("derived-metric VPC summary", e))?;
        let figures = summary
            .views
            .iter()
            .enumerate()
            .map(|(index, view)| {
                (
                    view.name().to_string(),
                    plot::vpc_derived::derived_figure(&summary, index, layout),
                )
            })
            .collect();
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
        kind,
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

impl CheckDocument {
    /// What the document says of itself, as `(key, value)` rows in its own words: nothing here
    /// is computed beyond a count of a list it holds.
    pub fn facts(&self) -> Vec<(String, String)> {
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
