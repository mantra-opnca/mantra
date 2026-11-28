//! The candidate dictionary (`docs/postre.md` section 7): covariate–parameter groups in the
//! covariate score screen's vocabulary (`mantra-screening`'s `CandidateSpec`, resolved by its
//! `expand` into `add_covariate_term` terms), each on a bank axis, and the subject design columns
//! `f(x_i)` the terms' functions give.
//!
//! A **group** is one `(individual parameter, covariate)` spec. Its forms are ordered from the
//! simplest to the richest; a structure gives each group a level (absent, or one of its forms), so
//! a nonlinear form is reached only through the same group. The reference reads every group at
//! its richest form. A candidate map moves subject `i`'s axis coordinate by
//! `sum_k beta_k f_k(x_i)`, which is exactly what the candidate package's term does on that
//! parameter's chart, since the axis is its mu-referenced population location.

use std::collections::{BTreeMap, BTreeSet};

use mantra_authoring::{term_functions, CovariateTerm, EffectEntry, TermValue, TransformOperation};
use mantra_data::{SegmentedPopulation, SeriesValue};
use mantra_model::ScientificModel;
use mantra_screening::covariate_score::candidates::{expand, CovariateFacts};
use mantra_screening::covariate_score::request::CandidateSpec;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::bank::SurfaceBank;

/// The candidate section of a PostRe request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidatesRequest {
    /// One group per spec, forms from the simplest to the richest.
    pub groups: Vec<CandidateSpec>,
    /// Groups every structure keeps (`PARAMETER~COVARIATE`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forced: Vec<String>,
}

/// One form of a group: its term and the design columns it owns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupForm {
    pub label: String,
    pub term: CovariateTerm,
    /// The form's coefficient ids, as the materialized package names them.
    pub coefficients: Vec<String>,
    /// The operation that writes the form into the base package.
    #[schemars(with = "serde_json::Value")]
    pub operation: TransformOperation,
    /// Subject-by-function design values, in bank subject order.
    pub columns: Vec<Vec<f64>>,
}

/// One covariate–parameter group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Group {
    /// `PARAMETER~COVARIATE`.
    pub id: String,
    pub individual_parameter: String,
    pub covariate: String,
    /// The bank axis the group moves.
    pub axis: usize,
    pub forced: bool,
    pub forms: Vec<GroupForm>,
}

impl Group {
    /// The richest form, which the reference reads.
    pub fn richest(&self) -> &GroupForm {
        self.forms.last().expect("a group has a form")
    }
}

/// A group that could not join the dictionary, by name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupRefusal {
    pub group: String,
    pub code: String,
    pub message: String,
}

/// The dictionary over a bank.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Dictionary {
    pub groups: Vec<Group>,
    pub refused: Vec<GroupRefusal>,
}

/// A structure: each group's level, `0` absent, `k` its `k`-th form (1-based).
pub type Structure = Vec<usize>;

/// One coefficient of a structure: its group, form and function.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Column {
    pub group: usize,
    pub form: usize,
    pub function: usize,
    pub axis: usize,
}

impl Dictionary {
    /// The coefficients a structure carries, in group then function order.
    pub fn columns(&self, structure: &[usize]) -> Vec<Column> {
        let mut columns = Vec::new();
        for (g, (group, &level)) in self.groups.iter().zip(structure).enumerate() {
            if level == 0 {
                continue;
            }
            let form = level - 1;
            for function in 0..group.forms[form].coefficients.len() {
                columns.push(Column {
                    group: g,
                    form,
                    function,
                    axis: group.axis,
                });
            }
        }
        columns
    }

    /// The full structure: every group at its richest form.
    pub fn full(&self) -> Structure {
        self.groups.iter().map(|group| group.forms.len()).collect()
    }

    /// The forced-only structure: forced groups at their simplest form, the others absent.
    pub fn forced_only(&self) -> Structure {
        self.groups
            .iter()
            .map(|group| usize::from(group.forced))
            .collect()
    }

    /// Whether a structure keeps every forced group.
    pub fn admissible(&self, structure: &[usize]) -> bool {
        self.groups
            .iter()
            .zip(structure)
            .all(|(group, &level)| !group.forced || level > 0)
    }

    /// Subject `i`'s chart location under `structure` with coefficients `beta` (one per column).
    pub fn location(&self, anchor: &[f64], columns: &[Column], beta: &[f64], i: usize) -> Vec<f64> {
        let mut z = anchor.to_vec();
        for (column, b) in columns.iter().zip(beta) {
            z[column.axis] +=
                b * self.groups[column.group].forms[column.form].columns[i][column.function];
        }
        z
    }

    /// The structure's label, `PARAMETER~COVARIATE:form` per present group.
    pub fn label(&self, structure: &[usize]) -> String {
        let parts: Vec<String> = self
            .groups
            .iter()
            .zip(structure)
            .filter(|(_, &level)| level > 0)
            .map(|(group, &level)| format!("{}:{}", group.id, group.forms[level - 1].label))
            .collect();
        if parts.is_empty() {
            "base".into()
        } else {
            parts.join(" + ")
        }
    }
}

fn form_label(term: &CovariateTerm) -> String {
    match term {
        CovariateTerm::Linear { .. } => "linear".into(),
        CovariateTerm::FractionalPolynomial { powers, .. } => format!("fp{powers:?}"),
        CovariateTerm::RestrictedCubicSpline { knots, .. } => format!("rcs{}", knots.len()),
        CovariateTerm::TreatmentContrasts { .. } => "contrasts".into(),
    }
}

/// Builds the dictionary over `bank` from the base fit's model and the population.
pub fn dictionary(
    bank: &SurfaceBank,
    model: &ScientificModel,
    population: &SegmentedPopulation,
    request: &CandidatesRequest,
) -> Result<Dictionary> {
    let individual_parameters: BTreeSet<String> = model
        .individual_parameters
        .iter()
        .map(|p| p.id.0.clone())
        .collect();
    let mut declared: BTreeSet<String> = individual_parameters.clone();
    declared.extend(model.parameters.iter().map(|p| p.id.0.clone()));
    let bounded: BTreeSet<String> = model
        .bounded_variability
        .iter()
        .map(|d| d.parameter.0.clone())
        .collect();
    let expanded = expand(
        &request.groups,
        population,
        &individual_parameters,
        &bounded,
        &declared,
    );
    let subject_index: BTreeMap<&str, usize> = bank
        .subjects
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut groups = Vec::new();
    let mut refused = Vec::new();
    let mut cursor = 0;
    let mut seen = BTreeSet::new();
    for spec in &request.groups {
        let id = format!("{}~{}", spec.individual_parameter, spec.covariate);
        let candidates = &expanded[cursor..cursor + spec.forms.len()];
        cursor += spec.forms.len();
        let refuse = |code: &str, message: String| GroupRefusal {
            group: id.clone(),
            code: code.into(),
            message,
        };
        if !seen.insert(id.clone()) {
            refused.push(refuse(
                "group_named_twice",
                "the group is declared twice".into(),
            ));
            continue;
        }
        if let Some(candidate) = candidates.iter().find(|c| c.refusal.is_some()) {
            let refusal = candidate.refusal.as_ref().unwrap();
            refused.push(refuse(&refusal.code, refusal.message.clone()));
            continue;
        }
        let Some(axis) = bank
            .axes
            .iter()
            .position(|axis| axis.individual_parameter == spec.individual_parameter)
        else {
            refused.push(refuse(
                "parameter_not_a_bank_axis",
                format!(
                    "`{}` is not the individual parameter of a bank axis",
                    spec.individual_parameter
                ),
            ));
            continue;
        };
        // A multiplicative effect is additive on the log chart, an additive one on the identity;
        // a chart entry belongs to a `bounded_variability` parameter, whose chart the bank reads.
        let chart = bank.axes[axis].chart.as_str();
        let chart_ok = match spec.entry {
            EffectEntry::Multiplicative => chart == "log",
            EffectEntry::Additive => chart == "identity",
            EffectEntry::Chart => bounded.contains(&spec.individual_parameter),
        };
        let coordinate = &bank.axes[axis].coordinate;
        if !chart_ok {
            refused.push(refuse(
                "entry_does_not_match_axis_chart",
                format!(
                    "a {:?} entry does not move the axis coordinate `{coordinate}` additively",
                    spec.entry
                ),
            ));
            continue;
        }
        let Some(facts) = CovariateFacts::of(population, &spec.covariate) else {
            refused.push(refuse(
                "covariate_not_declared",
                format!("the events declare no covariate `{}`", spec.covariate),
            ));
            continue;
        };
        if !facts.time_invariant {
            refused.push(refuse(
                "covariate_time_varying",
                format!(
                    "`{}` is a series; a bank's candidate maps read time-invariant values only",
                    spec.covariate
                ),
            ));
            continue;
        }
        let mut values: Vec<Option<TermValue>> = vec![None; bank.subjects.len()];
        for (subject, carried) in &facts.values {
            if let (Some(&i), Some(first)) = (subject_index.get(subject.as_str()), carried.first())
            {
                values[i] = Some(match first {
                    SeriesValue::Number(x) => TermValue::Numeric(*x),
                    SeriesValue::Level(level) => TermValue::Level(level.clone()),
                });
            }
        }
        let missing = values.iter().filter(|v| v.is_none()).count();
        if missing > 0 {
            refused.push(refuse(
                "covariate_missing",
                format!(
                    "{missing} subject(s) carry no value of `{}`",
                    spec.covariate
                ),
            ));
            continue;
        }
        let mut forms = Vec::new();
        let mut out_of_domain = 0;
        for candidate in candidates {
            let term = candidate
                .form
                .term
                .clone()
                .expect("an accepted candidate has a term");
            let mut columns = Vec::with_capacity(values.len());
            for value in values.iter().flatten() {
                match term_functions(&term, value) {
                    Some(functions) => columns.push(functions),
                    None => {
                        out_of_domain += 1;
                        columns.push(Vec::new());
                    }
                }
            }
            forms.push(GroupForm {
                label: form_label(&term),
                term,
                coefficients: candidate.coefficients.clone(),
                operation: candidate.operation.clone().expect("an accepted candidate"),
                columns,
            });
        }
        if out_of_domain > 0 {
            refused.push(refuse(
                "covariate_out_of_domain",
                format!(
                    "{out_of_domain} subject value(s) of `{}` lie outside a form's domain",
                    spec.covariate
                ),
            ));
            continue;
        }
        groups.push(Group {
            forced: request.forced.contains(&id),
            id,
            individual_parameter: spec.individual_parameter.clone(),
            covariate: spec.covariate.clone(),
            axis,
            forms,
        });
    }
    for forced in &request.forced {
        if !groups.iter().any(|group| &group.id == forced) {
            return Err(MantraError::Validation(format!(
                "the forced group `{forced}` is not in the dictionary"
            )));
        }
    }
    Ok(Dictionary { groups, refused })
}
