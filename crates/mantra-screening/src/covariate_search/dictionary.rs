//! The candidate dictionary (`docs/postre.md` section 7): covariate–parameter groups in the
//! covariate score screen's vocabulary (`CandidateSpec`, resolved by its `expand` into
//! `add_covariate_term` terms), each on a location axis of the fitter that reads it (a bank's
//! axis, or an exact fit's individual parameter), and the subject design columns `f(x_i)` the
//! terms' functions give.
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
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::missing::{
    marginalize, ImputedCovariate, MissingCovariates, MissingRecord, SubjectNode,
};
use crate::covariate_score::candidates::{expand, CovariateFacts};
use crate::covariate_score::request::CandidateSpec;

/// One location a group may move: an individual parameter's population location on the chart its
/// random effect enters (a bank's axis; an exact fit's mu-referenced parameter).
#[derive(Debug, Clone, PartialEq)]
pub struct LocationAxis {
    /// The individual parameter; empty for an axis no group can name.
    pub individual_parameter: String,
    /// The chart coordinate's label (`log_CL`, ...).
    pub coordinate: String,
    /// `identity`, `log`, ...
    pub chart: String,
}

/// The candidate section of a request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidatesRequest {
    /// One group per spec, forms from the simplest to the richest.
    pub groups: Vec<CandidateSpec>,
    /// Groups every structure keeps (`PARAMETER~COVARIATE`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forced: Vec<String>,
    /// What a covariate value a subject lacks does (`refuse` by default; `reference`,
    /// `marginalize`; `super::missing`).
    #[serde(default, skip_serializing_if = "MissingCovariates::is_refuse")]
    pub missing: MissingCovariates,
}

/// One form of a group: its term and the design columns it owns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupForm {
    pub label: String,
    /// The covariate term the form is. None where the column is a term of another vocabulary
    /// (a sparse-library term, issue #377), which the authoring `add_covariate_term` cannot write.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub term: Option<CovariateTerm>,
    /// The form's coefficient ids, as the materialized package names them.
    pub coefficients: Vec<String>,
    /// The operation that writes the form into the base package; none where `term` is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Option<serde_json::Value>")]
    pub operation: Option<TransformOperation>,
    /// Subject-by-function design values, in bank subject order. For a subject that lacks the
    /// covariate under a marginalizing rule, the node-weighted mean of its node values (never read
    /// as a value: [`Dictionary::nodes_for`] reads its nodes).
    pub columns: Vec<Vec<f64>>,
    /// Per subject lacking the covariate under a marginalizing rule (bank index), the functions'
    /// values at each of its nodes.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub node_columns: BTreeMap<usize, Vec<Vec<f64>>>,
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
    /// The subjects (bank indices, ascending) that lack the covariate: imputed under `reference`,
    /// given nodes under `marginalize`. Column standard deviations and correlations read the
    /// others only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<usize>,
}

impl GroupForm {
    /// The form's covariate term, or the refusal of a form that is not one.
    pub fn covariate_term(&self) -> Result<&CovariateTerm> {
        self.term
            .as_ref()
            .ok_or_else(|| self.not_a_covariate_term())
    }

    /// The operation that writes the form, or the refusal of a form that has none.
    pub fn covariate_operation(&self) -> Result<&TransformOperation> {
        self.operation
            .as_ref()
            .ok_or_else(|| self.not_a_covariate_term())
    }

    fn not_a_covariate_term(&self) -> MantraError {
        MantraError::Validation(format!(
            "`{}` is a library term, not a covariate term of the screening vocabulary: no `add_covariate_term` writes it, and it is lowered by `propose-effect lower`",
            self.label
        ))
    }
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
    /// Under a marginalizing rule, each lacking subject's quadrature nodes (bank index).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nodes: BTreeMap<usize, Vec<SubjectNode>>,
    /// What the missing rule did, where it did anything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<MissingRecord>,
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
        self.location_at(anchor, columns, beta, i, None)
    }

    /// A column's value for subject `i`: at node `node` where the subject lacks the column's
    /// covariate, its own value otherwise.
    pub fn value(&self, column: &Column, i: usize, node: Option<usize>) -> f64 {
        let form = &self.groups[column.group].forms[column.form];
        match node.and_then(|q| form.node_columns.get(&i).map(|v| v[q][column.function])) {
            Some(value) => value,
            None => form.columns[i][column.function],
        }
    }

    /// Subject `i`'s location at one of its nodes (or at its own values, `None`).
    pub fn location_at(
        &self,
        anchor: &[f64],
        columns: &[Column],
        beta: &[f64],
        i: usize,
        node: Option<usize>,
    ) -> Vec<f64> {
        let mut z = anchor.to_vec();
        for (column, b) in columns.iter().zip(beta) {
            z[column.axis] += b * self.value(column, i, node);
        }
        z
    }

    /// The nodes subject `i`'s term is averaged over under `columns`, `(weight, node)`: its
    /// quadrature nodes where a column reads a covariate it lacks under a marginalizing rule, and
    /// `[(1, None)]` otherwise (a term reading none of them is the same at every node).
    pub fn nodes_for(&self, columns: &[Column], i: usize) -> Vec<(f64, Option<usize>)> {
        match self.nodes.get(&i) {
            Some(nodes)
                if columns.iter().any(|c| {
                    self.groups[c.group].forms[c.form]
                        .node_columns
                        .contains_key(&i)
                }) =>
            {
                nodes
                    .iter()
                    .enumerate()
                    .map(|(q, node)| (node.weight, Some(q)))
                    .collect()
            }
            _ => vec![(1.0, None)],
        }
    }

    /// Subject `i`'s weighted locations under `columns`: `(weight, node, z)` per node.
    pub fn locations(
        &self,
        anchor: &[f64],
        columns: &[Column],
        beta: &[f64],
        i: usize,
    ) -> Vec<(f64, Option<usize>, Vec<f64>)> {
        self.nodes_for(columns, i)
            .into_iter()
            .map(|(w, node)| (w, node, self.location_at(anchor, columns, beta, i, node)))
            .collect()
    }

    /// Whether subject `i` has the group's covariate (not imputed, not marginalized).
    pub fn observed(&self, group: usize, i: usize) -> bool {
        self.groups[group].missing.binary_search(&i).is_err()
    }

    /// `beta` of `from`'s columns carried to `to`'s, a new column at zero.
    pub fn carry(&self, from: &[usize], beta: &[f64], to: &[usize]) -> Vec<f64> {
        let old = self.columns(from);
        self.columns(to)
            .iter()
            .map(|c| {
                old.iter()
                    .position(|o| (o.group, o.form, o.function) == (c.group, c.form, c.function))
                    .map_or(0.0, |k| beta[k])
            })
            .collect()
    }

    /// The ids of the groups a structure holds.
    pub fn present_groups(&self, structure: &[usize]) -> Vec<String> {
        self.groups
            .iter()
            .zip(structure)
            .filter(|(_, &level)| level > 0)
            .map(|(group, _)| group.id.clone())
            .collect()
    }

    /// `PARAMETER~COVARIATE:coefficient` per column.
    pub fn coefficient_labels(&self, columns: &[Column]) -> Vec<String> {
        columns
            .iter()
            .map(|c| {
                let group = &self.groups[c.group];
                format!(
                    "{}:{}",
                    group.id, group.forms[c.form].coefficients[c.function]
                )
            })
            .collect()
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

/// Builds the dictionary over `axes` and `subjects` (the fitter's order) from the base fit's model
/// and the population.
pub fn dictionary(
    axes: &[LocationAxis],
    subjects: &[String],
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
    request.missing.validate()?;
    // Every declared time-invariant covariate the groups name, per subject (bank order).
    let subject_index: BTreeMap<&str, usize> = subjects
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut covariate_values: BTreeMap<String, Vec<Option<SeriesValue>>> = BTreeMap::new();
    for spec in &request.groups {
        if covariate_values.contains_key(&spec.covariate) {
            continue;
        }
        let Some(facts) = CovariateFacts::of(population, &spec.covariate) else {
            continue;
        };
        if !facts.time_invariant {
            continue;
        }
        let mut column = vec![None; subjects.len()];
        for (subject, carried) in &facts.values {
            if let (Some(&i), Some(first)) = (subject_index.get(subject.as_str()), carried.first())
            {
                column[i] = Some(first.clone());
            }
        }
        covariate_values.insert(spec.covariate.clone(), column);
    }
    // Under a rule that handles missing values, the terms are expanded as if every subject had
    // the covariate: the screen refuses a covariate whose declaration admits missing states,
    // since its candidates are fitted as packages; here they are imputed or marginalized.
    let expansion_population = if request.missing.is_refuse() {
        None
    } else {
        let mut copy = population.clone();
        for declaration in &mut copy.declarations.covariates {
            if covariate_values.contains_key(&declaration.id) {
                declaration.missingness = mantra_data::MissingnessDeclaration::Forbidden;
            }
        }
        Some(copy)
    };
    let expanded = expand(
        &request.groups,
        expansion_population.as_ref().unwrap_or(population),
        &individual_parameters,
        &bounded,
        &declared,
    );
    // The rule's resolution: imputed values, or the covariate model and its nodes.
    let lacks_any = |covariate: &str| {
        covariate_values
            .get(covariate)
            .is_some_and(|column| column.iter().any(Option::is_none))
    };
    let mut imputed: BTreeMap<String, Option<SeriesValue>> = BTreeMap::new();
    let mut record: Option<MissingRecord> = None;
    let mut nodes: BTreeMap<usize, Vec<SubjectNode>> = BTreeMap::new();
    match &request.missing {
        MissingCovariates::Refuse => {}
        MissingCovariates::Reference { values } => {
            let ranges = group_ranges(&request.groups);
            let mut entries = Vec::new();
            for (covariate, column) in &covariate_values {
                if !lacks_any(covariate) {
                    continue;
                }
                // The declared value, or the reference every form of the covariate shares.
                let value = values.get(covariate).cloned().or_else(|| {
                    let references: Vec<SeriesValue> = request
                        .groups
                        .iter()
                        .zip(&ranges)
                        .filter(|(spec, _)| &spec.covariate == covariate)
                        .flat_map(|(_, range)| expanded[range.clone()].iter())
                        .filter_map(|c| c.form.term.as_ref().map(term_reference))
                        .collect();
                    let first = references.first()?.clone();
                    references.iter().all(|r| *r == first).then_some(first)
                });
                if let Some(value) = &value {
                    entries.push(ImputedCovariate {
                        covariate: covariate.clone(),
                        value: value.clone(),
                        subjects: column.iter().filter(|v| v.is_none()).count(),
                    });
                }
                imputed.insert(covariate.clone(), value);
            }
            record = Some(MissingRecord {
                rule: request.missing.name().into(),
                imputed: entries,
                model: None,
            });
        }
        MissingCovariates::Marginalize {
            transforms,
            nodes_per_dimension,
            max_nodes,
            em_tolerance,
            em_max_iterations,
        } => {
            if covariate_values.keys().any(|c| lacks_any(c)) {
                let marginal = marginalize(
                    &covariate_values,
                    transforms,
                    *nodes_per_dimension,
                    *max_nodes,
                    *em_tolerance,
                    *em_max_iterations,
                    subjects,
                )?;
                nodes = marginal.nodes;
                record = Some(MissingRecord {
                    rule: request.missing.name().into(),
                    imputed: Vec::new(),
                    model: Some(marginal.model),
                });
            }
        }
    }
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
        let Some(axis) = axes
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
        let chart = axes[axis].chart.as_str();
        let chart_ok = match spec.entry {
            EffectEntry::Multiplicative => chart == "log",
            EffectEntry::Additive => chart == "identity",
            EffectEntry::Chart => bounded.contains(&spec.individual_parameter),
        };
        let coordinate = &axes[axis].coordinate;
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
        let column = covariate_values
            .get(&spec.covariate)
            .expect("a declared time-invariant covariate has its values");
        let missing: Vec<usize> = (0..column.len()).filter(|&i| column[i].is_none()).collect();
        let imputed_value = match (&request.missing, missing.is_empty()) {
            (_, true) => None,
            (MissingCovariates::Refuse, false) => {
                refused.push(refuse(
                    "covariate_missing",
                    format!(
                        "{} subject(s) carry no value of `{}`",
                        missing.len(),
                        spec.covariate
                    ),
                ));
                continue;
            }
            (MissingCovariates::Reference { .. }, false) => {
                match imputed.get(&spec.covariate).cloned().flatten() {
                    Some(value) => Some(value),
                    None => {
                        refused.push(refuse(
                            "covariate_reference_ambiguous",
                            format!(
                                "{} subject(s) carry no value of `{}` and its forms share no \
                                 reference to impute; declare `missing.values.{}`",
                                missing.len(),
                                spec.covariate,
                                spec.covariate
                            ),
                        ));
                        continue;
                    }
                }
            }
            (MissingCovariates::Marginalize { .. }, false) => None,
        };
        let mut forms = Vec::new();
        // The subjects with a value outside some form's domain, each counted once.
        let mut out_of_domain: BTreeSet<usize> = BTreeSet::new();
        let mut node_out_of_domain = 0;
        for candidate in candidates {
            let term = candidate
                .form
                .term
                .clone()
                .expect("an accepted candidate has a term");
            let width = term.coefficient_count();
            let mut columns = Vec::with_capacity(column.len());
            let mut node_columns: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
            for (i, value) in column.iter().enumerate() {
                let value = match (value, &imputed_value) {
                    (Some(value), _) => Some(value.clone()),
                    (None, Some(imputed)) => Some(imputed.clone()),
                    (None, None) => None,
                };
                match value {
                    Some(value) => match term_functions(&term, &term_value(&value)) {
                        Some(functions) => columns.push(functions),
                        None => {
                            out_of_domain.insert(i);
                            columns.push(Vec::new());
                        }
                    },
                    None => {
                        // Marginalized: the functions at each node, and their weighted mean.
                        let subject_nodes = &nodes[&i];
                        let mut at_nodes = Vec::with_capacity(subject_nodes.len());
                        let mut mean = vec![0.0; width];
                        for node in subject_nodes {
                            let value = &node.values[&spec.covariate];
                            match term_functions(&term, &term_value(value)) {
                                Some(functions) => {
                                    for (m, f) in mean.iter_mut().zip(&functions) {
                                        *m += node.weight * f;
                                    }
                                    at_nodes.push(functions);
                                }
                                None => {
                                    node_out_of_domain += 1;
                                    at_nodes.push(vec![0.0; width]);
                                }
                            }
                        }
                        columns.push(mean);
                        node_columns.insert(i, at_nodes);
                    }
                }
            }
            forms.push(GroupForm {
                label: form_label(&term),
                term: Some(term),
                coefficients: candidate.coefficients.clone(),
                operation: Some(candidate.operation.clone().expect("an accepted candidate")),
                columns,
                node_columns,
            });
        }
        if !out_of_domain.is_empty() {
            refused.push(refuse(
                "covariate_out_of_domain",
                format!(
                    "{} subject(s) have a value of `{}` outside a form's domain",
                    out_of_domain.len(),
                    spec.covariate
                ),
            ));
            continue;
        }
        if node_out_of_domain > 0 {
            refused.push(refuse(
                "covariate_node_out_of_domain",
                format!(
                    "{node_out_of_domain} quadrature node value(s) of `{}` lie outside a form's \
                     domain; declare a transform that keeps them inside",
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
            missing,
        });
    }
    for forced in &request.forced {
        if !groups.iter().any(|group| &group.id == forced) {
            return Err(MantraError::Validation(format!(
                "the forced group `{forced}` is not in the dictionary"
            )));
        }
    }
    Ok(Dictionary {
        groups,
        refused,
        nodes,
        missing: record,
    })
}

/// The covariate value at which every column of a term is zero.
fn term_reference(term: &CovariateTerm) -> SeriesValue {
    match term {
        CovariateTerm::Linear { reference, .. }
        | CovariateTerm::FractionalPolynomial { reference, .. }
        | CovariateTerm::RestrictedCubicSpline { reference, .. } => SeriesValue::Number(*reference),
        CovariateTerm::TreatmentContrasts {
            reference_level, ..
        } => SeriesValue::Level(reference_level.clone()),
    }
}

fn term_value(value: &SeriesValue) -> TermValue {
    match value {
        SeriesValue::Number(x) => TermValue::Numeric(*x),
        SeriesValue::Level(level) => TermValue::Level(level.clone()),
    }
}

/// Each spec's range in the expanded candidate list (one candidate per form, in spec order).
fn group_ranges(specs: &[CandidateSpec]) -> Vec<std::ops::Range<usize>> {
    let mut cursor = 0;
    specs
        .iter()
        .map(|spec| {
            let range = cursor..cursor + spec.forms.len();
            cursor = range.end;
            range
        })
        .collect()
}
