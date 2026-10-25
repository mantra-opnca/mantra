//! A covariate screen's candidates: each declared form of each declared covariate term resolved
//! against the covariate's declaration and the subjects' values into one `add_covariate_term`
//! operation, or refused by name.

use std::collections::{BTreeMap, BTreeSet};

use mantra_authoring::{
    chart_coordinate, chart_value, CovariateChart, CovariateTerm, EffectEntry, NewParameter,
    TransformOperation,
};
use mantra_data::{
    DeclaredValueType, EventKind, MissingnessDeclaration, SegmentedPopulation, SeriesValue,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::request::{CandidateSpec, FormSpec, KnotSpec};

/// Why a candidate has no score, before any evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Refusal {
    /// `covariate_not_declared`, `covariate_admits_missing`, `form_does_not_fit_covariate`,
    /// `covariate_outside_chart_domain`, `covariate_constant`, `knots_not_distinct`,
    /// `fewer_than_two_observed_levels`, `default_needs_time_invariant_covariate`,
    /// `individual_parameter_not_declared`, `entry_does_not_fit_parameter`,
    /// `coefficient_id_collision`, `covariate_parameter_collision`, `compile_failed`.
    pub code: String,
    pub message: String,
    /// Subjects the refusal is about, where it is about some.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subjects: Option<usize>,
}

impl Refusal {
    pub(crate) fn new(code: &str, message: String) -> Self {
        Self {
            code: code.into(),
            message,
            subjects: None,
        }
    }
}

/// Where a numeric candidate's chart came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ChartSource {
    /// The request named it.
    Requested,
    /// The covariate's declaration: the log chart for a declared positive lower bound, else the
    /// identity.
    DeclaredBounds,
}

/// A candidate's form as resolved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedForm {
    /// `linear`, `fractional_polynomial`, `restricted_cubic_spline` or `treatment_contrasts`.
    pub kind: String,
    /// The term written into the candidate package; absent for a refused candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub term: Option<CovariateTerm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart_source: Option<ChartSource>,
    /// The reference value or level was the data's (median or most frequent level), not the
    /// request's.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reference_from_data: bool,
    /// A spline's knots in the covariate's own units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub knots_in_covariate_units: Option<Vec<f64>>,
    /// Declared levels no subject has, left out of the contrasts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped_levels: Vec<String>,
}

/// One candidate before evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub id: String,
    pub individual_parameter: String,
    pub covariate: String,
    pub entry: EffectEntry,
    pub form: ResolvedForm,
    pub coefficients: Vec<String>,
    pub operation: Option<TransformOperation>,
    pub refusal: Option<Refusal>,
}

/// What the event document says of a covariate, and the values its subjects carry.
#[derive(Debug, Clone, PartialEq)]
pub struct CovariateFacts {
    pub value: DeclaredValueType,
    pub missingness: MissingnessDeclaration,
    /// Declared once per subject; a series covariate may change within a subject.
    pub time_invariant: bool,
    /// Every value the subjects carry (one per subject for a time-invariant covariate), by
    /// subject.
    pub values: BTreeMap<String, Vec<SeriesValue>>,
}

impl CovariateFacts {
    /// The covariate as the population declares it; `None` when it does not.
    pub fn of(population: &SegmentedPopulation, covariate: &str) -> Option<Self> {
        let declarations = &population.declarations;
        let (value, missingness, time_invariant) =
            if let Some(declared) = declarations.covariates.iter().find(|c| c.id == covariate) {
                (declared.value.clone(), declared.missingness.clone(), true)
            } else {
                let series = declarations.series.iter().find(|s| s.id == covariate)?;
                (series.value.clone(), series.missingness.clone(), false)
            };
        let mut values: BTreeMap<String, Vec<SeriesValue>> = BTreeMap::new();
        for subject in &population.subjects {
            for record in &subject.events {
                let carried = match &record.event {
                    EventKind::CovariateValue {
                        covariate: id,
                        value: Some(value),
                        ..
                    } if id == covariate => Some(value.clone()),
                    EventKind::SeriesEvent {
                        series,
                        value: Some(value),
                        ..
                    } if series == covariate => Some(value.clone()),
                    _ => None,
                };
                if let Some(value) = carried {
                    values
                        .entry(subject.subject.0.clone())
                        .or_default()
                        .push(value);
                }
            }
        }
        Some(Self {
            value,
            missingness,
            time_invariant,
            values,
        })
    }

    fn numbers(&self) -> Vec<f64> {
        self.values
            .values()
            .flatten()
            .filter_map(|v| match v {
                SeriesValue::Number(x) => Some(*x),
                SeriesValue::Level(_) => None,
            })
            .collect()
    }

    /// One number per subject (a time-invariant covariate's).
    fn subject_numbers(&self) -> Vec<f64> {
        self.values
            .values()
            .filter_map(|v| match v.first() {
                Some(SeriesValue::Number(x)) => Some(*x),
                _ => None,
            })
            .collect()
    }

    fn subject_levels(&self) -> Vec<String> {
        self.values
            .values()
            .filter_map(|v| match v.first() {
                Some(SeriesValue::Level(level)) => Some(level.clone()),
                _ => None,
            })
            .collect()
    }
}

/// The default chart of a numeric covariate: the log chart where its declaration bounds it below
/// by a positive number, the identity otherwise. Declared plausibility bounds alone never make a
/// logit chart; a request names one.
pub fn declared_chart(value: &DeclaredValueType) -> CovariateChart {
    match value {
        DeclaredValueType::Numeric {
            lower: Some(lower), ..
        } if *lower > 0.0 => CovariateChart::Log,
        _ => CovariateChart::Identity,
    }
}

/// The `p`-quantile of sorted `values`, interpolating linearly between order statistics.
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let position = p * (sorted.len() - 1) as f64;
    let below = position.floor() as usize;
    let above = position.ceil() as usize;
    let fraction = position - below as f64;
    sorted[below] + fraction * (sorted[above] - sorted[below])
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    quantile(&sorted, 0.5)
}

fn form_kind(form: &FormSpec) -> &'static str {
    match form {
        FormSpec::Linear { .. } => "linear",
        FormSpec::FractionalPolynomial { .. } => "fractional_polynomial",
        FormSpec::RestrictedCubicSpline { .. } => "restricted_cubic_spline",
        FormSpec::TreatmentContrasts { .. } => "treatment_contrasts",
    }
}

fn chart_label(chart: &CovariateChart) -> &'static str {
    match chart {
        CovariateChart::Identity => "identity",
        CovariateChart::Log => "log",
        CovariateChart::Logit { .. } => "logit",
    }
}

fn form_label(form: &FormSpec, chart: &CovariateChart) -> String {
    match form {
        FormSpec::Linear { .. } => format!("linear-{}", chart_label(chart)),
        FormSpec::FractionalPolynomial { powers, .. } => format!(
            "fp({})",
            powers
                .iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(",")
        ),
        FormSpec::RestrictedCubicSpline { knots, .. } => {
            let count = match knots {
                KnotSpec::Quantiles { quantiles } => quantiles.len(),
                KnotSpec::Values { values } => values.len(),
            };
            format!("rcs{count}-{}", chart_label(chart))
        }
        FormSpec::TreatmentContrasts { .. } => "contrasts".into(),
    }
}

/// Resolves a numeric form's term, or refuses it.
fn numeric_term(
    form: &FormSpec,
    chart: &CovariateChart,
    facts: &CovariateFacts,
    resolved: &mut ResolvedForm,
) -> Result<CovariateTerm, Refusal> {
    let numbers = facts.numbers();
    let distinct: BTreeSet<u64> = numbers.iter().map(|x| x.to_bits()).collect();
    if distinct.len() < 2 {
        return Err(Refusal::new(
            "covariate_constant",
            "the covariate takes fewer than two distinct values: the data carry no information \
             on its effect"
                .into(),
        ));
    }
    let requested_reference = match form {
        FormSpec::Linear { reference }
        | FormSpec::FractionalPolynomial { reference, .. }
        | FormSpec::RestrictedCubicSpline { reference, .. } => *reference,
        FormSpec::TreatmentContrasts { .. } => None,
    };
    let reference = match requested_reference {
        Some(reference) => reference,
        None if facts.time_invariant => {
            resolved.reference_from_data = true;
            median(&facts.subject_numbers())
        }
        None => {
            return Err(Refusal::new(
                "default_needs_time_invariant_covariate",
                "a time-varying covariate's reference value is not one number per subject; \
                 declare it"
                    .into(),
            ))
        }
    };
    let outside_count = |inside: &dyn Fn(f64) -> bool| {
        facts
            .values
            .values()
            .filter(|values| {
                values.iter().any(|v| match v {
                    SeriesValue::Number(x) => !inside(*x),
                    SeriesValue::Level(_) => true,
                })
            })
            .count()
    };
    let check_domain = |inside: &dyn Fn(f64) -> bool, what: &str| -> Result<(), Refusal> {
        let outside = outside_count(inside);
        if outside > 0 {
            return Err(Refusal {
                code: "covariate_outside_chart_domain".into(),
                message: format!("{outside} subject(s) carry a value outside {what}"),
                subjects: Some(outside),
            });
        }
        Ok(())
    };
    match form {
        FormSpec::FractionalPolynomial { powers, .. } => {
            check_domain(
                &|x| x > 0.0,
                "the positive numbers a fractional polynomial needs",
            )?;
            Ok(CovariateTerm::FractionalPolynomial {
                powers: powers.clone(),
                reference,
            })
        }
        FormSpec::Linear { .. } | FormSpec::RestrictedCubicSpline { .. } => {
            check_domain(
                &|x| chart_coordinate(chart, x).is_some(),
                &format!("the domain of the {} chart", chart_label(chart)),
            )?;
            if chart_coordinate(chart, reference).is_none() {
                return Err(Refusal::new(
                    "covariate_outside_chart_domain",
                    format!("the reference value {reference} is outside the chart's domain"),
                ));
            }
            match form {
                FormSpec::RestrictedCubicSpline { knots, .. } => {
                    let knots_z: Vec<f64> = match knots {
                        KnotSpec::Values { values } => {
                            let mut out = Vec::with_capacity(values.len());
                            for value in values {
                                out.push(chart_coordinate(chart, *value).ok_or_else(|| {
                                    Refusal::new(
                                        "covariate_outside_chart_domain",
                                        format!("the knot {value} is outside the chart's domain"),
                                    )
                                })?);
                            }
                            out
                        }
                        KnotSpec::Quantiles { quantiles } => {
                            if !facts.time_invariant {
                                return Err(Refusal::new(
                                    "default_needs_time_invariant_covariate",
                                    "quantile knots need one value per subject; declare a \
                                     time-varying covariate's knots by value"
                                        .into(),
                                ));
                            }
                            let mut z: Vec<f64> = facts
                                .subject_numbers()
                                .into_iter()
                                .filter_map(|x| chart_coordinate(chart, x))
                                .collect();
                            z.sort_by(f64::total_cmp);
                            quantiles.iter().map(|&q| quantile(&z, q)).collect()
                        }
                    };
                    if knots_z.len() < 3 || knots_z.windows(2).any(|w| w[0] >= w[1]) {
                        return Err(Refusal::new(
                            "knots_not_distinct",
                            format!(
                                "the spline's knots are not at least three distinct increasing \
                                 values in chart coordinates ({knots_z:?}); the covariate has \
                                 too few distinct values for them"
                            ),
                        ));
                    }
                    resolved.knots_in_covariate_units =
                        knots_z.iter().map(|&z| chart_value(chart, z)).collect();
                    Ok(CovariateTerm::RestrictedCubicSpline {
                        chart: *chart,
                        knots: knots_z,
                        reference,
                    })
                }
                _ => Ok(CovariateTerm::Linear {
                    chart: *chart,
                    reference,
                }),
            }
        }
        FormSpec::TreatmentContrasts { .. } => unreachable!("checked by the caller"),
    }
}

fn contrast_term(
    form: &FormSpec,
    levels: &[String],
    facts: &CovariateFacts,
    resolved: &mut ResolvedForm,
) -> Result<CovariateTerm, Refusal> {
    let FormSpec::TreatmentContrasts { reference_level } = form else {
        unreachable!("checked by the caller")
    };
    if !facts.time_invariant {
        return Err(Refusal::new(
            "default_needs_time_invariant_covariate",
            "treatment contrasts are screened on a time-invariant categorical covariate".into(),
        ));
    }
    let observed = facts.subject_levels();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for level in &observed {
        *counts.entry(level.as_str()).or_default() += 1;
    }
    let present: Vec<String> = levels
        .iter()
        .filter(|l| counts.contains_key(l.as_str()))
        .cloned()
        .collect();
    resolved.dropped_levels = levels
        .iter()
        .filter(|l| !counts.contains_key(l.as_str()))
        .cloned()
        .collect();
    if present.len() < 2 {
        return Err(Refusal::new(
            "fewer_than_two_observed_levels",
            format!(
                "the subjects carry {} of the declared levels",
                present.len()
            ),
        ));
    }
    let reference_level = match reference_level {
        Some(level) => {
            if !present.contains(level) {
                return Err(Refusal::new(
                    "fewer_than_two_observed_levels",
                    format!("the reference level `{level}` is not carried by any subject"),
                ));
            }
            level.clone()
        }
        None => {
            resolved.reference_from_data = true;
            // The most frequent level; ties go to the declaration's order.
            let most = present
                .iter()
                .map(|l| counts[l.as_str()])
                .max()
                .unwrap_or(0);
            present
                .iter()
                .find(|l| counts[l.as_str()] == most)
                .cloned()
                .expect("a present level")
        }
    };
    Ok(CovariateTerm::TreatmentContrasts {
        levels: present,
        reference_level,
    })
}

/// Every candidate of the request, in declaration order, with an operation or a refusal.
pub fn expand(
    specs: &[CandidateSpec],
    population: &SegmentedPopulation,
    individual_parameters: &BTreeSet<String>,
    bounded_parameters: &BTreeSet<String>,
    declared_ids: &BTreeSet<String>,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    let mut used_ids: BTreeSet<String> = BTreeSet::new();
    for spec in specs {
        let facts = CovariateFacts::of(population, &spec.covariate);
        for form in &spec.forms {
            let index = out.len() + 1;
            let chart = match (&spec.chart, &facts) {
                (Some(chart), _) => *chart,
                (None, Some(facts)) => declared_chart(&facts.value),
                (None, None) => CovariateChart::Identity,
            };
            let mut id = format!(
                "{}~{}:{}",
                spec.individual_parameter,
                spec.covariate,
                form_label(form, &chart)
            );
            if used_ids.contains(&id) {
                id = format!("{id}#{index}");
            }
            used_ids.insert(id.clone());
            let mut resolved = ResolvedForm {
                kind: form_kind(form).into(),
                term: None,
                chart_source: None,
                reference_from_data: false,
                knots_in_covariate_units: None,
                dropped_levels: Vec::new(),
            };
            let term = resolve(
                spec,
                form,
                &chart,
                facts.as_ref(),
                individual_parameters,
                bounded_parameters,
                &mut resolved,
            );
            let mut candidate = Candidate {
                id,
                individual_parameter: spec.individual_parameter.clone(),
                covariate: spec.covariate.clone(),
                entry: spec.entry,
                form: resolved,
                coefficients: Vec::new(),
                operation: None,
                refusal: None,
            };
            match term {
                Err(refusal) => candidate.refusal = Some(refusal),
                Ok(term) => {
                    let coefficients: Vec<String> = (1..=term.coefficient_count())
                        .map(|k| format!("SCR{index}_{k}"))
                        .collect();
                    if let Some(collision) = coefficients.iter().find(|c| declared_ids.contains(*c))
                    {
                        candidate.refusal = Some(Refusal::new(
                            "coefficient_id_collision",
                            format!("the model already declares `{collision}`"),
                        ));
                    } else {
                        if !matches!(term, CovariateTerm::TreatmentContrasts { .. }) {
                            candidate.form.chart_source = Some(if spec.chart.is_some() {
                                ChartSource::Requested
                            } else {
                                ChartSource::DeclaredBounds
                            });
                        }
                        candidate.operation = Some(TransformOperation::AddCovariateTerm {
                            individual_parameter: spec.individual_parameter.clone(),
                            covariate: spec.covariate.clone(),
                            term: term.clone(),
                            entry: spec.entry,
                            coefficients: coefficients
                                .iter()
                                .map(|c| NewParameter {
                                    id: c.clone(),
                                    value: 0.0,
                                    unit: "1".into(),
                                    domain: "real".into(),
                                })
                                .collect(),
                        });
                        candidate.coefficients = coefficients;
                        candidate.form.term = Some(term);
                    }
                }
            }
            out.push(candidate);
        }
    }
    out
}

fn resolve(
    spec: &CandidateSpec,
    form: &FormSpec,
    chart: &CovariateChart,
    facts: Option<&CovariateFacts>,
    individual_parameters: &BTreeSet<String>,
    bounded_parameters: &BTreeSet<String>,
    resolved: &mut ResolvedForm,
) -> Result<CovariateTerm, Refusal> {
    if !individual_parameters.contains(&spec.individual_parameter) {
        return Err(Refusal::new(
            "individual_parameter_not_declared",
            format!(
                "the model has no individual parameter `{}`",
                spec.individual_parameter
            ),
        ));
    }
    let bounded = bounded_parameters.contains(&spec.individual_parameter);
    if bounded != (spec.entry == EffectEntry::Chart) {
        return Err(Refusal::new(
            "entry_does_not_fit_parameter",
            if bounded {
                format!(
                    "`{}`'s variability is declared by bounded_variability: a term enters on its \
                     chart (`entry: chart`)",
                    spec.individual_parameter
                )
            } else {
                format!(
                    "`{}` has no bounded_variability declaration: the `chart` entry has no chart \
                     to enter",
                    spec.individual_parameter
                )
            },
        ));
    }
    let facts = facts.ok_or_else(|| {
        Refusal::new(
            "covariate_not_declared",
            format!(
                "the event document declares no covariate or series `{}`",
                spec.covariate
            ),
        )
    })?;
    if let MissingnessDeclaration::ExplicitStates { states } = &facts.missingness {
        return Err(Refusal::new(
            "covariate_admits_missing",
            format!(
                "the covariate's declaration admits the missing states {states:?}; a model cannot \
                 read a covariate a subject may lack"
            ),
        ));
    }
    match (&facts.value, form) {
        (DeclaredValueType::Categorical { levels }, FormSpec::TreatmentContrasts { .. }) => {
            contrast_term(form, levels, facts, resolved)
        }
        (DeclaredValueType::Numeric { .. }, FormSpec::TreatmentContrasts { .. })
        | (DeclaredValueType::Categorical { .. }, _)
        | (DeclaredValueType::Marker, _) => Err(Refusal::new(
            "form_does_not_fit_covariate",
            format!(
                "a {} form does not fit a covariate declared as {:?}",
                form_kind(form),
                facts.value
            ),
        )),
        (DeclaredValueType::Numeric { .. }, _) => numeric_term(form, chart, facts, resolved),
    }
}
