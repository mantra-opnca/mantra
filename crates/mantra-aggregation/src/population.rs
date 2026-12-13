//! The data of an aggregation, resolved once: which subjects of the events are arms and which
//! are individuals, each arm's records, sample size, law components and virtual-individual
//! template, and every refusal the decision record lists (`docs/aggregate-integration.md`,
//! section 10).

use crate::request::{
    AggregationRequest, ArmPopulation, CovariateLaw, CovariateScale, EstimatedLaw,
    PopulationDescription, Provenance, Sampling,
};
use mantra_data::declared_values::{DeclaredValueType, SeriesValue, SummaryStatisticValue};
use mantra_data::{EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::covariates::resolve_subject_covariates;
use mantra_engine::group_membership::resolve_group_membership;
use mantra_engine::{latent_structure, LatentStructure};
use mantra_model::{ExecutableModelPlan, ResidualError};
use mantra_types::{MantraError, Result, SemanticId};
use std::collections::{BTreeMap, BTreeSet};

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

/// The normal part of one law component: `zeta = mean + lower u`, each covariate `zeta_j` or
/// `exp(zeta_j)` by its scale.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalPart {
    pub ids: Vec<SemanticId>,
    pub scales: Vec<CovariateScale>,
    pub mean: Vec<f64>,
    pub lower: Vec<Vec<f64>>,
}

/// One enumerated path through a law: its probability, the categorical levels and fixed values
/// along it, and its normal part if it has one.
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    pub weight: f64,
    pub levels: BTreeMap<String, String>,
    pub fixed: BTreeMap<String, f64>,
    pub normal: Option<NormalPart>,
}

/// Every path through `law`, weights multiplied along it.
pub fn components(law: &CovariateLaw) -> Result<Vec<Component>> {
    Ok(match law {
        CovariateLaw::None => vec![Component {
            weight: 1.0,
            levels: BTreeMap::new(),
            fixed: BTreeMap::new(),
            normal: None,
        }],
        CovariateLaw::MultivariateNormal(normal) => vec![Component {
            weight: 1.0,
            levels: BTreeMap::new(),
            fixed: BTreeMap::new(),
            normal: Some(NormalPart {
                ids: normal
                    .covariates
                    .iter()
                    .map(|covariate| SemanticId(covariate.id.clone()))
                    .collect(),
                scales: normal.covariates.iter().map(|c| c.scale).collect(),
                mean: normal.mean.clone(),
                lower: normal.lower()?,
            }),
        }],
        CovariateLaw::Empirical { covariates, rows } => rows
            .iter()
            .map(|row| Component {
                weight: row.weight,
                levels: BTreeMap::new(),
                fixed: covariates.iter().cloned().zip(row.values.clone()).collect(),
                normal: None,
            })
            .collect(),
        CovariateLaw::Mixture {
            components: mixture,
        } => {
            let mut all = Vec::new();
            for member in mixture {
                for mut component in components(&member.law)? {
                    component.weight *= member.weight;
                    all.push(component);
                }
            }
            all
        }
        CovariateLaw::Categorical { covariate, cells } => {
            let mut all = Vec::new();
            for cell in cells {
                for mut component in components(&cell.law)? {
                    component.weight *= cell.probability;
                    component
                        .levels
                        .insert(covariate.clone(), cell.level.clone());
                    all.push(component);
                }
            }
            all
        }
    })
}

/// One reported mean of an arm.
#[derive(Debug, Clone, PartialEq)]
pub struct ArmRecord {
    pub source_row: usize,
    pub time: f64,
    pub endpoint: usize,
    pub mean: f64,
    /// The rows of the virtual individual this record reads, with their weights: the record's own
    /// row, or one per time of its observation window.
    pub readings: Vec<(usize, f64)>,
}

/// One arm, ready to be integrated.
#[derive(Debug, Clone)]
pub struct Arm {
    pub subject: String,
    pub records: Vec<ArmRecord>,
    pub n: f64,
    /// The arm's events as one of its individuals would have them: every aggregate record an
    /// observation, every windowed record one observation per window time.
    pub template: SubjectEvents,
    pub components: Vec<Component>,
    pub sampling: Sampling,
    /// The arm's label at each tier, in `plan.group_chain` order.
    pub path: Vec<String>,
    /// Whether the law's mean and factor are coordinates of the fit.
    pub law_is_coordinates: bool,
    /// The reported covariate mean of a law whose parameters are coordinates, if given.
    pub reported_covariate_mean: Option<Vec<f64>>,
}

impl Arm {
    /// The covariates that vary continuously within a component, which the plan carries as
    /// coordinates: the first component's normal part's (every component of a law gives the
    /// same covariates, though only some may give them a normal part).
    pub fn continuous(&self) -> Vec<SemanticId> {
        let mut ids: Vec<SemanticId> = Vec::new();
        for component in &self.components {
            if let Some(normal) = &component.normal {
                for id in &normal.ids {
                    if !ids.contains(id) {
                        ids.push(id.clone());
                    }
                }
            }
        }
        ids
    }
}

/// A subject with individual records.
#[derive(Debug, Clone)]
pub struct Individual {
    pub subject: SubjectEvents,
    pub path: Vec<String>,
}

/// Everything the objective reads beside the parameters.
#[derive(Debug, Clone)]
pub struct Data {
    pub arms: Vec<Arm>,
    pub individuals: Vec<Individual>,
}

/// What the plan must not be: every structure and likelihood the operator is not derived for.
pub fn require_supported_plan(plan: &ExecutableModelPlan) -> Result<()> {
    let refuse = |what: &str| {
        Err(invalid(format!(
            "mantra aggregate is not defined for {what} (docs/aggregate-integration.md, section 10)"
        )))
    };
    match latent_structure(plan, "aggregate")? {
        LatentStructure::SingleLevel | LatentStructure::Group | LatentStructure::GroupChain => {}
        LatentStructure::Occasion
        | LatentStructure::GroupOccasion
        | LatentStructure::SegmentedOccasion => {
            return refuse("a plan with occasion- or period-level effects")
        }
    }
    if plan.frem().is_some() {
        return refuse("a FREM model");
    }
    if plan.population_mixture.is_some() {
        return refuse("a population mixture");
    }
    if !plan.model_events.is_empty() {
        return refuse("a model with event rules");
    }
    if !plan.iov_lumped.is_empty() {
        return refuse("an iov_lumped model");
    }
    if plan.omega_free_dimension() != plan.eta_dimension() {
        return refuse("a subject-level covariance with held or replicated effects");
    }
    for (tier, compiled) in plan.group_chain.iter().enumerate() {
        let effects = compiled.group_effect_ids.len();
        if effects > 2 {
            return refuse("a group tier of more than two effects");
        }
        if plan.group_free_dimension(tier) != effects {
            return refuse("a group tier with held effects");
        }
    }
    Ok(())
}

fn record_like(
    template: &EventRecord,
    source_row: usize,
    time: f64,
    event: EventKind,
) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        subject: template.subject.clone(),
        time,
        order: None,
        source_row,
        endpoint: None,
        nominal_time: None,
        event,
    }
}

/// Writes one covariate's value into a virtual individual, replacing the record that gave it or
/// adding one.
pub fn write_covariate(subject: &mut SubjectEvents, id: &str, value: SeriesValue) {
    for record in &mut subject.events {
        if let EventKind::CovariateValue {
            covariate,
            value: held,
            missing,
        } = &mut record.event
        {
            if covariate == id {
                *held = Some(value);
                *missing = None;
                return;
            }
        }
    }
    let first = subject.events[0].clone();
    let row = subject
        .events
        .iter()
        .map(|record| record.source_row)
        .max()
        .unwrap_or(0)
        + 1;
    subject.events.push(record_like(
        &first,
        row,
        first.time,
        EventKind::CovariateValue {
            covariate: id.to_owned(),
            value: Some(value),
            missing: None,
        },
    ));
}

fn resolve_arm(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    subject: &SubjectEvents,
    described: &ArmPopulation,
    request: &AggregationRequest,
    path: Vec<String>,
) -> Result<Arm> {
    let name = &subject.subject.0;
    let refuse = |what: String| invalid(format!("arm '{name}': {what}"));
    let mut next_row = subject
        .events
        .iter()
        .map(|record| record.source_row)
        .max()
        .unwrap_or(0)
        + 1;
    let dose_times: Vec<f64> = subject
        .events
        .iter()
        .filter(|record| {
            matches!(
                record.event,
                EventKind::Dose { .. }
                    | EventKind::BolusDose { .. }
                    | EventKind::ExtravascularDose { .. }
            )
        })
        .map(|record| record.time)
        .collect();
    let mut template = SubjectEvents {
        subject: subject.subject.clone(),
        events: Vec::with_capacity(subject.events.len()),
    };
    let mut records = Vec::new();
    let mut sizes: Vec<f64> = Vec::new();
    for record in &subject.events {
        let EventKind::AggregateObservation {
            value,
            lloq,
            uloq,
            statistics,
            ..
        } = &record.event
        else {
            if record.event.is_observation() {
                return Err(refuse(format!(
                    "source row {} is an individual record; a subject is an arm or an individual, \
                     never both",
                    record.source_row
                )));
            }
            template.events.push(record.clone());
            continue;
        };
        if lloq.is_some() || uloq.is_some() {
            return Err(refuse(format!(
                "source row {} is a censored aggregate record, which is issue #206's contract",
                record.source_row
            )));
        }
        let Some(mean) = *value else {
            return Err(refuse(format!(
                "source row {} reports no mean; any other summary is issue #206's contract",
                record.source_row
            )));
        };
        let n = match statistics.get(&request.sample_size) {
            Some(SummaryStatisticValue::Number(n)) if *n >= 1.0 => *n,
            _ => {
                return Err(refuse(format!(
                    "source row {} gives no sample size '{}'",
                    record.source_row, request.sample_size
                )))
            }
        };
        sizes.push(n);
        let endpoint = match &record.endpoint {
            None => 0,
            Some(id) => plan
                .endpoints
                .iter()
                .position(|endpoint| endpoint.id == *id)
                .ok_or_else(|| refuse(format!("unknown endpoint '{}'", id.0)))?,
        };
        if matches!(plan.endpoint_residual(endpoint), ResidualError::Custom(_)) {
            return Err(refuse(format!(
                "endpoint '{}' has a likelihood with no declared reported-scale mean (custom, \
                 transformed, discrete or time-to-event)",
                plan.endpoints[endpoint].id.0
            )));
        }
        let observed = |row: usize, time: f64| EventRecord {
            source_row: row,
            time,
            nominal_time: None,
            event: EventKind::Observation { value: mean },
            ..record.clone()
        };
        let readings = match described
            .windows
            .iter()
            .find(|window| window.source_row == record.source_row)
        {
            None => {
                template
                    .events
                    .push(observed(record.source_row, record.time));
                vec![(record.source_row, 1.0)]
            }
            Some(window) => {
                let (first, last) = window
                    .times
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), t| {
                        (low.min(*t), high.max(*t))
                    });
                if dose_times.iter().any(|dose| *dose > first && *dose < last) {
                    return Err(refuse(format!(
                        "the window of source row {} crosses a dose; a window is a law of the \
                         observation time under one fixed event history",
                        record.source_row
                    )));
                }
                let mut readings = Vec::with_capacity(window.times.len());
                for (time, weight) in window.times.iter().zip(&window.weights) {
                    template.events.push(observed(next_row, *time));
                    readings.push((next_row, *weight));
                    next_row += 1;
                }
                readings
            }
        };
        records.push(ArmRecord {
            source_row: record.source_row,
            time: record.time,
            endpoint,
            mean,
            readings,
        });
    }
    if let Some(window) = described
        .windows
        .iter()
        .find(|window| !records.iter().any(|r| r.source_row == window.source_row))
    {
        return Err(refuse(format!(
            "a window names source row {}, which is not one of its aggregate records",
            window.source_row
        )));
    }
    if records.len() > 1 && described.repeated.is_none() {
        return Err(refuse(
            "it has several records and declares no `repeated`; whether they summarize the same \
             individuals decides their covariance and is never assumed"
                .into(),
        ));
    }
    if sizes.iter().any(|n| *n != sizes[0]) {
        return Err(refuse(
            "its records report different sample sizes; a cohort that changes between records \
             (dropout, partial overlap) is not supported"
                .into(),
        ));
    }
    // Stable, so records at one time keep the order the events gave them.
    template.events.sort_by(|a, b| a.time.total_cmp(&b.time));

    let components = components(&described.law)?;
    let given = described.law.validate(&BTreeSet::new())?;
    let read = plan.covariate_ids();
    let own = resolve_subject_covariates(subject);
    let tiers: BTreeSet<&SemanticId> = plan
        .group_chain
        .iter()
        .map(|tier| &tier.covariate)
        .collect();
    for id in &read {
        if !given.contains(&id.0) && !own.contains_key(id) {
            return Err(refuse(format!(
                "the model reads covariate '{}', which neither the law nor the arm's own records \
                 give",
                id.0
            )));
        }
    }
    let categorical = plan.categorical_covariate_value_references();
    for id in &given {
        let id = SemanticId(id.clone());
        if !read.contains(&id) && !categorical.contains_key(&id) {
            return Err(refuse(format!(
                "the law gives '{}', which the model does not read",
                id.0
            )));
        }
        if tiers.contains(&id) {
            return Err(refuse(format!(
                "'{}' is a group label, which an arm's law cannot vary",
                id.0
            )));
        }
        if population
            .declarations
            .series
            .iter()
            .any(|series| series.id == id.0)
        {
            return Err(refuse(format!(
                "covariate '{}' is a series; marginal laws at separate times do not define a \
                 trajectory law",
                id.0
            )));
        }
    }
    for component in &components {
        for (id, value) in &component.fixed {
            let declared = population
                .declarations
                .covariates
                .iter()
                .find(|declared| declared.id == *id);
            if let Some(DeclaredValueType::Numeric { lower, upper, .. }) =
                declared.map(|declared| &declared.value)
            {
                if lower.is_some_and(|low| *value < low) || upper.is_some_and(|high| *value > high)
                {
                    return Err(refuse(format!(
                        "an empirical value {value} of '{id}' is outside its declared bounds"
                    )));
                }
            }
        }
    }

    let (law_is_coordinates, reported_covariate_mean) =
        match (&described.provenance, request.estimated_law) {
            (Provenance::Known, _) => (false, None),
            (Provenance::Estimated { .. }, None) => {
                return Err(refuse(
                    "its law is estimated and the request does not say how its parameters are \
                 treated (estimated_law)"
                        .into(),
                ))
            }
            (Provenance::Estimated { .. }, Some(EstimatedLaw::PlugIn)) => (false, None),
            (Provenance::Estimated { .. }, Some(EstimatedLaw::Coordinates)) => {
                let CovariateLaw::MultivariateNormal(normal) = &described.law else {
                    return Err(refuse(
                        "estimated_law: coordinates needs a single multivariate_normal law".into(),
                    ));
                };
                (true, normal.reported_mean.clone())
            }
        };
    Ok(Arm {
        subject: name.clone(),
        records,
        n: sizes[0],
        template,
        components,
        sampling: described.sampling,
        path,
        law_is_coordinates,
        reported_covariate_mean,
    })
}

/// Resolves the events against the plan, the description and the request.
pub fn resolve(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    description: &PopulationDescription,
    request: &AggregationRequest,
) -> Result<Data> {
    require_supported_plan(plan)?;
    description.validate()?;
    request.validate()?;
    let membership = resolve_group_membership(plan, population)?;
    let mut arms = Vec::new();
    let mut individuals = Vec::new();
    for subject in &population.subjects {
        let path = membership
            .subject_group_path
            .get(&subject.subject)
            .cloned()
            .unwrap_or_default();
        let aggregate = subject
            .events
            .iter()
            .any(|record| matches!(record.event, EventKind::AggregateObservation { .. }));
        match (aggregate, description.arm(&subject.subject.0)) {
            (true, Some(described)) => arms.push(resolve_arm(
                plan, population, subject, described, request, path,
            )?),
            (true, None) => {
                return Err(invalid(format!(
                    "subject '{}' has aggregate records and the population description does not \
                     describe it",
                    subject.subject.0
                )))
            }
            (false, Some(_)) => {
                return Err(invalid(format!(
                    "the population description describes '{}', which has no aggregate record",
                    subject.subject.0
                )))
            }
            (false, None) => individuals.push(Individual {
                subject: subject.clone(),
                path,
            }),
        }
    }
    if let Some(missing) = description.arms.iter().find(|arm| {
        !population
            .subjects
            .iter()
            .any(|subject| subject.subject.0 == arm.subject)
    }) {
        return Err(invalid(format!(
            "the population description describes '{}', which is not a subject of the events",
            missing.subject
        )));
    }
    if arms.is_empty() {
        return Err(invalid(
            "the events hold no aggregate record; data with no arm are a `mantra fit`".into(),
        ));
    }
    if !plan.group_chain.is_empty() && request.shared_rule.is_none() {
        return Err(invalid(
            "the plan has a group tier and the request declares no shared_rule".into(),
        ));
    }
    if !individuals.is_empty() && request.individual_rule.is_none() {
        return Err(invalid(
            "the events hold subjects with individual records and the request declares no \
             individual_rule"
                .into(),
        ));
    }
    Ok(Data { arms, individuals })
}
