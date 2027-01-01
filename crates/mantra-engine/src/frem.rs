//! A subject's FREM covariates (issue #212): checked against the event document once per
//! population, bound once per subject.
//!
//! A FREM covariate is a declared, time-invariant, numeric covariate the model never reads: the
//! joint block scores it. Unlike a covariate an expression reads (issue #187), it may admit
//! declared missing states, since a missing value is marginalized out of the joint Gaussian
//! exactly: the subject's covariate term simply leaves its row out.

use mantra_data::SegmentedPopulation;
use mantra_data::{DeclaredValueType, EventDeclarations, EventKind, SeriesValue, SubjectEvents};
use mantra_model::frem::SubjectFremBinding;
use mantra_model::ExecutableModelPlan;
use mantra_model::RuntimePolicy;
use mantra_types::unit_definitions::ResolvedUnitDefinitions;
use mantra_types::{math, MantraError, Result, SemanticId, SubjectId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rng::KeyedRng;
use crate::simulate::{SimulationConfig, SimulationReport};

/// Checks each FREM covariate of `plan` against `declarations` and records the scale of its
/// recorded unit in the declared one (`c_declared = scale * c_recorded`); a plan without FREM is
/// returned as it is.
pub fn bind_frem_declarations(
    plan: ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<ExecutableModelPlan> {
    bind_trajectory_declarations(&plan, declarations)?;
    let Some(block) = plan.frem() else {
        return Ok(plan);
    };
    if let Some(categories) = &block.categories {
        bind_categorical_declarations(categories, declarations)?;
    }
    let mut scales = Vec::with_capacity(block.dimension());
    for covariate in &block.covariates {
        let name = &covariate.covariate.0;
        // An ordinal covariate (issue #302): a categorical declaration with the model's levels.
        if let Some(ordinal) = &covariate.ordinal {
            check_categorical_declaration(name, &ordinal.levels, declarations)?;
            scales.push(1.0);
            continue;
        }
        if declarations.series(name).is_some() {
            return Err(MantraError::Unsupported(format!(
                "FREM covariate {name} is declared as a time-varying series; a baseline FREM \
                 covariate is a time-invariant `covariates` declaration with one value per \
                 subject (issue #212)"
            )));
        }
        let declaration = declarations.covariate(name).ok_or_else(|| {
            MantraError::Validation(format!(
                "FREM covariate {name} is modelled, but the event document declares no such \
                 covariate"
            ))
        })?;
        let DeclaredValueType::Numeric { unit, lower, .. } = &declaration.value else {
            return Err(MantraError::Validation(format!(
                "FREM covariate {name} is declared {}: a continuous FREM covariate has a \
                 Gaussian coordinate, so it must be numeric; model a categorical covariate in \
                 the section's `categorical` list, whose levels have their own probabilities \
                 (issue #302), never as a Gaussian surrogate",
                match declaration.value {
                    DeclaredValueType::Categorical { .. } => "categorical",
                    _ => "a marker",
                }
            )));
        };
        if matches!(
            covariate.transform,
            mantra_model::frem::FremTransform::Log { .. }
        ) && !lower.is_some_and(|lower| lower > 0.0)
        {
            return Err(MantraError::Validation(format!(
                "FREM covariate {name} is log-transformed, so its declaration must bound it \
                 below by a positive number (`lower`); a value at or below zero has no \
                 coordinate"
            )));
        }
        // Read under the model's unit definitions (issue #240): the recorded value is rescaled by
        // the UCUM ratio alone, never across a molar mass or an equivalence, which is the data
        // binding's declared conversion to make.
        let definitions =
            ResolvedUnitDefinitions::from_optional(plan.model.unit_definitions.as_ref())?;
        let recorded = definitions.signature(unit).map_err(|error| {
            MantraError::Validation(format!(
                "FREM covariate {name}'s declared unit {unit}: {error}"
            ))
        })?;
        let declared = definitions.signature(&covariate.unit.symbol)?;
        if !recorded.is_commensurable(&declared) {
            return Err(MantraError::Validation(format!(
                "FREM covariate {name} is recorded in {unit}, which is not a unit of the same \
                 dimension and substance as the model's {}; a conversion across a molar mass or \
                 an equivalence is the data binding's to declare",
                covariate.unit.symbol
            )));
        }
        scales.push(recorded.scale() / declared.scale());
    }
    plan.with_frem_recorded_scales(scales)
}

/// Each categorical FREM covariate (issue #302) against the event document: a time-invariant
/// `categorical` declaration with exactly the levels the model names (missing states allowed,
/// since a missing category is marginalized exactly).
fn bind_categorical_declarations(
    categories: &mantra_model::frem_categorical::CompiledFremCategories,
    declarations: &EventDeclarations,
) -> Result<()> {
    for covariate in &categories.covariates {
        check_categorical_declaration(&covariate.covariate.0, &covariate.levels, declarations)?;
    }
    Ok(())
}

/// A categorical FREM covariate (issue #302) against the event document: a time-invariant
/// `categorical` declaration with exactly the model's levels.
fn check_categorical_declaration(
    name: &str,
    levels_modelled: &[String],
    declarations: &EventDeclarations,
) -> Result<()> {
    {
        if declarations.series(name).is_some() {
            return Err(MantraError::Unsupported(format!(
                "categorical FREM covariate {name} is declared as a time-varying series; a \
                 baseline FREM covariate is a time-invariant `covariates` declaration with one \
                 value per subject (issue #302)"
            )));
        }
        let declaration = declarations.covariate(name).ok_or_else(|| {
            MantraError::Validation(format!(
                "categorical FREM covariate {name} is modelled, but the event document declares \
                 no such covariate"
            ))
        })?;
        let DeclaredValueType::Categorical { levels } = &declaration.value else {
            return Err(MantraError::Validation(format!(
                "FREM covariate {name} is modelled as categorical, but the event document \
                 declares it {}",
                match declaration.value {
                    DeclaredValueType::Numeric { .. } => "numeric",
                    _ => "a marker",
                }
            )));
        };
        let declared: std::collections::BTreeSet<&String> = levels.iter().collect();
        let modelled: std::collections::BTreeSet<&String> = levels_modelled.iter().collect();
        if declared != modelled {
            return Err(MantraError::Validation(format!(
                "categorical FREM covariate {name} models levels {levels_modelled:?}, but the \
                 event document declares {levels:?}; a model's levels are the data's, neither \
                 more nor fewer"
            )));
        }
    }
    Ok(())
}

/// The classes of a plan's `population_mixture` one subject is evaluated under (issue #302):
/// on a plan with categorical FREM covariates, the cells the subject's observed categories
/// allow (its own cell when every category is observed, every cell when none is), so a class it
/// cannot be in is never evaluated and carries posterior probability zero. Every class of any
/// other mixture.
pub fn admissible_classes(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<usize>> {
    let Some(mixture) = plan.population_mixture.as_ref() else {
        return Ok(Vec::new());
    };
    let Some(categories) = plan.frem().and_then(|block| block.categories.as_ref()) else {
        return Ok((0..mixture.classes.len()).collect());
    };
    let observed = subject_categories(categories, subject)?;
    Ok((0..categories.cells.len())
        .filter(|&class| {
            observed
                .iter()
                .zip(&categories.cells[class])
                .all(|(observed, level)| observed.is_none_or(|observed| observed == *level))
        })
        .collect())
}

/// One subject's level of each categorical FREM covariate, `None` where it is a declared missing
/// state: from its one `covariate_value` record for each.
pub fn subject_categories(
    categories: &mantra_model::frem_categorical::CompiledFremCategories,
    subject: &SubjectEvents,
) -> Result<Vec<Option<usize>>> {
    categories
        .covariates
        .iter()
        .map(|covariate| {
            let mut records = subject
                .events
                .iter()
                .filter_map(|record| match &record.event {
                    EventKind::CovariateValue {
                        covariate: id,
                        value,
                        missing,
                    } if *id == covariate.covariate.0 => Some((value, missing)),
                    _ => None,
                });
            let (Some(record), None) = (records.next(), records.next()) else {
                return Err(MantraError::Validation(format!(
                    "subject {} must carry exactly one covariate_value record for categorical \
                     FREM covariate {}",
                    subject.subject.0, covariate.covariate.0
                )));
            };
            match record {
                (Some(SeriesValue::Level(level)), None) => covariate
                    .levels
                    .iter()
                    .position(|l| l == level)
                    .map(Some)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "subject {}'s categorical FREM covariate {} is {level}, which is \
                             not one of its modelled levels",
                            subject.subject.0, covariate.covariate.0
                        ))
                    }),
                (None, Some(_)) => Ok(None),
                _ => Err(MantraError::Validation(format!(
                    "subject {}'s categorical FREM covariate {} must be a level or a declared \
                     missing state",
                    subject.subject.0, covariate.covariate.0
                ))),
            }
        })
        .collect()
}

/// A plan's FREM trajectories against the event document's declarations (issue #212, Stage 2):
/// each trajectory's covariate is a declared measured covariate in the endpoint's unit, and every
/// measured covariate the document declares has a trajectory that observes it.
fn bind_trajectory_declarations(
    plan: &ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<()> {
    for trajectory in plan.frem_trajectories() {
        let name = &trajectory.covariate.0;
        let declaration = declarations.measured_covariate(name).ok_or_else(|| {
            MantraError::Validation(format!(
                "the model describes measured covariate {name} by a trajectory, but the event \
                 document declares no measured covariate {name} (`measured_covariates`)"
            ))
        })?;
        let DeclaredValueType::Numeric { unit, lower, .. } = &declaration.value else {
            unreachable!("a measured covariate is declared numeric");
        };
        if trajectory.domain == mantra_model::frem_trajectory::FremTrajectoryDomain::Positive
            && !lower.is_some_and(|lower| lower >= 0.0)
        {
            return Err(MantraError::Validation(format!(
                "measured covariate {name}'s trajectory is positive, so its declaration must bound \
                 it below by zero or more (`lower`)"
            )));
        }
        if let Some(endpoint_unit) = &plan.model.endpoints[trajectory.endpoint].unit {
            let definitions =
                ResolvedUnitDefinitions::from_optional(plan.model.unit_definitions.as_ref())?;
            let recorded = definitions.signature(unit).map_err(|error| {
                MantraError::Validation(format!("measured covariate {name}'s unit {unit}: {error}"))
            })?;
            let modelled = definitions.signature(&endpoint_unit.symbol)?;
            if !recorded.agrees(&modelled, 1e-12) {
                return Err(MantraError::Validation(format!(
                    "measured covariate {name} is recorded in {unit}, but its trajectory's \
                     endpoint {} is in {}; record the measurements in the endpoint's unit",
                    trajectory.endpoint_id.0, endpoint_unit.symbol
                )));
            }
        }
    }
    for declaration in &declarations.measured_covariates {
        if plan.frem_trajectory(&declaration.id).is_none() {
            return Err(MantraError::Validation(format!(
                "the event document measures covariate {}, but the model declares no FREM \
                 trajectory for it; a measurement is an observation of a modelled trajectory",
                declaration.id
            )));
        }
    }
    Ok(())
}

/// One subject's covariate measurements against their trajectories' declarations (issue #212,
/// Stage 2): each lies in its observation window, and a positive trajectory's values are
/// positive.
pub fn check_trajectory_measurements(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<()> {
    if plan.frem_trajectories().is_empty() {
        return Ok(());
    }
    // A trajectory starts where the subject's state does (issue #303); a declared origin is a
    // check of that, never a second start.
    for trajectory in plan.frem_trajectories() {
        if let mantra_model::frem_trajectory::FremTimeOrigin::At(origin) = trajectory.time_origin {
            if origin != subject.state_start() {
                return Err(MantraError::Validation(format!(
                    "subject {}: the trajectory of {} declares time origin {origin}, but the \
                     subject's state starts at {}; declare the origin as \
                     {{\"anchor\": \"state_start\"}} or move the subject's state_start (issue #303)",
                    subject.subject.0,
                    trajectory.covariate.0,
                    subject.state_start()
                )));
            }
        }
    }
    for record in &subject.events {
        let Some(endpoint) = &record.endpoint else {
            continue;
        };
        // A measurement names its covariate; a record built in code may name the trajectory's
        // endpoint itself, and is checked the same.
        let Some(trajectory) = plan.frem_trajectories().iter().find(|trajectory| {
            trajectory.covariate == *endpoint || trajectory.endpoint_id == *endpoint
        }) else {
            continue;
        };
        let window = trajectory.window;
        if record.time < window.start || record.time > window.end {
            return Err(MantraError::Validation(format!(
                "subject {} source row {}: a measurement of {} at time {} lies outside its \
                 trajectory's observation window [{}, {}]",
                subject.subject.0,
                record.source_row,
                trajectory.covariate.0,
                record.time,
                window.start,
                window.end
            )));
        }
        if let EventKind::Observation { value } = record.event {
            if trajectory.domain == mantra_model::frem_trajectory::FremTrajectoryDomain::Positive
                && value <= 0.0
            {
                return Err(MantraError::Validation(format!(
                    "subject {} source row {}: measurement {value} of {} is not positive, but its \
                     trajectory's domain is",
                    subject.subject.0, record.source_row, trajectory.covariate.0
                )));
            }
        }
    }
    Ok(())
}

/// One subject's FREM binding from its `covariate_value` records: one record per FREM covariate
/// (the event document's own rule), a value or a declared missing state.
pub fn subject_frem_binding(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Option<SubjectFremBinding>> {
    let Some(block) = plan.frem() else {
        return Ok(None);
    };
    let mut binding = SubjectFremBinding::default();
    for (k, covariate) in block.covariates.iter().enumerate() {
        let scale = covariate.recorded_scale.ok_or_else(|| {
            MantraError::Validation(format!(
                "FREM covariate {} was not checked against the event document's declarations \
                 before a subject was bound (issue #212); bind the plan to the population first",
                covariate.covariate.0
            ))
        })?;
        let mut records = subject
            .events
            .iter()
            .filter_map(|record| match &record.event {
                EventKind::CovariateValue {
                    covariate: id,
                    value,
                    missing,
                } if *id == covariate.covariate.0 => Some((value, missing)),
                _ => None,
            });
        let (Some(record), None) = (records.next(), records.next()) else {
            return Err(MantraError::Validation(format!(
                "subject {} must carry exactly one covariate_value record for FREM covariate {}",
                subject.subject.0, covariate.covariate.0
            )));
        };
        // An ordinal covariate's level (issue #302); a missing one leaves its row out.
        if let Some(ordinal) = &covariate.ordinal {
            match record {
                (Some(SeriesValue::Level(level)), None) => {
                    let index =
                        ordinal
                            .levels
                            .iter()
                            .position(|l| l == level)
                            .ok_or_else(|| {
                                MantraError::Validation(format!(
                            "subject {}'s ordinal FREM covariate {} is {level}, which is not one \
                             of its modelled levels",
                            subject.subject.0, covariate.covariate.0
                        ))
                            })?;
                    binding.ordinal.push((k, index));
                }
                (None, Some(_)) => {}
                _ => {
                    return Err(MantraError::Validation(format!(
                        "subject {}'s ordinal FREM covariate {} must be a level or a declared \
                         missing state",
                        subject.subject.0, covariate.covariate.0
                    )))
                }
            }
            continue;
        }
        match record {
            (Some(SeriesValue::Number(value)), None) => {
                let declared = scale * value;
                binding.observed.push(k);
                binding
                    .coordinates
                    .push(covariate.transform.coordinate(declared)?);
                binding.log_jacobian +=
                    covariate.transform.log_jacobian(declared) + math::ln(scale);
            }
            (None, Some(_)) => {}
            _ => {
                return Err(MantraError::Validation(format!(
                    "subject {}'s FREM covariate {} must be a number or a declared missing state",
                    subject.subject.0, covariate.covariate.0
                )))
            }
        }
    }
    Ok(Some(binding))
}

/// Attaches a FREM plan's objective declaration to a population evaluation (issue #212).
pub(crate) fn declare_frem_objective(
    model: &ExecutableModelPlan,
    evaluation: &mut crate::PopulationEvaluation,
) {
    let Some(block) = model.frem() else {
        return;
    };
    let mut declaration = block.objective_declaration();
    declaration.covariate_density_nll = evaluation
        .subjects
        .iter()
        .map(|subject| subject.covariate_density_nll)
        .sum();
    evaluation.frem = Some(Box::new(declaration));
}

/// The schema of a [`FremSimulationReport`].
pub const FREM_SIMULATION_REPORT_SCHEMA: &str = "mantra.frem-simulation-report/v1alpha1";

/// Which experiment a FREM simulation runs (issue #212). Neither is a default: the two answer
/// different questions, and a report always says which it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FremSimulationExperiment {
    /// The joint model: each subject's response effects and covariate coordinates drawn
    /// together, `w ~ N(0, I)`, `eta = Lee w`, `z = mu + Lze w + Lzz u`, `c = h^-1(z)`; the
    /// covariates the events record are not read, and the drawn ones are reported.
    Joint,
    /// The response model given each subject's recorded covariates: `eta | z_O`, the Gaussian
    /// conditional `N(B_O (z_O - mu_O), V_O)` of the joint block (`w` from its posterior given
    /// `z_O`), a subject with every covariate missing drawing from the marginal `N(0, Omega)`.
    ConditionalOnRecordedCovariates,
}

impl FremSimulationExperiment {
    pub fn description(self) -> &'static str {
        match self {
            Self::Joint => {
                "joint: response effects and covariate coordinates drawn from the joint block; \
                 recorded covariates not read"
            }
            Self::ConditionalOnRecordedCovariates => {
                "conditional: response effects drawn from their conditional distribution given \
                 each subject's recorded covariates (marginal where none is recorded)"
            }
        }
    }
}

/// One simulated covariate value of a joint FREM simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulatedFremCovariate {
    pub replicate: usize,
    pub subject: SubjectId,
    pub covariate: SemanticId,
    /// In the model's declared unit for the covariate.
    pub value: f64,
    pub unit: Unit,
    /// Its Gaussian coordinate `z = h(c)`; an ordinal covariate's latent coordinate.
    pub coordinate: f64,
    /// An ordinal covariate's level (issue #302): the interval of its thresholds the latent
    /// coordinate fell in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
}

/// The most rejection draws a conditional simulation takes for a subject's recorded ordinal
/// levels (issue #302) before it counts the draw as failed.
const ORDINAL_REJECTION_LIMIT: usize = 100_000;

/// One simulated subject's cell of a FREM plan's categorical covariates (issue #302): drawn
/// from the cell probabilities in the joint experiment, and in the conditional one the recorded
/// cell, or where a category is missing, a draw from the cells its recorded covariates allow
/// with their posterior probabilities given its recorded covariates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulatedFremCell {
    pub replicate: usize,
    pub subject: SubjectId,
    /// Each categorical covariate's level.
    pub levels: std::collections::BTreeMap<String, String>,
    /// Whether the cell was drawn (as against read from the subject's records).
    pub drawn: bool,
}

/// A FREM simulation: the experiment it ran, the response records, and for the joint experiment
/// the covariates drawn with them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremSimulationReport {
    pub schema_version: String,
    pub experiment: FremSimulationExperiment,
    pub experiment_description: String,
    pub simulation: SimulationReport,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<SimulatedFremCovariate>,
    /// Each simulated subject's cell of the categorical covariates (issue #302).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cells: Vec<SimulatedFremCell>,
}

/// What a simulation of a FREM model drew beside its records (issue #512), and the experiment it
/// ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremSimulation {
    pub experiment: FremSimulationExperiment,
    pub experiment_description: String,
    /// The covariates the joint experiment drew, by replicate and subject.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<SimulatedFremCovariate>,
    /// Each simulated subject's cell of the categorical covariates (issue #302).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cells: Vec<SimulatedFremCell>,
}

/// The cell a simulated subject is in (issue #302): the plan bound to it, and its record. A
/// plan without categorical covariates is returned as it is.
fn simulated_cell(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    experiment: FremSimulationExperiment,
    stream: &dyn Fn(&str) -> KeyedRng,
) -> Result<(ExecutableModelPlan, Option<SimulatedFremCell>)> {
    let (Some(categories), Some(mixture)) = (
        model.frem().and_then(|block| block.categories.as_ref()),
        model.population_mixture.as_ref(),
    ) else {
        return Ok((model.clone(), None));
    };
    let weights = mixture.weights.values();
    let candidates: Vec<usize> = match experiment {
        FremSimulationExperiment::Joint => (0..mixture.classes.len()).collect(),
        FremSimulationExperiment::ConditionalOnRecordedCovariates => {
            admissible_classes(model, subject)?
        }
    };
    // Each candidate's weight: its probability, and in the conditional experiment times the
    // density of the subject's recorded continuous covariates in it.
    let mut log_weights = Vec::with_capacity(candidates.len());
    for &class in &candidates {
        let mut log_weight = math::ln(weights[class]);
        if experiment == FremSimulationExperiment::ConditionalOnRecordedCovariates
            && candidates.len() > 1
        {
            let bound = crate::bind_mixture_class(model, &mixture.classes[class])?;
            let bound =
                crate::covariates::bind_subject_covariates(&bound, subject)?.unwrap_or(bound);
            log_weight -= bound
                .frem_covariate_density_nll()?
                .expect("a FREM plan has a covariate density");
        }
        log_weights.push(log_weight);
    }
    let chosen = if candidates.len() == 1 {
        candidates[0]
    } else {
        let max = log_weights
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let probabilities: Vec<f64> = log_weights.iter().map(|l| math::exp(l - max)).collect();
        let total: f64 = probabilities.iter().sum();
        let u = stream("frem_cell").sample_uniform() * total;
        let mut cumulative = 0.0;
        let mut chosen = candidates[candidates.len() - 1];
        for (&class, p) in candidates.iter().zip(&probabilities) {
            cumulative += p;
            if u < cumulative {
                chosen = class;
                break;
            }
        }
        chosen
    };
    let record = SimulatedFremCell {
        replicate,
        subject: subject.subject.clone(),
        levels: categories
            .covariates
            .iter()
            .zip(&categories.cells[chosen])
            .map(|(c, &level)| (c.covariate.0.clone(), c.levels[level].clone()))
            .collect(),
        drawn: candidates.len() > 1,
    };
    Ok((
        crate::bind_mixture_class(model, &mixture.classes[chosen])?,
        Some(record),
    ))
}

/// A subject's whitened effects `w` (`eta = Lee w`) given its recorded continuous covariates:
/// Gaussian, of precision `P = I + M'M` and mean `P^-1 M'b`.
pub(crate) struct ConditionalEffects {
    pub mean: Vec<f64>,
    precision: Vec<Vec<f64>>,
    /// `P = L L'`.
    precision_lower: Vec<Vec<f64>>,
}

impl ConditionalEffects {
    pub(crate) fn of(term: &mantra_model::frem::FremSubjectTerm, q: usize) -> Result<Self> {
        let mut precision = term.hessian(q);
        for (i, row) in precision.iter_mut().enumerate() {
            row[i] += 1.0;
        }
        let precision_lower = crate::cholesky(&precision)?;
        let target: Vec<f64> = (0..q)
            .map(|j| term.m.iter().zip(&term.b).map(|(row, b)| row[j] * b).sum())
            .collect();
        Ok(Self {
            mean: crate::solve_cholesky(&precision_lower, &target)?,
            precision,
            precision_lower,
        })
    }

    fn draw(&self, rng: &mut KeyedRng) -> Vec<f64> {
        let (q, lower) = (self.mean.len(), &self.precision_lower);
        // `L^-T xi`, by back substitution.
        let xi = rng.sample_standard_normal_vector(q);
        let mut x = vec![0.0; q];
        for i in (0..q).rev() {
            let tail: f64 = (i + 1..q).map(|k| lower[k][i] * x[k]).sum();
            x[i] = (xi[i] - tail) / lower[i][i];
        }
        self.mean.iter().zip(&x).map(|(m, x)| m + x).collect()
    }

    /// The mean of `w` given the recorded ordinal levels as well (issue #512). Given the
    /// continuous covariates the latents are `N(m, C)`, `m = a + D mean` and
    /// `C = Sigma + D P^-1 D'`, and `E[w | l] = mean + P^-1 D' C^-1 (l - m)`; the mean of a normal
    /// law cut to a rectangle is `m + C g`, `g` the derivative of the rectangle's log-probability
    /// in `m`, so `E[w | levels] = mean + P^-1 D' g`, with no inverse of `C`.
    fn mean_given_levels(&self, term: &mantra_model::frem::OrdinalTerm) -> Result<Vec<f64>> {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        // `P^-1 D'`, a column for each latent.
        let gains = term
            .d
            .iter()
            .map(|row| crate::solve_cholesky(&self.precision_lower, row))
            .collect::<Result<Vec<_>>>()?;
        let means: Vec<f64> = term
            .a
            .iter()
            .zip(&term.d)
            .map(|(a, row)| a + dot(row, &self.mean))
            .collect();
        let sds: Vec<f64> = term
            .sds
            .iter()
            .zip(term.d.iter().zip(&gains))
            .map(|(sd, (row, gain))| (sd * sd + dot(row, gain)).sqrt())
            .collect();
        let rho = if means.len() == 2 {
            (term.rho * term.sds[0] * term.sds[1] + dot(&term.d[0], &gains[1])) / (sds[0] * sds[1])
        } else {
            0.0
        };
        let rectangle =
            mantra_model::frem_ordinal::RectangleNll::at(&means, &sds, rho, &term.bounds)?;
        let mut mean = self.mean.clone();
        for (gain, slope) in gains.iter().zip(&rectangle.gradient) {
            for (mean, gain) in mean.iter_mut().zip(gain) {
                *mean -= gain * slope;
            }
        }
        Ok(mean)
    }

    /// The lower Cholesky factor `K` of the covariance `P^-1`. Factoring `P` from its last row up
    /// gives `P = U U'` with `U` upper triangular, and `K = U^-T`; the covariance is never formed
    /// and factored again.
    pub(crate) fn covariance_lower(&self) -> Result<Vec<Vec<f64>>> {
        let q = self.mean.len();
        let turned: Vec<Vec<f64>> = (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| self.precision[q - 1 - i][q - 1 - j])
                    .collect()
            })
            .collect();
        let turned = crate::cholesky(&turned)?;
        // `U'`, lower triangular, with `U[i][j] = turned[q-1-i][q-1-j]`.
        let transposed = |i: usize, j: usize| turned[q - 1 - j][q - 1 - i];
        let columns: Vec<Vec<f64>> = (0..q)
            .map(|column| {
                let mut solved = vec![0.0; q];
                for i in column..q {
                    let unit = if i == column { 1.0 } else { 0.0 };
                    let known: f64 = (column..i).map(|k| transposed(i, k) * solved[k]).sum();
                    solved[i] = (unit - known) / transposed(i, i);
                }
                solved
            })
            .collect();
        Ok((0..q)
            .map(|i| columns.iter().map(|column| column[i]).collect())
            .collect())
    }
}

/// One replicate of `subject`'s records given its recorded covariates, by the simulation
/// `mantra frem simulate` runs under that experiment.
pub(crate) fn simulate_given_covariates(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
) -> Result<Vec<crate::simulate::SimulatedRecord>> {
    let config = SimulationConfig {
        frem_experiment: Some(FremSimulationExperiment::ConditionalOnRecordedCovariates),
        ..config.clone()
    };
    crate::simulate::simulate_subject_stochastic(model, subject, replicate, &config)
}

/// The experiment a draw of `model` runs (issue #512): required by name of a FREM plan, whose
/// covariates are random variables of the model, and refused of any other.
pub fn experiment_for(
    model: &ExecutableModelPlan,
    declared: Option<FremSimulationExperiment>,
) -> Result<Option<FremSimulationExperiment>> {
    match (model.frem().is_some(), declared) {
        (true, None) => Err(MantraError::Validation(
            "this model's covariates are modelled jointly with its random effects (FREM), so a \
             draw of a subject has to say which question it answers; name the experiment: `joint` \
             draws the effects and the covariates together and does not read the recorded ones, \
             `conditional` draws the effects given each subject's recorded covariates"
                .into(),
        )),
        (false, Some(_)) => Err(MantraError::Validation(
            "an experiment (`joint` or `conditional`) names how a FREM model's covariates are \
             treated, and this model has none"
                .into(),
        )),
        (_, declared) => Ok(declared),
    }
}

/// `model` in the cell `subject`'s recorded categories put it in (issue #512), for a read at
/// effects that are given and not drawn; the plan itself where the model has no categorical
/// covariate. A subject with a category missing has a curve in every cell its records allow and
/// none of its own, and is refused by name.
pub(crate) fn recorded_cell<'a>(
    model: &'a ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<std::borrow::Cow<'a, ExecutableModelPlan>> {
    let (Some(categories), Some(mixture)) = (
        model.frem().and_then(|block| block.categories.as_ref()),
        model.population_mixture.as_ref(),
    ) else {
        return Ok(std::borrow::Cow::Borrowed(model));
    };
    if let [cell] = admissible_classes(model, subject)?[..] {
        return Ok(std::borrow::Cow::Owned(crate::bind_mixture_class(
            model,
            &mixture.classes[cell],
        )?));
    }
    let missing: Vec<&str> = categories
        .covariates
        .iter()
        .zip(subject_categories(categories, subject)?)
        .filter(|(_, level)| level.is_none())
        .map(|(covariate, _)| covariate.covariate.0.as_str())
        .collect();
    Err(MantraError::Unsupported(format!(
        "subject {} has no recorded {}, so it has a curve in each cell its records allow and none \
         of its own; a simulation or a `population` metric request under a named experiment draws \
         its cell, and `mantra classify` gives the probability of each",
        subject.subject.0,
        missing.join(" or ")
    )))
}

/// The plan and response effects a subject's one curve without draws is read at (issue #512):
/// every effect zero for the joint experiment, and for the conditional one their mean given the
/// subject's recorded covariates.
pub fn effects_without_draws(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    experiment: FremSimulationExperiment,
) -> Result<(ExecutableModelPlan, Vec<f64>)> {
    let bound = match experiment {
        FremSimulationExperiment::Joint => {
            crate::reject_unassigned_cell(model, "a simulation without draws")?;
            return Ok((model.clone(), vec![0.0; model.eta_dimension()]));
        }
        FremSimulationExperiment::ConditionalOnRecordedCovariates => recorded_cell(model, subject)?,
    };
    let drawn = draw_subject(&bound, subject, 0, false, experiment, &|_| {
        unreachable!("a recorded cell and no random effects draw nothing")
    })?;
    Ok((drawn.model, drawn.eta))
}

/// One subject of a FREM plan drawn under a named experiment: the plan in its cell, with its
/// recorded covariates bound where the experiment reads them, its response effects, and what was
/// drawn beside them.
pub(crate) struct SubjectDraw {
    pub(crate) model: ExecutableModelPlan,
    pub(crate) eta: Vec<f64>,
    pub(crate) covariates: Vec<SimulatedFremCovariate>,
    pub(crate) cell: Option<SimulatedFremCell>,
}

/// Draws one subject. `stream(name)` is the draw's stream `random_effects`, `frem_covariates`,
/// `frem_cell` or `frem_latents`, each read by one part of the draw alone.
pub(crate) fn draw_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    draws: bool,
    experiment: FremSimulationExperiment,
    stream: &dyn Fn(&str) -> KeyedRng,
) -> Result<SubjectDraw> {
    let block = model
        .frem()
        .ok_or_else(|| MantraError::Validation("not a FREM plan".into()))?;
    let q = block.response_dimension;
    let lee = model.omega_lower()?.to_vec();
    // A categorical section's cell (issue #302): every draw below is the cell's, whose means the
    // shifts move; the response effects drawn are within the cell, `eta'`.
    let (cell_model, cell) = simulated_cell(model, subject, replicate, experiment, stream)?;
    let model = &cell_model;
    match experiment {
        FremSimulationExperiment::Joint => {
            let w = if draws {
                stream("random_effects").sample_standard_normal_vector(q)
            } else {
                vec![0.0; q]
            };
            let k = block.dimension();
            let u = if draws {
                stream("frem_covariates").sample_standard_normal_vector(k)
            } else {
                vec![0.0; k]
            };
            let eta: Vec<f64> = (0..q)
                .map(|i| (0..=i).map(|j| lee[i][j] * w[j]).sum())
                .collect();
            let mut covariates = Vec::with_capacity(k);
            let means = model
                .frem_cell_means()?
                .expect("a FREM plan has covariate means");
            for (index, covariate) in block.covariates.iter().enumerate() {
                let row = &block.rows[index];
                let coordinate = means[index]
                    + (0..q).map(|j| row[j] * w[j]).sum::<f64>()
                    + (0..k).map(|c| row[q + c] * u[c]).sum::<f64>();
                let level = covariate.ordinal.as_ref().map(|ordinal| {
                    let index = ordinal
                        .values
                        .iter()
                        .filter(|tau| coordinate > **tau)
                        .count();
                    ordinal.levels[index].clone()
                });
                covariates.push(SimulatedFremCovariate {
                    replicate,
                    subject: subject.subject.clone(),
                    covariate: covariate.covariate.clone(),
                    value: covariate.transform.value(coordinate),
                    unit: covariate.unit.clone(),
                    coordinate,
                    level,
                });
            }
            Ok(SubjectDraw {
                model: cell_model,
                eta,
                covariates,
                cell,
            })
        }
        FremSimulationExperiment::ConditionalOnRecordedCovariates => {
            let bound = crate::covariates::bind_subject_covariates(model, subject)?
                .unwrap_or_else(|| model.clone());
            let term = bound
                .frem_subject_term()?
                .expect("a FREM plan has a subject term");
            let conditional = ConditionalEffects::of(&term, q)?;
            let w = match (&term.ordinal, draws) {
                (None, false) => conditional.mean.clone(),
                (Some(ordinal), false) => conditional.mean_given_levels(ordinal)?,
                (None, true) => conditional.draw(&mut stream("random_effects")),
                // Recorded ordinal levels (issue #302): `w` and the latents are drawn given the
                // continuous covariates until the latents fall in the levels' rectangle, which
                // draws `w` given every recorded covariate exactly.
                (Some(ordinal), true) => {
                    let mut rng = stream("random_effects");
                    let mut latent_rng = stream("frem_latents");
                    let mut accepted = None;
                    for _ in 0..ORDINAL_REJECTION_LIMIT {
                        let w = conditional.draw(&mut rng);
                        let means: Vec<f64> = ordinal
                            .a
                            .iter()
                            .zip(&ordinal.d)
                            .map(|(a, row)| a + row.iter().zip(&w).map(|(d, w)| d * w).sum::<f64>())
                            .collect();
                        let u = latent_rng.sample_standard_normal_vector(means.len());
                        let latents: Vec<f64> = if means.len() == 2 {
                            let r = (1.0 - ordinal.rho * ordinal.rho).sqrt();
                            vec![
                                means[0] + ordinal.sds[0] * u[0],
                                means[1] + ordinal.sds[1] * (ordinal.rho * u[0] + r * u[1]),
                            ]
                        } else {
                            vec![means[0] + ordinal.sds[0] * u[0]]
                        };
                        let inside =
                            latents
                                .iter()
                                .zip(&ordinal.bounds)
                                .all(|(l, (lower, upper))| {
                                    lower.is_none_or(|lower| *l > lower)
                                        && upper.is_none_or(|upper| *l <= upper)
                                });
                        if inside {
                            accepted = Some(w);
                            break;
                        }
                    }
                    accepted.ok_or_else(|| {
                        MantraError::Numerical(format!(
                            "no draw of subject {}'s random effects reached its recorded ordinal \
                             levels in {ORDINAL_REJECTION_LIMIT} tries",
                            subject.subject.0
                        ))
                    })?
                }
            };
            let eta: Vec<f64> = (0..q)
                .map(|i| (0..=i).map(|j| lee[i][j] * w[j]).sum())
                .collect();
            Ok(SubjectDraw {
                model: bound,
                eta,
                covariates: Vec::new(),
                cell,
            })
        }
    }
}

/// A FREM plan's population simulation under a named experiment (issue #212). The plan must be
/// bound to the population's declarations for the conditional experiment. Failures stay in the
/// report, counted, where the config captures them.
pub fn simulate_frem(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
    experiment: FremSimulationExperiment,
) -> Result<FremSimulationReport> {
    if model.frem().is_none() {
        return Err(MantraError::Validation(
            "a FREM simulation needs a FREM plan".into(),
        ));
    }
    let config = SimulationConfig {
        frem_experiment: Some(experiment),
        ..config.clone()
    };
    let mut simulation = crate::simulate::simulate_population_stochastic(
        model, population, &config, policy, model_hash,
    )?;
    let drawn = simulation
        .frem
        .take()
        .expect("a simulation of a FREM plan says what it drew");
    Ok(FremSimulationReport {
        schema_version: FREM_SIMULATION_REPORT_SCHEMA.into(),
        experiment,
        experiment_description: drawn.experiment_description,
        simulation,
        covariates: drawn.covariates,
        cells: drawn.cells,
    })
}
