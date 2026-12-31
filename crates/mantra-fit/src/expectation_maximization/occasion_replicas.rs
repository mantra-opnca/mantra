//! An occasion plan as the single-level plan the EM stages run on (issue #308).
//!
//! A subject's occasion effects `kappa_1, ..., kappa_G` are independent draws of one `N(0, Pi)`.
//! With `G` the largest number of occasion groups of any subject, the same law is a single-level
//! one: `G` copies of the occasion block beside the subject's effects, copies `2..G` `same`
//! replicas of the first, each read while its own occasion is in force. On the closed-form kernels
//! that is the grammar's own `iov_lumped` form (issue #183), whose switches are the engine's
//! occasion schedule. A `generic_ode` has no lumped path: there each copy is read through an
//! indicator, an event series written from the same schedule, which switches where the occasion
//! evaluator does, at the first dose, observation or reset of the occasion
//! (`occasions::lower_for_execution`) and not at a series record that only declares it. A subject
//! with fewer groups has copies no record reads, whose conditional law is their prior: the
//! complete data then hold effects that were never realized, which leaves the likelihood, and so
//! the estimate, unchanged.
//!
//! The sampler, the importance weights, the shared M-step (its `same`-replica update pools the
//! copies' moments into `Pi`) and the closing evaluation then read an ordinary plan, and the result
//! is written back in the package's own form. The two plans must be one model, and that is checked
//! rather than assumed: before any work every subject's records are scored by the occasion
//! evaluator and by the lowered plan at latent vectors that tell the occasions apart, and a
//! difference refuses the plan by name.

use mantra_data::{
    DeclaredValueType, EventKind, EventRecord, MissingnessDeclaration, SegmentedPopulation,
    SeriesDeclaration, SeriesValue,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_exec::Axis;
use mantra_model::{
    CovarianceReplicationGroup, CovarianceStructure, CovariateDeclaration, ExecutableModelPlan,
    IovLumpedDeclaration, OccasionRule, RandomEffectBlock, RandomEffectLevel, RuntimePolicy,
    ScientificModel, SemanticId, SeriesImputation,
};
use mantra_types::{MantraError, Result};
use serde_json::{json, Value};

use super::group_units::GroupUnits;

/// The relative difference between the two plans' observation terms above which they are not one
/// model: rounding for a closed form, the solver's own error for a `generic_ode`.
const CLOSED_FORM_AGREEMENT: f64 = 1e-9;
const SOLVER_AGREEMENT: f64 = 1e-4;

/// An occasion plan and population in single-level form.
pub(crate) struct OccasionReplicas {
    pub(crate) plan: ExecutableModelPlan,
    pub(crate) population: SegmentedPopulation,
    /// `G`.
    pub(crate) groups: usize,
    source: ExecutableModelPlan,
    /// Where the plan has group-level effects: its groups as the units of the form (issue #494).
    units: Option<GroupUnits>,
}

fn copy_of(kappa: &SemanticId, group: usize) -> SemanticId {
    SemanticId(format!("{}__occasion_{}", kappa.0, group + 1))
}

fn indicator(group: usize) -> SemanticId {
    SemanticId(format!("occasion_{}__in_force", group + 1))
}

/// Every read of an occasion effect in a JSON tree replaced by the sum of its copies, each times
/// its indicator where the plan reads them (`lumped` masks the copies out of force instead).
fn rewrite(value: &mut Value, kappas: &[SemanticId], groups: usize, lumped: bool) {
    let kappa = match (value.get("op"), value.get("id")) {
        (Some(op), Some(id)) if op == "random_effect" => kappas.iter().find(|k| *id == *k.0),
        _ => None,
    };
    if let Some(kappa) = kappa {
        let terms: Vec<Value> = (0..groups)
            .map(|group| {
                let copy = json!({"op": "random_effect", "id": copy_of(kappa, group)});
                if lumped {
                    copy
                } else {
                    json!({"op": "multiply", "args": [
                        {"op": "covariate", "id": indicator(group)}, copy,
                    ]})
                }
            })
            .collect();
        *value = json!({"op": "add", "args": terms});
        return;
    }
    match value {
        Value::Array(items) => items
            .iter_mut()
            .for_each(|v| rewrite(v, kappas, groups, lumped)),
        Value::Object(map) => map
            .values_mut()
            .for_each(|v| rewrite(v, kappas, groups, lumped)),
        _ => {}
    }
}

/// `blocks` on the diagonal of one lower-triangular matrix.
pub(super) fn stacked(blocks: &[&[Vec<f64>]]) -> Vec<Vec<f64>> {
    let n: usize = blocks.iter().map(|b| b.len()).sum();
    let mut out = vec![vec![0.0; n]; n];
    let mut offset = 0;
    for block in blocks {
        for (i, row) in block.iter().enumerate() {
            for (j, value) in row.iter().enumerate().take(block.len()) {
                out[offset + i][offset + j] = *value;
            }
        }
        offset += block.len();
    }
    out
}

pub(super) fn groups_of(block: &RandomEffectBlock) -> Vec<Vec<SemanticId>> {
    match &block.structure {
        Some(CovarianceStructure::BlockDiagonal { blocks }) => blocks.clone(),
        None => vec![block.effects.clone()],
    }
}

/// The occasion block and the subject block of a model that has both.
fn blocks(model: &ScientificModel) -> Result<(usize, usize)> {
    let position = |occasion: bool| {
        model.random_effects.iter().position(|b| match b.level {
            RandomEffectLevel::Subject => !occasion,
            RandomEffectLevel::Occasion(_) => occasion,
            _ => false,
        })
    };
    match (position(false), position(true)) {
        (Some(subject), Some(occasion)) => Ok((subject, occasion)),
        _ => Err(MantraError::Unsupported(
            "an occasion plan without subject-level effects has no block to replicate its \
             occasion effects in"
                .into(),
        )),
    }
}

/// Whether `value` reads the random effect `id`.
fn reads(value: &Value, id: &SemanticId) -> bool {
    match value {
        Value::Array(items) => items.iter().any(|v| reads(v, id)),
        Value::Object(map) => {
            (map.get("op").is_some_and(|op| op == "random_effect")
                && map.get("id").is_some_and(|found| *found == *id.0))
                || map.values().any(|v| reads(v, id))
        }
        _ => false,
    }
}

/// One `iov_lumped` declaration per occasion effect. A declaration names one parameter, and the
/// engine masks its effects wherever they are read.
fn lumped_declarations(
    model: &ScientificModel,
    kappas: &[SemanticId],
    rule: &OccasionRule,
    groups: usize,
) -> Result<Vec<IovLumpedDeclaration>> {
    let read: Vec<(SemanticId, Value)> = model
        .individual_parameters
        .iter()
        .map(|p| {
            serde_json::to_value(&p.expression)
                .map(|value| (p.id.clone(), value))
                .map_err(|e| MantraError::Validation(format!("an individual parameter: {e}")))
        })
        .collect::<Result<_>>()?;
    kappas
        .iter()
        .map(|kappa| {
            let Some((parameter, _)) = read.iter().find(|(_, value)| reads(value, kappa)) else {
                return Err(MantraError::Unsupported(format!(
                    "occasion effect {} is read by no individual parameter, so it has no lumped \
                     form",
                    kappa.0
                )));
            };
            Ok(IovLumpedDeclaration {
                id: SemanticId(format!("{}__by_occasion", kappa.0)),
                parameter: parameter.clone(),
                rule: rule.clone(),
                max_groups: groups,
                group_etas: (0..groups).map(|g| copy_of(kappa, g)).collect(),
            })
        })
        .collect()
}

fn lowered_model(
    plan: &ExecutableModelPlan,
    rule: &OccasionRule,
    groups: usize,
    lumped: bool,
) -> Result<ScientificModel> {
    let mut model = plan.model.clone();
    let (subject, occasion) = blocks(&model)?;
    let kappa_block = model.random_effects[occasion].clone();
    let kappas = kappa_block.effects.clone();
    let copies = |g: usize| -> Vec<SemanticId> { kappas.iter().map(|k| copy_of(k, g)).collect() };

    let (omega, pi) = (plan.omega_lower()?, plan.pi_lower()?);
    let mut parts: Vec<&[Vec<f64>]> = vec![omega];
    parts.extend((0..groups).map(|_| pi));
    let lower = stacked(&parts);

    let block = &mut model.random_effects[subject];
    let mut structure = groups_of(block);
    for g in 0..groups {
        structure.extend(
            groups_of(&kappa_block)
                .into_iter()
                .map(|members| members.iter().map(|k| copy_of(k, g)).collect::<Vec<_>>()),
        );
    }
    block.covariance = mantra_model::covariance_from_lower(&lower);
    block.covariance_cholesky = Some(lower);
    block.structure = Some(CovarianceStructure::BlockDiagonal { blocks: structure });
    for g in 0..groups {
        block.effects.extend(copies(g));
    }
    if groups > 1 {
        block.same.push(CovarianceReplicationGroup {
            source: copies(0),
            replicas: (1..groups).map(copies).collect(),
        });
    }
    model.random_effects.remove(occasion);
    if lumped {
        model.iov_lumped = lumped_declarations(&plan.model, &kappas, rule, groups)?;
    } else {
        for g in 0..groups {
            model.covariates.push(CovariateDeclaration {
                id: indicator(g),
                imputation: SeriesImputation::StepForward,
            });
        }
    }
    let mut value = serde_json::to_value(&model)
        .map_err(|e| MantraError::Validation(format!("an occasion model as JSON: {e}")))?;
    rewrite(&mut value, &kappas, groups, lumped);
    serde_json::from_value(value)
        .map_err(|e| MantraError::Validation(format!("a lowered occasion model: {e}")))
}

/// Whether a kernel executes the record. The others only declare a value.
fn executes(event: &EventKind) -> bool {
    !matches!(
        event,
        EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::CalendarOrigin { .. }
    )
}

fn lowered_population(
    population: &SegmentedPopulation,
    schedules: &[SubjectOccasionSchedule],
    groups: usize,
) -> SegmentedPopulation {
    let mut out = population.clone();
    for g in 0..groups {
        out.declarations.series.push(SeriesDeclaration {
            id: indicator(g).0,
            value: DeclaredValueType::Numeric {
                unit: "1".into(),
                lower: Some(0.0),
                upper: Some(1.0),
            },
            missingness: MissingnessDeclaration::Forbidden,
        });
    }
    for (subject, schedule) in out.subjects.iter_mut().zip(schedules) {
        let mut events = Vec::with_capacity(subject.events.len() + groups);
        // The first occasion a kernel executes is in force from the subject's first record.
        let mut active = None;
        let first = subject
            .events
            .iter()
            .zip(&schedule.record_group)
            .find(|(record, _)| executes(&record.event))
            .map(|(_, &group)| group);
        for (record, &own) in subject.events.iter().zip(&schedule.record_group) {
            let group = match active {
                None => first.unwrap_or(own),
                Some(active) if !executes(&record.event) => active,
                Some(_) => own,
            };
            if active != Some(group) {
                // The occasion's indicators take its first record's place in the event order.
                events.extend((0..groups).map(|g| EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: record.subject.clone(),
                    time: record.time,
                    order: record.order,
                    source_row: record.source_row,
                    event: EventKind::SeriesEvent {
                        series: indicator(g).0,
                        value: Some(SeriesValue::Number(f64::from(u8::from(g == group)))),
                        missing: None,
                    },
                }));
                active = Some(group);
            }
            events.push(record.clone());
        }
        out.total_records += events.len() - subject.events.len();
        subject.events = events;
    }
    out
}

/// Latent vectors that tell the occasions apart: `scale` prior standard deviations along each
/// coordinate, the sign and size by position.
pub(super) fn probe(standard_deviations: &[f64], scale: f64) -> Vec<f64> {
    standard_deviations
        .iter()
        .enumerate()
        .map(|(i, sd)| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            scale * sign * sd * (0.4 + 0.15 * (i % 5) as f64)
        })
        .collect()
}

/// Whether the plan's prediction is an ODE solver's.
fn solved(plan: &ExecutableModelPlan) -> bool {
    plan.model
        .components
        .iter()
        .any(|c| matches!(c, mantra_model::StructuralComponent::GenericOde { .. }))
}

/// Each effect's prior standard deviation, from the covariance's factor.
pub(super) fn spread(lower: &[Vec<f64>]) -> Vec<f64> {
    lower
        .iter()
        .map(|row| row.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect()
}

/// The relative difference two forms of one model may have.
pub(super) fn agreement(source: &ExecutableModelPlan, lowered: &ExecutableModelPlan) -> f64 {
    // Rules leave an occasion plan of a closed form on the integrator and its lumped form on the
    // kernel (issue #332): the two then differ by the solver's error.
    let integrated = |plan: &ExecutableModelPlan| {
        matches!(plan.kernel, mantra_model::CompiledComponent::GenericOde(_))
    };
    if solved(lowered) || integrated(source) || integrated(lowered) {
        SOLVER_AGREEMENT
    } else {
        CLOSED_FORM_AGREEMENT
    }
}

impl OccasionReplicas {
    /// `plan` and `population` in single-level form, or `None` where the plan has no occasion or
    /// group effects. Refused by name where the law is not one of independent observed occasions, and
    /// where the lowered plan does not score the records as the occasion evaluator does.
    pub(crate) fn of(
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        what: &str,
    ) -> Result<Option<Self>> {
        if let Some(units) = GroupUnits::of(plan, population, policy, what)? {
            return Ok(Some(Self {
                plan: units.plan.clone(),
                population: units.population.clone(),
                groups: 0,
                source: plan.clone(),
                units: Some(units),
            }));
        }
        if mantra_engine::latent_structure(plan, what)? != mantra_engine::LatentStructure::Occasion
        {
            return Ok(None);
        }
        let refuse = |why: &str| {
            Err(MantraError::Unsupported(format!(
                "{what}: this occasion plan has no single-level form: {why}"
            )))
        };
        if plan.period_block.is_some() {
            return refuse("its period effects are nested in its occasions");
        }
        if !plan.pi_held.is_empty() || !plan.pi_held_cells.is_empty() {
            return refuse("a held occasion covariance is not carried to its replicas");
        }
        let Some(block) = &plan.occasion_block else {
            return Ok(None);
        };
        let rule = block.observed_rule(what)?;
        let schedules = mantra_exec::try_map(Axis::Subject, &population.subjects, |subject| {
            build_subject_schedule(rule, subject)
        })?;
        let groups = schedules
            .iter()
            .map(SubjectOccasionSchedule::group_count)
            .max()
            .unwrap_or(0);
        if groups == 0 {
            return refuse("no subject has an occasion");
        }
        let lumped = !solved(plan);
        let mut lowered = lowered_model(plan, rule, groups, lumped)?.compile()?;
        if let Some(request) = plan.held_parameter_request() {
            let held = mantra_model::held::resolve_held_parameters(&lowered.model, &request)?;
            lowered = lowered.with_held_parameters(&held)?;
        }
        let population = if lumped {
            population.clone()
        } else {
            lowered_population(population, &schedules, groups)
        };
        let lowered = mantra_engine::covariates::bind_series_backed_covariates(
            lowered,
            &population.declarations,
        )?;
        let found = Self {
            plan: lowered,
            population,
            groups,
            source: plan.clone(),
            units: None,
        };
        found.check(&schedules, policy, what)?;
        Ok(Some(found))
    }

    /// Scores every subject's records through both plans.
    fn check(
        &self,
        schedules: &[SubjectOccasionSchedule],
        policy: &RuntimePolicy,
        what: &str,
    ) -> Result<()> {
        let solver = policy.generic_ode_solver;
        let agreement = agreement(&self.source, &self.plan);
        let all = spread(self.plan.omega_lower()?);
        let own = self.source.eta_ids.len() + self.source.pi_lower()?.len();
        let per_group = self.source.pi_lower()?.len();
        let indices: Vec<usize> = (0..schedules.len()).collect();
        mantra_exec::try_map(Axis::Subject, &indices, |&i| -> Result<()> {
            // The events of the source population are the lowered ones without the indicators.
            let lowered = &self.population.subjects[i];
            let mut subject = lowered.clone();
            subject.events.retain(|record| {
                !matches!(&record.event, EventKind::SeriesEvent { series, .. }
                    if (0..self.groups).any(|g| *series == indicator(g).0))
            });
            let bind = |plan: &ExecutableModelPlan, subject: &mantra_data::SubjectEvents| {
                Ok::<_, MantraError>(
                    mantra_engine::covariates::bind_subject_covariates(plan, subject)?
                        .unwrap_or_else(|| plan.clone()),
                )
            };
            let (occasion, single) = (bind(&self.source, &subject)?, bind(&self.plan, lowered)?);
            for scale in [0.0, 1.0] {
                let latent = probe(&all, scale);
                let read = own + (schedules[i].group_count() - 1) * per_group;
                let by_occasion =
                    mantra_engine::occasion_execution::occasion_aware_joint_observation_term_and_period(
                        &occasion,
                        &subject,
                        &schedules[i],
                        None,
                        &latent[..read],
                        solver,
                    )?
                    .0;
                let by_replica =
                    mantra_engine::observation_nll_at_eta(&single, lowered, &latent, solver)?;
                let size = by_occasion.abs().max(1.0);
                let apart = (by_occasion - by_replica).abs();
                if apart.is_nan() || apart > agreement * size {
                    return Err(MantraError::Unsupported(format!(
                        "{what}: this occasion plan has no single-level form: subject {}'s \
                         records score {by_occasion} by occasions and {by_replica} with an effect \
                         per occasion (a dose whose parameters outlive its occasion, for one)",
                        subject.subject.0
                    )));
                }
            }
            Ok(())
        })?;
        Ok(())
    }

    /// A fitted lowered model in the package's own form.
    pub(crate) fn restored(&self, fitted: &ScientificModel) -> Result<ScientificModel> {
        if let Some(units) = &self.units {
            return units.restored(fitted);
        }
        let mut model = self.source.model.clone();
        for parameter in &mut model.parameters {
            if let Some(found) = fitted.parameters.iter().find(|p| p.id == parameter.id) {
                parameter.value = found.value;
            }
        }
        let (subject, occasion) = blocks(&model)?;
        let (q, r) = (
            model.random_effects[subject].effects.len(),
            model.random_effects[occasion].effects.len(),
        );
        let lower = match fitted.random_effects.first() {
            Some(block) if block.effects.len() == q + r * self.groups => {
                match &block.covariance_cholesky {
                    Some(lower) => lower.clone(),
                    None => mantra_model::cholesky(&block.covariance)?,
                }
            }
            _ => {
                return Err(MantraError::Validation(
                    "a fitted model of other random effects than its lowered plan".into(),
                ))
            }
        };
        let part = |start: usize, n: usize| -> Vec<Vec<f64>> {
            (start..start + n)
                .map(|i| lower[i][start..start + n].to_vec())
                .collect()
        };
        for (block, factor) in [(subject, part(0, q)), (occasion, part(q, r))] {
            let block = &mut model.random_effects[block];
            block.covariance = mantra_model::covariance_from_lower(&factor);
            block.covariance_cholesky = Some(factor);
        }
        Ok(self.source.with_model_values(model)?.model.clone())
    }

    /// What a posterior sample says of the form it was drawn in: its population coordinates are
    /// the plan's own.
    pub(crate) fn sampling_note(&self) -> String {
        if let Some(units) = &self.units {
            return units.sampling_note();
        }
        format!(
            "the posterior was sampled on the plan's single-level form, an effect per occasion \
             ({} at most) with one shared covariance: retained effects are named by occasion, and \
             a subject's absent occasions are drawn from their prior",
            self.groups
        )
    }

    /// What a result says of the form its stage ran on.
    pub(crate) fn note(&self) -> String {
        if let Some(units) = &self.units {
            return units.note();
        }
        format!(
            "the stage ran on the plan's single-level form, an effect per occasion ({} at most) \
             with one shared covariance: its coordinates and effects are named in that form, and \
             a subject's absent occasions are drawn from their prior",
            self.groups
        )
    }
}
