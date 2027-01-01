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
//! the estimate, unchanged. Period effects (issue #494) are carried the same way, `N(0, Rho)` in a
//! copy for each period of a subject, and a plan that has them reads every copy through an
//! indicator: a period opens inside one occasion, which no lumped rule says.
//!
//! The sampler, the importance weights, the shared M-step (its `same`-replica update pools the
//! copies' moments into `Pi`) and the closing evaluation then read an ordinary plan, and the result
//! is written back in the package's own form. The two plans must be one model, and that is checked
//! rather than assumed: before any work every subject's records are scored by the occasion
//! evaluator and by the lowered plan at latent vectors that tell the occasions apart, and a
//! difference refuses the plan by name.

use std::collections::BTreeSet;

use mantra_data::{
    DeclaredValueType, EventKind, EventRecord, MissingnessDeclaration, SegmentedPopulation,
    SeriesDeclaration, SeriesValue,
};
use mantra_engine::occasions::{
    build_subject_schedules_with_period, SubjectOccasionSchedule, SubjectPeriodSchedule,
};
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
    /// The most periods of any subject, zero without a period block.
    pub(crate) periods: usize,
    source: ExecutableModelPlan,
    /// Where the plan has group-level effects: its groups as the units of the form (issue #494).
    units: Option<GroupUnits>,
}

/// A level nested in the subject: its effects have a copy for each of its groups.
#[derive(Clone, Copy, PartialEq)]
enum Nested {
    Occasion,
    Period,
}

impl Nested {
    fn name(self) -> &'static str {
        match self {
            Self::Occasion => "occasion",
            Self::Period => "period",
        }
    }

    fn copy(self, effect: &SemanticId, group: usize) -> SemanticId {
        SemanticId(format!("{}__{}_{}", effect.0, self.name(), group + 1))
    }

    fn indicator(self, group: usize) -> SemanticId {
        SemanticId(format!("{}_{}__in_force", self.name(), group + 1))
    }

    /// The level's block in `model`.
    fn block(self, model: &ScientificModel) -> Result<usize> {
        let at = model.random_effects.iter().position(|b| match b.level {
            RandomEffectLevel::Occasion(_) => self == Self::Occasion,
            RandomEffectLevel::Period(_) => self == Self::Period,
            _ => false,
        });
        at.ok_or_else(|| {
            MantraError::Validation(format!("the model has no {}-level block", self.name()))
        })
    }
}

/// A subject's occasions, and its periods where the plan has any.
type Schedules = (SubjectOccasionSchedule, Option<SubjectPeriodSchedule>);

fn periods_of(schedules: &Schedules) -> usize {
    let (_, periods) = schedules;
    periods
        .as_ref()
        .map_or(0, SubjectPeriodSchedule::group_count)
}

/// Every read of one of a level's effects in a JSON tree replaced by the sum of its copies, each
/// times its indicator where the plan reads them (`lumped` masks the copies out of force instead).
fn rewrite(value: &mut Value, level: Nested, kappas: &[SemanticId], groups: usize, lumped: bool) {
    let kappa = match (value.get("op"), value.get("id")) {
        (Some(op), Some(id)) if op == "random_effect" => kappas.iter().find(|k| *id == *k.0),
        _ => None,
    };
    if let Some(kappa) = kappa {
        let mut terms: Vec<Value> = (0..groups)
            .map(|group| {
                let copy = json!({"op": "random_effect", "id": level.copy(kappa, group)});
                if lumped {
                    copy
                } else {
                    json!({"op": "multiply", "args": [
                        {"op": "covariate", "id": level.indicator(group)}, copy,
                    ]})
                }
            })
            .collect();
        // The grammar's sum has at least two terms, and a population may have one occasion each.
        *value = if terms.len() == 1 {
            terms.remove(0)
        } else {
            json!({"op": "add", "args": terms})
        };
        return;
    }
    match value {
        Value::Array(items) => items
            .iter_mut()
            .for_each(|v| rewrite(v, level, kappas, groups, lumped)),
        Value::Object(map) => map
            .values_mut()
            .for_each(|v| rewrite(v, level, kappas, groups, lumped)),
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
                group_etas: (0..groups)
                    .map(|g| Nested::Occasion.copy(kappa, g))
                    .collect(),
            })
        })
        .collect()
}

fn lowered_model(
    plan: &ExecutableModelPlan,
    rule: &OccasionRule,
    groups: usize,
    periods: usize,
    lumped: bool,
) -> Result<ScientificModel> {
    let mut model = plan.model.clone();
    let (subject, occasion) = blocks(&model)?;
    // Each nested level with its block, its copies and the factor they share, in the order of the
    // plan's own coordinates.
    let mut levels = vec![(Nested::Occasion, occasion, groups, plan.pi_lower()?)];
    if plan.period_block.is_some() {
        let block = Nested::Period.block(&model)?;
        levels.push((Nested::Period, block, periods, plan.rho_lower()?));
    }
    let levels: Vec<_> = (levels.into_iter())
        .map(|(level, at, copies, lower)| (level, model.random_effects[at].clone(), copies, lower))
        .collect();

    let mut parts: Vec<&[Vec<f64>]> = vec![plan.omega_lower()?];
    let block = &mut model.random_effects[subject];
    let mut structure = groups_of(block);
    for (level, nested, copies, lower) in &levels {
        let copy = |ids: &[SemanticId], g: usize| -> Vec<SemanticId> {
            ids.iter().map(|id| level.copy(id, g)).collect()
        };
        for g in 0..*copies {
            parts.push(*lower);
            structure.extend(groups_of(nested).iter().map(|members| copy(members, g)));
            block.effects.extend(copy(&nested.effects, g));
        }
        if *copies > 1 {
            block.same.push(CovarianceReplicationGroup {
                source: copy(&nested.effects, 0),
                replicas: (1..*copies).map(|g| copy(&nested.effects, g)).collect(),
            });
        }
    }
    let lower = stacked(&parts);
    block.covariance = mantra_model::covariance_from_lower(&lower);
    block.covariance_cholesky = Some(lower);
    block.structure = Some(CovarianceStructure::BlockDiagonal { blocks: structure });
    model.random_effects.retain(|block| {
        !matches!(
            block.level,
            RandomEffectLevel::Occasion(_) | RandomEffectLevel::Period(_)
        )
    });
    if lumped {
        let kappas = &levels[0].1.effects;
        // Beside what the model declares itself (issue #512), under the same rule.
        (model.iov_lumped).extend(lumped_declarations(&plan.model, kappas, rule, groups)?);
    } else {
        for (level, _, copies, _) in &levels {
            model
                .covariates
                .extend((0..*copies).map(|g| CovariateDeclaration {
                    id: level.indicator(g),
                    imputation: SeriesImputation::StepForward,
                }));
        }
    }
    let mut value = serde_json::to_value(&model)
        .map_err(|e| MantraError::Validation(format!("an occasion model as JSON: {e}")))?;
    for (level, nested, copies, _) in &levels {
        rewrite(&mut value, *level, &nested.effects, *copies, lumped);
    }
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
    schedules: &[Schedules],
    groups: usize,
    periods: usize,
) -> SegmentedPopulation {
    let mut out = population.clone();
    let indicators: Vec<(Nested, usize)> = (0..groups)
        .map(|g| (Nested::Occasion, g))
        .chain((0..periods).map(|p| (Nested::Period, p)))
        .collect();
    for (level, g) in &indicators {
        out.declarations.series.push(SeriesDeclaration {
            id: level.indicator(*g).0,
            value: DeclaredValueType::Numeric {
                unit: "1".into(),
                lower: Some(0.0),
                upper: Some(1.0),
            },
            missingness: MissingnessDeclaration::Forbidden,
        });
    }
    for (subject, (occasions, nested)) in out.subjects.iter_mut().zip(schedules) {
        // Each record's occasion and period.
        let own: Vec<(usize, usize)> = (occasions.record_group.iter().enumerate())
            .map(|(i, &group)| {
                (
                    group,
                    nested.as_ref().map_or(0, |p| p.record_period_group[i]),
                )
            })
            .collect();
        let mut events = Vec::with_capacity(subject.events.len() + indicators.len());
        // The first occasion a kernel executes is in force from the subject's first record.
        let mut active = None;
        let first = subject
            .events
            .iter()
            .zip(&own)
            .find(|(record, _)| executes(&record.event))
            .map(|(_, &group)| group);
        for (record, &own) in subject.events.iter().zip(&own) {
            let group = match active {
                None => first.unwrap_or(own),
                Some(active) if !executes(&record.event) => active,
                Some(_) => own,
            };
            if active != Some(group) {
                // The occasion's indicators take its first record's place in the event order.
                events.extend(indicators.iter().map(|&(level, g)| EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: record.subject.clone(),
                    time: record.time,
                    order: record.order,
                    source_row: record.source_row,
                    event: EventKind::SeriesEvent {
                        series: level.indicator(g).0,
                        value: Some(SeriesValue::Number(f64::from(u8::from(match level {
                            Nested::Occasion => g == group.0,
                            Nested::Period => g == group.1,
                        })))),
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
                periods: 0,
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
        if !plan.pi_held.is_empty()
            || !plan.pi_held_cells.is_empty()
            || !plan.rho_held.is_empty()
            || !plan.rho_held_cells.is_empty()
        {
            return refuse("a held occasion or period covariance is not carried to its replicas");
        }
        let Some(block) = &plan.occasion_block else {
            return Ok(None);
        };
        let rule = block.observed_rule(what)?;
        let schedules = mantra_exec::try_map(Axis::Subject, &population.subjects, |subject| {
            build_subject_schedules_with_period(plan, subject)
        })?;
        let groups = (schedules.iter())
            .map(|(occasions, _)| occasions.group_count())
            .max()
            .unwrap_or(0);
        let periods = schedules.iter().map(periods_of).max().unwrap_or(0);
        if groups == 0 {
            return refuse("no subject has an occasion");
        }
        let lumped = !solved(plan) && periods == 0;
        let mut lowered = lowered_model(plan, rule, groups, periods, lumped)?.compile()?;
        if let Some(request) = plan.held_parameter_request() {
            let held = mantra_model::held::resolve_held_parameters(&lowered.model, &request)?;
            lowered = lowered.with_held_parameters(&held)?;
        }
        let population = if lumped {
            population.clone()
        } else {
            lowered_population(population, &schedules, groups, periods)
        };
        let lowered = mantra_engine::covariates::bind_series_backed_covariates(
            lowered,
            &population.declarations,
        )?;
        let found = Self {
            plan: lowered,
            population,
            groups,
            periods,
            source: plan.clone(),
            units: None,
        };
        found.check(&schedules, policy, what)?;
        Ok(Some(found))
    }

    /// Scores every subject's records through both plans.
    fn check(&self, schedules: &[Schedules], policy: &RuntimePolicy, what: &str) -> Result<()> {
        let solver = policy.generic_ode_solver;
        let agreement = agreement(&self.source, &self.plan);
        let all = spread(self.plan.omega_lower()?);
        let (q, r) = (self.source.eta_dimension(), self.source.kappa_dimension());
        let (first_period, s) = (q + r * self.groups, self.source.period_dimension());
        let indicators: BTreeSet<String> = (0..self.groups)
            .map(|g| Nested::Occasion.indicator(g).0)
            .chain((0..self.periods).map(|p| Nested::Period.indicator(p).0))
            .collect();
        let indices: Vec<usize> = (0..schedules.len()).collect();
        mantra_exec::try_map(Axis::Subject, &indices, |&i| -> Result<()> {
            // The events of the source population are the lowered ones without the indicators.
            let lowered = &self.population.subjects[i];
            let mut subject = lowered.clone();
            subject.events.retain(|record| {
                !matches!(&record.event, EventKind::SeriesEvent { series, .. }
                    if indicators.contains(series))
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
                let (occasions, periods) = &schedules[i];
                let mut read = latent[..q + r * occasions.group_count()].to_vec();
                let own_periods = s * periods_of(&schedules[i]);
                read.extend(&latent[first_period..first_period + own_periods]);
                let by_occasion =
                    mantra_engine::occasion_execution::occasion_aware_joint_observation_term_and_period(
                        &occasion,
                        &subject,
                        occasions,
                        periods.as_ref(),
                        &read,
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
        let s = self.source.period_dimension();
        let lower = match fitted.random_effects.first() {
            Some(block) if block.effects.len() == q + r * self.groups + s * self.periods => {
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
        let mut parts = vec![(subject, part(0, q)), (occasion, part(q, r))];
        if s > 0 {
            let first = q + r * self.groups;
            parts.push((Nested::Period.block(&model)?, part(first, s)));
        }
        for (block, factor) in parts {
            let block = &mut model.random_effects[block];
            block.covariance = mantra_model::covariance_from_lower(&factor);
            block.covariance_cholesky = Some(factor);
        }
        Ok(self.source.with_model_values(model)?.model.clone())
    }

    /// The form in one phrase.
    fn describe(&self) -> String {
        let periods = match self.periods {
            0 => String::new(),
            n => format!(" and one per period ({n} at most), each level"),
        };
        format!(
            "the plan's single-level form, an effect per occasion ({} at most){periods} with one \
             shared covariance",
            self.groups
        )
    }

    /// What a posterior sample says of the form it was drawn in: its population coordinates are
    /// the plan's own.
    pub(crate) fn sampling_note(&self) -> String {
        if let Some(units) = &self.units {
            return units.sampling_note();
        }
        format!(
            "the posterior was sampled on {}: retained effects are named by occasion, and a \
             subject's absent occasions are drawn from their prior",
            self.describe()
        )
    }

    /// What a result says of the form its stage ran on.
    pub(crate) fn note(&self) -> String {
        if let Some(units) = &self.units {
            return units.note();
        }
        format!(
            "the stage ran on {}: its coordinates and effects are named in that form, and a \
             subject's absent occasions are drawn from their prior",
            self.describe()
        )
    }
}
