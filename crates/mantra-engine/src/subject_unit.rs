//! Subjects that share a random effect, scored as one (issue #494).
//!
//! A group-level effect ties its members together: given the population parameters the independent
//! units of the likelihood are the groups, not the subjects. A stage that works on independent
//! subjects under one covariance block (a sampler, an EM stage, a variational bound) runs on such a
//! plan once each group is *one subject*: its latent vector holds the group's effects and every
//! member's own, `u = [eta_1; ..; eta_m; kappa_g]`, and its covariance block repeats the members' as
//! `same` replicas.
//!
//! What such a subject's records are given `u` is this module's:
//!
//! ```text
//! obs(theta, u) = sum_j obs_j(theta, u[P_j]),
//! ```
//!
//! each member scored by the ordinary single-level evaluator, on its own records and covariates,
//! with `P_j` the places of its effects in `u`. Every derivative is the members' own, placed by
//! `P_j`, so a plan has here whatever likelihood, kernel, clock or dose it has by itself.
//!
//! [`UnitForm`] holds the members and the plan they are scored on; a plan carries it in its binding
//! (`mantra_model::SubjectUnits`). The evaluators of an observation term ask [`of`] first, as they
//! ask for the process-noise law (`sde_kalman::applies`). A unit's own `SubjectEvents` only lists its
//! own record and its members': a kernel pass that reaches a list of several subjects' records
//! refuses it by name (`prepared::stream`), so a path that was not taught a unit fails and never
//! scores several subjects as one.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use mantra_data::SubjectEvents;
use mantra_exec::Axis;
use mantra_model::{
    DualNumber, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy, HigherOrderDual,
    SubjectUnits,
};
use mantra_types::{MantraError, Result, SubjectId};

use crate::objective_decomposition::EndpointTerms;
use crate::prepared::OwnedPopulation;
use crate::simulation_draws::{
    DrawsRequest, SimulationDraws, SubjectDraws, SIMULATION_DRAWS_SCHEMA,
};
use crate::{PredictionJointSecondOrderSensitivity, PredictionSensitivity, SubjectModeCarrier};

/// How many population points' member plans are kept: a sampler's chains and their proposals each
/// ask at a point of their own.
const POINTS_KEPT: usize = 16;

/// One level's draws in a population of units: how many there are, and how many free coordinates
/// their covariance has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelDraws {
    pub level: String,
    pub draws: usize,
    pub coordinates: usize,
}

/// One member of a unit: its place among the form's members, and where its effects are in the
/// unit's.
struct Member {
    index: usize,
    effects: Vec<usize>,
}

/// The member plan at one point of the population parameters, and bound to each member's
/// covariates by the first evaluation that asks.
struct AtPoint {
    key: Vec<u64>,
    plan: ExecutableModelPlan,
    bound: Vec<OnceLock<Option<ExecutableModelPlan>>>,
}

/// A member's records, and the places of its effects in its unit's vector.
pub type PlacedMember = (SubjectEvents, Vec<usize>);

/// The members of a population's units, and the plan each is scored on.
pub struct UnitForm {
    member: ExecutableModelPlan,
    members: OwnedPopulation,
    units: BTreeMap<SubjectId, Vec<Member>>,
    /// The length of a unit's latent vector.
    dimension: usize,
    levels: Vec<LevelDraws>,
    points: Mutex<VecDeque<Arc<AtPoint>>>,
}

impl UnitForm {
    /// `units` as `(unit, [(member's records, the places of its effects in the unit's vector)])`,
    /// each member scored on `member`, a single-level plan. `dimension` is the vector's length.
    pub fn new(
        member: ExecutableModelPlan,
        units: Vec<(SubjectId, Vec<PlacedMember>)>,
        dimension: usize,
        levels: Vec<LevelDraws>,
    ) -> Result<Self> {
        const WHAT: &str = "a unit of subjects";
        crate::reject_occasion_level_random_effects(&member, WHAT)?;
        crate::reject_group_level_random_effects(&member, WHAT)?;
        let q = member.eta_dimension();
        let mut records = Vec::new();
        let mut form = BTreeMap::new();
        for (unit, members) in units {
            let mut placed = Vec::with_capacity(members.len());
            for (subject, effects) in members {
                let mut distinct = effects.clone();
                distinct.sort_unstable();
                distinct.dedup();
                if effects.len() != q
                    || distinct.len() != q
                    || distinct.last().is_some_and(|&last| last >= dimension)
                {
                    return Err(MantraError::Validation(format!(
                        "{WHAT}: member {} of {} has {} effects placed at {effects:?} in a vector of \
                         {dimension}",
                        subject.subject.0, unit.0, q
                    )));
                }
                placed.push(Member {
                    index: records.len(),
                    effects,
                });
                records.push(subject);
            }
            if placed.is_empty() || form.insert(unit.clone(), placed).is_some() {
                return Err(MantraError::Validation(format!(
                    "{WHAT}: {} has no member, or is listed twice",
                    unit.0
                )));
            }
        }
        Ok(Self {
            member,
            members: OwnedPopulation::new(records),
            units: form,
            dimension,
            levels,
            points: Mutex::new(VecDeque::new()),
        })
    }

    /// `plan` with this form in its binding.
    pub fn bound_to(self, mut plan: ExecutableModelPlan) -> Result<ExecutableModelPlan> {
        if plan.eta_dimension() != self.dimension
            || plan.fixed_parameter_ids != self.member.fixed_parameter_ids
            || plan.residual_parameter_ids() != self.member.residual_parameter_ids()
        {
            return Err(MantraError::Validation(
                "a unit's plan and its members' have other population coordinates".into(),
            ));
        }
        plan.binding.units = Some(SubjectUnits(Arc::new(self)));
        Ok(plan)
    }

    /// The members of `unit`, in the order of its latent vector.
    pub fn members_of(&self, unit: &SubjectId) -> impl Iterator<Item = &SubjectEvents> {
        let members = self.units.get(unit).map(Vec::as_slice).unwrap_or_default();
        members
            .iter()
            .map(|member| &self.members.subjects()[member.index])
    }

    /// Each level's draws, the innermost first.
    pub fn levels(&self) -> &[LevelDraws] {
        &self.levels
    }

    /// The member plan at `plan`'s values.
    fn at(&self, plan: &ExecutableModelPlan) -> Result<Arc<AtPoint>> {
        let key: Vec<u64> = plan
            .model
            .parameters
            .iter()
            .map(|p| p.value.to_bits())
            .chain(plan.chart_scale.iter().flatten().map(|v| v.to_bits()))
            .collect();
        let kept = |points: &VecDeque<Arc<AtPoint>>| {
            points.iter().find(|point| point.key == key).map(Arc::clone)
        };
        if let Some(found) = kept(&self.points.lock().expect("a unit's points")) {
            return Ok(found);
        }
        let mut model = self.member.model.clone();
        for (own, given) in model.parameters.iter_mut().zip(&plan.model.parameters) {
            if own.id != given.id {
                return Err(MantraError::Validation(
                    "a unit's plan and its members' declare other parameters".into(),
                ));
            }
            own.value = given.value;
        }
        let mut member = self.member.with_model_values(model)?;
        if let Some(scale) = &plan.chart_scale {
            member = member.with_chart_scale(scale)?;
        }
        let made = Arc::new(AtPoint {
            key: key.clone(),
            plan: member,
            bound: self
                .members
                .subjects()
                .iter()
                .map(|_| OnceLock::new())
                .collect(),
        });
        let mut points = self.points.lock().expect("a unit's points");
        // Another thread may have made the same point meanwhile: the same plan.
        if let Some(found) = kept(&points) {
            return Ok(found);
        }
        points.push_front(Arc::clone(&made));
        points.truncate(POINTS_KEPT);
        Ok(made)
    }

    /// `work` of every member of `unit` at its part of `latent`, in the members' order, or the
    /// first failing member's error.
    fn over_members<R: Send>(
        &self,
        plan: &ExecutableModelPlan,
        unit: &SubjectEvents,
        latent: &[f64],
        work: impl Fn(&ExecutableModelPlan, &SubjectEvents, &[f64]) -> Result<R> + Sync + Send,
    ) -> Result<Vec<(R, &[usize])>> {
        let members = self.units.get(&unit.subject).ok_or_else(|| {
            MantraError::Validation(format!(
                "{} is not one of the units this plan was made for",
                unit.subject.0
            ))
        })?;
        if latent.len() != self.dimension {
            return Err(MantraError::Validation(format!(
                "a unit's latent vector has {} coordinates, and {} were given",
                self.dimension,
                latent.len()
            )));
        }
        let point = self.at(plan)?;
        let found = self.members.enter(|| {
            mantra_exec::try_map(Axis::Subject, members, |member| {
                let subject = &self.members.subjects()[member.index];
                let slot = &point.bound[member.index];
                let bound = match slot.get() {
                    Some(bound) => bound,
                    None => {
                        let bound =
                            crate::covariates::bind_subject_covariates(&point.plan, subject)?;
                        slot.get_or_init(|| bound)
                    }
                };
                let eta: Vec<f64> = member.effects.iter().map(|&at| latent[at]).collect();
                work(bound.as_ref().unwrap_or(&point.plan), subject, &eta)
            })
        })?;
        Ok(found
            .into_iter()
            .zip(members)
            .map(|(result, member)| (result, member.effects.as_slice()))
            .collect())
    }
}

/// The unit form `plan` carries, if its subjects are units.
pub fn of(plan: &ExecutableModelPlan) -> Option<&UnitForm> {
    let units = plan.binding.units.as_ref()?;
    units.0.downcast_ref()
}

/// Refuses, by name, a path that scores one subject's records in one pass: `who` names it. A no-op
/// for a plan whose subjects are subjects.
pub fn refuse(plan: &ExecutableModelPlan, who: &str) -> Result<()> {
    if plan.binding.units.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{who} reads one subject's records, and here each subject is a group whose members are \
             scored one by one"
        )));
    }
    Ok(())
}

/// The unit's observation term: the sum of its members'.
pub(crate) fn observation_nll(
    form: &UnitForm,
    plan: &ExecutableModelPlan,
    unit: &SubjectEvents,
    latent: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<f64> {
    let members = form.over_members(plan, unit, latent, |plan, subject, eta| {
        crate::observation_nll_at_eta(plan, subject, eta, solver)
    })?;
    Ok(members.iter().map(|(value, _)| value).sum())
}

/// Whether the unit's records have no density at `latent` because a member's zero-variance record is
/// far outside its model there ([`crate::zero_variance::is_zero_density`]), and every other member
/// has a value.
pub(crate) fn is_zero_density(
    form: &UnitForm,
    plan: &ExecutableModelPlan,
    unit: &SubjectEvents,
    latent: &[f64],
    solver: GenericOdeSolverPolicy,
) -> bool {
    form.over_members(plan, unit, latent, |plan, subject, eta| {
        crate::zero_variance::observation_nll_at_eta_or_zero_density(plan, subject, eta, solver)
    })
    .is_ok_and(|members| members.iter().any(|(value, _)| *value == f64::INFINITY))
}

/// The observation term's value, gradient and Hessian in the unit's latent vector.
pub(crate) fn mode_carrier(
    form: &UnitForm,
    plan: &ExecutableModelPlan,
    unit: &SubjectEvents,
    latent: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    let members = form.over_members(plan, unit, latent, |plan, subject, eta| {
        crate::observation_nll_gradient_hessian_internal(plan, subject, eta, solver)
    })?;
    let mut sum = Placed::new(latent.len());
    let mut predictions = Vec::new();
    let mut endpoints = Vec::with_capacity(members.len());
    for (carrier, effects) in members {
        sum.value += carrier.conditional_nll;
        sum.add_gradient(effects, &carrier.gradient);
        sum.add_hessian(effects, &carrier.hessian);
        predictions.extend(carrier.predictions);
        endpoints.push(carrier.endpoints);
    }
    Ok(SubjectModeCarrier {
        conditional_nll: sum.value,
        gradient: sum.gradient,
        hessian: sum.hessian,
        predictions,
        endpoints: EndpointTerms::of_members(plan.endpoints.len(), endpoints),
    })
}

/// A value, gradient and Hessian summed over members, each placed by its coordinates.
struct Placed {
    value: f64,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
}

impl Placed {
    fn new(n: usize) -> Self {
        Self {
            value: 0.0,
            gradient: vec![0.0; n],
            hessian: vec![vec![0.0; n]; n],
        }
    }

    fn add_gradient(&mut self, at: &[usize], gradient: &[f64]) {
        for (&i, value) in at.iter().zip(gradient) {
            self.gradient[i] += value;
        }
    }

    fn add_hessian(&mut self, at: &[usize], hessian: &[Vec<f64>]) {
        for (&i, row) in at.iter().zip(hessian) {
            for (&j, value) in at.iter().zip(row) {
                self.hessian[i][j] += value;
            }
        }
    }
}

/// Where a member's joint coordinates `[fixed; residual; eta]` are in its unit's.
fn joint_places(shared: usize, effects: &[usize]) -> Vec<usize> {
    (0..shared)
        .chain(effects.iter().map(|at| shared + at))
        .collect()
}

fn shared_dimension(plan: &ExecutableModelPlan) -> usize {
    plan.fixed_parameter_ids.len() + plan.residual_parameter_count()
}

/// The observation term's value, joint gradient and joint Hessian over `[fixed; residual; u]`.
pub(crate) fn joint_gradient_hessian(
    form: &UnitForm,
    plan: &ExecutableModelPlan,
    unit: &SubjectEvents,
    latent: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let shared = shared_dimension(plan);
    let mut sum = Placed::new(shared + latent.len());
    let members = form.over_members(plan, unit, latent, |plan, subject, eta| {
        crate::observation_nll_joint_gradient_hessian(plan, subject, eta, solver)
    })?;
    for ((value, gradient, hessian), effects) in members {
        let at = joint_places(shared, effects);
        sum.value += value;
        sum.add_gradient(&at, &gradient);
        sum.add_hessian(&at, &hessian);
    }
    Ok((sum.value, sum.gradient, sum.hessian))
}

/// The observation term's value and joint gradient over `[fixed; residual; u]`, each member's by
/// `pass`.
pub(crate) fn joint_gradient(
    form: &UnitForm,
    plan: &ExecutableModelPlan,
    unit: &SubjectEvents,
    latent: &[f64],
    pass: impl Fn(&ExecutableModelPlan, &SubjectEvents, &[f64]) -> Result<(f64, Vec<f64>)> + Sync + Send,
) -> Result<(f64, Vec<f64>)> {
    let shared = shared_dimension(plan);
    let mut value = 0.0;
    let mut gradient = vec![0.0; shared + latent.len()];
    for ((of_member, d), effects) in form.over_members(plan, unit, latent, pass)? {
        value += of_member;
        for (at, d) in joint_places(shared, effects).into_iter().zip(d) {
            gradient[at] += d;
        }
    }
    Ok((value, gradient))
}

/// The observation term through `max_order` over `[fixed; residual; u]`.
pub(crate) fn joint_derivatives(
    form: &UnitForm,
    plan: &ExecutableModelPlan,
    unit: &SubjectEvents,
    latent: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    solver: GenericOdeSolverPolicy,
) -> Result<HigherOrderDual> {
    let shared = shared_dimension(plan);
    let n = shared + latent.len();
    let members = form.over_members(plan, unit, latent, |plan, subject, eta| {
        crate::conditional_nll_joint_derivatives_through_order(
            plan, subject, eta, max_order, policy, solver,
        )
    })?;
    let mut sum: Option<HigherOrderDual> = None;
    for (of_member, effects) in members {
        let theta = of_member.d3.grading().theta_count();
        let placed = of_member.embed(&joint_places(shared, effects), n, theta);
        sum = Some(match sum.take() {
            Some(sum) => sum.add_owned(&placed),
            None => placed,
        });
    }
    sum.ok_or_else(|| MantraError::Validation(format!("{} has no member", unit.subject.0)))
}

/// `row` over a member's effects, in the unit's latent vector.
fn placed_row(row: &[f64], effects: &[usize], latent: usize) -> Vec<f64> {
    let mut placed = vec![0.0; latent];
    for (&at, value) in effects.iter().zip(row) {
        placed[at] = *value;
    }
    placed
}

/// Every member's records with their first derivatives over `[fixed; u]`, in the members' order.
pub(crate) fn prediction_sensitivities(
    form: &UnitForm,
    plan: &ExecutableModelPlan,
    unit: &SubjectEvents,
    latent: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionSensitivity>> {
    let members = form.over_members(plan, unit, latent, |plan, subject, eta| {
        crate::eta_first_order_sensitivities(plan, subject, eta, solver)
    })?;
    Ok(members
        .into_iter()
        .flat_map(|(rows, effects)| {
            rows.into_iter().map(move |row| PredictionSensitivity {
                eta_derivatives: placed_row(&row.eta_derivatives, effects, latent.len()),
                ..row
            })
        })
        .collect())
}

/// Every member's records with their derivatives through second order over `[fixed; u]`, in the
/// members' order. A record's derivatives in another member's effects are zero.
pub(crate) fn prediction_joint_second_order_sensitivities(
    form: &UnitForm,
    plan: &ExecutableModelPlan,
    unit: &SubjectEvents,
    latent: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionJointSecondOrderSensitivity>> {
    let fixed = plan.fixed_parameter_ids.len();
    let width = fixed + latent.len();
    let members = form.over_members(plan, unit, latent, |plan, subject, eta| {
        crate::simulate_subject_with_joint_second_order_sensitivities(plan, subject, eta, solver)
    })?;
    let mut records = Vec::new();
    for (rows, effects) in members {
        let at = joint_places(fixed, effects);
        for row in rows {
            let mut hessian = vec![vec![0.0; width]; width];
            for (&i, of_member) in at.iter().zip(&row.hessian) {
                hessian[i] = placed_row(of_member, &at, width);
            }
            records.push(PredictionJointSecondOrderSensitivity {
                gradient: placed_row(&row.gradient, &at, width),
                hessian,
                ..row
            });
        }
    }
    Ok(records)
}

/// One draw of the unit simulated: its latent vector once, supplied or from its covariance on the
/// unit's own stream, then `simulate` of every member at its part of it, given to the member as
/// supplied effects. A member's residual draws are keyed by its own id, as in a simulation of the
/// group-level plan.
pub(crate) fn simulated_members(
    form: &UnitForm,
    plan: &ExecutableModelPlan,
    unit: &SubjectEvents,
    replicate: usize,
    config: &crate::SimulationConfig,
    draws: Option<&DrawsRequest>,
    simulate: impl Fn(
            &ExecutableModelPlan,
            &SubjectEvents,
            &DrawsRequest,
        ) -> Result<Vec<crate::SimulatedRecord>>
        + Sync
        + Send,
) -> Result<Vec<crate::SimulatedRecord>> {
    let supplied = draws
        .and_then(|draws| draws.supplied.as_ref())
        .and_then(|supplied| supplied.subject(&unit.subject.0));
    if supplied.is_some_and(|supplied| !supplied.residuals.is_empty()) {
        return Err(MantraError::Unsupported(format!(
            "supplied residual draws name a subject's records, and {} is a group of subjects",
            unit.subject.0
        )));
    }
    let latent = match supplied.and_then(|supplied| supplied.eta(plan)) {
        Some(latent) => latent,
        None if config.with_random_effects => {
            let mut rng = crate::rng::KeyedRng::new(
                config.seed,
                config.run_id.as_deref(),
                replicate,
                &unit.subject.0,
                "random_effects",
            );
            crate::simulate::sample_eta(plan.omega_lower()?, &mut rng)
        }
        None => vec![0.0; plan.eta_dimension()],
    };
    let guard_reads = draws.map(|draws| draws.guard_reads).unwrap_or_default();
    let members = form.over_members(plan, unit, &latent, |plan, subject, eta| {
        // Who enters depends on the group's effects too, which one member cannot draw again.
        if crate::time_to_event::enters_from_origin(plan, subject) {
            return Err(MantraError::Unsupported(format!(
                "subject {}: entry law origin_population redraws a subject until it enters, and a \
                 group's members share its effects; simulate the fitted package",
                subject.subject.0
            )));
        }
        let effects = plan.eta_ids.iter().map(|id| id.0.clone());
        let own = DrawsRequest {
            guard_reads,
            supplied: Some(SimulationDraws {
                schema: SIMULATION_DRAWS_SCHEMA.into(),
                subjects: vec![SubjectDraws {
                    subject: subject.subject.0.clone(),
                    random_effects: effects.zip(eta.iter().copied()).collect(),
                    residuals: Vec::new(),
                }],
            }),
        };
        simulate(plan, subject, &own)
    })?;
    Ok(members
        .into_iter()
        .flat_map(|(records, _)| records)
        .collect())
}

/// The members' data information in the unit's latent vector.
pub(crate) fn eta_information(
    form: &UnitForm,
    plan: &ExecutableModelPlan,
    unit: &SubjectEvents,
    latent: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<Vec<f64>>> {
    let members = form.over_members(plan, unit, latent, |plan, subject, eta| {
        crate::subject_data_fisher_information(plan, subject, eta, solver)
    })?;
    let mut sum = Placed::new(latent.len());
    for (information, effects) in members {
        sum.add_hessian(effects, &information);
    }
    Ok(sum.hessian)
}
