//! Occasion-aware execution of the closed-form kernels beyond the one-compartment analytical one
//! (issue #100): Michaelis-Menten, zero-order elimination, `mammillary_linear` (direct and depot
//! dosing), `matrix_exponential` and `transit_absorption_linear` with an integer number of stages
//! (as an explicit stage chain, `crate::staged_absorption`).
//!
//! Each of those kernels already has one forward loop generic over the dual type `T`, which also
//! takes an [`OccasionDrive`]: the loop integrates the interval ending at an occasion or period
//! boundary under the outgoing pair's parameters and then reseeds parameters and baseline for the
//! incoming one. What differs between a value run and a derivative run is only how the per-(occasion
//! group, period group) parameter maps, baselines and dose contexts are *seeded*. A
//! [`LatentSeeder`] supplies those, so the value run and the second-order pass share the loop and
//! differ in their seeder alone: there is no second evaluator to drift from the first.
//!
//! The second-order seeder seeds each pair's maps at the pair's local `[fixed_log; eta; kappa;
//! period; group]` coordinate and embeds them into the subject's global width through the pair's
//! slot map. Embedding is a relabeling of derivative slots, which commutes with every operation a
//! jet supports, so embedding the maps before evaluating the kernel's individual parameters is the
//! same as embedding the evaluated parameters (the one-compartment pass embeds after; both are
//! exact). Carried state keeps its derivative with respect to every earlier occasion's kappa because
//! the whole loop runs at the one global width: this is the `Full` derivative scope. The truncated
//! scopes drop carried derivative blocks by per-kernel state bookkeeping that these loops do not
//! expose, and are an explicit rejection here.
//!
//! A series-backed covariate is a second kind of boundary (issue #245): the drive's `params` takes
//! the covariate values in force, the seeder overlays them onto the seeded `fixed` map, and a loop
//! that reads a series (only `mammillary_linear` among these kernels; binding rejects the rest)
//! reseeds the pair in force at each breakpoint.

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, ForwardValue, SecondOrderDual,
};
use mantra_types::{MantraError, Result, SemanticId};

use crate::carrier::{
    lower_dose_context, lower_initial, lower_map, run_second_order_raised, CarrierChoice,
    SecondOrderCarrier, SecondOrderPass,
};
use crate::dose_events::{self, DoseContext};
use crate::iov_lumped::OccasionPlans;
use crate::occasions::{
    period_slot_map_with_group, DoseContexts, OccasionDrive, SubjectOccasionSchedule,
    SubjectPeriodSchedule,
};
use crate::ode::{OccasionSecondOrderPass, OccasionSecondOrderRecord};
use crate::Prediction;

pub(crate) type Maps<T> = (BTreeMap<SemanticId, T>, BTreeMap<SemanticId, T>);

/// What a kernel loop needs seeded per (occasion group, period group).
pub(crate) trait LatentSeeder<T: DualNumber> {
    /// The seeded `fixed` and `random` maps, at the subject's width.
    fn maps(&self, group: usize, period: usize) -> Result<Maps<T>>;
    /// The declared baseline under the pair's seeds, evaluated at event time `time` (issue #303).
    fn baseline(
        &self,
        group: usize,
        period: usize,
        time: mantra_model::clocks::ClockInstant,
    ) -> Result<Vec<Option<T>>>;
    /// The dose-resolution context of an (occasion group, period group) pair (`None` without
    /// `dose_values`): a dose is resolved under its nominal record's pair (issue #197).
    fn context(&self, group: usize, period: usize) -> Result<Option<DoseContext<T>>>;
    /// A zero at the subject's width: the placeholder a loop's own parameters start from before the
    /// drive seeds the first pair.
    fn zero(&self) -> T;
    /// The plan the pair's individual parameters are evaluated against, when it is not the model
    /// itself (`iov_lumped` evaluates an inactive group against transform-masked definitions, with
    /// or without an occasion block beside it).
    fn plan(&self, _group: usize, _period: usize) -> Option<&ExecutableModelPlan> {
        None
    }
}

impl<T: DualNumber, S: LatentSeeder<T> + ?Sized> LatentSeeder<T> for &S {
    fn maps(&self, group: usize, period: usize) -> Result<Maps<T>> {
        (**self).maps(group, period)
    }

    fn baseline(
        &self,
        group: usize,
        period: usize,
        time: mantra_model::clocks::ClockInstant,
    ) -> Result<Vec<Option<T>>> {
        (**self).baseline(group, period, time)
    }

    fn context(&self, group: usize, period: usize) -> Result<Option<DoseContext<T>>> {
        (**self).context(group, period)
    }

    fn zero(&self) -> T {
        (**self).zero()
    }

    fn plan(&self, group: usize, period: usize) -> Option<&ExecutableModelPlan> {
        (**self).plan(group, period)
    }
}

/// A second-order seeder's seeds copied into the carrier a pass runs over (issue #17): the same
/// entries at the same slots, so a kernel loop driven by it computes what it computes driven by
/// the seeder itself, in the carrier's type.
pub(crate) struct Lowered<S, C> {
    seeder: S,
    carrier: std::marker::PhantomData<C>,
}

impl<S, C> Lowered<S, C> {
    pub(crate) fn new(seeder: S) -> Self {
        Self {
            seeder,
            carrier: std::marker::PhantomData,
        }
    }
}

impl<S: LatentSeeder<SecondOrderDual>, C: SecondOrderCarrier> LatentSeeder<C> for Lowered<S, C> {
    fn maps(&self, group: usize, period: usize) -> Result<Maps<C>> {
        let (fixed, random) = self.seeder.maps(group, period)?;
        Ok((lower_map(fixed), lower_map(random)))
    }

    fn baseline(
        &self,
        group: usize,
        period: usize,
        time: mantra_model::clocks::ClockInstant,
    ) -> Result<Vec<Option<C>>> {
        Ok(lower_initial(self.seeder.baseline(group, period, time)?))
    }

    fn context(&self, group: usize, period: usize) -> Result<Option<DoseContext<C>>> {
        Ok(self.seeder.context(group, period)?.map(lower_dose_context))
    }

    fn zero(&self) -> C {
        C::lower(self.seeder.zero())
    }

    fn plan(&self, group: usize, period: usize) -> Option<&ExecutableModelPlan> {
        self.seeder.plan(group, period)
    }
}

/// The latent vector split the way every occasion pass splits it.
pub(crate) struct Latents<'a> {
    pub eta: &'a [f64],
    pub kappa_by_group: &'a [&'a [f64]],
    pub period_by_group: &'a [&'a [f64]],
    pub group: &'a [f64],
}

const EMPTY: &[f64] = &[];

impl Latents<'_> {
    fn kappa(&self, group: usize) -> &[f64] {
        self.kappa_by_group.get(group).copied().unwrap_or(EMPTY)
    }

    fn period(&self, group: usize) -> &[f64] {
        self.period_by_group.get(group).copied().unwrap_or(EMPTY)
    }
}

/// Value-only seeding (`ForwardValue` at width 0).
pub(crate) struct ValueSeeder<'a> {
    pub plans: OccasionPlans<'a>,
    pub latents: Latents<'a>,
}

impl LatentSeeder<ForwardValue> for ValueSeeder<'_> {
    fn maps(&self, group: usize, period: usize) -> Result<Maps<ForwardValue>> {
        let l = &self.latents;
        self.plans.of(group).seeds_with_latents_value(
            l.eta,
            l.kappa(group),
            l.period(period),
            l.group,
        )
    }

    fn baseline(
        &self,
        group: usize,
        period: usize,
        time: mantra_model::clocks::ClockInstant,
    ) -> Result<Vec<Option<ForwardValue>>> {
        let l = &self.latents;
        crate::steady_state::with_seeds(
            self.plans.of(group),
            time,
            0,
            || self.maps(group, period),
            |time| {
                self.plans
                    .of(group)
                    .initial_state_with_kappa_and_period_and_group_value(
                        l.eta,
                        l.kappa(group),
                        l.period(period),
                        l.group,
                        time,
                    )
            },
        )
    }

    fn context(&self, group: usize, period: usize) -> Result<Option<DoseContext<ForwardValue>>> {
        if !self.plans.model().resolves_doses_at_execution() {
            return Ok(None);
        }
        // The pair's own seeds, exactly the kernel's (issue #197: a period's effects included).
        let (fixed, random) = self.maps(group, period)?;
        Ok(Some(
            self.plans
                .dose_context(group, DoseContext::new(fixed, random, 0)),
        ))
    }

    fn zero(&self) -> ForwardValue {
        ForwardValue::constant(0.0, 0)
    }

    fn plan(&self, group: usize, _period: usize) -> Option<&ExecutableModelPlan> {
        self.plans.masked(group)
    }
}

/// Second-order seeding at the subject's global width, with an optional leading block of
/// `fixed_dim` fixed-effect coordinates seeded through their charts (`fixed_dim = 0` is the
/// latent-only pass).
pub(crate) struct SecondOrderSeeder<'a> {
    pub plans: OccasionPlans<'a>,
    pub latents: Latents<'a>,
    pub fixed_dim: usize,
    pub width: usize,
    pub kappa_groups: usize,
    pub period_groups: usize,
}

impl SecondOrderSeeder<'_> {
    fn slot_map(&self, group: usize, period: usize) -> Vec<usize> {
        period_slot_map_with_group(
            group,
            period,
            self.fixed_dim,
            self.plans.model().eta_dimension(),
            self.plans.model().kappa_dimension(),
            self.kappa_groups,
            self.plans.model().period_dimension(),
            self.period_groups,
            self.plans.model().group_dimension(),
        )
    }
}

impl LatentSeeder<SecondOrderDual> for SecondOrderSeeder<'_> {
    fn maps(&self, group: usize, period: usize) -> Result<Maps<SecondOrderDual>> {
        let l = &self.latents;
        let (mut fixed, mut random) = if self.fixed_dim > 0 {
            self.plans
                .of(group)
                .joint_seeds_with_kappa_and_period_and_group_second_order(
                    l.eta,
                    l.kappa(group),
                    l.period(period),
                    l.group,
                )?
        } else {
            self.plans
                .of(group)
                .seeds_with_kappa_and_period_and_group_second_order(
                    l.eta,
                    l.kappa(group),
                    l.period(period),
                    l.group,
                )?
        };
        let slots = self.slot_map(group, period);
        for value in fixed.values_mut().chain(random.values_mut()) {
            *value = value.embed(&slots, self.width);
        }
        Ok((fixed, random))
    }

    fn baseline(
        &self,
        group: usize,
        period: usize,
        time: mantra_model::clocks::ClockInstant,
    ) -> Result<Vec<Option<SecondOrderDual>>> {
        let l = &self.latents;
        let local = if self.fixed_dim > 0 {
            crate::steady_state::with_seeds(
                self.plans.of(group),
                time,
                self.fixed_dim
                    + l.eta.len()
                    + l.kappa(group).len()
                    + l.period(period).len()
                    + l.group.len(),
                || {
                    self.plans
                        .of(group)
                        .joint_seeds_with_kappa_and_period_and_group_second_order(
                            l.eta,
                            l.kappa(group),
                            l.period(period),
                            l.group,
                        )
                },
                |time| {
                    self.plans
                        .of(group)
                        .joint_initial_state_with_kappa_and_period_and_group_second_order(
                            l.eta,
                            l.kappa(group),
                            l.period(period),
                            l.group,
                            time,
                        )
                },
            )?
        } else {
            crate::steady_state::with_seeds(
                self.plans.of(group),
                time,
                l.eta.len() + l.kappa(group).len() + l.period(period).len() + l.group.len(),
                || {
                    self.plans
                        .of(group)
                        .seeds_with_kappa_and_period_and_group_second_order(
                            l.eta,
                            l.kappa(group),
                            l.period(period),
                            l.group,
                        )
                },
                |time| {
                    self.plans
                        .of(group)
                        .initial_state_with_kappa_and_period_and_group_second_order(
                            l.eta,
                            l.kappa(group),
                            l.period(period),
                            l.group,
                            time,
                        )
                },
            )?
        };
        let slots = self.slot_map(group, period);
        Ok(local
            .into_iter()
            .map(|amount| amount.map(|dual| dual.embed(&slots, self.width)))
            .collect())
    }

    fn context(&self, group: usize, period: usize) -> Result<Option<DoseContext<SecondOrderDual>>> {
        if !self.plans.model().resolves_doses_at_execution() {
            return Ok(None);
        }
        // The pair's own seeds at the subject's width, exactly the kernel's (issue #197: a
        // period's and a group's effects included, each at its own slots).
        let (fixed, random) = self.maps(group, period)?;
        Ok(Some(self.plans.dose_context(
            group,
            DoseContext::new(fixed, random, self.width),
        )))
    }

    fn zero(&self) -> SecondOrderDual {
        SecondOrderDual::constant(0.0, self.width)
    }

    fn plan(&self, group: usize, _period: usize) -> Option<&ExecutableModelPlan> {
        self.plans.masked(group)
    }
}

/// The drive of one kernel loop: dose contexts per occasion group and the kernel's parameter tuple
/// and baseline per (occasion group, period group), both through the seeder.
fn drive<'s, T: DualNumber, P>(
    model: &'s ExecutableModelPlan,
    schedule: &'s SubjectOccasionSchedule,
    period_schedule: Option<&'s SubjectPeriodSchedule>,
    seeder: &'s dyn LatentSeeder<T>,
    to_params: impl Fn(&ExecutableModelPlan, &Maps<T>) -> Result<P> + 's,
) -> Result<OccasionDrive<'s, T, P>> {
    let contexts = DoseContexts::build(schedule, period_schedule, |g, p| seeder.context(g, p))?;
    Ok(OccasionDrive {
        schedule,
        period_schedule,
        contexts,
        params: Box::new(move |g, pg, active| {
            let (mut fixed, random) = seeder.maps(g, pg)?;
            overlay_active_covariates(&mut fixed, active);
            let plan = seeder.plan(g, pg).unwrap_or(model);
            if active.categorical.is_empty() {
                to_params(plan, &(fixed, random))
            } else {
                // A series-backed categorical id leaves its `categorical_select` deferred until
                // the plan is told the level in force.
                let bound = plan.with_categorical_covariates(&active.categorical)?;
                to_params(&bound, &(fixed, random))
            }
        }),
        baseline: Box::new(move |g, pg, time| seeder.baseline(g, pg, time)),
    })
}

/// Puts the numeric covariate values in force into a seeded `fixed` map as constants (data, so an
/// all-zero derivative row at the map's own width), the same way
/// `ExecutableModelPlan::extend_fixed_with_covariates` folds in a subject's time-invariant ones
/// (issue #245). A series-backed id is absent from the plan's `resolved_covariates`, so this is
/// where it reaches the individual-parameter expressions under an occasion drive.
fn overlay_active_covariates<T: DualNumber>(
    fixed: &mut BTreeMap<SemanticId, T>,
    active: &crate::ActiveCovariates,
) {
    let dimension = fixed.values().next().map_or(0, DualNumber::dimension);
    for (id, value) in &active.numeric {
        fixed.insert(id.clone(), T::constant(*value, dimension));
    }
}

/// Only `mammillary_linear` among these kernels threads series-backed covariates through the
/// occasion drive (issue #245), and `series_scoped_parameters_for` already rejects them for the
/// others at bind time; this is the defensive named rejection if a plan reaches a loop that would
/// otherwise ignore one.
pub(crate) fn require_no_series_covariates(model: &ExecutableModelPlan) -> Result<()> {
    if model.series_backed_covariates.is_empty()
        && model.series_backed_categorical_covariates.is_empty()
    {
        return Ok(());
    }
    Err(MantraError::Unsupported(
        "series-backed covariates are not supported under occasion-aware execution of this \
kernel: they change parameters mid-run through the kernel's own breakpoint queue, which the \
occasion drive does not thread (issue #100)"
            .into(),
    ))
}

/// One pass of the named kernel's own forward loop under occasion and period draws, for the dual
/// type the seeder works in. Returns each observation-class record's prediction together with its
/// prediction dual. Only the closed-form kernels this module covers; `generic_ode` and the
/// one-compartment analytical kernel have their own occasion loops.
pub(crate) fn run_closed_form_kernel<'s, T: DualNumber + 'static>(
    model: &'s ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &'s SubjectOccasionSchedule,
    period_schedule: Option<&'s SubjectPeriodSchedule>,
    seeder: &'s dyn LatentSeeder<T>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    // Mammillary reseeds its drive at each breakpoint; a `generic_ode` on the matrix exponential
    // enters each breakpoint's value and carries it across a reseed (issue #139).
    if !matches!(
        model.kernel,
        CompiledComponent::MammillaryLinear(_) | CompiledComponent::GenericOde(_)
    ) {
        require_no_series_covariates(model)?;
    }
    if dose_events::events_for_execution(model, subject)?
        .events
        .is_empty()
    {
        // A subject truncated to no records has nothing to seed or propagate.
        return Ok(Vec::new());
    }
    let zero = seeder.zero();
    match &model.kernel {
        CompiledComponent::OneCompartmentMichaelisMenten(_) => {
            let mut drive = drive(model, schedule, period_schedule, seeder, |plan, (f, r)| {
                Ok(crate::michaelis_menten::unpack(
                    plan.michaelis_menten_values_forward(f, r)?,
                ))
            })?;
            crate::michaelis_menten::simulate_subject_forward_with_occasion(
                model,
                subject,
                zero.clone(),
                zero.clone(),
                zero,
                // The drive seeds the baseline of every (occasion, period) pair.
                &crate::initial_state::InitialState::constant(Vec::new()),
                None,
                probes,
                Some(&mut drive),
            )
        }
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
            let mut drive = drive(model, schedule, period_schedule, seeder, |plan, (f, r)| {
                Ok(crate::zero_order_elimination::unpack(
                    plan.zero_order_elimination_values_forward(f, r)?,
                ))
            })?;
            crate::zero_order_elimination::simulate_subject_forward_with_occasion(
                model,
                subject,
                zero.clone(),
                zero,
                // The drive seeds the baseline of every (occasion, period) pair.
                &crate::initial_state::InitialState::constant(Vec::new()),
                None,
                probes,
                Some(&mut drive),
            )
        }
        CompiledComponent::MatrixExponential(_) => {
            let mut drive = drive(model, schedule, period_schedule, seeder, |plan, (f, r)| {
                let other = (!std::ptr::eq(plan, model)).then(|| plan.clone());
                Ok(((f.clone(), r.clone()), other))
            })?;
            // The loop takes its working width from these maps before the drive seeds the first
            // pair, so they must already be at the subject's width.
            let (fixed, random) = seeder.maps(0, 0)?;
            crate::matrix_exponential::simulate_subject_forward_with_occasion(
                model,
                subject,
                &fixed,
                &random,
                None,
                probes,
                Some(&mut drive),
            )
        }
        CompiledComponent::MammillaryLinear(kernel) => {
            let mut drive = drive(model, schedule, period_schedule, seeder, |plan, (f, r)| {
                Ok(crate::mammillary::unpack(
                    plan.mammillary_values_forward(f, r)?,
                    kernel,
                ))
            })?;
            // The drive's own seeding is the recompute: it reseeds the pair in force under the
            // covariates active at each breakpoint (issue #245).
            let unused =
                |_: &crate::ActiveCovariates| -> Result<crate::mammillary::MammillaryParams<T>> {
                    Err(MantraError::Validation(
                        "mammillary occasion execution recomputes through the drive".into(),
                    ))
                };
            let (breakpoints, categorical_breakpoints, active_covariates) =
                crate::initial_series_covariate_state(model, subject)?;
            crate::mammillary::simulate_subject_forward_with_occasion(
                model,
                subject,
                zero.clone(),
                zero,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                &crate::initial_state::InitialState::constant(Vec::new()),
                None,
                breakpoints,
                categorical_breakpoints,
                active_covariates,
                &unused,
                probes,
                Some(&mut drive),
            )
        }
        CompiledComponent::TransitAbsorptionLinear(_) => {
            // The absorption history becomes an explicit stage state so it can be carried across
            // a parameter switch (`crate::staged_absorption`).
            let stages = crate::staged_absorption::stage_count(model)?;
            let mut drive = drive(model, schedule, period_schedule, seeder, |plan, (f, r)| {
                crate::staged_absorption::staged_params(plan, f, r, stages)
            })?;
            crate::staged_absorption::simulate_subject_staged_forward(
                model,
                subject,
                None,
                probes,
                crate::staged_absorption::StagedDrive::Occasion(&mut drive),
            )
        }
        CompiledComponent::GenericOde(_) => {
            // Reached only on the matrix-exponential backend (issue #139); the generator is
            // evaluated from the seeded leaves, as for `matrix_exponential`.
            let mut drive = drive(model, schedule, period_schedule, seeder, |plan, (f, r)| {
                let other = (!std::ptr::eq(plan, model)).then(|| plan.clone());
                Ok(((f.clone(), r.clone()), other))
            })?;
            let (fixed, random) = seeder.maps(0, 0)?;
            crate::generic_ode_exponential::simulate_subject_with_occasion(
                model, subject, &fixed, &random, probes, &mut drive,
            )
        }
        _ => unreachable!("only the closed-form kernels this module covers reach it"),
    }
}

/// One second-order pass of a closed-form kernel's loop under occasion and period draws, seeded
/// and ready to run over any carrier.
struct KernelLoopPass<'a> {
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    schedule: &'a SubjectOccasionSchedule,
    period_schedule: Option<&'a SubjectPeriodSchedule>,
    seeder: &'a dyn LatentSeeder<SecondOrderDual>,
    width: usize,
    probes: Option<&'a mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
}

impl SecondOrderPass for KernelLoopPass<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let seeder = Lowered::<_, C>::new(self.seeder);
        run_closed_form_kernel(
            self.model,
            self.subject,
            self.schedule,
            self.period_schedule,
            &seeder,
            self.probes,
        )
    }
}

/// The second-order occasion-aware pass for the closed-form kernels of this module: every record's
/// prediction and its gradient and Hessian over `[fixed_log; eta; kappa per group; period per
/// period group; group]` at the subject's global width (`DerivativeScope::Full`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn second_order_pass(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latents: Latents<'_>,
    n_latent: usize,
    fixed_dim: usize,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    carrier: CarrierChoice,
) -> Result<OccasionSecondOrderPass> {
    let width = fixed_dim + n_latent + model.group_dimension();
    let seeder = SecondOrderSeeder {
        plans: OccasionPlans::new(model, subject, schedule)?,
        latents,
        fixed_dim,
        width,
        kappa_groups: schedule.group_count(),
        period_groups: period_schedule.map_or(0, SubjectPeriodSchedule::group_count),
    };
    let rows = run_second_order_raised(
        KernelLoopPass {
            model,
            subject,
            schedule,
            period_schedule,
            seeder: &seeder,
            width,
            probes,
        },
        carrier,
    )?;
    let mut records: Vec<OccasionSecondOrderRecord> = rows
        .into_iter()
        .map(
            |(prediction, dual, binary_units)| OccasionSecondOrderRecord {
                prediction,
                dual,
                live_groups: Vec::new(),
                live_period_groups: Vec::new(),
                binary_units,
            },
        )
        .collect();
    crate::record_data::attach_record_data(
        model,
        subject,
        records.iter_mut().map(|record| &mut record.prediction),
    )?;
    Ok(OccasionSecondOrderPass {
        records,
        dropped_carry_over_sensitivity: Vec::new(),
        normalized_dropped_carry_over_sensitivity: Vec::new(),
    })
}

/// Whether `model`'s kernel is one this module's loops execute under an occasion or lumped drive.
pub(crate) fn covers(model: &ExecutableModelPlan) -> bool {
    matches!(
        model.kernel,
        CompiledComponent::OneCompartmentMichaelisMenten(_)
            | CompiledComponent::OneCompartmentZeroOrderElimination(_)
            | CompiledComponent::MatrixExponential(_)
            | CompiledComponent::MammillaryLinear(_)
            | CompiledComponent::TransitAbsorptionLinear(_)
    )
}

/// `iov_lumped` seeding: every group of the lumped schedule is one "occasion group" whose seeds
/// mask the etas that belong to the other groups (a masked eta is a hard-zero constant and the
/// individual-parameter definitions are the transform-masked ones, issues #110 and #183). The
/// seeds do not depend on a period group, and the subject's latent width is the eta width alone,
/// so no embedding is needed: the same global coordinates serve every group.
/// A lumped group's baseline at an event time (issue #303).
pub(crate) type LumpedBaselineFn<'a, T> =
    dyn Fn(usize, mantra_model::clocks::ClockInstant) -> Result<Vec<Option<T>>> + 'a;

pub(crate) struct LumpedSeeder<'a, T: DualNumber> {
    /// The transform-masked plan of each group, evaluated once.
    pub plans: Vec<ExecutableModelPlan>,
    pub maps: Box<dyn Fn(usize) -> Result<Maps<T>> + 'a>,
    pub baseline: Box<LumpedBaselineFn<'a, T>>,
    pub context: Box<dyn Fn(usize) -> Result<Option<DoseContext<T>>> + 'a>,
    pub zero: T,
}

impl<T: DualNumber> LatentSeeder<T> for LumpedSeeder<'_, T> {
    fn maps(&self, group: usize, _period: usize) -> Result<Maps<T>> {
        (self.maps)(group)
    }

    fn baseline(
        &self,
        group: usize,
        _period: usize,
        time: mantra_model::clocks::ClockInstant,
    ) -> Result<Vec<Option<T>>> {
        (self.baseline)(group, time)
    }

    fn context(&self, group: usize, _period: usize) -> Result<Option<DoseContext<T>>> {
        (self.context)(group)
    }

    fn zero(&self) -> T {
        self.zero.clone()
    }

    fn plan(&self, group: usize, _period: usize) -> Option<&ExecutableModelPlan> {
        self.plans.get(group)
    }
}

/// One pass of a closed-form kernel's loop under the lumped schedule of `subject`, with the
/// predictions' record data attached exactly as the one-compartment lumped loop does.
pub(crate) fn run_lumped<T: DualNumber + 'static, S: LatentSeeder<T>>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    seeder_for: impl FnOnce(usize) -> Result<S>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    if model.iov_lumped.is_empty() {
        return Err(MantraError::Validation(
            "an iov_lumped pass needs at least one iov_lumped declaration".into(),
        ));
    }
    let schedule = crate::iov_lumped::resolve_iov_lumped_schedule(&model.iov_lumped[0], subject)?;
    let seeder = seeder_for(schedule.group_count())?;
    let mut rows = run_closed_form_kernel(model, subject, &schedule, None, &seeder, probes)?;
    crate::record_data::attach_record_data(
        model,
        subject,
        rows.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(rows)
}

/// One second-order pass of a closed-form kernel's loop under the lumped schedule, seeded and
/// ready to run over any carrier. `seeder_for` builds the second-order seeder for the schedule's
/// number of groups; `width` is the width its seeds have.
pub(crate) struct LumpedPass<'a, F> {
    pub model: &'a ExecutableModelPlan,
    pub subject: &'a SubjectEvents,
    pub seeder_for: F,
    pub width: usize,
    pub probes: Option<&'a mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
}

impl<F, S> SecondOrderPass for LumpedPass<'_, F>
where
    F: FnOnce(usize) -> Result<S>,
    S: LatentSeeder<SecondOrderDual>,
{
    fn width(&self) -> usize {
        self.width
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let seeder_for = self.seeder_for;
        run_lumped(
            self.model,
            self.subject,
            |groups| Ok(Lowered::<_, C>::new(seeder_for(groups)?)),
            self.probes,
        )
    }
}
