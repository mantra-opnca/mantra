//! The occasion-aware joint fourth-order pass (issue #293, milestone M1).
//!
//! The exact occasion Laplace closure (`mantra-information`'s `occasion_exact_closure`) needs the
//! third and fourth derivatives of a subject's observation term over `[fixed_log; residual_log;
//! x]`, with `x = [eta; kappa_group_0; ...]` the subject's whole latent vector. This module takes
//! them in one pass at the subject's global width (`DerivativeScope::Full`): each occasion group's
//! local `[fixed_log; eta; kappa_local]` jet is embedded at the group's own global slots
//! (`occasions::kappa_slot_map`), so the state a group carries into the next keeps its exact
//! derivative with respect to every earlier group's effects, at every order.
//!
//! The per-record prediction jets are then scored by the single-level composition
//! (`ConditionalJoint::compose`), which is generic over the width of the latent vector it is
//! handed: a record's likelihood never reads an occasion effect (the grammar refuses one), so the
//! occasion vector enters it only through the prediction.
//!
//! Scope, refused by name otherwise: a single occasion tier (no period block, no group tier), the
//! closed-form kernels of the occasion loops, the one-compartment analytical kernel and `generic_ode`
//! on the integrator (no switch, event or processed value the model places, no transit dosing),
//! residual effects bound at the subject level only, and no hidden Markov endpoint.

use mantra_data::SubjectEvents;
use mantra_model::{
    CompiledComponent, DualNumber, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
    HigherOrderDual, JointJetSeeding, ResidualEffectLevel, SemanticId,
};
use mantra_types::{MantraError, Result};

use crate::dose_events::DoseContext;
use crate::iov_lumped::OccasionPlans;
use crate::occasion_kernel_loops::{LatentSeeder, Maps};
use crate::occasions::{kappa_slot_map, SubjectOccasionSchedule};
use crate::{ConditionalJoint, PredictionJointHigherOrderSensitivity};

/// The data term of a subject's conditional objective under an occasion schedule, with its exact
/// derivatives through `max_order` (3 or 4) over `[fixed_log; residual_log; x]`, graded by
/// `policy` with the fixed and residual coordinates theta-typed. No latent prior is added: the
/// caller adds it in the basis it eliminates the latent vector in.
pub fn occasion_aware_joint_higher_order_observation(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<HigherOrderDual> {
    const ENTRY: &str = "occasion_aware_joint_higher_order_observation";
    crate::reject_leaf_reads_without_derivative_support(model, ENTRY)?;
    reject_outside_scope(model, ENTRY)?;
    if !(3..=4).contains(&max_order) {
        return Err(MantraError::Validation(format!(
            "{ENTRY} takes order 3 or 4, not {max_order}"
        )));
    }
    let joint = ConditionalJoint::new(model)?;
    occasion_aware_joint_higher_order_records(
        joint.structural_model(),
        subject,
        schedule,
        latent,
        max_order,
        policy,
        generic_ode_solver,
    )
    .and_then(|records| joint.compose(latent, max_order, &records))
    .map_err(|error| {
        // Issue #357: this pass's latent seeders carry the plain jet only, so a prediction below
        // `f64`'s range read by a logarithm is refused naming the issue.
        crate::log_space::refused_on_a_pass_not_built(
            model,
            generic_ode_solver,
            || {
                crate::occasion_execution::simulate_subject_occasion_aware(
                    model,
                    subject,
                    schedule,
                    latent,
                    generic_ode_solver,
                )
            },
            "the occasion pass through third and fourth order, whose latent seeders carry the \
             plain jet only",
            error,
        )
    })
}

/// What the exact occasion pass does not cover, by name.
fn reject_outside_scope(model: &ExecutableModelPlan, entry: &str) -> Result<()> {
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(format!(
            "{entry} needs an occasion-level random-effect block"
        )));
    }
    if model.period_block.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{entry} does not cover a period-level block (issue #293): the exact occasion closure \
             is defined on a single occasion tier"
        )));
    }
    if model.group_dimension() > 0 {
        return Err(MantraError::Unsupported(format!(
            "{entry} does not cover a group tier (issue #293)"
        )));
    }
    if model
        .residual_effect_bindings
        .iter()
        .any(|binding| binding.level != ResidualEffectLevel::Subject)
    {
        return Err(MantraError::Unsupported(format!(
            "{entry} covers residual effects bound at the subject level only (issue #293)"
        )));
    }
    if model
        .endpoints
        .iter()
        .any(|endpoint| crate::hidden_markov::is_subject_scored(&endpoint.residual))
    {
        return Err(MantraError::Unsupported(format!(
            "{entry} does not cover a hidden_markov_likelihood endpoint (issue #293)"
        )));
    }
    Ok(())
}

/// Every observation-class record's prediction with its exact jet over `[fixed_log; x]`.
pub(crate) fn occasion_aware_joint_higher_order_records(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
    let bound = crate::covariates::bind_subject_covariates(model, subject)?;
    let model = bound.as_ref().unwrap_or(model);
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let k = schedule.group_count();
    if latent.len() != q + r * k {
        return Err(MantraError::Validation(format!(
            "latent dimension {} does not match [eta; kappa] dimension {} (q={q}, r={r}, K={k})",
            latent.len(),
            q + r * k
        )));
    }
    if matches!(model.kernel, CompiledComponent::OneCompartmentLinear(_)) {
        return crate::occasion_execution::occasion_aware_directed_third_order_pass(
            model, subject, schedule, latent, None, None, max_order, policy, policy,
        );
    }
    if crate::occasion_kernel_loops::covers(model)
        || crate::generic_ode_exponential::selected(model, generic_ode_solver)
    {
        let kappa_by_group: Vec<&[f64]> = (0..k)
            .map(|group| &latent[q + group * r..q + (group + 1) * r])
            .collect();
        let seeder = HigherOrderSeeder {
            plans: OccasionPlans::new(model, subject, schedule)?,
            eta: &latent[..q],
            kappa_by_group,
            seeding: JointJetSeeding {
                policy,
                fixed_direction: None,
                max_order,
            },
            p: model.fixed_parameter_ids.len(),
            q,
            r,
        };
        let mut rows = crate::occasion_kernel_loops::run_closed_form_kernel(
            model, subject, schedule, None, &seeder, None,
        )?;
        crate::record_data::attach_record_data(
            model,
            subject,
            rows.iter_mut().map(|(prediction, _)| prediction),
        )?;
        return Ok(rows
            .into_iter()
            .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity { prediction, dual })
            .collect());
    }
    if matches!(model.kernel, CompiledComponent::GenericOde(_)) {
        // On the integrator: the single-level fourth-order solve under an occasion drive, each
        // group's effects swapped in at its first record while the state flows on.
        let seeder = HigherOrderSeeder {
            plans: OccasionPlans::new(model, subject, schedule)?,
            eta: &latent[..q],
            kappa_by_group: (0..k)
                .map(|group| &latent[q + group * r..q + (group + 1) * r])
                .collect(),
            seeding: JointJetSeeding {
                policy,
                fixed_direction: None,
                max_order,
            },
            p: model.fixed_parameter_ids.len(),
            q,
            r,
        };
        let (fixed, first) = seeder.maps(0, 0)?;
        let random_by_group = (0..k)
            .map(|group| seeder.maps(group, 0).map(|(_, random)| random))
            .collect::<Result<Vec<_>>>()?;
        let contexts = crate::occasions::DoseContexts::build(schedule, None, |group, _| {
            seeder.context(group, 0)
        })?;
        let drive = crate::ode::OccasionHigherOrderDrive {
            record_group: &schedule.record_group,
            random_by_group,
            contexts,
            baseline: Box::new(|group, time| seeder.baseline(group, 0, time)),
        };
        let rows = crate::ode::simulate_subject_ode_forward_higher_order_driven(
            model,
            subject,
            &fixed,
            &first,
            Some(&drive),
            generic_ode_solver,
        )?;
        return Ok(rows
            .into_iter()
            .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity { prediction, dual })
            .collect());
    }
    Err(MantraError::Unsupported(
        "the exact occasion closure's fourth-order pass does not cover this kernel (issue #293)"
            .into(),
    ))
}

/// Fourth-order seeding at the subject's global width `[fixed_log; eta; kappa per group]`: each
/// group's local jet embedded at its own slots, under one grading.
struct HigherOrderSeeder<'a> {
    plans: OccasionPlans<'a>,
    eta: &'a [f64],
    kappa_by_group: Vec<&'a [f64]>,
    seeding: JointJetSeeding<'static>,
    p: usize,
    q: usize,
    r: usize,
}

impl HigherOrderSeeder<'_> {
    fn width(&self) -> usize {
        self.p + self.q + self.r * self.kappa_by_group.len()
    }

    fn kappa(&self, group: usize) -> &[f64] {
        self.kappa_by_group.get(group).copied().unwrap_or(&[])
    }

    /// A local jet at the group's global slots, normalized to the subject's grading.
    fn embed(&self, group: usize, local: &HigherOrderDual) -> HigherOrderDual {
        let slots = kappa_slot_map(group, self.p, self.q, self.r);
        let width = self.width();
        let policy = self.seeding.policy;
        self.zero().add(&local.embed_graded(
            &slots,
            width,
            policy.tensor3_grading(self.p),
            policy.tensor4_grading(self.p),
        ))
    }

    fn local_seeds(
        &self,
        group: usize,
    ) -> Result<(
        std::collections::BTreeMap<SemanticId, HigherOrderDual>,
        std::collections::BTreeMap<SemanticId, HigherOrderDual>,
    )> {
        self.plans.of(group).joint_higher_order_seeds_with_kappa(
            self.eta,
            self.kappa(group),
            &self.seeding,
            None,
        )
    }
}

impl LatentSeeder<HigherOrderDual> for HigherOrderSeeder<'_> {
    fn maps(&self, group: usize, _period: usize) -> Result<Maps<HigherOrderDual>> {
        let (fixed, random) = self.local_seeds(group)?;
        let mut fixed: std::collections::BTreeMap<_, _> = fixed
            .iter()
            .map(|(id, dual)| (id.clone(), self.embed(group, dual)))
            .collect();
        let random = random
            .iter()
            .map(|(id, dual)| (id.clone(), self.embed(group, dual)))
            .collect();
        self.plans
            .of(group)
            .extend_fixed_with_covariates(&mut fixed);
        Ok((fixed, random))
    }

    fn baseline(
        &self,
        group: usize,
        _period: usize,
        time: mantra_model::clocks::ClockInstant,
    ) -> Result<Vec<Option<HigherOrderDual>>> {
        if !self.plans.of(group).declares_state_values() && time.steady_state.is_none() {
            return Ok(Vec::new());
        }
        let (fixed, random) = self.local_seeds(group)?;
        let local = crate::steady_state::baseline(
            self.plans.of(group),
            &fixed,
            &random,
            self.p + self.q + self.r,
            time,
        )?;
        Ok(local
            .into_iter()
            .map(|amount| amount.map(|dual| self.embed(group, &dual)))
            .collect())
    }

    fn context(
        &self,
        group: usize,
        _period: usize,
    ) -> Result<Option<DoseContext<HigherOrderDual>>> {
        crate::dose_events::styles::occasion_higher_order(
            self.plans.of(group),
            self.eta,
            self.kappa(group),
            &self.seeding,
            None,
            self.width(),
            |dual| self.embed(group, &dual),
        )
        .map(|context| context.map(|context| self.plans.dose_context(group, context)))
    }

    fn plan(&self, group: usize, _period: usize) -> Option<&ExecutableModelPlan> {
        self.plans.masked(group)
    }

    fn zero(&self) -> HigherOrderDual {
        HigherOrderDual::constant_through_order_graded(
            0.0,
            self.width(),
            self.seeding.max_order,
            self.p,
            self.seeding.policy,
        )
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::iov_test_support::{iv_iov_plan, subject_from, Kernel, Residual};
    use crate::occasion_execution::occasion_aware_joint_observation_term_and_period;
    use crate::occasions::build_subject_schedule;

    fn subject() -> SubjectEvents {
        subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (4.0, None),
                (24.0, Some(100.0)),
                (25.0, None),
                (30.0, None),
            ],
            1.0,
        )
    }

    fn plan(kernel: Kernel) -> ExecutableModelPlan {
        iv_iov_plan(
            kernel,
            0.3,
            &[vec![0.04, 0.005], vec![0.005, 0.03]],
            Residual::Combined(0.2, 0.1),
        )
    }

    /// `[fixed_log; residual_log; latent]` at the plan's values and `latent`.
    fn point(plan: &ExecutableModelPlan, latent: &[f64]) -> Vec<f64> {
        let mut x = plan.fixed_log_coordinates();
        x.extend(plan.residual_log_coordinates());
        x.extend_from_slice(latent);
        x
    }

    fn split(plan: &ExecutableModelPlan, x: &[f64]) -> (ExecutableModelPlan, Vec<f64>) {
        let p = plan.fixed_parameter_ids.len();
        let s = plan.residual_parameter_count();
        let moved = plan
            .with_fixed_log_coordinates(&x[..p])
            .and_then(|m| m.with_residual_log_coordinates(&x[p..p + s]))
            .unwrap();
        (moved, x[p + s..].to_vec())
    }

    /// The fourth-order jet's value, gradient and Hessian are the exact second-order occasion
    /// carrier's; its third order is the central difference of that carrier's Hessian, and its
    /// fourth order the central difference of its own third order, along every coordinate. On the
    /// analytical kernel and on every closed-form kernel of the occasion loops (the seeder),
    /// across occasion switches with the state carried over.
    #[test]
    fn the_fourth_order_occasion_jet_matches_the_second_order_carrier_and_its_differences() {
        let mut solver = mantra_model::GenericOdeSolverPolicy::default();
        // The integrator's second- and fourth-order solves are separate integrations: compared
        // tightly, so a difference of either is a derivative, not a tolerance.
        solver.tolerances.rtol = 1e-12;
        solver.tolerances.atol = 1e-12;
        let fixture = |model: &[u8], events: &[u8]| {
            let plan = mantra_model::load_model_package(model)
                .unwrap()
                .package
                .compile()
                .unwrap();
            let population = mantra_data::compile_event_document(
                &mantra_data::load_event_document(events).unwrap().document,
            )
            .unwrap();
            (plan, population.subjects[0].clone())
        };
        let kernels =
            include_bytes!("../../../validation/output_traces/fixtures/kernels.events.json");
        let mut cases = vec![
            (
                "one-compartment analytical",
                plan(Kernel::Analytical),
                subject(),
            ),
            (
                "generic_ode on the integrator",
                plan(Kernel::GenericOde),
                subject(),
            ),
        ];
        for (name, model, events) in [
            (
                "mammillary_linear",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/mammillary_occasion.model.json"
                )
                .as_slice(),
                kernels.as_slice(),
            ),
            (
                "matrix_exponential",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/matrix_exponential_occasion.model.json"
                ),
                kernels,
            ),
            (
                "Michaelis-Menten",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/michaelis_menten_occasion.model.json"
                ),
                kernels,
            ),
            (
                "zero-order elimination",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/zero_order_occasion.model.json"
                ),
                kernels,
            ),
            (
                "transit absorption",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/transit_occasion.model.json"
                ),
                include_bytes!("../../../validation/output_traces/fixtures/transit.events.json"),
            ),
        ] {
            let (plan, subject) = fixture(model, events);
            cases.push((name, plan, subject));
        }
        for (kernel, plan, subject) in cases {
            let schedule = build_subject_schedule(
                plan.occasion_block
                    .as_ref()
                    .unwrap()
                    .observed_rule("test")
                    .unwrap(),
                &subject,
            )
            .unwrap();
            assert!(schedule.group_count() >= 2, "{kernel}: one occasion only");
            let n_latent = plan.eta_dimension() + plan.kappa_dimension() * schedule.group_count();
            let latent: Vec<f64> = (0..n_latent)
                .map(|i| 0.07 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            let x0 = point(&plan, &latent);
            let n = x0.len();
            let jet = |x: &[f64], order: u8| {
                let (moved, latent) = split(&plan, x);
                occasion_aware_joint_higher_order_observation(
                    &moved,
                    &subject,
                    &schedule,
                    &latent,
                    order,
                    GradingPolicy::Dense,
                    solver,
                )
                .unwrap()
            };
            let second = |x: &[f64]| {
                let (moved, latent) = split(&plan, x);
                occasion_aware_joint_observation_term_and_period(
                    &moved, &subject, &schedule, None, &latent, solver,
                )
                .unwrap()
            };
            let fourth = jet(&x0, 4);
            let (value, gradient, hessian) = second(&x0);
            let close = |a: f64, b: f64, tolerance: f64| {
                (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1.0)
            };
            assert!(close(fourth.value, value, 1e-12), "{kernel}: value");
            for i in 0..n {
                assert!(
                    close(fourth.d1[i], gradient[i], 1e-10),
                    "{kernel}: d1[{i}] {} vs {}",
                    fourth.d1[i],
                    gradient[i]
                );
                for j in 0..n {
                    assert!(
                        close(fourth.d2.get(i, j), hessian[i][j], 1e-9),
                        "{kernel}: d2[{i}][{j}] {} vs {}",
                        fourth.d2.get(i, j),
                        hessian[i][j]
                    );
                }
            }
            let h = 1e-5;
            let shifted = |c: usize, sign: f64| {
                let mut x = x0.clone();
                x[c] += sign * h;
                x
            };
            for c in 0..n {
                let (_, _, plus) = second(&shifted(c, 1.0));
                let (_, _, minus) = second(&shifted(c, -1.0));
                let third_plus = jet(&shifted(c, 1.0), 3);
                let third_minus = jet(&shifted(c, -1.0), 3);
                for a in 0..n {
                    for b in 0..n {
                        let fd = (plus[a][b] - minus[a][b]) / (2.0 * h);
                        assert!(
                            close(fourth.d3[[a, b, c]], fd, 2e-5),
                            "{kernel}: d3[{a},{b},{c}] {} vs fd {fd}",
                            fourth.d3[[a, b, c]]
                        );
                        for d in 0..n {
                            let fd =
                                (third_plus.d3[[a, b, d]] - third_minus.d3[[a, b, d]]) / (2.0 * h);
                            assert!(
                                close(fourth.d4[[a, b, d, c]], fd, 2e-5),
                                "{kernel}: d4[{a},{b},{d},{c}] {} vs fd {fd}",
                                fourth.d4[[a, b, d, c]]
                            );
                        }
                    }
                }
            }
        }
    }
}
