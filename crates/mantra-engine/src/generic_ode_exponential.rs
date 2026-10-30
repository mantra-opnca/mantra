//! Matrix-exponential execution of a `generic_ode` component proved affine in its state (issue
//! #139).
//!
//! Compilation proves `y' = A y + b` from the derivative expressions, with `A` and `b` free of the
//! state and constant between the breakpoints the engine segments on, and keeps `A` and `b` as a
//! tape over the derivatives' own leaves (`mantra_model::AffineStateForm`). This module is that
//! system as a [`LinearSystem`]: the generator is the tape evaluated at the seeding's carrier, so
//! every derivative order comes from the carrier as in every other loop. The event loop and the
//! step are the authored `matrix_exponential` component's own
//! ([`crate::matrix_exponential::simulate_linear_system`],
//! `kernel_steps::matrix_exponential::advance`), and what is `generic_ode`'s is kept: where each
//! dose shape lands, the rule for a recorded infusion stop, and the endpoint read-out (a
//! compartment or a declared output of the state).

use std::collections::BTreeMap;

use mantra_data::{DoseAdministration, SubjectEvents};
use mantra_model::{
    CompiledGenericOdeBackend, CompiledOdeComponent, DoseShape, DualNumber, ExecutableModelPlan,
    GenericOdeSolverPolicy, SemanticId,
};
use mantra_types::{MantraError, Result};

use crate::matrix_exponential::{
    simulate_linear_system, CompartmentIntegral, Generator, LinearSystem,
};
use crate::ode::{self, OdeDoseEffect};
use crate::Prediction;

/// Whether `model` is a `generic_ode` plan that executes on the matrix-exponential backend under
/// `solver` (its `backend` choice can ask for the integrator).
pub(crate) fn selected(model: &ExecutableModelPlan, solver: GenericOdeSolverPolicy) -> bool {
    model.generic_ode_backend(solver.backend) == Some(CompiledGenericOdeBackend::MatrixExponential)
}

/// Refuses, by name, an integrator-only primitive (the checkpointed adjoint, the directional
/// solves) on a plan the matrix exponential executes: the primitive integrates the `generic_ode`
/// right-hand side and has no form on this backend, as on every other exact kernel. The
/// integrator stays reachable through the solver policy's `backend`.
pub(crate) fn reject(
    model: &ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
    who: &str,
) -> Result<()> {
    if selected(model, solver) {
        return Err(MantraError::Unsupported(format!(
            "{who} integrates a generic_ode, and this one executes on the matrix-exponential \
backend because compilation proved it affine in its state (issue #139); request the integrator \
(GenericOdeSolverPolicy::backend = integrator, `--generic-ode-backend integrator`) to use it"
        )));
    }
    Ok(())
}

/// The doses a `generic_ode` resolves against its state (model `dose_values`, issue #99) are
/// instantaneous, at their own time, on either backend: the integrator resolves each one as it
/// reaches it and refuses a lagged or finite-duration one, and the shared loop, which would carry
/// them, is held to the same set. A `generic_ode` cannot source a lag, rate or duration from the
/// model, so only the record (or a decision-seeded lag, issue #66) can make a dose non-immediate.
fn require_immediate_resolved_doses(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<()> {
    // A plan whose doses resolve at execution only because decisions seed them (issue #66)
    // declares no dose values, and both backends carry its lagged and finite doses.
    if model
        .model
        .dose_value_blocks()
        .iter()
        .all(|(_, values)| values.is_empty())
    {
        return Ok(());
    }
    let events = crate::dose_events::events_for_execution(model, subject)?;
    for record in &events.events {
        let mantra_data::EventKind::Dose {
            rate,
            duration,
            lag,
            ..
        } = &record.event
        else {
            continue;
        };
        let lag_seeded = model.decision_seeds.as_ref().is_some_and(|layout| {
            layout
                .fields
                .contains_key(&(record.source_row, mantra_model::DoseSeedField::Lag))
        });
        let shifted = lag.is_some_and(|lag| lag != 0.0) || (lag.is_some() && lag_seeded);
        if rate.is_some() || duration.is_some() || shifted {
            return Err(MantraError::Unsupported(format!(
                "model dose_values on a {} model support instantaneous doses without a lag or \
infusion only (issue #99)",
                model.kernel.route_table().kernel
            )));
        }
    }
    Ok(())
}

/// A `generic_ode` component proved affine in its state.
struct AffineOde<'a> {
    ode: &'a CompiledOdeComponent,
}

impl LinearSystem for AffineOde<'_> {
    fn compartments<'a>(&self, model: &'a ExecutableModelPlan) -> Result<&'a [SemanticId]> {
        Ok(&ode::generic_ode_kernel(model)?.compartments)
    }

    fn generator<T: DualNumber>(
        &self,
        model: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
    ) -> Result<Generator<T>> {
        let (rates, constant) = model.generic_ode_affine_forward(fixed, random, &mut Vec::new())?;
        let constant_terms = self
            .ode
            .affine_state
            .form()
            .map_or(0, |form| form.constant_terms());
        Ok(Generator {
            rates,
            constant: (constant_terms > 0).then_some(constant),
        })
    }

    fn instantaneous_target(
        &self,
        _model: &ExecutableModelPlan,
        shape: DoseShape,
    ) -> Result<usize> {
        match ode::instantaneous_effect(self.ode, shape, ())? {
            OdeDoseEffect::Jump { index, .. } => Ok(index),
            _ => Err(transit_unsupported()),
        }
    }

    fn finite_target(
        &self,
        _model: &ExecutableModelPlan,
        administration: DoseAdministration,
    ) -> Result<usize> {
        ode::finite_dose_index(self.ode, administration)
    }

    fn stopped_rate(&self, active: f64, rate: f64) -> Result<f64> {
        let mut rates = [active];
        ode::stop_inflow(&mut rates, 0, rate)?;
        Ok(rates[0])
    }

    fn read<T: DualNumber>(
        &self,
        model: &ExecutableModelPlan,
        endpoint: usize,
        amounts: &[T],
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        time: f64,
    ) -> Result<T> {
        if model.reads_time {
            let mut at = fixed.clone();
            let dimension = amounts.first().map_or(0, DualNumber::dimension);
            at.insert(
                mantra_model::time_leaf_synthetic_id(),
                T::constant(time, dimension),
            );
            ode::endpoint_prediction(model, endpoint, amounts, &at, random)
        } else {
            ode::endpoint_prediction(model, endpoint, amounts, fixed, random)
        }
    }
}

/// Compilation refuses a transit input from the affine proof, so a component on this backend never
/// has one; defensive only.
fn transit_unsupported() -> MantraError {
    MantraError::Unsupported(
        "a transit-dosed generic_ode is not affine in its state and has no matrix-exponential \
execution"
            .into(),
    )
}

/// One subject at the derivative order `T` carries: `fixed`/`random` are seeded exactly as the
/// integrator's own loops seed them (`ode::seed_fixed_and_random` and its siblings), covariates
/// included.
pub(crate) fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    simulate_subject_integrating(model, subject, fixed, random, probes, None)
}

/// [`simulate_subject_forward`] that also integrates one compartment over a window exactly.
fn simulate_subject_integrating<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    integral: Option<CompartmentIntegral<'_>>,
) -> Result<Vec<(Prediction, T)>> {
    let ode = ode::generic_ode_kernel(model)?;
    require_immediate_resolved_doses(model, subject)?;
    if ode.affine_state.form().is_none() {
        return Err(MantraError::Unsupported(format!(
            "generic_ode `{}` is not affine in its state and has no matrix-exponential execution",
            ode.id.0
        )));
    }
    ode::require_bound_covariates(model, fixed)?;
    ode::check_endpoint_readouts(model)?;
    let dimension = fixed
        .values()
        .chain(random.values())
        .next()
        .map_or(0, DualNumber::dimension);
    // As the integrator's loops do: the covariate values in force at the state start are in `fixed` before
    // the dose context is seeded from it.
    let mut fixed = fixed.clone();
    let mut breakpoints = crate::covariates::generic_ode_breakpoints(model, subject)?;
    crate::covariates::apply_due_series_breakpoints(
        &mut breakpoints,
        &mut fixed,
        subject.state_start(),
        dimension,
    );
    let dose_context = crate::dose_events::styles::seeded(model, &fixed, random);
    simulate_linear_system(
        model,
        &AffineOde { ode },
        subject,
        &fixed,
        random,
        dose_context.as_ref(),
        probes,
        None,
        breakpoints,
        integral,
    )
}

/// The integral of the compartment endpoint `window.endpoint` observes over `window`, exactly:
/// every interval inside the window is propagated with the system augmented by the compartment's
/// running integral (issue #64's `ode_output_integral` on this backend). `Ok(false)` where the
/// endpoint observes a declared output, a nonlinear function of the state, which has no such
/// integral; the caller integrates it instead.
pub(crate) fn window_integral(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    window: &mut crate::ode::WindowIntegral,
) -> Result<bool> {
    let Some(compartment) = model.endpoints[window.endpoint].compartment_index else {
        return Ok(false);
    };
    let (fixed, random) = ode::seed_fixed_and_random(model, eta);
    simulate_subject_integrating(
        model,
        subject,
        &fixed,
        &random,
        None,
        Some(CompartmentIntegral {
            compartment,
            window,
        }),
    )?;
    Ok(true)
}

/// Every `AnalysisProbe` of `subject` (issue #64), read by the same loop and read-out an
/// observation takes. A decision-seeded plan (issue #66) reads its trajectory in the decision
/// block's coordinates, as the authored `matrix_exponential` component's probes do.
pub(crate) fn evaluate_probes(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<crate::derived_metrics::probe::TrajectoryPoint>> {
    let (fixed, random) = if model.decision_seeds.is_some() {
        model.seed_value(eta, None, None, None, &[])
    } else {
        ode::seed_fixed_and_random(model, eta)
    };
    let mut probes = Vec::new();
    simulate_subject_forward(model, subject, &fixed, &random, Some(&mut probes))?;
    Ok(probes)
}

/// One subject under occasion and period draws (issue #52), on the closed-form kernels' occasion
/// loop: the drive reseeds the leaves for the (occasion group, period group) in force, and every
/// series-covariate value entered so far is carried across the reseed.
pub(crate) fn simulate_subject_with_occasion<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    drive: &mut crate::occasions::OccasionDrive<'_, T, crate::matrix_exponential::SeedMaps<T>>,
) -> Result<Vec<(Prediction, T)>> {
    let ode = ode::generic_ode_kernel(model)?;
    require_immediate_resolved_doses(model, subject)?;
    ode::check_endpoint_readouts(model)?;
    let breakpoints = crate::covariates::generic_ode_breakpoints(model, subject)?;
    simulate_linear_system(
        model,
        &AffineOde { ode },
        subject,
        fixed,
        random,
        None,
        probes,
        Some(drive),
        breakpoints,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{
        compile_events, AnalysisProbeSide, DoseAdministration, EventKind, EventRecord,
    };
    use mantra_types::math;
    use mantra_types::SubjectId;

    /// `fixtures/two_compartment_iv_bolus` (`CL = 4, V1 = 20, Q = 8, V2 = 40`), which compilation
    /// proves affine and resolves to this backend.
    fn plan() -> ExecutableModelPlan {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/two_compartment_iv_bolus.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        assert!(selected(&plan, GenericOdeSolverPolicy::default()));
        plan
    }

    fn subject(events: Vec<(f64, EventKind)>) -> SubjectEvents {
        let records: Vec<EventRecord> = events
            .into_iter()
            .enumerate()
            .map(|(row, (time, event))| EventRecord {
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: Some(row as i32),
                source_row: row,
                event,
            })
            .collect();
        compile_events(&records).unwrap().subjects.remove(0)
    }

    fn bolus(amount: f64) -> EventKind {
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        }
    }

    /// The central amount after a 100 mg bolus, from the eigenvalues of the 2x2 rate matrix
    /// written out here, not through any production formula: `A(t) = D (a e^{-alpha t} + b
    /// e^{-beta t})`, and its integral over `[t0, t1]`.
    fn closed_form_integral(t0: f64, t1: f64) -> f64 {
        let (k10, k12, k21): (f64, f64, f64) = (4.0 / 20.0, 8.0 / 20.0, 8.0 / 40.0);
        let sum = k10 + k12 + k21;
        let root = (sum * sum - 4.0 * k10 * k21).sqrt();
        let (alpha, beta) = ((sum + root) / 2.0, (sum - root) / 2.0);
        let (a, b) = (
            (alpha - k21) / (alpha - beta),
            (k21 - beta) / (alpha - beta),
        );
        let part = |coefficient: f64, rate: f64| {
            coefficient / rate * (math::exp(-rate * t0) - math::exp(-rate * t1))
        };
        100.0 * (part(a, alpha) + part(b, beta))
    }

    /// A window integral of the central compartment on this backend is exact: it meets the closed
    /// form to rounding, the integrator's error-controlled integral to its tolerance, and adds one
    /// segment per interval inside the window.
    #[test]
    fn a_compartment_window_integral_is_exact() {
        let plan = plan();
        let probe = |side| EventKind::AnalysisProbe { side };
        let subject = subject(vec![
            (0.0, bolus(100.0)),
            (1.0, probe(AnalysisProbeSide::After)),
            (2.5, EventKind::Observation { value: 1.0 }),
            (5.0, probe(AnalysisProbeSide::Before)),
            (8.0, EventKind::Observation { value: 1.0 }),
        ]);
        let window = |start, end| crate::ode::WindowIntegral {
            endpoint: 0,
            start,
            end,
            absolute_tolerance: 1e-12,
            relative_tolerance: 1e-12,
            value: 0.0,
            segments: 0,
        };
        let eta = [0.0];
        let mut exact = window(1.0, 5.0);
        assert!(window_integral(&plan, &subject, &eta, &mut exact).unwrap());
        let truth = closed_form_integral(1.0, 5.0);
        assert!(
            (exact.value - truth).abs() <= 1e-12 * truth,
            "{} vs {truth}",
            exact.value
        );
        assert_eq!(exact.segments, 2);

        let mut integrated = window(1.0, 5.0);
        crate::evaluate_ode_window_integral(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy {
                backend: mantra_model::GenericOdeBackendChoice::Integrator,
                ..GenericOdeSolverPolicy::default()
            },
            &mut integrated,
        )
        .unwrap();
        assert!(
            (integrated.value - truth).abs() <= 1e-6 * truth,
            "{} vs {truth}",
            integrated.value
        );
        assert!((exact.value - integrated.value).abs() > 0.0);
    }

    /// A probe reads what an observation at the same time reads, on this backend's loop.
    #[test]
    fn a_probe_reads_what_an_observation_reads() {
        let plan = plan();
        let events = |at: EventKind| subject(vec![(0.0, bolus(100.0)), (3.0, at)]);
        let probes = evaluate_probes(
            &plan,
            &events(EventKind::AnalysisProbe {
                side: AnalysisProbeSide::Before,
            }),
            &[0.1],
        )
        .unwrap();
        let (fixed, random) = ode::seed_fixed_and_random(&plan, &[0.1]);
        let observed = simulate_subject_forward(
            &plan,
            &events(EventKind::Observation { value: 1.0 }),
            &fixed,
            &random,
            None,
        )
        .unwrap();
        assert_eq!(probes.len(), 1);
        assert_eq!(probes[0].value, observed[0].1.value());
        assert_eq!(probes[0].gradient, observed[0].1.gradient_vector());
    }
}
