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
    // Issue #437: the primitive integrates the whole state, and the declared split solves a block
    // of it in closed form; mixing the two would differentiate another law than the objective's.
    if solver.backend == mantra_model::GenericOdeBackendChoice::AffineSplit {
        return Err(MantraError::Unsupported(format!(
            "{who} integrates the whole generic_ode state and has no form for the affine_split \
backend, which solves the feed-forward affine block in closed form; select \
`--generic-ode-backend auto` or `integrator` to use it"
        )));
    }
    if selected(model, solver) {
        return Err(MantraError::Unsupported(format!(
            "{who} integrates a generic_ode, and this one executes on the matrix-exponential \
backend because compilation proved it affine in its state (issue #139); request the integrator \
(GenericOdeSolverPolicy::backend = integrator, `--generic-ode-backend integrator`) to use it"
        )));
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
        record: &mantra_data::EventRecord,
        clocks: &BTreeMap<SemanticId, f64>,
    ) -> Result<T> {
        let time = record.time;
        if !model.reads_time && clocks.is_empty() {
            return ode::endpoint_prediction_at_record(
                model, endpoint, record, amounts, fixed, random,
            );
        }
        let mut at = fixed.clone();
        let dimension = amounts.first().map_or(0, DualNumber::dimension);
        if model.reads_time {
            at.insert(
                mantra_model::time_leaf_synthetic_id(),
                T::constant(time, dimension),
            );
        }
        for (id, value) in clocks {
            at.insert(id.clone(), T::constant(*value, dimension));
        }
        ode::endpoint_prediction_at_record(model, endpoint, record, amounts, &at, random)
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
pub(crate) fn simulate_subject_forward<T: DualNumber + 'static>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    simulate_subject_integrating(model, subject, fixed, random, probes, None)
}

/// [`simulate_subject_forward`]'s predictions at seeds of no derivative width (issue #434): run on
/// the stack carrier `FirstOrderFixed<0>`, whose arithmetic on a value is `ForwardValue`'s, where
/// `ForwardValue` allocated a vector for every intermediate of every matrix product. The same
/// predictions to the bit (`the_value_pass_on_the_stack_carrier_is_the_heap_pass_to_the_bit`).
/// Seeds that carry a derivative (a decision block's) run on `ForwardValue` as they did.
pub(crate) fn simulate_subject_values(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, mantra_model::ForwardValue>,
    random: &BTreeMap<SemanticId, mantra_model::ForwardValue>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<Prediction>> {
    let predictions = |rows: Vec<(Prediction, _)>| rows.into_iter().map(|(p, _)| p).collect();
    if fixed
        .values()
        .chain(random.values())
        .any(|value| !value.derivatives.is_empty())
    {
        return simulate_subject_forward(model, subject, fixed, random, probes).map(predictions);
    }
    type Value = mantra_model::FirstOrderFixed<0>;
    let lower =
        |map: &BTreeMap<SemanticId, mantra_model::ForwardValue>| -> BTreeMap<SemanticId, Value> {
            map.iter()
                .map(|(id, value)| (id.clone(), Value::constant(value.value, 0)))
                .collect()
        };
    simulate_subject_forward::<Value>(model, subject, &lower(fixed), &lower(random), probes)
        .map(|rows| rows.into_iter().map(|(p, _)| p).collect())
}

/// [`simulate_subject_forward`] that also integrates one compartment over a window exactly.
fn simulate_subject_integrating<T: DualNumber + 'static>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    integral: Option<CompartmentIntegral<'_>>,
) -> Result<Vec<(Prediction, T)>> {
    let ode = ode::generic_ode_kernel(model)?;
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
pub(crate) fn simulate_subject_with_occasion<T: DualNumber + 'static>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    drive: &mut crate::occasions::OccasionDrive<'_, T, crate::matrix_exponential::DrivenSeeds<T>>,
) -> Result<Vec<(Prediction, T)>> {
    let ode = ode::generic_ode_kernel(model)?;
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
                record_values: Default::default(),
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

    /// On every package of the repository the matrix exponential executes, at several effect
    /// vectors, under bolus, infusion and extravascular doses: the value pass on the stack carrier
    /// gives the heap carrier's predictions to the bit, or the same error (issue #434). Fails under
    /// a carrier operation that rounds differently from `ForwardValue`'s on a value.
    #[test]
    fn the_value_pass_on_the_stack_carrier_is_the_heap_pass_to_the_bit() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut paths: Vec<_> = std::iter::once(root.join("fixtures"))
            .chain(
                std::fs::read_dir(root.join("validation"))
                    .unwrap()
                    .map(|entry| entry.unwrap().path().join("fixtures")),
            )
            .flat_map(|dir| std::fs::read_dir(dir).into_iter().flatten())
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.to_string_lossy().ends_with(".model.json"))
            .collect();
        paths.sort();
        let infusion = EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(60.0),
            rate: Some(30.0),
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        };
        let oral = EventKind::Dose {
            administration: DoseAdministration::Extravascular,
            amount: Some(80.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        };
        let observe = || EventKind::Observation { value: 1.0 };
        let subjects = [
            subject(vec![
                (0.0, bolus(100.0)),
                (0.5, observe()),
                (1.0, infusion),
                (2.5, observe()),
                (8.0, observe()),
            ]),
            subject(vec![
                (0.0, oral.clone()),
                (0.75, observe()),
                (12.0, oral),
                (13.0, observe()),
                (24.0, observe()),
            ]),
        ];
        let (mut compared, mut plans) = (0, 0);
        for path in paths {
            let Ok(loaded) = mantra_model::load_model_package(&std::fs::read(&path).unwrap())
            else {
                continue;
            };
            let Ok(plan) = loaded.package.compile() else {
                continue;
            };
            if !selected(&plan, GenericOdeSolverPolicy::default())
                || plan.decision_seeds.is_some()
                || !plan.covariate_ids().is_empty()
            {
                continue;
            }
            plans += 1;
            let q = plan.eta_ids.len();
            for scale in [0.0, 0.3, -0.8] {
                let eta: Vec<f64> = (0..q)
                    .map(|j| scale * math::cos(0.7 * j as f64 + 0.2))
                    .collect();
                let (fixed, random) = plan.seed_value(&eta, None, None, None, &[]);
                for events in &subjects {
                    let heap = simulate_subject_forward(&plan, events, &fixed, &random, None);
                    let stack = simulate_subject_values(&plan, events, &fixed, &random, None);
                    match (heap, stack) {
                        (Ok(heap), Ok(stack)) => {
                            let heap: Vec<u64> =
                                heap.iter().map(|(p, _)| p.prediction.to_bits()).collect();
                            let stack: Vec<u64> =
                                stack.iter().map(|p| p.prediction.to_bits()).collect();
                            assert_eq!(heap, stack, "{} at {eta:?}", path.display());
                            compared += 1;
                        }
                        (Err(a), Err(b)) => {
                            assert_eq!(a.to_string(), b.to_string(), "{}", path.display())
                        }
                        (heap, stack) => panic!(
                            "{}: heap {:?}, stack {:?}",
                            path.display(),
                            heap.err(),
                            stack.err()
                        ),
                    }
                }
            }
        }
        eprintln!("{plans} plans, {compared} subjects compared");
        assert!(plans >= 3 && compared >= 15, "{plans} {compared}");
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
