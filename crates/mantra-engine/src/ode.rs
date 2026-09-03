//! diffsol-backed executor for `StructuralComponent::GenericOde` components — the arbitrary-ODE
//! event-propagation path alongside `propagate`'s closed-form analytical kernel (see
//! `crate::simulate_subject_forward`). Segment/event handling mirrors that kernel's own
//! `State`/`propagate` shape exactly: one diffsol solve per elapsed interval between consecutive
//! event records, boundary effects (bolus/infusion) applied outside the solver. diffsol's own
//! native `.reset(...)`/mass-matrix event machinery is not used, matching the validated pattern
//! in `validation/solver-spike/README.md`.
//!
//! Capability boundary (see `docs/architecture.md` and issue #29/#30): this module gives value
//! simulation and first-order forward sensitivities in `[fixed_log; eta]` coordinates only —
//! diffsol's public API provides first-order forward sensitivities natively, not a second-order
//! (Hessian) forward-sensitivity solve. `evaluate_subject_conditional_mode` therefore requires
//! `EtaOptimizerMode::FisherScoring` (Gauss-Newton curvature, first order) and never reaches the
//! `DampedNewton` path or the population `LaplaceContinuous` objective's post-convergence Hessian
//! — both need a real eta-Hessian, tracked as issue #30.

use std::collections::BTreeMap;
use std::rc::Rc;

use diffsol::{
    DenseMatrix, NalgebraLU, NalgebraMat, NalgebraVec, OdeBuilder, SensitivitiesOdeSolverMethod,
};
use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_model::{
    CompiledComponent, CompiledOdeComponent, DualNumber, EtaOptimizerMode, ExecutableModelPlan,
    ForwardValue, PredictionSource, RuntimePolicy,
};
use mantra_types::{MantraError, Result, SemanticId, SubjectId};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    backtracking_line_search, conditional_nll, conditional_nll_gradient, damped_newton_direction,
    eta_fisher_information, simulate_subject, Prediction, PredictionRecordState,
};

type M = NalgebraMat<f64>;
type LS = NalgebraLU<f64>;
type V = NalgebraVec<f64>;

/// A `GenericOde` component's boundary state at one event-record time: each compartment's value
/// plus its exact forward derivatives in the same `[fixed_log; eta]` coordinate order
/// `ForwardValue` uses everywhere else in this crate, and the currently active exogenous infusion
/// rate (plain data, never differentiated — dosing amounts and rates are never model parameters).
#[derive(Debug, Clone)]
struct OdeState {
    compartments: Vec<ForwardValue>,
    infusion_rate: f64,
    time: f64,
}

/// `id -> position in the [fixed_log_coordinates(); eta_ids] joint coordinate`, the same
/// convention `mantra_model::ExecutableModelPlan::differentiated_individual_values` seeds
/// `ForwardValue`s with — needed by `sens`'s closure to know which slot of diffsol's own
/// direction vector `v` corresponds to a given `Fixed`/`RandomEffect` id.
fn coordinate_index(model: &ExecutableModelPlan) -> BTreeMap<SemanticId, usize> {
    let mut index = BTreeMap::new();
    for (position, id) in model.fixed_parameter_ids.iter().enumerate() {
        index.insert(id.clone(), position);
    }
    for (position, id) in model.eta_ids.iter().enumerate() {
        index.insert(id.clone(), model.fixed_parameter_ids.len() + position);
    }
    index
}

/// Seeds every declared population parameter and every eta as a `ForwardValue` in the joint
/// `[fixed_log_coordinates(); eta_ids]` coordinate — the same seeding
/// `ExecutableModelPlan::differentiated_individual_values` uses for the analytical kernel's
/// `clearance`/`volume`/`absorption_rate` scalars, reimplemented here because a `GenericOde`
/// component's derivatives reference parameters directly by id rather than through those three
/// named slots (see `docs/architecture.md`'s note on why the ODE path bypasses the
/// `*IndividualValues` structs entirely).
pub(crate) fn seed_fixed_and_random(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> (
    BTreeMap<SemanticId, ForwardValue>,
    BTreeMap<SemanticId, ForwardValue>,
) {
    let dimension = model.fixed_parameter_ids.len() + model.eta_ids.len();
    let fixed = model
        .model
        .parameters
        .iter()
        .map(|parameter| {
            let mut derivatives = vec![0.0; dimension];
            if let Some(index) = model
                .fixed_parameter_ids
                .iter()
                .position(|id| *id == parameter.id)
            {
                // Coordinate is log(parameter): d(parameter)/d(log parameter) = parameter.
                derivatives[index] = parameter.value;
            }
            (
                parameter.id.clone(),
                ForwardValue {
                    value: parameter.value,
                    derivatives,
                },
            )
        })
        .collect();
    let random = model
        .eta_ids
        .iter()
        .cloned()
        .enumerate()
        .map(|(index, id)| {
            let mut derivatives = vec![0.0; dimension];
            derivatives[model.fixed_parameter_ids.len() + index] = 1.0;
            (
                id,
                ForwardValue {
                    value: eta[index],
                    derivatives,
                },
            )
        })
        .collect();
    (fixed, random)
}

fn generic_ode_kernel(model: &ExecutableModelPlan) -> Result<&CompiledOdeComponent> {
    match &model.kernel {
        CompiledComponent::GenericOde(ode) => Ok(ode),
        CompiledComponent::OneCompartmentLinear(_) => Err(MantraError::Unsupported(
            "this function requires a generic_ode component".into(),
        )),
    }
}

/// One diffsol solve advancing `state` by `target - state.time`, always computing first-order
/// forward sensitivities (dimension is always `fixed_parameter_ids.len() + eta_ids.len() >= 2`,
/// since `compile()` requires at least one structural fixed parameter and a non-empty
/// random-effect block — there is no zero-dimension "value only" diffsol path; `simulate_subject`
/// simply discards the derivatives it doesn't need). Every dosing/infusion boundary is applied
/// by the caller (`simulate_subject_ode_forward`) outside this function, exactly like the spike's
/// proven per-segment pattern (`validation/solver-spike/README.md`): diffsol only ever integrates
/// one smooth segment at a time, seeded from an already-known `(y0, dy0/dp)`.
fn solve_ode_segment(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeState,
    target: f64,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    coordinate_of: &BTreeMap<SemanticId, usize>,
) -> Result<OdeState> {
    let dt = target - state.time;
    if dt < 0.0 {
        return Err(MantraError::Validation(
            "events are not time ordered".into(),
        ));
    }
    if dt == 0.0 {
        return Ok(state.clone());
    }

    let n = ode.compartments.len();
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    let dose_index = ode
        .compartments
        .iter()
        .position(|id| *id == ode.dose_compartment)
        .ok_or_else(|| MantraError::Validation("generic_ode dose_compartment not found".into()))?;

    let y0: Vec<f64> = state.compartments.iter().map(|c| c.value).collect();
    let dy0_dp: Vec<Vec<f64>> = (0..dimension)
        .map(|k| {
            state
                .compartments
                .iter()
                .map(|c| c.derivatives[k])
                .collect()
        })
        .collect();

    let compartment_ids = ode.compartments.clone();
    let fixed_values: BTreeMap<SemanticId, f64> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let random_values: BTreeMap<SemanticId, f64> = random
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let infusion_rate = state.infusion_rate;

    let rhs_plan = plan.clone();
    let rhs_compartments = compartment_ids.clone();
    let rhs_fixed = fixed_values.clone();
    let rhs_random = random_values.clone();
    let rhs = move |x: &V, _p: &V, _t: f64, y: &mut V| {
        let state_map: BTreeMap<SemanticId, ForwardValue> = rhs_compartments
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), ForwardValue::constant(x[i], 0)))
            .collect();
        let fixed_map: BTreeMap<SemanticId, ForwardValue> = rhs_fixed
            .iter()
            .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
            .collect();
        let random_map: BTreeMap<SemanticId, ForwardValue> = rhs_random
            .iter()
            .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
            .collect();
        for i in 0..n {
            // A domain violation (e.g. log of a negative value) mid-step is expected during an
            // implicit solver's exploratory Newton iterations; propagate it as NaN so diffsol's
            // own step-size controller can reject and retry, rather than treating every transient
            // domain excursion as a hard failure (diffsol's own solve still fails with a typed
            // `DiffsolError` if the stepper cannot recover — see the caller's error mapping).
            let base = rhs_plan
                .ode_derivative_forward(i, &fixed_map, &random_map, &state_map)
                .map(|value| value.value)
                .unwrap_or(f64::NAN);
            y[i] = base + if i == dose_index { infusion_rate } else { 0.0 };
        }
    };

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    let jac_fixed = fixed_values.clone();
    let jac_random = random_values.clone();
    let jac = move |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        let state_map: BTreeMap<SemanticId, ForwardValue> = jac_compartments
            .iter()
            .enumerate()
            .map(|(i, id)| {
                (
                    id.clone(),
                    ForwardValue {
                        value: x[i],
                        derivatives: vec![v[i]],
                    },
                )
            })
            .collect();
        let fixed_map: BTreeMap<SemanticId, ForwardValue> = jac_fixed
            .iter()
            .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
            .collect();
        let random_map: BTreeMap<SemanticId, ForwardValue> = jac_random
            .iter()
            .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
            .collect();
        for i in 0..n {
            y[i] = jac_plan
                .ode_derivative_forward(i, &fixed_map, &random_map, &state_map)
                .map(|value| value.derivatives[0])
                .unwrap_or(f64::NAN);
        }
    };

    let sens_plan = plan.clone();
    let sens_compartments = compartment_ids.clone();
    let sens_fixed = fixed_values.clone();
    let sens_random = random_values.clone();
    let sens_coordinate_of = coordinate_of.clone();
    let sens = move |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        let state_map: BTreeMap<SemanticId, ForwardValue> = sens_compartments
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), ForwardValue::constant(x[i], 1)))
            .collect();
        // Fixed effects live on the log-positive chart everywhere else in this crate
        // (`ExecutableModelPlan::differentiated_individual_values`,
        // `ode::seed_fixed_and_random`): `d(parameter)/d(log parameter) = parameter`, so a unit
        // step `v[idx]` along the log-coordinate direction seeds a tangent of `v[idx] * value` on
        // the *natural*-scale `Fixed{id}` this component's derivative expressions actually
        // evaluate. Random effects have no such chart — `eta` coordinates are the natural
        // `RandomEffect{id}` value directly, so their seed is the identity `v[idx]`.
        let fixed_map: BTreeMap<SemanticId, ForwardValue> = sens_fixed
            .iter()
            .map(|(id, value)| {
                let tangent = sens_coordinate_of
                    .get(id)
                    .map_or(0.0, |&idx| v[idx] * value);
                (
                    id.clone(),
                    ForwardValue {
                        value: *value,
                        derivatives: vec![tangent],
                    },
                )
            })
            .collect();
        let random_map: BTreeMap<SemanticId, ForwardValue> = sens_random
            .iter()
            .map(|(id, value)| {
                let tangent = sens_coordinate_of.get(id).map_or(0.0, |&idx| v[idx]);
                (
                    id.clone(),
                    ForwardValue {
                        value: *value,
                        derivatives: vec![tangent],
                    },
                )
            })
            .collect();
        for i in 0..n {
            y[i] = sens_plan
                .ode_derivative_forward(i, &fixed_map, &random_map, &state_map)
                .map(|value| value.derivatives[0])
                .unwrap_or(f64::NAN);
        }
    };

    let y0_for_init = y0.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };
    let dy0_dp_for_init = dy0_dp.clone();
    let init_sens = move |_p: &V, _t: f64, v: &V, y: &mut V| {
        for i in 0..n {
            y[i] = dy0_dp_for_init
                .iter()
                .enumerate()
                .map(|(k, row)| v[k] * row[i])
                .sum();
        }
    };

    // Mid-range of the tolerance sweep validated in `validation/solver-spike/README.md`
    // (errors around 1e-8-1e-9 against the independent oracle at this tolerance across every
    // fixture shape tested there).
    let rtol = 1e-8;
    let atol = 1e-10;
    let p = vec![0.0; dimension];

    let problem = OdeBuilder::<M>::new()
        .p(p)
        .rtol(rtol)
        .atol(vec![atol; n])
        .sens_rtol(rtol)
        .sens_atol(vec![atol; n])
        .rhs_sens_implicit(rhs, jac, sens)
        .init_sens(init, init_sens, n)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;

    let mut solver = problem
        .bdf_sens::<LS>()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;

    let (y_mat, sens_mats, _stop) = solver
        .solve_dense_sensitivities(&[dt])
        .map_err(|e| MantraError::Numerical(format!("generic_ode solve failed: {e}")))?;

    let mut compartments = Vec::with_capacity(n);
    for i in 0..n {
        let value = y_mat.get_index(i, 0);
        let derivatives: Vec<f64> = (0..dimension)
            .map(|k| sens_mats[k].get_index(i, 0))
            .collect();
        compartments.push(ForwardValue { value, derivatives });
    }

    Ok(OdeState {
        compartments,
        infusion_rate,
        time: target,
    })
}

/// The `GenericOde` analogue of `crate::simulate_subject_forward`: iterates `subject.events`,
/// advancing state one diffsol solve per elapsed interval, applying each event's boundary effect
/// (bolus/infusion/observation) exactly like the closed-form kernel's own `State`/`propagate`
/// loop. `fixed`/`random` must already be seeded as `ForwardValue`s in the joint
/// `[fixed_log_coordinates(); eta_ids]` coordinate (see `seed_fixed_and_random`).
pub(crate) fn simulate_subject_ode_forward(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
) -> Result<Vec<(Prediction, ForwardValue)>> {
    let ode = generic_ode_kernel(model)?;
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());
    let n = ode.compartments.len();
    let endpoint_index = match &model.model.endpoints[0].prediction {
        PredictionSource::Compartment { id } => ode
            .compartments
            .iter()
            .position(|c| c == id)
            .ok_or_else(|| {
                MantraError::Validation("endpoint references unresolved compartment".into())
            })?,
        PredictionSource::CentralConcentration => {
            return Err(MantraError::Unsupported(
                "central_concentration prediction requires a one_compartment_linear component"
                    .into(),
            ))
        }
    };

    let plan = Rc::new(model.clone());
    let coordinate_of = coordinate_index(model);
    let mut state = OdeState {
        compartments: vec![ForwardValue::constant(0.0, dimension); n],
        infusion_rate: 0.0,
        time: 0.0,
    };
    let mut predictions = Vec::new();
    for record in &subject.events {
        state = solve_ode_segment(
            ode,
            &plan,
            &state,
            record.time,
            fixed,
            random,
            &coordinate_of,
        )?;
        match record.event {
            EventKind::BolusDose { amount } => {
                let dose_index = ode
                    .compartments
                    .iter()
                    .position(|id| *id == ode.dose_compartment)
                    .expect("dose_compartment validated at compile time");
                state.compartments[dose_index] =
                    state.compartments[dose_index].add(&ForwardValue::constant(amount, dimension));
            }
            EventKind::OralDose { .. } => {
                return Err(MantraError::Validation(
                    "oral event used with a generic_ode model; declare a depot compartment and \
dose it with bolus/infusion instead"
                        .into(),
                ));
            }
            EventKind::InfusionStart { rate } => {
                state.infusion_rate += rate;
            }
            EventKind::InfusionStop { rate } => {
                if state.infusion_rate + 1e-12 < rate {
                    return Err(MantraError::Validation(
                        "infusion stop exceeds active rate".into(),
                    ));
                }
                state.infusion_rate = (state.infusion_rate - rate).max(0.0);
            }
            EventKind::Observation { value } => {
                let dual = state.compartments[endpoint_index].clone();
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: dual.value,
                        record_state: PredictionRecordState::Observed,
                        observation: Some(value),
                        lloq: None,
                        exclusion_reason: None,
                    },
                    dual,
                ));
            }
            EventKind::CensoredObservation { lloq } => {
                let dual = state.compartments[endpoint_index].clone();
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: dual.value,
                        record_state: PredictionRecordState::Censored,
                        observation: None,
                        lloq: Some(lloq),
                        exclusion_reason: None,
                    },
                    dual,
                ));
            }
            EventKind::MissingObservation => {
                let dual = state.compartments[endpoint_index].clone();
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: dual.value,
                        record_state: PredictionRecordState::Missing,
                        observation: None,
                        lloq: None,
                        exclusion_reason: None,
                    },
                    dual,
                ));
            }
            EventKind::ExcludedObservation { value, ref reason } => {
                let dual = state.compartments[endpoint_index].clone();
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: dual.value,
                        record_state: PredictionRecordState::Excluded,
                        observation: value,
                        lloq: None,
                        exclusion_reason: Some(reason.clone()),
                    },
                    dual,
                ));
            }
        }
    }
    Ok(predictions)
}

/// A `GenericOde` subject's `FisherScoring`-only conditional-mode (`eta_hat`) fit: no
/// `laplace_nll`/`hessian_log_determinant` fields at all, not `Option`s that are always `None` —
/// this type has no slot for a quantity this component kind never computes (see the capability
/// boundary in this module's doc comment and `docs/architecture.md`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionalModeEvaluation {
    pub subject: SubjectId,
    pub eta: Vec<f64>,
    pub conditional_nll: f64,
    pub iterations: usize,
    pub converged: bool,
    pub gradient_norm: f64,
    pub predictions: Vec<Prediction>,
}

/// A population of `ConditionalModeEvaluation`s. Unlike `PopulationEvaluation`, there is no
/// aggregate `objective`/`objective_name`: summing per-subject `conditional_nll` is not the
/// `LaplaceContinuous` population objective (that needs the Laplace log-determinant term, which
/// needs a real eta-Hessian — see this module's doc comment), and reporting it under that name
/// would misstate what was computed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopulationConditionalModeEvaluation {
    pub subjects: Vec<ConditionalModeEvaluation>,
    pub failed_subjects: usize,
}

/// `FisherScoring`-only conditional-mode fitting for a `GenericOde`-backed model: the same
/// damped Gauss-Newton loop `evaluate_subject` runs under `EtaOptimizerMode::FisherScoring`
/// (`crate::damped_newton_direction`/`crate::backtracking_line_search`, shared unchanged), but
/// never reaching the post-convergence Hessian call `evaluate_subject` always makes for the
/// Laplace log-determinant term. Requires `policy.eta_optimizer == FisherScoring`; `DampedNewton`
/// is rejected immediately (issue #30 tracks closing this gap).
pub fn evaluate_subject_conditional_mode(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<ConditionalModeEvaluation> {
    if policy.eta_optimizer != EtaOptimizerMode::FisherScoring {
        return Err(MantraError::Unsupported(
            "generic_ode conditional-mode fitting requires RuntimePolicy.eta_optimizer = \
FisherScoring; DampedNewton needs a full eta-Hessian, unsupported for generic_ode components \
pending issue #30"
                .into(),
        ));
    }
    let mut eta = vec![0.0; model.eta_dimension()];
    let objective = |value: &[f64]| conditional_nll(model, subject, value);
    let mut converged = false;
    let mut iterations = 0;
    let mut gradient_norm = 0.0;
    for iteration in 0..policy.eta_max_iterations {
        iterations = iteration + 1;
        let (_, gradient) = conditional_nll_gradient(model, subject, &eta)?;
        let curvature = eta_fisher_information(model, subject, &eta)?;
        gradient_norm = gradient.iter().map(|v| v * v).sum::<f64>().sqrt();
        if gradient_norm <= policy.eta_tolerance {
            converged = true;
            break;
        }
        let direction = damped_newton_direction(&gradient, &curvature)?;
        match backtracking_line_search(objective, &eta, &direction)? {
            Some(candidate) => eta = candidate,
            None => break,
        }
    }
    let conditional_nll = objective(&eta)?;
    let predictions = simulate_subject(model, subject, &eta)?;
    Ok(ConditionalModeEvaluation {
        subject: subject.subject.clone(),
        eta,
        conditional_nll,
        iterations,
        converged,
        gradient_norm,
        predictions,
    })
}

/// Population-level `evaluate_subject_conditional_mode`, parallelized the same way
/// `crate::evaluate_population` is (rayon `par_iter`, optional `RuntimePolicy.num_threads`).
pub fn evaluate_population_conditional_mode(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<PopulationConditionalModeEvaluation> {
    let mut ordered_subjects: Vec<_> = population.subjects.iter().collect();
    ordered_subjects.sort_by(|left, right| left.subject.cmp(&right.subject));

    let evaluate_all = || -> Result<Vec<ConditionalModeEvaluation>> {
        ordered_subjects
            .par_iter()
            .map(|subject| {
                evaluate_subject_conditional_mode(model, subject, policy).map_err(|error| {
                    MantraError::Numerical(format!("subject {} failed: {error}", subject.subject.0))
                })
            })
            .collect()
    };

    let subjects = if let Some(threads) = policy.num_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| {
                MantraError::Numerical(format!("failed to initialize thread pool: {e}"))
            })?;
        pool.install(evaluate_all)?
    } else {
        evaluate_all()?
    };

    let failed_subjects = subjects.iter().filter(|value| !value.converged).count();

    Ok(PopulationConditionalModeEvaluation {
        subjects,
        failed_subjects,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulate_subject_with_sensitivities;
    use mantra_data::{compile_events, EventRecord};
    use mantra_model::{
        Endpoint, Expression, IndividualParameter, ObservationLikelihood, ParameterDomain,
        ParameterRole, PopulationParameter, RandomEffectBlock, ScientificModel,
        StructuralComponent,
    };
    use mantra_types::Unit;

    /// A one-compartment IV-bolus model expressed via `StructuralComponent::GenericOde`
    /// (`dCentral/dt = -(CL_i/V_i) * Central`), physically identical to
    /// `fixtures/one_compartment_iv_bolus`-style analytical fixtures, so the diffsol-backed
    /// prediction has a known closed form (`Dose * exp(-(CL/V) * t)`) to check against.
    fn one_compartment_generic_ode_model(cl: f64, v: f64) -> ExecutableModelPlan {
        let model = ScientificModel {
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 0.1,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Divide {
                                numerator: Box::new(Expression::Individual {
                                    id: SemanticId("CL_i".into()),
                                }),
                                denominator: Box::new(Expression::Individual {
                                    id: SemanticId("V_i".into()),
                                }),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }],
                dose_compartment: SemanticId("Central".into()),
            }],
            endpoints: vec![Endpoint {
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
        };
        model.compile().unwrap()
    }

    fn bolus_then_observations(dose: f64, times: &[f64]) -> mantra_data::SubjectEvents {
        let mut records = vec![EventRecord {
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::BolusDose { amount: dose },
        }];
        for (index, &t) in times.iter().enumerate() {
            records.push(EventRecord {
                subject: SubjectId("s1".into()),
                time: t,
                order: None,
                source_row: index + 1,
                event: EventKind::Observation { value: 1.0 },
            });
        }
        compile_events(&records).unwrap().subjects.remove(0)
    }

    #[test]
    fn generic_ode_bolus_matches_closed_form_and_finite_difference_sensitivities() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let subject = bolus_then_observations(dose, &times);

        let eta = vec![0.0];
        let sensitivities = simulate_subject_with_sensitivities(&plan, &subject, &eta).unwrap();
        assert_eq!(sensitivities.len(), times.len());

        let k = cl / v;
        for (sensitivity, &t) in sensitivities.iter().zip(times.iter()) {
            let expected = dose * (-k * t).exp();
            let got = sensitivity.prediction.prediction;
            let rel = (got - expected).abs() / expected.abs().max(1e-9);
            assert!(rel < 1e-6, "t={t}: got={got} expected={expected}");
        }

        // Central finite-difference cross-check of the fixed-log(CL) sensitivity, via a
        // perturbed re-simulation of the whole diffsol path — independent of the AD wiring under
        // test (this exercises `jac`/`sens`; the closed-form check above exercises `rhs`/`init`).
        let h: f64 = 1e-4;
        let plan_plus = one_compartment_generic_ode_model(cl * h.exp(), v);
        let plan_minus = one_compartment_generic_ode_model(cl * (-h).exp(), v);
        let predictions_plus = simulate_subject(&plan_plus, &subject, &eta).unwrap();
        let predictions_minus = simulate_subject(&plan_minus, &subject, &eta).unwrap();
        for ((sensitivity, plus), minus) in sensitivities
            .iter()
            .zip(predictions_plus.iter())
            .zip(predictions_minus.iter())
        {
            let fd = (plus.prediction - minus.prediction) / (2.0 * h);
            let exact = sensitivity.fixed_log_derivatives[0];
            let scale = exact.abs().max(1.0);
            assert!((fd - exact).abs() / scale < 1e-4, "fd={fd} exact={exact}");
        }
    }

    #[test]
    fn generic_ode_infusion_segments_match_closed_form() {
        let cl = 4.0;
        let v = 20.0;
        let k = cl / v;
        let rate = 50.0;
        let stop = 2.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let records = vec![
            EventRecord {
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::InfusionStart { rate },
            },
            EventRecord {
                subject: SubjectId("s1".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 1.0 },
            },
            EventRecord {
                subject: SubjectId("s1".into()),
                time: stop,
                order: None,
                source_row: 2,
                event: EventKind::InfusionStop { rate },
            },
            EventRecord {
                subject: SubjectId("s1".into()),
                time: 5.0,
                order: None,
                source_row: 3,
                event: EventKind::Observation { value: 1.0 },
            },
        ];
        let subject = compile_events(&records).unwrap().subjects.remove(0);
        let predictions = simulate_subject(&plan, &subject, &[0.0]).unwrap();
        assert_eq!(predictions.len(), 2);

        let during_infusion = (rate / k) * (1.0 - (-k * 1.0f64).exp());
        let at_stop = (rate / k) * (1.0 - (-k * stop).exp());
        let after_stop = at_stop * (-k * (5.0 - stop)).exp();

        let rel = |got: f64, expected: f64| (got - expected).abs() / expected.abs().max(1e-9);
        assert!(
            rel(predictions[0].prediction, during_infusion) < 1e-6,
            "during infusion: got={} expected={during_infusion}",
            predictions[0].prediction
        );
        assert!(
            rel(predictions[1].prediction, after_stop) < 1e-6,
            "after infusion stop: got={} expected={after_stop}",
            predictions[1].prediction
        );
    }

    #[test]
    fn generic_ode_rejects_oral_event() {
        let plan = one_compartment_generic_ode_model(4.0, 20.0);
        let records = vec![EventRecord {
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::OralDose { amount: 100.0 },
        }];
        let subject = compile_events(&records).unwrap().subjects.remove(0);
        let result = simulate_subject(&plan, &subject, &[0.0]);
        assert!(matches!(result, Err(MantraError::Validation(_))));
    }

    #[test]
    fn generic_ode_conditional_mode_requires_fisher_scoring_and_rejects_laplace() {
        let plan = one_compartment_generic_ode_model(4.0, 20.0);
        let subject = bolus_then_observations(100.0, &[1.0, 2.0]);

        let mut policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::DampedNewton,
            ..RuntimePolicy::default()
        };
        assert!(matches!(
            evaluate_subject_conditional_mode(&plan, &subject, &policy),
            Err(MantraError::Unsupported(_))
        ));

        policy.eta_optimizer = EtaOptimizerMode::FisherScoring;
        let fit = evaluate_subject_conditional_mode(&plan, &subject, &policy).unwrap();
        assert!(fit.converged);
        assert_eq!(fit.predictions.len(), 2);

        assert!(matches!(
            crate::evaluate_subject(&plan, &subject, &policy),
            Err(MantraError::Unsupported(_))
        ));
    }
}
