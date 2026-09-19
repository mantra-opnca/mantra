//! Closed-form event-propagation kernel for `StructuralComponent::TransitAbsorptionLinear` (issue #62):
//! a linear mammillary PK component (central compartment plus 0-3 peripheral compartments) receiving
//! drug via transit absorption (either fixed Erlang integer $N$ or continuous-shape Savic transit).
//!
//! Solved in exact closed form by convolving the Gamma/Erlang transit density:
//! $$R_{\mathrm{in}}(t) = D \cdot F \cdot \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} t^{N-1} e^{-k_{\mathrm{tr}} t}$$
//! against the central compartment's spectral decomposition into decoupled scalar exponential modes:
//! $$h_1(t) = \sum_{j=1}^p c_j e^{-\mu_j t}$$
//! evaluated via guaranteed positive-term series expansions with zero catastrophic cancellation.
//!
//! Supports datasets with hundreds of historical dosing records via a two-tier rule-based dose
//! pruner:
//! 1. Quantity threshold: doses older than $\Delta t_{\mathrm{cutoff}} = 32.23 / \mu_{\min}$ have decayed
//!    to $< 10^{-14}$ of their peak amount and are pruned first.
//! 2. Secondary capacity cap: at most the most recent $K_{\max} = 50$ active doses are evaluated.
//!
//! Generic over `T: DualNumber` so all sensitivity orders (first-order, second-order, and higher-order
//! dual tensors) reuse this exact same propagation kernel without symbolic re-derivation.

use crate::mammillary::mammillary_spectral_decomposition;
use crate::{Prediction, PredictionRecordState};
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{CompiledComponent, DualNumber, ExecutableModelPlan, MantraError, Result};

/// Evaluates the scalar mode convolution:
/// $$\mathcal{I}(\Delta t; \mu_j) = \frac{(k_{\mathrm{tr}}\Delta t)^N}{\Gamma(N+1)} \int_0^{\Delta t} \dots$$
/// using the branch-selected positive-term series expansion on combined log scale.
pub(crate) fn transit_mode_convolution<T: DualNumber>(
    ktr: &T,
    n: &T,
    mu_j: &T,
    dt: f64,
) -> Result<T> {
    let dimension = ktr.dimension();
    if dt <= 1e-15 {
        return Ok(T::constant(0.0, dimension));
    }
    let x = ktr.scale(dt);
    if x.value() <= 1e-15 {
        return Ok(T::constant(0.0, dimension));
    }
    let ln_x = x.log()?;
    let n_plus_1 = n.add(&T::constant(1.0, dimension));
    let ln_gamma_n_plus_1 = n_plus_1.lgamma()?;

    let delta = ktr.subtract(mu_j).scale(dt);
    let delta_val = delta.value();
    let n_val = n.value();
    let asymp_thresh = 40.0 + 2.0 * n_val;

    if delta_val >= asymp_thresh {
        // Asymptotic regime: transit absorption is completely finished (regularized lower
        // incomplete gamma function P(N, delta * dt) = 1.0 to machine precision < 1e-16).
        // I_j(dt) = exp(-mu_j * dt) * (ktr / (ktr - mu_j))^N
        let ratio = ktr.divide(&ktr.subtract(mu_j));
        let log_ratio = ratio.log()?;
        let log_result = n.multiply(&log_ratio).subtract(&mu_j.scale(dt));
        return Ok(log_result.exp());
    }

    if delta_val >= 0.0 {
        // Branch 1: delta = (ktr - mu_j) * dt >= 0
        let y = delta;
        let mut t_term = T::constant(1.0, dimension);
        let mut sum = t_term.clone();
        for m in 1..=150 {
            let denom = n.add(&T::constant(m as f64, dimension));
            t_term = t_term.multiply(&y).divide(&denom);
            sum = sum.add(&t_term);
            if t_term.value() < 1e-16 * sum.value() && m >= 3 {
                break;
            }
        }
        let branch1_log = n.multiply(&ln_x).subtract(&ln_gamma_n_plus_1).subtract(&x);
        let branch1_scale = branch1_log.exp();
        Ok(branch1_scale.multiply(&sum))
    } else {
        // Branch 2: delta < 0, beta = -delta = (mu_j - ktr) * dt > 0
        let beta = delta.scale(-1.0);
        let mut u = T::constant(1.0, dimension);
        let mut sum = T::constant(1.0, dimension);
        for m in 1..=150 {
            u = u.multiply(&beta).scale(1.0 / m as f64);
            let denom = n.add(&T::constant(m as f64, dimension));
            let w_term = u.multiply(n).divide(&denom);
            sum = sum.add(&w_term);
            if w_term.value() < 1e-16 * sum.value() && m >= 3 {
                break;
            }
        }
        let branch2_log = n
            .multiply(&ln_x)
            .subtract(&ln_gamma_n_plus_1)
            .subtract(&mu_j.scale(dt));
        let branch2_scale = branch2_log.exp();
        Ok(branch2_scale.multiply(&sum))
    }
}

/// Simulates transit absorption for an individual subject, producing predictions and exact
/// forward sensitivities generic over `T: DualNumber`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    central_clearance: T,
    central_volume: T,
    peripherals: Vec<(T, T)>,
    transit_rate: T,
    transit_shape: T,
    bioavailability: Option<T>,
    initial: &[Option<T>],
) -> Result<Vec<(Prediction, T)>> {
    match &model.kernel {
        CompiledComponent::TransitAbsorptionLinear(_) => {}
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::GenericOde(_)
        | CompiledComponent::MatrixExponential(_) => {
            return Err(MantraError::Unsupported(
                "transit_absorption::simulate_subject_forward requires a transit_absorption_linear component"
                    .into(),
            ));
        }
    }

    let dimension = central_clearance.dimension();
    let (eigenvalues, projectors) =
        mammillary_spectral_decomposition(&central_clearance, &central_volume, &peripherals)?;

    // Minimum disposition decay rate (slowest mode): mu_min = min_j (-lambda_j)
    let mu_min = eigenvalues
        .iter()
        .map(|l| -l.value())
        .fold(f64::INFINITY, f64::min);
    let dt_cutoff = if mu_min > 0.0 && mu_min.is_finite() {
        32.23 / mu_min
    } else {
        f64::INFINITY
    };
    const MAX_ACTIVE_DOSES: usize = 50;

    let f_bio = bioavailability.unwrap_or_else(|| T::constant(1.0, dimension));
    let mut historical_doses: Vec<(f64, f64)> = Vec::new();
    let mut predictions = Vec::new();
    let mut current_time = 0.0;
    // Disposition compartments only (`central`, `peripheral_1..P`): absorption stages are dose
    // history, not addressable state. No declared baseline leaves `amounts` empty.
    let disposition = 1 + peripherals.len();
    let declared_baseline = |initial: &[Option<T>]| -> Vec<T> {
        if initial.is_empty() {
            Vec::new()
        } else {
            (0..disposition)
                .map(|index| crate::initial_state::amount_or_zero(initial, index, dimension))
                .collect()
        }
    };
    let mut baseline = Baseline {
        amounts: declared_baseline(initial),
        time: 0.0,
    };

    let lowered = mantra_data::lower_doses_for_execution(subject)?;
    for record in &lowered.events {
        if record.time < current_time {
            return Err(MantraError::Validation(
                "events are not time ordered".into(),
            ));
        }
        current_time = record.time;

        match record.event {
            EventKind::Dose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("unified doses, series events, and occasion switches are lowered before execution")
            }
            EventKind::Reset { ref compartments } => {
                // The kernel is a dose-history superposition with no persistent state, so only a
                // reset of *everything* is exact: it discards the history (unabsorbed transit stages
                // included) and restarts the baseline decay from the reset time. A reset naming
                // specific compartments would have to fold still-absorbing doses into a state
                // vector, which this closed form cannot do.
                if !compartments.is_empty() {
                    return Err(MantraError::Unsupported(
                        "transit_absorption_linear supports only a reset of every compartment (no \
compartment names): absorption-stage state is dose history and cannot be partially reset (issue #105)"
                            .into(),
                    ));
                }
                historical_doses.clear();
                baseline = Baseline {
                    amounts: declared_baseline(initial),
                    time: record.time,
                };
            }
            EventKind::ExtravascularDose { amount } | EventKind::BolusDose { amount } => {
                historical_doses.push((record.time, amount));
            }
            EventKind::InfusionStart { .. } | EventKind::InfusionStop { .. } => {
                return Err(MantraError::Validation(
                    "infusion event used with transit_absorption_linear component (use generic_ode instead)"
                        .into(),
                ));
            }
            EventKind::Observation { value } => {
                let conc = evaluate_concentration_at_time(
                    record.time,
                    &historical_doses,
                    dt_cutoff,
                    MAX_ACTIVE_DOSES,
                    &transit_rate,
                    &transit_shape,
                    &f_bio,
                    &central_volume,
                    &eigenvalues,
                    &projectors,
                    &baseline,
                )?;
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: conc.value(),
                        record_state: PredictionRecordState::Observed,
                        observation: Some(value),
                        lloq: None,
                        exclusion_reason: None,
                    },
                    conc,
                ));
            }
            EventKind::CensoredObservation { lloq } => {
                let conc = evaluate_concentration_at_time(
                    record.time,
                    &historical_doses,
                    dt_cutoff,
                    MAX_ACTIVE_DOSES,
                    &transit_rate,
                    &transit_shape,
                    &f_bio,
                    &central_volume,
                    &eigenvalues,
                    &projectors,
                    &baseline,
                )?;
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: conc.value(),
                        record_state: PredictionRecordState::Censored,
                        observation: None,
                        lloq: Some(lloq),
                        exclusion_reason: None,
                    },
                    conc,
                ));
            }
            EventKind::MissingObservation => {
                let conc = evaluate_concentration_at_time(
                    record.time,
                    &historical_doses,
                    dt_cutoff,
                    MAX_ACTIVE_DOSES,
                    &transit_rate,
                    &transit_shape,
                    &f_bio,
                    &central_volume,
                    &eigenvalues,
                    &projectors,
                    &baseline,
                )?;
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: conc.value(),
                        record_state: PredictionRecordState::Missing,
                        observation: None,
                        lloq: None,
                        exclusion_reason: None,
                    },
                    conc,
                ));
            }
            EventKind::ExcludedObservation { value, ref reason } => {
                let conc = evaluate_concentration_at_time(
                    record.time,
                    &historical_doses,
                    dt_cutoff,
                    MAX_ACTIVE_DOSES,
                    &transit_rate,
                    &transit_shape,
                    &f_bio,
                    &central_volume,
                    &eigenvalues,
                    &projectors,
                    &baseline,
                )?;
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: conc.value(),
                        record_state: PredictionRecordState::Excluded,
                        observation: value,
                        lloq: None,
                        exclusion_reason: Some(reason.clone()),
                    },
                    conc,
                ));
            }
        }
    }

    Ok(predictions)
}

/// The declared-baseline amounts of the disposition compartments (`central`, `peripheral_1..P`) as
/// of `time` (issue #105): the transit kernel keeps no persistent state, so a baseline is carried as
/// an initial vector `amounts` at `time` that decays through the same spectral decomposition the
/// dose responses use. Empty `amounts` means no baseline (a bitwise no-op for every prior model).
struct Baseline<T> {
    amounts: Vec<T>,
    time: f64,
}

/// Central concentration at `t`: the dose-history superposition plus the baseline's own
/// homogeneous decay `sum_j exp(lambda_j (t - time)) * (P_j[0, :] . amounts)`. The baseline term is
/// never pruned by the dose cutoff: it is not a dose.
#[allow(clippy::too_many_arguments)]
fn evaluate_concentration_at_time<T: DualNumber>(
    t: f64,
    doses: &[(f64, f64)],
    dt_cutoff: f64,
    max_active_doses: usize,
    ktr: &T,
    n: &T,
    f_bio: &T,
    central_volume: &T,
    eigenvalues: &[T],
    projectors: &[Vec<Vec<T>>],
    baseline: &Baseline<T>,
) -> Result<T> {
    let from_doses = evaluate_dose_concentration_at_time(
        t,
        doses,
        dt_cutoff,
        max_active_doses,
        ktr,
        n,
        f_bio,
        central_volume,
        eigenvalues,
        projectors,
    )?;
    if baseline.amounts.is_empty() || t < baseline.time {
        return Ok(from_doses);
    }
    let dt = t - baseline.time;
    let mut central_amount = T::constant(0.0, ktr.dimension());
    for (j, lambda_j) in eigenvalues.iter().enumerate() {
        let mut projected = T::constant(0.0, ktr.dimension());
        for (i, amount) in baseline.amounts.iter().enumerate() {
            projected = projected.add(&projectors[j][0][i].multiply(amount));
        }
        central_amount = central_amount.add(&projected.multiply(&lambda_j.scale(dt).exp()));
    }
    Ok(from_doses.add(&central_amount.divide(central_volume)))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn evaluate_dose_concentration_at_time<T: DualNumber>(
    t: f64,
    doses: &[(f64, f64)],
    dt_cutoff: f64,
    max_active_doses: usize,
    ktr: &T,
    n: &T,
    f_bio: &T,
    central_volume: &T,
    eigenvalues: &[T],
    projectors: &[Vec<Vec<T>>],
) -> Result<T> {
    let dimension = ktr.dimension();
    let mut central_amount = T::constant(0.0, dimension);

    // Filter eligible historical doses: t_dose <= t and dt <= dt_cutoff
    // To respect secondary capacity cap, take at most max_active_doses most recent ones
    let eligible = doses
        .iter()
        .filter(|&&(t_dose, _)| t_dose <= t && (t - t_dose) <= dt_cutoff);
    let count = eligible.clone().count();
    let skip = count.saturating_sub(max_active_doses);

    for &(t_dose, amount) in eligible.skip(skip) {
        let dt = t - t_dose;
        if dt <= 1e-15 {
            continue;
        }
        let dose_dual = f_bio.scale(amount);
        for (j, lambda_j) in eigenvalues.iter().enumerate() {
            let mu_j = lambda_j.scale(-1.0);
            let c_j = &projectors[j][0][0];
            let mode_val = transit_mode_convolution(ktr, n, &mu_j, dt)?;
            let term = c_j.multiply(&mode_val).multiply(&dose_dual);
            central_amount = central_amount.add(&term);
        }
    }

    Ok(central_amount.divide(central_volume))
}

#[cfg(test)]
mod tests {
    use mantra_data::{EventKind, EventRecord, SubjectEvents};
    use mantra_model::{
        AbsorptionModel, ExecutableModelPlan, GenericOdeSolverPolicy, ParameterDomain,
        ParameterRole, PopulationParameter, SemanticId, StructuralComponent, TransitShape,
    };
    use mantra_reference::{
        transit_absorption_matrix_exponential, transit_absorption_multi_dose_quadrature,
        transit_absorption_quadrature,
    };
    use mantra_types::SubjectId;

    fn make_subject(events: Vec<(f64, EventKind)>) -> SubjectEvents {
        let records = events
            .into_iter()
            .enumerate()
            .map(|(i, (time, event))| EventRecord {
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: i,
                event,
            })
            .collect();
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: records,
        }
    }

    fn make_test_plan(periph: bool, shape: TransitShape) -> ExecutableModelPlan {
        let pkg_str = r#"{
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "m1",
                "parameters": [
                    { "id": "CL", "value": 4.0, "domain": "positive", "unit": { "symbol": "L/h" }, "role": "structural" },
                    { "id": "V1", "value": 20.0, "domain": "positive", "unit": { "symbol": "L" }, "role": "structural" },
                    { "id": "KTR", "value": 1.2, "domain": "positive", "unit": { "symbol": "1/h" }, "role": "structural" }
                ],
                "random_effects": [
                    {
                        "id": "OMEGA",
                        "effects": ["ETA_CL"],
                        "covariance": [[0.09]]
                    }
                ],
                "individual_parameters": [
                    {
                        "id": "cl_i",
                        "unit": { "symbol": "L/h" },
                        "expression": {
                            "op": "multiply",
                            "args": [
                                { "op": "fixed", "id": "CL" },
                                { "op": "exp", "arg": { "op": "random_effect", "id": "ETA_CL" } }
                            ]
                        }
                    },
                    { "id": "v1_i", "unit": { "symbol": "L" }, "expression": { "op": "fixed", "id": "V1" } },
                    { "id": "ktr_i", "unit": { "symbol": "1/h" }, "expression": { "op": "fixed", "id": "KTR" } }
                ],
                "components": [],
                "endpoints": [
                    {
                        "id": "dv",
                        "component": "pk",
                        "prediction": "central_concentration",
                        "likelihood": { "kind": "additive_normal", "sigma_add": "CL" }
                    }
                ]
            }
        }"#;
        let mut package: mantra_model::ModelPackage = serde_json::from_str(pkg_str).unwrap();
        let mut peripherals = Vec::new();
        if periph {
            package
                .scientific_model
                .parameters
                .push(PopulationParameter {
                    id: SemanticId("Q".into()),
                    value: 2.0,
                    domain: ParameterDomain::Positive,
                    unit: mantra_model::Unit::new("L/h").unwrap(),
                    role: ParameterRole::Structural,
                });
            package
                .scientific_model
                .parameters
                .push(PopulationParameter {
                    id: SemanticId("V2".into()),
                    value: 50.0,
                    domain: ParameterDomain::Positive,
                    unit: mantra_model::Unit::new("L").unwrap(),
                    role: ParameterRole::Structural,
                });
            package.scientific_model.individual_parameters.push(
                mantra_model::IndividualParameter {
                    id: SemanticId("q_i".into()),
                    unit: mantra_model::Unit::new("L/h").unwrap(),
                    expression: mantra_model::Expression::Fixed {
                        id: SemanticId("Q".into()),
                    },
                },
            );
            package.scientific_model.individual_parameters.push(
                mantra_model::IndividualParameter {
                    id: SemanticId("v2_i".into()),
                    unit: mantra_model::Unit::new("L").unwrap(),
                    expression: mantra_model::Expression::Fixed {
                        id: SemanticId("V2".into()),
                    },
                },
            );
            peripherals.push(mantra_model::PeripheralCompartment {
                clearance: SemanticId("q_i".into()),
                volume: SemanticId("v2_i".into()),
            });
        }

        let absorption = match &shape {
            TransitShape::Fixed(n) => AbsorptionModel::Transit {
                rate: SemanticId("ktr_i".into()),
                n: TransitShape::Fixed(*n),
                bioavailability: None,
            },
            TransitShape::Parameter(_) => {
                package
                    .scientific_model
                    .parameters
                    .push(PopulationParameter {
                        id: SemanticId("N_PARAM".into()),
                        value: 2.5,
                        domain: ParameterDomain::Positive,
                        unit: mantra_model::Unit::new("1").unwrap(),
                        role: ParameterRole::Structural,
                    });
                package.scientific_model.individual_parameters.push(
                    mantra_model::IndividualParameter {
                        id: SemanticId("n_i".into()),
                        unit: mantra_model::Unit::new("1").unwrap(),
                        expression: mantra_model::Expression::Fixed {
                            id: SemanticId("N_PARAM".into()),
                        },
                    },
                );
                AbsorptionModel::Transit {
                    rate: SemanticId("ktr_i".into()),
                    n: TransitShape::Parameter(SemanticId("n_i".into())),
                    bioavailability: None,
                }
            }
        };

        package.scientific_model.components = vec![StructuralComponent::TransitAbsorptionLinear {
            initial_state: Default::default(),
            id: SemanticId("pk".into()),
            central_clearance: SemanticId("cl_i".into()),
            central_volume: SemanticId("v1_i".into()),
            peripherals,
            absorption,
        }];

        package.compile().unwrap()
    }

    #[test]
    fn transit_matches_integer_matrix_exponential_oracle() {
        for periph in [false, true] {
            for n_int in [1, 2, 3] {
                let plan = make_test_plan(periph, TransitShape::Fixed(n_int as f64));
                let times = vec![0.5, 1.0, 2.0, 4.0, 8.0, 16.0];
                let mut events = vec![(0.0, EventKind::ExtravascularDose { amount: 100.0 })];
                for &t in &times {
                    events.push((t, EventKind::Observation { value: 0.0 }));
                }
                let subject = make_subject(events);
                let preds = crate::simulate_subject(
                    &plan,
                    &subject,
                    &[0.0],
                    GenericOdeSolverPolicy::default(),
                )
                .unwrap();
                let peripherals: Vec<(f64, f64)> = if periph { vec![(2.0, 50.0)] } else { vec![] };

                for (obs_idx, &t) in times.iter().enumerate() {
                    let pred_val = preds[obs_idx].prediction;
                    let ref_val = transit_absorption_matrix_exponential(
                        100.0,
                        None,
                        1.2,
                        n_int,
                        4.0,
                        20.0,
                        &peripherals,
                        t,
                    );
                    let diff = (pred_val - ref_val).abs();
                    let rel = diff / ref_val.max(1e-12);
                    assert!(
                        rel < 1e-10,
                        "periph={periph}, N={n_int}, t={t}: pred={pred_val}, ref={ref_val}, rel={rel}"
                    );
                }
            }
        }
    }

    #[test]
    fn transit_matches_continuous_quadrature_oracle() {
        for periph in [false, true] {
            let n_cont = 2.5;
            let plan = make_test_plan(periph, TransitShape::Parameter(SemanticId("n_i".into())));
            let times = vec![0.2, 1.0, 2.5, 5.0, 10.0, 20.0];
            let mut events = vec![(0.0, EventKind::ExtravascularDose { amount: 150.0 })];
            for &t in &times {
                events.push((t, EventKind::Observation { value: 0.0 }));
            }
            let subject = make_subject(events);
            let preds =
                crate::simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default())
                    .unwrap();
            let peripherals: Vec<(f64, f64)> = if periph { vec![(2.0, 50.0)] } else { vec![] };

            for (obs_idx, &t) in times.iter().enumerate() {
                let pred_val = preds[obs_idx].prediction;
                let ref_val = transit_absorption_quadrature(
                    150.0,
                    None,
                    1.2,
                    n_cont,
                    4.0,
                    20.0,
                    &peripherals,
                    t,
                );
                let diff = (pred_val - ref_val).abs();
                let rel = diff / ref_val.max(1e-12);
                assert!(
                    rel < 1e-10,
                    "periph={periph}, N={n_cont}, t={t}: pred={pred_val}, ref={ref_val}, rel={rel}"
                );
            }
        }
    }

    #[test]
    fn transit_sensitivities_match_finite_differences() {
        let plan = make_test_plan(true, TransitShape::Parameter(SemanticId("n_i".into())));
        let times = vec![0.5, 2.0, 6.0];
        let mut events = vec![(0.0, EventKind::ExtravascularDose { amount: 100.0 })];
        for &t in &times {
            events.push((t, EventKind::Observation { value: 0.0 }));
        }
        let subject = make_subject(events);
        let sens = crate::simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &[0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        // Check sensitivity against central finite differences of simulate_subject across theta
        let base_coords = plan.fixed_log_coordinates();
        let h = 1e-5;
        for p_idx in 0..base_coords.len() {
            let mut c_plus = base_coords.clone();
            let mut c_minus = base_coords.clone();
            c_plus[p_idx] += h;
            c_minus[p_idx] -= h;
            let plan_plus = plan.with_fixed_log_coordinates(&c_plus).unwrap();
            let plan_minus = plan.with_fixed_log_coordinates(&c_minus).unwrap();
            let pred_plus = crate::simulate_subject(
                &plan_plus,
                &subject,
                &[0.0],
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            let pred_minus = crate::simulate_subject(
                &plan_minus,
                &subject,
                &[0.0],
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();

            for (obs_idx, &t) in times.iter().enumerate() {
                let fd =
                    (pred_plus[obs_idx].prediction - pred_minus[obs_idx].prediction) / (2.0 * h);
                let exact = sens[obs_idx].fixed_log_derivatives[p_idx];
                let diff = (exact - fd).abs();
                let rel = diff / exact.abs().max(1e-6);
                assert!(
                    rel < 1e-5,
                    "sens p={p_idx}, t={t}: exact={exact}, fd={fd}, rel={rel}"
                );
            }
        }
    }

    #[test]
    fn multi_dose_pruning_with_100_doses_matches_reference() {
        let plan = make_test_plan(false, TransitShape::Fixed(3.0));
        let num_doses = 100;
        let interval = 12.0;
        let mut events = Vec::new();
        let mut dose_pairs = Vec::new();
        for i in 0..num_doses {
            let t = i as f64 * interval;
            events.push((t, EventKind::ExtravascularDose { amount: 100.0 }));
            dose_pairs.push((t, 100.0));
        }
        // Place observations after 10, 50, and 100 doses
        let obs_times = vec![125.0, 605.0, 1195.0];
        for &t in &obs_times {
            events.push((t, EventKind::Observation { value: 0.0 }));
        }
        // Sort events by time
        events.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let subject = make_subject(events);

        let preds =
            crate::simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default())
                .unwrap();
        assert_eq!(preds.len(), 3);

        for (obs_idx, &t) in obs_times.iter().enumerate() {
            let pred_val = preds[obs_idx].prediction;
            let ref_val = transit_absorption_multi_dose_quadrature(
                &dose_pairs,
                None,
                1.2,
                3.0,
                4.0,
                20.0,
                &[],
                t,
            );
            let diff = (pred_val - ref_val).abs();
            let rel = diff / ref_val.max(1e-12);
            assert!(
                rel < 1e-10,
                "100 doses t={t}: pred={pred_val}, ref={ref_val}, rel={rel}"
            );
        }
    }
}
