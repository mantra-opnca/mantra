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
//! Supports datasets with hundreds of historical dosing records by pruning doses whose remaining
//! contribution is below $10^{-15}$ of their amount (issue #196). A dose of age $a$ feeds central
//! through the convolution of its input with the disposition; splitting the input at $a/2$, the part
//! absorbed before $a/2$ has decayed by $e^{-\mu_{\min} a/2}$ and the part absorbed after $a/2$ is at
//! most the fraction still unabsorbed at $a/2$, $Q(N, k_{\mathrm{tr}} a/2)$ (the regularized upper
//! incomplete gamma, bounded by its Chernoff bound). The cutoff is the age at which *both* are below
//! $10^{-15}$, so it accounts for a slow transit rate ("flip-flop", $k_{\mathrm{tr}} < \mu_{\min}$)
//! as well as for slow elimination. There is no cap on the number of doses: a cap silently drops mass
//! that is still active.
//!
//! Generic over `T: DualNumber` so all sensitivity orders (first-order, second-order, and higher-order
//! dual tensors) reuse this exact same propagation kernel without symbolic re-derivation.

use crate::mammillary::mammillary_spectral_decomposition;
use crate::{Prediction, PredictionRecordState};
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{CompiledComponent, DualNumber, ExecutableModelPlan, MantraError, Result};
use mantra_types::math;

/// The age beyond which a dose's remaining contribution to central is below `1e-15` of its
/// amount (issue #196), for disposition slowest decay rate `mu_min`, transit rate `ktr` and shape
/// `n`.
///
/// Splitting the input at half the age `a`: the part absorbed before `a/2` has decayed by
/// `exp(-mu_min a/2)` (central's residues are at most 1), and the part absorbed after `a/2` is at
/// most the unabsorbed fraction `Q(n, ktr a/2)`. `Q(n, x) <= exp(-(x - n - n ln(x/n)))` for
/// `x > n` (the Chernoff bound of the gamma tail), so the cutoff is the larger of the two ages
/// that bring each term below `e^-34.54 = 1e-15`.
pub(crate) fn dose_pruning_cutoff(mu_min: f64, ktr: f64, n: f64) -> f64 {
    const LOG_TOLERANCE: f64 = 34.538_776_394_910_684; // -ln(1e-15)
    if !(mu_min > 0.0 && mu_min.is_finite() && ktr > 0.0 && ktr.is_finite() && n > 0.0) {
        return f64::INFINITY;
    }
    let disposition = 2.0 * LOG_TOLERANCE / mu_min;
    // Smallest x > n with x - n - n ln(x/n) >= LOG_TOLERANCE (the exponent is increasing there).
    let exponent = |x: f64| x - n - n * math::ln(x / n);
    let mut high = n + 2.0 * LOG_TOLERANCE + 2.0 * (n * LOG_TOLERANCE).sqrt() + 1.0;
    while exponent(high) < LOG_TOLERANCE {
        high *= 2.0;
    }
    let mut low = n;
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if exponent(middle) < LOG_TOLERANCE {
            low = middle;
        } else {
            high = middle;
        }
    }
    let transit = 2.0 * high / ktr;
    disposition.max(transit)
}

/// The age beyond which a dose's remaining transit *input-rate* contribution is below `1e-15`
/// (issue #93) — the `transit` branch of [`dose_pruning_cutoff`] alone: a `generic_ode`
/// component's `Transit` dosing has no single known disposition decay rate (`mu_min`) to bound
/// the other branch with, since the receiving system is arbitrary. An approximation used only to
/// bound the *active dose-history list*, not the math itself: a slightly loose bound just keeps a
/// already-negligible dose in the list a little longer, never a correctness issue.
pub(crate) fn generic_ode_transit_dose_pruning_cutoff(ktr: f64, n: f64) -> f64 {
    const LOG_TOLERANCE: f64 = 34.538_776_394_910_684; // -ln(1e-15)
    if !(ktr > 0.0 && ktr.is_finite() && n > 0.0) {
        return f64::INFINITY;
    }
    let exponent = |x: f64| x - n - n * math::ln(x / n);
    let mut high = n + 2.0 * LOG_TOLERANCE + 2.0 * (n * LOG_TOLERANCE).sqrt() + 1.0;
    while exponent(high) < LOG_TOLERANCE {
        high *= 2.0;
    }
    let mut low = n;
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if exponent(middle) < LOG_TOLERANCE {
            low = middle;
        } else {
            high = middle;
        }
    }
    high / ktr
}

/// $R_{\mathrm{in}}(\Delta t)$ for one resolved dose feeding a `generic_ode` component's
/// `Transit` dosing (issue #93): the bare Gamma/Erlang transit *density*, not
/// [`transit_mode_convolution`]'s convolution integral (which only applies when the receiving
/// disposition is itself linear/closed-form — see that function's module doc). Fed into an
/// arbitrary ODE, no convolution is needed: the input rate is a plain, directly-evaluable
/// function of elapsed time,
/// $$R_{\mathrm{in}}(\Delta t) = D \cdot F \cdot \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} \Delta t^{N-1} e^{-k_{\mathrm{tr}} \Delta t},$$
/// evaluated on log scale (no catastrophic cancellation: every term is either a sum inside the
/// exponent or a single `exp` at the end). Zero for `elapsed <= 1e-15`, mirroring
/// `transit_mode_convolution`'s own boundary convention. `dose_amount` is plain `f64`: this
/// landing's `Transit` dosing does not resolve doses against model-sourced `dose_values` (issue
/// #99), so a dose amount always comes straight from its event record, exactly like
/// `transit_absorption_linear`'s own static (non-resolving) path.
pub(crate) fn transit_input_rate<T: DualNumber>(
    ktr: &T,
    n: &T,
    bioavailability: Option<&T>,
    dose_amount: f64,
    elapsed: f64,
) -> Result<T> {
    let dimension = ktr.dimension();
    if elapsed <= 1e-15 || dose_amount == 0.0 {
        return Ok(T::constant(0.0, dimension));
    }
    let log_density = n
        .multiply(&ktr.log()?)
        .subtract(&n.lgamma()?)
        .add(&n.clone().add_scalar_owned(-1.0).scale(math::ln(elapsed)))
        .subtract(&ktr.scale(elapsed));
    let density = log_density.exp();
    let f_bio = bioavailability
        .cloned()
        .unwrap_or_else(|| T::constant(1.0, dimension));
    Ok(density.multiply(&f_bio).scale(dose_amount))
}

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
    initial: &crate::initial_state::InitialState<T>,
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    // Issue #64 stage 1: see `crate::simulate_subject_forward`'s doc comment on this parameter.
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    let table = model.kernel.route_table();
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

    // A model whose rules generate events runs them on the explicit stage chain (issue #332): the
    // dose history below has no state a generated dose at a moving instant or a reset acts on.
    // Compilation admits an integer stage count alone (`model_events::lowering_reason`).
    if crate::dose_events::runs_rules_natively(model) {
        let stages = crate::staged_absorption::stage_count(model)?;
        let params = crate::staged_absorption::StagedParams::from_values(
            &mantra_model::TransitAbsorptionValues {
                central_clearance,
                central_volume,
                peripherals,
                transit_rate,
                transit_shape,
                bioavailability,
            },
            stages,
        );
        return crate::staged_absorption::simulate_subject_staged_forward(
            model,
            subject,
            dose_context,
            probes,
            crate::staged_absorption::StagedDrive::Single { params, initial },
        );
    }

    // A model that sources a dose quantity from the model, or reads state, resolves each dose at
    // its nominal time (issue #99 Part B); every other model keeps the statically lowered path
    // below, bit for bit.
    if crate::dose_events::resolves_doses_at_execution(model) {
        return simulate_subject_resolving(
            model,
            subject,
            central_clearance,
            central_volume,
            peripherals,
            transit_rate,
            transit_shape,
            bioavailability,
            initial,
            dose_context,
            probes,
        );
    }

    let dimension = central_clearance.dimension();
    let (eigenvalues, projectors) =
        mammillary_spectral_decomposition(&central_clearance, &central_volume, &peripherals)?;

    // Minimum disposition decay rate (slowest mode): mu_min = min_j (-lambda_j)
    let mu_min = eigenvalues
        .iter()
        .map(|l| -l.value())
        .fold(f64::INFINITY, f64::min);
    // A dose is pruned where what it has left is below `1e-15` of its amount, which is nothing
    // against an amount in `f64`'s range; on the log-space carrier (issue #357) the amount it is
    // added to may itself be far below that range, and every dose is kept.
    let dt_cutoff = if central_clearance.holds_an_unbounded_exponent() {
        f64::INFINITY
    } else {
        dose_pruning_cutoff(mu_min, transit_rate.value(), transit_shape.value())
    };

    let f_bio = bioavailability.unwrap_or_else(|| T::constant(1.0, dimension));
    let mut historical_doses: Vec<(f64, f64)> = Vec::new();
    // Intravenous inputs of a declared route set (issue #259); empty for a legacy declaration.
    let mut iv_inputs: Vec<IvInput<T>> = Vec::new();
    let mut predictions = Vec::new();
    let mut current_time = subject.state_start();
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
        amounts: declared_baseline(initial.at_start()),
        time: subject.state_start(),
    };

    let lowered = crate::dose_events::lowered_events(subject)?;
    for record in &lowered.events {
        if record.time < current_time {
            return Err(MantraError::Validation(
                "events are not time ordered".into(),
            ));
        }
        current_time = record.time;

        match record.event {
            // A state start (issue #303) carries no action: the state already begins at its time.
            EventKind::StateStart { .. } => {}
            EventKind::Dose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("unified doses, series events, and occasion switches are lowered before execution")
            }
            // Issue #64 stage 1: the exact same readout `EventKind::Observation` uses below.
            EventKind::AnalysisProbe { side } => {
                let conc = evaluate_concentration_at_time(
                    record.time,
                    &historical_doses,
                    &iv_inputs,
                    dt_cutoff,
                    &transit_rate,
                    &transit_shape,
                    &f_bio,
                    &central_volume,
                    &eigenvalues,
                    &projectors,
                    &baseline,
                )?;
                if let Some(sink) = probes.as_mut() {
                    let amounts = static_probe_amounts(
                        model,
                        record.time,
                        &historical_doses,
                        &iv_inputs,
                        &baseline,
                        &f_bio,
                        &transit_rate,
                        &transit_shape,
                        &eigenvalues,
                        &projectors,
                    );
                    sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                        time: record.time,
                        amounts,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        value: conc.value(),
                        gradient: conc.gradient_vector(),
                        side,
                        state: None,
                        generator: None,
                    });
                }
            }
            EventKind::Reset {
                ref compartments,
                ref assignment,
            } => {
                // The kernel is a dose-history superposition with no persistent state, so only a
                // reset of *everything* is exact: it discards the history (unabsorbed transit stages
                // included) and restarts the baseline decay from the reset time. A reset naming
                // specific compartments would have to fold still-absorbing doses into a state
                // vector, which this closed form cannot do.
                if assignment.is_some() {
                    return Err(crate::initial_state::assignment_refused(
                        "transit_absorption_linear",
                    ));
                }
                if !compartments.is_empty() {
                    return Err(MantraError::Unsupported(
                        "transit_absorption_linear supports only a reset of every compartment (no \
compartment names): absorption-stage state is dose history and cannot be partially reset (issue #105)"
                            .into(),
                    ));
                }
                historical_doses.clear();
                iv_inputs.clear();
                baseline = Baseline {
                    amounts: declared_baseline(
                        initial.at_reset(record.time, assignment.as_deref()),
                    ),
                    time: record.time,
                };
            }
            EventKind::ExtravascularDose { amount } | EventKind::BolusDose { amount } => {
                crate::dose_route::admit_event(&table, &record.event)?;
                if matches!(record.event, EventKind::BolusDose { .. })
                    && table.origin == mantra_model::RouteOrigin::Declared
                {
                    // A declared intravenous route lands in central, not the transit history.
                    iv_inputs.push(IvInput::Bolus {
                        time: record.time,
                        amount: T::constant(amount, dimension),
                    });
                } else {
                    historical_doses.push((record.time, amount));
                }
            }
            EventKind::InfusionStart {
                administration,
                rate,
            } => {
                if !table.accepts(mantra_model::DoseShape::IvInfusion)
                    || administration != mantra_data::DoseAdministration::Iv
                {
                    return Err(crate::dose_route::finite_dose_error(&table, administration));
                }
                iv_inputs.push(IvInput::Infusion {
                    start: record.time,
                    stop: None,
                    rate: T::constant(rate, dimension),
                });
            }
            EventKind::InfusionStop {
                administration,
                rate,
            } => {
                if !table.accepts(mantra_model::DoseShape::IvInfusion)
                    || administration != mantra_data::DoseAdministration::Iv
                {
                    return Err(crate::dose_route::finite_dose_error(&table, administration));
                }
                // Close the latest still-running infusion of this rate (a start and its stop are
                // lowered from the same record, so the rates are bit-identical).
                let open = iv_inputs.iter_mut().rev().find_map(|input| match input {
                    IvInput::Infusion {
                        stop: stop @ None,
                        rate: started,
                        ..
                    } if started.value() == rate => Some(stop),
                    _ => None,
                });
                match open {
                    Some(stop) => *stop = Some(record.time),
                    None => {
                        return Err(MantraError::Validation(
                            "infusion stop exceeds active rate".into(),
                        ))
                    }
                }
            }
            EventKind::Observation { value } => {
                let conc = evaluate_concentration_at_time(
                    record.time,
                    &historical_doses,
                    &iv_inputs,
                    dt_cutoff,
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
                        record_values: Default::default(),
                        state: None,
                        clocks: None,
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: conc.value(),
                        record_state: PredictionRecordState::Observed,
                        observation: Some(value),
                        lloq: None,
                        uloq: None,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    conc,
                ));
            }
            EventKind::CensoredObservation { lloq, uloq, .. } => {
                let conc = evaluate_concentration_at_time(
                    record.time,
                    &historical_doses,
                    &iv_inputs,
                    dt_cutoff,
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
                        record_values: Default::default(),
                        state: None,
                        clocks: None,
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: conc.value(),
                        record_state: PredictionRecordState::Censored,
                        observation: None,
                        lloq,
                        uloq,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    conc,
                ));
            }
            EventKind::AggregateObservation {
                value, lloq, uloq, ..
            } => {
                let conc = evaluate_concentration_at_time(
                    record.time,
                    &historical_doses,
                    &iv_inputs,
                    dt_cutoff,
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
                        record_values: Default::default(),
                        state: None,
                        clocks: None,
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: conc.value(),
                        record_state: PredictionRecordState::Aggregate,
                        observation: value,
                        lloq,
                        uloq,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    conc,
                ));
            }
            EventKind::MissingObservation => {
                let conc = evaluate_concentration_at_time(
                    record.time,
                    &historical_doses,
                    &iv_inputs,
                    dt_cutoff,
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
                        record_values: Default::default(),
                        state: None,
                        clocks: None,
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: conc.value(),
                        record_state: PredictionRecordState::Missing,
                        observation: None,
                        lloq: None,
                        uloq: None,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    conc,
                ));
            }
            EventKind::ExcludedObservation { value, ref reason } => {
                let conc = evaluate_concentration_at_time(
                    record.time,
                    &historical_doses,
                    &iv_inputs,
                    dt_cutoff,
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
                        record_values: Default::default(),
                        state: None,
                        clocks: None,
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: conc.value(),
                        record_state: PredictionRecordState::Excluded,
                        observation: value,
                        lloq: None,
                        uloq: None,
                        exclusion_reason: Some(reason.clone()),
                        lag: None,
                        summary: None,
                    },
                    conc,
                ));
            }
        }
    }

    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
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

/// One intravenous input of a declared route set (issue #259): a bolus, or a finite-duration
/// dose of constant rate, into the central compartment. Unlike an absorbed dose it has no transit
/// convolution — it enters the disposition directly, so its response is the disposition's own
/// impulse response `h(t) = sum_j c_j e^{lambda_j t}` (a bolus) or that response integrated over
/// the infusion window (a constant-rate infusion). Legacy declarations keep an intravenous bolus in
/// the transit history instead.
#[derive(Debug, Clone)]
pub(crate) enum IvInput<T> {
    Bolus {
        time: f64,
        amount: T,
    },
    Infusion {
        start: f64,
        /// `None` while the infusion is still running (its stop record not yet reached).
        stop: Option<f64>,
        rate: T,
    },
}

/// The amount in disposition compartment `row` at `t` that `inputs` contribute, in the same
/// spectral decomposition the absorbed doses use. An input is included from its own instant
/// (`t >= time`), unlike an absorbed dose, which has not begun to arrive yet.
pub(crate) fn iv_row_amount<T: DualNumber>(
    t: f64,
    inputs: &[IvInput<T>],
    eigenvalues: &[T],
    projectors: &[Vec<Vec<T>>],
    row: usize,
    dimension: usize,
) -> T {
    let mut total = T::constant(0.0, dimension);
    for input in inputs {
        match input {
            IvInput::Bolus { time, amount } => {
                let elapsed = t - time;
                if elapsed < 0.0 {
                    continue;
                }
                for (j, lambda_j) in eigenvalues.iter().enumerate() {
                    let decay = lambda_j.scale(elapsed).exp();
                    total = total.add(&projectors[j][row][0].multiply(&decay).multiply(amount));
                }
            }
            IvInput::Infusion { start, stop, rate } => {
                let end = stop.map_or(t, |stop| stop.min(t));
                let running = end - start;
                if running <= 0.0 {
                    continue;
                }
                for (j, lambda_j) in eigenvalues.iter().enumerate() {
                    // `int_start^end e^{lambda (t - s)} ds` = `running * (1 - e^{-mu running})/(mu
                    // running) * e^{lambda (t - end)}` with `mu = -lambda`, the form that stays
                    // accurate as `mu * running -> 0`.
                    let mu = lambda_j.scale(-1.0);
                    let window = crate::one_minus_exp_neg_over(&mu.scale(running)).scale(running);
                    let after = lambda_j.scale(t - end).exp();
                    total = total.add(
                        &projectors[j][row][0]
                            .multiply(&window)
                            .multiply(&after)
                            .multiply(rate),
                    );
                }
            }
        }
    }
    total
}

/// Central concentration at `t`: the dose-history superposition plus the baseline's own
/// homogeneous decay `sum_j exp(lambda_j (t - time)) * (P_j[0, :] . amounts)`. The baseline term is
/// never pruned by the dose cutoff: it is not a dose.
#[allow(clippy::too_many_arguments)]
fn evaluate_concentration_at_time<T: DualNumber>(
    t: f64,
    doses: &[(f64, f64)],
    iv: &[IvInput<T>],
    dt_cutoff: f64,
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
        ktr,
        n,
        f_bio,
        central_volume,
        eigenvalues,
        projectors,
    )?;
    let from_doses = if iv.is_empty() {
        from_doses
    } else {
        from_doses.add(
            &iv_row_amount(t, iv, eigenvalues, projectors, 0, ktr.dimension())
                .divide(central_volume),
        )
    };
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
    ktr: &T,
    n: &T,
    f_bio: &T,
    central_volume: &T,
    eigenvalues: &[T],
    projectors: &[Vec<Vec<T>>],
) -> Result<T> {
    let dimension = ktr.dimension();
    let mut central_amount = T::constant(0.0, dimension);

    // Eligible historical doses: t_dose <= t and age <= dt_cutoff (see `dose_pruning_cutoff`).
    let eligible = doses
        .iter()
        .filter(|&&(t_dose, _)| t_dose <= t && (t - t_dose) <= dt_cutoff);

    for &(t_dose, amount) in eligible {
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

// ------------------------------------------------------------------------------------------
// Execution-time dose resolution (issue #99 Part B)
// ------------------------------------------------------------------------------------------

/// [`transit_mode_convolution`] with the elapsed time a derivative-carrying value (a dose whose
/// lag is a model quantity starts absorbing at a parameter-dependent time). The same branches
/// and series; only `dt` is `T` instead of `f64`.
pub(crate) fn transit_mode_convolution_with_time<T: DualNumber>(
    ktr: &T,
    n: &T,
    mu_j: &T,
    dt: &T,
) -> Result<T> {
    let dimension = ktr.dimension();
    if dt.value() <= 1e-15 {
        return Ok(T::constant(0.0, dimension));
    }
    let x = ktr.multiply(dt);
    if x.value() <= 1e-15 {
        return Ok(T::constant(0.0, dimension));
    }
    let ln_x = x.log()?;
    let n_plus_1 = n.add(&T::constant(1.0, dimension));
    let ln_gamma_n_plus_1 = n_plus_1.lgamma()?;

    let delta = ktr.subtract(mu_j).multiply(dt);
    let delta_val = delta.value();
    let n_val = n.value();
    let asymp_thresh = 40.0 + 2.0 * n_val;

    if delta_val >= asymp_thresh {
        let ratio = ktr.divide(&ktr.subtract(mu_j));
        let log_ratio = ratio.log()?;
        let log_result = n.multiply(&log_ratio).subtract(&mu_j.multiply(dt));
        return Ok(log_result.exp());
    }

    if delta_val >= 0.0 {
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
        Ok(branch1_log.exp().multiply(&sum))
    } else {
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
            .subtract(&mu_j.multiply(dt));
        Ok(branch2_log.exp().multiply(&sum))
    }
}

/// The regularized upper incomplete gamma function `Q(a, x) = Γ(a, x)/Γ(a)`, generic over the
/// derivative type, differentiable in both `a` and `x` (issue #99 Part B): the fraction of a dose
/// still in a `Gamma(a, ktr)` transit chain after `x/ktr`. Series for the lower function where
/// `x < a + 1`, the Legendre continued fraction (modified Lentz) beyond, each converged on primal
/// values while every step carries its derivative.
pub(crate) fn upper_incomplete_gamma_regularized<T: DualNumber>(a: &T, x: &T) -> Result<T> {
    let dimension = a.dimension();
    if x.value() <= 0.0 {
        return Ok(T::constant(1.0, dimension));
    }
    // ln( x^a e^{-x} / Γ(a) )
    let log_prefactor = a.multiply(&x.log()?).subtract(x).subtract(&a.lgamma()?);
    if x.value() < a.value() + 1.0 {
        // P(a, x) = prefactor · Σ_m x^m / (a (a+1) ... (a+m)).
        let mut denominator = a.clone();
        let mut term = T::constant(1.0, dimension).divide(a);
        let mut sum = term.clone();
        for _ in 0..1000 {
            denominator = denominator.add_scalar_owned(1.0);
            term = term.multiply(x).divide(&denominator);
            sum = sum.add(&term);
            if term.value().abs() < sum.value().abs() * 1e-17 {
                break;
            }
        }
        let lower = log_prefactor.exp().multiply(&sum);
        Ok(T::constant(1.0, dimension).subtract(&lower))
    } else {
        // Q(a, x) = prefactor · 1 / (x + 1 − a − 1(1−a)/(x + 3 − a − 2(2−a)/(x + 5 − a − …))).
        const TINY: f64 = 1e-300;
        const MIN_CONTINUED_FRACTION_ITERATIONS: f64 = 64.0;
        let mut b = x.clone().add_scalar_owned(1.0).subtract(a);
        let mut c = T::constant(1.0 / TINY, dimension);
        let mut d = T::constant(1.0, dimension).divide(&b);
        let mut h = d.clone();
        for i in 1..1000 {
            let i = i as f64;
            // a_i = −i (i − a) = i (a − i)
            let an = a.clone().add_scalar_owned(-i).scale(i);
            b = b.add_scalar_owned(2.0);
            d = an.multiply(&d).add(&b);
            if d.value().abs() < TINY {
                d = T::constant(TINY, dimension);
            }
            c = b.add(&an.divide(&c));
            if c.value().abs() < TINY {
                c = T::constant(TINY, dimension);
            }
            d = T::constant(1.0, dimension).divide(&d);
            let delta = d.multiply(&c);
            h = h.multiply(&delta);
            // The value can converge while the derivative has not: at an integer `a` the term
            // `a_i = i (a − i)` is exactly zero at `i = a`, every later `delta` is exactly 1, yet
            // `da_i/da ≠ 0` still feeds the derivative through the tail. There is no derivative
            // accessor on `DualNumber` to test, so a minimum iteration count carries the tail
            // far enough, and the value test only ends the loop after it.
            if i >= MIN_CONTINUED_FRACTION_ITERATIONS && (delta.value() - 1.0).abs() < 1e-16 {
                break;
            }
        }
        Ok(log_prefactor.exp().multiply(&h))
    }
}

/// Every readable amount at a probe of the statically lowered path: the dose history is rebuilt
/// as lag-free resolved doses so the read uses the same `transit_pre_dose_amounts` superposition
/// the state-reading dose path does (issue #100). `None` if the read fails.
#[allow(clippy::too_many_arguments)]
fn static_probe_amounts<T: DualNumber>(
    model: &ExecutableModelPlan,
    t: f64,
    historical_doses: &[(f64, f64)],
    iv: &[IvInput<T>],
    baseline: &Baseline<T>,
    f_bio: &T,
    ktr: &T,
    n: &T,
    eigenvalues: &[T],
    projectors: &[Vec<Vec<T>>],
) -> Option<std::collections::BTreeMap<String, f64>> {
    let CompiledComponent::TransitAbsorptionLinear(kernel) = &model.kernel else {
        return None;
    };
    let mantra_model::CompiledAbsorptionModel::Transit { n: shape_kind, .. } = &kernel.absorption;
    let dimension = ktr.dimension();
    let doses: Vec<ResolvedTransitDose<T>> = historical_doses
        .iter()
        .map(|&(time, amount)| ResolvedTransitDose {
            time,
            lag: T::constant(0.0, dimension),
            delivered: f_bio.scale(amount),
        })
        .collect();
    let amounts = transit_pre_dose_amounts(
        t,
        &doses,
        iv,
        baseline,
        ktr,
        n,
        shape_kind,
        eigenvalues,
        projectors,
        &model.kernel.compartment_names(),
    )
    .ok()?;
    Some(
        amounts
            .into_iter()
            .map(|(id, amount)| (id.0, amount.value()))
            .collect(),
    )
}

/// One dose of the resolving path: its nominal time, lag and delivered amount (recorded
/// bioavailability and the model's own applied), each derivative-carrying.
struct ResolvedTransitDose<T: DualNumber> {
    time: f64,
    lag: T,
    delivered: T,
}

/// Evaluates individual parameters for one dose's sources: an event-scoped one from the pre-dose
/// amounts (computed once, on first use), an ordinary one from the seeded parameters.
struct DoseEvaluator<'a, T: DualNumber> {
    model: &'a ExecutableModelPlan,
    context: Option<&'a crate::dose_events::DoseContext<T>>,
    amounts: &'a mut dyn FnMut() -> Result<std::collections::BTreeMap<mantra_model::SemanticId, T>>,
    cache: Option<std::collections::BTreeMap<mantra_model::SemanticId, T>>,
}

impl<T: DualNumber> DoseEvaluator<'_, T> {
    fn evaluate(&mut self, id: &mantra_model::SemanticId, time: f64) -> Result<T> {
        let context = self.context.ok_or_else(|| {
            MantraError::Unsupported("dose resolution requires a dose context".into())
        })?;
        crate::dose_events::DoseContext::<T>::refuse_clocks(
            self.model,
            "the transit absorption history",
        )?;
        let none = std::collections::BTreeMap::new();
        let no_clocks = std::collections::BTreeMap::new();
        if self.model.event_scoped_parameters.contains(id) {
            if self.cache.is_none() {
                self.cache = Some((self.amounts)()?);
            }
            context.evaluate(
                self.model,
                id,
                self.cache.as_ref().expect("computed above"),
                time,
                &no_clocks,
            )
        } else {
            context.evaluate(self.model, id, &none, time, &no_clocks)
        }
    }

    /// One `dose_values` slot: the event's recorded value, a literal, or an individual source. A
    /// recorded value for a model-sourced slot is an error: a quantity has exactly one source.
    fn slot(
        &mut self,
        name: &str,
        source: &Option<mantra_model::DoseValueSource>,
        recorded: Option<f64>,
        record: &mantra_data::EventRecord,
        dimension: usize,
    ) -> Result<Option<T>> {
        let reject_recorded = || -> Result<()> {
            if recorded.is_some() {
                return Err(MantraError::Validation(format!(
                    "dose at source row {} carries a recorded {name}, but the model declares \
dose_values.{name}; a quantity has exactly one source and there is no override precedence",
                    record.source_row
                )));
            }
            Ok(())
        };
        match source {
            None | Some(mantra_model::DoseValueSource::Event) => {
                crate::dose_events::event_supplied(self.model, record, name, recorded, dimension)
            }
            Some(mantra_model::DoseValueSource::Literal { value }) => {
                reject_recorded()?;
                Ok(Some(T::constant(*value, dimension)))
            }
            Some(mantra_model::DoseValueSource::Individual { id }) => {
                reject_recorded()?;
                Ok(Some(self.evaluate(id, record.time)?))
            }
        }
    }
}

/// How a transit shape reads its stages: an integer literal `N` has `N` explicit stages; any other
/// shape has only the aggregate.
fn integer_stage_count(shape: &mantra_model::CompiledTransitShape) -> Option<usize> {
    match shape {
        mantra_model::CompiledTransitShape::Fixed(n) if n.fract() == 0.0 && *n >= 1.0 => {
            Some(*n as usize)
        }
        _ => None,
    }
}

/// The amount in disposition compartment `row` (`0` is central) at `t`: the dose-history
/// superposition, every dose (no pruning: a read must be exact and agree with an observation).
#[allow(clippy::too_many_arguments)]
fn history_row_amount<T: DualNumber>(
    t: f64,
    doses: &[ResolvedTransitDose<T>],
    ktr: &T,
    n: &T,
    eigenvalues: &[T],
    projectors: &[Vec<Vec<T>>],
    row: usize,
) -> Result<T> {
    let dimension = ktr.dimension();
    let mut amount = T::constant(0.0, dimension);
    for dose in doses {
        let dt = T::constant(t - dose.time, dimension).subtract(&dose.lag);
        if dt.value() <= 1e-15 {
            continue;
        }
        for (j, lambda_j) in eigenvalues.iter().enumerate() {
            let mu_j = lambda_j.scale(-1.0);
            let c_j = &projectors[j][row][0];
            let mode = transit_mode_convolution_with_time(ktr, n, &mu_j, &dt)?;
            amount = amount.add(&c_j.multiply(&mode).multiply(&dose.delivered));
        }
    }
    Ok(amount)
}

/// The baseline's contribution to disposition compartment `row` at `t`.
fn baseline_row_amount<T: DualNumber>(
    t: f64,
    baseline: &Baseline<T>,
    eigenvalues: &[T],
    projectors: &[Vec<Vec<T>>],
    row: usize,
    dimension: usize,
) -> T {
    let mut total = T::constant(0.0, dimension);
    if baseline.amounts.is_empty() || t < baseline.time {
        return total;
    }
    let dt = t - baseline.time;
    for (j, lambda_j) in eigenvalues.iter().enumerate() {
        let mut projected = T::constant(0.0, dimension);
        for (i, amount) in baseline.amounts.iter().enumerate() {
            projected = projected.add(&projectors[j][row][i].multiply(amount));
        }
        total = total.add(&projected.multiply(&lambda_j.scale(dt).exp()));
    }
    total
}

/// Every amount an event-scoped parameter may read at `t`, before the dose being resolved
/// (issue #99 Part B): the disposition compartments (baseline plus every earlier dose), and the
/// transit stages still unabsorbed with their `unabsorbed` sum.
#[allow(clippy::too_many_arguments)]
fn transit_pre_dose_amounts<T: DualNumber>(
    t: f64,
    doses: &[ResolvedTransitDose<T>],
    iv: &[IvInput<T>],
    baseline: &Baseline<T>,
    ktr: &T,
    n: &T,
    shape: &mantra_model::CompiledTransitShape,
    eigenvalues: &[T],
    projectors: &[Vec<Vec<T>>],
    compartment_names: &[String],
) -> Result<std::collections::BTreeMap<mantra_model::SemanticId, T>> {
    let dimension = ktr.dimension();
    let mut amounts = std::collections::BTreeMap::new();
    for (row, name) in compartment_names.iter().enumerate() {
        let from_doses = history_row_amount(t, doses, ktr, n, eigenvalues, projectors, row)?.add(
            &iv_row_amount(t, iv, eigenvalues, projectors, row, dimension),
        );
        let from_baseline =
            baseline_row_amount(t, baseline, eigenvalues, projectors, row, dimension);
        amounts.insert(
            mantra_model::SemanticId(name.clone()),
            from_doses.add(&from_baseline),
        );
    }
    let stages = integer_stage_count(shape);
    let mut stage_sums = vec![T::constant(0.0, dimension); stages.unwrap_or(0)];
    let mut unabsorbed = T::constant(0.0, dimension);
    for dose in doses {
        // The start `time + lag` is formed first, so a dose that starts at an instant is visible
        // at that very instant.
        let start = dose.lag.clone().add_scalar_owned(dose.time);
        let elapsed = T::constant(t, dimension).subtract(&start);
        if elapsed.value() < 0.0 {
            continue;
        }
        let x = ktr.multiply(&elapsed);
        match stages {
            Some(count) => {
                // stage_j = Δ e^{-x} x^{j−1}/(j−1)!
                let mut stage = dose.delivered.multiply(&x.scale(-1.0).exp());
                for (j, sum) in stage_sums.iter_mut().enumerate().take(count) {
                    *sum = sum.add(&stage);
                    stage = stage.multiply(&x).scale(1.0 / (j as f64 + 1.0));
                }
            }
            None => {
                let survival = upper_incomplete_gamma_regularized(n, &x)?;
                unabsorbed = unabsorbed.add(&dose.delivered.multiply(&survival));
            }
        }
    }
    if stages.is_some() {
        for (j, sum) in stage_sums.iter().enumerate() {
            unabsorbed = unabsorbed.add(sum);
            amounts.insert(
                mantra_model::SemanticId(format!("transit_{}", j + 1)),
                sum.clone(),
            );
        }
    }
    amounts.insert(mantra_model::SemanticId("unabsorbed".into()), unabsorbed);
    Ok(amounts)
}

/// The resolving path of [`simulate_subject_forward`], taken when a dose quantity is model-sourced
/// or event-scoped (issue #99 Part B): each nominal `Dose` is resolved once, at its nominal time,
/// into a history entry (delivered amount and lag as derivative-carrying values), and every
/// observation and every event-scoped read is computed from the same unpruned history.
#[allow(clippy::too_many_arguments)]
fn simulate_subject_resolving<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    central_clearance: T,
    central_volume: T,
    peripherals: Vec<(T, T)>,
    transit_rate: T,
    transit_shape: T,
    bioavailability: Option<T>,
    initial: &crate::initial_state::InitialState<T>,
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    let table = model.kernel.route_table();
    let CompiledComponent::TransitAbsorptionLinear(kernel) = &model.kernel else {
        return Err(MantraError::Unsupported(
            "transit_absorption::simulate_subject_forward requires a transit_absorption_linear component"
                .into(),
        ));
    };
    let mantra_model::CompiledAbsorptionModel::Transit { n: shape_kind, .. } = &kernel.absorption;
    let dimension = central_clearance.dimension();
    let (eigenvalues, projectors) =
        mammillary_spectral_decomposition(&central_clearance, &central_volume, &peripherals)?;
    let disposition = 1 + peripherals.len();
    let compartment_names = model.kernel.compartment_names();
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
        amounts: declared_baseline(initial.at_start()),
        time: subject.state_start(),
    };
    let events = crate::dose_events::events_for_execution(model, subject)?;
    let mut scheduler = crate::dose_events::EventScheduler::new(model, &events, dose_context)?;
    let mut histories: Vec<ResolvedTransitDose<T>> = Vec::new();
    // Intravenous inputs of a declared route set (issue #259); empty for a legacy declaration.
    let mut iv_inputs: Vec<IvInput<T>> = Vec::new();
    let mut predictions = Vec::new();
    let concentration = |t: f64,
                         histories: &[ResolvedTransitDose<T>],
                         iv: &[IvInput<T>],
                         baseline: &Baseline<T>|
     -> Result<T> {
        let from_doses = history_row_amount(
            t,
            histories,
            &transit_rate,
            &transit_shape,
            &eigenvalues,
            &projectors,
            0,
        )?
        .add(&iv_row_amount(
            t,
            iv,
            &eigenvalues,
            &projectors,
            0,
            dimension,
        ))
        .divide(&central_volume);
        if baseline.amounts.is_empty() || t < baseline.time {
            return Ok(from_doses);
        }
        let from_baseline =
            baseline_row_amount(t, baseline, &eigenvalues, &projectors, 0, dimension);
        Ok(from_doses.add(&from_baseline.divide(&central_volume)))
    };
    while let Some(step) = scheduler.pop() {
        let time = step.time.value;
        let amounts_at =
            |histories: &[ResolvedTransitDose<T>], iv: &[IvInput<T>], baseline: &Baseline<T>| {
                transit_pre_dose_amounts(
                    time,
                    histories,
                    iv,
                    baseline,
                    &transit_rate,
                    &transit_shape,
                    shape_kind,
                    &eigenvalues,
                    &projectors,
                    &compartment_names,
                )
            };
        let record = match step.slot {
            crate::dose_events::Slot::Deferred(record) => {
                let EventKind::Dose {
                    administration,
                    amount,
                    rate,
                    duration,
                    lag,
                    bioavailability: recorded_bio,
                    ..
                } = &record.event
                else {
                    unreachable!("only doses are deferred");
                };
                let finite = rate.is_some() || duration.is_some();
                let route = match administration {
                    mantra_data::DoseAdministration::Iv => mantra_model::DoseRoute::Iv,
                    mantra_data::DoseAdministration::Extravascular => {
                        mantra_model::DoseRoute::Extravascular
                    }
                };
                table.admit(match (administration, finite) {
                    (mantra_data::DoseAdministration::Iv, false) => {
                        mantra_model::DoseShape::IvBolus
                    }
                    (mantra_data::DoseAdministration::Iv, true) => {
                        mantra_model::DoseShape::IvInfusion
                    }
                    (mantra_data::DoseAdministration::Extravascular, false) => {
                        mantra_model::DoseShape::ExtravascularInstantaneous
                    }
                    (mantra_data::DoseAdministration::Extravascular, true) => {
                        mantra_model::DoseShape::ExtravascularFinite
                    }
                })?;
                let sources = model.model.dose_sources_for(route);
                if route == mantra_model::DoseRoute::Iv
                    && table.origin == mantra_model::RouteOrigin::Declared
                {
                    // A declared intravenous route lands in central, with no transit convolution.
                    let mut amounts = || amounts_at(&histories, &iv_inputs, &baseline);
                    let mut evaluator = DoseEvaluator {
                        model,
                        context: dose_context,
                        amounts: &mut amounts,
                        cache: None,
                    };
                    let dose_amount =
                        evaluator.slot("amount", &sources.amount, *amount, record, dimension)?;
                    let delivered_fraction = evaluator.slot(
                        "bioavailability",
                        &sources.bioavailability,
                        *recorded_bio,
                        record,
                        dimension,
                    )?;
                    let dose_lag = evaluator
                        .slot("lag", &None, *lag, record, dimension)?
                        .unwrap_or_else(|| T::constant(0.0, dimension));
                    let rate_value = evaluator.slot("rate", &None, *rate, record, dimension)?;
                    let duration_value =
                        evaluator.slot("duration", &None, *duration, record, dimension)?;
                    let constant_in_parameters =
                        |value: &T| value.gradient_vector().iter().all(|g| *g == 0.0);
                    if step.time.dual.is_some() || !constant_in_parameters(&dose_lag) {
                        return Err(MantraError::Unsupported(
                            "a decision or model-sourced lag that moves an intravenous dose of a \
transit_absorption_linear route set is not supported: the intravenous input starts at a fixed \
data time (issue #259)"
                                .into(),
                        ));
                    }
                    if !dose_lag.value().is_finite() || dose_lag.value() < 0.0 {
                        return Err(MantraError::Numerical(format!(
                            "resolved dose lag {} is outside its admissible range",
                            dose_lag.value()
                        )));
                    }
                    let start = record.time + dose_lag.value();
                    let scaled = |value: T| match &delivered_fraction {
                        Some(fraction) => value.multiply(fraction),
                        None => value,
                    };
                    if !finite {
                        let amount = dose_amount.ok_or_else(|| {
                            MantraError::Validation("instantaneous dose requires amount".into())
                        })?;
                        if !amount.value().is_finite() || amount.value() <= 0.0 {
                            return Err(MantraError::Numerical(format!(
                                "resolved dose amount {} is outside its admissible range",
                                amount.value()
                            )));
                        }
                        iv_inputs.push(IvInput::Bolus {
                            time: start,
                            amount: scaled(amount),
                        });
                    } else {
                        let (rate_total, duration_total) =
                            match (dose_amount, rate_value, duration_value) {
                                (_, Some(rate), Some(duration)) => (rate, duration),
                                (Some(amount), Some(rate), None) => {
                                    let duration = amount.divide(&rate);
                                    (rate, duration)
                                }
                                (Some(amount), None, Some(duration)) => {
                                    (amount.divide(&duration), duration)
                                }
                                _ => {
                                    return Err(MantraError::Validation(
                                        "finite dose requires at least two of amount/rate/duration"
                                            .into(),
                                    ))
                                }
                            };
                        if !constant_in_parameters(&duration_total) {
                            return Err(MantraError::Unsupported(
                                "an intravenous infusion into a transit_absorption_linear route \
set must have a duration that does not depend on a model parameter (record the duration, or the \
rate with a data amount): its stop time is a data time (issue #259)"
                                    .into(),
                            ));
                        }
                        if duration_total.value().partial_cmp(&0.0)
                            != Some(std::cmp::Ordering::Greater)
                        {
                            return Err(MantraError::Numerical(
                                "infusion duration must be positive".into(),
                            ));
                        }
                        iv_inputs.push(IvInput::Infusion {
                            start,
                            stop: Some(start + duration_total.value()),
                            rate: scaled(rate_total),
                        });
                    }
                    continue;
                }
                if finite {
                    return Err(crate::dose_route::finite_dose_error(
                        &table,
                        *administration,
                    ));
                }
                let mut amounts = || amounts_at(&histories, &iv_inputs, &baseline);
                let mut evaluator = DoseEvaluator {
                    model,
                    context: dose_context,
                    amounts: &mut amounts,
                    cache: None,
                };
                let dose_amount = evaluator
                    .slot("amount", &sources.amount, *amount, record, dimension)?
                    .ok_or_else(|| {
                        MantraError::Validation("instantaneous dose requires amount".into())
                    })?;
                let dose_lag = evaluator
                    .slot("lag", &sources.lag, *lag, record, dimension)?
                    .unwrap_or_else(|| T::constant(0.0, dimension));
                let model_bioavailability = match &kernel.event_scoped_bioavailability {
                    Some(id) => Some(evaluator.evaluate(id, record.time)?),
                    None => bioavailability.clone(),
                };
                if !dose_amount.value().is_finite() || dose_amount.value() <= 0.0 {
                    return Err(MantraError::Numerical(format!(
                        "resolved dose amount {} is outside its admissible range",
                        dose_amount.value()
                    )));
                }
                if !dose_lag.value().is_finite() || dose_lag.value() < 0.0 {
                    return Err(MantraError::Numerical(format!(
                        "resolved dose lag {} is outside its admissible range",
                        dose_lag.value()
                    )));
                }
                if let Some(f) = &model_bioavailability {
                    if !f.value().is_finite() || f.value() <= 0.0 {
                        return Err(MantraError::Numerical(format!(
                            "resolved bioavailability {} is outside its admissible range",
                            f.value()
                        )));
                    }
                }
                let mut delivered = dose_amount.scale(recorded_bio.unwrap_or(1.0));
                if let Some(f) = &model_bioavailability {
                    delivered = delivered.multiply(f);
                }
                // A dose in a superposition kernel starts at `time + lag`, so a decision that
                // moves the nominal time (issue #66 stage 3) is exactly a shift of the lag: the
                // scheduler's dual time carries the decision derivative, and its excess over the
                // nominal value joins the lag's own.
                let dose_lag = match &step.time.dual {
                    Some(dual) => dose_lag
                        .add(&dual.subtract(&T::constant(step.time.value, dual.dimension()))),
                    None => dose_lag,
                };
                histories.push(ResolvedTransitDose {
                    time: record.time,
                    lag: dose_lag,
                    delivered,
                });
                continue;
            }
            crate::dose_events::Slot::Record(record) => record,
            crate::dose_events::Slot::Action(_) => {
                unreachable!("resolving transit never asks the scheduler for actions")
            }
        };
        // Records pass through the scheduler so an active event-scoped trace sees them.
        let state_map = || {
            transit_pre_dose_amounts(
                time,
                &histories,
                &iv_inputs,
                &baseline,
                &transit_rate,
                &transit_shape,
                shape_kind,
                &eigenvalues,
                &projectors,
                &compartment_names,
            )
            .unwrap_or_default()
        };
        scheduler.settle(crate::dose_events::Slot::Record(record), &step.time, &mut {
            state_map
        })?;
        let (record_state, observation, lloq, uloq, exclusion_reason) = match &record.event {
            // A state start (issue #303) carries no action: the state already begins at its time.
            EventKind::StateStart { .. } => continue,
            EventKind::Reset {
                compartments,
                assignment,
            } => {
                // A dose-history superposition has no persistent state, so only a reset of
                // *everything* is exact (issue #105).
                if assignment.is_some() {
                    return Err(crate::initial_state::assignment_refused(
                        "transit_absorption_linear",
                    ));
                }
                if !compartments.is_empty() {
                    return Err(MantraError::Unsupported(
                        "transit_absorption_linear supports only a reset of every compartment (no \
compartment names): absorption-stage state is dose history and cannot be partially reset (issue #105)"
                            .into(),
                    ));
                }
                histories.clear();
                iv_inputs.clear();
                baseline = Baseline {
                    amounts: declared_baseline(
                        initial.at_reset(record.time, assignment.as_deref()),
                    ),
                    time: record.time,
                };
                continue;
            }
            EventKind::Observation { value } => (
                PredictionRecordState::Observed,
                Some(*value),
                None,
                None,
                None,
            ),
            EventKind::CensoredObservation { lloq, uloq, .. } => {
                (PredictionRecordState::Censored, None, *lloq, *uloq, None)
            }
            EventKind::AggregateObservation {
                value, lloq, uloq, ..
            } => (PredictionRecordState::Aggregate, *value, *lloq, *uloq, None),
            EventKind::MissingObservation => {
                (PredictionRecordState::Missing, None, None, None, None)
            }
            EventKind::ExcludedObservation { value, reason } => (
                PredictionRecordState::Excluded,
                *value,
                None,
                None,
                Some(reason.clone()),
            ),
            EventKind::InfusionStart { administration, .. }
            | EventKind::InfusionStop { administration, .. } => {
                return Err(crate::dose_route::finite_dose_error(
                    &table,
                    *administration,
                ));
            }
            EventKind::Dose { .. }
            | EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("doses are deferred; series events and occasion switches are removed")
            }
            // A trajectory probe (issue #64) reads the same concentration an observation does;
            // a decision-seeded plan (issue #66 stage 3) routes here to carry its gradient.
            EventKind::AnalysisProbe { side } => {
                let conc = concentration(record.time, &histories, &iv_inputs, &baseline)?;
                if let Some(sink) = probes.as_mut() {
                    let amounts =
                        amounts_at(&histories, &iv_inputs, &baseline)
                            .ok()
                            .map(|amounts| {
                                amounts
                                    .into_iter()
                                    .map(|(id, amount)| (id.0, amount.value()))
                                    .collect()
                            });
                    sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                        time: record.time,
                        amounts,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        value: conc.value(),
                        gradient: conc.gradient_vector(),
                        side: *side,
                        state: None,
                        generator: None,
                    });
                }
                continue;
            }
        };
        let conc = concentration(record.time, &histories, &iv_inputs, &baseline)?;
        predictions.push((
            Prediction {
                record_values: Default::default(),
                state: None,
                clocks: None,
                subject: subject.subject.clone(),
                time: record.time,
                source_row: record.source_row,
                endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                prediction: conc.value(),
                record_state,
                observation,
                lloq,
                uloq,
                exclusion_reason,
                lag: None,
                summary: None,
            },
            conc,
        ));
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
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
    use mantra_types::math;
    use mantra_types::SubjectId;

    fn make_subject(events: Vec<(f64, EventKind)>) -> SubjectEvents {
        let records = events
            .into_iter()
            .enumerate()
            .map(|(i, (time, event))| EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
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
            routes: None,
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

    /// Issue #99 Part B: `upper_incomplete_gamma_regularized` against an independent adaptive
    /// Simpson quadrature of the gamma density, on both of its branches (series below `a + 1`,
    /// continued fraction beyond), with its derivatives in `a` and in `x` against central finite
    /// differences of the value. A wrong branch switch, a dropped derivative in the continued
    /// fraction, or a series that stops early fails here.
    #[test]
    fn regularized_upper_incomplete_gamma_matches_quadrature_and_finite_differences() {
        use super::upper_incomplete_gamma_regularized;
        use mantra_model::{DualNumber, ForwardValue};
        let q = |a: f64, x: f64| -> f64 {
            upper_incomplete_gamma_regularized(
                &ForwardValue::constant(a, 0),
                &ForwardValue::constant(x, 0),
            )
            .unwrap()
            .value
        };
        for a in [1.0_f64, 1.7, 2.5, 3.0, 7.3, 15.0] {
            for x in [0.05_f64, 0.9, 2.05, 2.4, 3.6, 4.05, 6.01, 8.0, 25.0, 60.0] {
                let log_prefactor = -mantra_reference::independent_lgamma(a);
                let integrand = |tau: f64| {
                    if tau <= 0.0 {
                        0.0
                    } else {
                        math::exp(log_prefactor + (a - 1.0) * math::ln(tau) - tau)
                    }
                };
                let upper = x.min(a + 60.0);
                let lower = mantra_reference::adaptive_simpson(&integrand, 0.0, upper, 1e-14, 50);
                let expected = 1.0 - lower;
                let got = q(a, x);
                assert!(
                    (got - expected).abs() < 1e-10,
                    "Q({a}, {x}): got {got}, quadrature {expected}"
                );
                // Derivatives through the dual arithmetic against finite differences of the value.
                let seeded = |value: f64, index: usize| {
                    let mut derivatives = vec![0.0; 2];
                    derivatives[index] = 1.0;
                    ForwardValue { value, derivatives }
                };
                let dual =
                    upper_incomplete_gamma_regularized(&seeded(a, 0), &seeded(x, 1)).unwrap();
                let h = 1e-6;
                let d_a = (q(a + h, x) - q(a - h, x)) / (2.0 * h);
                let d_x = (q(a, x + h) - q(a, x - h)) / (2.0 * h);
                assert!(
                    (dual.derivatives[0] - d_a).abs() < 1e-7 * (1.0 + d_a.abs()),
                    "dQ/da at ({a}, {x}): got {}, fd {d_a}",
                    dual.derivatives[0]
                );
                assert!(
                    (dual.derivatives[1] - d_x).abs() < 1e-7 * (1.0 + d_x.abs()),
                    "dQ/dx at ({a}, {x}): got {}, fd {d_x}",
                    dual.derivatives[1]
                );
            }
        }
        // Boundary: nothing has been absorbed at the start.
        assert_eq!(q(2.5, 0.0), 1.0);
    }

    /// Issue #93: the bare transit input-rate density `transit_input_rate` integrates (over
    /// elapsed time) to exactly `dose_amount * bioavailability` — total mass conservation, the
    /// same property `transit-absorption-trajectories` visualizes for the convolution kernel —
    /// and its derivatives in `ktr`/`n` match central finite differences of the value. Wrong
    /// normalization (a missing `1/Γ(N)` or a stray `N` vs `N-1` power) fails the mass check;
    /// a dropped chain-rule term in the log-scale formula fails the derivative check.
    #[test]
    fn transit_input_rate_integrates_to_the_dosed_amount_and_matches_finite_differences() {
        use super::transit_input_rate;
        use mantra_model::{DualNumber, ForwardValue};
        let dose_amount = 80.0_f64;
        // n >= 1 only: for n < 1 the density is singular (though integrably so) at dt = 0, which
        // breaks plain Simpson quadrature's smoothness assumption near the boundary — a
        // quadrature artifact, not a claim that transit_input_rate rejects n < 1.
        for ktr in [0.05_f64, 0.3, 1.0, 3.5] {
            for n in [1.0_f64, 1.5, 2.5, 5.0] {
                let bio = ForwardValue::constant(0.75, 0);
                let g = |dt: f64| -> f64 {
                    transit_input_rate(
                        &ForwardValue::constant(ktr, 0),
                        &ForwardValue::constant(n, 0),
                        Some(&bio),
                        dose_amount,
                        dt,
                    )
                    .unwrap()
                    .value
                };
                // Upper bound chosen well past the pruning cutoff for every (ktr, n) here.
                let upper = super::generic_ode_transit_dose_pruning_cutoff(ktr, n).min(5_000.0);
                let mass = mantra_reference::adaptive_simpson(&g, 0.0, upper, 1e-12, 60);
                let expected = dose_amount * 0.75;
                assert!(
                    (mass - expected).abs() < 1e-6 * expected,
                    "ktr={ktr}, n={n}: integrated mass {mass}, expected {expected}"
                );

                // Derivatives in ktr and n against central finite differences of the value, at a
                // representative elapsed time near each density's mode (n / ktr).
                let dt = (n / ktr).max(1e-3);
                let seeded = |value: f64, index: usize| {
                    let mut derivatives = vec![0.0; 2];
                    derivatives[index] = 1.0;
                    ForwardValue { value, derivatives }
                };
                let dual = transit_input_rate(
                    &seeded(ktr, 0),
                    &seeded(n, 1),
                    Some(&ForwardValue::constant(0.75, 2)),
                    dose_amount,
                    dt,
                )
                .unwrap();
                let h = 1e-6;
                let g_ktr = |ktr: f64| -> f64 {
                    transit_input_rate(
                        &ForwardValue::constant(ktr, 0),
                        &ForwardValue::constant(n, 0),
                        Some(&ForwardValue::constant(0.75, 0)),
                        dose_amount,
                        dt,
                    )
                    .unwrap()
                    .value
                };
                let g_n = |n: f64| -> f64 {
                    transit_input_rate(
                        &ForwardValue::constant(ktr, 0),
                        &ForwardValue::constant(n, 0),
                        Some(&ForwardValue::constant(0.75, 0)),
                        dose_amount,
                        dt,
                    )
                    .unwrap()
                    .value
                };
                let d_ktr = (g_ktr(ktr + h) - g_ktr(ktr - h)) / (2.0 * h);
                let d_n = (g_n(n + h) - g_n(n - h)) / (2.0 * h);
                assert!(
                    (dual.derivatives[0] - d_ktr).abs() < 1e-6 * (1.0 + d_ktr.abs()),
                    "d(R_in)/d(ktr) at ktr={ktr}, n={n}, dt={dt}: got {}, fd {d_ktr}",
                    dual.derivatives[0]
                );
                assert!(
                    (dual.derivatives[1] - d_n).abs() < 1e-6 * (1.0 + d_n.abs()),
                    "d(R_in)/dn at ktr={ktr}, n={n}, dt={dt}: got {}, fd {d_n}",
                    dual.derivatives[1]
                );
            }
        }
        // Boundary: no input rate before/at the dose's nominal time.
        let zero = transit_input_rate(
            &ForwardValue::constant(1.0, 0),
            &ForwardValue::constant(2.0, 0),
            None,
            dose_amount,
            0.0,
        )
        .unwrap();
        assert_eq!(zero.value, 0.0);
    }

    /// Issue #196: a dose at the pruning cutoff age contributes less than 1e-12 of its amount to
    /// central, against the independent matrix-exponential oracle — for fast and slow elimination, and for
    /// a transit rate far below the elimination rate (flip-flop), where the previous
    /// `32.23 / mu_min` cutoff left ~2% of the dose in central. It also never falls below the old
    /// cutoff's guarantee in the well-separated regime.
    #[test]
    fn pruned_doses_contribute_less_than_the_tolerance_including_flip_flop() {
        use super::dose_pruning_cutoff;
        for (cl, v1) in [(1.0_f64, 10.0_f64), (4.0, 20.0), (0.3, 30.0)] {
            let mu = cl / v1;
            for ktr in [0.005, 0.01, 0.1 * mu, mu, 1.2, 12.0] {
                for n in [1_usize, 3, 8] {
                    let cutoff = dose_pruning_cutoff(mu, ktr, n as f64);
                    assert!(cutoff.is_finite() && cutoff > 0.0);
                    // The independent matrix-exponential chain (integer N) handles long horizons.
                    let central = v1
                        * transit_absorption_matrix_exponential(
                            1.0,
                            None,
                            ktr,
                            n,
                            cl,
                            v1,
                            &[],
                            cutoff,
                        );
                    assert!(
                        central < 1e-12,
                        "cl {cl}, v {v1}, ktr {ktr}, n {n}: {central} of the dose remains at the cutoff {cutoff}"
                    );
                }
            }
        }
        // The flip-flop case that failed: ktr = 0.1 mu needs a far longer horizon than 32.23/mu.
        assert!(dose_pruning_cutoff(0.1, 0.01, 3.0) > 4.0 * 32.23 / 0.1);
        // An unusable rate disables pruning rather than pruning wrongly.
        assert!(dose_pruning_cutoff(0.1, 0.0, 3.0).is_infinite());
    }
}
