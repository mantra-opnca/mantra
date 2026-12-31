//! `WeightedResidualCost` (issue #329, `docs/qsp.md`): the cost, its gradient and Gauss-Newton
//! matrix, its fit and what each declared meaning of the weights reports.

use mantra_fit::deterministic_calibration::WEIGHTED_RESIDUAL_COST_NAME;
use mantra_model::{load_model_package, ChartBlock, CoordinateTarget, ModelPackage, RuntimePolicy};
use mantra_qsp::fit::{fit, fit_reporting, ObjectiveScale, Outcome, RowStatus};
use mantra_qsp::protocol::Split;
use mantra_qsp::request::{ResidualTransform, VarianceMeaning};
use mantra_qsp::wrc::{WeightedResidualCost, WrcUncertainty};
use mantra_qsp::{QspCalibrationRequest, QspMeasurements, QspProtocol};
use serde_json::{json, Value};

const EXAMPLE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/models/qsp-ligand-receptor-signal"
);

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{EXAMPLE}/{name}")).unwrap()
}

fn package() -> ModelPackage {
    load_model_package(&read("model.json")).unwrap().package
}

fn protocol() -> QspProtocol {
    serde_json::from_slice(&read("protocol.json")).unwrap()
}

fn measurements() -> QspMeasurements {
    serde_json::from_slice(&read("measurements.json")).unwrap()
}

fn wrc_request() -> QspCalibrationRequest {
    serde_json::from_slice(&read("request-wrc.json")).unwrap()
}

fn with_objective(objective: Value) -> QspCalibrationRequest {
    let mut request: Value = serde_json::from_slice(&read("request-wrc.json")).unwrap();
    request["objective"] = objective;
    serde_json::from_value(request).unwrap()
}

fn threads(n: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(n),
        ..RuntimePolicy::default()
    }
}

/// With additive normal errors of known standard deviation `sigma` and weights `1/sigma^2` on the
/// identity scale, the cost is the engine's own `FixedEffectsLikelihood` minus its normalization
/// `sum 0.5 ln(2 pi sigma^2)`: an algebraic identity between two independent code paths, held at
/// a point away from the optimum. The proportional errors' parameters are reused as the additive
/// standard deviations, so the package is otherwise unchanged.
#[test]
fn the_cost_is_the_gaussian_likelihood_less_its_normalization() {
    let mut model: Value = serde_json::from_slice(&read("model.json")).unwrap();
    for endpoint in model["scientific_model"]["endpoints"]
        .as_array_mut()
        .unwrap()
    {
        let sigma = endpoint["likelihood"]["sigma_prop"].clone();
        endpoint["likelihood"] = json!({"kind": "additive_normal", "sigma_add": sigma});
    }
    // An additive standard deviation is in its endpoint's unit.
    for parameter in model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "PROP_C" {
            parameter["unit"] = json!({"symbol": "nmol/L"});
        }
    }
    let package = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package;
    let sigma = |id: &str| {
        package
            .scientific_model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let (sd_c, sd_s) = (sigma("PROP_C"), sigma("PROP_S"));
    let request = with_objective(json!({
        "kind": "weighted_residual_cost",
        "transform": "identity",
        "variance_meaning": "known_inverse_variance",
        "weights": [
            {"endpoint": "COMPLEX", "weight": 1.0 / (sd_c * sd_c)},
            {"endpoint": "SIGNAL", "weight": 1.0 / (sd_s * sd_s)},
        ],
    }));
    let measurements = measurements();
    let compiled =
        mantra_qsp::compile(&package, &protocol(), Some(&measurements), Some(&request)).unwrap();
    let calibration = compiled.split(Split::Calibration);
    // The cost reads the sensitivity-augmented solve, the likelihood the plain one; their
    // adaptive steps differ, so at the default tolerances the two agree only to a relative 4e-8.
    // Solved tight, each is the exact value to rounding.
    let mut policy = threads(1);
    policy.generic_ode_solver.tolerances.rtol = 1e-12;
    policy.generic_ode_solver.tolerances.atol = 1e-14;
    let cost = WeightedResidualCost::new(
        &compiled,
        &compiled.plan,
        &calibration,
        &measurements,
        &request,
        ResidualTransform::Identity,
        &policy,
    )
    .unwrap();
    let at = cost.evaluate(&compiled.plan.fixed_coordinates()).unwrap();
    let likelihood = mantra_engine::evaluate_population(&compiled.plan, &calibration, &policy)
        .unwrap()
        .objective
        .unwrap();
    let mut normalization = 0.0;
    let mut scored = 0;
    for row in &measurements.rows {
        let calibration_row = protocol()
            .experiment(&row.experiment)
            .is_some_and(|e| e.split == Split::Calibration);
        if calibration_row
            && matches!(
                row.record,
                mantra_qsp::measurements::MeasuredRecord::Observation { .. }
            )
        {
            let sd = if row.endpoint == "COMPLEX" {
                sd_c
            } else {
                sd_s
            };
            normalization += 0.5 * mantra_types::math::ln(2.0 * std::f64::consts::PI * sd * sd);
            scored += 1;
        }
    }
    assert_eq!(at.records, scored);
    assert_eq!(cost.records_scored(), scored);
    let relative = (at.cost + normalization - likelihood).abs() / likelihood.abs();
    assert!(
        relative < 1e-9,
        "cost {} + normalization {normalization} vs likelihood {likelihood}",
        at.cost
    );
    // Far from the optimum, so the identity is not one of two small numbers.
    assert!(at.cost > 10.0 * scored as f64, "{}", at.cost);
    // What a search scores, from the value-only solve, is the same cost: to rounding solved
    // tight, and to the solver's tolerance at its defaults.
    let values = |cost: &WeightedResidualCost| -> f64 {
        cost.subject_values(&compiled.plan.fixed_coordinates())
            .unwrap()
            .into_iter()
            .map(Result::unwrap)
            .sum()
    };
    let scored_value = values(&cost);
    assert!(
        (scored_value - at.cost).abs() <= 1e-9 * at.cost,
        "{scored_value} against {}",
        at.cost
    );
    let defaults = threads(1);
    let loose = WeightedResidualCost::new(
        &compiled,
        &compiled.plan,
        &calibration,
        &measurements,
        &request,
        ResidualTransform::Identity,
        &defaults,
    )
    .unwrap();
    let at_defaults = loose
        .evaluate(&compiled.plan.fixed_coordinates())
        .unwrap()
        .cost;
    assert!(
        (values(&loose) - at_defaults).abs() <= 1e-6 * at_defaults,
        "{} against {at_defaults}",
        values(&loose)
    );
}

/// The gradient `-J'Wr` agrees with central differences of the cost, and the Gauss-Newton
/// matrix `J'WJ` is symmetric with a non-negative diagonal, on the log scale.
#[test]
fn the_gradient_is_the_costs_derivative() {
    let request = wrc_request();
    let measurements = measurements();
    let compiled =
        mantra_qsp::compile(&package(), &protocol(), Some(&measurements), Some(&request)).unwrap();
    let calibration = compiled.split(Split::Calibration);
    let policy = threads(1);
    let cost = WeightedResidualCost::new(
        &compiled,
        &compiled.plan,
        &calibration,
        &measurements,
        &request,
        ResidualTransform::Log,
        &policy,
    )
    .unwrap();
    let z = compiled.plan.fixed_coordinates();
    let at = cost.evaluate(&z).unwrap();
    let h = 1e-5;
    for i in 0..z.len() {
        let mut up = z.clone();
        up[i] += h;
        let mut down = z.clone();
        down[i] -= h;
        let central =
            (cost.evaluate(&up).unwrap().cost - cost.evaluate(&down).unwrap().cost) / (2.0 * h);
        let scale = at.gradient[i].abs().max(1.0);
        assert!(
            (central - at.gradient[i]).abs() < 1e-5 * scale,
            "coordinate {i}: central {central} vs {}",
            at.gradient[i]
        );
        assert!(at.gauss_newton[i][i] >= 0.0);
        for j in 0..z.len() {
            assert_eq!(
                at.gauss_newton[i][j].to_bits(),
                at.gauss_newton[j][i].to_bits()
            );
        }
    }
}

fn estimate(result: &mantra_qsp::QspFitResult, id: &str) -> f64 {
    result
        .estimates
        .iter()
        .find(|e| e.parameter == id)
        .unwrap()
        .value
}

/// The example's log-scale fit with relative weights: it converges near the generating values,
/// its residual scale `s^2 = 2C/(n-p)` is the generator's log-scale variance to within sampling,
/// the residual parameters are named as not read, and the ledger reconciles.
#[test]
fn a_relative_log_scale_fit_reports_its_residual_scale() {
    let result = fit(
        &package(),
        &protocol(),
        &measurements(),
        &wrc_request(),
        &threads(1),
    )
    .unwrap();
    assert_eq!(result.header.objective_name, WEIGHTED_RESIDUAL_COST_NAME);
    assert_eq!(result.header.scale, ObjectiveScale::WeightedResidualCost);
    assert_eq!(result.header.evaluated_as, None);
    assert_eq!(result.outcome, Outcome::Fitted);
    assert!(result.fit.is_none());
    let wrc = result.wrc.as_deref().unwrap();
    assert!(wrc.converged, "{:?} {:?}", wrc.reason, wrc.detail);
    assert_eq!(wrc.records_scored, 174);
    assert_eq!(wrc.estimated_coordinates.len(), 8);
    assert_eq!(wrc.residual_parameters_not_read, ["PROP_C", "PROP_S"]);
    for id in ["PROP_C", "PROP_S"] {
        let e = result.estimates.iter().find(|e| e.parameter == id).unwrap();
        assert!(e.not_read && !e.held);
    }
    // The generating values (validation/qsp_calibration/generate_demonstrator.py).
    for (id, truth) in [
        ("KON", 0.8),
        ("KOFF", 0.4),
        ("KINT", 0.15),
        ("KSYN", 0.2),
        ("KDEG", 0.1),
        ("KACT", 1.5),
        ("KS", 0.25),
        ("FI", 0.7),
    ] {
        let value = estimate(&result, id);
        assert!(
            (value / truth - 1.0).abs() < 0.15,
            "{id}: {value} vs {truth}"
        );
    }
    let WrcUncertainty::Covariance {
        scale, parameters, ..
    } = &wrc.uncertainty
    else {
        panic!("{:?}", wrc.uncertainty);
    };
    let total = result.total.unwrap();
    let expected_scale = 2.0 * total / (174.0 - 8.0);
    assert_eq!(scale.to_bits(), expected_scale.to_bits());
    // A 10% proportional error is a log-scale standard deviation near 0.1.
    assert!((0.006..0.016).contains(scale), "{scale}");
    assert!(wrc.metric_spectrum.as_ref().unwrap().outcome.qualifies());
    for p in parameters {
        assert!(p.natural_standard_deviation > 0.0 && p.natural_standard_deviation.is_finite());
    }
    let reconciliation = result.ledger.reconciliation.as_ref().unwrap();
    assert!(reconciliation.within_tolerance, "{reconciliation:?}");
    assert!(result
        .ledger
        .rows
        .iter()
        .filter(|r| r.split == Split::Calibration)
        .all(|r| r.status == RowStatus::Evaluated && r.value.is_some_and(|v| v >= 0.0)));
}

/// Known inverse variances scale the covariance by one; uninterpreted weights report none.
#[test]
fn the_declared_meaning_decides_the_uncertainty() {
    let objective = |meaning: &str| {
        json!({
            "kind": "weighted_residual_cost",
            "transform": "log",
            "variance_meaning": meaning,
            "weights": [
                {"endpoint": "COMPLEX", "weight": 100.0},
                {"endpoint": "SIGNAL", "weight": 100.0},
            ],
        })
    };
    let run = |meaning: &str| {
        fit(
            &package(),
            &protocol(),
            &measurements(),
            &with_objective(objective(meaning)),
            &threads(1),
        )
        .unwrap()
    };
    let known = run("known_inverse_variance");
    let wrc = known.wrc.as_deref().unwrap();
    assert_eq!(wrc.variance_meaning, VarianceMeaning::KnownInverseVariance);
    let WrcUncertainty::Covariance { scale, .. } = &wrc.uncertainty else {
        panic!("{:?}", wrc.uncertainty);
    };
    assert_eq!(*scale, 1.0);
    let uninterpreted = run("uninterpreted");
    let wrc = uninterpreted.wrc.as_deref().unwrap();
    assert!(
        matches!(wrc.uncertainty, WrcUncertainty::NotApplicable { .. }),
        "{:?}",
        wrc.uncertainty
    );
    // The meaning changes what is reported, never the estimate.
    assert_eq!(known.estimates, uninterpreted.estimates);
}

/// The cost is fitted by its own trust region or a catalog line-search optimizer; another
/// optimizer is refused by name.
#[test]
fn another_optimizer_is_refused_by_name() {
    let mut request = wrc_request();
    request.optimizer = "joint-simultaneous".into();
    let error = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request,
        &threads(1),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("`rtr`")
            && error.contains("line-search")
            && error.contains("`joint-simultaneous`"),
        "{error}"
    );
}

/// Each catalog line-search optimizer fits the cost (issue #329): the result names it, records its
/// own trace and not the trust region's, and reaches the trust region's optimum. Were the request's
/// optimizer ignored, the trace would be the trust region's; were a line search stopped short, its
/// cost would sit above the trust region's.
#[test]
fn the_line_search_optimizers_fit_the_cost() {
    let run = |optimizer: &str| {
        let mut request = wrc_request();
        request.optimizer = optimizer.into();
        request.max_iterations = Some(400);
        fit(
            &package(),
            &protocol(),
            &measurements(),
            &request,
            &threads(1),
        )
        .unwrap()
    };
    let reference = run("rtr");
    let optimum = reference.total.unwrap();
    for optimizer in ["fisher", "natural-gradient", "rbfgs", "bfgs", "lbfgs"] {
        let result = run(optimizer);
        assert_eq!(result.header.optimizer, optimizer);
        let wrc = result.wrc.as_deref().unwrap();
        assert!(wrc.iterations.is_empty(), "{optimizer}");
        assert!(!wrc.line_search_iterations.is_empty(), "{optimizer}");
        assert!(
            wrc.line_search_iterations.iter().any(|i| i.step > 0.0),
            "{optimizer}"
        );
        let total = result.total.unwrap();
        assert!(
            (total - optimum).abs() <= 1e-6 * optimum,
            "{optimizer}: {total} vs {optimum}"
        );
    }
}

/// A line-search fit reads the same declared stop test as the trust region, under the cost's
/// metric whatever norm the optimizer steps in: a tolerance above half the start's squared
/// metric gradient norm stops `lbfgs`, which reads no metric, before any step.
#[test]
fn a_line_search_reads_the_declared_stop_test() {
    let run = |request: &QspCalibrationRequest| {
        fit(
            &package(),
            &protocol(),
            &measurements(),
            request,
            &threads(1),
        )
        .unwrap()
        .wrc
        .expect("a cost fit")
    };
    let mut probe = wrc_request();
    probe.max_iterations = Some(1);
    let lambda0 = run(&probe).iterations[0].gradient_norm;

    let mut stops = wrc_request();
    stops.optimizer = "lbfgs".into();
    stops.predicted_decrease_tolerance = Some(0.6 * lambda0 * lambda0);
    let stopped = run(&stops);
    assert!(stopped.converged);
    assert_eq!(
        stopped.reason,
        Some(mantra_qsp::wrc::WrcStopReason::GradientTolerance)
    );
    assert_eq!(stopped.line_search_iterations.len(), 1);
    assert_eq!(stopped.line_search_iterations[0].step, 0.0);
    let norm = stopped.gradient_norm.unwrap();
    assert!((norm / lambda0 - 1.0).abs() < 1e-10, "{norm} vs {lambda0}");

    let mut steps = stops.clone();
    steps.predicted_decrease_tolerance = Some(0.4 * lambda0 * lambda0);
    let stepped = run(&steps);
    assert!(stepped.line_search_iterations[0].step > 0.0);
}

/// A calibration experiment that fails at the start leaves the total undefined and is named.
#[test]
fn a_failed_experiment_leaves_the_cost_undefined() {
    let mut extreme = protocol();
    let inhibited = extreme
        .conditions
        .iter_mut()
        .find(|c| c.id == "high_ligand_inhibited")
        .unwrap();
    *inhibited.values.get_mut("L0").unwrap() = serde_json::from_value(json!(1e300)).unwrap();
    let result = fit(
        &package(),
        &extreme,
        &measurements(),
        &wrc_request(),
        &threads(2),
    )
    .unwrap();
    assert_eq!(result.outcome, Outcome::StartNotEvaluable);
    assert_eq!(result.total, None);
    assert!(result.wrc.is_none());
    let failed: Vec<&str> = result.failures.iter().map(|f| f.subject.as_str()).collect();
    assert_eq!(failed, ["high_inhibited#a", "high_inhibited#b"]);
}

/// The result is the same bytes at one, two and eight threads.
#[test]
fn the_cost_fit_is_thread_invariant() {
    let bytes = |n: usize| {
        serde_json::to_vec(
            &fit(
                &package(),
                &protocol(),
                &measurements(),
                &wrc_request(),
                &threads(n),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let one = bytes(1);
    assert_eq!(one, bytes(2));
    assert_eq!(one, bytes(8));
}

/// A fit of no iteration (`max_iterations: 0`, the way a point is evaluated) has no gradient norm
/// from the trust region, and its result is read back: written as a NaN, the norm was `null`, which
/// `qsp simulate --fit` could not parse.
#[test]
fn a_fit_of_no_iteration_is_read_back() {
    let mut request = wrc_request();
    request.max_iterations = Some(0);
    let result = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request,
        &threads(1),
    )
    .unwrap();
    let wrc = result.wrc.as_ref().expect("a cost fit");
    assert!(wrc.iterations.is_empty());
    assert_eq!(wrc.gradient_norm, None);
    let text = serde_json::to_string(&result).unwrap();
    assert!(!text.contains("\"gradient_norm\":null"), "{text}");
    let read: mantra_qsp::QspFitResult = serde_json::from_str(&text).unwrap();
    assert_eq!(serde_json::to_string(&read).unwrap(), text);
}

/// A declared `predicted_decrease_tolerance` stops the trust region where half the squared metric
/// gradient norm is below it, and the result records it. At the start that half-square is
/// `lambda0^2 / 2`: a tolerance of `0.6 lambda0^2` stops before any step, one of `0.4 lambda0^2`
/// does not. Read as a bound on the norm itself instead of on its half-square, one of the two
/// would go the other way unless `lambda0` happened to sit between them.
#[test]
fn a_declared_predicted_decrease_stops_the_fit() {
    let run = |request: &QspCalibrationRequest| {
        fit(
            &package(),
            &protocol(),
            &measurements(),
            request,
            &threads(1),
        )
        .unwrap()
        .wrc
        .expect("a cost fit")
    };
    let mut probe = wrc_request();
    probe.max_iterations = Some(1);
    let first = run(&probe);
    let lambda0 = first.iterations[0].gradient_norm;
    assert!(lambda0.is_finite() && lambda0 > 0.0, "{lambda0}");
    assert_eq!(first.predicted_decrease_tolerance, None);

    let mut stops = wrc_request();
    stops.predicted_decrease_tolerance = Some(0.6 * lambda0 * lambda0);
    let stopped = run(&stops);
    assert!(stopped.converged);
    assert_eq!(
        stopped.reason,
        Some(mantra_qsp::wrc::WrcStopReason::GradientTolerance)
    );
    assert!(stopped.iterations.is_empty(), "{:?}", stopped.iterations);
    assert_eq!(stopped.gradient_norm, Some(lambda0));
    assert_eq!(
        stopped.predicted_decrease_tolerance,
        Some(0.6 * lambda0 * lambda0)
    );

    let mut steps = wrc_request();
    steps.predicted_decrease_tolerance = Some(0.4 * lambda0 * lambda0);
    let stepped = run(&steps);
    assert!(stepped.iterations.iter().any(|i| i.accepted));
    let last = stepped.gradient_norm.expect("a norm");
    if stepped.converged {
        assert!(0.5 * last * last < 0.4 * lambda0 * lambda0, "{last}");
    }
}

/// The predicted-decrease test belongs to the cost's trust region: the likelihood objective
/// refuses it by name, and a value that is not positive and finite is refused.
#[test]
fn a_predicted_decrease_tolerance_is_refused_where_it_means_nothing() {
    let mut likelihood: QspCalibrationRequest =
        serde_json::from_slice(&read("request.json")).unwrap();
    likelihood.predicted_decrease_tolerance = Some(0.01);
    let error = likelihood.validate().unwrap_err().to_string();
    assert!(
        error.contains("predicted_decrease_tolerance")
            && error.contains("DeterministicMechanisticLikelihood"),
        "{error}"
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut request = wrc_request();
        request.predicted_decrease_tolerance = Some(bad);
        let error = request.validate().unwrap_err().to_string();
        assert!(error.contains("positive and finite"), "{bad}: {error}");
    }
}

/// From a start the data barely see (`KON` at `1e8`, where binding is instantaneous and the
/// signal does not move with `log_KON`), `J'WJ` nearly vanishes along `log_KON`. The trust
/// region's norm is that matrix under the fitters' ridge in chart units, so its first trial is
/// at most `1 / sqrt(1e-6) = 1e3` chart units from the start; with `J'WJ` alone it was `1e7`
/// out, and on the 19-parameter Fujita benchmark no trial was ever accepted. The fit still ends
/// at the cost the package's own start reaches.
#[test]
fn a_start_the_data_barely_see_takes_bounded_steps() {
    let mut model: Value = serde_json::from_slice(&read("model.json")).unwrap();
    for parameter in model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "KON" {
            parameter["value"] = json!(1e8);
        }
    }
    let far = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package;
    let result = fit(
        &far,
        &protocol(),
        &measurements(),
        &wrc_request(),
        &threads(1),
    )
    .unwrap();
    let wrc = result.wrc.as_deref().unwrap();
    let start = wrc.iterations[0].trial_natural.as_ref().unwrap();
    let from = package_start(&far, &wrc.estimated_coordinates);
    let reach = start
        .iter()
        .zip(&from)
        .map(|(trial, start)| (trial - start).abs())
        .fold(0.0, f64::max);
    assert!(reach <= 1e3, "first trial {reach} chart units out");
    let near = fit(
        &package(),
        &protocol(),
        &measurements(),
        &wrc_request(),
        &threads(1),
    )
    .unwrap();
    let (far_cost, near_cost) = (result.total.unwrap(), near.total.unwrap());
    assert!(
        (far_cost - near_cost).abs() <= 1e-9 * near_cost,
        "{far_cost} against {near_cost}"
    );
}

/// The package's chart coordinates, in the order of `labels`.
fn package_start(package: &ModelPackage, labels: &[String]) -> Vec<f64> {
    let plan = package.scientific_model.compile().unwrap();
    let all = plan.fixed_coordinate_labels();
    let values = plan.fixed_coordinates();
    labels
        .iter()
        .map(|label| values[all.iter().position(|l| l == label).unwrap()])
        .collect()
}

/// The cost's estimated chart coordinates, as a fit of it reports them.
fn estimated_coordinates() -> Vec<String> {
    let mut request = wrc_request();
    request.max_iterations = Some(0);
    fit(
        &package(),
        &protocol(),
        &measurements(),
        &request,
        &threads(1),
    )
    .unwrap()
    .wrc
    .unwrap()
    .estimated_coordinates
}

/// The parameter a report's coordinate label stands for, read from the package's own chart.
fn target(label: &str) -> CoordinateTarget {
    let plan = package().compile().unwrap();
    let chart = plan.chart_coordinates(&[ChartBlock::Fixed]);
    let coordinate = chart.iter().find(|c| c.label == label).unwrap();
    coordinate.target.clone()
}

/// A request whose `rtr` takes the conventional trust region over `bounds`.
fn conventional(bounds: Value) -> QspCalibrationRequest {
    let mut request: Value = serde_json::from_slice(&read("request-wrc.json")).unwrap();
    request["trust_region_step"] = json!({ "kind": "conventional", "bounds": bounds });
    request["max_iterations"] = json!(400);
    serde_json::from_value(request).unwrap()
}

/// `trust_region_step = conventional` turns the cost's `rtr` from its Riemannian step to the
/// conventional (Coleman-Li) one over the declared box (issue #413): the header names it, every
/// iteration is one of its proposals (`tcg` would be the Riemannian step, were the option
/// ignored), it reaches the Riemannian fit's optimum where no side binds, and its result is the
/// same bytes at any thread count.
#[test]
fn the_conventional_trust_region_fits_the_cost() {
    let bounds: Vec<Value> = estimated_coordinates()
        .iter()
        .map(|label| json!({ "target": target(label), "range": { "chart_offset": [-10.0, 10.0] } }))
        .collect();
    let request = conventional(Value::Array(bounds));
    let run = |n: usize| {
        fit(
            &package(),
            &protocol(),
            &measurements(),
            &request,
            &threads(n),
        )
        .unwrap()
    };
    let result = run(1);
    assert_eq!(result.header.optimizer, "rtr[trust_region=conventional]");
    let wrc = result.wrc.as_deref().unwrap();
    assert!(wrc.converged, "{:?}", wrc.reason);
    assert!(wrc.declared_bounds.is_empty(), "{:?}", wrc.declared_bounds);
    assert!(!wrc.iterations.is_empty());
    for iteration in &wrc.iterations {
        assert!(
            ["subspace", "gradient", "truncated"].contains(&iteration.subproblem.as_str()),
            "{}",
            iteration.subproblem
        );
    }
    let mut riemannian = wrc_request();
    riemannian.max_iterations = Some(400);
    let optimum = fit(
        &package(),
        &protocol(),
        &measurements(),
        &riemannian,
        &threads(1),
    )
    .unwrap()
    .total
    .unwrap();
    let total = result.total.unwrap();
    assert!(
        (total - optimum).abs() <= 1e-6 * optimum,
        "{total} vs {optimum}"
    );
    let bytes = serde_json::to_vec(&result).unwrap();
    assert_eq!(bytes, serde_json::to_vec(&run(2)).unwrap());
    assert_eq!(bytes, serde_json::to_vec(&run(8)).unwrap());
}

/// A side that cuts off the optimum holds the fit inside the box: the coordinate ends just
/// inside its side, never past it, at a cost above the unconstrained optimum, and is named
/// `estimate_at_declared_bound` with no covariance given.
#[test]
fn a_side_that_binds_holds_the_fit_inside_the_box() {
    let labels = estimated_coordinates();
    let mut riemannian = wrc_request();
    riemannian.max_iterations = Some(400);
    let free = fit(
        &package(),
        &protocol(),
        &measurements(),
        &riemannian,
        &threads(1),
    )
    .unwrap();
    let free_wrc = free.wrc.as_deref().unwrap();
    let start = package_start(&package(), &labels);
    let fitted: Vec<f64> = free_wrc
        .iterations
        .iter()
        .rev()
        .find(|i| i.accepted)
        .and_then(|i| i.trial_natural.clone())
        .unwrap();
    assert_eq!(fitted.len(), labels.len());
    // The first coordinate that moved from its start: its side is put halfway there.
    let (index, _) = fitted
        .iter()
        .zip(&start)
        .enumerate()
        .map(|(i, (f, s))| (i, (f - s).abs()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let side = 0.5 * (start[index] + fitted[index]);
    let range = if fitted[index] > start[index] {
        json!({ "chart": [start[index] - 10.0, side] })
    } else {
        json!({ "chart": [side, start[index] + 10.0] })
    };
    let request = conventional(json!([{ "target": target(&labels[index]), "range": range }]));
    let result = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request,
        &threads(1),
    )
    .unwrap();
    let wrc = result.wrc.as_deref().unwrap();
    let last = wrc
        .iterations
        .iter()
        .rev()
        .find(|i| i.accepted)
        .and_then(|i| i.trial_natural.clone())
        .unwrap();
    let inside = if fitted[index] > start[index] {
        side - last[index]
    } else {
        last[index] - side
    };
    assert!((0.0..1e-3).contains(&inside), "{inside}");
    assert!(result.total.unwrap() > free.total.unwrap());
    // The coordinate is named at its side, and the box, not the cost's curvature, holds it, so
    // no covariance is given (issue #413).
    assert_eq!(wrc.declared_bounds.len(), 1, "{:?}", wrc.declared_bounds);
    assert!(
        wrc.declared_bounds[0].starts_with("estimate_at_declared_bound: ")
            && wrc.declared_bounds[0].contains(" (log scale) = "),
        "{}",
        wrc.declared_bounds[0]
    );
    match &wrc.uncertainty {
        mantra_qsp::wrc::WrcUncertainty::Unavailable { reason } => {
            assert!(reason.starts_with("estimate_at_declared_bound"), "{reason}")
        }
        other => panic!("{other:?}"),
    }
    // Without the box the same meaning gives the covariance.
    assert!(matches!(
        free_wrc.uncertainty,
        mantra_qsp::wrc::WrcUncertainty::Covariance { .. }
    ));
}

/// Only `rtr` takes a trust-region step: under a line-search optimizer the option is refused by
/// name, as is a start outside the box, which is never clipped.
#[test]
fn the_conventional_step_is_refused_where_it_cannot_be_taken() {
    let labels = estimated_coordinates();
    let mut request = conventional(json!([]));
    request.optimizer = "lbfgs".into();
    let error = fit(
        &package(),
        &protocol(),
        &measurements(),
        &request,
        &threads(1),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("trust_region_step = conventional") && error.contains("lbfgs"),
        "{error}"
    );
    let outside = conventional(
        json!([{ "target": target(&labels[0]), "range": { "chart_offset": [1.0, 2.0] } }]),
    );
    let error = fit(
        &package(),
        &protocol(),
        &measurements(),
        &outside,
        &threads(1),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("start_outside_box"), "{error}");
}

/// The cost's covariance is its own metric's, so there is no step to leave out.
#[test]
fn leaving_out_the_uncertainty_is_refused_by_name() {
    let refusal = fit_reporting(
        &package(),
        &protocol(),
        &measurements(),
        &wrc_request(),
        &RuntimePolicy::default(),
        false,
    )
    .unwrap_err()
    .to_string();
    assert!(
        refusal.contains("WeightedResidualCost") && refusal.contains("--no-uncertainty"),
        "{refusal}"
    );
}
